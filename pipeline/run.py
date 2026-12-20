import argparse
import json
import os
import pickle
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import mlflow
from mlflow import MlflowClient

from pipeline.model import (
    DATA,
    EVAL,
    SEED,
    check_eval,
    controls,
    digest,
    gate,
    prepare,
    score,
    train,
)

NAME = "collection_scoring"
STEPS = ["prepare", "train", "evaluate", "validate", "publish"]


def provenance():
    def git(*args):
        return subprocess.check_output(
            ["git", "-c", f"safe.directory={Path.cwd()}", *args], text=True
        ).strip()

    commit = git("rev-parse", "HEAD")
    dirty = bool(
        git(
            "status",
            "--porcelain",
            "--",
            "app",
            "pipeline",
            "dags",
            "data",
            "eval",
            "requirements.txt",
        )
    )
    return dict(commit=commit, dirty=str(dirty).lower(), dataset=digest(DATA), eval_sha=digest(EVAL))


def evaluate(models, val, test, cases, directory, tags, baseline):
    mlflow.set_experiment(NAME)
    tags.update(
        data_version=tags["dataset"][:12],
        eval_version=EVAL.stem,
        features="v1",
        python=platform.python_version(),
        execution=directory.name,
        command=os.getenv("COMMAND", "python -m pipeline.run"),
        mode="dummy" if "dummy" in models else ("baseline" if baseline else "best"),
    )
    validation = {k: score(m, val)[0] for k, m in models.items()}
    winner = max(validation, key=lambda k: validation[k]["auc"])
    # Первый учебный выпуск можно явно ограничить базовой моделью.
    selected = "baseline" if baseline else winner
    reports = {}
    for k, m in models.items():
        v = validation[k]
        threshold = v["threshold"]
        final, errors = score(m, test, threshold)
        with mlflow.start_run(run_name=k, tags=tags) as run:
            params = {
                lib: version(lib)
                for lib in (
                    "numpy",
                    "pandas",
                    "scikit-learn",
                    "catboost",
                    "mlflow",
                    "pydantic",
                )
            }
            params.update(
                seed=SEED,
                threshold=threshold,
                preprocessing="StandardScaler" if k == "baseline" else "raw",
            )
            classifier = m[-1] if k == "baseline" else m
            params["algorithm"] = type(classifier).__name__
            params.update(classifier.get_params())
            mlflow.log_params(params)
            for split, result in [("validation", v), ("test", final)]:
                mlflow.log_metrics(
                    {
                        split + "_" + key: value
                        for key, value in result.items()
                        if key != "matrix"
                    }
                )
            report = dict(
                run=run.info.run_id,
                validation=v,
                test=final,
                errors=errors,
                controls=controls(m, threshold, cases),
                tags=tags,
                params=params,
            )
            mlflow.log_dict(report, "report.json")
            mlflow.sklearn.log_model(
                m,
                "model",
                pip_requirements="requirements.txt",
                pyfunc_predict_fn="predict_proba",
                metadata={"threshold": threshold},
            )
            reports[k] = report
    return dict(winner=winner, selected=selected, reports=reports)


def publish(report, approval):
    # Разрешение относится только к проверенному содержимому отчёта.
    if not approval.exists() or approval.read_text() != digest(report):
        raise SystemExit("No matching validation")
    result = json.loads(report.read_text())
    run_id = result["reports"][result["selected"]]["run"]
    client = MlflowClient()
    names = client.search_registered_models(filter_string=f"name = '{NAME}'")
    previous = (
        client.get_registered_model(NAME).aliases.get("champion") if names else None
    )
    model = mlflow.register_model(f"runs:/{run_id}/model", NAME)
    if previous is not None:
        client.set_registered_model_alias(NAME, "previous", previous)
    client.set_registered_model_alias(NAME, "champion", model.version)
    return dict(champion=str(model.version), previous=previous, run=run_id)


def execute(step, d, dummy=False, baseline=False):
    d.mkdir(exist_ok=True, parents=True)
    split = d / "split.pkl"
    fitted = d / "models.pkl"
    report = d / "report.json"
    approval = d / "validated.sha256"
    output = d / "release.json"
    if output.exists():
        if step == "publish":
            print(output.read_text())
            return
        raise SystemExit("Use a new execution id")
    if step == "prepare":
        parts = prepare()
        cases = check_eval(parts[0], parts[2])
        split.write_bytes(pickle.dumps((parts, cases, provenance())))
    elif step in ("train", "evaluate"):
        (training, val, test), cases, tags = pickle.loads(split.read_bytes())
        if provenance() != tags:
            raise SystemExit("Inputs changed since prepare")
        if step == "train":
            fitted.write_bytes(pickle.dumps(train(training, dummy)))
        else:
            result = evaluate(
                pickle.loads(fitted.read_bytes()), val, test, cases, d, tags, baseline
            )
            report.write_text(json.dumps(result, indent=2))
    elif step == "validate":
        result = json.loads(report.read_text())
        if not gate(result["reports"][result["selected"]]["validation"]["auc"]):
            raise SystemExit("Quality Gate blocked release")
        approval.write_text(digest(report))
    elif step == "publish":
        output.write_text(json.dumps(publish(report, approval)))
        print(output.read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", choices=STEPS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dummy", action="store_true")
    mode.add_argument("--baseline", action="store_true")
    parser.add_argument("--id", default=uuid4().hex)
    args = parser.parse_args()
    directory = Path(os.getenv("STATE", "state")) / args.id
    print(directory, flush=True)
    for step in [args.step] if args.step else STEPS:
        execute(step, directory, args.dummy, args.baseline)
