import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from pydantic import ValidationError
from sklearn import metrics
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from app.schema import COLUMNS, Features

DATA = Path("data/collection_scoring.csv")
EVAL = Path("eval/v1.jsonl")
SEED = 42
MIN_AUC = 0.85


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(path=DATA):
    df = pd.read_csv(path)
    required = ["sample_id", *COLUMNS, "target"]
    if set(required) - set(df):
        raise ValueError("Missing required columns")
    df = df[required]
    if not np.isfinite(df.to_numpy(dtype=float)).all() or not df.sample_id.is_unique:
        raise ValueError("Non-finite values or duplicate sample_id")
    if set(df.target) != {0, 1} or df.target.value_counts().min() < 5:
        raise ValueError("Need both classes and enough rows for stratification")
    for name, low, high in [
        ("current_delinquency", 1, 8),
        ("max_delinquency", 1, 8),
        ("months_in_delinquency", 1, 5),
        ("months_without_payment", 0, 5),
    ]:
        if not (df[name].between(low, high) & df[name].mod(1).eq(0)).all():
            raise ValueError(f"Invalid {name}")
    if (
        df.credit_limit.le(0).any()
        or df.max_delinquency.lt(df.current_delinquency).any()
        or df[["last_payment_amount", "mean_payment_amount", "payment_to_credit_limit"]]
        .lt(0)
        .any()
        .any()
    ):
        raise ValueError("Invalid credit limit, status or payments")
    train, rest = train_test_split(
        df, test_size=0.3, stratify=df.target, random_state=SEED
    )
    val, test = train_test_split(
        rest, test_size=0.5, stratify=rest.target, random_state=SEED
    )
    if any(part.target.nunique() != 2 for part in (train, val, test)):
        raise ValueError("Too few examples in a split")
    if len(set(train.sample_id) | set(val.sample_id) | set(test.sample_id)) != len(df):
        raise ValueError("Overlapping samples")
    return train, val, test


def train(df, dummy=False):
    models = (
        {"dummy": DummyClassifier(strategy="prior")}
        if dummy
        else {
            "baseline": make_pipeline(
                StandardScaler(), LogisticRegression(random_state=SEED, max_iter=500)
            ),
            "candidate": CatBoostClassifier(
                iterations=200,
                depth=5,
                learning_rate=0.05,
                random_seed=SEED,
                thread_count=2,
                verbose=False,
                allow_writing_files=False,
            ),
        }
    )
    return {k: m.fit(df[COLUMNS], df.target) for k, m in models.items()}


def score(model, df, threshold=None):
    y = df.target
    p = model.predict_proba(df[COLUMNS])[:, 1]
    if threshold is None:
        a, b, t = metrics.precision_recall_curve(y, p)
        threshold = float(t[np.argmax((2 * a * b / np.maximum(a + b, 1e-15))[:-1])])
    pred = (p >= threshold).astype(int)
    auc = metrics.roc_auc_score(y, p)
    report = dict(
        auc=float(auc),
        gini=float(2 * auc - 1),
        ap=float(metrics.average_precision_score(y, p)),
        precision=float(metrics.precision_score(y, pred, zero_division=0)),
        recall=float(metrics.recall_score(y, pred)),
        f1=float(metrics.f1_score(y, pred)),
        matrix=metrics.confusion_matrix(y, pred).tolist(),
        threshold=threshold,
    )
    errors = df.assign(probability=p, prediction=pred).loc[y != pred]
    return report, errors.groupby("prediction").head(1).to_dict("records")


def check_eval(train, test):
    cases = [json.loads(line) for line in EVAL.read_text().splitlines()]
    held = test.set_index("sample_id")
    for case in cases:
        if case["category"] != "ordinary":
            continue
        key = case["sample_id"]
        if (
            key in train.sample_id.values
            or key not in held.index
            or (
                held.loc[key, "target"] != case["expected"]
                or held.loc[key, COLUMNS].to_dict() != case["input"]
            )
        ):
            raise ValueError(
                "Eval incompatible with split. Run python -m pipeline.make_eval and commit new eval hash"
            )
    return cases


def controls(model, threshold, cases):
    results = []
    for case in cases:
        try:
            row = Features.model_validate(case["input"]).model_dump()
        except ValidationError:
            actual = 422
            probability = None
        else:
            probability = float(model.predict_proba(pd.DataFrame([row]))[0, 1])
            actual = int(probability >= threshold)
        passed = (
            probability is not None
            if case["expected"] == "valid"
            else actual == case["expected"]
        )
        results.append(
            dict(id=case["id"], actual=actual, probability=probability, passed=passed)
        )
    return results


def gate(auc):
    return MIN_AUC <= auc <= 1
