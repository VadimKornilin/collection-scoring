import json
from unittest.mock import Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import main
from pipeline import run
from pipeline.model import COLUMNS, EVAL, gate, prepare

x = json.loads(EVAL.read_text().splitlines()[0])["input"]


@pytest.fixture
def api(monkeypatch):
    model = Mock()
    model.predict_proba.return_value = np.array([[0.4, 0.6]])
    monkeypatch.setattr(main, "load", lambda: (model, "7", 0.55))
    with TestClient(main.app) as client:
        yield client, model


def test_ready(api):
    client, _ = api
    assert client.get("/health").status_code == 200
    assert client.get("/version").json()["model_version"] == "7"
    response = client.post("/predict", json=x)
    y = response.json()
    assert y["request_id"] == response.headers["X-Request-ID"]
    assert 0 <= y["probability"] <= 1 and y["prediction"] == 1


def test_invalid(api):
    client, model = api
    assert client.post("/predict").status_code == 422
    for bad in [
        {},
        x | {"credit_limit": -1},
        x | {"target": 0},
        x | {"credit_limit": "DROP TABLE"},
    ]:
        assert client.post("/predict", json=bad).status_code == 422
    assert client.post("/predict", content=b"x" * 4097).status_code == 413
    chunks = iter([b"x" * 3000, b"x" * 1100])
    assert client.post("/predict", content=chunks).status_code == 413
    model.predict_proba.assert_not_called()


def test_unavailable(monkeypatch):
    monkeypatch.setattr(main, "load", Mock(side_effect=RuntimeError))
    with TestClient(main.app) as client:
        assert client.get("/health").status_code == 503
        assert client.post("/predict", json=x).status_code == 503


def test_gate(tmp_path, monkeypatch):
    assert gate(0.85) and not gate(0.84999)
    registry = Mock()
    monkeypatch.setattr(run, "MlflowClient", registry)
    (tmp_path / "report.json").write_text(
        json.dumps(
            {"selected": "dummy", "reports": {"dummy": {"validation": {"auc": 0.5}}}}
        )
    )
    with pytest.raises(SystemExit):
        run.execute("validate", tmp_path)
    with pytest.raises(SystemExit):
        run.execute("publish", tmp_path)
    registry.assert_not_called()
    assert not (tmp_path / "release.json").exists()


def test_split():
    assert not {"target", "sample_id"}.intersection(COLUMNS)
    assert list(map(len, prepare())) == [3106, 666, 666]


def test_file_registry_numeric_version(monkeypatch):
    client = Mock()
    client.get_model_version_by_alias.return_value.version = 2
    client.get_run.return_value.data.params = {"threshold": "0.25"}
    monkeypatch.setattr(main.mlflow, "MlflowClient", lambda: client)
    monkeypatch.setattr(main.mlflow, "sklearn", Mock())
    assert main.load()[1:] == ("2", 0.25)


def test_release_and_rollback(tmp_path, monkeypatch):
    client = Mock()
    client.search_registered_models.return_value = []
    aliases = {}
    client.get_registered_model.return_value.aliases = aliases

    def assign(name, alias, version):
        aliases[alias] = version

    client.set_registered_model_alias.side_effect = assign
    register = Mock(side_effect=[Mock(version="1"), Mock(version="2")])
    monkeypatch.setattr(run, "MlflowClient", lambda: client)
    monkeypatch.setattr(run.mlflow, "register_model", register)
    for selected in ("baseline", "candidate"):
        d = tmp_path / selected
        d.mkdir()
        reports = {
            key: dict(validation=dict(auc=0.9), run=key)
            for key in ("baseline", "candidate")
        }
        (d / "report.json").write_text(
            json.dumps(dict(selected=selected, reports=reports))
        )
        run.execute("validate", d)
        run.execute("publish", d)
        run.execute("publish", d)
        if selected == "baseline":
            assert aliases == {"champion": "1"}
            client.search_registered_models.return_value = [run.NAME]
    assert register.call_count == 2
    assert aliases == {"champion": "2", "previous": "1"}
    monkeypatch.setenv("MODEL_ALIAS", "previous")
    monkeypatch.setattr(main.mlflow, "MlflowClient", lambda: client)
    monkeypatch.setattr(main.mlflow, "sklearn", Mock())
    client.get_model_version_by_alias.return_value.version = aliases["previous"]
    client.get_run.return_value.data.params = {"threshold": "0.25"}
    assert main.load()[1:] == ("1", 0.25)
    client.get_model_version_by_alias.assert_called_once_with(run.NAME, "previous")


def test_reference_data():
    assert (
        run.digest(run.DATA)
        == "d7ff010420ff1933aa42bd1b89f4359906e2856d78b597b528145374886478a5"
    )
    train, _, test = prepare()
    assert len(run.check_eval(train, test)) == 15
    with pytest.raises(ValueError, match="Eval incompatible"):
        run.check_eval(test, train)


def test_monitor_without_predictions():
    from monitor import summarize

    assert summarize([])["error_rate"] is None
    result = summarize([dict(status=422, latency_ms=1, input_bytes=2)])
    assert result["mean_inference_ms"] is None and result["error_rate"] == 1
