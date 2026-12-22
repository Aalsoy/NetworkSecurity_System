import io

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

import app as api_module
from network_security.constants.training_pipeline import TARGET_COLUMN
from network_security.utils.ml_utils.model.estimator import NetworkModel


@pytest.fixture()
def client():
    df = pd.read_csv("Network_Data/phisingData.csv").sample(n=120, random_state=42)
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN].replace(-1, 0).astype(int)

    preprocessor = Pipeline([("imputer", SimpleImputer(strategy="most_frequent"))]).fit(X)
    clf = LogisticRegression(max_iter=500, random_state=42).fit(preprocessor.transform(X), y)

    with TestClient(api_module.app) as test_client:
        api_module.app.state.feature_columns = list(X.columns)
        api_module.app.state.network_model = NetworkModel(preprocessor=preprocessor, model=clf)
        api_module.app.state.model_report = {
            "best_model": "Logistic Regression",
            "models": {
                "Logistic Regression": {
                    "test_metrics": {
                        "f1_score": 0.91,
                        "precision_score": 0.9,
                        "recall_score": 0.92,
                        "accuracy_score": 0.9,
                        "roc_auc_score": 0.95,
                    }
                }
            },
        }
        yield test_client


def _sample_features() -> dict[str, int]:
    df = pd.read_csv("valid_data/test.csv")
    return {k: int(v) for k, v in df.iloc[0].to_dict().items()}


def test_health_and_home(client):
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["model_loaded"] is True

    home = client.get("/")
    assert home.status_code == 200
    assert "Phishing URL Detection" in home.text


def test_model_info(client):
    res = client.get("/model-info")
    assert res.status_code == 200
    assert res.json()["best_model"] == "Logistic Regression"


def test_predict_single_valid_and_invalid(client):
    valid_res = client.post("/predict", json={"features": _sample_features()})
    assert valid_res.status_code == 200
    body = valid_res.json()
    assert body["prediction"] in (0, 1)
    assert body["label"] in ("Phishing", "Legitimate")
    assert 0.0 <= body["phishing_probability"] <= 1.0

    bad_features = _sample_features()
    bad_features.pop("SSLfinal_State")
    bad_res = client.post("/predict", json={"features": bad_features})
    assert bad_res.status_code == 422


def test_predict_batch_formats(client):
    csv_bytes = open("valid_data/test.csv", "rb").read()

    json_res = client.post(
        "/predict/batch?format=json",
        files={"file": ("test.csv", io.BytesIO(csv_bytes), "text/csv")},
    )
    assert json_res.status_code == 200
    assert json_res.json()["count"] == 12

    csv_res = client.post(
        "/predict/batch?format=csv",
        files={"file": ("test.csv", io.BytesIO(csv_bytes), "text/csv")},
    )
    assert csv_res.status_code == 200
    assert "text/csv" in csv_res.headers["content-type"]

    html_res = client.post(
        "/predict/batch?format=html",
        files={"file": ("test.csv", io.BytesIO(csv_bytes), "text/csv")},
    )
    assert html_res.status_code == 200
    assert "Batch Prediction Results" in html_res.text


def test_predict_batch_rejects_non_csv(client):
    res = client.post(
        "/predict/batch",
        files={"file": ("notes.txt", io.BytesIO(b"hello"), "text/plain")},
    )
    assert res.status_code == 400
