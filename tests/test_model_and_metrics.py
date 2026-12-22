from datetime import datetime

import numpy as np
import pandas as pd
import pytest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from network_security.entity.config_entity import TrainingPipelineConfig
from network_security.exception.exception import NetworkSecurityException
from network_security.utils.ml_utils.metric.classification_metric import get_classification_score
from network_security.utils.ml_utils.model.estimator import NetworkModel


def test_network_model_predict_and_proba():
    df = pd.DataFrame({"a": [1, 0, -1, 1, 0, -1], "b": [1, 1, -1, 0, -1, -1]})
    y = np.array([1, 1, 0, 1, 0, 0])

    preprocessor = Pipeline([("imputer", SimpleImputer(strategy="most_frequent"))]).fit(df)
    clf = LogisticRegression(random_state=42).fit(preprocessor.transform(df), y)
    model = NetworkModel(preprocessor=preprocessor, model=clf)

    # Reversed column order should still work cleanly.
    reordered = df[["b", "a"]]
    preds = model.predict(reordered)
    probs = model.predict_proba(reordered)
    assert preds.shape == (6,)
    assert probs.shape == (6, 2)
    assert np.allclose(probs.sum(axis=1), 1.0)


def test_network_model_raises_on_missing_columns():
    df = pd.DataFrame({"a": [1, 0], "b": [0, 1]})
    y = np.array([1, 0])
    preprocessor = Pipeline([("imputer", SimpleImputer(strategy="most_frequent"))]).fit(df)
    clf = LogisticRegression(random_state=42).fit(preprocessor.transform(df), y)
    model = NetworkModel(preprocessor=preprocessor, model=clf)

    with pytest.raises(NetworkSecurityException):
        model.predict(df[["a"]])


def test_classification_metrics_include_auc():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 0, 1, 1])
    y_proba = np.array([0.1, 0.2, 0.8, 0.9])

    metrics = get_classification_score(y_true, y_pred, y_proba=y_proba)
    assert metrics.f1_score == 1.0
    assert metrics.accuracy_score == 1.0
    assert metrics.roc_auc_score == 1.0
    assert metrics.pr_auc_score == 1.0


def test_exception_handles_missing_traceback():
    exc = NetworkSecurityException("standalone error")
    assert exc.line_number == -1
    assert "standalone error" in str(exc)


def test_training_pipeline_config_timestamp_not_frozen():
    t1 = TrainingPipelineConfig(timestamp=datetime(2026, 1, 1, 0, 0, 0))
    t2 = TrainingPipelineConfig(timestamp=datetime(2026, 1, 2, 0, 0, 0))
    assert t1.timestamp != t2.timestamp
    assert t1.artifact_dir != t2.artifact_dir
