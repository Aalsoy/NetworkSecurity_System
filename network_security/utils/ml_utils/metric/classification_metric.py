import sys
from typing import Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from network_security.entity.artifact_entity import ClassificationMetricArtifact
from network_security.exception.exception import NetworkSecurityException


def get_classification_score(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
) -> ClassificationMetricArtifact:
    try:
        model_f1 = float(f1_score(y_true, y_pred, zero_division=0))
        model_precision = float(precision_score(y_true, y_pred, zero_division=0))
        model_recall = float(recall_score(y_true, y_pred, zero_division=0))
        model_accuracy = float(accuracy_score(y_true, y_pred))

        model_roc_auc: Optional[float] = None
        model_pr_auc: Optional[float] = None
        if y_proba is not None and len(np.unique(y_true)) == 2:
            model_roc_auc = float(roc_auc_score(y_true, y_proba))
            model_pr_auc = float(average_precision_score(y_true, y_proba))

        return ClassificationMetricArtifact(
            f1_score=model_f1,
            precision_score=model_precision,
            recall_score=model_recall,
            accuracy_score=model_accuracy,
            roc_auc_score=model_roc_auc,
            pr_auc_score=model_pr_auc,
        )
    except Exception as e:
        raise NetworkSecurityException(e, sys) from e
