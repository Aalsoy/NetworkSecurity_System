import json
import os
import pickle
import sys
from typing import Any

import numpy as np
import yaml
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from network_security.exception.exception import NetworkSecurityException
from network_security.logging.logger import logging


def read_yaml_file(file_path: str) -> dict:
    try:
        with open(file_path, "rb") as yaml_file:
            return yaml.safe_load(yaml_file)
    except Exception as e:
        raise NetworkSecurityException(e, sys) from e


def write_yaml_file(file_path: str, content: object, replace: bool = False) -> None:
    try:
        if replace and os.path.exists(file_path):
            os.remove(file_path)
        dir_path = os.path.dirname(file_path)
        if dir_path:
            os.makedirs(dir_path, exist_ok=True)
        with open(file_path, "w", encoding="utf-8") as file:
            yaml.safe_dump(content, file, sort_keys=False)
    except Exception as e:
        raise NetworkSecurityException(e, sys) from e


def save_json(file_path: str, content: dict[str, Any]) -> None:
    try:
        dir_path = os.path.dirname(file_path)
        if dir_path:
            os.makedirs(dir_path, exist_ok=True)
        with open(file_path, "w", encoding="utf-8") as file:
            json.dump(content, file, indent=2)
    except Exception as e:
        raise NetworkSecurityException(e, sys) from e


def read_json(file_path: str) -> dict[str, Any]:
    try:
        with open(file_path, "r", encoding="utf-8") as file:
            return json.load(file)
    except Exception as e:
        raise NetworkSecurityException(e, sys) from e


def save_numpy_array_data(file_path: str, array: np.ndarray) -> None:
    try:
        dir_path = os.path.dirname(file_path)
        if dir_path:
            os.makedirs(dir_path, exist_ok=True)
        with open(file_path, "wb") as file_obj:
            np.save(file_obj, array)
    except Exception as e:
        raise NetworkSecurityException(e, sys) from e


def load_numpy_array_data(file_path: str) -> np.ndarray:
    try:
        with open(file_path, "rb") as file_obj:
            return np.load(file_obj)
    except Exception as e:
        raise NetworkSecurityException(e, sys) from e


def save_object(file_path: str, obj: object) -> None:
    try:
        dir_path = os.path.dirname(file_path)
        if dir_path:
            os.makedirs(dir_path, exist_ok=True)
        with open(file_path, "wb") as file_obj:
            pickle.dump(obj, file_obj)
        logging.info("Saved object to %s", file_path)
    except Exception as e:
        raise NetworkSecurityException(e, sys) from e


def load_object(file_path: str) -> object:
    try:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"The file does not exist: {file_path}")
        with open(file_path, "rb") as file_obj:
            return pickle.load(file_obj)
    except Exception as e:
        raise NetworkSecurityException(e, sys) from e


def _get_positive_probabilities(model: Any, X: np.ndarray) -> np.ndarray | None:
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        if proba.ndim == 2 and proba.shape[1] >= 2:
            return proba[:, 1]
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return None


def evaluate_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    models: dict[str, Any],
    param: dict[str, dict[str, Any]],
    cv_splits: int = 3,
    scoring: str = "f1",
    random_state: int = 42,
) -> dict[str, dict[str, Any]]:
    """Run stratified GridSearchCV for each classifier and return metrics and best estimators."""
    try:
        results: dict[str, dict[str, Any]] = {}
        cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)

        for name, model in models.items():
            grid_params = param.get(name, {})
            logging.info("Tuning model: %s", name)

            gs = GridSearchCV(
                estimator=model,
                param_grid=grid_params,
                cv=cv,
                scoring=scoring,
                n_jobs=-1,
                refit=True,
            )
            gs.fit(X_train, y_train)
            best_estimator = gs.best_estimator_

            y_train_pred = best_estimator.predict(X_train)
            y_test_pred = best_estimator.predict(X_test)
            y_train_proba = _get_positive_probabilities(best_estimator, X_train)
            y_test_proba = _get_positive_probabilities(best_estimator, X_test)

            train_metrics = {
                "f1_score": float(f1_score(y_train, y_train_pred, zero_division=0)),
                "precision_score": float(precision_score(y_train, y_train_pred, zero_division=0)),
                "recall_score": float(recall_score(y_train, y_train_pred, zero_division=0)),
                "accuracy_score": float(accuracy_score(y_train, y_train_pred)),
                "roc_auc_score": (
                    float(roc_auc_score(y_train, y_train_proba))
                    if y_train_proba is not None
                    else None
                ),
                "pr_auc_score": (
                    float(average_precision_score(y_train, y_train_proba))
                    if y_train_proba is not None
                    else None
                ),
            }
            test_metrics = {
                "f1_score": float(f1_score(y_test, y_test_pred, zero_division=0)),
                "precision_score": float(precision_score(y_test, y_test_pred, zero_division=0)),
                "recall_score": float(recall_score(y_test, y_test_pred, zero_division=0)),
                "accuracy_score": float(accuracy_score(y_test, y_test_pred)),
                "roc_auc_score": (
                    float(roc_auc_score(y_test, y_test_proba))
                    if y_test_proba is not None
                    else None
                ),
                "pr_auc_score": (
                    float(average_precision_score(y_test, y_test_proba))
                    if y_test_proba is not None
                    else None
                ),
            }

            results[name] = {
                "estimator": best_estimator,
                "best_params": gs.best_params_,
                "cv_score": float(gs.best_score_),
                "train_metrics": train_metrics,
                "test_metrics": test_metrics,
            }
            logging.info(
                "%s | cv_%s=%.4f | test_f1=%.4f | test_roc_auc=%s",
                name,
                scoring,
                gs.best_score_,
                test_metrics["f1_score"],
                f"{test_metrics['roc_auc_score']:.4f}" if test_metrics["roc_auc_score"] is not None else "n/a",
            )

        return results
    except Exception as e:
        raise NetworkSecurityException(e, sys) from e
