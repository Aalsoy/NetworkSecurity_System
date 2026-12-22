import os
import sys
from typing import Any

import numpy as np
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from network_security.entity.artifact_entity import (
    ClassificationMetricArtifact,
    DataTransformationArtifact,
    ModelTrainerArtifact,
)
from network_security.entity.config_entity import ModelTrainerConfig
from network_security.exception.exception import NetworkSecurityException
from network_security.logging.logger import logging
from network_security.utils.main_utils.utils import (
    evaluate_models,
    load_numpy_array_data,
    load_object,
    save_json,
    save_object,
)
from network_security.utils.ml_utils.metric.classification_metric import get_classification_score
from network_security.utils.ml_utils.model.estimator import NetworkModel

try:
    import mlflow
    import mlflow.sklearn
except ImportError:
    mlflow = None


class ModelTrainer:
    def __init__(
        self,
        model_trainer_config: ModelTrainerConfig,
        data_transformation_artifact: DataTransformationArtifact,
    ):
        self.model_trainer_config = model_trainer_config
        self.data_transformation_artifact = data_transformation_artifact

    @staticmethod
    def _configure_mlflow() -> bool:
        """Configure MLflow from environment variables; defaults to local file store."""
        if mlflow is None:
            logging.warning("mlflow is not installed; skipping experiment tracking.")
            return False

        tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
        if tracking_uri:
            try:
                mlflow.set_tracking_uri(tracking_uri)
                mlflow.set_registry_uri(tracking_uri)
                mlflow.set_experiment("network-security-phishing")
                return True
            except Exception as exc:
                logging.warning(
                    "Remote MLflow tracking (%s) unavailable (%s); falling back to local ./mlruns.",
                    tracking_uri,
                    exc,
                )

        try:
            mlflow.set_tracking_uri("sqlite:///mlflow.db")
            mlflow.set_experiment("network-security-phishing")
            return True
        except Exception as exc:
            logging.warning("Local MLflow initialization failed (%s); skipping tracking.", exc)
            return False

    def _log_model_run(
        self,
        model_name: str,
        estimator: Any,
        best_params: dict[str, Any],
        cv_score: float,
        train_metrics: dict[str, float | None],
        test_metrics: dict[str, float | None],
        is_best: bool = False,
    ) -> None:
        if mlflow is None:
            return
        try:
            with mlflow.start_run(run_name=model_name):
                mlflow.set_tag("model_name", model_name)
                mlflow.set_tag("is_best_model", str(is_best))
                mlflow.log_params(best_params)
                mlflow.log_metric("cv_f1", cv_score)
                for key, value in train_metrics.items():
                    if value is not None:
                        mlflow.log_metric(f"train_{key}", value)
                for key, value in test_metrics.items():
                    if value is not None:
                        mlflow.log_metric(f"test_{key}", value)
                if is_best:
                    mlflow.sklearn.log_model(estimator, name="model")
        except Exception as exc:
            logging.warning("MLflow logging failed for %s: %s", model_name, exc)

    def train_model(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
    ) -> ModelTrainerArtifact:
        rs = self.model_trainer_config.random_state

        models: dict[str, Any] = {
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=rs),
            "Decision Tree": DecisionTreeClassifier(random_state=rs),
            "Random Forest": RandomForestClassifier(random_state=rs, n_jobs=-1),
            "Extra Trees": ExtraTreesClassifier(random_state=rs, n_jobs=-1),
            "Gradient Boosting": GradientBoostingClassifier(random_state=rs),
            "AdaBoost": AdaBoostClassifier(random_state=rs),
        }
        params: dict[str, dict[str, Any]] = {
            "Logistic Regression": {"C": [0.1, 1.0, 10.0]},
            "Decision Tree": {
                "criterion": ["gini", "entropy"],
                "max_depth": [None, 10, 20],
            },
            "Random Forest": {
                "n_estimators": [100, 200],
                "max_depth": [None, 20],
            },
            "Extra Trees": {
                "n_estimators": [100, 200],
                "max_depth": [None, 20],
            },
            "Gradient Boosting": {
                "learning_rate": [0.05, 0.1],
                "n_estimators": [100, 200],
                "max_depth": [3, 5],
            },
            "AdaBoost": {
                "learning_rate": [0.1, 0.5, 1.0],
                "n_estimators": [50, 100],
            },
        }

        evaluation_results = evaluate_models(
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            models=models,
            param=params,
            cv_splits=3,
            scoring="f1",
            random_state=rs,
        )

        # Select best model by cross-validated F1 score to avoid overfitting on the test set.
        best_model_name = max(
            evaluation_results.keys(),
            key=lambda name: evaluation_results[name]["cv_score"],
        )
        best_result = evaluation_results[best_model_name]
        best_model = best_result["estimator"]

        tracking_enabled = self._configure_mlflow()
        if tracking_enabled:
            for name, res in evaluation_results.items():
                self._log_model_run(
                    model_name=name,
                    estimator=res["estimator"],
                    best_params=res["best_params"],
                    cv_score=res["cv_score"],
                    train_metrics=res["train_metrics"],
                    test_metrics=res["test_metrics"],
                    is_best=(name == best_model_name),
                )

        y_train_pred = best_model.predict(X_train)
        y_test_pred = best_model.predict(X_test)
        y_train_proba = best_model.predict_proba(X_train)[:, 1] if hasattr(best_model, "predict_proba") else None
        y_test_proba = best_model.predict_proba(X_test)[:, 1] if hasattr(best_model, "predict_proba") else None

        train_metric: ClassificationMetricArtifact = get_classification_score(
            y_true=y_train, y_pred=y_train_pred, y_proba=y_train_proba
        )
        test_metric: ClassificationMetricArtifact = get_classification_score(
            y_true=y_test, y_pred=y_test_pred, y_proba=y_test_proba
        )

        if test_metric.f1_score < self.model_trainer_config.expected_accuracy:
            raise ValueError(
                f"Best model ({best_model_name}) test F1={test_metric.f1_score:.4f} "
                f"is below expected threshold {self.model_trainer_config.expected_accuracy:.4f}."
            )

        generalization_gap = train_metric.f1_score - test_metric.f1_score
        if generalization_gap > self.model_trainer_config.overfitting_underfitting_threshold:
            logging.warning(
                "Potential overfitting detected for %s: train_f1=%.4f, test_f1=%.4f (gap=%.4f)",
                best_model_name,
                train_metric.f1_score,
                test_metric.f1_score,
                generalization_gap,
            )

        preprocessor = load_object(
            file_path=self.data_transformation_artifact.transformed_object_file_path
        )
        network_model = NetworkModel(preprocessor=preprocessor, model=best_model)

        save_object(self.model_trainer_config.trained_model_file_path, network_model)
        save_object(self.model_trainer_config.final_model_file_path, best_model)

        report_payload = {
            "best_model": best_model_name,
            "selection_metric": "cv_f1",
            "best_params": best_result["best_params"],
            "generalization_gap_f1": round(generalization_gap, 4),
            "models": {
                name: {
                    "best_params": res["best_params"],
                    "cv_f1": round(res["cv_score"], 4),
                    "train_metrics": {
                        k: round(v, 4) if v is not None else None
                        for k, v in res["train_metrics"].items()
                    },
                    "test_metrics": {
                        k: round(v, 4) if v is not None else None
                        for k, v in res["test_metrics"].items()
                    },
                }
                for name, res in evaluation_results.items()
            },
        }
        save_json(self.model_trainer_config.final_report_file_path, report_payload)

        artifact = ModelTrainerArtifact(
            model_name=best_model_name,
            trained_model_file_path=self.model_trainer_config.trained_model_file_path,
            model_report_file_path=self.model_trainer_config.final_report_file_path,
            train_metric_artifact=train_metric,
            test_metric_artifact=test_metric,
        )
        logging.info("Model trainer artifact: %s", artifact)
        return artifact

    def initiate_model_trainer(self) -> ModelTrainerArtifact:
        try:
            train_arr = load_numpy_array_data(
                self.data_transformation_artifact.transformed_train_file_path
            )
            test_arr = load_numpy_array_data(
                self.data_transformation_artifact.transformed_test_file_path
            )
            x_train, y_train, x_test, y_test = (
                train_arr[:, :-1],
                train_arr[:, -1],
                test_arr[:, :-1],
                test_arr[:, -1],
            )
            return self.train_model(x_train, y_train, x_test, y_test)
        except Exception as e:
            raise NetworkSecurityException(e, sys) from e
