import sys

from network_security.exception.exception import NetworkSecurityException
from network_security.logging.logger import logging
from network_security.pipeline.training_pipeline import TrainingPipeline


def main() -> None:
    try:
        pipeline = TrainingPipeline()
        artifact = pipeline.run_pipeline()
        logging.info("Pipeline finished successfully.")
        print(
            f"Best Model: {artifact.model_name}\n"
            f"Test F1: {artifact.test_metric_artifact.f1_score:.4f}\n"
            f"Test Precision: {artifact.test_metric_artifact.precision_score:.4f}\n"
            f"Test Recall: {artifact.test_metric_artifact.recall_score:.4f}\n"
            f"Test Accuracy: {artifact.test_metric_artifact.accuracy_score:.4f}\n"
            f"Test ROC-AUC: {artifact.test_metric_artifact.roc_auc_score:.4f}\n"
            f"Report saved to: {artifact.model_report_file_path}"
        )
    except Exception as e:
        raise NetworkSecurityException(e, sys) from e


if __name__ == "__main__":
    main()
