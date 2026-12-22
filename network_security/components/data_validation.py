import os
import sys

import pandas as pd
from scipy.stats import ks_2samp

from network_security.constants.training_pipeline import SCHEMA_FILE_PATH
from network_security.entity.artifact_entity import DataIngestionArtifact, DataValidationArtifact
from network_security.entity.config_entity import DataValidationConfig
from network_security.exception.exception import NetworkSecurityException
from network_security.logging.logger import logging
from network_security.utils.main_utils.utils import read_yaml_file, write_yaml_file


class DataValidation:
    def __init__(
        self,
        data_ingestion_artifact: DataIngestionArtifact,
        data_validation_config: DataValidationConfig,
    ):
        try:
            self.data_ingestion_artifact = data_ingestion_artifact
            self.data_validation_config = data_validation_config
            self._schema_config = read_yaml_file(SCHEMA_FILE_PATH)
        except Exception as e:
            raise NetworkSecurityException(e, sys) from e

    @staticmethod
    def read_data(file_path: str) -> pd.DataFrame:
        try:
            return pd.read_csv(file_path)
        except Exception as e:
            raise NetworkSecurityException(e, sys) from e

    def _expected_columns(self) -> list[str]:
        columns_spec = self._schema_config.get("columns", [])
        expected: list[str] = []
        for entry in columns_spec:
            if isinstance(entry, dict):
                expected.extend(col.strip() for col in entry.keys())
            elif isinstance(entry, str):
                expected.append(entry.strip())
        return expected

    def validate_number_of_columns(self, dataframe: pd.DataFrame) -> bool:
        try:
            expected_columns = self._expected_columns()
            actual_columns = list(dataframe.columns)
            logging.info(
                "Schema expects %d columns; dataframe has %d columns",
                len(expected_columns),
                len(actual_columns),
            )
            return len(actual_columns) == len(expected_columns)
        except Exception as e:
            raise NetworkSecurityException(e, sys) from e

    def validate_column_names(self, dataframe: pd.DataFrame) -> tuple[bool, list[str], list[str]]:
        expected_set = set(self._expected_columns())
        actual_set = set(dataframe.columns)
        missing = sorted(expected_set - actual_set)
        extra = sorted(actual_set - expected_set)
        return (len(missing) == 0 and len(extra) == 0), missing, extra

    def detect_dataset_drift(
        self,
        base_df: pd.DataFrame,
        current_df: pd.DataFrame,
        threshold: float | None = None,
    ) -> bool:
        """Run two-sample KS test per column. Returns True if no drift is detected."""
        try:
            p_threshold = (
                threshold if threshold is not None else self.data_validation_config.drift_threshold
            )
            no_drift = True
            report: dict[str, dict[str, float | bool]] = {}

            for column in base_df.columns:
                if column not in current_df.columns:
                    continue
                d1 = base_df[column].dropna()
                d2 = current_df[column].dropna()
                if len(d1) == 0 or len(d2) == 0:
                    continue

                ks_result = ks_2samp(d1, d2)
                drift_detected = bool(ks_result.pvalue < p_threshold)
                if drift_detected:
                    no_drift = False

                report[column] = {
                    "ks_statistic": float(ks_result.statistic),
                    "p_value": float(ks_result.pvalue),
                    "drift_status": drift_detected,
                }

            drift_report_file_path = self.data_validation_config.drift_report_file_path
            write_yaml_file(file_path=drift_report_file_path, content=report, replace=True)
            logging.info(
                "Saved drift report to %s (no_drift=%s, threshold=%.3f)",
                drift_report_file_path,
                no_drift,
                p_threshold,
            )
            return no_drift
        except Exception as e:
            raise NetworkSecurityException(e, sys) from e

    def initiate_data_validation(self) -> DataValidationArtifact:
        try:
            train_df = self.read_data(self.data_ingestion_artifact.trained_file_path)
            test_df = self.read_data(self.data_ingestion_artifact.test_file_path)

            errors: list[str] = []
            for split_name, df in (("train", train_df), ("test", test_df)):
                if not self.validate_number_of_columns(df):
                    errors.append(
                        f"{split_name} dataframe column count mismatch "
                        f"(expected {len(self._expected_columns())}, got {len(df.columns)})."
                    )
                names_ok, missing, extra = self.validate_column_names(df)
                if not names_ok:
                    errors.append(
                        f"{split_name} dataframe schema mismatch (missing={missing}, extra={extra})."
                    )

            if errors:
                raise ValueError(" | ".join(errors))

            no_drift = self.detect_dataset_drift(base_df=train_df, current_df=test_df)

            os.makedirs(
                os.path.dirname(self.data_validation_config.valid_train_file_path),
                exist_ok=True,
            )
            train_df.to_csv(
                self.data_validation_config.valid_train_file_path, index=False, header=True
            )
            test_df.to_csv(
                self.data_validation_config.valid_test_file_path, index=False, header=True
            )

            return DataValidationArtifact(
                validation_status=no_drift,
                valid_train_file_path=self.data_validation_config.valid_train_file_path,
                valid_test_file_path=self.data_validation_config.valid_test_file_path,
                invalid_train_file_path=None,
                invalid_test_file_path=None,
                drift_report_file_path=self.data_validation_config.drift_report_file_path,
            )
        except Exception as e:
            raise NetworkSecurityException(e, sys) from e
