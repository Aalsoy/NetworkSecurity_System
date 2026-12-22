import pandas as pd
import pytest

from network_security.components.data_validation import DataValidation
from network_security.entity.artifact_entity import DataIngestionArtifact
from network_security.entity.config_entity import DataValidationConfig, TrainingPipelineConfig
from network_security.exception.exception import NetworkSecurityException


def _sample_df(rows: int = 40, seed: int = 42) -> pd.DataFrame:
    df = pd.read_csv("Network_Data/phisingData.csv").sample(n=rows, random_state=seed)
    return df.reset_index(drop=True)


def test_validate_number_and_names_of_columns(tmp_path):
    pipeline_cfg = TrainingPipelineConfig()
    pipeline_cfg.artifact_dir = str(tmp_path / "artifacts")
    val_cfg = DataValidationConfig(pipeline_cfg)
    dummy_artifact = DataIngestionArtifact(trained_file_path="", test_file_path="")
    validator = DataValidation(dummy_artifact, val_cfg)

    df = _sample_df(20)
    assert validator.validate_number_of_columns(df) is True
    names_ok, missing, extra = validator.validate_column_names(df)
    assert names_ok is True
    assert missing == []
    assert extra == []

    dropped = df.drop(columns=["SSLfinal_State"])
    assert validator.validate_number_of_columns(dropped) is False
    names_ok, missing, extra = validator.validate_column_names(dropped)
    assert names_ok is False
    assert missing == ["SSLfinal_State"]


def test_detect_dataset_drift_returns_bool(tmp_path):
    pipeline_cfg = TrainingPipelineConfig()
    pipeline_cfg.artifact_dir = str(tmp_path / "artifacts")
    val_cfg = DataValidationConfig(pipeline_cfg)
    dummy_artifact = DataIngestionArtifact(trained_file_path="", test_file_path="")
    validator = DataValidation(dummy_artifact, val_cfg)

    base_df = _sample_df(100, seed=1)
    assert validator.detect_dataset_drift(base_df, base_df.copy()) is True

    shifted_df = base_df.copy()
    shifted_df["SSLfinal_State"] = 999
    assert validator.detect_dataset_drift(base_df, shifted_df) is False


def test_initiate_data_validation_rejects_bad_schema(tmp_path):
    train_path = tmp_path / "train.csv"
    test_path = tmp_path / "test.csv"
    df = _sample_df(30)
    df.drop(columns=["Result"]).to_csv(train_path, index=False)
    df.to_csv(test_path, index=False)

    pipeline_cfg = TrainingPipelineConfig()
    pipeline_cfg.artifact_dir = str(tmp_path / "artifacts")
    val_cfg = DataValidationConfig(pipeline_cfg)
    artifact = DataIngestionArtifact(trained_file_path=str(train_path), test_file_path=str(test_path))
    validator = DataValidation(artifact, val_cfg)

    with pytest.raises(NetworkSecurityException):
        validator.initiate_data_validation()


def test_initiate_data_validation_writes_validated_paths(tmp_path):
    train_path = tmp_path / "train.csv"
    test_path = tmp_path / "test.csv"
    df = _sample_df(60)
    df.iloc[:40].to_csv(train_path, index=False)
    df.iloc[40:].to_csv(test_path, index=False)

    pipeline_cfg = TrainingPipelineConfig()
    pipeline_cfg.artifact_dir = str(tmp_path / "artifacts")
    val_cfg = DataValidationConfig(pipeline_cfg)
    artifact = DataIngestionArtifact(trained_file_path=str(train_path), test_file_path=str(test_path))
    validator = DataValidation(artifact, val_cfg)

    val_artifact = validator.initiate_data_validation()
    assert isinstance(val_artifact.validation_status, bool)
    assert val_artifact.valid_train_file_path == val_cfg.valid_train_file_path
    assert val_artifact.valid_test_file_path == val_cfg.valid_test_file_path
