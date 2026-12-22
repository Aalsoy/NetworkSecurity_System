import os

import numpy as np

"""Common constants for the training and inference pipeline."""
TARGET_COLUMN = "Result"
PIPELINE_NAME: str = "NetworkSecurity"
ARTIFACT_DIR: str = "Artifacts"
FILE_NAME: str = "phisingData.csv"
RAW_DATA_FILE_PATH: str = os.path.join("Network_Data", FILE_NAME)

TRAIN_FILE_NAME: str = "train.csv"
TEST_FILE_NAME: str = "test.csv"

SCHEMA_FILE_PATH: str = os.path.join("data_schema", "schema.yml")

SAVED_MODEL_DIR: str = "saved_models"
FINAL_MODEL_DIR: str = "final_model"
MODEL_FILE_NAME: str = "model.pkl"
PREPROCESSOR_FILE_NAME: str = "preprocessor.pkl"
MODEL_REPORT_FILE_NAME: str = "model_report.json"

RANDOM_STATE: int = 42

"""Data Ingestion constants."""
DATA_INGESTION_COLLECTION_NAME: str = os.getenv("MONGO_COLLECTION_NAME", "NetworkData")
DATA_INGESTION_DATABASE_NAME: str = os.getenv("MONGO_DB_NAME", "network_security")
DATA_INGESTION_DIR_NAME: str = "data_ingestion"
DATA_INGESTION_FEATURE_STORE_DIR: str = "feature_store"
DATA_INGESTION_INGESTED_DIR: str = "ingested"
DATA_INGESTION_TRAIN_TEST_SPLIT_RATIO: float = 0.2

"""Data Validation constants."""
DATA_VALIDATION_DIR_NAME: str = "data_validation"
DATA_VALIDATION_VALID_DIR: str = "validated"
DATA_VALIDATION_INVALID_DIR: str = "invalid"
DATA_VALIDATION_DRIFT_REPORT_DIR: str = "drift_report"
DATA_VALIDATION_DRIFT_REPORT_FILE_NAME: str = "report.yml"
PREPROCESSING_OBJECT_FILE_NAME: str = "preprocessing.pkl"
DATA_VALIDATION_DRIFT_THRESHOLD: float = 0.05

"""Data Transformation constants."""
DATA_TRANSFORMATION_DIR_NAME: str = "data_transformation"
DATA_TRANSFORMATION_TRANSFORMED_DATA_DIR: str = "transformed"
DATA_TRANSFORMATION_TRANSFORMED_OBJECT_DIR: str = "transformed_object"

DATA_TRANSFORMATION_IMPUTER_PARAMS: dict = {
    "missing_values": np.nan,
    "strategy": "most_frequent",
}
DATA_TRANSFORMATION_TRAIN_FILE_PATH: str = "train.npy"
DATA_TRANSFORMATION_TEST_FILE_PATH: str = "test.npy"

"""Model Trainer constants."""
MODEL_TRAINER_DIR_NAME: str = "model_trainer"
MODEL_TRAINER_TRAINED_MODEL_DIR: str = "trained_model"
MODEL_TRAINER_TRAINED_MODEL_NAME: str = "model.pkl"
MODEL_TRAINER_EXPECTED_SCORE: float = 0.80
MODEL_TRAINER_OVERFITTING_UNDERFITTING_THRESHOLD: float = 0.08

"""Optional S3 sync settings."""
TRAINING_BUCKET_NAME: str = os.getenv("TRAINING_BUCKET_NAME", "")
ENABLE_S3_SYNC: bool = os.getenv("ENABLE_S3_SYNC", "false").lower() == "true"
