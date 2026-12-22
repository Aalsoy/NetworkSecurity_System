import sys

from network_security.cloud.s3_syncer import S3Sync
from network_security.components.data_ingestion import DataIngestion
from network_security.components.data_transformation import DataTransformation
from network_security.components.data_validation import DataValidation
from network_security.components.model_trainer import ModelTrainer
from network_security.constants.training_pipeline import ENABLE_S3_SYNC, TRAINING_BUCKET_NAME
from network_security.entity.artifact_entity import (
    DataIngestionArtifact,
    DataTransformationArtifact,
    DataValidationArtifact,
    ModelTrainerArtifact,
)
from network_security.entity.config_entity import (
    DataIngestionConfig,
    DataTransformationConfig,
    DataValidationConfig,
    ModelTrainerConfig,
    TrainingPipelineConfig,
)
from network_security.exception.exception import NetworkSecurityException
from network_security.logging.logger import logging


class TrainingPipeline:
    def __init__(self):
        self.training_pipeline_config = TrainingPipelineConfig()
        self.s3_sync = S3Sync()

    def start_data_ingestion(self) -> DataIngestionArtifact:
        try:
            config = DataIngestionConfig(training_pipeline_config=self.training_pipeline_config)
            logging.info("Starting data ingestion")
            artifact = DataIngestion(data_ingestion_config=config).initiate_data_ingestion()
            logging.info("Data ingestion completed: %s", artifact)
            return artifact
        except Exception as e:
            raise NetworkSecurityException(e, sys) from e

    def start_data_validation(
        self, data_ingestion_artifact: DataIngestionArtifact
    ) -> DataValidationArtifact:
        try:
            config = DataValidationConfig(training_pipeline_config=self.training_pipeline_config)
            logging.info("Starting data validation")
            artifact = DataValidation(
                data_ingestion_artifact=data_ingestion_artifact,
                data_validation_config=config,
            ).initiate_data_validation()
            logging.info("Data validation completed: %s", artifact)
            return artifact
        except Exception as e:
            raise NetworkSecurityException(e, sys) from e

    def start_data_transformation(
        self, data_validation_artifact: DataValidationArtifact
    ) -> DataTransformationArtifact:
        try:
            config = DataTransformationConfig(
                training_pipeline_config=self.training_pipeline_config
            )
            logging.info("Starting data transformation")
            artifact = DataTransformation(
                data_validation_artifact=data_validation_artifact,
                data_transformation_config=config,
            ).initiate_data_transformation()
            logging.info("Data transformation completed: %s", artifact)
            return artifact
        except Exception as e:
            raise NetworkSecurityException(e, sys) from e

    def start_model_trainer(
        self, data_transformation_artifact: DataTransformationArtifact
    ) -> ModelTrainerArtifact:
        try:
            config = ModelTrainerConfig(training_pipeline_config=self.training_pipeline_config)
            logging.info("Starting model training")
            artifact = ModelTrainer(
                model_trainer_config=config,
                data_transformation_artifact=data_transformation_artifact,
            ).initiate_model_trainer()
            logging.info("Model training completed: %s", artifact)
            return artifact
        except Exception as e:
            raise NetworkSecurityException(e, sys) from e

    def sync_artifact_dir_to_s3(self) -> None:
        try:
            aws_bucket_url = (
                f"s3://{TRAINING_BUCKET_NAME}/artifact/{self.training_pipeline_config.timestamp}"
            )
            self.s3_sync.sync_folder_to_s3(
                folder=self.training_pipeline_config.artifact_dir,
                aws_bucket_url=aws_bucket_url,
            )
        except Exception as e:
            raise NetworkSecurityException(e, sys) from e

    def sync_saved_model_dir_to_s3(self) -> None:
        try:
            aws_bucket_url = (
                f"s3://{TRAINING_BUCKET_NAME}/final_model/{self.training_pipeline_config.timestamp}"
            )
            self.s3_sync.sync_folder_to_s3(
                folder=self.training_pipeline_config.model_dir,
                aws_bucket_url=aws_bucket_url,
            )
        except Exception as e:
            raise NetworkSecurityException(e, sys) from e

    def run_pipeline(self) -> ModelTrainerArtifact:
        try:
            ingestion_artifact = self.start_data_ingestion()
            validation_artifact = self.start_data_validation(ingestion_artifact)
            transformation_artifact = self.start_data_transformation(validation_artifact)
            trainer_artifact = self.start_model_trainer(transformation_artifact)

            if ENABLE_S3_SYNC and TRAINING_BUCKET_NAME:
                self.sync_artifact_dir_to_s3()
                self.sync_saved_model_dir_to_s3()
            else:
                logging.info("S3 sync disabled (set ENABLE_S3_SYNC=true and TRAINING_BUCKET_NAME to enable).")

            return trainer_artifact
        except Exception as e:
            raise NetworkSecurityException(e, sys) from e
