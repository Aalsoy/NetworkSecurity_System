import os
import sys

import certifi
import numpy as np
import pandas as pd
import pymongo
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split

from network_security.constants.training_pipeline import TARGET_COLUMN
from network_security.entity.artifact_entity import DataIngestionArtifact
from network_security.entity.config_entity import DataIngestionConfig
from network_security.exception.exception import NetworkSecurityException
from network_security.logging.logger import logging

load_dotenv()


class DataIngestion:
    def __init__(self, data_ingestion_config: DataIngestionConfig):
        self.data_ingestion_config = data_ingestion_config

    def export_collection_as_dataframe(self) -> pd.DataFrame:
        """Load dataset from MongoDB when available/requested, otherwise from local CSV."""
        try:
            data_source = os.getenv("DATA_SOURCE", "auto").lower()
            mongo_db_url = os.getenv("MONGO_DB_URL")
            raw_path = self.data_ingestion_config.raw_data_file_path
            df: pd.DataFrame | None = None

            if data_source in ("auto", "mongodb") and mongo_db_url:
                database_name = self.data_ingestion_config.database_name
                collection_name = self.data_ingestion_config.collection_name
                logging.info(
                    "Loading data from MongoDB database=%s collection=%s",
                    database_name,
                    collection_name,
                )
                try:
                    with pymongo.MongoClient(
                        mongo_db_url,
                        tlsCAFile=certifi.where(),
                        serverSelectionTimeoutMS=5000,
                    ) as client:
                        client.admin.command("ping")
                        collection = client[database_name][collection_name]
                        records = list(collection.find())
                        if not records:
                            raise ValueError(
                                f"MongoDB collection {database_name}.{collection_name} is empty."
                            )
                        df = pd.DataFrame(records)
                except Exception as mongo_exc:
                    if data_source == "mongodb":
                        raise
                    logging.warning(
                        "MongoDB unavailable (%s); falling back to local CSV: %s",
                        mongo_exc,
                        raw_path,
                    )

            if df is None:
                logging.info("Loading dataset from local CSV: %s", raw_path)
                if not os.path.exists(raw_path):
                    raise FileNotFoundError(f"Local raw data file not found: {raw_path}")
                df = pd.read_csv(raw_path)

            if "_id" in df.columns:
                df = df.drop(columns=["_id"])

            df = df.replace({"na": np.nan})
            logging.info("Loaded dataframe with shape %s", df.shape)
            return df
        except Exception as e:
            raise NetworkSecurityException(e, sys) from e

    def export_data_into_feature_store(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        try:
            feature_store_file_path = self.data_ingestion_config.feature_store_file_path
            os.makedirs(os.path.dirname(feature_store_file_path), exist_ok=True)
            dataframe.to_csv(feature_store_file_path, index=False, header=True)
            logging.info("Saved feature store data to %s", feature_store_file_path)
            return dataframe
        except Exception as e:
            raise NetworkSecurityException(e, sys) from e

    def split_data_as_train_test(self, dataframe: pd.DataFrame) -> None:
        try:
            stratify = dataframe[TARGET_COLUMN] if TARGET_COLUMN in dataframe.columns else None
            train_set, test_set = train_test_split(
                dataframe,
                test_size=self.data_ingestion_config.train_test_split_ratio,
                random_state=self.data_ingestion_config.random_state,
                stratify=stratify,
            )

            dir_path = os.path.dirname(self.data_ingestion_config.training_file_path)
            os.makedirs(dir_path, exist_ok=True)

            train_set.to_csv(self.data_ingestion_config.training_file_path, index=False, header=True)
            test_set.to_csv(self.data_ingestion_config.testing_file_path, index=False, header=True)
            logging.info(
                "Performed stratified train/test split: train=%s, test=%s",
                train_set.shape,
                test_set.shape,
            )
        except Exception as e:
            raise NetworkSecurityException(e, sys) from e

    def initiate_data_ingestion(self) -> DataIngestionArtifact:
        try:
            dataframe = self.export_collection_as_dataframe()
            dataframe = self.export_data_into_feature_store(dataframe)
            self.split_data_as_train_test(dataframe)
            return DataIngestionArtifact(
                trained_file_path=self.data_ingestion_config.training_file_path,
                test_file_path=self.data_ingestion_config.testing_file_path,
            )
        except Exception as e:
            raise NetworkSecurityException(e, sys) from e
