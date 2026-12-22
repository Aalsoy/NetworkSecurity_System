import json
import os
import sys
from pathlib import Path

import certifi
import pandas as pd
import pymongo
from dotenv import load_dotenv

from network_security.constants.training_pipeline import (
    DATA_INGESTION_COLLECTION_NAME,
    DATA_INGESTION_DATABASE_NAME,
    RAW_DATA_FILE_PATH,
)
from network_security.exception.exception import NetworkSecurityException
from network_security.logging.logger import logging

load_dotenv()


class NetworkDataExtract:
    def csv_to_json(self, file_path: str | Path) -> list[dict]:
        """Load a CSV file and convert rows to a list of JSON-serializable dicts."""
        try:
            data = pd.read_csv(file_path).reset_index(drop=True)
            return json.loads(data.to_json(orient="records"))
        except Exception as e:
            raise NetworkSecurityException(e, sys) from e

    def insert_data_to_mongodb(
        self,
        records: list[dict],
        database: str,
        collection: str,
        mongo_db_url: str | None = None,
    ) -> int:
        """Insert records into MongoDB Atlas/local instance and return inserted count."""
        try:
            url = mongo_db_url or os.getenv("MONGO_DB_URL")
            if not url:
                raise ValueError("MONGO_DB_URL environment variable is not set.")

            with pymongo.MongoClient(url, tlsCAFile=certifi.where()) as client:
                col = client[database][collection]
                result = col.insert_many(records)
                logging.info("Inserted %d records into %s.%s", len(result.inserted_ids), database, collection)
                return len(result.inserted_ids)
        except Exception as e:
            raise NetworkSecurityException(e, sys) from e


if __name__ == "__main__":
    extractor = NetworkDataExtract()
    records = extractor.csv_to_json(RAW_DATA_FILE_PATH)
    count = extractor.insert_data_to_mongodb(
        records=records,
        database=DATA_INGESTION_DATABASE_NAME,
        collection=DATA_INGESTION_COLLECTION_NAME,
    )
    print(f"Successfully inserted {count} records into MongoDB.")
