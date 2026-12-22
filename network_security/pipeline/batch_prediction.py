import os
import sys
from pathlib import Path

import pandas as pd

from network_security.constants.training_pipeline import (
    FINAL_MODEL_DIR,
    MODEL_FILE_NAME,
    PREPROCESSOR_FILE_NAME,
    TARGET_COLUMN,
)
from network_security.exception.exception import NetworkSecurityException
from network_security.logging.logger import logging
from network_security.utils.main_utils.utils import load_object
from network_security.utils.ml_utils.model.estimator import NetworkModel


class BatchPredictor:
    """Runs batch inference over CSV files using the trained NetworkModel bundle."""

    def __init__(
        self,
        model_path: str | None = None,
        preprocessor_path: str | None = None,
    ):
        self.model_path = model_path or os.path.join(FINAL_MODEL_DIR, MODEL_FILE_NAME)
        self.preprocessor_path = preprocessor_path or os.path.join(
            FINAL_MODEL_DIR, PREPROCESSOR_FILE_NAME
        )
        self.network_model = self._load_model()

    def _load_model(self) -> NetworkModel:
        preprocessor = load_object(self.preprocessor_path)
        model = load_object(self.model_path)
        return NetworkModel(preprocessor=preprocessor, model=model)

    def predict_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        try:
            features = df.drop(columns=[TARGET_COLUMN], errors="ignore")
            preds = self.network_model.predict(features)
            result = df.copy()
            result["predicted_label"] = preds.astype(int)
            result["prediction_name"] = result["predicted_label"].map(
                {1: "Legitimate", 0: "Phishing"}
            )
            if hasattr(self.network_model.model, "predict_proba"):
                probs = self.network_model.predict_proba(features)[:, 1]
                result["legitimate_probability"] = probs.round(4)
                result["phishing_probability"] = (1.0 - probs).round(4)
            return result
        except Exception as e:
            raise NetworkSecurityException(e, sys) from e

    def predict_csv(self, input_csv: str | Path, output_csv: str | Path | None = None) -> pd.DataFrame:
        try:
            df = pd.read_csv(input_csv)
            result = self.predict_dataframe(df)
            if output_csv is not None:
                output_path = Path(output_csv)
                output_path.parent.mkdir(parents=True, exist_ok=True)
                result.to_csv(output_path, index=False)
                logging.info("Saved batch predictions (%d rows) to %s", len(result), output_path)
            return result
        except Exception as e:
            raise NetworkSecurityException(e, sys) from e


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python -m network_security.pipeline.batch_prediction <input.csv> [output.csv]")
    in_path = sys.argv[1]
    out_path = sys.argv[2] if len(sys.argv) > 2 else "prediction_output/batch_predictions.csv"
    predictor = BatchPredictor()
    predictor.predict_csv(in_path, out_path)
