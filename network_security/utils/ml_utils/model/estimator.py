import sys
from typing import Any

import numpy as np
import pandas as pd

from network_security.exception.exception import NetworkSecurityException


class NetworkModel:
    """Bundles a fitted preprocessor and classifier for consistent inference."""

    def __init__(self, preprocessor: Any, model: Any):
        self.preprocessor = preprocessor
        self.model = model

    def _transform(self, x: pd.DataFrame | np.ndarray) -> np.ndarray:
        if isinstance(x, pd.DataFrame) and hasattr(self.preprocessor, "feature_names_in_"):
            expected_cols = list(self.preprocessor.feature_names_in_)
            missing_cols = [col for col in expected_cols if col not in x.columns]
            if missing_cols:
                raise ValueError(f"Missing required feature columns: {missing_cols}")
            x = x[expected_cols]
        return self.preprocessor.transform(x)

    def predict(self, x: pd.DataFrame | np.ndarray) -> np.ndarray:
        try:
            x_transformed = self._transform(x)
            return self.model.predict(x_transformed)
        except Exception as e:
            raise NetworkSecurityException(e, sys) from e

    def predict_proba(self, x: pd.DataFrame | np.ndarray) -> np.ndarray:
        try:
            if not hasattr(self.model, "predict_proba"):
                raise AttributeError(
                    f"Underlying model {type(self.model).__name__} does not support predict_proba."
                )
            x_transformed = self._transform(x)
            return self.model.predict_proba(x_transformed)
        except Exception as e:
            raise NetworkSecurityException(e, sys) from e
