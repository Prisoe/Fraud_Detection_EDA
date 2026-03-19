"""
invoke_endpoint.py
==================
Client for the fraud-detection SageMaker real-time endpoint.

Usage:
    from src.invoke_endpoint import FraudDetectionClient

    client = FraudDetectionClient(region="us-east-1")

    # Single transaction
    result = client.predict([[v1, v2, ..., v28, amount]])
    print(result)
    # {"predictions": [0], "probabilities": [0.021], "threshold": 0.0615, "n_flagged": 0}

    # Batch
    result = client.predict([row1, row2, row3])
"""

import json
import boto3
import numpy as np
import pandas as pd
from typing import Union

ENDPOINT_NAME  = "fraud-detection-endpoint"
EXPECTED_FEATURES = 29   # V1-V28 + Amount (Time dropped)
CONTENT_TYPE   = "application/json"


class FraudDetectionClient:
    """Thin wrapper around the SageMaker runtime invoke_endpoint API."""

    def __init__(
        self,
        endpoint_name: str = ENDPOINT_NAME,
        region: str = "us-east-1",
    ):
        self.endpoint_name = endpoint_name
        self.runtime = boto3.client("sagemaker-runtime", region_name=region)

    def predict(
        self,
        X: Union[list, np.ndarray, pd.DataFrame],
    ) -> dict:
        """
        Invoke the endpoint with one or more transactions.

        Parameters
        ----------
        X : array-like of shape (n_transactions, 29)
            Each row: [V1, V2, ..., V28, Amount]
            Note: Time column must be excluded. Amount should be raw (endpoint
            was trained on RobustScaler-transformed Amount, but the pipeline
            handles this — pass raw Amount here only if calling the local model
            directly; the endpoint expects pre-scaled input).

        Returns
        -------
        dict with keys:
            predictions   : list[int]   — 0 (legit) or 1 (fraud)
            probabilities : list[float] — P(fraud) for each row
            threshold     : float       — decision threshold used
            n_flagged     : int         — number flagged as fraud
        """
        if isinstance(X, pd.DataFrame):
            X = X.values.tolist()
        elif isinstance(X, np.ndarray):
            X = X.tolist()

        # Validate shape
        if not isinstance(X[0], list):
            X = [X]  # single row → batch of 1

        n_features = len(X[0])
        if n_features != EXPECTED_FEATURES:
            raise ValueError(
                f"Expected {EXPECTED_FEATURES} features (V1-V28 + Amount). "
                f"Got {n_features}. Make sure Time is excluded."
            )

        payload = json.dumps({"instances": X})

        response = self.runtime.invoke_endpoint(
            EndpointName=self.endpoint_name,
            ContentType=CONTENT_TYPE,
            Accept=CONTENT_TYPE,
            Body=payload,
        )

        result = json.loads(response["Body"].read())
        return result

    def predict_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Predict on a DataFrame and return results as new columns.
        Expects columns V1-V28 + Amount (no Time, no Class/label).
        """
        feature_cols = [f"V{i}" for i in range(1, 29)] + ["Amount"]
        missing = set(feature_cols) - set(df.columns)
        if missing:
            raise ValueError(f"Missing columns: {missing}")

        result  = self.predict(df[feature_cols].values.tolist())
        out     = df.copy()
        out["fraud_prediction"] = result["predictions"]
        out["fraud_probability"] = result["probabilities"]
        out["threshold_used"]   = result["threshold"]
        return out


# ── Quick test (run directly)
if __name__ == "__main__":
    client = FraudDetectionClient()

    # Legit-looking transaction (first row of creditcard.csv)
    legit = [[-1.3598, -0.0728, 2.5363, 1.3781, -0.3383, 0.4624, 0.2396,
               0.0987,  0.3638,  0.0908, -0.5516, -0.6178, -0.9913, -0.3111,
               1.4681, -0.4704,  0.2080,  0.0258,  0.4036,  0.2514, -0.0183,
               0.2778, -0.1105,  0.0669,  0.1286, -0.1891,  0.1336, -0.0211, 149.62]]

    # Fraud-like transaction (V14 strongly negative, V4 positive)
    fraud = [[0.0, 0.0, 0.0, 5.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -3.8,
              0.0, -9.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
              0.0, 0.0, 0.0, 0.0, 1.0]]

    print("Legit transaction:")
    print(client.predict(legit))

    print("\nFraud-like transaction:")
    print(client.predict(fraud))
