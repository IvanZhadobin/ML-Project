import json
import logging
import os
import pickle
from pathlib import Path

import boto3
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

NUMERIC_FEATURES = [
    "latitude", "longitude", "accommodates", "bathrooms",
    "bedrooms", "beds", "minimum_nights",
]
CATEGORICAL_FEATURES = ["neighbourhood_cleansed", "property_type", "room_type"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
LOGGER = logging.getLogger(__name__)


def load_data():
    client = boto3.client(
        "s3",
        endpoint_url=os.getenv("S3_ENDPOINT_URL", "https://storage.yandexcloud.net"),
        region_name=os.getenv("AWS_DEFAULT_REGION", "ru-central1"),
    )
    response = client.get_object(
        Bucket=os.getenv("S3_BUCKET", "mlops26-course-bucket"),
        Key=os.getenv("S3_KEY", "prepared/listings.csv"),
    )
    with response["Body"] as body:
        return pd.read_csv(body, dtype={"listing_id": "string"})


def prepare_data(frame):
    required = FEATURES + ["listing_id", "snapshot_date", "price"]
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    data = frame.drop_duplicates().reset_index(drop=True).copy()
    if data.empty or data["listing_id"].isna().any():
        raise ValueError("Data must be nonempty and listing_id must not be missing")
    if data.duplicated(["listing_id", "snapshot_date"]).any():
        raise ValueError("Conflicting rows for the same listing_id and snapshot_date")
    for name in NUMERIC_FEATURES + ["price"]:
        data[name] = pd.to_numeric(data[name], errors="raise")
    if not np.isfinite(data["price"]).all() or (data["price"] <= 0).any():
        raise ValueError("Prices must be finite and positive")
    if np.isinf(data[NUMERIC_FEATURES].to_numpy(dtype=float)).any():
        raise ValueError("Numeric features must not contain infinity")
    if data["listing_id"].nunique() < 2:
        raise ValueError("At least two unique listings are required")
    return data


def build_pipeline():
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ])
    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", RandomForestRegressor(
            n_estimators=200, min_samples_leaf=3, random_state=42, n_jobs=-1,
        )),
    ])


def train(data):
    X, y = data[FEATURES], data["price"]
    groups = data["listing_id"]
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))
    if set(groups.iloc[train_idx]) & set(groups.iloc[test_idx]):
        raise ValueError("Train and test listings overlap")
    model = build_pipeline()
    model.fit(X.iloc[train_idx], y.iloc[train_idx])
    predictions = model.predict(X.iloc[test_idx])
    metrics = {
        "MAE": float(mean_absolute_error(y.iloc[test_idx], predictions)),
        "RMSE": float(np.sqrt(mean_squared_error(y.iloc[test_idx], predictions))),
        "R2": float(r2_score(y.iloc[test_idx], predictions)),
        "train_rows": len(train_idx),
        "test_rows": len(test_idx),
    }
    return model, metrics, X.iloc[test_idx], predictions


def save_model(model, path, X_test, expected_predictions):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        with temporary.open("wb") as stream:
            pickle.dump(model, stream, protocol=pickle.HIGHEST_PROTOCOL)
        with temporary.open("rb") as stream:
            restored = pickle.load(stream)
        np.testing.assert_allclose(
            restored.predict(X_test), expected_predictions, rtol=1e-10, atol=1e-10,
        )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    raw = load_data()
    data = prepare_data(raw)
    LOGGER.info("Loaded %d rows; %d remain after deduplication", len(raw), len(data))
    model, metrics, X_test, predictions = train(data)
    LOGGER.info("Test metrics: %s", json.dumps(metrics, ensure_ascii=False))
    model_path = Path(os.getenv("MODEL_PATH", "/models/model.pkl"))
    save_model(model, model_path, X_test, predictions)
    LOGGER.info("Saved Pipeline to %s; reload predictions verified", model_path)


if __name__ == "__main__":
    main()
