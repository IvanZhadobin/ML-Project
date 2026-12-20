import pickle

import numpy as np
from fastapi.testclient import TestClient

from src.api import app
from src.train import FEATURES


def test_predict_endpoint_returns_prediction(tmp_path, monkeypatch, fitted_pipeline, small_frame):
    model_path = tmp_path / "model.pkl"
    with model_path.open("wb") as stream:
        pickle.dump(fitted_pipeline, stream)
    monkeypatch.setenv("MODEL_PATH", str(model_path))

    listing = small_frame.iloc[0][FEATURES].to_dict()
    listing["bathrooms"] = None

    with TestClient(app) as client:
        response = client.post("/predict", json=listing)

    assert response.status_code == 200
    assert set(response.json()) == {"prediction"}
    assert np.isfinite(response.json()["prediction"])
