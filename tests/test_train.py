from io import BytesIO

import numpy as np
import pandas as pd
import pickle

from src import train


def test_load_and_prepare_data_from_s3(monkeypatch, small_frame):
    duplicate = small_frame.iloc[[0]]
    csv_bytes = pd.concat([small_frame, duplicate]).to_csv(index=False).encode()

    class FakeS3:
        def get_object(self, *, Bucket, Key):
            assert Bucket == "test-bucket"
            assert Key == "prepared/test.csv"
            return {"Body": BytesIO(csv_bytes)}

    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    monkeypatch.setenv("S3_KEY", "prepared/test.csv")
    monkeypatch.setattr(train.boto3, "client", lambda *args, **kwargs: FakeS3())

    loaded = train.load_data()
    prepared = train.prepare_data(loaded)

    assert len(loaded) == len(small_frame) + 1
    assert len(prepared) == len(small_frame)
    assert prepared["listing_id"].nunique() == len(small_frame)


def test_pipeline_transforms_and_predicts_one_value_per_row(fitted_pipeline, small_frame):
    predictions = fitted_pipeline.predict(small_frame[train.FEATURES])

    assert predictions.shape == (len(small_frame),)
    assert np.isfinite(predictions).all()


def test_saved_pipeline_has_same_predictions(tmp_path, fitted_pipeline, small_frame):
    features = small_frame[train.FEATURES]
    expected = fitted_pipeline.predict(features)
    model_path = tmp_path / "artifacts" / "model.pkl"

    train.save_model(fitted_pipeline, model_path, features, expected)

    assert model_path.is_file()
    with model_path.open("rb") as stream:
        loaded = pickle.load(stream)
    np.testing.assert_allclose(loaded.predict(features), expected)
