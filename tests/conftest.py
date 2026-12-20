import pandas as pd
import pytest

from src.train import FEATURES, build_pipeline


@pytest.fixture
def small_frame():
    return pd.DataFrame(
        [
            {
                "listing_id": str(i),
                "snapshot_date": "2026-03-21",
                "latitude": 51.50 + i * 0.001,
                "longitude": -0.10 + i * 0.001,
                "accommodates": 1 + i % 4,
                "bathrooms": None if i == 2 else 1.0 + i % 2,
                "bedrooms": 1.0 + i % 3,
                "beds": None if i == 4 else 1.0 + i % 2,
                "minimum_nights": 1.0 + i % 5,
                "neighbourhood_cleansed": "North" if i % 2 else "South",
                "property_type": "Flat" if i % 3 else "House",
                "room_type": "Entire home/apt" if i % 2 else "Private room",
                "price": 80.0 + i * 12.0,
            }
            for i in range(10)
        ]
    )


@pytest.fixture
def fitted_pipeline(small_frame):
    model = build_pipeline()
    model.fit(small_frame[FEATURES], small_frame["price"])
    return model
