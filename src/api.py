
from contextlib import asynccontextmanager
import logging
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field
from sklearn.pipeline import Pipeline


class Listing(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    accommodates: int = Field(ge=1)
    bathrooms: float | None = Field(default=None, ge=0)
    bedrooms: float | None = Field(default=None, ge=0)
    beds: float | None = Field(default=None, ge=0)
    minimum_nights: float | None = Field(default=None, ge=1)
    neighbourhood_cleansed: str = Field(min_length=1)
    property_type: str = Field(min_length=1)
    room_type: str = Field(min_length=1)


class Prediction(BaseModel):
    prediction: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = Path(os.getenv("MODEL_PATH", "/models/model.pkl"))
    # Only load the trusted artifact produced by our training container.
    with path.open("rb") as stream:
        model = pickle.load(stream)
    if not isinstance(model, Pipeline):
        raise TypeError("model.pkl must contain an sklearn Pipeline")
    app.state.model = model
    logging.getLogger("uvicorn.error").info("Loaded Pipeline from %s", path)
    yield
    del app.state.model


app = FastAPI(title="Housing price prediction", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=Prediction)
def predict(listing: Listing, request: Request):
    row = listing.model_dump()
    # pandas can infer an object column for None in a one-row request.
    # Explicit np.nan matches the numeric imputer used during training.
    row = {key: np.nan if value is None else value for key, value in row.items()}
    prediction = float(request.app.state.model.predict(pd.DataFrame([row]))[0])
    if not np.isfinite(prediction):
        raise HTTPException(status_code=500, detail="Model returned a non-finite prediction")
    return Prediction(prediction=prediction)
