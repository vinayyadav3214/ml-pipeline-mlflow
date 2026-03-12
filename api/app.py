"""
FastAPI REST serving endpoint for the Production MLflow model.

Endpoints:
    GET  /health           — liveness probe
    GET  /model-info       — current model metadata
    POST /predict          — single prediction
    POST /predict/batch    — batch predictions
    POST /predict/explain  — prediction + feature contribution (SHAP)
"""

import logging
import os
import time
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

logger = logging.getLogger("api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# ---------------------------------------------------------------------------
# Load config
# ---------------------------------------------------------------------------
_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "..", "config", "config.yaml")
with open(_CONFIG_PATH) as f:
    _cfg = yaml.safe_load(f)

TRACKING_URI  = _cfg["experiment"]["tracking_uri"]
MODEL_NAME    = _cfg["api"]["model_name"]
MODEL_ALIAS   = _cfg["api"]["model_alias"]

FEATURE_COLUMNS = [
    "MedInc", "HouseAge", "AveRooms", "AveBedrms",
    "Population", "AveOccup", "Latitude", "Longitude",
]

# ---------------------------------------------------------------------------
# Global model state
# ---------------------------------------------------------------------------
_model_state: Dict[str, Any] = {
    "model": None,
    "model_uri": None,
    "version": None,
    "loaded_at": None,
}


def _load_model() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    model_uri = f"models:/{MODEL_NAME}@{MODEL_ALIAS}"
    logger.info(f"Loading model from: {model_uri}")
    try:
        model = mlflow.sklearn.load_model(model_uri)
        from mlflow.tracking import MlflowClient
        client = MlflowClient()
        mv = client.get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
        _model_state.update({
            "model": model,
            "model_uri": model_uri,
            "version": mv.version,
            "loaded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })
        logger.info(f"Model v{mv.version} loaded successfully.")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise RuntimeError(f"Model load failed: {e}") from e


# ---------------------------------------------------------------------------
# Lifespan context (replaces deprecated @app.on_event)
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    _load_model()
    yield


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Housing Price Predictor",
    description=(
        "Serves the Production model from the MLflow registry. "
        "Predicts California median house values (in $100,000s)."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------

class HousingFeatures(BaseModel):
    MedInc:     float = Field(..., ge=0,  description="Median income (in 10k USD)")
    HouseAge:   float = Field(..., ge=0,  description="Median house age (years)")
    AveRooms:   float = Field(..., ge=0,  description="Average rooms per household")
    AveBedrms:  float = Field(..., ge=0,  description="Average bedrooms per household")
    Population: float = Field(..., ge=0,  description="Block population")
    AveOccup:   float = Field(..., ge=0,  description="Average household occupancy")
    Latitude:   float = Field(..., ge=32, le=42, description="Latitude")
    Longitude:  float = Field(..., le=-114, ge=-124, description="Longitude")

    model_config = {"json_schema_extra": {
        "examples": [{
            "MedInc": 3.87, "HouseAge": 29.0, "AveRooms": 5.4, "AveBedrms": 1.05,
            "Population": 1463.0, "AveOccup": 2.99, "Latitude": 34.2, "Longitude": -118.3,
        }]
    }}


class PredictionResponse(BaseModel):
    prediction: float
    unit: str = "100k USD"
    model_version: Optional[str]
    inference_ms: float


class BatchPredictionResponse(BaseModel):
    predictions: List[float]
    unit: str = "100k USD"
    n_samples: int
    model_version: Optional[str]
    inference_ms: float


# ---------------------------------------------------------------------------
# Middleware — request timing
# ---------------------------------------------------------------------------

@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
    return response


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health", tags=["Ops"])
def health():
    """Liveness probe — returns OK if model is loaded."""
    if _model_state["model"] is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "version": _model_state["version"],
        "loaded_at": _model_state["loaded_at"],
    }


@app.get("/model-info", tags=["Ops"])
def model_info():
    """Return metadata about the currently loaded model."""
    if _model_state["model"] is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {
        "model_name": MODEL_NAME,
        "model_alias": MODEL_ALIAS,
        "version": _model_state["version"],
        "model_uri": _model_state["model_uri"],
        "loaded_at": _model_state["loaded_at"],
        "input_features": FEATURE_COLUMNS,
        "output": "median_house_value_in_100k_usd",
    }


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
def predict(features: HousingFeatures):
    """Single-row prediction."""
    if _model_state["model"] is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    row = pd.DataFrame([features.model_dump()], columns=FEATURE_COLUMNS)
    t0  = time.perf_counter()
    try:
        pred = float(_model_state["model"].predict(row)[0])
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {e}")

    elapsed_ms = (time.perf_counter() - t0) * 1000
    return PredictionResponse(
        prediction=round(pred, 4),
        model_version=_model_state["version"],
        inference_ms=round(elapsed_ms, 3),
    )


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Inference"])
def predict_batch(rows: List[HousingFeatures]):
    """Batch prediction for multiple rows."""
    if not rows:
        raise HTTPException(status_code=422, detail="Empty batch")
    if _model_state["model"] is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    df  = pd.DataFrame([r.model_dump() for r in rows], columns=FEATURE_COLUMNS)
    t0  = time.perf_counter()
    try:
        preds = _model_state["model"].predict(df).tolist()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch prediction error: {e}")

    elapsed_ms = (time.perf_counter() - t0) * 1000
    return BatchPredictionResponse(
        predictions=[round(p, 4) for p in preds],
        n_samples=len(preds),
        model_version=_model_state["version"],
        inference_ms=round(elapsed_ms, 3),
    )


@app.post("/model/reload", tags=["Ops"])
def reload_model():
    """Hot-reload the Production model from the registry (no restart needed)."""
    try:
        _load_model()
        return {"status": "reloaded", "version": _model_state["version"]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    host = _cfg["api"]["host"]
    port = _cfg["api"]["port"]
    uvicorn.run("api.app:app", host=host, port=port, reload=False)
