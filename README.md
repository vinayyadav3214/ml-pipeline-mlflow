# End-to-End ML Pipeline with MLflow

A production-grade machine learning pipeline demonstrating experiment tracking, model registry, and REST API serving using **MLflow**, **scikit-learn**, and **FastAPI**.

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        ML Pipeline                              │
│                                                                 │
│  ┌──────────┐   ┌────────────────┐   ┌──────────────────────┐  │
│  │   Data   │──▶│    Feature     │──▶│    Model Training    │  │
│  │  Loader  │   │  Engineering   │   │   (3 families, grid) │  │
│  └──────────┘   └────────────────┘   └──────────┬───────────┘  │
│                                                  │              │
│                                                  ▼              │
│                                    ┌─────────────────────────┐  │
│                                    │    MLflow Tracking      │  │
│                                    │  • Params & Metrics     │  │
│                                    │  • Artifacts (plots)    │  │
│                                    │  • Model Signature      │  │
│                                    └──────────┬──────────────┘  │
│                                               │                 │
│                                               ▼                 │
│                                    ┌─────────────────────────┐  │
│                                    │    Model Registry       │  │
│                                    │  Staging → Production   │  │
│                                    └──────────┬──────────────┘  │
│                                               │                 │
│                                               ▼                 │
│                                    ┌─────────────────────────┐  │
│                                    │    FastAPI REST API     │  │
│                                    │  POST /predict          │  │
│                                    │  POST /predict/batch    │  │
│                                    │  GET  /health           │  │
│                                    └─────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

## Dataset

**California Housing** (sklearn built-in) — 20,640 rows, 8 features.
Target: median house value in blocks of California (in $100,000s).

| Feature | Description |
|---------|-------------|
| MedInc | Median income (10k USD) |
| HouseAge | Median house age |
| AveRooms | Average rooms per household |
| AveBedrms | Average bedrooms per household |
| Population | Block population |
| AveOccup | Average occupancy |
| Latitude | Geographic latitude |
| Longitude | Geographic longitude |

## Feature Engineering

- **Domain features**: rooms/household, bedrooms/room, log_population, income×rooms
- **Standardization**: `StandardScaler` zero-mean, unit-variance
- **Polynomial interactions**: degree-2 interaction terms
- **Feature selection**: `SelectKBest` with F-regression scoring (top-K features)

## Models Trained

| Family | Variants |
|--------|----------|
| ElasticNet | α ∈ {0.01, 0.1, 0.5, 1.0} × l1_ratio ∈ {0.1, 0.5, 0.9} |
| Random Forest | n_estimators ∈ {100, 200} × max_depth ∈ {5, 10, None} |
| Gradient Boosting | n_estimators ∈ {100, 200} × lr ∈ {0.05, 0.1} × depth ∈ {3, 5} |

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the full pipeline

```bash
# Full run (all hyperparameter combinations)
python pipeline.py

# Quick smoke-test with reduced grid
python pipeline.py --fast
```

### 3. Open MLflow UI

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Navigate to [http://localhost:5000](http://localhost:5000) to browse experiments, compare runs, and inspect the model registry.

### 4. Start the REST API

```bash
uvicorn api.app:app --host 0.0.0.0 --port 8000 --reload
```

### 5. Test the API

```bash
# Health check
curl http://localhost:8000/health

# Single prediction
curl -X POST http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{
    "MedInc": 3.87,
    "HouseAge": 29.0,
    "AveRooms": 5.4,
    "AveBedrms": 1.05,
    "Population": 1463.0,
    "AveOccup": 2.99,
    "Latitude": 34.2,
    "Longitude": -118.3
  }'

# Batch prediction
curl -X POST http://localhost:8000/predict/batch \
  -H 'Content-Type: application/json' \
  -d '[
    {"MedInc": 3.87, "HouseAge": 29.0, "AveRooms": 5.4, "AveBedrms": 1.05,
     "Population": 1463.0, "AveOccup": 2.99, "Latitude": 34.2, "Longitude": -118.3},
    {"MedInc": 8.30, "HouseAge": 15.0, "AveRooms": 6.2, "AveBedrms": 1.02,
     "Population": 2100.0, "AveOccup": 3.10, "Latitude": 37.8, "Longitude": -122.4}
  ]'

# Interactive API docs
open http://localhost:8000/docs
```

## Project Structure

```
ml-pipeline-mlflow/
├── config/
│   └── config.yaml            # All hyperparameters, paths, and API settings
├── src/
│   ├── data_loader.py         # Dataset loading and train/val/test split
│   ├── feature_engineering.py # Domain features + sklearn pipeline
│   ├── train.py               # MLflow run: params, metrics, artifacts
│   └── registry.py            # Model Registry: register, alias, promote
├── api/
│   └── app.py                 # FastAPI app — serves Production model
├── pipeline.py                # End-to-end orchestrator (main entry point)
├── requirements.txt
└── README.md
```

## MLflow Tracking Details

Each run logs:

**Parameters**
- Model hyperparameters (all `get_params()`)
- Feature pipeline configuration

**Metrics** (train / val / test)
- RMSE, MAE, R², MAPE

**Artifacts**
- `residuals_test.png` — residual scatter + histogram
- `predicted_vs_actual.png` — calibration plot
- `feature_importance.png` — top-20 importances (tree models)
- `model/` — serialized sklearn pipeline with MLflow signature

## Model Registry Workflow

```
Run A  ─┐
Run B  ─┼──▶  Register best run  ──▶  Staging  ──▶  Production
Run C  ─┘         (by RMSE)           alias          alias
```

On each pipeline run the challenger is compared against the current champion. The alias `Production` is re-pointed only if the challenger has a lower test RMSE.

## API Reference

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Liveness probe |
| `GET` | `/model-info` | Model version & metadata |
| `POST` | `/predict` | Single-row prediction |
| `POST` | `/predict/batch` | Batch predictions |
| `POST` | `/model/reload` | Hot-reload Production model |

Full interactive docs: [http://localhost:8000/docs](http://localhost:8000/docs)
