"""FastAPI server for the ML-based Network Intrusion Detection System (NIDS)."""

import json
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.schemas import BatchPredictResponse, PredictRequest, PredictResponse
from src.config import (
    METRICS_PATH,
    SAMPLE_CSV_PATH,
    SAMPLE_PRESETS,
)
from src.data_loader import read_nsl_kdd_bytes
from src.predict import models_available, predict_batch, predict_single

APP_DIR = Path(__file__).resolve().parent

app = FastAPI(
    title="NIDS — ML Network Intrusion Detection System",
    description="Predicts network intrusions using scikit-learn models trained on Kaggle NSL-KDD.",
    version="1.0.0",
)

app.mount("/static", StaticFiles(directory=str(APP_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(APP_DIR / "templates"))


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "models_ready": models_available(),
            "metrics_ready": METRICS_PATH.exists(),
            "sample_ready": SAMPLE_CSV_PATH.exists(),
        },
    )


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "models_ready": models_available(),
        "metrics_ready": METRICS_PATH.exists(),
        "sample_ready": SAMPLE_CSV_PATH.exists(),
    }


@app.get("/api/presets")
async def get_presets():
    return {"presets": SAMPLE_PRESETS}


@app.get("/api/metrics")
async def get_metrics():
    if not METRICS_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail=(
                "Training metrics not found yet. "
                "Place NSL-KDD files in data/raw/ and run: python -m src.train"
            ),
        )
    with METRICS_PATH.open("r", encoding="utf-8") as f:
        return JSONResponse(content=json.load(f))


@app.get("/api/sample-csv")
async def download_sample_csv():
    if not SAMPLE_CSV_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="Sample CSV not generated yet. Run: python -m src.train",
        )
    return FileResponse(
        path=str(SAMPLE_CSV_PATH),
        media_type="text/csv",
        filename="sample_nslkdd_test.csv",
    )


@app.post("/api/predict", response_model=PredictResponse)
async def api_predict(payload: PredictRequest):
    if not models_available():
        raise HTTPException(
            status_code=503,
            detail=(
                "Trained models not found. "
                "Place KDDTrain+.txt in data/raw/ and run: python -m src.train"
            ),
        )
    try:
        result = predict_single(payload.features)
        return PredictResponse(**result)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {exc}") from exc


@app.post("/api/predict-batch", response_model=BatchPredictResponse)
async def api_predict_batch(file: UploadFile = File(...)):
    if not models_available():
        raise HTTPException(
            status_code=503,
            detail=(
                "Trained models not found. "
                "Place KDDTrain+.txt in data/raw/ and run: python -m src.train"
            ),
        )
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        df = read_nsl_kdd_bytes(content, filename=file.filename or "upload.csv")
        result = predict_batch(df)
        return BatchPredictResponse(**result)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {exc}") from exc
