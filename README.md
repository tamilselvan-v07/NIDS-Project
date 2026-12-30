# NIDS — ML Network Intrusion Detection System

An end-to-end **Network Intrusion Detection System (NIDS)** trained on the **Kaggle NSL-KDD** dataset (`hassan06/nslkdd`) with a dark-mode **FastAPI** web dashboard for single predictions, batch CSV scoring, and model analytics.

## 1. Setup

```powershell
cd NIDS
pip install -r requirements.txt
```

## 2. Add the Kaggle NSL-KDD Dataset

**Option A — Manual Download (recommended)**
1. Download **NSL-KDD** from Kaggle: `https://www.kaggle.com/datasets/hassan06/nslkdd`
2. Place `KDDTrain+.txt` and `KDDTest+.txt` inside `NIDS/data/raw/`.

**Option B — Kaggle CLI**
1. Place your API token at `%USERPROFILE%\.kaggle\kaggle.json`.
2. Run:
   ```powershell
   python scripts/download_data.py
   ```

## 3. Train & Evaluate ML Models

```powershell
python -m src.train
```

This compares **Logistic Regression**, **Decision Tree**, **Random Forest**, and **HistGradientBoosting** for both:
- **Binary** (`Normal` vs. `Attack`)
- **Multi-class** (`Normal`, `DoS`, `Probe`, `R2L`, `U2R`)

Saved outputs:
- `models/nids_binary.joblib`
- `models/nids_multiclass.joblib`
- `models/metrics.json`
- `data/samples/sample_test.csv` (balanced sample file for testing batch uploads)

## 4. Run the Web Dashboard

```powershell
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000` in your browser.

## 5. Run Tests

```powershell
pytest tests/test_pipeline.py -v
```
