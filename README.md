# NIDS — ML Network Intrusion Detection System

An end-to-end **Machine Learning-based Network Intrusion Detection System (NIDS)** trained on the **Kaggle NSL-KDD** dataset (`hassan06/nslkdd`). It detects malicious network traffic using scikit-learn classifiers and serves predictions through an interactive **dark-mode FastAPI web dashboard**.

---

## About the Project

Modern networks generate massive amounts of traffic, making manual threat monitoring impractical. This project uses supervised Machine Learning to automatically classify network connections as **Normal** or **Intrusion / Attack**, estimate attack probability and risk level, and present the results via a clean web interface.

### Key Features
- **Multi-Model Training & Comparison:** Trains and benchmarks 4 ML classifiers (**HistGradientBoosting**, **Random Forest**, **Decision Tree**, and **Logistic Regression**) and automatically selects the best model by weighted F1-score.
- **Dual Classification Modes:** Supports both **Binary** (`Normal` vs. `Attack`) and **Multi-class / Category** prediction (`Normal`, `DoS`, `Probe`, `R2L`, `U2R`, or `Anomaly`).
- **Interactive Web Dashboard (3 Tabs):**
  - **Single Prediction:** Test individual network connections using form inputs or one-click attack presets, with real-time verdict badges, risk levels, and probability bars.
  - **Batch CSV Analysis:** Upload headered CSVs, headerless NSL-KDD `.txt` files (41/42/43 columns), or ARFF files for bulk scoring, KPI summaries, filtering, and downloadable predicted CSVs.
  - **Model Analytics:** View model leaderboards, confusion matrix heatmap, and top 15 feature importances.
- **Pre-trained Models Included:** Ready to run immediately after cloning, or retrain anytime with new data.
- **Flexible Data Loader:** Automatically handles headered CSV, headerless `.txt`, and **ARFF** (`@relation` / `@attribute` / `@data`) formats.

---

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Language** | Python 3.10+ (tested on Python 3.15) |
| **Machine Learning** | `scikit-learn`, `numpy`, `pandas`, `joblib` |
| **Backend API** | `FastAPI`, `Uvicorn`, `Pydantic`, `python-multipart` |
| **Frontend UI** | HTML5, CSS3, Vanilla JavaScript, Jinja2 templates (no Node build required) |
| **Testing** | `pytest`, `httpx` |
| **Dataset** | NSL-KDD (`hassan06/nslkdd` from Kaggle) |

---

## Project Structure

```text
NIDS-Project/
├── app/
│   ├── __init__.py
│   ├── main.py                  # FastAPI server & REST API endpoints
│   ├── schemas.py               # Pydantic request/response models
│   ├── static/
│   │   ├── app.js               # Dashboard interactivity, uploads & charts
│   │   └── style.css            # Dark-mode cybersecurity UI styling
│   └── templates/
│       └── index.html           # Main web dashboard (3 tabs)
├── data/
│   ├── raw/
│   │   └── KDDTrain+.txt        # Kaggle NSL-KDD dataset (ARFF format)
│   └── samples/
│       └── sample_test.csv      # Sample CSV for instant batch upload testing
├── models/
│   ├── nids_binary.joblib       # Best trained binary classification pipeline
│   ├── nids_multiclass.joblib   # Best trained category classification pipeline
│   └── metrics.json             # Evaluation metrics, confusion matrix & feature importances
├── scripts/
│   └── download_data.py         # Optional Kaggle CLI dataset download helper
├── src/
│   ├── __init__.py
│   ├── config.py                # 41 NSL-KDD feature definitions, label maps & presets
│   ├── data_loader.py           # Loader for CSV, headerless TXT & ARFF datasets
│   ├── predict.py               # Reusable single & batch inference helpers
│   └── train.py                 # Training, comparison & model export pipeline
├── tests/
│   └── test_pipeline.py         # Automated unit & FastAPI endpoint tests
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Dependencies

All Python dependencies are listed in `requirements.txt`:

| Package | Version | Purpose |
| :--- | :--- | :--- |
| `pandas` | `>=2.2.0` | Data loading & manipulation |
| `numpy` | `>=1.26.0` | Numerical operations |
| `scikit-learn` | `>=1.5.0` | Preprocessing pipelines & ML classifiers |
| `joblib` | `>=1.4.0` | Saving & loading trained models |
| `fastapi` | `>=0.115.0` | REST API & web framework |
| `uvicorn[standard]` | `>=0.30.0` | ASGI server to run the web app |
| `python-multipart` | `>=0.0.12` | File upload support for batch CSV scoring |
| `jinja2` | `>=3.1.4` | HTML template rendering |
| `pytest` | `>=8.3.0` | Automated testing |
| `httpx` | `>=0.27.0` | Test client HTTP calls |

---

## How to Clone & Set Up

### 1. Clone the Repository
```bash
git clone https://github.com/tamilselvan-v07/NIDS-Project.git
cd NIDS-Project
```

### 2. (Optional) Create a Virtual Environment
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

> **Windows Tip:** If `python` opens the Microsoft Store alias, run commands using your installed Python path (for example: `& "C:\Users\tamil\AppData\Local\Python\bin\python.exe" -m pip install -r requirements.txt`), or disable the `python.exe` / `python3.exe` toggles in **Settings → Apps → Advanced app settings → App execution aliases**.

---

## Running the Web Dashboard

Start the FastAPI server:
```bash
uvicorn app.main:app --reload
```

Or on Windows with explicit Python path:
```powershell
& "C:\Users\tamil\AppData\Local\Python\bin\python.exe" -m uvicorn app.main:app --reload
```

Then open **http://127.0.0.1:8000** in your browser.

---

## Dataset & Retraining (Optional)

Pre-trained models are already included in `models/`. To retrain from scratch with the full Kaggle **NSL-KDD** dataset:

1. Download **NSL-KDD** from [Kaggle (`hassan06/nslkdd`)](https://www.kaggle.com/datasets/hassan06/nslkdd) and place `KDDTrain+.txt` and `KDDTest+.txt` in `data/raw/` (or place `kaggle.json` in `~/.kaggle/` and run `python scripts/download_data.py`).
2. Run the training pipeline:
   ```bash
   python -m src.train
   ```
This updates `models/nids_binary.joblib`, `models/nids_multiclass.joblib`, `models/metrics.json`, and `data/samples/sample_test.csv`.

---

## Model Performance

Trained on an 80/20 stratified split of the included NSL-KDD dataset (**18,035 train / 4,509 test rows**, 41 features):

| Task | Model | Accuracy | Precision | Recall | Weighted F1 | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Binary** | **HistGradientBoosting** *(Best)* | **98.82%** | **98.83%** | **99.10%** | **98.82%** | **0.9996** |
| Binary | Random Forest | 98.69% | 98.91% | 98.79% | 98.69% | 0.9994 |
| Binary | Decision Tree | 98.25% | 98.25% | 98.68% | 98.25% | 0.9860 |
| Binary | Logistic Regression | 94.72% | 95.26% | 95.48% | 94.72% | 0.9858 |
| **Category** | **Random Forest** *(Best)* | **98.69%** | **98.69%** | **98.69%** | **98.69%** | — |

Top predictive features include `src_bytes` (18.0%), `dst_bytes` (12.8%), `dst_host_srv_count` (8.7%), `service_http` (8.4%), and `dst_host_rerror_rate` (7.8%).

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Renders the interactive NIDS web dashboard |
| `GET` | `/api/health` | Returns server & model readiness status |
| `GET` | `/api/presets` | Returns realistic sample network connection presets |
| `GET` | `/api/metrics` | Returns training leaderboards, confusion matrices & feature importances |
| `GET` | `/api/sample-csv` | Downloads a sample CSV for testing batch prediction |
| `POST` | `/api/predict` | Predicts intrusion status for a single JSON feature dictionary |
| `POST` | `/api/predict-batch` | Scores an uploaded CSV/TXT/ARFF file and returns summary + CSV |

---

## Input Features (41 NSL-KDD Features)

- **Main Form Inputs (12):** `protocol_type`, `service`, `flag`, `duration`, `src_bytes`, `dst_bytes`, `logged_in`, `count`, `srv_count`, `serror_rate`, `rerror_rate`, `same_srv_rate`
- **Advanced Host & Security Inputs (20):** `hot`, `num_failed_logins`, `num_compromised`, `root_shell`, `num_root`, `num_file_creations`, `num_shells`, `diff_srv_rate`, `srv_serror_rate`, `srv_rerror_rate`, and 10 `dst_host_*` traffic rate metrics
- **Auto-Defaulted (9):** `land`, `wrong_fragment`, `urgent`, `su_attempted`, `num_access_files`, `num_outbound_cmds`, `is_host_login`, `is_guest_login`, `srv_diff_host_rate` (default to `0` when omitted in the single-prediction form)

---

## Running Tests

```bash
pytest tests/test_pipeline.py -v
```
