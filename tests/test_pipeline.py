"""Automated tests for the NIDS data loader, inference pipeline, and FastAPI app."""

from fastapi.testclient import TestClient
import pandas as pd
import pytest

from app.main import app
from src.config import FEATURE_COLUMNS, SAMPLE_PRESETS
from src.data_loader import read_nsl_kdd_bytes
from src.predict import models_available

client = TestClient(app)


def test_home_page_loads():
    res = client.get("/")
    assert res.status_code == 200
    assert "NIDS" in res.text


def test_health_and_presets_endpoints():
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    presets = client.get("/api/presets")
    assert presets.status_code == 200
    assert "Normal HTTP" in presets.json()["presets"]


def test_data_loader_parses_headered_and_headerless_csv():
    row = {col: 0 for col in FEATURE_COLUMNS}
    row["protocol_type"] = "tcp"
    row["service"] = "http"
    row["flag"] = "SF"
    row["label"] = "normal"

    headered = pd.DataFrame([row]).to_csv(index=False).encode("utf-8")
    df1 = read_nsl_kdd_bytes(headered, "headered.csv")
    assert df1.shape[0] == 1
    assert df1.loc[0, "attack_category"] == "Normal"

    headerless = pd.DataFrame([row]).to_csv(index=False, header=False).encode("utf-8")
    df2 = read_nsl_kdd_bytes(headerless, "headerless.txt")
    assert df2.shape[0] == 1
    assert df2.loc[0, "attack_category"] == "Normal"


@pytest.mark.skipif(not models_available(), reason="Models not trained yet")
def test_single_and_batch_prediction_endpoints():
    preset = SAMPLE_PRESETS["DoS (Neptune SYN Flood)"]
    res = client.post("/api/predict", json={"features": preset})
    assert res.status_code == 200
    body = res.json()
    assert body["verdict"] in ("SAFE", "INTRUSION DETECTED")
    assert abs(sum(body["category_probabilities"].values()) - 1.0) < 0.05

    row = {col: 0 for col in FEATURE_COLUMNS}
    row["protocol_type"] = "tcp"
    row["service"] = "http"
    row["flag"] = "SF"
    csv_bytes = pd.DataFrame([row]).to_csv(index=False).encode("utf-8")
    batch_res = client.post(
        "/api/predict-batch",
        files={"file": ("test.csv", csv_bytes, "text/csv")},
    )
    assert batch_res.status_code == 200
    assert batch_res.json()["summary"]["total_rows"] == 1
