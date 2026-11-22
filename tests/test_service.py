from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["n_features"] == 31
    assert body["n_trees"] > 10


def test_predict_endpoint_returns_valid_probability():
    payload = {"ad_id": 101, "position": 1.0, "hist_ctr": 0.015}
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["ad_id"] == 101
    assert 0.0 < body["raw_ctr"] < 1.0
    assert 0.0 < body["calibrated_ctr"] < 1.0


def test_rank_endpoint_orders_descending_and_debiases_position():
    # Two identical candidates at different positions MUST receive identical debiased raw_ctr
    payload_pos = {
        "search_id": 5002,
        "candidates": [
            {"ad_id": 10, "position": 1.0, "hist_ctr": 0.020, "ad_hist_ctr_smooth": 0.015},
            {"ad_id": 20, "position": 7.0, "hist_ctr": 0.020, "ad_hist_ctr_smooth": 0.015},
        ],
    }
    resp_pos = client.post("/rank", json=payload_pos)
    assert resp_pos.status_code == 200
    r_pos = resp_pos.json()["ranked"]
    assert r_pos[0]["raw_ctr"] == r_pos[1]["raw_ctr"]

    # Descending ordering & unseen categorical ID handling
    payload = {
        "search_id": 5001,
        "candidates": [
            {"ad_id": 1, "position": 1.0, "hist_ctr": 0.001, "ad_hist_ctr_smooth": 0.002, "ad_cat_id": 999999},
            {"ad_id": 2, "position": 7.0, "hist_ctr": 0.045, "ad_hist_ctr_smooth": 0.030},
            {"ad_id": 3, "position": 1.0, "hist_ctr": 0.010, "ad_hist_ctr_smooth": 0.008},
        ],
    }
    resp = client.post("/rank", json=payload)
    assert resp.status_code == 200
    ranked = resp.json()["ranked"]
    assert len(ranked) == 3
    raw_scores = [item["raw_ctr"] for item in ranked]
    cal_scores = [item["calibrated_ctr"] for item in ranked]
    assert raw_scores == sorted(raw_scores, reverse=True)
    assert cal_scores == sorted(cal_scores, reverse=True)
    assert ranked[0]["ad_id"] == 2


def test_validation_rejects_invalid_ctr():
    resp = client.post("/predict", json={"ad_id": 1, "position": 1.0, "hist_ctr": 1.5})
    assert resp.status_code == 422
