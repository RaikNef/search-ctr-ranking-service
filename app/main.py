#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FastAPI inference & Position-Aware Debiased ranking service for LightGBM CTR model."""

import json
import pickle
import time
from pathlib import Path
from typing import List

import lightgbm as lgb
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = ROOT_DIR / "artifacts"


class ImpressionFeatures(BaseModel):
    ad_id: int = Field(..., ge=0)
    position: float = Field(1.0, ge=1.0, le=20.0)
    hist_ctr: float = Field(..., ge=0.0, le=1.0)
    hist_ctr_missing: float = Field(0.0, ge=0.0, le=1.0)
    search_ctx_cnt: float = Field(2.0, ge=1.0)
    is_logged_on: float = Field(0.0, ge=0.0, le=1.0)
    hour_of_day: float = Field(14.0, ge=0.0, le=23.0)
    day_of_week: float = Field(3.0, ge=0.0, le=6.0)
    is_weekend: float = Field(0.0, ge=0.0, le=1.0)
    ad_price_log: float = Field(8.5, ge=0.0)
    ad_price_zero: float = Field(0.0, ge=0.0, le=1.0)
    ad_price_cat_zscore: float = 0.0
    cat_match: float = Field(1.0, ge=0.0, le=1.0)
    loc_match: float = Field(1.0, ge=0.0, le=1.0)
    has_query: float = Field(1.0, ge=0.0, le=1.0)
    query_len: float = Field(12.0, ge=0.0)
    title_len: float = Field(30.0, ge=0.0)
    query_title_overlap: float = Field(0.5, ge=0.0, le=1.0)
    ad_hist_imps_log: float = Field(3.0, ge=0.0)
    ad_hist_ctr_smooth: float = Field(0.006, ge=0.0, le=1.0)
    cat_hist_imps_log: float = Field(9.0, ge=0.0)
    cat_hist_ctr_smooth: float = Field(0.006, ge=0.0, le=1.0)
    loc_hist_ctr_smooth: float = Field(0.006, ge=0.0, le=1.0)
    user_hist_imps_log: float = Field(1.0, ge=0.0)
    user_hist_ctr_smooth: float = Field(0.006, ge=0.0, le=1.0)
    user_hist_visits_log: float = Field(2.0, ge=0.0)
    user_hist_phones_log: float = Field(0.0, ge=0.0)
    ad_cat_id: int = 10
    ad_parent_cat_id: int = 1
    ad_region_id: int = 1
    user_os_id: int = 1
    user_device_id: int = 1


class RankRequest(BaseModel):
    search_id: int = Field(..., ge=0)
    candidates: List[ImpressionFeatures] = Field(..., min_length=1, max_length=200)


class PredictionResponse(BaseModel):
    ad_id: int
    raw_ctr: float
    calibrated_ctr: float
    latency_ms: float


class RankedItem(BaseModel):
    rank: int
    ad_id: int
    raw_ctr: float
    calibrated_ctr: float


class RankResponse(BaseModel):
    search_id: int
    ranked: List[RankedItem]
    latency_ms: float


class CTRModelBundle:
    def __init__(self, artifacts_dir: Path = ARTIFACTS_DIR):
        schema_path = artifacts_dir / "feature_schema.json"
        cat_maps_path = artifacts_dir / "cat_maps.json"
        model_path = artifacts_dir / "lgbm_ctr_model.txt"
        cal_path = artifacts_dir / "isotonic_calibrator.pkl"

        self.schema = json.loads(schema_path.read_text(encoding="utf-8"))
        self.feature_cols = self.schema["feature_cols"]
        self.cat_cols = set(self.schema["cat_cols"])
        self.debias_pos = float(self.schema.get("ranking_debias_position", 1.0))
        self.cat_maps = json.loads(cat_maps_path.read_text(encoding="utf-8"))
        self.booster = lgb.Booster(model_file=str(model_path))
        with open(cal_path, "rb") as f:
            self.calibrator = pickle.load(f)

    def to_matrix(self, items: List[ImpressionFeatures], override_position: float | None = None) -> np.ndarray:
        rows = []
        for it in items:
            row = []
            for col in self.feature_cols:
                if col == "position" and override_position is not None:
                    row.append(override_position)
                elif col in self.cat_cols:
                    raw_val = str(int(getattr(it, col)))
                    row.append(float(self.cat_maps[col].get(raw_val, -1)))
                else:
                    row.append(float(getattr(it, col)))
            rows.append(row)
        return np.asarray(rows, dtype=np.float32)

    def score(
        self, items: List[ImpressionFeatures], override_position: float | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        X = self.to_matrix(items, override_position=override_position)
        raw = np.clip(self.booster.predict(X), 1e-6, 1.0 - 1e-6)
        cal = np.clip(self.calibrator.predict(raw), 1e-6, 1.0 - 1e-6)
        return raw, cal


app = FastAPI(title="Search CTR Ranking Service", version="1.1.0")
_bundle = None


def get_bundle() -> CTRModelBundle:
    global _bundle
    if _bundle is None:
        _bundle = CTRModelBundle()
    return _bundle


@app.get("/health")
def health():
    b = get_bundle()
    return {"status": "ok", "n_features": len(b.feature_cols), "n_trees": b.booster.num_trees()}


@app.post("/predict", response_model=PredictionResponse)
def predict(item: ImpressionFeatures):
    t0 = time.perf_counter()
    raw, cal = get_bundle().score([item])
    ms = (time.perf_counter() - t0) * 1000.0
    return PredictionResponse(
        ad_id=item.ad_id,
        raw_ctr=round(float(raw[0]), 6),
        calibrated_ctr=round(float(cal[0]), 6),
        latency_ms=round(ms, 3),
    )


@app.post("/rank", response_model=RankResponse)
def rank(req: RankRequest):
    """Rank candidates with Position-Aware Debiasing (position=1.0) sorted by raw_ctr to avoid isotonic ties."""
    t0 = time.perf_counter()
    bundle = get_bundle()
    raw, cal = bundle.score(req.candidates, override_position=bundle.debias_pos)
    order = np.argsort(-raw, kind="mergesort")
    ranked = [
        RankedItem(
            rank=idx + 1,
            ad_id=req.candidates[i].ad_id,
            raw_ctr=round(float(raw[i]), 6),
            calibrated_ctr=round(float(cal[i]), 6),
        )
        for idx, i in enumerate(order)
    ]
    ms = (time.perf_counter() - t0) * 1000.0
    return RankResponse(search_id=req.search_id, ranked=ranked, latency_ms=round(ms, 3))
