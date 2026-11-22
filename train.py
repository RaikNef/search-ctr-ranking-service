#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Search Ad CTR Prediction & Ranking Pipeline on real clickstream logs (rel-avito).
Processes 4.32M contextual ad impressions with strict temporal split (History -> Train -> Val -> Test),
leak-free out-of-time Bayesian target statistics, query-title lexical matching, fair 31-feature
LogisticRegression (StandardScaler + OneHotEncoder) vs LightGBM (deterministic categorical maps,
zero train/serve skew), isotonic probability calibration, Position-Aware Debiased ranking evaluation
(NDCG@3, MRR with fixed position=1), and CPU inference latency benchmarking.
"""

import json
import pickle
import sys
import time
from pathlib import Path

import duckdb
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = PROJECT_DIR / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


def resolve_rel_avito_db() -> Path:
    candidates = [
        PROJECT_DIR / "data" / "rel-avito" / "db",
        PROJECT_DIR.parents[2] / "data" / "rel-avito" / "db",
        Path(r"d:\Work\resume\data\rel-avito\db"),
    ]
    for p in candidates:
        if (p / "SearchStream.parquet").exists():
            return p.resolve()
    raise FileNotFoundError("Could not locate rel-avito/db parquet directory.")


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    """Quantile-binned Expected Calibration Error (ECE) suitable for low-CTR predictions."""
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(y_prob, quantiles))
    if len(edges) <= 2:
        return float(abs(y_true.mean() - y_prob.mean()))
    bin_ids = np.digitize(y_prob, edges[1:-1], right=True)
    ece = 0.0
    n = len(y_true)
    for b in range(len(edges) - 1):
        mask = bin_ids == b
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        ece += (cnt / n) * abs(float(y_true[mask].mean()) - float(y_prob[mask].mean()))
    return float(ece)


def compute_group_ranking_metrics(
    search_ids: np.ndarray,
    y_true: np.ndarray,
    y_score: np.ndarray,
    k: int = 3,
) -> dict:
    """Compute Group NDCG@k and MRR over multi-item searches containing at least one click."""
    df = pd.DataFrame({"sid": search_ids, "y": y_true, "s": y_score})
    stats = df.groupby("sid")["y"].agg(["count", "sum"])
    valid_sids = stats[(stats["count"] >= 2) & (stats["sum"] >= 1)].index
    sub = df[df["sid"].isin(valid_sids)].sort_values(["sid", "s"], ascending=[True, False], kind="mergesort")

    ndcgs = []
    mrrs = []
    discounts = 1.0 / np.log2(np.arange(2, k + 2))

    for _, grp in sub.groupby("sid", sort=False):
        rels = grp["y"].to_numpy(dtype=np.float64)
        top_k = rels[:k]
        dcg = float(np.sum(top_k * discounts[: len(top_k)]))
        ideal = np.sort(rels)[::-1][:k]
        idcg = float(np.sum(ideal * discounts[: len(ideal)]))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

        pos = np.flatnonzero(rels > 0)
        mrrs.append(1.0 / (pos[0] + 1) if len(pos) > 0 else 0.0)

    return {
        "n_ranked_searches": int(len(ndcgs)),
        f"ndcg_at_{k}": float(np.mean(ndcgs)) if ndcgs else 0.0,
        "mrr": float(np.mean(mrrs)) if mrrs else 0.0,
    }


def extract_features_duckdb(db_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """
    Build strictly leak-free temporal datasets using DuckDB SQL over rel-avito parquet tables:
      - History window (2015-04-25 .. 2015-05-03): out-of-time Bayesian CTR & user activity stats
      - Train window   (2015-05-04 .. 2015-05-12)
      - Val window     (2015-05-13 .. 2015-05-15)
      - Test window    (2015-05-16 .. 2015-05-20)
    """
    con = duckdb.connect()
    con.execute("PRAGMA threads=8")
    db = str(db_dir).replace("\\", "/")

    total_impressions = int(
        con.execute(
            f"SELECT COUNT(*) FROM '{db}/SearchStream.parquet' WHERE ObjectType = 3 AND IsClick IS NOT NULL"
        ).fetchone()[0]
    )

    sql = f"""
    WITH ctx AS (
        SELECT
            ss.SearchID,
            ss.AdID,
            CAST(ss.Position AS DOUBLE) AS Position,
            COALESCE(CAST(ss.HistCTR AS DOUBLE), -1.0) AS HistCTR,
            CAST(ss.IsClick AS TINYINT) AS IsClick,
            ss.SearchDate,
            COUNT(*) OVER (PARTITION BY ss.SearchID) AS search_ctx_cnt
        FROM '{db}/SearchStream.parquet' ss
        WHERE ss.ObjectType = 3 AND ss.IsClick IS NOT NULL
    ),
    joined AS (
        SELECT
            c.SearchID,
            c.AdID,
            c.Position,
            c.HistCTR,
            c.IsClick,
            c.SearchDate,
            c.search_ctx_cnt,
            si.UserID,
            COALESCE(CAST(si.IsUserLoggedOn AS DOUBLE), 0.0) AS is_logged_on,
            COALESCE(si.CategoryID, -1) AS search_cat_id,
            COALESCE(si.LocationID, -1) AS search_loc_id,
            COALESCE(si.SearchQuery, '') AS SearchQuery,
            COALESCE(ai.CategoryID, -1) AS ad_cat_id,
            COALESCE(ai.LocationID, -1) AS ad_loc_id,
            COALESCE(CAST(ai.Price AS DOUBLE), 0.0) AS ad_price,
            COALESCE(ai.Title, '') AS ad_title,
            COALESCE(cat.ParentCategoryID, -1) AS ad_parent_cat_id,
            COALESCE(loc.RegionID, -1) AS ad_region_id,
            COALESCE(ui.UserAgentOSID, -1) AS user_os_id,
            COALESCE(ui.UserDeviceID, -1) AS user_device_id
        FROM ctx c
        LEFT JOIN '{db}/SearchInfo.parquet' si ON c.SearchID = si.SearchID
        LEFT JOIN '{db}/AdsInfo.parquet' ai ON c.AdID = ai.AdID
        LEFT JOIN '{db}/Category.parquet' cat ON ai.CategoryID = cat.CategoryID
        LEFT JOIN '{db}/Location.parquet' loc ON ai.LocationID = loc.LocationID
        LEFT JOIN '{db}/UserInfo.parquet' ui ON si.UserID = ui.UserID
    ),
    global_prior AS (
        SELECT AVG(CAST(IsClick AS DOUBLE)) AS p0
        FROM joined
        WHERE SearchDate < TIMESTAMP '2015-05-04 00:00:00'
    ),
    ad_hist AS (
        SELECT
            AdID,
            COUNT(*) AS ad_hist_imps,
            SUM(IsClick) AS ad_hist_clicks
        FROM joined
        WHERE SearchDate < TIMESTAMP '2015-05-04 00:00:00'
        GROUP BY AdID
    ),
    cat_hist AS (
        SELECT
            ad_cat_id,
            COUNT(*) AS cat_hist_imps,
            SUM(IsClick) AS cat_hist_clicks,
            AVG(LN(1.0 + GREATEST(ad_price, 0.0))) AS cat_mean_log_price,
            STDDEV_POP(LN(1.0 + GREATEST(ad_price, 0.0))) AS cat_std_log_price
        FROM joined
        WHERE SearchDate < TIMESTAMP '2015-05-04 00:00:00'
        GROUP BY ad_cat_id
    ),
    loc_hist AS (
        SELECT
            ad_loc_id,
            COUNT(*) AS loc_hist_imps,
            SUM(IsClick) AS loc_hist_clicks
        FROM joined
        WHERE SearchDate < TIMESTAMP '2015-05-04 00:00:00'
        GROUP BY ad_loc_id
    ),
    user_hist AS (
        SELECT
            UserID,
            COUNT(*) AS user_hist_imps,
            SUM(IsClick) AS user_hist_clicks
        FROM joined
        WHERE SearchDate < TIMESTAMP '2015-05-04 00:00:00' AND UserID IS NOT NULL
        GROUP BY UserID
    ),
    user_visits_hist AS (
        SELECT
            UserID,
            COUNT(*) AS user_hist_visits
        FROM '{db}/VisitStream.parquet'
        WHERE ViewDate < TIMESTAMP '2015-05-04 00:00:00'
        GROUP BY UserID
    ),
    user_phones_hist AS (
        SELECT
            UserID,
            COUNT(*) AS user_hist_phones
        FROM '{db}/PhoneRequestsStream.parquet'
        WHERE PhoneRequestDate < TIMESTAMP '2015-05-04 00:00:00'
        GROUP BY UserID
    )
    SELECT
        j.SearchID,
        j.AdID,
        j.IsClick,
        CASE
            WHEN j.SearchDate < TIMESTAMP '2015-05-13 00:00:00' THEN 'train'
            WHEN j.SearchDate < TIMESTAMP '2015-05-16 00:00:00' THEN 'val'
            ELSE 'test'
        END AS split,
        j.Position AS position,
        CASE WHEN j.HistCTR >= 0 THEN j.HistCTR ELSE gp.p0 END AS hist_ctr,
        CASE WHEN j.HistCTR < 0 THEN 1.0 ELSE 0.0 END AS hist_ctr_missing,
        CAST(j.search_ctx_cnt AS DOUBLE) AS search_ctx_cnt,
        j.is_logged_on,
        EXTRACT(HOUR FROM j.SearchDate) AS hour_of_day,
        EXTRACT(DOW FROM j.SearchDate) AS day_of_week,
        CASE WHEN EXTRACT(DOW FROM j.SearchDate) IN (0, 6) THEN 1.0 ELSE 0.0 END AS is_weekend,
        LN(1.0 + GREATEST(j.ad_price, 0.0)) AS ad_price_log,
        CASE WHEN j.ad_price <= 0 THEN 1.0 ELSE 0.0 END AS ad_price_zero,
        (LN(1.0 + GREATEST(j.ad_price, 0.0)) - COALESCE(ch.cat_mean_log_price, 0.0))
            / GREATEST(COALESCE(ch.cat_std_log_price, 1.0), 0.25) AS ad_price_cat_zscore,
        CASE WHEN j.search_cat_id = j.ad_cat_id AND j.search_cat_id > 0 THEN 1.0 ELSE 0.0 END AS cat_match,
        CASE WHEN j.search_loc_id = j.ad_loc_id AND j.search_loc_id > 0 THEN 1.0 ELSE 0.0 END AS loc_match,
        CASE WHEN LENGTH(TRIM(j.SearchQuery)) > 0 THEN 1.0 ELSE 0.0 END AS has_query,
        CAST(LENGTH(j.SearchQuery) AS DOUBLE) AS query_len,
        CAST(LENGTH(j.ad_title) AS DOUBLE) AS title_len,
        CASE
            WHEN LENGTH(TRIM(j.SearchQuery)) = 0 THEN 0.0
            ELSE CAST(
                list_count(
                    list_intersect(
                        string_split(LOWER(TRIM(j.SearchQuery)), ' '),
                        string_split(LOWER(TRIM(j.ad_title)), ' ')
                    )
                ) AS DOUBLE
            ) / GREATEST(CAST(len(string_split(LOWER(TRIM(j.SearchQuery)), ' ')) AS DOUBLE), 1.0)
        END AS query_title_overlap,
        LN(1.0 + COALESCE(ah.ad_hist_imps, 0)) AS ad_hist_imps_log,
        (COALESCE(ah.ad_hist_clicks, 0) + 50.0 * gp.p0) / (COALESCE(ah.ad_hist_imps, 0) + 50.0) AS ad_hist_ctr_smooth,
        LN(1.0 + COALESCE(ch.cat_hist_imps, 0)) AS cat_hist_imps_log,
        (COALESCE(ch.cat_hist_clicks, 0) + 200.0 * gp.p0) / (COALESCE(ch.cat_hist_imps, 0) + 200.0) AS cat_hist_ctr_smooth,
        (COALESCE(lh.loc_hist_clicks, 0) + 200.0 * gp.p0) / (COALESCE(lh.loc_hist_imps, 0) + 200.0) AS loc_hist_ctr_smooth,
        LN(1.0 + COALESCE(uh.user_hist_imps, 0)) AS user_hist_imps_log,
        (COALESCE(uh.user_hist_clicks, 0) + 20.0 * gp.p0) / (COALESCE(uh.user_hist_imps, 0) + 20.0) AS user_hist_ctr_smooth,
        LN(1.0 + COALESCE(uv.user_hist_visits, 0)) AS user_hist_visits_log,
        LN(1.0 + COALESCE(up.user_hist_phones, 0)) AS user_hist_phones_log,
        CAST(j.ad_cat_id AS INTEGER) AS ad_cat_id,
        CAST(j.ad_parent_cat_id AS INTEGER) AS ad_parent_cat_id,
        CAST(j.ad_region_id AS INTEGER) AS ad_region_id,
        CAST(j.user_os_id AS INTEGER) AS user_os_id,
        CAST(j.user_device_id AS INTEGER) AS user_device_id
    FROM joined j
    CROSS JOIN global_prior gp
    LEFT JOIN ad_hist ah ON j.AdID = ah.AdID
    LEFT JOIN cat_hist ch ON j.ad_cat_id = ch.ad_cat_id
    LEFT JOIN loc_hist lh ON j.ad_loc_id = lh.ad_loc_id
    LEFT JOIN user_hist uh ON j.UserID = uh.UserID
    LEFT JOIN user_visits_hist uv ON j.UserID = uv.UserID
    LEFT JOIN user_phones_hist up ON j.UserID = up.UserID
    WHERE j.SearchDate >= TIMESTAMP '2015-05-04 00:00:00'
    ORDER BY j.SearchDate, j.SearchID, j.AdID
    """
    t0 = time.perf_counter()
    full_df = con.execute(sql).fetchdf()
    sql_sec = time.perf_counter() - t0
    con.close()

    train_df = full_df[full_df["split"] == "train"].reset_index(drop=True)
    val_df = full_df[full_df["split"] == "val"].reset_index(drop=True)
    test_df = full_df[full_df["split"] == "test"].reset_index(drop=True)

    meta = {
        "total_contextual_impressions": total_impressions,
        "history_impressions": int(total_impressions - len(full_df)),
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "train_ctr": float(train_df["IsClick"].mean()),
        "val_ctr": float(val_df["IsClick"].mean()),
        "test_ctr": float(test_df["IsClick"].mean()),
        "sql_feature_build_sec": round(sql_sec, 2),
    }
    return train_df, val_df, test_df, meta


FEATURE_COLS = [
    "position",
    "hist_ctr",
    "hist_ctr_missing",
    "search_ctx_cnt",
    "is_logged_on",
    "hour_of_day",
    "day_of_week",
    "is_weekend",
    "ad_price_log",
    "ad_price_zero",
    "ad_price_cat_zscore",
    "cat_match",
    "loc_match",
    "has_query",
    "query_len",
    "title_len",
    "query_title_overlap",
    "ad_hist_imps_log",
    "ad_hist_ctr_smooth",
    "cat_hist_imps_log",
    "cat_hist_ctr_smooth",
    "loc_hist_ctr_smooth",
    "user_hist_imps_log",
    "user_hist_ctr_smooth",
    "user_hist_visits_log",
    "user_hist_phones_log",
    "ad_cat_id",
    "ad_parent_cat_id",
    "ad_region_id",
    "user_os_id",
    "user_device_id",
]

NUMERIC_COLS = FEATURE_COLS[:26]
CAT_COLS = FEATURE_COLS[26:]
CAT_INDICES = list(range(len(NUMERIC_COLS), len(FEATURE_COLS)))


def fit_cat_maps(train_df: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Deterministic integer category encoding fitted strictly on train split (unseen -> -1)."""
    cat_maps = {}
    for col in CAT_COLS:
        uniq = sorted(int(v) for v in train_df[col].dropna().unique())
        cat_maps[col] = {str(v): idx for idx, v in enumerate(uniq)}
    return cat_maps


def encode_lgbm_matrix(
    df: pd.DataFrame,
    cat_maps: dict[str, dict[str, int]],
    override_position: float | None = None,
) -> np.ndarray:
    """Identical numeric + categorical encoding used in both training and FastAPI serving."""
    mat = np.empty((len(df), len(FEATURE_COLS)), dtype=np.float32)
    for j, col in enumerate(NUMERIC_COLS):
        if col == "position" and override_position is not None:
            mat[:, j] = float(override_position)
        else:
            mat[:, j] = df[col].to_numpy(dtype=np.float32)
    for offset, col in enumerate(CAT_COLS):
        cmap = cat_maps[col]
        raw_vals = df[col].to_numpy(dtype=np.int64)
        # Map via pandas Series for vectorized lookup, unseen -> -1 (LightGBM treats <0 as missing)
        int_map = {int(k): v for k, v in cmap.items()}
        encoded = pd.Series(raw_vals).map(int_map).fillna(-1).to_numpy(dtype=np.float32)
        mat[:, len(NUMERIC_COLS) + offset] = encoded
    return mat


def benchmark_inference(model, calibrator, X_sample: np.ndarray, n_single: int = 1000, n_batch: int = 300) -> dict:
    """Measure in-process single-request (batch=1) and page-ranking (batch=16) CPU inference latency."""
    single_times = []
    for i in range(n_single):
        row = X_sample[i % len(X_sample) : (i % len(X_sample)) + 1]
        t0 = time.perf_counter()
        raw = model.predict(row)
        _ = calibrator.predict(raw)
        single_times.append((time.perf_counter() - t0) * 1000.0)

    batch_16 = X_sample[:16]
    batch_times = []
    for _ in range(n_batch):
        t0 = time.perf_counter()
        raw = model.predict(batch_16)
        _ = calibrator.predict(raw)
        batch_times.append((time.perf_counter() - t0) * 1000.0)

    return {
        "single_p50_ms": round(float(np.percentile(single_times, 50)), 4),
        "single_p95_ms": round(float(np.percentile(single_times, 95)), 4),
        "single_qps": round(1000.0 / float(np.mean(single_times)), 1),
        "batch16_p50_ms": round(float(np.percentile(batch_times, 50)), 4),
        "batch16_p95_ms": round(float(np.percentile(batch_times, 95)), 4),
        "batch16_items_per_sec": round(16.0 * 1000.0 / float(np.mean(batch_times)), 1),
    }


def plot_results(
    y_test: np.ndarray,
    preds_map: dict,
    booster: lgb.Booster,
    metrics: dict,
    out_path: Path,
):
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.5), dpi=150)
    fig.patch.set_facecolor("white")

    # Panel 1: Model Quality Comparison (ROC-AUC & Position-Debiased Group NDCG@3)
    ax = axes[0, 0]
    models = ["HistCTR\nHeuristic", "Logistic\nRegression", "LightGBM\n(Raw)", "LightGBM\n(Calibrated)"]
    keys = ["hist_ctr_heuristic", "logistic_regression", "lightgbm_raw", "lightgbm_calibrated"]
    rocs = [metrics["models"][k]["roc_auc"] for k in keys]
    ndcgs = [metrics["models"][k]["ndcg_at_3_debiased"] for k in keys]
    x = np.arange(len(models))
    w = 0.35
    b1 = ax.bar(x - w / 2, rocs, w, label="ROC-AUC", color="#1f4e79")
    b2 = ax.bar(x + w / 2, ndcgs, w, label="NDCG@3 (pos=1 debiased)", color="#2e8b57")
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=9)
    ax.set_ylim(0.55, 0.98)
    ax.set_title("Качество на holdout-тесте (16–20 мая, 31 признак)", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False, fontsize=8.5, ncol=2, loc="upper center")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.008, f"{h:.4f}", ha="center", va="bottom", fontsize=8)

    # Panel 2: Calibration Reliability Diagram (15 quantile bins)
    ax = axes[0, 1]
    for label, key, color, marker in [
        ("LogisticRegression", "logistic_regression", "#c0392b", "s"),
        ("LightGBM Raw", "lightgbm_raw", "#e67e22", "^"),
        ("LightGBM Calibrated", "lightgbm_calibrated", "#1f4e79", "o"),
    ]:
        p = preds_map[key]
        qs = np.linspace(0, 1, 16)
        edges = np.unique(np.quantile(p, qs))
        bids = np.digitize(p, edges[1:-1], right=True)
        xs, ys = [], []
        for b in range(len(edges) - 1):
            m = bids == b
            if m.sum() > 0:
                xs.append(p[m].mean())
                ys.append(y_test[m].mean())
        ece = metrics["models"][key]["ece"]
        ax.plot(xs, ys, marker=marker, linewidth=1.8, markersize=4.5, color=color, label=f"{label} (ECE={ece:.6f})")
    max_p = 0.036
    ax.plot([0, max_p], [0, max_p], "--", color="gray", linewidth=1.2, label="Идеальная калибровка")
    ax.set_xlim(0, max_p)
    ax.set_ylim(0, max_p)
    ax.set_xlabel("Предсказанный CTR")
    ax.set_ylabel("Фактический CTR")
    ax.set_title("Калибровка вероятностей (15 квантильных бинов)", fontsize=10.5, fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")

    # Panel 3: Top-12 LightGBM Feature Importances (Gain)
    ax = axes[1, 0]
    imp = booster.feature_importance(importance_type="gain")
    imp_df = pd.DataFrame({"feature": FEATURE_COLS, "gain": imp}).sort_values("gain", ascending=True).tail(12)
    imp_pct = 100.0 * imp_df["gain"] / max(imp.sum(), 1e-9)
    ax.barh(imp_df["feature"], imp_pct, color="#2b6cb0")
    ax.set_xlim(0, imp_pct.max() * 1.18)
    ax.set_xlabel("Доля Gain, %")
    ax.set_title("Топ-12 признаков LightGBM по Gain", fontsize=10.5, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    for i, val in enumerate(imp_pct):
        ax.text(val + 0.4, i, f"{val:.1f}%", va="center", fontsize=8)

    # Panel 4: LogLoss & PR-AUC summary
    ax = axes[1, 1]
    lls = [metrics["models"][k]["log_loss"] for k in keys]
    prs = [metrics["models"][k]["pr_auc"] for k in keys]
    ax2 = ax.twinx()
    b_ll = ax.bar(x - w / 2, lls, w, color="#6c757d", alpha=0.85, label="LogLoss (ниже лучше)")
    b_pr = ax2.bar(x + w / 2, prs, w, color="#2e8b57", alpha=0.85, label="PR-AUC (выше лучше)")
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=9)
    ax.set_ylabel("LogLoss", color="#495057")
    ax2.set_ylabel("PR-AUC", color="#2e8b57")
    ax.set_ylim(0.030, max(lls) * 1.12)
    ax2.set_ylim(0.0, max(prs) * 1.30)
    ax.set_title("LogLoss и PR-AUC на несбалансированном CTR (0.67%)", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    for bar in b_ll:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.0005, f"{h:.4f}", ha="center", va="bottom", fontsize=8)
    for bar in b_pr:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.001, f"{h:.4f}", ha="center", va="bottom", fontsize=8, color="#1e6b3e")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, frameon=False, fontsize=8.5, loc="upper right")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def main():
    db_dir = resolve_rel_avito_db()
    print(f"[1/5] Extracting leak-free temporal features from {db_dir} ...")
    train_df, val_df, test_df, meta = extract_features_duckdb(db_dir)
    print(
        f"      Total contextual impressions: {meta['total_contextual_impressions']:,} | "
        f"history={meta['history_impressions']:,}, train={meta['train_rows']:,}, "
        f"val={meta['val_rows']:,}, test={meta['test_rows']:,} ({meta['sql_feature_build_sec']}s)"
    )

    y_train = train_df["IsClick"].to_numpy(dtype=np.int32)
    y_val = val_df["IsClick"].to_numpy(dtype=np.int32)
    y_test = test_df["IsClick"].to_numpy(dtype=np.int32)
    sid_test = test_df["SearchID"].to_numpy()

    # Baseline 0: HistCTR heuristic (naturally position-free)
    p_heur = np.clip(test_df["hist_ctr"].to_numpy(dtype=np.float64), 1e-6, 1.0 - 1e-6)

    # Baseline 1: Fair 31-feature Logistic Regression (StandardScaler + OneHotEncoder on CAT_COLS)
    print("[2/5] Training fair 31-feature LogisticRegression baseline (StandardScaler + OneHotEncoder) ...")
    lr_prep = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=50), CAT_COLS),
        ],
        sparse_threshold=0.8,
    )
    lr = Pipeline(
        [
            ("prep", lr_prep),
            ("clf", LogisticRegression(C=0.5, solver="lbfgs", max_iter=300, random_state=42)),
        ]
    )
    lr.fit(train_df[FEATURE_COLS], y_train)
    p_lr = np.clip(lr.predict_proba(test_df[FEATURE_COLS])[:, 1], 1e-6, 1.0 - 1e-6)
    test_df_pos1 = test_df[FEATURE_COLS].copy()
    test_df_pos1["position"] = 1.0
    p_lr_pos1 = np.clip(lr.predict_proba(test_df_pos1)[:, 1], 1e-6, 1.0 - 1e-6)

    # Main Model: LightGBM with deterministic integer categorical encoding (zero train/serve skew)
    print("[3/5] Training LightGBM (deterministic categorical maps + temporal validation) ...")
    cat_maps = fit_cat_maps(train_df)
    X_train_lgb = encode_lgbm_matrix(train_df, cat_maps)
    X_val_lgb = encode_lgbm_matrix(val_df, cat_maps)
    X_test_lgb = encode_lgbm_matrix(test_df, cat_maps)
    X_test_pos1 = encode_lgbm_matrix(test_df, cat_maps, override_position=1.0)

    dtrain = lgb.Dataset(
        X_train_lgb, label=y_train, feature_name=FEATURE_COLS, categorical_feature=CAT_COLS, free_raw_data=False
    )
    dval = lgb.Dataset(
        X_val_lgb, label=y_val, feature_name=FEATURE_COLS, categorical_feature=CAT_COLS, reference=dtrain, free_raw_data=False
    )

    params = {
        "objective": "binary",
        "metric": ["binary_logloss", "auc"],
        "boosting_type": "gbdt",
        "learning_rate": 0.05,
        "num_leaves": 63,
        "max_depth": 8,
        "min_child_samples": 120,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 1.0,
        "reg_lambda": 5.0,
        "n_jobs": 8,
        "seed": 42,
        "verbose": -1,
    }
    t0 = time.perf_counter()
    booster = lgb.train(
        params,
        dtrain,
        num_boost_round=600,
        valid_sets=[dval],
        callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
    )
    train_sec = time.perf_counter() - t0
    print(f"      LightGBM best_iteration={booster.best_iteration} in {train_sec:.1f}s")

    p_val_lgb = np.clip(booster.predict(X_val_lgb, num_iteration=booster.best_iteration), 1e-6, 1.0 - 1e-6)
    p_test_lgb = np.clip(booster.predict(X_test_lgb, num_iteration=booster.best_iteration), 1e-6, 1.0 - 1e-6)
    p_test_lgb_pos1 = np.clip(booster.predict(X_test_pos1, num_iteration=booster.best_iteration), 1e-6, 1.0 - 1e-6)

    # Isotonic calibration fitted strictly on temporal validation split
    print("[4/5] Fitting Isotonic calibration on validation split & evaluating debiased ranking ...")
    iso = IsotonicRegression(y_min=1e-6, y_max=1.0 - 1e-6, out_of_bounds="clip")
    iso.fit(p_val_lgb, y_val)
    p_test_cal = np.clip(iso.predict(p_test_lgb), 1e-6, 1.0 - 1e-6)
    p_test_cal_pos1 = np.clip(iso.predict(p_test_lgb_pos1), 1e-6, 1.0 - 1e-6)

    preds_map = {
        "hist_ctr_heuristic": p_heur,
        "logistic_regression": p_lr,
        "lightgbm_raw": p_test_lgb,
        "lightgbm_calibrated": p_test_cal,
    }
    rank_scores_debiased = {
        "hist_ctr_heuristic": p_heur,
        "logistic_regression": p_lr_pos1,
        "lightgbm_raw": p_test_lgb_pos1,
        "lightgbm_calibrated": p_test_cal_pos1,
    }

    models_metrics = {}
    for name, probs in preds_map.items():
        rank_deb = compute_group_ranking_metrics(sid_test, y_test, rank_scores_debiased[name], k=3)
        models_metrics[name] = {
            "roc_auc": round(float(roc_auc_score(y_test, probs)), 5),
            "pr_auc": round(float(average_precision_score(y_test, probs)), 5),
            "log_loss": round(float(log_loss(y_test, probs)), 5),
            "brier_score": round(float(brier_score_loss(y_test, probs)), 6),
            "ece": round(expected_calibration_error(y_test, probs, n_bins=15), 6),
            "ndcg_at_3_debiased": round(rank_deb["ndcg_at_3"], 5),
            "mrr_debiased": round(rank_deb["mrr"], 5),
            "n_ranked_searches": rank_deb["n_ranked_searches"],
        }

    # Save LightGBM + calibrator + deterministic categorical maps for FastAPI service
    model_txt_path = ARTIFACTS_DIR / "lgbm_ctr_model.txt"
    booster.save_model(str(model_txt_path), num_iteration=booster.best_iteration)
    with open(ARTIFACTS_DIR / "isotonic_calibrator.pkl", "wb") as f:
        pickle.dump(iso, f)
    with open(ARTIFACTS_DIR / "cat_maps.json", "w", encoding="utf-8") as f:
        json.dump(cat_maps, f, indent=2)
    with open(ARTIFACTS_DIR / "feature_schema.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "feature_cols": FEATURE_COLS,
                "cat_cols": CAT_COLS,
                "numeric_cols": NUMERIC_COLS,
                "ranking_debias_position": 1.0,
            },
            f,
            indent=2,
        )

    # Verify exact parity between in-memory booster and loaded booster on encoded matrix
    loaded_booster = lgb.Booster(model_file=str(model_txt_path))
    parity_diff = float(np.max(np.abs(loaded_booster.predict(X_test_lgb[:256]) - p_test_lgb[:256])))

    print("[5/5] Benchmarking in-process CPU inference latency and saving charts/metrics ...")
    latency = benchmark_inference(loaded_booster, iso, X_test_lgb[:512])

    lr_m = models_metrics["logistic_regression"]
    raw_m = models_metrics["lightgbm_raw"]
    cal_m = models_metrics["lightgbm_calibrated"]
    heur_m = models_metrics["hist_ctr_heuristic"]

    summary = {
        "dataset": "Avito Context Ad Clicks (rel-avito, SearchStream ObjectType=3)",
        "split_meta": meta,
        "best_iteration": int(booster.best_iteration),
        "train_time_sec": round(train_sec, 2),
        "serve_parity_max_diff": float(f"{parity_diff:.2e}"),
        "models": models_metrics,
        "improvements": {
            "raw_roc_auc_gain_vs_lr_pp": round((raw_m["roc_auc"] - lr_m["roc_auc"]) * 100.0, 2),
            "raw_roc_auc_gain_vs_heur_pp": round((raw_m["roc_auc"] - heur_m["roc_auc"]) * 100.0, 2),
            "raw_pr_auc_rel_gain_vs_lr_pct": round((raw_m["pr_auc"] / lr_m["pr_auc"] - 1.0) * 100.0, 2),
            "cal_logloss_rel_reduction_vs_lr_pct": round((1.0 - cal_m["log_loss"] / lr_m["log_loss"]) * 100.0, 2),
            "ece_rel_reduction_by_calibration_pct": round((1.0 - cal_m["ece"] / max(raw_m["ece"], 1e-9)) * 100.0, 2),
            "raw_ndcg3_debiased_gain_vs_lr_pp": round((raw_m["ndcg_at_3_debiased"] - lr_m["ndcg_at_3_debiased"]) * 100.0, 2),
            "raw_ndcg3_debiased_gain_vs_heur_pp": round((raw_m["ndcg_at_3_debiased"] - heur_m["ndcg_at_3_debiased"]) * 100.0, 2),
        },
        "latency_cpu_inprocess": latency,
    }

    with open(PROJECT_DIR / "ctr_ranking_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    plot_results(y_test, preds_map, booster, summary, PROJECT_DIR / "ctr_ranking_results.png")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
