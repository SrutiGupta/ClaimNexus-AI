from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MODEL_DIR = Path("artifacts")
MODEL_PATH = MODEL_DIR / "fraud_risk_model.joblib"
META_PATH = MODEL_DIR / "fraud_risk_model_meta.json"

FEATURE_COLUMNS = [
    "amount",
    "claim_type_code",
    "claimant_claim_count",
    "vehicle_claim_count",
    "shop_claim_count",
    "same_shop_repeat",
    "same_vehicle_repeat",
    "high_amount_flag",
]


def _load_frame(data) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        return data.copy()
    if isinstance(data, (str, Path)):
        return pd.read_csv(data)
    return pd.DataFrame(data)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ["amount", "paid_amount"]:
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0.0) if col in out.columns else 0.0
    for col in ["claim_type", "status", "claimant_id", "vehicle_id", "repair_shop", "claim_id", "claim_number", "claimant_name", "policy_number"]:
        if col not in out.columns:
            out[col] = None
    out["claim_type"] = out["claim_type"].fillna("unknown").astype(str).str.lower()
    out["status"] = out["status"].fillna("pending").astype(str).str.lower()
    # stable claimant key (no leakage from status/outcome)
    claimant_id = out["claimant_id"].where(out["claimant_id"].notna() & (out["claimant_id"].astype(str).str.strip() != ""), None)
    claimant_name = out["claimant_name"].where(out["claimant_name"].notna() & (out["claimant_name"].astype(str).str.strip() != ""), None)
    out["claimant_key"] = claimant_id.fillna(claimant_name)
    out["claimant_key"] = out["claimant_key"].fillna(out["policy_number"]).fillna("UNKNOWN")
    out["vehicle_id"] = out["vehicle_id"].where(out["vehicle_id"].notna() & (out["vehicle_id"].astype(str).str.strip() != ""), None)
    out["repair_shop"] = out["repair_shop"].where(out["repair_shop"].notna() & (out["repair_shop"].astype(str).str.strip() != ""), None)

    out["claimant_claim_count"] = out.groupby("claimant_key")["claim_number"].transform("count").fillna(1)
    veh_counts = out.dropna(subset=["vehicle_id"]).groupby("vehicle_id")["claim_number"].transform("count")
    out["vehicle_claim_count"] = veh_counts.reindex(out.index).fillna(0)
    shop_counts = out.dropna(subset=["repair_shop"]).groupby("repair_shop")["claim_number"].transform("count")
    out["shop_claim_count"] = shop_counts.reindex(out.index).fillna(0)
    out["same_shop_repeat"] = (out["shop_claim_count"] >= 2).astype(int)
    out["same_vehicle_repeat"] = (out["vehicle_claim_count"] >= 2).astype(int)
    out["high_amount_flag"] = (out["amount"] >= 15000).astype(int)
    type_map = {"auto": 0, "health": 1, "property": 2, "unknown": 3}
    out["claim_type_code"] = out["claim_type"].map(type_map).fillna(3).astype(int)

    # SYNTHETIC label for demo/training only (not real fraud outcome).
    max_amt = float(out["amount"].max()) or 1.0
    score_proxy = (
        0.35 * (out["amount"] / max_amt).clip(0, 1)
        + 0.25 * (out["claimant_claim_count"] >= 2).astype(float)
        + 0.2 * out["same_shop_repeat"].astype(float)
        + 0.2 * out["same_vehicle_repeat"].astype(float)
    )
    out["synthetic_fraud_label"] = ((score_proxy >= 0.45) | ((out["high_amount_flag"] == 1) & (out["same_shop_repeat"] == 1))).astype(int)
    if out["synthetic_fraud_label"].nunique() < 2:
        out.loc[out["amount"].nlargest(max(1, len(out) // 5)).index, "synthetic_fraud_label"] = 1
        out.loc[out["amount"].nsmallest(max(1, len(out) // 5)).index, "synthetic_fraud_label"] = 0
    return out


def train_models(data) -> dict[str, Any]:
    df = build_features(_load_frame(data))
    X = df[FEATURE_COLUMNS].fillna(0)
    y = df["synthetic_fraud_label"].astype(int)
    stratify = y if y.nunique() > 1 and y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=stratify)

    candidates = {
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]),
        "random_forest": RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42, class_weight="balanced"),
    }
    try:
        from xgboost import XGBClassifier
        scale = (len(y_train) - y_train.sum()) / max(1, int(y_train.sum()))
        candidates["xgboost"] = XGBClassifier(
            n_estimators=120, max_depth=4, learning_rate=0.1, subsample=0.9, colsample_bytree=0.9,
            eval_metric="logloss", random_state=42, scale_pos_weight=float(scale)
        )
    except Exception:
        pass

    results = {}
    best_name = None
    best_score = -1.0
    best_model = None
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        probs = model.predict_proba(X_test)[:, 1]
        preds = (probs >= 0.5).astype(int)
        metrics = {
            "precision": float(precision_score(y_test, preds, zero_division=0)),
            "recall": float(recall_score(y_test, preds, zero_division=0)),
            "f1": float(f1_score(y_test, preds, zero_division=0)),
            "pr_auc": float(average_precision_score(y_test, probs)) if y_test.nunique() > 1 else 0.0,
        }
        results[name] = metrics
        score = metrics["pr_auc"] * 100 + metrics["f1"]
        if score > best_score:
            best_score = score
            best_name = name
            best_model = model

    assert best_model is not None
    best_model.fit(X, y)
    iso = IsolationForest(n_estimators=200, contamination=0.15, random_state=42)
    iso.fit(X)
    feature_importance = _feature_importance(best_model, FEATURE_COLUMNS)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": best_model, "isolation_forest": iso, "feature_columns": FEATURE_COLUMNS, "model_name": best_name}, MODEL_PATH)
    meta = {
        "label_type": "synthetic_proxy_label",
        "label_note": "Labels are synthetic rule-based proxies for demo/training only; NOT real confirmed fraud outcomes.",
        "selected_model": best_name,
        "comparison": results,
        "feature_columns": FEATURE_COLUMNS,
        "feature_importance": feature_importance,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "class_balance": {"positive": int(y.sum()), "negative": int((1 - y).sum())},
    }
    META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def _feature_importance(model: Any, feature_names: list[str]) -> dict[str, float]:
    if hasattr(model, "named_steps") and "model" in model.named_steps:
        inner = model.named_steps["model"]
        if hasattr(inner, "coef_"):
            vals = np.abs(inner.coef_[0]).tolist()
            return {k: float(v) for k, v in sorted(zip(feature_names, vals), key=lambda x: -x[1])}
    if hasattr(model, "feature_importances_"):
        vals = model.feature_importances_.tolist()
        return {k: float(v) for k, v in sorted(zip(feature_names, vals), key=lambda x: -x[1])}
    return {k: 0.0 for k in feature_names}


def load_artifact():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model artifact not found. Run: python -m scripts.train_model")
    return joblib.load(MODEL_PATH)


def score_claims(data) -> pd.DataFrame:
    artifact = load_artifact()
    model = artifact["model"]
    iso = artifact["isolation_forest"]
    feature_cols = artifact["feature_columns"]
    df = build_features(_load_frame(data))
    X = df[feature_cols].fillna(0)
    fraud_prob = model.predict_proba(X)[:, 1]
    anomaly_raw = -iso.score_samples(X)
    anomaly_norm = (anomaly_raw - anomaly_raw.min()) / ((anomaly_raw.max() - anomaly_raw.min()) or 1.0)
    risk_score = (0.75 * fraud_prob) + (0.25 * anomaly_norm)
    df["fraud_probability"] = fraud_prob.round(4)
    df["anomaly_score"] = anomaly_norm.round(4)
    df["risk_score"] = risk_score.round(4)
    df["risk_band"] = pd.cut(df["risk_score"], bins=[-0.01, 0.4, 0.75, 1.01], labels=["low", "medium", "high"]).astype(str)
    reasons = []
    for _, row in df.iterrows():
        r = []
        if row.get("high_amount_flag"): r.append("High claim amount")
        if row.get("same_vehicle_repeat"): r.append("Repeated vehicle in claims")
        if row.get("same_shop_repeat"): r.append("Repeated repair shop")
        if row.get("claimant_claim_count", 0) >= 2: r.append("Claimant has multiple claims")
        if row.get("anomaly_score", 0) >= 0.7: r.append("Anomalous pattern vs peers (Isolation Forest)")
        if not r: r.append("No strong risk indicators from available fields")
        reasons.append(r[:4])
    df["top_reasons"] = reasons
    return df


def predict_single(claim: dict[str, Any]) -> dict[str, Any]:
    scored = score_claims(pd.DataFrame([claim]))
    row = scored.iloc[0].to_dict()
    keep = ["claim_id","claim_number","fraud_probability","anomaly_score","risk_score","risk_band","top_reasons","synthetic_fraud_label"]
    return {k: row.get(k) for k in keep if k in row}
