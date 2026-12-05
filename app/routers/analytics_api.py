from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.db import get_db
from app.etl.claims_etl import _t, create_analytics_views, ensure_schemas_and_tables
from app.ml.fraud_model import predict_single, score_claims, train_models, MODEL_PATH
from app.network.graph_analysis import build_claim_graph, network_summary, related_claims

router = APIRouter(prefix="/api", tags=["api"])


def _rows(db: Session, sql: str, params=None):
    res = db.execute(text(sql), params or {})
    return [dict(r._mapping) for r in res.fetchall()]


_INITIALIZED_URLS: set[str] = set()


def _ensure(db: Session):
    url = str(db.bind.url) if db.bind else "default"
    if url not in _INITIALIZED_URLS:
        ensure_schemas_and_tables(db)
        create_analytics_views(db)
        _INITIALIZED_URLS.add(url)


def _fact_claims(db: Session):
    _ensure(db)
    return _rows(db, f"""SELECT claim_key as claim_id, claim_number, policy_key as policy_number, claimant_key as claimant_id,
        claim_type, claim_date_key as claim_date, incident_date, amount, paid_amount, status, vehicle_id, repair_shop, description
        FROM {_t(db,'fact_claim')} ORDER BY claim_date_key DESC NULLS LAST""" if db.bind and db.bind.dialect.name == 'postgresql'
        else f"""SELECT claim_key as claim_id, claim_number, policy_key as policy_number, claimant_key as claimant_id,
        claim_type, claim_date_key as claim_date, incident_date, amount, paid_amount, status, vehicle_id, repair_shop, description
        FROM {_t(db,'fact_claim')} ORDER BY claim_date_key DESC""")


@router.get("/claims")
def api_list_claims(limit: int = Query(100, ge=1, le=500), db: Session = Depends(get_db)):
    claims = _fact_claims(db)[:limit]
    # attach risk if model exists
    risk_map = {}
    if MODEL_PATH.exists() and claims:
        try:
            scored = score_claims(claims)
            for _, r in scored.iterrows():
                risk_map[str(r.get("claim_number"))] = {
                    "risk_score": float(r.get("risk_score", 0)),
                    "risk_band": str(r.get("risk_band", "low")),
                    "fraud_probability": float(r.get("fraud_probability", 0)),
                    "anomaly_score": float(r.get("anomaly_score", 0)),
                    "top_reasons": list(r.get("top_reasons", [])),
                }
        except Exception:
            risk_map = {}
    for c in claims:
        c["risk"] = risk_map.get(str(c.get("claim_number")))
    return {"count": len(claims), "items": claims}


@router.get("/claims/{claim_number}")
def api_claim_detail(claim_number: str, db: Session = Depends(get_db)):
    claims = _fact_claims(db)
    match = next((c for c in claims if str(c.get("claim_number")) == claim_number or str(c.get("claim_id")) == claim_number), None)
    if not match:
        raise HTTPException(status_code=404, detail="Claim not found in warehouse. Run ETL first.")
    risk = None
    if MODEL_PATH.exists():
        try:
            risk = predict_single(match)
        except Exception as e:
            risk = {"error": str(e)}
    related = related_claims(claims, str(match.get("claim_number")))
    return {"claim": match, "risk": risk, "related_claims": related["related_claims"], "connected_entities": related["connected_entities"], "suspicious_patterns": related["suspicious_patterns"]}


@router.post("/claims/{claim_number}/predict-risk")
def api_predict_risk(claim_number: str, db: Session = Depends(get_db)):
    claims = _fact_claims(db)
    match = next((c for c in claims if str(c.get("claim_number")) == claim_number or str(c.get("claim_id")) == claim_number), None)
    if not match:
        raise HTTPException(status_code=404, detail="Claim not found in warehouse. Run ETL first.")
    if not MODEL_PATH.exists():
        # train on available data for convenience (synthetic labels clearly marked)
        train_models(claims)
    pred = predict_single(match)
    pred["label_note"] = "Risk is based on a synthetic-proxy training label, not confirmed fraud. Never auto-reject a claim based on this score."
    return pred


@router.post("/ml/train")
def api_train_model(db: Session = Depends(get_db)):
    claims = _fact_claims(db)
    if len(claims) < 10:
        raise HTTPException(status_code=400, detail="Need at least 10 claims in warehouse to train. Run ETL first.")
    meta = train_models(claims)
    return meta


@router.get("/analytics/overview")
def api_analytics_overview(db: Session = Depends(get_db)):
    _ensure(db)
    fact = _t(db, "fact_claim")
    total = _rows(db, f"SELECT COUNT(*) as total_claims, COALESCE(SUM(amount),0) as total_amount, COALESCE(AVG(amount),0) as avg_amount FROM {fact}")[0]
    # risk distribution from scored claims if model exists
    risk_dist = {"low": 0, "medium": 0, "high": 0}
    if MODEL_PATH.exists():
        claims = _fact_claims(db)
        if claims:
            try:
                scored = score_claims(claims)
                for k, v in scored["risk_band"].value_counts().to_dict().items():
                    risk_dist[str(k)] = int(v)
            except Exception:
                pass
    return {
        "total_claims": int(total["total_claims"]),
        "total_amount": float(total["total_amount"] or 0),
        "avg_amount": float(total["avg_amount"] or 0),
        "risk_distribution": risk_dist,
        "model_trained": MODEL_PATH.exists(),
        "label_note": "Risk bands are model-based using synthetic proxy labels (not confirmed fraud).",
    }


@router.get("/analytics/monthly")
def api_analytics_monthly(db: Session = Depends(get_db)):
    _ensure(db)
    view = "analytics.monthly_claims" if db.bind and db.bind.dialect.name == "postgresql" else "analytics_monthly_claims"
    return {"items": _rows(db, f"SELECT * FROM {view}")}


@router.get("/analytics/status")
def api_analytics_status(db: Session = Depends(get_db)):
    _ensure(db)
    view = "analytics.claim_status" if db.bind and db.bind.dialect.name == "postgresql" else "analytics_claim_status"
    return {"items": _rows(db, f"SELECT * FROM {view}")}


@router.get("/analytics/amounts")
def api_analytics_amounts(db: Session = Depends(get_db)):
    _ensure(db)
    view = "analytics.claim_amounts" if db.bind and db.bind.dialect.name == "postgresql" else "analytics_claim_amounts"
    return {"items": _rows(db, f"SELECT * FROM {view}")}


@router.get("/claims/{claim_number}/related")
def api_related_claims(claim_number: str, db: Session = Depends(get_db)):
    claims = _fact_claims(db)
    if not any(str(c.get("claim_number")) == claim_number for c in claims):
        raise HTTPException(status_code=404, detail="Claim not found in warehouse. Run ETL first.")
    return related_claims(claims, claim_number)


@router.get("/network/summary")
def api_network_summary(db: Session = Depends(get_db)):
    claims = _fact_claims(db)
    return network_summary(claims)


@router.get("/ml/status")
def api_ml_status():
    meta = {}
    meta_path = Path("artifacts/fraud_risk_model_meta.json")
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return {"model_trained": MODEL_PATH.exists(), "meta": meta}
