from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import threading
from typing import Any

import pandas as pd
from sqlalchemy import text
from sqlalchemy.orm import Session

_DDL_LOCK = threading.Lock()

REQUIRED_COLUMNS = {
    "claim_id",
    "claim_number",
    "policy_number",
    "claimant_name",
    "claim_type",
    "claim_date",
    "amount",
    "status",
}
ALLOWED_STATUSES = {"approved", "pending", "rejected", "investigate", "executed", "closed", "exception"}


@dataclass
class EtlResult:
    source_file: str
    rows_read: int = 0
    rows_valid: int = 0
    rows_invalid: int = 0
    rows_duplicates: int = 0
    rows_loaded: int = 0
    rows_skipped_existing: int = 0
    errors: list[dict[str, Any]] = field(default_factory=list)


def _clean_str(value: Any) -> str | None:
    if pd.isna(value):
        return None
    s = str(value).strip()
    return s or None


def _parse_date(value: Any) -> str | None:
    if pd.isna(value) or str(value).strip() == "":
        return None
    dt = pd.to_datetime(value, errors="coerce")
    if pd.isna(dt):
        return None
    return dt.date().isoformat()


def _parse_float(value: Any) -> float | None:
    if pd.isna(value) or str(value).strip() == "":
        return None
    num = pd.to_numeric(value, errors="coerce")
    if pd.isna(num):
        return None
    return float(num)


def validate_and_clean(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    errors: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    for idx, raw in df.iterrows():
        row = {c: _clean_str(raw.get(c)) for c in df.columns}
        missing = [c for c in REQUIRED_COLUMNS if not row.get(c)]
        amount = _parse_float(raw.get("amount"))
        paid_amount = _parse_float(raw.get("paid_amount"))
        claim_date = _parse_date(raw.get("claim_date"))
        incident_date = _parse_date(raw.get("incident_date"))
        status = (row.get("status") or "").lower()
        claim_type = (row.get("claim_type") or "").lower()

        row_errors = []
        if missing:
            row_errors.append(f"missing required fields: {missing}")
        if row.get("claim_id") is None and row.get("claim_number") is None:
            row_errors.append("missing stable identifier (claim_id or claim_number)")
        if amount is None:
            row_errors.append("amount is missing or invalid")
        elif amount < 0:
            row_errors.append("amount must be non-negative")
        if paid_amount is not None and paid_amount < 0:
            row_errors.append("paid_amount must be non-negative")
        if row.get("claim_date") and claim_date is None:
            row_errors.append("claim_date is invalid")
        if row.get("incident_date") and incident_date is None:
            row_errors.append("incident_date is invalid")
        if status and status not in ALLOWED_STATUSES:
            row_errors.append(f"invalid status: {status}")
        if claim_type and claim_type not in {"health", "auto", "property", "unknown"}:
            row_errors.append(f"invalid claim_type: {claim_type}")

        if row_errors:
            errors.append({"row": int(idx) + 2, "claim_id": row.get("claim_id"), "errors": row_errors})
            continue

        rows.append(
            {
                "claim_id": row.get("claim_id") or row.get("claim_number"),
                "claim_number": row.get("claim_number") or row.get("claim_id"),
                "policy_number": row.get("policy_number"),
                "claimant_name": row.get("claimant_name"),
                "claimant_external_id": row.get("claimant_id"),
                "claim_type": claim_type or "unknown",
                "claim_date": claim_date,
                "incident_date": incident_date,
                "amount": amount,
                "paid_amount": paid_amount if paid_amount is not None else 0.0,
                "status": status or "pending",
                "vehicle_id": row.get("vehicle_id"),
                "repair_shop": row.get("repair_shop"),
                "description": row.get("description"),
            }
        )

    clean = pd.DataFrame(rows)
    if not clean.empty:
        clean["dedupe_key"] = clean["claim_number"].fillna(clean["claim_id"])
        before = len(clean)
        clean = clean.drop_duplicates(subset=["dedupe_key"], keep="last").copy()
        clean.attrs["duplicates_removed"] = before - len(clean)
    else:
        clean.attrs["duplicates_removed"] = 0
    return clean, errors


def _is_pg(db: Session) -> bool:
    return bool(db.bind and db.bind.dialect.name == "postgresql")


def _t(db: Session, name: str) -> str:
    # table name helper
    if _is_pg(db):
        mapping = {
            "staging_claims": "staging.staging_claims",
            "dim_claimant": "warehouse.dim_claimant",
            "dim_policy": "warehouse.dim_policy",
            "dim_date": "warehouse.dim_date",
            "fact_claim": "warehouse.fact_claim",
            "etl_runs": "warehouse.etl_runs",
            "ml_risk_scores": "warehouse.ml_risk_scores",
        }
        return mapping.get(name, name)
    return name


def ensure_schemas_and_tables(db: Session) -> None:
    with _DDL_LOCK:
        if _is_pg(db):
            db.execute(text("CREATE SCHEMA IF NOT EXISTS staging"))
            db.execute(text("CREATE SCHEMA IF NOT EXISTS warehouse"))
            db.execute(text("CREATE SCHEMA IF NOT EXISTS analytics"))
        db.execute(text(f"""
            CREATE TABLE IF NOT EXISTS {_t(db,'staging_claims')} (
                claim_id TEXT, claim_number TEXT, policy_number TEXT, claimant_name TEXT, claimant_external_id TEXT,
                claim_type TEXT, claim_date TEXT, incident_date TEXT, amount DOUBLE PRECISION, paid_amount DOUBLE PRECISION,
                status TEXT, vehicle_id TEXT, repair_shop TEXT, description TEXT, source_file TEXT, loaded_at TEXT, dedupe_key TEXT
            )"""))
        db.execute(text(f"CREATE TABLE IF NOT EXISTS {_t(db,'dim_claimant')} (claimant_key TEXT PRIMARY KEY, claimant_external_id TEXT, claimant_name TEXT)"))
        db.execute(text(f"CREATE TABLE IF NOT EXISTS {_t(db,'dim_policy')} (policy_key TEXT PRIMARY KEY, policy_number TEXT UNIQUE)"))
        db.execute(text(f"CREATE TABLE IF NOT EXISTS {_t(db,'dim_date')} (date_key TEXT PRIMARY KEY, full_date TEXT, year INTEGER, month INTEGER, day INTEGER)"))
        db.execute(text(f"""
            CREATE TABLE IF NOT EXISTS {_t(db,'fact_claim')} (
                claim_key TEXT PRIMARY KEY, claim_number TEXT UNIQUE, policy_key TEXT, claimant_key TEXT, claim_date_key TEXT,
                incident_date TEXT, claim_type TEXT, status TEXT, amount DOUBLE PRECISION, paid_amount DOUBLE PRECISION,
                vehicle_id TEXT, repair_shop TEXT, description TEXT, source_file TEXT, loaded_at TEXT
            )"""))
        db.execute(text(f"""
            CREATE TABLE IF NOT EXISTS {_t(db,'etl_runs')} (
                run_id TEXT PRIMARY KEY, source_file TEXT, started_at TEXT, finished_at TEXT, rows_read INTEGER, rows_valid INTEGER,
                rows_invalid INTEGER, rows_duplicates INTEGER, rows_loaded INTEGER, rows_skipped_existing INTEGER, status TEXT, error_summary TEXT
            )"""))
        db.commit()


def _upsert_dim_date(db: Session, date_str: str | None) -> str | None:
    if not date_str:
        return None
    dt = datetime.fromisoformat(date_str)
    key = dt.strftime("%Y%m%d")
    exists = db.execute(text(f"SELECT date_key FROM {_t(db,'dim_date')} WHERE date_key=:k"), {"k": key}).fetchone()
    if not exists:
        db.execute(text(f"INSERT INTO {_t(db,'dim_date')} (date_key, full_date, year, month, day) VALUES (:k,:f,:y,:m,:d)"),
                   {"k": key, "f": date_str, "y": dt.year, "m": dt.month, "d": dt.day})
    return key


def load_clean_claims(db: Session, clean: pd.DataFrame, source_file: str) -> tuple[int, int]:
    loaded = 0
    skipped = 0
    now = datetime.now(timezone.utc).isoformat()
    for _, r in clean.iterrows():
        claim_number = r["claim_number"]
        exists = db.execute(text(f"SELECT claim_key FROM {_t(db,'fact_claim')} WHERE claim_number=:n"), {"n": claim_number}).fetchone()
        if exists:
            skipped += 1
            continue
        policy_key = r["policy_number"] or "UNKNOWN_POLICY"
        claimant_key = r.get("claimant_external_id") or f"NAME:{r.get('claimant_name') or 'UNKNOWN'}"

        if _is_pg(db):
            db.execute(text(f"INSERT INTO {_t(db,'dim_policy')} (policy_key, policy_number) VALUES (:k,:n) ON CONFLICT (policy_key) DO NOTHING"), {"k": policy_key, "n": r.get("policy_number")})
            db.execute(text(f"INSERT INTO {_t(db,'dim_claimant')} (claimant_key, claimant_external_id, claimant_name) VALUES (:k,:eid,:n) ON CONFLICT (claimant_key) DO NOTHING"), {"k": claimant_key, "eid": r.get("claimant_external_id"), "n": r.get("claimant_name")})
        else:
            db.execute(text(f"INSERT OR IGNORE INTO {_t(db,'dim_policy')} (policy_key, policy_number) VALUES (:k,:n)"), {"k": policy_key, "n": r.get("policy_number")})
            db.execute(text(f"INSERT OR IGNORE INTO {_t(db,'dim_claimant')} (claimant_key, claimant_external_id, claimant_name) VALUES (:k,:eid,:n)"), {"k": claimant_key, "eid": r.get("claimant_external_id"), "n": r.get("claimant_name")})

        claim_date_key = _upsert_dim_date(db, r.get("claim_date"))
        params = {
            "claim_key": r["claim_id"], "claim_number": claim_number, "policy_key": policy_key, "claimant_key": claimant_key,
            "claim_date_key": claim_date_key, "incident_date": r.get("incident_date"), "claim_type": r.get("claim_type"),
            "status": r.get("status"), "amount": float(r.get("amount") or 0), "paid_amount": float(r.get("paid_amount") or 0),
            "vehicle_id": r.get("vehicle_id"), "repair_shop": r.get("repair_shop"), "description": r.get("description"),
            "source_file": source_file, "loaded_at": now,
        }
        ins = f"""INSERT INTO {_t(db,'fact_claim')}
            (claim_key,claim_number,policy_key,claimant_key,claim_date_key,incident_date,claim_type,status,amount,paid_amount,vehicle_id,repair_shop,description,source_file,loaded_at)
            VALUES (:claim_key,:claim_number,:policy_key,:claimant_key,:claim_date_key,:incident_date,:claim_type,:status,:amount,:paid_amount,:vehicle_id,:repair_shop,:description,:source_file,:loaded_at)"""
        if _is_pg(db):
            db.execute(text(ins + " ON CONFLICT (claim_number) DO NOTHING"), params)
        else:
            db.execute(text(ins.replace("INSERT INTO", "INSERT OR IGNORE INTO", 1)), params)

        db.execute(text(f"""INSERT INTO {_t(db,'staging_claims')}
            (claim_id,claim_number,policy_number,claimant_name,claimant_external_id,claim_type,claim_date,incident_date,amount,paid_amount,status,vehicle_id,repair_shop,description,source_file,loaded_at,dedupe_key)
            VALUES (:claim_id,:claim_number,:policy_number,:claimant_name,:claimant_external_id,:claim_type,:claim_date,:incident_date,:amount,:paid_amount,:status,:vehicle_id,:repair_shop,:description,:source_file,:loaded_at,:dedupe_key)"""),
            {"claim_id": r["claim_id"], "claim_number": claim_number, "policy_number": r.get("policy_number"), "claimant_name": r.get("claimant_name"),
             "claimant_external_id": r.get("claimant_external_id"), "claim_type": r.get("claim_type"), "claim_date": r.get("claim_date"), "incident_date": r.get("incident_date"),
             "amount": float(r.get("amount") or 0), "paid_amount": float(r.get("paid_amount") or 0), "status": r.get("status"), "vehicle_id": r.get("vehicle_id"),
             "repair_shop": r.get("repair_shop"), "description": r.get("description"), "source_file": source_file, "loaded_at": now, "dedupe_key": claim_number})
        loaded += 1
    db.commit()
    return loaded, skipped


def _table_exists(db: Session, name: str) -> bool:
    if _is_pg(db):
        row = db.execute(text("SELECT to_regclass(:n)"), {"n": f"warehouse.{name}"}).fetchone()
        return row is not None and row[0] is not None
    row = db.execute(text("SELECT name FROM sqlite_master WHERE type='table' AND name=:n"), {"n": name}).fetchone()
    return row is not None


def create_analytics_views(db: Session) -> None:
    with _DDL_LOCK:
        view_prefix = "analytics." if _is_pg(db) else "analytics_"
        fact = _t(db, "fact_claim")
        for v in ["monthly_claims", "claim_status", "claim_amounts", "risk_distribution"]:
            db.execute(text(f"DROP VIEW IF EXISTS {view_prefix}{v}"))
        db.execute(text(f"""CREATE VIEW {view_prefix}monthly_claims AS
            SELECT substr(claim_date_key,1,6) AS month, COUNT(*) AS claim_count, SUM(amount) AS total_amount
            FROM {fact} WHERE claim_date_key IS NOT NULL GROUP BY substr(claim_date_key,1,6) ORDER BY month"""))
        db.execute(text(f"""CREATE VIEW {view_prefix}claim_status AS
            SELECT status, COUNT(*) AS claim_count, SUM(amount) AS total_amount FROM {fact} GROUP BY status"""))
        db.execute(text(f"""CREATE VIEW {view_prefix}claim_amounts AS
            SELECT claim_type, COUNT(*) AS claim_count, AVG(amount) AS avg_amount, MIN(amount) AS min_amount, MAX(amount) AS max_amount, SUM(amount) AS total_amount
            FROM {fact} GROUP BY claim_type"""))
        if _table_exists(db, "ml_risk_scores"):
            risk = _t(db, "ml_risk_scores")
            db.execute(text(f"""CREATE VIEW {view_prefix}risk_distribution AS
                SELECT CASE WHEN risk_score >= 0.75 THEN 'high' WHEN risk_score >= 0.40 THEN 'medium' ELSE 'low' END AS risk_band,
                       COUNT(*) AS claim_count FROM {risk} GROUP BY 1"""))
        else:
            db.execute(text(f"CREATE VIEW {view_prefix}risk_distribution AS SELECT 'low' AS risk_band, 0 AS claim_count WHERE 1=0"))
        db.commit()


def run_claims_etl(db: Session, csv_path: str) -> EtlResult:
    import json
    started = datetime.now(timezone.utc).isoformat()
    result = EtlResult(source_file=str(csv_path))
    ensure_schemas_and_tables(db)
    df = pd.read_csv(csv_path)
    result.rows_read = len(df)
    clean, errors = validate_and_clean(df)
    result.errors = errors
    result.rows_invalid = len(errors)
    result.rows_duplicates = int(clean.attrs.get("duplicates_removed", 0))
    result.rows_valid = len(clean)
    loaded, skipped = load_clean_claims(db, clean, source_file=str(csv_path))
    result.rows_loaded = loaded
    result.rows_skipped_existing = skipped
    create_analytics_views(db)
    run_id = f"etl_{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S%f')}"
    db.execute(text(f"""INSERT INTO {_t(db,'etl_runs')} (run_id,source_file,started_at,finished_at,rows_read,rows_valid,rows_invalid,rows_duplicates,rows_loaded,rows_skipped_existing,status,error_summary)
        VALUES (:run_id,:source_file,:started_at,:finished_at,:rows_read,:rows_valid,:rows_invalid,:rows_duplicates,:rows_loaded,:rows_skipped_existing,:status,:error_summary)"""),
        {"run_id": run_id, "source_file": str(csv_path), "started_at": started, "finished_at": datetime.now(timezone.utc).isoformat(),
         "rows_read": result.rows_read, "rows_valid": result.rows_valid, "rows_invalid": result.rows_invalid,
         "rows_duplicates": result.rows_duplicates, "rows_loaded": result.rows_loaded, "rows_skipped_existing": result.rows_skipped_existing,
         "status": "completed", "error_summary": json.dumps(result.errors[:20], ensure_ascii=False)})
    db.commit()
    return result
