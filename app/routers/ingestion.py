from __future__ import annotations

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.db import get_db
from app.etl.claims_etl import create_analytics_views, run_claims_etl, ensure_schemas_and_tables, _t

router = APIRouter(prefix="/ingestion", tags=["ingestion"])


@router.post("/claims-csv")
async def ingest_claims_csv(file: UploadFile = File(...), db: Session = Depends(get_db)):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a .csv file")
    content = await file.read()
    tmp_path = f"data/sample/_upload_{file.filename}"
    import os
    os.makedirs("data/sample", exist_ok=True)
    with open(tmp_path, "wb") as f:
        f.write(content)
    try:
        result = run_claims_etl(db, tmp_path)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"ETL failed: {exc}") from exc
    return {
        "status": "completed",
        "source_file": result.source_file,
        "rows_read": result.rows_read,
        "rows_valid": result.rows_valid,
        "rows_invalid": result.rows_invalid,
        "rows_duplicates": result.rows_duplicates,
        "rows_loaded": result.rows_loaded,
        "rows_skipped_existing": result.rows_skipped_existing,
        "errors": result.errors[:20],
    }


@router.post("/run-sample")
def run_sample_etl(db: Session = Depends(get_db)):
    import os
    path = "data/sample/claims_sample.csv"
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail=f"Sample CSV not found: {path}")
    result = run_claims_etl(db, path)
    return {
        "status": "completed",
        "source_file": result.source_file,
        "rows_read": result.rows_read,
        "rows_valid": result.rows_valid,
        "rows_invalid": result.rows_invalid,
        "rows_duplicates": result.rows_duplicates,
        "rows_loaded": result.rows_loaded,
        "rows_skipped_existing": result.rows_skipped_existing,
        "errors": result.errors[:20],
    }
