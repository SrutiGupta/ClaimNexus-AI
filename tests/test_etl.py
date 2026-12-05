import os
import sys
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.etl.claims_etl import create_analytics_views, run_claims_etl, validate_and_clean


def make_session(tmp_path):
    db_path = tmp_path / "test.db"
    engine = create_engine(f"sqlite:///{db_path}", future=True)
    Session = sessionmaker(bind=engine, future=True)
    return Session()


def test_validate_and_clean_flags_bad_rows():
    df = pd.read_csv("data/sample/claims_sample.csv")
    clean, errors = validate_and_clean(df)
    assert len(df) == 26
    assert len(clean) == 23
    assert len(errors) == 2
    messages = " ".join(str(e["errors"]) for e in errors)
    assert "missing required fields" in messages
    assert "amount must be non-negative" in messages


def test_etl_is_idempotent(tmp_path):
    db = make_session(tmp_path)
    try:
        r1 = run_claims_etl(db, "data/sample/claims_sample.csv")
        r2 = run_claims_etl(db, "data/sample/claims_sample.csv")
        assert r1.rows_loaded == 23
        assert r1.rows_invalid == 2
        assert r1.rows_duplicates == 1
        assert r2.rows_loaded == 0
        assert r2.rows_skipped_existing == 23
        count = db.execute(text("SELECT COUNT(*) FROM fact_claim")).scalar_one()
        assert count == 23
        # staging records valid rows each run (audit of loads) but fact not duplicated
        staging = db.execute(text("SELECT COUNT(*) FROM staging_claims")).scalar_one()
        assert staging == 23
    finally:
        db.close()


def test_analytics_views_created(tmp_path):
    db = make_session(tmp_path)
    try:
        run_claims_etl(db, "data/sample/claims_sample.csv")
        monthly = db.execute(text("SELECT * FROM analytics_monthly_claims")).fetchall()
        status = db.execute(text("SELECT * FROM analytics_claim_status")).fetchall()
        amounts = db.execute(text("SELECT * FROM analytics_claim_amounts")).fetchall()
        assert len(monthly) >= 1
        assert len(status) >= 1
        assert len(amounts) >= 1
    finally:
        db.close()
