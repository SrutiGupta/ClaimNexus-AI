import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.db import SessionLocal
from app.etl.claims_etl import run_claims_etl


def main():
    parser = argparse.ArgumentParser(description="Run claims CSV ETL into warehouse tables")
    parser.add_argument("--csv", default="data/sample/claims_sample.csv", help="Path to claims CSV")
    args = parser.parse_args()
    csv_path = Path(args.csv)
    if not csv_path.is_absolute():
        csv_path = Path(__file__).resolve().parents[1] / csv_path
    db = SessionLocal()
    try:
        result = run_claims_etl(db, str(csv_path))
        print("ETL completed")
        print(f"source={result.source_file}")
        print(f"read={result.rows_read} valid={result.rows_valid} invalid={result.rows_invalid} duplicates={result.rows_duplicates}")
        print(f"loaded={result.rows_loaded} skipped_existing={result.rows_skipped_existing}")
        if result.errors:
            print(f"errors_sample={result.errors[:3]}")
    finally:
        db.close()


if __name__ == "__main__":
    main()
