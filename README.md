# ClaimSure AI - Insurance Claims Intelligence MVP

This repository extends the original Azure/OpenAI insurance-claims processing app into a working local MVP for claims ingestion, warehouse analytics, fraud-risk scoring, network analysis, and evidence-grounded investigation.

## What is implemented

- **Existing (preserved):** FastAPI app, PostgreSQL/SQLAlchemy models, Azure OpenAI + Azure Document Intelligence config, multi-agent claim pipeline, SQL-grounded coverage checks, audit logs/hash chain, Jinja review dashboard.
- **Data engineering:** Python + Pandas CSV ETL (scripts/run_etl.py) with validation, cleaning, dedupe (stable claim number), idempotent warehouse loads, staging/warehouse/analytics schemas, fact/dimension tables, SQL analytics views.
- **Machine learning:** Scikit-learn fraud-risk model + model comparison (Logistic Regression / Random Forest / XGBoost when available), train/test split, precision/recall/F1/PR-AUC, Isolation Forest anomaly detection, risk score + interpretable reasons.
- **Network analysis:** NetworkX graph linking claimants, vehicles, repair shops; related-claim and repeated-entity pattern detection.
- **Backend APIs:** FastAPI endpoints for ETL ingestion, claim list/detail, risk prediction, related claims, analytics, network summary, and AI investigation Q&A.
- **Frontend:** React + TypeScript dashboard (Vite) connected to live FastAPI APIs.
- **AI investigation:** Evidence-grounded claim Q&A. Uses local evidence mode when Azure/OpenAI is not configured; can use configured LLM for RAG-style answer. Never invents missing evidence.

## Not implemented (explicit)

- No Airflow, PySpark, computer vision, speech engineering, or cloud deployment.
- No automatic claim rejection/approval based only on ML.
- ML labels are **synthetic proxy labels** for demo/training only (not confirmed fraud outcomes).

## Architecture

`	ext
CSV / sample claims
   -> Pandas ETL (validate, clean, dedupe, idempotent)
   -> PostgreSQL/SQLite warehouse tables
      - staging.staging_claims
      - warehouse.dim_claimant / dim_policy / dim_date
      - warehouse.fact_claim / etl_runs
      - analytics views: monthly_claims, claim_status, claim_amounts, risk_distribution
   -> ML scoring (Scikit-learn + Isolation Forest) + NetworkX graph
   -> FastAPI APIs
   -> React dashboard / AI investigator

Existing pipeline (preserved):
PDF/claim text -> Document/Coverage/Fraud/Settlement/Communication agents -> audit logs + Jinja review UI
`

## Tech stack

- Python 3.10+ (tested with 3.10), FastAPI, SQLAlchemy, PostgreSQL, SQLite (local tests)
- Pandas, Scikit-learn, XGBoost, NetworkX, Joblib, Pytest
- React, TypeScript, Vite, Recharts
- Azure OpenAI / Azure Document Intelligence (optional for local ETL/ML/dashboard)

## Setup

### 1. Python environment

Windows PowerShell:

`powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
`

macOS/Linux:

`ash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env
`

### 2. Environment variables (.env)

Minimum for local ETL/ML/dashboard (no Azure required):

`dotenv
DATABASE_URL=sqlite:///./local_claimsure.db
ENV=local
`

PostgreSQL (Docker) option:

`dotenv
DATABASE_URL=postgresql+psycopg://claims_app:claims_app_pw@localhost:5434/insurance_claims
`

Azure (optional, only for LLM/Doc Intelligence features):

`dotenv
LLM_PROVIDER=azure_openai
AZURE_OPENAI_API_KEY=<real-key>
AZURE_OPENAI_ENDPOINT=https://<your-resource>.openai.azure.com/
AZURE_OPENAI_API_VERSION=2024-10-21
AZURE_OPENAI_DEPLOYMENT=<deployment-name>
AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT=https://<your-resource>.cognitiveservices.azure.com/
AZURE_DOCUMENT_INTELLIGENCE_KEY=<real-key>
`

If Azure values are placeholders/missing, local ETL/ML/dashboard/investigation still work (investigation uses local evidence mode).

## Run locally (working MVP flow)

Set DB (PowerShell):

`powershell
="sqlite:///./local_claimsure.db"
`

Run ETL:

`powershell
.\.venv\Scripts\python.exe -m scripts.run_etl --csv data/sample/claims_sample.csv
`

Train ML model:

`powershell
.\.venv\Scripts\python.exe -m scripts.train_model --data data/sample/claims_sample.csv
`

Start backend:

`powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8001
`

Start frontend (new terminal):

`powershell
cd frontend
npm install
npm run dev
`

Open:
- Frontend: http://localhost:5173
- API docs: http://localhost:8001/docs
- Existing Jinja dashboard: http://localhost:8001/

## Run with PostgreSQL (Docker)

`powershell
docker compose up -d postgres
="postgresql+psycopg://claims_app:claims_app_pw@localhost:5434/insurance_claims"
.\.venv\Scripts\python.exe scripts/init_db.py
.\.venv\Scripts\python.exe -m scripts.run_etl --csv data/sample/claims_sample.csv
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8001
`

## Key API endpoints

- POST /ingestion/run-sample - run sample CSV ETL
- POST /ingestion/claims-csv - upload CSV and ingest
- GET /api/claims - list warehouse claims (+ risk if model trained)
- GET /api/claims/{claim_number} - claim detail + risk + related/network
- POST /api/claims/{claim_number}/predict-risk - score one claim
- POST /api/ml/train - train model from warehouse claims
- GET /api/analytics/overview|monthly|status|amounts - analytics
- GET /api/claims/{claim_number}/related - related claims/network patterns
- GET /api/network/summary - graph summary
- POST /api/investigation/ask - evidence-grounded investigator Q&A

## Tests

`powershell
.\.venv\Scripts\python.exe -m pytest tests/test_etl.py tests/test_ml.py tests/test_network.py tests/test_api.py -q
`

Frontend build:

`powershell
cd frontend
npm run build
`

## Safety / interpretation notes

- Risk scores are for triage/investigation support only.
- The model is trained on synthetic proxy labels in this MVP; do not treat scores as confirmed fraud.
- The UI and API do not auto-reject claims.
- AI investigator answers should cite available evidence and report missing evidence.
