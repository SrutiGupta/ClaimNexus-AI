# ClaimNexus AI — Insurance Claims Intelligence & Analytics Platform

**ClaimNexus AI** is an end-to-end **Data Engineering, Machine Learning, Business Intelligence, and Multi-Agent AI** platform for BFSI (Insurance) claims intelligence. It ingests raw claims data through a validated ETL pipeline into a dimensional data warehouse, scores fraud risk using supervised ML and anomaly detection, uncovers entity-link rings with graph analysis, and surfaces actionable insights through an interactive React + Recharts BI dashboard and an evidence-grounded AI investigator.

---

## Key Capabilities

- **Data Engineering & Dimensional Warehouse (`app/etl/claims_etl.py`, `scripts/run_etl.py`):**
  - Python + Pandas CSV ETL with schema validation, type normalization, deduplication by stable `claim_number`, and idempotent warehouse loads.
  - Star-schema data warehouse (`staging_claims`, `dim_claimant`, `dim_policy`, `dim_date`, `fact_claim`, `etl_runs`) supporting both **PostgreSQL 16** (Docker) and **SQLite** (zero-config local mode).
  - Pre-built SQL analytics views (`monthly_claims`, `claim_status`, `claim_amounts`, `risk_distribution`).
- **Predictive ML & Anomaly Detection (`app/ml/fraud_model.py`, `scripts/train_model.py`):**
  - Automated model comparison across **Logistic Regression**, **Random Forest**, and **XGBoost** evaluated with Precision, Recall, F1, and PR-AUC.
  - **Isolation Forest** unsupervised anomaly scoring combined with interpretable, feature-level risk reasons.
- **Graph / Network Intelligence (`app/network/graph_analysis.py`):**
  - **NetworkX** bipartite entity graph linking claimants, policies, vehicles, and repair shops to detect repeated-entity patterns and connected claims.
- **Multi-Agent AI Pipeline & Evidence-Grounded RAG (`app/agents/`, `app/routers/investigation.py`):**
  - Modular multi-agent orchestration (Document, Coverage, Fraud, Settlement, Communication) with SQL-grounded coverage verification, prompt-injection scanning (`app/security.py`), and a hash-chained tamper-evident `AuditLog` (`app/audit.py`).
  - Evidence-grounded AI Investigator Q&A (`/api/investigation/ask`) that cites warehouse records and falls back cleanly to local evidence mode when no external LLM key is configured.
- **Interactive BI Dashboard & Review UI (`frontend/`, `app/templates/`):**
  - **React + TypeScript + Recharts** analytics dashboard featuring KPI cards, monthly trend charts, status & risk-band visualizations, claim drill-downs, network pattern tables, and an AI investigation console.
  - **FastAPI + Jinja2** human-in-the-loop review queue for maker-checker claim decisions.

---

## Architecture

```text
CSV / Sample Claims
   │
   ▼
Pandas ETL (validate, clean, deduplicate, idempotent load)
   │
   ▼
Data Warehouse (PostgreSQL 16 / SQLite)
   ├── staging_claims
   ├── dim_claimant / dim_policy / dim_date
   ├── fact_claim / etl_runs
   └── SQL Views: monthly_claims, claim_status, claim_amounts
   │
   ├──► Scikit-Learn + XGBoost + Isolation Forest (Risk Scoring)
   ├──► NetworkX Entity Graph (Connected Claims & Ring Detection)
   └──► Evidence-Grounded AI Investigator (Local Evidence / LLM RAG)
   │
   ▼
FastAPI REST APIs (port 8001)
   │
   ├──► React + TypeScript + Recharts BI Dashboard (port 5173)
   └──► Jinja2 Human-in-the-Loop Review Queue (port 8001/)
```

---

## Tech Stack

| Layer | Technologies |
|---|---|
| **Data Engineering** | Python 3.11, Pandas, SQLAlchemy, PostgreSQL 16, SQLite |
| **Machine Learning & Graph** | Scikit-learn, XGBoost, Isolation Forest, NetworkX, Joblib |
| **Backend & AI Agents** | FastAPI, Uvicorn, Pydantic, OpenAI / Azure OpenAI (optional), Azure Document Intelligence (optional), Jinja2 |
| **Frontend & BI Visualization** | React 19, TypeScript, Vite, Recharts |
| **Testing & Infra** | Pytest, Docker Compose |

---

## Project Setup & Quickstart (Local Mode — No Cloud Keys Required)

### 1. Clone & Configure Python Environment

**Windows (PowerShell):**
```powershell
git clone https://github.com/SrutiGupta/ClaimNexus-AI.git
cd ClaimNexus-AI
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

**macOS / Linux:**
```bash
git clone https://github.com/SrutiGupta/ClaimNexus-AI.git
cd ClaimNexus-AI
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env
```

### 2. Configure `.env`

For local SQLite mode (zero external dependencies):
```dotenv
DATABASE_URL=sqlite:///./local_claimnexus.db
ENV=local
```

For PostgreSQL (via Docker Compose):
```dotenv
DATABASE_URL=postgresql+psycopg://claims_app:claims_app_pw@localhost:5434/insurance_claims
```

*(Optional)* Add `OPENAI_API_KEY` or `AZURE_OPENAI_*` variables in `.env` to enable live LLM RAG responses in the AI Investigator and multi-agent pipeline. If omitted, the platform runs in deterministic local evidence mode.

### 3. Run ETL & Train ML Model

**Windows (PowerShell):**
```powershell
$env:DATABASE_URL="sqlite:///./local_claimnexus.db"
.\.venv\Scripts\python.exe -m scripts.run_etl --csv data/sample/claims_sample.csv
.\.venv\Scripts\python.exe -m scripts.train_model --data data/sample/claims_sample.csv
```

**macOS / Linux:**
```bash
export DATABASE_URL="sqlite:///./local_claimnexus.db"
.venv/bin/python -m scripts.run_etl --csv data/sample/claims_sample.csv
.venv/bin/python -m scripts.train_model --data data/sample/claims_sample.csv
```

### 4. Start Backend & Frontend

**Terminal 1 — FastAPI Backend (Windows PowerShell):**
```powershell
$env:DATABASE_URL="sqlite:///./local_claimnexus.db"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8001
```

**Terminal 1 — FastAPI Backend (macOS / Linux):**
```bash
export DATABASE_URL="sqlite:///./local_claimnexus.db"
.venv/bin/python -m uvicorn app.main:app --reload --port 8001
```

**Terminal 2 — React BI Dashboard (Windows / macOS / Linux):**
```bash
cd frontend
npm install
npm run dev
```

Open in your browser:
- **BI & Analytics Dashboard:** `http://localhost:5173`
- **FastAPI Interactive Docs (Swagger):** `http://localhost:8001/docs`
- **Jinja2 Review Queue:** `http://localhost:8001/`

---

## Run with PostgreSQL (Docker)

```powershell
docker compose up -d postgres
$env:DATABASE_URL="postgresql+psycopg://claims_app:claims_app_pw@localhost:5434/insurance_claims"
.\.venv\Scripts\python.exe scripts/init_db.py
.\.venv\Scripts\python.exe -m scripts.run_etl --csv data/sample/claims_sample.csv
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8001
```

---

## Key API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Service health check |
| `POST` | `/ingestion/run-sample` | Run ETL pipeline on sample claims CSV |
| `POST` | `/ingestion/claims-csv` | Upload and ingest a custom claims CSV |
| `GET` | `/api/claims` | List warehouse claims with attached ML risk scores |
| `GET` | `/api/claims/{claim_number}` | Claim detail, risk breakdown, and connected entities |
| `POST` | `/api/claims/{claim_number}/predict-risk` | Score a single claim |
| `POST` | `/api/ml/train` | Train and benchmark fraud-risk models |
| `GET` | `/api/analytics/overview` | Warehouse KPIs and risk-band distribution |
| `GET` | `/api/analytics/monthly` | Monthly claim volume and amount trends |
| `GET` | `/api/analytics/status` | Claim counts by status |
| `GET` | `/api/analytics/amounts` | Claim amount distribution |
| `GET` | `/api/network/summary` | NetworkX graph summary & repeated-entity patterns |
| `POST` | `/api/investigation/ask` | Evidence-grounded AI Investigator Q&A |
| `GET` | `/audit/verify_chain` | Verify hash-chain integrity of audit logs |

---

## Running Tests & Frontend Build

```powershell
# Backend test suite (ETL, ML, NetworkX graph, FastAPI APIs)
.\.venv\Scripts\python.exe -m pytest -v

# Frontend TypeScript check & production build
cd frontend
npm run build
```

---

## Governance & Safety Guardrails

- **Decision Support Only:** Risk scores are trained on synthetic rule-based proxy labels for triage and investigation support—never as confirmed fraud outcomes.
- **Human-in-the-Loop:** Neither the ML model nor the AI Investigator auto-rejects claims; adverse or high-risk claims route to human review.
- **Evidence Grounding:** The AI Investigator strictly cites stored warehouse records and explicitly reports missing evidence rather than fabricating details.
