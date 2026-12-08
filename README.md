# ClaimNexus AI — Insurance Claims Intelligence & Analytics Platform

**ClaimNexus AI** is an end-to-end **Data Engineering, Machine Learning, Business Intelligence, and Multi-Agent AI** platform for BFSI (Insurance) claims intelligence. It ingests raw claims data through a validated ETL pipeline into a dimensional data warehouse, scores fraud risk using supervised ML and anomaly detection, uncovers entity-link rings with graph analysis, and surfaces actionable insights through an interactive React + Recharts BI dashboard and an evidence-grounded AI investigator.

---

## Dashboard & Analytics Preview

### 1. Executive Overview & BI KPIs
![ClaimNexus AI Overview Dashboard](docs/screenshots/overview.png)

### 2. Warehouse SQL Analytics (Monthly Trends & Claim Amounts)
![ClaimNexus AI Analytics Dashboard](docs/screenshots/analytics.png)

### 3. Fraud-Risk Model Benchmarking & Feature Importance
![ClaimNexus AI Risk Analysis](docs/screenshots/risk_analysis.png)

### 4. NetworkX Entity-Link & Ring Detection Graph
![ClaimNexus AI Claim Network](docs/screenshots/claim_network.png)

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
- **RAG-Based Policy Document Analysis (`app/rag/`, `app/routers/documents.py`):**
  - Indexes uploaded policy PDFs with PyMuPDF text extraction, configurable chunking, Gemini embeddings, and a persisted FAISS vector store; stores document and chunk metadata in PostgreSQL.
  - Adds page-level document citations to AI Investigation answers and reports insufficient evidence instead of guessing when retrieved passages do not cover the question.
- **Interactive BI Dashboard & Review UI (`frontend/`, `app/templates/`):**
  - **React + TypeScript + Recharts** analytics dashboard featuring KPI cards, monthly trend charts, status & risk-band visualizations, claim drill-downs, network pattern tables, and an AI investigation console.
  - **FastAPI + Jinja2** human-in-the-loop review queue for maker-checker claim decisions.

---

## RAG-Based Policy Document Analysis

ClaimNexus AI includes a retrieval-augmented generation (RAG) layer for uploaded policy PDFs. It is independent of the claims agent pipeline: it grounds AI Investigation answers in the contents of uploaded policy documents, alongside warehouse claim records.

### Components

- **Gemini 2.5 Flash** (`GEMINI_MODEL`) for grounded chat responses.
- **PyMuPDF** for page-by-page PDF text extraction and PDF metadata (text-based PDFs, not OCR).
- **Chunking** with a configurable character window and overlap (`RAG_CHUNK_SIZE`, `RAG_CHUNK_OVERLAP`), preserving page numbers and character offsets.
- **Gemini embeddings** (`gemini-embedding-001`, 768 dimensions by default) for document chunks and retrieval queries.
- **FAISS** inner-product index over L2-normalized vectors (equivalent to cosine similarity), persisted under `artifacts/faiss`.
- **PostgreSQL** metadata in the `documents` and `document_chunks` tables for file details, status, SHA-256 hash, page numbers, chunk text/offsets, and FAISS row IDs.
- Content-hash deduplication so re-uploading an already indexed PDF returns the existing document instead of duplicating chunks.

### RAG Architecture / Workflow

Indexing:

```text
PDF upload (/documents/upload)
   │
   ▼
PyMuPDF text extraction (per page + metadata)
   │
   ▼
Chunking (size + overlap, page/offset tracking)
   │
   ▼
Gemini embeddings (RETRIEVAL_DOCUMENT)
   │
   ├──► PostgreSQL: documents + document_chunks
   └──► FAISS index: artifacts/faiss/index.faiss
```

Investigation:

```text
User question (/api/investigation/ask)
   │
   ▼
Query embedding (RETRIEVAL_QUERY) → FAISS top-k search
   │
   ▼
Join FAISS rows to document/chunk metadata (page-level)
   │
   ▼
Merge with warehouse claim evidence (deduplicated, capped)
   │
   ▼
Gemini 2.5 Flash answer with bracketed citations
```

- Citations include the file name, page number, and chunk index for every retrieved PDF passage.
- If the retrieved evidence does not answer the question, the model is instructed to state that the evidence is insufficient rather than invent coverage terms.
- If Gemini is not configured, document evidence is skipped and the investigator falls back to local evidence mode.

### Document Management

The React frontend includes a **Policy Documents** page for:

- Uploading a PDF (maximum size controlled by `RAG_MAX_UPLOAD_MB`, default 25 MB) and indexing it.
- Viewing index counts (`Documents`, `Chunks`) and the embedding model/index statistics.
- Listing uploaded documents with status (`processing`, `indexed`, `failed`), page count, chunk count, and any indexing error.
- Inspecting document metadata and individual chunks with page numbers.
- Viewing page-level citations for retrieved PDF passages in the **AI Investigation** console.

### Configuration

RAG requires a Gemini API key for both embeddings and chat. Add the following to `.env` using your own values (placeholders shown below):

```dotenv
LLM_PROVIDER=gemini
GEMINI_API_KEY=<your-gemini-api-key>
GEMINI_MODEL=gemini-2.5-flash
GEMINI_EMBEDDING_MODEL=gemini-embedding-001
GEMINI_EMBEDDING_DIM=768

RAG_CHUNK_SIZE=1000
RAG_CHUNK_OVERLAP=150
RAG_TOP_K=5
RAG_MIN_SCORE=0.0
RAG_MAX_EVIDENCE=12
RAG_UPLOAD_DIR=data/uploads
RAG_FAISS_DIR=artifacts/faiss
RAG_MAX_UPLOAD_MB=25
```

Never commit a real key to the repository. `GEMINI_API_KEY` is required to generate embeddings and to produce LLM answers; without it, PDF indexing fails and AI Investigation uses local evidence mode.

### How to Test RAG

1. Configure `.env` with a valid `GEMINI_API_KEY` and `LLM_PROVIDER=gemini`, then start the backend and frontend as described above.
2. Load sample claims with the ETL step so the claim number you ask about exists in the warehouse.
3. Open the **Policy Documents** page (`http://localhost:5173`, Documents tab) and upload a text-based policy PDF.
4. Confirm the document status becomes `indexed`; check the Documents/Chunks counters and inspect a few chunks to verify page numbers.
5. Open **AI Investigation**, enter a warehouse claim number, and ask a policy question. The answer should cite retrieved PDF passages as `[n]` and list file/page/chunk citations below.

Example policy questions:

- "What does the policy say about coverage for theft?"
- "Is accidental vehicle damage covered, and what exclusions apply?"
- "What is the waiting period, and has it elapsed for this incident?"
- "Does the policy cover water damage from a burst pipe?"
- "Which documents are required to support this claim under the policy?"

If the uploaded policy does not contain the answer, the response should say the evidence is insufficient instead of guessing.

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
| **Backend & AI Agents** | FastAPI, Uvicorn, Pydantic, OpenAI / Azure OpenAI (optional), Google Gemini (google-genai, optional), Azure Document Intelligence (optional), PyMuPDF, FAISS, Jinja2 |
| **Frontend & BI Visualization** | React 19, TypeScript, Vite, Recharts |
| **Testing & Infra** | Pytest, Docker Compose |

---

## Project Setup & Quickstart (Local Mode — No Cloud Keys Required)

### 1. Clone & Setup Python Environment (Windows PowerShell)

```powershell
git clone https://github.com/SrutiGupta/ClaimNexus-AI.git
cd ClaimNexus-AI
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

### 2. Configure `.env`

For local SQLite mode (no external database needed):
```dotenv
DATABASE_URL=sqlite:///./local_claimnexus.db
ENV=local
```

For PostgreSQL (via Docker Compose):
```dotenv
DATABASE_URL=postgresql+psycopg://claims_app:claims_app_pw@localhost:5434/insurance_claims
```

*(Optional)* Add `OPENAI_API_KEY`, `AZURE_OPENAI_*`, or `GEMINI_API_KEY` variables in `.env` to enable live LLM responses. RAG document indexing additionally requires `GEMINI_API_KEY` (see the RAG section above). Without an LLM key, the app runs in local evidence mode.

### 3. Load Data (ETL) & Train Fraud-Risk Model

```powershell
$env:DATABASE_URL="sqlite:///./local_claimnexus.db"
.\.venv\Scripts\python.exe -m scripts.run_etl --csv data/sample/claims_sample.csv
.\.venv\Scripts\python.exe -m scripts.train_model --data data/sample/claims_sample.csv
```

### 4. Start Backend & Frontend

**Terminal 1 — Backend API (port 8001):**
```powershell
$env:DATABASE_URL="sqlite:///./local_claimnexus.db"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8001
```

**Terminal 2 — BI Dashboard Frontend (port 5173):**
```powershell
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
| `POST` | `/api/investigation/ask` | Evidence-grounded AI Investigator Q&A over warehouse records and indexed policy PDFs |
| `GET` | `/documents/status` | RAG index status: document/chunk counts, embedding model, FAISS stats |
| `GET` | `/documents` | List indexed policy documents |
| `GET` | `/documents/{document_id}` | Document metadata and indexing status |
| `GET` | `/documents/{document_id}/chunks` | Paginated chunk inspection with page numbers |
| `POST` | `/documents/upload` | Upload and index a policy PDF |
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
