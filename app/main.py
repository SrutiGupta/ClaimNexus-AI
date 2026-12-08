from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.routers import analytics_api, audit, claims, dashboard, decisions, documents, ingestion, investigation

app = FastAPI(
    title="ClaimNexus AI — Insurance Claims Intelligence",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="app/static"), name="static")

app.include_router(claims.router)
app.include_router(decisions.router)
app.include_router(audit.router)
app.include_router(dashboard.router)
app.include_router(ingestion.router)
app.include_router(documents.router)
app.include_router(analytics_api.router)
app.include_router(investigation.router)


@app.get("/health")
def health():
    return {"status": "ok"}
