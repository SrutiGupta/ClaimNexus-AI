from __future__ import annotations

import json
import logging
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db import get_db
from app.etl.claims_etl import _t, ensure_schemas_and_tables
from app.rag.retrieval import RetrievalError, retrieve

logger = logging.getLogger("claims.investigation")

router = APIRouter(prefix="/api/investigation", tags=["investigation"])


class InvestigateRequest(BaseModel):
    claim_number: str
    question: str


def _get_claim(db: Session, claim_number: str):
    ensure_schemas_and_tables(db)
    res = db.execute(text(f"""SELECT claim_key as claim_id, claim_number, policy_key as policy_number, claimant_key as claimant_id,
        claim_type, claim_date_key as claim_date, incident_date, amount, paid_amount, status, vehicle_id, repair_shop, description
        FROM {_t(db,'fact_claim')} WHERE claim_number=:n OR claim_key=:n"""), {"n": claim_number}).fetchone()
    return dict(res._mapping) if res else None


def _evidence(db: Session, claim: dict):
    ev = []
    ev.append({"source_type": "warehouse.fact_claim", "source_id": claim["claim_number"], "snippet": f"Claim {claim['claim_number']} ({claim.get('claim_type')}) status={claim.get('status')} amount={claim.get('amount')} policy={claim.get('policy_number')} claimant={claim.get('claimant_id')} vehicle={claim.get('vehicle_id')} shop={claim.get('repair_shop')}. Description: {claim.get('description')}"})
    # related claims by same policy/vehicle/shop
    related = db.execute(text(f"""SELECT claim_number, status, amount, vehicle_id, repair_shop, description
        FROM {_t(db,'fact_claim')}
        WHERE claim_number != :n AND (policy_key=:p OR (vehicle_id IS NOT NULL AND vehicle_id=:v) OR (repair_shop IS NOT NULL AND repair_shop=:s))
        LIMIT 5"""),
        {"n": claim["claim_number"], "p": claim.get("policy_number"), "v": claim.get("vehicle_id"), "s": claim.get("repair_shop")}).fetchall()
    for r in related:
        d = dict(r._mapping)
        ev.append({"source_type": "warehouse.fact_claim", "source_id": d["claim_number"], "snippet": f"Related claim {d['claim_number']} status={d.get('status')} amount={d.get('amount')} vehicle={d.get('vehicle_id')} shop={d.get('repair_shop')}. {d.get('description')}"})
    # policy doc snippets from local sample/docs if present
    docs_dir = Path('docs')
    for p in docs_dir.glob('*.md'):
        try:
            txt = p.read_text(encoding='utf-8', errors='ignore')
        except Exception:
            continue
        if claim.get('policy_number','') and claim.get('policy_number','') in txt:
            ev.append({"source_type": "policy_document", "source_id": p.name, "snippet": txt[:500]})
    # also include runbook as general policy/process source
    runbook = docs_dir / 'runbook.md'
    if runbook.exists():
        ev.append({"source_type": "policy_document", "source_id": "runbook.md", "snippet": runbook.read_text(encoding='utf-8', errors='ignore')[:400]})
    return ev[:6]


def _retrieval_query(claim: dict, question: str) -> str:
    parts = [question.strip()]
    claim_type = str(claim.get("claim_type") or "").strip()
    if claim_type:
        parts.append(claim_type)
    return " ".join(part for part in parts if part)


def _document_evidence(db: Session, claim: dict, question: str) -> list[dict]:
    """Retrieve uploaded PDF chunks, degrading gracefully if RAG is unavailable."""
    settings = get_settings()
    if not settings.gemini_api_key:
        return []
    try:
        hits = retrieve(db, _retrieval_query(claim, question), top_k=settings.rag_top_k)
    except Exception as exc:  # noqa: BLE001 - retrieval must not break investigation
        logger.warning("Document retrieval unavailable: %s", exc)
        return []
    return [hit.as_evidence() for hit in hits]


def _merge_evidence(warehouse: list[dict], documents: list[dict], *, limit: int) -> list[dict]:
    merged: list[dict] = []
    seen: set[tuple] = set()
    for item in [*warehouse, *documents]:
        key = (item.get("source_type"), item.get("source_id"), item.get("snippet"))
        if key in seen:
            continue
        seen.add(key)
        merged.append(item)
        if len(merged) >= limit:
            break
    return merged


def _citation_label(item: dict) -> str:
    if item.get("source_type") == "rag.document":
        return (
            f"{item.get('file_name') or item.get('source_id')} "
            f"p.{item.get('page_number')} chunk {item.get('chunk_index')}"
        )
    return f"{item.get('source_type')}:{item.get('source_id')}"


def _citations(evidence: list[dict]) -> list[dict]:
    return [
        {
            "index": index,
            "citation": _citation_label(item),
            "source_type": item.get("source_type"),
            "source_id": item.get("source_id"),
            "document_id": item.get("document_id"),
            "document_title": item.get("document_title"),
            "file_name": item.get("file_name"),
            "page_number": item.get("page_number"),
            "chunk_index": item.get("chunk_index"),
            "score": item.get("score"),
        }
        for index, item in enumerate(evidence, start=1)
    ]


def _format_evidence(evidence: list[dict]) -> str:
    return "\n".join(
        f"[{index}] ({_citation_label(item)}) {item.get('snippet')}"
        for index, item in enumerate(evidence, start=1)
    )


def _build_llm_messages(claim: dict, question: str, evidence: list[dict]) -> tuple[str, str]:
    system = (
        "You are an insurance claims investigation assistant. Answer ONLY using the provided evidence. "
        "Cite every factual statement with the evidence's bracketed number, e.g. [1] or [2]. "
        "If the evidence is insufficient to answer the question, explicitly say that the evidence is "
        "insufficient and describe what information is missing; do not guess or use outside knowledge. "
        "Prefer uploaded policy documents for coverage terms and the warehouse claim records for claim facts. "
        "Never declare fraud as a fact; describe risk indicators only. Never auto-reject a claim."
    )
    user = (
        f"Claim: {json.dumps(claim, ensure_ascii=False)}\n"
        f"Question: {question}\nEvidence:\n{_format_evidence(evidence)}"
    )
    return system, user


def _local_answer(claim: dict, evidence: list[dict], question: str) -> dict:
    q = question.lower()
    lines = []
    lines.append(f"Claim {claim['claim_number']} (type: {claim.get('claim_type')}, status: {claim.get('status')}, amount: {claim.get('amount')}).")
    if any(k in q for k in ["why", "risk", "suspicious", "fraud"]):
        reasons = []
        if (claim.get('amount') or 0) >= 15000: reasons.append("high amount")
        if claim.get('vehicle_id'): reasons.append("vehicle-linked claim (check repeats)")
        if claim.get('repair_shop'): reasons.append("repair-shop linked claim (check repeats)")
        related_claims = [
            e for e in evidence
            if e.get("source_type") == "warehouse.fact_claim"
            and e.get("source_id") != claim["claim_number"]
        ]
        if related_claims: reasons.append("related claims found in warehouse")
        if reasons:
            lines.append("Risk indicators from available evidence: " + ", ".join(reasons) + ".")
        else:
            lines.append("No strong risk indicators found from available warehouse fields.")
    if any(k in q for k in ["related", "network", "connected", "same"]):
        rel = [e['source_id'] for e in evidence if e['source_type']=='warehouse.fact_claim' and e['source_id'] != claim['claim_number']]
        lines.append("Related claims from evidence: " + (", ".join(rel) if rel else "none found in warehouse."))
    if any(k in q for k in ["policy", "coverage"]):
        lines.append(f"Policy on record: {claim.get('policy_number')}. Coverage decision requires policy/coverage checks; this view does not invent coverage terms.")
    document_sources = [e["source_id"] for e in evidence if e.get("source_type") == "rag.document"]
    if document_sources:
        lines.append("Retrieved document evidence: " + "; ".join(document_sources[:5]) + ".")
    lines.append("Note: This is evidence-grounded from stored records only. Missing evidence is reported as unavailable. Risk scores (if shown) use synthetic proxy labels, not confirmed fraud.")
    return {"answer": " ".join(lines), "mode": "local_evidence"}


@router.post("/ask")
def ask_investigator(payload: InvestigateRequest, db: Session = Depends(get_db)):
    claim = _get_claim(db, payload.claim_number)
    if not claim:
        raise HTTPException(status_code=404, detail="Claim not found in warehouse. Run ETL first.")

    settings = get_settings()
    warehouse_evidence = _evidence(db, claim)
    document_evidence = _document_evidence(db, claim, payload.question)
    evidence = _merge_evidence(
        warehouse_evidence,
        document_evidence,
        limit=max(settings.rag_max_evidence, 1),
    )
    citations = _citations(evidence)

    # Use the configured provider (OpenAI, Azure OpenAI, or Gemini) only when its
    # credentials are valid; otherwise answer from local evidence.
    use_llm = settings.llm_config_error() is None
    if use_llm:
        try:
            from app.agents.llm_client import chat_completion
        except Exception:
            chat_completion = None
        if chat_completion:
            system, user = _build_llm_messages(claim, payload.question, evidence)
            try:
                answer = chat_completion(system_prompt=system, user_prompt=user)
            except Exception as exc:  # noqa: BLE001 - never fail the request on LLM outage
                logger.warning("LLM answer failed; falling back to local evidence: %s", exc)
            else:
                if answer and answer.strip():
                    return {
                        "answer": answer,
                        "mode": "llm_rag",
                        "evidence": evidence,
                        "citations": citations,
                        "claim": claim,
                    }
                logger.warning("LLM returned an empty answer; falling back to local evidence")

    local = _local_answer(claim, evidence, payload.question)
    return {**local, "evidence": evidence, "citations": citations, "claim": claim}
