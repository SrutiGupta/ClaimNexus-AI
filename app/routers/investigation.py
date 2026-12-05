from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db import get_db
from app.etl.claims_etl import _t, ensure_schemas_and_tables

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


def _local_answer(claim: dict, evidence: list[dict], question: str) -> dict:
    q = question.lower()
    lines = []
    lines.append(f"Claim {claim['claim_number']} (type: {claim.get('claim_type')}, status: {claim.get('status')}, amount: {claim.get('amount')}).")
    if any(k in q for k in ["why", "risk", "suspicious", "fraud"]):
        reasons = []
        if (claim.get('amount') or 0) >= 15000: reasons.append("high amount")
        if claim.get('vehicle_id'): reasons.append("vehicle-linked claim (check repeats)")
        if claim.get('repair_shop'): reasons.append("repair-shop linked claim (check repeats)")
        if len(evidence) > 1: reasons.append("related claims found in warehouse")
        if reasons:
            lines.append("Risk indicators from available evidence: " + ", ".join(reasons) + ".")
        else:
            lines.append("No strong risk indicators found from available warehouse fields.")
    if any(k in q for k in ["related", "network", "connected", "same"]):
        rel = [e['source_id'] for e in evidence if e['source_type']=='warehouse.fact_claim' and e['source_id'] != claim['claim_number']]
        lines.append("Related claims from evidence: " + (", ".join(rel) if rel else "none found in warehouse."))
    if any(k in q for k in ["policy", "coverage"]):
        lines.append(f"Policy on record: {claim.get('policy_number')}. Coverage decision requires policy/coverage checks; this view does not invent coverage terms.")
    lines.append("Note: This is evidence-grounded from stored records only. Missing evidence is reported as unavailable. Risk scores (if shown) use synthetic proxy labels, not confirmed fraud.")
    return {"answer": " ".join(lines), "mode": "local_evidence"}


@router.post("/ask")
def ask_investigator(payload: InvestigateRequest, db: Session = Depends(get_db)):
    claim = _get_claim(db, payload.claim_number)
    if not claim:
        raise HTTPException(status_code=404, detail="Claim not found in warehouse. Run ETL first.")
    evidence = _evidence(db, claim)
    settings = get_settings()
    # Use Azure/OpenAI only if configured; otherwise local evidence-based answer.
    use_llm = False
    if settings.llm_provider == "openai" and settings.openai_api_key:
        use_llm = True
    if settings.llm_provider == "azure_openai" and settings.azure_openai_api_key and settings.azure_openai_endpoint and settings.azure_openai_deployment:
        # placeholder values from .env.example should not trigger live call
        if "your-resource-name" not in (settings.azure_openai_endpoint or "") and "<" not in (settings.azure_openai_api_key or ""):
            use_llm = True
    if use_llm:
        try:
            from app.agents.llm_client import chat_completion
        except Exception:
            chat_completion = None
        if chat_completion:
            evidence_text = "\n".join([f"[{i+1}] ({e['source_type']}:{e['source_id']}) {e['snippet']}" for i,e in enumerate(evidence)])
            system = ("You are an insurance claims investigation assistant. Answer ONLY using the provided evidence. "
                      "Cite evidence by source id in brackets like [source_id]. If evidence is missing, say it is unavailable. "
                      "Never declare fraud as a fact; describe risk indicators only. Never auto-reject a claim.")
            user = f"Claim: {json.dumps(claim, ensure_ascii=False)}\nQuestion: {payload.question}\nEvidence:\n{evidence_text}"
            answer = chat_completion(system_prompt=system, user_prompt=user)
            return {"answer": answer, "mode": "llm_rag", "evidence": evidence, "claim": claim}
    local = _local_answer(claim, evidence, payload.question)
    return {**local, "evidence": evidence, "claim": claim}
