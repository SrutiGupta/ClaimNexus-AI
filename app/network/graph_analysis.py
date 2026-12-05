from __future__ import annotations

from collections import Counter
from typing import Any

import networkx as nx
import pandas as pd


def build_claim_graph(claims: list[dict[str, Any]]) -> nx.Graph:
    G = nx.Graph()
    for c in claims:
        claim_node = f"claim:{c.get('claim_number') or c.get('claim_id')}"
        G.add_node(claim_node, type="claim", label=c.get("claim_number") or c.get("claim_id"), **{
            "claim_number": c.get("claim_number"),
            "status": c.get("status"),
            "amount": c.get("amount"),
            "claim_type": c.get("claim_type"),
        })
        links = {
            "claimant": c.get("claimant_external_id") or c.get("claimant_id") or c.get("claimant_name"),
            "policy": c.get("policy_number"),
            "vehicle": c.get("vehicle_id"),
            "shop": c.get("repair_shop"),
        }
        for kind, value in links.items():
            if value is None or str(value).strip() == "":
                continue
            node = f"{kind}:{value}"
            if not G.has_node(node):
                G.add_node(node, type=kind, label=str(value))
            G.add_edge(claim_node, node, relation=kind)
    return G


def related_claims(claims: list[dict[str, Any]], claim_number: str, max_depth: int = 2) -> dict[str, Any]:
    G = build_claim_graph(claims)
    start = f"claim:{claim_number}"
    if start not in G:
        return {"claim_number": claim_number, "related_claims": [], "suspicious_patterns": [], "connected_entities": []}

    # find claim nodes within depth 2 (claim -> entity -> other claim)
    related = set()
    for node in nx.single_source_shortest_path_length(G, start, cutoff=max_depth).keys():
        if node.startswith("claim:") and node != start:
            related.add(node.replace("claim:", "", 1))

    connected_entities = []
    suspicious_patterns = []
    for nb in G.neighbors(start):
        data = G.nodes[nb]
        degree = G.degree(nb)
        # number of claims connected to this entity
        claim_neighbors = [n for n in G.neighbors(nb) if n.startswith("claim:")]
        if len(claim_neighbors) > 1:
            suspicious_patterns.append({
                "type": f"repeated_{data.get('type')}",
                "entity": data.get("label"),
                "connected_claim_count": len(claim_neighbors),
                "connected_claims": [n.replace("claim:", "", 1) for n in claim_neighbors][:10],
                "note": f"{data.get('type')} appears in multiple claims (review for legitimacy; not proof of fraud).",
            })
        connected_entities.append({
            "type": data.get("type"),
            "value": data.get("label"),
            "connected_claim_count": len(claim_neighbors),
        })

    # sort patterns by severity-ish (count)
    suspicious_patterns.sort(key=lambda x: x["connected_claim_count"], reverse=True)
    return {
        "claim_number": claim_number,
        "related_claims": sorted(related),
        "connected_entities": connected_entities,
        "suspicious_patterns": suspicious_patterns,
    }


def network_summary(claims: list[dict[str, Any]]) -> dict[str, Any]:
    G = build_claim_graph(claims)
    patterns = []
    for node, data in G.nodes(data=True):
        if data.get("type") == "claim":
            continue
        claim_neighbors = [n for n in G.neighbors(node) if n.startswith("claim:")]
        if len(claim_neighbors) >= 2:
            patterns.append({
                "type": f"repeated_{data.get('type')}",
                "entity": data.get("label"),
                "connected_claim_count": len(claim_neighbors),
                "connected_claims": [n.replace("claim:", "", 1) for n in claim_neighbors][:10],
            })
    patterns.sort(key=lambda x: x["connected_claim_count"], reverse=True)
    return {
        "total_nodes": G.number_of_nodes(),
        "total_edges": G.number_of_edges(),
        "suspicious_patterns": patterns[:20],
    }
