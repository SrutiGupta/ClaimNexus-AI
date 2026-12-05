import pandas as pd
from app.network.graph_analysis import build_claim_graph, network_summary, related_claims

claims = pd.read_csv('data/sample/claims_sample.csv').to_dict(orient='records')

def test_related_claims_finds_repeat_entities():
    res = related_claims(claims, 'CLM-1001')
    assert res['claim_number'] == 'CLM-1001'
    # same claimant/policy/vehicle/shop links should surface related claims
    assert 'CLM-1004' in res['related_claims'] or 'CLM-1024' in res['related_claims']
    assert isinstance(res['suspicious_patterns'], list)

def test_network_summary_counts():
    s = network_summary(claims)
    assert s['total_nodes'] > 0
    assert s['total_edges'] > 0
    assert any(p['type'].startswith('repeated_') for p in s['suspicious_patterns'])
