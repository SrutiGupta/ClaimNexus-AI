import os, json
from fastapi.testclient import TestClient

# use isolated sqlite db
os.environ['DATABASE_URL'] = 'sqlite:///./test_e2e.db'
# Keep tests offline: force the investigation endpoint onto its local-evidence path.
os.environ['LLM_PROVIDER'] = 'gemini'
os.environ['GEMINI_API_KEY'] = ''
from app.config import get_settings
get_settings.cache_clear()

# clean db file
try: os.remove('test_e2e.db')
except: pass

from app.main import app
client = TestClient(app)

def test_health():
    r = client.get('/health')
    assert r.status_code == 200
    assert r.json()['status'] == 'ok'

def test_etl_and_analytics_endpoints():
    r = client.post('/ingestion/run-sample')
    assert r.status_code == 200
    data = r.json()
    assert data['rows_loaded'] == 23
    assert data['rows_invalid'] == 2

    r = client.get('/api/claims')
    assert r.status_code == 200
    items = r.json()['items']
    assert len(items) == 23

    r = client.get('/api/analytics/overview')
    assert r.status_code == 200
    assert r.json()['total_claims'] == 23

    r = client.get('/api/analytics/monthly')
    assert r.status_code == 200
    assert len(r.json()['items']) >= 1

    r = client.get('/api/network/summary')
    assert r.status_code == 200
    assert r.json()['total_nodes'] > 0

    r = client.get('/api/claims/CLM-1001')
    assert r.status_code == 200
    assert r.json()['claim']['claim_number'] == 'CLM-1001'


def test_train_predict_and_investigate():
    # ensure data loaded
    client.post('/ingestion/run-sample')
    r = client.post('/api/ml/train')
    assert r.status_code == 200
    meta = r.json()
    assert meta['label_type'] == 'synthetic_proxy_label'

    r = client.post('/api/claims/CLM-1001/predict-risk')
    assert r.status_code == 200
    pred = r.json()
    assert 0 <= pred['risk_score'] <= 1
    assert pred['risk_band'] in {'low','medium','high'}

    r = client.post('/api/investigation/ask', json={'claim_number':'CLM-1001','question':'Why is this claim risky and what related claims exist?'})
    assert r.status_code == 200
    body = r.json()
    assert 'answer' in body
    assert len(body['evidence']) >= 1
    assert body['mode'] in {'local_evidence','llm_rag'}
