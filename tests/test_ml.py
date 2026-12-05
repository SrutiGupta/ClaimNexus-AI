import pandas as pd
from app.ml.fraud_model import FEATURE_COLUMNS, build_features, predict_single, score_claims, train_models


def test_build_features_has_no_leakage_columns():
    df = pd.read_csv('data/sample/claims_sample.csv')
    feat = build_features(df)
    # target is synthetic proxy only; raw status must not be a feature
    assert 'synthetic_fraud_label' in feat.columns
    assert 'status' not in FEATURE_COLUMNS
    for col in FEATURE_COLUMNS:
        assert col in feat.columns


def test_train_and_score():
    meta = train_models('data/sample/claims_sample.csv')
    assert meta['label_type'] == 'synthetic_proxy_label'
    assert 'NOT real confirmed fraud outcomes' in meta['label_note']
    assert 'selected_model' in meta
    assert 'comparison' in meta
    for model_name, m in meta['comparison'].items():
        for k in ['precision','recall','f1','pr_auc']:
            assert k in m
            assert 0.0 <= m[k] <= 1.0

    scored = score_claims('data/sample/claims_sample.csv')
    assert {'fraud_probability','anomaly_score','risk_score','risk_band','top_reasons'}.issubset(scored.columns)
    assert scored['risk_score'].between(0,1).all()

    one = predict_single({'claim_id':'X1','claim_number':'CLM-X1','claimant_id':'ID1','vehicle_id':'V1','repair_shop':'Shop','amount':25000,'claim_type':'auto','status':'pending'})
    assert 0 <= one['risk_score'] <= 1
    assert one['risk_band'] in {'low','medium','high'}
    assert isinstance(one['top_reasons'], list)
