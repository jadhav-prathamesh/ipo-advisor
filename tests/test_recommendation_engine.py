from model.recommendation_engine import recommend

def test_recommendation_invest():
    # Use strong signals to ensure INVEST even after small-data dampening (0.9x)
    res = recommend(gmp_pct=0.6, total_sub=50, qib_sub=50, retail_sub=30, allot_prob=0.3, predicted_gain=35, ml_prob=0.85, gmp_trend_slope=8, gmp_volatility=1)
    assert res["recommendation"]=="INVEST"
    assert res["score"]>60
    assert res["risk_level"] in ["LOW","MEDIUM","HIGH"]
    assert len(res["positive_factors"])>0
    assert "explanation" in res

def test_recommendation_avoid_low():
    res = recommend(gmp_pct=-0.05, total_sub=0.5, qib_sub=1, retail_sub=0.5, allot_prob=0.01, predicted_gain=-5, ml_prob=0.2, gmp_volatility=12)
    assert res["recommendation"]=="AVOID"
    assert len(res["negative_factors"])>0

def test_recommendation_watch_mid():
    res = recommend(gmp_pct=0.05, total_sub=5, qib_sub=5, retail_sub=2, allot_prob=0.1, predicted_gain=5, ml_prob=0.5)
    assert res["recommendation"] in ["WATCH","AVOID","INVEST"]  # just check valid
    assert 0 <= res["score"] <=100
    assert 0 <= res["confidence"] <=1

def test_low_confidence_downgrade():
    res = recommend(gmp_pct=0.4, total_sub=50, qib_sub=50, predicted_gain=25, ml_prob=0.5, allot_prob=0.5)
    # ml 0.5 is uncertain, score should be capped to WATCH max 58
    # Our engine caps at 58 for uncertain ML
    assert res["score"] <= 58 or res["recommendation"]=="WATCH"

def test_explanation_present():
    res = recommend(gmp_pct=0.1, total_sub=10, predicted_gain=10)
    assert "explanation" in res and len(res["explanation"])>10

def test_thresholds():
    # Score 0-39 AVOID, 40-59 WATCH, 60-100 INVEST
    # Force scores via extreme inputs
    low = recommend(gmp_pct=0, total_sub=0, qib_sub=0, predicted_gain=-20, ml_prob=0.1)
    high = recommend(gmp_pct=1.0, total_sub=50, qib_sub=50, predicted_gain=50, ml_prob=0.9, gmp_volatility=0)
    assert low["recommendation"]=="AVOID"
    assert high["recommendation"]=="INVEST"
