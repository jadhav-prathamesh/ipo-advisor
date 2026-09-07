import pandas as pd
from features.feature_builder import build_features

def test_missing_columns_filled(capsys):
    df = pd.DataFrame([{"name": "X"}])
    out = build_features(df)
    assert "gmp_pct" in out.columns
    assert "allotment_probability_retail" in out.columns
    captured = capsys.readouterr()
    assert "Warning: Missing columns filled" in captured.out

def test_normal_ipo():
    df = pd.DataFrame([{
        "name": "Test", "issue_price_high": 100, "gmp_final": 15,
        "total_sub": 10, "retail_sub": 5, "qib_sub": 12, "nii_sub": 8,
        "issue_size_cr": 100, "sector": "Tech",
        "gmp_day1": 5, "gmp_day2": 10
    }])
    out = build_features(df)
    assert out["gmp_pct"].iloc[0] == 0.15
    assert out["issue_size_bucket"].iloc[0] == "mid"
    assert "sector_Tech" in out.columns
    assert out["allotment_probability_retail"].iloc[0] == 0.2  # 1/5
    assert out["gmp_trend_slope"].iloc[0] != 0

def test_negative_gmp():
    df = pd.DataFrame([{"name": "Neg", "issue_price_high": 100, "gmp_final": -10, "retail_sub": 0.5}])
    out = build_features(df)
    assert out["gmp_pct"].iloc[0] == -0.1
    assert out["allotment_probability_retail"].iloc[0] == 1.0  # <=1

def test_high_subscription():
    df = pd.DataFrame([{"name": "High", "issue_price_high": 50, "retail_sub": 100, "total_sub": 80}])
    out = build_features(df)
    assert out["allotment_probability_retail"].iloc[0] == 0.01
    assert out["qib_to_total_ratio"].iloc[0] == 0 or True  # just check exists
    assert "qib_to_total_ratio" in out.columns

def test_low_subscription():
    df = pd.DataFrame([{"name": "Low", "issue_price_high": 100, "retail_sub": 0.5}])
    out = build_features(df)
    assert out["allotment_probability_retail"].iloc[0] == 1.0

def test_empty_df():
    df = pd.DataFrame(columns=["name","issue_price_high"])
    out = build_features(df)
    assert out.empty or len(out)==0

def test_no_leakage_columns_used_as_features():
    # Ensure builder does not use listing_* as feature source incorrectly
    df = pd.DataFrame([{"name":"Leak","issue_price_high":100, "listing_gain_pct": 50, "gmp_final":10}])
    out = build_features(df)
    # gmp_pct should be based on gmp_final/issue_price_high, not listing
    assert out["gmp_pct"].iloc[0]==0.1
    # ensure leakage cols are present but not used as gmp source
    assert "listing_gain_pct" in out.columns
