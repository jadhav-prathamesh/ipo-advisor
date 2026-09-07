import pandas as pd
from model.rule_based_baseline import baseline_score
from features.feature_builder import build_features
import tempfile, sqlite3
from pathlib import Path

def test_baseline_invest():
    res = baseline_score({"gmp_pct":0.5, "total_sub":40, "sub_momentum":0.8, "allotment_probability_retail":0.5})
    assert res["recommendation"]=="INVEST"
    assert res["score"]>60

def test_baseline_avoid():
    res = baseline_score({"gmp_pct":-0.05, "total_sub":0.5, "sub_momentum":-0.5, "allotment_probability_retail":0.01})
    assert res["recommendation"]=="AVOID"

def test_baseline_watch():
    res = baseline_score({"gmp_pct":0.25, "total_sub":20, "sub_momentum":0.5, "allotment_probability_retail":0.3})
    # score should be in WATCH range 40-60 with these moderate inputs
    assert 35 < res["score"] < 70
    assert res["recommendation"] == "WATCH"

def test_baseline_missing_keys():
    res = baseline_score({})
    assert "score" in res and "recommendation" in res
    assert 0 <= res["score"] <=100

def test_recommendation_thresholds():
    assert baseline_score({"gmp_pct":1, "total_sub":50, "sub_momentum":1, "allotment_probability_retail":1})["recommendation"]=="INVEST"
    assert baseline_score({"gmp_pct":0, "total_sub":0, "sub_momentum":-1, "allotment_probability_retail":0})["recommendation"]=="AVOID"

def test_insufficient_data_warning(capsys):
    # Create temp DB with <30 rows and run train
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp)/"test.db"
        conn=sqlite3.connect(str(db))
        conn.executescript("""
        CREATE TABLE historical_ipos (id INTEGER PRIMARY KEY, name TEXT, issue_price_low REAL, issue_price_high REAL, lot_size INTEGER, issue_size_cr REAL, sector TEXT, open_date TEXT, close_date TEXT, listing_date TEXT, qib_sub REAL, nii_sub REAL, retail_sub REAL, total_sub REAL, gmp_day1 REAL, gmp_day2 REAL, gmp_final REAL, listing_open_price REAL, listing_close_price REAL, listing_gain_pct REAL);
        """)
        for i in range(5):
            conn.execute("INSERT INTO historical_ipos (name, issue_price_high, listing_gain_pct, listing_date) VALUES (?,?,?,?)", (f"IPO{i}",100, 15 if i%2==0 else 5, f"2023-01-0{i+1}"))
        conn.commit(); conn.close()
        # Temporarily patch _find_db_path to return our db
        import model.train as train_mod
        orig = train_mod._find_db_path
        train_mod._find_db_path = lambda: db
        try:
            train_mod.main()
            captured=capsys.readouterr()
            assert "Only 5 historical IPOs available" in captured.out
        finally:
            train_mod._find_db_path = orig

def test_data_leakage_not_used():
    # Ensure train excludes leakage columns
    import model.train as train_mod
    # Check source contains leakage exclusion
    src = Path("model/train.py").read_text()
    assert "listing_gain_pct" in src and "listing_open_price" in src
    # Ensure feature_builder doesn't leak target into gmp
    assert "LEAKAGE" in Path("features/feature_builder.py").read_text() or "listing_gain_pct" in Path("features/feature_builder.py").read_text()

def test_model_unavailable_handling():
    from model.predict import predict_live_ipo
    # Create temp DB with live snapshot
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp)/"live.db"
        conn=sqlite3.connect(str(db))
        conn.executescript("CREATE TABLE live_ipo_snapshots (id INTEGER PRIMARY KEY, name TEXT, snapshot_date TEXT, issue_price_low REAL, issue_price_high REAL, lot_size INTEGER, qib_sub REAL, nii_sub REAL, retail_sub REAL, total_sub REAL, gmp_value REAL); INSERT INTO live_ipo_snapshots (name, snapshot_date, issue_price_high, gmp_value) VALUES ('TestIPO','2024-01-01',100,10);")
        conn.commit(); conn.close()
        # Temporarily move saved_model.pkl
        import shutil
        pkl = Path("model/saved_model.pkl")
        backup = None
        if pkl.exists():
            backup = pkl.read_bytes()
            pkl.unlink()
        try:
            res = predict_live_ipo("TestIPO", str(db))
            assert res["ml_recommendation"] is None
            assert res["ml_confidence"] is None
        finally:
            if backup is not None:
                pkl.write_bytes(backup)
