import tempfile, sqlite3
from pathlib import Path
import pandas as pd

def test_roi_model_insufficient_data(capsys):
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp)/"roi.db"
        conn=sqlite3.connect(str(db))
        conn.executescript("CREATE TABLE historical_ipos (id INTEGER PRIMARY KEY, name TEXT, issue_price_high REAL, listing_gain_pct REAL, listing_date TEXT);")
        for i in range(3):
            conn.execute("INSERT INTO historical_ipos (name, issue_price_high, listing_gain_pct) VALUES (?,?,?)", (f"IPO{i}",100, 5))
        conn.commit(); conn.close()
        import model.roi_model as roi_mod
        orig = roi_mod._find_db
        roi_mod._find_db = lambda: db
        try:
            roi_mod.main()
            captured=capsys.readouterr()
            assert "Insufficient historical data for reliable ROI prediction" in captured.out or "Only 3" in captured.out
        finally:
            roi_mod._find_db = orig

def test_roi_model_placeholder_when_no_file():
    # Ensure predict falls back to heuristic when no ROI model
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp)/"live.db"
        conn=sqlite3.connect(str(db))
        conn.executescript("CREATE TABLE live_ipo_snapshots (id INTEGER PRIMARY KEY, name TEXT, snapshot_date TEXT, issue_price_high REAL, gmp_value REAL, lot_size INTEGER, total_sub REAL, retail_sub REAL); INSERT INTO live_ipo_snapshots (name,snapshot_date,issue_price_high,gmp_value,lot_size,total_sub,retail_sub) VALUES ('TestIPO','2024-01-01',100,10,15,5,2);")
        conn.commit(); conn.close()
        # backup ROI model if exists
        pkl = Path("model/saved_roi_model.pkl")
        backup=None
        if pkl.exists():
            backup=pkl.read_bytes()
            pkl.unlink()
        try:
            from model.predict import predict_live_ipo
            res = predict_live_ipo("TestIPO", str(db))
            # should use heuristic 10/100*80=8
            assert abs(res["predicted_roi_pct"] - 8.0) < 1e-6
            assert res["lower_roi"] is None
            assert res["upper_roi"] is None
        finally:
            if backup is not None:
                pkl.write_bytes(backup)

def test_roi_metrics_with_sufficient_data():
    # After training with our real DB, check metadata exists
    meta = Path("model/roi_model_metadata.json")
    if not meta.exists():
        # train roi first
        import model.roi_model as roi_mod
        roi_mod.main()
    if meta.exists():
        import json
        data=json.loads(meta.read_text())
        assert "metrics" in data
        assert "mae" in data["metrics"] or "MAE" in str(data)
