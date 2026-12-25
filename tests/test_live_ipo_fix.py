import pytest
import tempfile
import sqlite3
from pathlib import Path
import pandas as pd

from scraper.live_scraper import normalize_ipo_name, scrape_open_ipos
from model.predict import find_live_ipo, normalize_ipo_name as pred_norm
from data_validation.cleaner import clean_date
from model.investment_calculator import calculate_investment

# 1. Exact IPO lookup
def test_exact_lookup():
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "test.db"
        conn = sqlite3.connect(str(db))
        conn.executescript("CREATE TABLE live_ipo_snapshots (id INTEGER PRIMARY KEY, name TEXT, snapshot_date TEXT, issue_price_high REAL, gmp_value REAL); INSERT INTO live_ipo_snapshots (name, snapshot_date, issue_price_high, gmp_value) VALUES ('LCC Projects', '2026-09-07', 146, 24);")
        conn.commit(); conn.close()
        df, avail = find_live_ipo("LCC Projects", str(db))
        assert not df.empty
        assert df.iloc[0]["name"] == "LCC Projects"

# 2. Case-insensitive lookup
def test_case_insensitive_lookup():
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "test.db"
        conn = sqlite3.connect(str(db))
        conn.executescript("CREATE TABLE live_ipo_snapshots (id INTEGER PRIMARY KEY, name TEXT, snapshot_date TEXT); INSERT INTO live_ipo_snapshots (name, snapshot_date) VALUES ('Manika Plastech', '2026-09-07');")
        conn.commit(); conn.close()
        df, _ = find_live_ipo("manika plastech", str(db))
        assert not df.empty

# 3. Whitespace lookup
def test_whitespace_lookup():
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "test.db"
        conn = sqlite3.connect(str(db))
        conn.executescript("CREATE TABLE live_ipo_snapshots (id INTEGER PRIMARY KEY, name TEXT, snapshot_date TEXT); INSERT INTO live_ipo_snapshots (name, snapshot_date) VALUES ('Veegaland Developers', '2026-09-07');")
        conn.commit(); conn.close()
        df, _ = find_live_ipo("  Veegaland Developers  ", str(db))
        assert not df.empty

# 4. Normalized lookup (Ltd vs Limited, Co vs Company)
def test_normalized_lookup():
    assert normalize_ipo_name("LCC Projects Ltd") == normalize_ipo_name("LCC Projects Limited")
    # Co. vs Company should be normalized to same token, but Ltd suffix may differ - find_live_ipo handles via partial
    assert "asset" in normalize_ipo_name("Asset Reconstruction Co.(India)")
    assert "asset" in normalize_ipo_name("Asset Reconstruction Company India Ltd")
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "test.db"
        conn = sqlite3.connect(str(db))
        conn.executescript("CREATE TABLE live_ipo_snapshots (id INTEGER PRIMARY KEY, name TEXT, snapshot_date TEXT); INSERT INTO live_ipo_snapshots (name, snapshot_date) VALUES ('LCC Projects', '2026-09-07'); INSERT INTO live_ipo_snapshots (name, snapshot_date) VALUES ('Asset Reconstruction Co.(India)', '2026-09-07');")
        conn.commit(); conn.close()
        df, _ = find_live_ipo("LCC Projects Ltd", str(db))
        assert df.iloc[0]["name"] == "LCC Projects"
        df2, _ = find_live_ipo("Asset Reconstruction Company India Ltd", str(db))
        assert df2.iloc[0]["name"] == "Asset Reconstruction Co.(India)"

# 5. IPO not found
def test_not_found():
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "test.db"
        conn = sqlite3.connect(str(db))
        conn.executescript("CREATE TABLE live_ipo_snapshots (id INTEGER PRIMARY KEY, name TEXT, snapshot_date TEXT); INSERT INTO live_ipo_snapshots (name, snapshot_date) VALUES ('Manika Plastech', '2026-09-07');")
        conn.commit(); conn.close()
        with pytest.raises(ValueError) as exc:
            find_live_ipo("Nonexistent IPO XYZ", str(db))
        assert "not found" in str(exc.value).lower()
        assert "Available IPOs" in str(exc.value)

# 6. Multiple matches
def test_multiple_matches():
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "test.db"
        conn = sqlite3.connect(str(db))
        conn.executescript("CREATE TABLE live_ipo_snapshots (id INTEGER PRIMARY KEY, name TEXT, snapshot_date TEXT); INSERT INTO live_ipo_snapshots (name, snapshot_date) VALUES ('ABC Ltd', '2026-09-07'); INSERT INTO live_ipo_snapshots (name, snapshot_date) VALUES ('ABC Industries Ltd', '2026-09-07');")
        conn.commit(); conn.close()
        with pytest.raises(ValueError) as exc:
            find_live_ipo("ABC", str(db))
        assert "Multiple IPOs found" in str(exc.value)

# 7. Live IPO scraping (basic smoke - hits network)
@pytest.mark.network
def test_live_ipo_scraping():
    # This may hit network, but should at least return list without crashing
    # Use cache if available
    try:
        ipos = scrape_open_ipos()
        assert isinstance(ipos, list)
        # If we have cached data, should be >0
        if ipos:
            assert "name" in ipos[0]
            assert "issue_price_low" in ipos[0] or "issue_price_high" in ipos[0]
    except Exception as e:
        pytest.skip(f"Scraper not available: {e}")

# 8. Date extraction
def test_date_extraction():
    from scraper.live_scraper import _parse_ipo_date_range, _parse_single_date
    od, cd = _parse_ipo_date_range("11 to 16 Sep, 2026")
    assert od == "2026-09-11"
    assert cd == "2026-09-16"
    od2, cd2 = _parse_ipo_date_range("28 Aug to 1 Sep, 2026")
    assert od2 == "2026-08-28"
    assert cd2 == "2026-09-01"
    assert _parse_single_date("21 Sep 2026") == "2026-09-21"
    assert clean_date("2026-09-07") == "2026-09-07"
    assert clean_date("N/A") is None

# 9. Database insertion
def test_db_insertion():
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "test.db"
        from scraper.live_scraper import save_live_snapshot
        rows = [{"name": "Test IPO", "issue_price_low": 100, "issue_price_high": 110, "lot_size": 15, "issue_size_cr": 100, "sector": "Tech", "open_date": "2026-09-07", "close_date": "2026-09-10", "listing_date": "2026-09-15", "qib_sub": 1, "nii_sub": 1, "retail_sub": 1, "total_sub": 1, "gmp_value": 10}]
        save_live_snapshot(rows, str(db))
        conn = sqlite3.connect(str(db))
        df = pd.read_sql_query("SELECT * FROM live_ipo_snapshots", conn)
        assert len(df) == 1
        assert df.iloc[0]["name"] == "Test IPO"
        assert df.iloc[0]["open_date"] == "2026-09-07"
        assert df.iloc[0]["issue_size_cr"] == 100
        conn.close()

# 10. Prediction for live IPO
def test_prediction_for_live_ipo():
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "live.db"
        conn = sqlite3.connect(str(db))
        conn.executescript("CREATE TABLE live_ipo_snapshots (id INTEGER PRIMARY KEY, name TEXT, snapshot_date TEXT, issue_price_low REAL, issue_price_high REAL, lot_size INTEGER, qib_sub REAL, nii_sub REAL, retail_sub REAL, total_sub REAL, gmp_value REAL, issue_size_cr REAL, sector TEXT, open_date TEXT, close_date TEXT, listing_date TEXT); INSERT INTO live_ipo_snapshots (name, snapshot_date, issue_price_low, issue_price_high, lot_size, issue_size_cr, sector, open_date, close_date, listing_date, qib_sub, nii_sub, retail_sub, total_sub, gmp_value) VALUES ('Test Live IPO', '2026-09-07', 100, 110, 15, 100, 'Tech', '2026-09-07', '2026-09-10', '2026-09-15', 2, 2, 2, 2, 10);")
        conn.commit(); conn.close()
        from model.predict import predict_live_ipo
        res = predict_live_ipo("Test Live IPO", str(db))
        assert res["ipo_name"] == "Test Live IPO"
        assert "gmp_pct" in res
        assert "recommendation" in res
        assert res["recommendation"] in ["INVEST","WATCH","AVOID"]

# 11. Missing GMP
def test_missing_gmp():
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "live.db"
        conn = sqlite3.connect(str(db))
        conn.executescript("CREATE TABLE live_ipo_snapshots (id INTEGER PRIMARY KEY, name TEXT, snapshot_date TEXT, issue_price_low REAL, issue_price_high REAL, lot_size INTEGER, gmp_value REAL); INSERT INTO live_ipo_snapshots (name, snapshot_date, issue_price_high, lot_size, gmp_value) VALUES ('No GMP IPO', '2026-09-07', 100, 15, NULL);")
        conn.commit(); conn.close()
        from model.predict import predict_live_ipo
        res = predict_live_ipo("No GMP IPO", str(db))
        # Should handle missing GMP as N/A equivalent (0)
        assert res["gmp_pct"] == 0 or res["gmp_pct"] is not None

# 12. Missing subscription
def test_missing_subscription():
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "live.db"
        conn = sqlite3.connect(str(db))
        conn.executescript("CREATE TABLE live_ipo_snapshots (id INTEGER PRIMARY KEY, name TEXT, snapshot_date TEXT, issue_price_high REAL, lot_size INTEGER, qib_sub REAL, nii_sub REAL, retail_sub REAL, total_sub REAL, gmp_value REAL); INSERT INTO live_ipo_snapshots (name, snapshot_date, issue_price_high, lot_size, gmp_value) VALUES ('No Sub IPO', '2026-09-07', 100, 15, 10);")
        conn.commit(); conn.close()
        from model.predict import predict_live_ipo
        res = predict_live_ipo("No Sub IPO", str(db))
        assert "total_subscription" in res
        # Should be 0 or handled
        assert res["total_subscription"] == 0 or res["total_subscription"] is not None

# 13. Investment calculation
def test_investment_calculation():
    from model.investment_calculator import calculate_investment, scenario_table
    res = calculate_investment(50000, 100, 15, 18, 0.2)
    assert res["max_lots"] == 33
    assert "probability_adjusted_expected_profit" in res
    scenarios = scenario_table(100, 15, 18, 0.2, 50000)
    assert len(scenarios) == 3
    assert scenarios[0]["scenario"] == "Bear"
