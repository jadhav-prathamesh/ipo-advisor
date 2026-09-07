import pandas as pd
from data_validation.cleaner import clean_price, clean_percentage, clean_gmp, clean_subscription, clean_date
from data_validation.validator import validate_ipo_record, validate_historical_data, validate_live_data
from pathlib import Path
import sqlite3, tempfile

def test_clean_price():
    assert clean_price("₹100") == 100.0
    assert clean_price("1,250") == 1250.0
    assert clean_price("-") is None
    assert clean_price("N/A") is None
    assert clean_price(None) is None
    assert clean_price("₹1,000 per share") == 1000.0

def test_clean_percentage():
    assert clean_percentage("15%") == 15.0
    assert clean_percentage("12.5%") == 12.5
    assert clean_percentage("-") is None

def test_clean_gmp():
    assert clean_gmp("₹50") == 50.0
    assert clean_gmp("-") is None
    assert clean_gmp("N/A") is None
    assert clean_gmp("1000000") is None  # absurd

def test_clean_subscription():
    assert clean_subscription("12.5x") == 12.5
    assert clean_subscription("1,250") == 1250.0
    assert clean_subscription("-") is None
    assert clean_subscription("N/A") is None

def test_clean_date():
    assert clean_date("2024-01-01") == "2024-01-01"
    assert clean_date("-") is None
    assert clean_date("N/A") is None
    assert clean_date(None) is None
    # pandas tolerant
    assert clean_date("01 Jan 2024") == "2024-01-01"

def test_validate_missing_name():
    rec = {"name": "", "issue_price_high": 100}
    res = validate_ipo_record(rec)
    assert not res["valid"]
    assert any("missing IPO name" in e for e in res["errors"])

def test_validate_invalid_price():
    rec = {"name": "Test", "issue_price_low": 200, "issue_price_high": 100}
    res = validate_ipo_record(rec)
    assert not res["valid"]
    assert any("issue_price_low" in e for e in res["errors"])

def test_validate_negative_subscription():
    rec = {"name": "Test", "retail_sub": -5}
    res = validate_ipo_record(rec)
    assert not res["valid"]

def test_validate_impossible_subscription():
    rec = {"name": "Test", "total_sub": 6000}
    res = validate_ipo_record(rec)
    assert not res["valid"]

def test_validate_historical_missing_db():
    res = validate_historical_data(Path("/tmp/nonexistent.db"))
    assert res["total_records"] == 0
    assert len(res["errors"]) > 0

def test_validate_historical_with_temp_db():
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "test.db"
        conn = sqlite3.connect(str(db))
        conn.executescript("""
        CREATE TABLE historical_ipos (id INTEGER PRIMARY KEY, name TEXT, issue_price_low REAL, issue_price_high REAL, lot_size INTEGER, issue_size_cr REAL, sector TEXT, open_date TEXT, close_date TEXT, listing_date TEXT, qib_sub REAL, nii_sub REAL, retail_sub REAL, total_sub REAL, gmp_day1 REAL, gmp_day2 REAL, gmp_final REAL, listing_open_price REAL, listing_close_price REAL, listing_gain_pct REAL);
        INSERT INTO historical_ipos (name, issue_price_low, issue_price_high, lot_size) VALUES ('Test IPO', 100, 110, 15);
        INSERT INTO historical_ipos (name, issue_price_low, issue_price_high, lot_size) VALUES ('Test IPO', 100, 110, 15);
        """)
        conn.commit(); conn.close()
        res = validate_historical_data(db)
        assert res["total_records"] == 2
        assert res["duplicates"] == 1
