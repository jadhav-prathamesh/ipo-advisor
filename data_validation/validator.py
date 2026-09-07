"""validator.py - structured validation for historical/live IPO records."""
import re
import sqlite3
import math
import pandas as pd
from pathlib import Path
from datetime import datetime
from .cleaner import clean_price, clean_gmp, clean_subscription, clean_date, clean_percentage

REQUIRED_HISTORICAL = ["name", "issue_price_low", "issue_price_high", "lot_size", "issue_size_cr"]
REQUIRED_LIVE = ["name", "issue_price_low", "issue_price_high", "lot_size"]

def _is_missing(v):
    import math, pandas as pd
    if v is None:
        return True
    try:
        if pd.isna(v):
            return True
    except Exception:
        pass
    if isinstance(v, float) and math.isnan(v):
        return True
    s = str(v).strip()
    return s in ("", "-", "N/A", "NA", "nan", "None", "NaT")

def validate_ipo_record(record: dict) -> dict:
    errors = []
    # name
    name = record.get("name")
    if not name or not str(name).strip() or _is_missing(name):
        errors.append("missing IPO name")
    # issue prices
    low = record.get("issue_price_low")
    high = record.get("issue_price_high")
    if not _is_missing(low):
        clow = clean_price(low)
        if clow is None:
            errors.append(f"invalid issue_price_low: {low}")
        else:
            # will check high below
            pass
    else:
        clow = None
    if not _is_missing(high):
        chigh = clean_price(high)
        if chigh is None:
            errors.append(f"invalid issue_price_high: {high}")
        elif chigh <= 0:
            errors.append(f"invalid issue_price_high <=0: {chigh}")
    else:
        chigh = None
    if clow is not None and chigh is not None and clow > chigh:
        errors.append(f"issue_price_low {clow} > issue_price_high {chigh}")
    # lot_size
    lot = record.get("lot_size")
    if not _is_missing(lot):
        try:
            v = int(float(str(lot).replace(",", "").strip()))
            if v <= 0:
                errors.append(f"invalid lot_size <=0: {lot}")
        except Exception:
            errors.append(f"invalid lot_size: {lot}")
    # issue_size
    iss = record.get("issue_size_cr")
    if not _is_missing(iss):
        c = clean_price(iss)
        if c is None:
            errors.append(f"invalid issue_size_cr: {iss}")
        elif c < 0:
            errors.append(f"negative issue_size_cr: {iss}")
    # subscriptions
    import math, pandas as pd
    for fld in ["qib_sub", "nii_sub", "retail_sub", "total_sub"]:
        v = record.get(fld)
        # treat NaN/None as missing, not invalid
        if v is None or (isinstance(v, float) and math.isnan(v)) or (pd.isna(v) if 'pd' in globals() else False):
            continue
        if str(v).strip() in ("", "-", "N/A", "nan", "None"):
            continue
        cs = clean_subscription(v)
        if cs is None:
            errors.append(f"invalid {fld}: {v}")
        elif cs < 0:
            errors.append(f"negative {fld}: {v}")
        elif cs > 5000:
            errors.append(f"impossible {fld} >5000: {v}")
    # GMP
    for fld in ["gmp_value", "gmp_final", "gmp_day1", "gmp_day2"]:
        if fld in record and record[fld] not in (None, "", "-", "N/A"):
            v = record[fld]
            if v is None or (isinstance(v, float) and math.isnan(v)) or pd.isna(v):
                continue
            if str(v).strip() in ("nan", "None"):
                continue
            cg = clean_gmp(v)
            if cg is None and str(v).strip() not in ("0", "0.0"):
                if str(v).strip() != "0":
                    errors.append(f"invalid {fld}: {v}")
    # dates
    for fld in ["open_date", "close_date", "listing_date", "snapshot_date"]:
        if fld in record:
            v = record[fld]
            if _is_missing(v):
                continue
            cd = clean_date(v)
            if cd is None:
                errors.append(f"invalid {fld}: {v}")
    # allotment
    if "allotment_probability_retail" in record:
        v = record.get("allotment_probability_retail")
        if v is not None:
            try:
                fv = float(v)
                if not (0 <= fv <= 1):
                    errors.append(f"invalid allotment probability {v} not in [0,1]")
            except Exception:
                errors.append(f"invalid allotment probability {v}")
    # subscription logic
    total = clean_subscription(record.get("total_sub"))
    retail = clean_subscription(record.get("retail_sub"))
    if total is not None and retail is not None and retail > total * 5 and total > 0:
        # not necessarily error but flag
        pass

    return {"valid": len(errors) == 0, "errors": errors}

def _collect_missing_values(df):
    missing = {}
    for col in df.columns:
        cnt = int(df[col].isna().sum())
        if cnt > 0:
            missing[col] = cnt
    return missing

def validate_historical_data(db_path: str | Path) -> dict:
    db_path = Path(db_path)
    if not db_path.exists():
        return {"total_records": 0, "valid_records": 0, "invalid_records": 0, "missing_values": {}, "duplicates": 0, "errors": [f"DB not found: {db_path}"]}
    import pandas as pd
    try:
        conn = sqlite3.connect(str(db_path))
        try:
            df = pd.read_sql_query("SELECT * FROM historical_ipos", conn)
        except Exception as e:
            return {"total_records": 0, "valid_records": 0, "invalid_records": 0, "missing_values": {}, "duplicates": 0, "errors": [str(e)]}
        finally:
            conn.close()
    except Exception as e:
        return {"total_records": 0, "valid_records": 0, "invalid_records": 0, "missing_values": {}, "duplicates": 0, "errors": [str(e)]}

    total = len(df)
    missing = _collect_missing_values(df)
    # duplicates by name+listing_date
    dups = 0
    if "name" in df.columns and "listing_date" in df.columns:
        dups = int(df.duplicated(subset=["name", "listing_date"]).sum())

    errors = []
    valid = 0
    for _, row in df.iterrows():
        rec = row.to_dict()
        res = validate_ipo_record(rec)
        if res["valid"]:
            valid += 1
        else:
            for e in res["errors"]:
                errors.append(f"{rec.get('name','?')}: {e}")

    # check missing listing prices/gains
    for col in ["listing_open_price", "listing_close_price", "listing_gain_pct", "lot_size", "issue_size_cr"]:
        if col in df.columns:
            miss = int(df[col].isna().sum())
            if miss > 0:
                # already in missing, but add to errors if many
                pass

    return {
        "total_records": total,
        "valid_records": valid,
        "invalid_records": total - valid,
        "missing_values": missing,
        "duplicates": dups,
        "errors": errors[:50],  # limit
    }

def validate_live_data(db_path: str | Path) -> dict:
    db_path = Path(db_path)
    if not db_path.exists():
        return {"total_records": 0, "valid_records": 0, "invalid_records": 0, "missing_values": {}, "duplicates": 0, "errors": [f"DB not found: {db_path}"]}
    import pandas as pd
    try:
        conn = sqlite3.connect(str(db_path))
        try:
            df = pd.read_sql_query("SELECT * FROM live_ipo_snapshots", conn)
        except Exception as e:
            return {"total_records": 0, "valid_records": 0, "invalid_records": 0, "missing_values": {}, "duplicates": 0, "errors": [str(e)]}
        finally:
            conn.close()
    except Exception as e:
        return {"total_records": 0, "valid_records": 0, "invalid_records": 0, "missing_values": {}, "duplicates": 0, "errors": [str(e)]}

    total = len(df)
    missing = _collect_missing_values(df)
    dups = 0
    if "name" in df.columns and "snapshot_date" in df.columns:
        dups = int(df.duplicated(subset=["name", "snapshot_date"]).sum())
    errors = []
    valid = 0
    for _, row in df.iterrows():
        rec = row.to_dict()
        res = validate_ipo_record(rec)
        if res["valid"]:
            valid += 1
        else:
            for e in res["errors"]:
                errors.append(f"{rec.get('name','?')}: {e}")
    return {
        "total_records": total,
        "valid_records": valid,
        "invalid_records": total - valid,
        "missing_values": missing,
        "duplicates": dups,
        "errors": errors[:50],
    }
