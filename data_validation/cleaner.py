"""cleaner.py - safe parsing for IPO fields returning None on invalid."""
import re
from datetime import datetime
from typing import Optional

def clean_price(value) -> Optional[float]:
    if value is None:
        return None
    s = str(value).strip()
    if s in ("", "-", "N/A", "NA", "None", "--"):
        return None
    # remove currency, commas, per share
    s = s.replace("₹", "").replace(",", "").strip()
    m = re.search(r"[-+]?\d*\.?\d+", s)
    if not m:
        return None
    try:
        return float(m.group(0))
    except Exception:
        return None

def clean_percentage(value) -> Optional[float]:
    if value is None:
        return None
    s = str(value).strip()
    if s in ("", "-", "N/A", "NA", "None"):
        return None
    s = s.replace("%", "").replace(",", "").strip()
    m = re.search(r"[-+]?\d*\.?\d+", s)
    if not m:
        return None
    try:
        return float(m.group(0))
    except Exception:
        return None

def clean_gmp(value) -> Optional[float]:
    if value is None:
        return None
    s = str(value).strip()
    if s in ("", "-", "N/A", "NA", "None"):
        return None
    s = s.replace("₹", "").replace(",", "").strip()
    # gmp may be like "50" or "50.5"
    m = re.search(r"[-+]?\d*\.?\d+", s)
    if not m:
        return None
    try:
        v = float(m.group(0))
        # sanity: gmp absurd > 10000 likely data error
        if abs(v) > 10000:
            return None
        return v
    except Exception:
        return None

def clean_subscription(value) -> Optional[float]:
    if value is None:
        return None
    s = str(value).strip()
    if s in ("", "-", "N/A", "NA", "None"):
        return None
    s = s.replace(",", "").replace("x", "").replace("X", "").replace("%", "").strip()
    m = re.search(r"[-+]?\d*\.?\d+", s)
    if not m:
        return None
    try:
        v = float(m.group(0))
        if v < 0 or v > 5000:  # impossible subscription
            return None
        return v
    except Exception:
        return None

def clean_date(value) -> Optional[str]:
    if value is None:
        return None
    s = str(value).strip()
    if s in ("", "-", "N/A", "NA", "None"):
        return None
    # try several formats, return ISO YYYY-MM-DD
    for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%m/%d/%Y", "%d %b %Y", "%d %b, %Y", "%b %d, %Y", "%Y/%m/%d", "%d-%b-%Y"):
        try:
            dt = datetime.strptime(s, fmt)
            return dt.strftime("%Y-%m-%d")
        except Exception:
            continue
    # try parsing with dateutil if available? fallback to pandas
    try:
        import pandas as pd
        dt = pd.to_datetime(s, errors="coerce")
        if pd.isna(dt):
            return None
        return dt.strftime("%Y-%m-%d")
    except Exception:
        return None
