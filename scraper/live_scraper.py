"""
live_scraper.py
Scrapes currently open IPOs from Chittorgarh and investorgain GMP pages.
"""
import re
import html
import logging
import sqlite3
import unicodedata
from datetime import datetime, date
from pathlib import Path
from typing import Optional

from bs4 import BeautifulSoup

try:
    from .base_scraper import BaseScraper, logger as base_logger
except ImportError:
    from base_scraper import BaseScraper, logger as base_logger  # type: ignore

LOG_PATH = Path(__file__).resolve().parent.parent / "data" / "scrape_errors.log"
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
logger = logging.getLogger("ipo_advisor.scraper")

# Reuse helpers from historical (duplicate to avoid circular import)

def _clean(v: Optional[str]) -> Optional[str]:
    if v is None:
        return None
    v = v.strip()
    return v if v else None

def _to_float(s: Optional[str]) -> Optional[float]:
    if s is None:
        return None
    s = s.replace(",", "").replace("₹", "").replace("%", "").strip()
    m = re.search(r"[-+]?\d*\.?\d+", s)
    if not m:
        return None
    try:
        return float(m.group(0))
    except Exception:
        return None

def _to_int(s: Optional[str]) -> Optional[int]:
    f = _to_float(s)
    if f is None:
        return None
    try:
        return int(round(f))
    except Exception:
        return None

def _parse_price_band(text: str):
    if not text:
        return None, None
    text = text.replace(",", "")
    nums = re.findall(r"(\d+\.?\d*)", text)
    if len(nums) >= 2:
        try:
            return float(nums[0]), float(nums[1])
        except Exception:
            return None, None
    if len(nums) == 1:
        try:
            v = float(nums[0])
            return v, v
        except Exception:
            return None, None
    return None, None

def _parse_issue_size_cr(text: str) -> Optional[float]:
    if not text:
        return None
    m = re.search(r"₹\s*([\d,\.]+)\s*Cr", text, re.IGNORECASE)
    if m:
        try:
            return float(m.group(1).replace(",", ""))
        except Exception:
            pass
    m = re.search(r"([\d,\.]+)\s*Cr", text, re.IGNORECASE)
    if m:
        try:
            return float(m.group(1).replace(",", ""))
        except Exception:
            pass
    return None

_MONTH_MAP = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12
}

def _parse_single_date(text: str) -> Optional[str]:
    if not text:
        return None
    text = text.replace("\xa0", " ").strip()
    text = re.sub(r"^[A-Za-z]{3},\s*", "", text)
    text = re.sub(r"\bT\b.*$", "", text).strip()
    for fmt in ("%b %d, %Y", "%B %d, %Y", "%d %b %Y", "%d %b, %Y", "%d %B %Y", "%d %B, %Y", "%Y-%m-%d"):
        try:
            dt = datetime.strptime(text.strip(), fmt)
            return dt.strftime("%Y-%m-%d")
        except Exception:
            continue
    text2 = text.replace(",", "")
    for fmt in ("%d %b %Y", "%d %B %Y", "%b %d %Y", "%B %d %Y"):
        try:
            dt = datetime.strptime(text2.strip(), fmt)
            return dt.strftime("%Y-%m-%d")
        except Exception:
            continue
    try:
        import pandas as pd
        dt = pd.to_datetime(text, errors="coerce")
        if pd.isna(dt):
            return None
        return dt.strftime("%Y-%m-%d")
    except Exception:
        return None

def _parse_ipo_date_range(text: str):
    if not text:
        return None, None
    text = text.strip()
    m = re.search(r"(\d{1,2})\s*([A-Za-z]{3,9})?\s*(?:to|-)\s*(\d{1,2})\s*([A-Za-z]{3,9})[,\s]*(\d{4})?", text)
    if m:
        d1, mon1, d2, mon2, year = m.group(1), m.group(2), m.group(3), m.group(4), m.group(5)
        if mon1 and mon2:
            mon_open, mon_close = mon1, mon2
        elif mon2 and not mon1:
            mon_open = mon_close = mon2
        elif mon1 and not mon2:
            mon_open = mon_close = mon1
        else:
            return None, None
        if year is None:
            ym = re.search(r"(\d{4})", text)
            year = ym.group(1) if ym else str(datetime.now().year)
        try:
            mon_open_num = _MONTH_MAP.get(mon_open[:3].lower())
            mon_close_num = _MONTH_MAP.get(mon_close[:3].lower())
            if mon_open_num is None or mon_close_num is None:
                return None, None
            open_dt = datetime(int(year), mon_open_num, int(d1))
            close_dt = datetime(int(year), mon_close_num, int(d2))
            return open_dt.strftime("%Y-%m-%d"), close_dt.strftime("%Y-%m-%d")
        except Exception:
            pass
    single = _parse_single_date(text)
    if single:
        return single, single
    return None, None

def _parse_listing_date(text: str) -> Optional[str]:
    if not text:
        return None
    text = re.sub(r"\bT\b.*$", "", text).strip()
    text = text.replace("\xa0", " ").strip()
    return _parse_single_date(text)

def normalize_ipo_name(name: str) -> str:
    """Safe normalization for IPO name lookup: lower, unescape, remove punctuation, collapse spaces."""
    if not name:
        return ""
    # HTML entities
    s = html.unescape(str(name))
    # Unicode normalize
    s = unicodedata.normalize("NFKD", s)
    # Lowercase
    s = s.lower().strip()
    # Replace Ltd/Limited variations to a common token for matching? Keep but normalize
    # Map "limited" -> "ltd" for better matching, but keep as token to avoid merging different companies
    # We'll normalize by removing punctuation and extra spaces, but keep words
    s = s.replace("&", " and ")
    # Remove punctuation except alphanumeric and spaces
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    # Handle "limited" -> "ltd" alias
    s = re.sub(r"\blimited\b", "ltd", s)
    s = re.sub(r"\bco\b", "company", s)
    # Collapse whitespace
    s = re.sub(r"\s+", " ", s).strip()
    return s

def _extract_ipo_links(soup: BeautifulSoup) -> list[str]:
    links = []
    if soup is None:
        return links
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if re.match(r"^/ipo/[a-z0-9-]+-ipo/\d+/?$", href):
            full = f"https://www.chittorgarh.com{href}" if href.startswith("/") else href
            if not full.endswith("/"):
                full += "/"
            links.append(full)
        elif re.match(r"^https://www\.chittorgarh\.com/ipo/[a-z0-9-]+-ipo/\d+/?$", href):
            if not href.endswith("/"):
                href += "/"
            links.append(href)
    seen=set()
    uniq=[]
    for l in links:
        if l not in seen:
            seen.add(l)
            uniq.append(l)
    return uniq

def _extract_from_next_data(html_text: str) -> list[str]:
    links = re.findall(r"/ipo/[a-z0-9-]+-ipo/\d+/?", html_text)
    uniq=[]
    seen=set()
    for href in links:
        full = f"https://www.chittorgarh.com{href}"
        if not full.endswith("/"):
            full += "/"
        if full not in seen:
            seen.add(full)
            uniq.append(full)
    return uniq

def _parse_detail_snapshot(soup: BeautifulSoup, url: str) -> dict:
    """Parse detail page for live snapshot fields: name, price_low/high, lot_size, issue_size, sector, dates, subs, gmp."""
    row = {
        "name": None,
        "ipo_name": None,
        "issue_price_low": None,
        "issue_price_high": None,
        "lot_size": None,
        "issue_size_cr": None,
        "sector": None,
        "open_date": None,
        "close_date": None,
        "listing_date": None,
        "qib_sub": None,
        "nii_sub": None,
        "retail_sub": None,
        "total_sub": None,
        "gmp_value": None,
    }
    if soup is None:
        return row
    h1 = soup.find("h1")
    if h1:
        txt = h1.get_text(strip=True)
        txt = re.sub(r"\s+IPO.*$", "", txt)
        row["name"] = _clean(txt)
    if not row["name"]:
        if soup.title and soup.title.string:
            t = re.sub(r"\s+IPO.*$", "", soup.title.string)
            row["name"] = _clean(t)
    if not row["name"]:
        m = re.search(r"/ipo/([a-z0-9-]+)-ipo/", url)
        if m:
            row["name"] = m.group(1).replace("-", " ").title()
    row["ipo_name"] = row["name"]

    # Parse key-value tables
    for table in soup.find_all("table"):
        for tr in table.find_all("tr"):
            tds = tr.find_all(["td","th"])
            if len(tds)!=2:
                continue
            key = tds[0].get_text(separator=" ", strip=True).lower()
            val = tds[1].get_text(separator=" ", strip=True)
            if "ipo date" in key:
                od, cd = _parse_ipo_date_range(val)
                if od:
                    row["open_date"] = od
                if cd:
                    row["close_date"] = cd
            elif "listing date" in key or "listed on" in key:
                ld = _parse_listing_date(val)
                if ld:
                    row["listing_date"] = ld
            elif "price band" in key:
                low, high = _parse_price_band(val)
                row["issue_price_low"] = low
                row["issue_price_high"] = high
            elif key.strip()=="issue price" or "issue price" in key:
                if row["issue_price_low"] is None:
                    low, high = _parse_price_band(val)
                    row["issue_price_low"]=low
                    row["issue_price_high"]=high
            elif "lot size" in key:
                row["lot_size"] = _to_int(val)
            elif "total issue size" in key:
                cr = _parse_issue_size_cr(val)
                if cr is not None:
                    row["issue_size_cr"] = cr
            elif "sector" in key or "industry" in key:
                # clean sector, avoid JSON artifacts
                sec = _clean(val)
                if sec and "self.__next" not in sec and len(sec)<80 and "{" not in sec:
                    row["sector"] = sec
            elif "issue size" in key and "total" in key:
                # fallback for issue size
                if row["issue_size_cr"] is None:
                    cr = _parse_issue_size_cr(val)
                    if cr is not None:
                        row["issue_size_cr"] = cr

    # Fallback price band search
    if row["issue_price_low"] is None:
        for td in soup.find_all("td"):
            if "Price Band" in td.get_text():
                sib = td.find_next_sibling("td")
                if sib:
                    low, high = _parse_price_band(sib.get_text(separator=" ", strip=True))
                    row["issue_price_low"]=low
                    row["issue_price_high"]=high
                break

    # Sector fallback: try to find via breadcrumbs or meta
    if not row["sector"]:
        # Try to find sector from page text like "Sector: X"
        text = soup.get_text(separator=" ")
        m = re.search(r"Sector\s*[:\-]\s*([A-Za-z &]+)", text, re.IGNORECASE)
        if m:
            sec = _clean(m.group(1))
            if sec and len(sec)<50 and "self.__next" not in sec:
                row["sector"]=sec

    return row

def _fetch_subscription_for_live(scraper: BaseScraper, detail_url: str) -> dict:
    result = {"qib_sub": None, "nii_sub": None, "retail_sub": None, "total_sub": None}
    try:
        m = re.search(r"/ipo/([a-z0-9-]+-ipo/\d+)/", detail_url)
        if not m:
            return result
        slug = m.group(1)
        sub_url = f"https://www.chittorgarh.com/ipo_subscription/{slug}/"
        soup = scraper.get_soup(sub_url)  # default cache 6h
        if soup is None:
            soup = scraper.get_dynamic_html(sub_url)
        if soup is None:
            return result
        for table in soup.find_all("table"):
            headers=[th.get_text(strip=True).lower() for th in table.find_all("th")]
            header_str=" ".join(headers)
            if "subscription" in header_str:
                for tr in table.find_all("tr"):
                    tds=tr.find_all(["td","th"])
                    if len(tds)<2:
                        continue
                    cells=[c.get_text(separator=" ", strip=True) for c in tds]
                    cat=cells[0].lower()
                    sub_val=None
                    for c in cells[1:]:
                        if "x" in c.lower() or re.search(r"\d+\.\d+", c):
                            sub_val=_to_float(c.replace("x",""))
                            if sub_val is not None:
                                break
                    if sub_val is None:
                        sub_val=_to_float(cells[-1])
                    if sub_val is None:
                        continue
                    if "qib" in cat:
                        result["qib_sub"]=sub_val
                    elif "nii" in cat or "hni" in cat:
                        if result["nii_sub"] is None:
                            result["nii_sub"]=sub_val
                        elif "total" in cat:
                            result["nii_sub"]=sub_val
                    elif "retail" in cat or cat.strip()=="rii":
                        result["retail_sub"]=sub_val
                    elif cat.strip()=="total":
                        result["total_sub"]=sub_val
        for table in soup.find_all("table"):
            for tr in table.find_all("tr"):
                tds=tr.find_all(["td","th"])
                if len(tds)==2:
                    k=tds[0].get_text(strip=True).lower()
                    v=_to_float(tds[1].get_text(strip=True).replace("x",""))
                    if k=="total" and result["total_sub"] is None and v is not None:
                        result["total_sub"]=v
        if result["total_sub"] is None:
            text=soup.get_text()
            m2=re.search(r"Total\s*[:\-]?\s*(\d+\.?\d*)\s*x", text, re.IGNORECASE)
            if m2:
                try:
                    result["total_sub"]=float(m2.group(1))
                except Exception:
                    pass
    except Exception as exc:
        logger.warning("Live subscription fetch failed for %s: %s", detail_url, exc)
    return result

def _fetch_gmp_value(scraper: BaseScraper, detail_url: str) -> Optional[float]:
    try:
        m = re.search(r"/ipo/([a-z0-9-]+-ipo)/(\d+)/", detail_url)
        if not m:
            return None
        slug=m.group(1)
        ipo_id=m.group(2)
        gmp_url=f"https://www.investorgain.com/chr-gmp/{slug}/{ipo_id}"
        soup=scraper.get_soup(gmp_url)
        if soup is None:
            soup=scraper.get_dynamic_html(gmp_url)
        if soup is None:
            return None
        import json
        gmp_val=None
        for script in soup.find_all("script", type="application/ld+json"):
            try:
                data=json.loads(script.string or "")
                candidates=[data] if isinstance(data, dict) else data
                for cand in candidates:
                    if isinstance(cand, dict):
                        if cand.get("@type")=="FinancialProduct":
                            for prop in cand.get("additionalProperty", []):
                                if prop.get("name")=="GMP":
                                    gmp_val=_to_float(prop.get("value"))
                        if cand.get("@type")=="Dataset":
                            for vm in cand.get("variableMeasured", []):
                                if vm.get("name")=="Grey Market Premium":
                                    gmp_val=_to_float(vm.get("value"))
                                    if gmp_val is not None:
                                        break
                            if gmp_val is not None:
                                break
                if gmp_val is not None:
                    break
            except Exception:
                continue
        if gmp_val is None:
            text=soup.get_text(separator=" ")
            m2=re.search(r"GMP.*?₹\s*(\d+\.?\d*)", text, re.IGNORECASE)
            if m2:
                gmp_val=_to_float(m2.group(1))
        return gmp_val
    except Exception as exc:
        logger.warning("GMP fetch failed for %s: %s", detail_url, exc)
        return None

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def scrape_open_ipos() -> list[dict]:
    """
    Scrapes chittorgarh.com/ipo for currently open IPOs.
    Checks both mainboard and SME sections.
    Returns current snapshot fields matching live_ipo_snapshots (now includes dates, issue_size, sector).
    """
    scraper = BaseScraper()  # default 6h cache for live
    list_urls = [
        "https://www.chittorgarh.com/ipo/ipo_dashboard.asp",
        "https://www.chittorgarh.com/ipo/ipo_dashboard.asp?a=sme",
    ]

    ipo_links: list[str] = []
    for url in list_urls:
        try:
            soup = scraper.get_soup(url)
            if soup is None:
                soup = scraper.get_dynamic_html(url)
            if soup is None:
                continue
            links = _extract_ipo_links(soup)
            if not links:
                links = _extract_from_next_data(str(soup))
            if not links:
                try:
                    import requests
                    r = requests.get(url, headers={"User-Agent":"Mozilla/5.0"}, timeout=15)
                    if r.status_code==200:
                        links = _extract_from_next_data(r.text)
                except Exception:
                    pass
            for l in links:
                if l not in ipo_links:
                    ipo_links.append(l)
        except Exception as exc:
            logger.warning("Failed to scrape live list %s: %s", url, exc)
            continue

    if not ipo_links:
        logger.warning("No live IPO links found")
        return []

    seen=set()
    uniq=[]
    for l in ipo_links:
        if l not in seen:
            seen.add(l)
            uniq.append(l)

    results=[]
    today = date.today()

    # Remove strict 12 limit - process all but with early stop if we have enough open
    # For performance, we will process all uniq but break early if we have >20 open and >30 total checked
    max_to_check = len(uniq)  # process all
    for detail_url in uniq:
        if len(results) >= 30:  # safety cap to avoid too many requests
            break
        try:
            soup = scraper.get_soup(detail_url)
            if soup is None:
                soup = scraper.get_dynamic_html(detail_url)
            if soup is None:
                logger.warning("Live detail fetch failed for %s", detail_url)
                continue

            # Extract dates for filtering
            open_date_iso=None
            close_date_iso=None
            listing_date_iso=None
            # Quick scan for dates
            for table in soup.find_all("table"):
                for tr in table.find_all("tr"):
                    tds=tr.find_all(["td","th"])
                    if len(tds)!=2:
                        continue
                    key=tds[0].get_text(strip=True).lower()
                    val=tds[1].get_text(strip=True)
                    if "ipo date" in key:
                        od, cd = _parse_ipo_date_range(val)
                        open_date_iso=od
                        close_date_iso=cd
                    elif "listing date" in key or "listed on" in key:
                        ld=_parse_single_date(val) if 'ld' not in locals() else _parse_single_date(val)
                        # Use helper
                        from datetime import datetime as dt
                        # reuse _parse_listing_date behavior
                        tmp = re.sub(r"\bT\b.*$", "", val).strip()
                        ld = _parse_single_date(tmp)
                        if ld:
                            listing_date_iso=ld
                if open_date_iso and close_date_iso:
                    # continue to get listing as well
                    pass

            # Heuristic for open: if close_date >= today (still open/upcoming) and open_date is not too far past
            # We want to include any IPO where close_date >= today (still open or upcoming) as "live"
            # For prediction we want all currently live (close >= today)
            is_live = False
            if close_date_iso:
                try:
                    cd = datetime.strptime(close_date_iso, "%Y-%m-%d").date()
                    if cd >= today:
                        is_live = True
                    # Also include if close was yesterday but listing not yet done (grace 2 days)
                    elif (today - cd).days <= 2:
                        is_live = True
                except Exception:
                    is_live=False
            else:
                # No date, keep as candidate but will be filtered later if no price
                is_live = True

            # For strict live, we want close >= today, but fallback will handle
            row = _parse_detail_snapshot(soup, detail_url)
            # Override dates from our scan (more reliable)
            if open_date_iso:
                row["open_date"]=open_date_iso
            if close_date_iso:
                row["close_date"]=close_date_iso
            if listing_date_iso:
                row["listing_date"]=listing_date_iso
            # If still missing open/close, try to get from row already parsed
            # row already has those from _parse_detail_snapshot if found

            # Add subscription
            sub = _fetch_subscription_for_live(scraper, detail_url)
            row.update(sub)
            # Add GMP
            row["gmp_value"] = _fetch_gmp_value(scraper, detail_url)
            # Ensure issue_size and sector are present (already from _parse_detail_snapshot)
            # Store open/close for filtering
            row["_open_date"] = row.get("open_date")
            row["_close_date"] = row.get("close_date")
            row["_is_live"] = is_live
            results.append(row)

        except Exception as exc:
            logger.warning("Failed live parse %s: %s", detail_url, exc, exc_info=True)
            try:
                with open(str(LOG_PATH), "a", encoding="utf-8") as lf:
                    lf.write(f"{datetime.now().isoformat()} WARNING live failed {detail_url}: {exc}\n")
            except Exception:
                pass
            continue

    # Filter to live only if we have at least one live
    live_only = [r for r in results if r.get("_is_live")]
    if live_only:
        results = live_only
    else:
        # Fallback: include all with close >= today or with price
        fallback=[]
        for r in results:
            cd=r.get("_close_date")
            if cd:
                try:
                    cd_d=datetime.strptime(cd, "%Y-%m-%d").date()
                    if cd_d >= today:
                        fallback.append(r)
                except Exception:
                    fallback.append(r)
            elif r.get("issue_price_low") is not None and r.get("lot_size") is not None:
                fallback.append(r)
        if fallback:
            results=fallback

    for r in results:
        r.pop("_open_date", None)
        r.pop("_close_date", None)
        r.pop("_is_live", None)

    # Filter out placeholder entries with no price and no lot size and no dates (e.g., NSE generic entry)
    filtered=[]
    for r in results:
        has_price = r.get("issue_price_low") is not None or r.get("issue_price_high") is not None
        has_lot = r.get("lot_size") is not None
        has_date = r.get("open_date") is not None or r.get("close_date") is not None
        # Keep only if has at least price or lot or date
        if has_price or has_lot or has_date:
            filtered.append(r)
        else:
            logger.info(f"Filtering out placeholder IPO without price/date: {r.get('name')}")
    results = filtered

    # Remove duplicates by normalized name
    seen_names=set()
    uniq_results=[]
    for r in results:
        nm=r.get("name")
        norm=normalize_ipo_name(nm) if nm else ""
        if norm and norm not in seen_names:
            seen_names.add(norm)
            uniq_results.append(r)
        elif not nm:
            uniq_results.append(r)
        elif norm not in seen_names:
            uniq_results.append(r)

    return uniq_results

def get_ipo_gmp_trend(ipo_name: str) -> list[dict]:
    """
    Returns [{"date": ..., "gmp_value": ...}, ...] from that IPO's dedicated GMP page on chittorgarh (investorgain).
    Tries to find IPO by name via searching chittorgarh dashboard for slug, then fetching investorgain GMP history.
    """
    scraper = BaseScraper()
    search_name = normalize_ipo_name(ipo_name)
    candidate_urls = [
        "https://www.chittorgarh.com/ipo/ipo_dashboard.asp",
        "https://www.chittorgarh.com/ipo/ipo_dashboard.asp?a=sme",
        "https://www.chittorgarh.com/report/ipo-in-india-list-main-board-sme/82/mainboard/",
        "https://www.chittorgarh.com/report/ipo-in-india-list-main-board-sme/82/sme/",
    ]
    found_url: Optional[str] = None
    best_score=0
    for url in candidate_urls:
        try:
            soup = scraper.get_soup(url)
            if soup is None:
                soup = scraper.get_dynamic_html(url)
            if soup is None:
                continue
            links = _extract_ipo_links(soup)
            if not links:
                links = _extract_from_next_data(str(soup))
            for l in links:
                m = re.search(r"/ipo/([a-z0-9-]+)-ipo/", l)
                if m:
                    slug_name = m.group(1).replace("-", " ").lower()
                    norm_slug = normalize_ipo_name(slug_name)
                    # score by token overlap
                    search_tokens=set(search_name.split())
                    slug_tokens=set(norm_slug.split())
                    overlap=len(search_tokens & slug_tokens)
                    # exact normalized match
                    if norm_slug == search_name:
                        found_url=l
                        best_score=100
                        break
                    if search_name in norm_slug or norm_slug in search_name:
                        if overlap>best_score:
                            best_score=overlap
                            found_url=l
                    elif overlap>=2 and overlap>best_score:
                        # At least 2 tokens overlap is strong
                        best_score=overlap
                        found_url=l
            if found_url and best_score==100:
                break
        except Exception:
            continue

    if not found_url:
        # Return empty as spec allows missing GMP
        return []

    try:
        m = re.search(r"/ipo/([a-z0-9-]+-ipo)/(\d+)/", found_url)
        if not m:
            return []
        slug = m.group(1)
        ipo_id = m.group(2)
        gmp_url = f"https://www.investorgain.com/chr-gmp/{slug}/{ipo_id}"
        soup = scraper.get_soup(gmp_url)
        if soup is None:
            soup = scraper.get_dynamic_html(gmp_url)
        if soup is None:
            return []

        import json
        gmp_val = None
        date_coverage = None
        for script in soup.find_all("script", type="application/ld+json"):
            try:
                data = json.loads(script.string or "")
                candidates = [data] if isinstance(data, dict) else data
                for cand in candidates:
                    if isinstance(cand, dict) and cand.get("@type") == "Dataset":
                        for vm in cand.get("variableMeasured", []):
                            if vm.get("name") == "Grey Market Premium":
                                gmp_val = _to_float(vm.get("value"))
                        tc = cand.get("temporalCoverage", "")
                        if tc and "/" in tc:
                            end = tc.split("/")[-1]
                            date_coverage = end
                        elif tc:
                            date_coverage = tc
                    if isinstance(cand, dict) and cand.get("@type") == "FinancialProduct":
                        for prop in cand.get("additionalProperty", []):
                            if prop.get("name") == "GMP":
                                gmp_val = _to_float(prop.get("value"))
                                if gmp_val is not None:
                                    break
            except Exception:
                continue

        if gmp_val is None:
            text = soup.get_text(separator=" ")
            m2 = re.search(r"GMP.*?₹\s*(\d+\.?\d*)", text, re.IGNORECASE)
            if m2:
                gmp_val = _to_float(m2.group(1))

        if gmp_val is None:
            return []

        trend_date = date_coverage if date_coverage else datetime.now().strftime("%Y-%m-%d")
        try:
            datetime.strptime(trend_date, "%Y-%m-%d")
        except Exception:
            trend_date = datetime.now().strftime("%Y-%m-%d")

        return [{"date": trend_date, "gmp_value": gmp_val}]

    except Exception as exc:
        logger.warning("GMP trend fetch failed for %s: %s", ipo_name, exc)
        return []

def _ensure_live_table(conn):
    cur=conn.cursor()
    # Add missing columns if not exists
    cur.execute("PRAGMA table_info(live_ipo_snapshots)")
    existing={row[1] for row in cur.fetchall()}
    needed={
        "issue_size_cr": "REAL",
        "sector": "TEXT",
        "open_date": "TEXT",
        "close_date": "TEXT",
        "listing_date": "TEXT",
    }
    for col, dtype in needed.items():
        if col not in existing:
            try:
                cur.execute(f"ALTER TABLE live_ipo_snapshots ADD COLUMN {col} {dtype}")
            except Exception as e:
                logger.warning(f"Failed to add column {col}: {e}")

def save_live_snapshot(rows: list[dict], db_path: str) -> None:
    """Inserts into live_ipo_snapshots with today's date as snapshot_date."""
    if not rows:
        return
    db_path = str(db_path)
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='live_ipo_snapshots'")
        if cur.fetchone() is None:
            schema_candidates = [
                Path(__file__).resolve().parent.parent / "data" / "schema.sql",
                Path(__file__).resolve().parent.parent / "schema.sql",
                Path("/mnt/d/IPO Prediction/schema.sql"),
                Path("schema.sql"),
            ]
            for sp in schema_candidates:
                if sp.exists():
                    cur.executescript(sp.read_text(encoding="utf-8"))
                    break
            else:
                cur.executescript("""
                CREATE TABLE IF NOT EXISTS live_ipo_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    snapshot_date TEXT NOT NULL,
                    issue_price_low REAL,
                    issue_price_high REAL,
                    lot_size INTEGER,
                    issue_size_cr REAL,
                    sector TEXT,
                    open_date TEXT,
                    close_date TEXT,
                    listing_date TEXT,
                    qib_sub REAL,
                    nii_sub REAL,
                    retail_sub REAL,
                    total_sub REAL,
                    gmp_value REAL
                );
                """)
        # Ensure new columns exist
        _ensure_live_table(conn)
        today_str = date.today().isoformat()
        cols = ["name","snapshot_date","issue_price_low","issue_price_high","lot_size","issue_size_cr","sector","open_date","close_date","listing_date","qib_sub","nii_sub","retail_sub","total_sub","gmp_value"]
        placeholders = ",".join(["?"] * len(cols))
        sql = f"INSERT INTO live_ipo_snapshots ({','.join(cols)}) VALUES ({placeholders})"
        for r in rows:
            vals = [
                r.get("name"),
                today_str,
                r.get("issue_price_low"),
                r.get("issue_price_high"),
                r.get("lot_size"),
                r.get("issue_size_cr"),
                r.get("sector"),
                r.get("open_date"),
                r.get("close_date"),
                r.get("listing_date"),
                r.get("qib_sub"),
                r.get("nii_sub"),
                r.get("retail_sub"),
                r.get("total_sub"),
                r.get("gmp_value"),
            ]
            try:
                cur.execute(sql, vals)
            except Exception as exc:
                logger.warning("Live snapshot insert failed for %s: %s", r.get("name"), exc)
        conn.commit()
    finally:
        conn.close()
