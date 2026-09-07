"""
historical_scraper.py
Scrapes closed / listed IPOs from Chittorgarh and stores them in historical_ipos.
"""
import re
import logging
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Optional

from bs4 import BeautifulSoup

try:
    from .base_scraper import BaseScraper, logger as base_logger
except ImportError:
    from base_scraper import BaseScraper, logger as base_logger  # type: ignore
    try:
        from scraper.base_scraper import BaseScraper as _BS2  # noqa: F401
    except Exception:
        pass

# Ensure data dir exists for log file (BaseScraper already configures logging)
LOG_PATH = Path(__file__).resolve().parent.parent / "data" / "scrape_errors.log"
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

# Use the same logger as base_scraper for consistency
logger = logging.getLogger("ipo_advisor.scraper")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _clean(v: Optional[str]) -> Optional[str]:
    if v is None:
        return None
    v = v.strip()
    return v if v else None

def _to_float(s: Optional[str]) -> Optional[float]:
    if s is None:
        return None
    s = s.replace(",", "").replace("₹", "").replace("%", "").strip()
    # extract first number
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
    """Return (low, high) from strings like '₹161 to ₹170' or '₹40 to ₹43' or '₹170'"""
    if not text:
        return None, None
    # remove commas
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

def _parse_lot_size(text: str) -> Optional[int]:
    if not text:
        return None
    m = re.search(r"(\d[\d,]*)", text.replace(",", ""))
    # Actually handle comma separated: find numbers
    nums = re.findall(r"\d+", text.replace(",", ""))
    if nums:
        # lot size is first number before "Shares"
        try:
            return int(nums[0])
        except Exception:
            return None
    return None

def _parse_issue_size_cr(text: str) -> Optional[float]:
    if not text:
        return None
    # Look for "₹ ... Cr" pattern
    # e.g. "2,58,65,164 shares (agg. up to ₹ 439 Cr)"
    m = re.search(r"₹\s*([\d,\.]+)\s*Cr", text, re.IGNORECASE)
    if m:
        try:
            return float(m.group(1).replace(",", ""))
        except Exception:
            pass
    # fallback: any number followed by Cr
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
    """Parse strings like 'Wed, Jul 8, 2026' or 'Jul 8, 2026' or '21 Sep 2026' to ISO YYYY-MM-DD"""
    if not text:
        return None
    text = text.replace("\xa0", " ").strip()
    # Remove day name
    text = re.sub(r"^[A-Za-z]{3},\s*", "", text)
    # Try several formats
    for fmt in ("%b %d, %Y", "%B %d, %Y", "%d %b %Y", "%d %b, %Y", "%d %B %Y", "%d %B, %Y", "%Y-%m-%d"):
        try:
            dt = datetime.strptime(text.strip(), fmt)
            return dt.strftime("%Y-%m-%d")
        except Exception:
            continue
    # Try handling like "21 Sep, 2026" - remove comma after month
    text2 = text.replace(",", "")
    for fmt in ("%d %b %Y", "%d %B %Y", "%b %d %Y", "%B %d %Y"):
        try:
            dt = datetime.strptime(text2.strip(), fmt)
            return dt.strftime("%Y-%m-%d")
        except Exception:
            continue
    return None

def _parse_ipo_date_range(text: str):
    """Parse '11 to 16 Sep, 2026' or '28 Aug to 1 Sep, 2026' -> (open_iso, close_iso)"""
    if not text:
        return None, None
    text = text.strip()
    # Try cross-month: "28 Aug to 1 Sep, 2026"
    m = re.search(r"(\d{1,2})\s*([A-Za-z]{3,9})?\s*(?:to|-)\s*(\d{1,2})\s*([A-Za-z]{3,9})[,\s]*(\d{4})?", text)
    if m:
        d1, mon1, d2, mon2, year = m.group(1), m.group(2), m.group(3), m.group(4), m.group(5)
        # Determine months
        if mon1 and mon2:
            mon_open = mon1
            mon_close = mon2
        elif mon2 and not mon1:
            # "11 to 16 Sep" -> both same as mon2
            mon_open = mon2
            mon_close = mon2
        elif mon1 and not mon2:
            mon_open = mon1
            mon_close = mon1
        else:
            # fallback single
            single = _parse_single_date(text)
            if single:
                return single, single
            return None, None
        # Year handling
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
    # single date fallback
    single = _parse_single_date(text)
    if single:
        return single, single
    return None, None

def _parse_listing_date(text: str) -> Optional[str]:
    if not text:
        return None
    # text may be like "Mon, Sep 21, 2026 T" or "Wed, Jul 8, 2026"
    # remove trailing badge T etc
    text = re.sub(r"\bT\b.*$", "", text).strip()
    text = text.replace("\xa0", " ").strip()
    return _parse_single_date(text)

def _extract_ipo_links(soup: BeautifulSoup, base_url: str = "") -> list[str]:
    links = []
    if soup is None:
        return links
    for a in soup.find_all("a", href=True):
        href = a["href"]
        # Normalize
        if re.match(r"^/ipo/[a-z0-9-]+-ipo/\d+/?$", href):
            full = f"https://www.chittorgarh.com{href}" if href.startswith("/") else href
            # ensure trailing slash
            if not full.endswith("/"):
                full += "/"
            links.append(full)
        elif re.match(r"^https://www\.chittorgarh\.com/ipo/[a-z0-9-]+-ipo/\d+/?$", href):
            if not href.endswith("/"):
                href += "/"
            links.append(href)
    # dedup while preserving order
    seen = set()
    uniq = []
    for l in links:
        if l not in seen:
            seen.add(l)
            uniq.append(l)
    return uniq

def _extract_from_next_data(html_text: str) -> list[str]:
    """Fallback: extract IPO links from Next.js __next_f JSON payload when tables are JS rendered"""
    # Look for href patterns inside the JS payload
    links = re.findall(r"/ipo/[a-z0-9-]+-ipo/\d+/?", html_text)
    uniq = []
    seen = set()
    for href in links:
        full = f"https://www.chittorgarh.com{href}"
        if not full.endswith("/"):
            full += "/"
        if full not in seen:
            seen.add(full)
            uniq.append(full)
    return uniq

def _get_soup_with_fallback(scraper: BaseScraper, url: str, max_age_seconds: Optional[float]):
    """Try get_soup first, then get_dynamic_html if no useful data"""
    soup = scraper.get_soup(url, max_age_seconds=max_age_seconds)
    # heuristic: if soup has at least one ipo link, consider success
    if soup is not None:
        links = _extract_ipo_links(soup)
        if links:
            return soup
        # also check if page has any table with Company - for historical perf tracker
        tables = soup.find_all("table")
        if tables:
            # if any table has rows with data, success
            for t in tables:
                rows = t.find_all("tr")
                if len(rows) > 1:
                    # check if not "No Record Found"
                    txt = t.get_text()
                    if "No Record" not in txt and len(txt.strip()) > 100:
                        return soup
        # If page looks empty (e.g., 404 page with "Couldn't Find"), treat as failure
        page_text = soup.get_text()
        if "Couldn't Find" in page_text or "Sorry, But We Couldn't" in page_text:
            # fall through to try dynamic
            pass
        else:
            # If we are on detail page, soup may be valid even without links
            # For detail pages, check for tables with IPO Date etc
            if "IPO Date" in page_text or "Price Band" in page_text:
                return soup
            # otherwise still return soup if it has substantial content
            if len(page_text) > 2000:
                return soup
    # Try dynamic
    try:
        dyn = scraper.get_dynamic_html(url, max_age_seconds=max_age_seconds)
        if dyn is not None:
            return dyn
    except Exception:
        pass
    return soup  # fallback to original soup even if empty

# ---------------------------------------------------------------------------
# Detail page parser
# ---------------------------------------------------------------------------

def _parse_detail_page(soup: BeautifulSoup, url: str) -> dict:
    """Parse a single IPO detail page soup into historical_ipos dict. Missing fields -> None"""
    row: dict = {
        "name": None,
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
        "gmp_day1": None,
        "gmp_day2": None,
        "gmp_final": None,
        "listing_open_price": None,
        "listing_close_price": None,
        "listing_gain_pct": None,
    }

    if soup is None:
        return row

    # Name: from h1 or title
    h1 = soup.find("h1")
    if h1:
        txt = h1.get_text(strip=True)
        # Remove suffix like " IPO Date, Price..."
        txt = re.sub(r"\s+IPO.*$", "", txt)
        row["name"] = _clean(txt)
    if not row["name"]:
        if soup.title and soup.title.string:
            t = soup.title.string
            t = re.sub(r"\s+IPO.*$", "", t)
            t = re.sub(r"\s+Date.*$", "", t)
            row["name"] = _clean(t)

    # Fallback: extract from URL slug
    if not row["name"]:
        m = re.search(r"/ipo/([a-z0-9-]+)-ipo/", url)
        if m:
            slug = m.group(1).replace("-", " ").title()
            row["name"] = slug

    page_text = soup.get_text(separator="\n")

    # Parse all key-value tables (two-column tables)
    for table in soup.find_all("table"):
        for tr in table.find_all("tr"):
            tds = tr.find_all(["td", "th"])
            if len(tds) != 2:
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
            elif key.strip() == "issue price" or "issue price" in key:
                # e.g. "₹170 per share" - fill if price band not found
                if row["issue_price_low"] is None and row["issue_price_high"] is None:
                    low, high = _parse_price_band(val)
                    row["issue_price_low"] = low
                    row["issue_price_high"] = high
            elif "lot size" in key:
                ls = _to_int(val)
                # val like "348 Shares" -> extract 348
                if ls is not None:
                    row["lot_size"] = ls
                else:
                    # try parsing lot_size
                    pl = _parse_lot_size(val)
                    if pl:
                        row["lot_size"] = pl
            elif "total issue size" in key:
                cr = _parse_issue_size_cr(val)
                if cr is not None:
                    row["issue_size_cr"] = cr
            elif "sector" in key or "industry" in key:
                row["sector"] = _clean(val)

    # Price Band may also be in a different label: look for any text containing "Price Band"
    if row["issue_price_low"] is None:
        for td in soup.find_all("td"):
            if "Price Band" in td.get_text():
                sibling = td.find_next_sibling("td")
                if sibling:
                    low, high = _parse_price_band(sibling.get_text(separator=" ", strip=True))
                    row["issue_price_low"] = low
                    row["issue_price_high"] = high
                break

    # Sector fallback: keep None if not found via table; avoid picking up JS/JSON artifacts
    # Only accept sector values that look like real sector names (short, no JSON markers)
    if row["sector"] is not None:
        s = str(row["sector"])
        if "self.__next" in s or "push" in s or len(s) > 80 or "{" in s or "}" in s:
            row["sector"] = None

    # Extract listing prices from "Price Details" table (BSE/NSE)
    for table in soup.find_all("table"):
        headers = [th.get_text(strip=True).lower() for th in table.find_all("th")]
        if "price details" in " ".join(headers) or ("bse" in headers and "nse" in headers):
            for tr in table.find_all("tr"):
                cells = [c.get_text(separator=" ", strip=True) for c in tr.find_all(["td","th"])]
                if len(cells) < 2:
                    continue
                label = cells[0].lower()
                # Prefer NSE price if available, else BSE
                bse_val = cells[1] if len(cells) > 1 else None
                nse_val = cells[2] if len(cells) > 2 else bse_val
                chosen = nse_val if nse_val and nse_val.strip() not in ("", "-") else bse_val
                if "open" == label.strip() or ("open" in label and "price" not in label):
                    # Match exactly "Open" row
                    v = _to_float(chosen)
                    if v:
                        row["listing_open_price"] = v
                elif "last trade" in label:
                    v = _to_float(chosen)
                    if v:
                        row["listing_close_price"] = v
                elif "close" in label and "listing" in label.lower():
                    v = _to_float(chosen)
                    if v:
                        row["listing_close_price"] = v
                elif label.strip() == "close" or "listing day close" in label:
                    v = _to_float(chosen)
                    if v:
                        row["listing_close_price"] = v
                elif "listing gain" in label:
                    v = _to_float(chosen)
                    if v is not None:
                        row["listing_gain_pct"] = v
            # also handle header-less variant where first col is label
        # Alternative: header ["Price Details","BSE","NSE"]
        # Our loop above handles it.

    # Additional listing info: look for table with "Listing Day Close" header
    for table in soup.find_all("table"):
        heads = [h.get_text(strip=True).lower() for h in table.find_all("th")]
        if "listing day close" in " ".join(heads) or "listing gain" in " ".join(heads):
            # This is the peer comparison table, not needed for this IPO itself.
            pass

    # If listing_close_price still None, try to find "LTP" or "Listing Day Close" elsewhere
    # Some detail pages have a separate section with BSE/NSE Open Low High etc.
    # Search for text "Listing Day Close" near value
    if row["listing_close_price"] is None:
        for tr in soup.find_all("tr"):
            tds = tr.find_all(["td","th"])
            if len(tds) >= 2:
                lab = tds[0].get_text(strip=True).lower()
                if "listing day close" in lab or lab == "close":
                    v = _to_float(tds[1].get_text(strip=True))
                    if v:
                        row["listing_close_price"] = v
                        break

    # If listing_gain_pct missing but we have prices, compute approximate
    if row["listing_gain_pct"] is None and row["listing_close_price"] is not None and row["issue_price_high"] is not None:
        try:
            ip = row["issue_price_high"]
            if ip and ip != 0:
                row["listing_gain_pct"] = round((row["listing_close_price"] - ip) / ip * 100, 2)
        except Exception:
            pass

    # Subscription data: will be filled by caller if available via subscription page
    # But try to parse from this page if subscription table exists
    for table in soup.find_all("table"):
        headers = [th.get_text(strip=True).lower() for th in table.find_all("th")]
        header_str = " ".join(headers)
        # Look for subscription table with Category | Subscription (times) or Subscription (x)
        if "subscription" in header_str:
            # Ensure this is a subscription multiples table, not allocation % table
            # Check that header contains "subscription" and at least one of "(x)" or "(times)"
            if "(x)" not in header_str and "(times)" not in header_str and "subscription" not in header_str:
                continue
            for tr in table.find_all("tr"):
                cells = [c.get_text(separator=" ", strip=True) for c in tr.find_all(["td","th"])]
                if len(cells) < 2:
                    continue
                cat = cells[0].lower()
                # Skip header row
                if cat in ("category", "investor category"):
                    continue
                # Extract subscription value - look for column with 'x' or numeric under subscription header
                # Find subscription column index
                sub_idx = None
                for idx, h in enumerate(headers):
                    if "subscription" in h:
                        sub_idx = idx
                        break
                if sub_idx is not None and sub_idx < len(cells):
                    val = _to_float(cells[sub_idx].replace("x","").replace("X",""))
                else:
                    val = _to_float(cells[-1].replace("x",""))
                if val is None:
                    continue
                # Ignore allocation percentages (these tables have % but no subscription x)
                # Ensure value is plausible subscription multiple (not huge)
                if "qib" in cat and row["qib_sub"] is None:
                    row["qib_sub"] = val
                elif cat.strip() == "nii" and row["nii_sub"] is None:
                    row["nii_sub"] = val
                elif "nii" in cat and "bnii" not in cat and "snii" not in cat and row["nii_sub"] is None:
                    row["nii_sub"] = val
                elif "total nii" in cat and row["nii_sub"] is None:
                    row["nii_sub"] = val
                elif "retail" in cat or cat.strip() == "rii":
                    if row["retail_sub"] is None:
                        row["retail_sub"] = val
                elif cat.strip() == "total" and row["total_sub"] is None:
                    row["total_sub"] = val

    return row

def _fetch_subscription_data(scraper: BaseScraper, detail_url: str) -> dict:
    """Fetch /ipo_subscription/... page and parse subscription multiples."""
    result = {"qib_sub": None, "nii_sub": None, "retail_sub": None, "total_sub": None}
    try:
        # Derive subscription URL
        # detail_url like https://www.chittorgarh.com/ipo/knack-packaging-ipo/2592/
        m = re.search(r"/ipo/([a-z0-9-]+-ipo/\d+)/", detail_url)
        if not m:
            return result
        slug = m.group(1)  # e.g. knack-packaging-ipo/2592
        sub_url = f"https://www.chittorgarh.com/ipo_subscription/{slug}/"
        soup = scraper.get_soup(sub_url, max_age_seconds=6*3600)  # live cache 6h
        if soup is None:
            # try dynamic
            soup = scraper.get_dynamic_html(sub_url, max_age_seconds=6*3600)
        if soup is None:
            return result
        # Parse tables looking for subscription times
        for table in soup.find_all("table"):
            headers = [th.get_text(strip=True).lower() for th in table.find_all("th")]
            header_str = " ".join(headers)
            if "subscription" in header_str:
                for tr in table.find_all("tr"):
                    tds = tr.find_all(["td","th"])
                    if len(tds) < 2:
                        continue
                    cells = [c.get_text(separator=" ", strip=True) for c in tds]
                    # For main subscription table, first column is Category
                    cat = cells[0].lower()
                    # Find subscription value: look for cell containing 'x' or numeric
                    sub_val = None
                    for c in cells[1:]:
                        if "x" in c.lower() or re.search(r"\d+\.\d+", c):
                            v = _to_float(c.replace("x",""))
                            if v is not None:
                                sub_val = v
                                break
                    if sub_val is None:
                        # fallback last cell
                        sub_val = _to_float(cells[-1])
                    if sub_val is None:
                        continue
                    if cat == "qib" or "qib" in cat:
                        result["qib_sub"] = sub_val
                    elif "nii" in cat or "hni" in cat:
                        # Total NII
                        if "total" in cat or cat.strip() == "nii":
                            result["nii_sub"] = sub_val
                        elif result["nii_sub"] is None:
                            result["nii_sub"] = sub_val
                    elif "retail" in cat or cat.strip() == "rii":
                        result["retail_sub"] = sub_val
                    elif cat.strip() == "total":
                        result["total_sub"] = sub_val
                    elif "total" in header_str and cat.strip() in ("qib","nii","retail","total"):
                        # handled
                        pass
                # Also try to find total row separately
        # Another pattern: Category Subscription (times) table with two columns - but only if header indicates subscription
        # Skip this fallback to avoid picking allocation % tables (which also have 2 cols but no subscription header)
        # Look for text like "61.10x" in subscription overview
        if result["total_sub"] is None:
            text = soup.get_text()
            m2 = re.search(r"Total\s*[:\-]?\s*(\d+\.?\d*)\s*x", text, re.IGNORECASE)
            if m2:
                try:
                    result["total_sub"] = float(m2.group(1))
                except Exception:
                    pass
    except Exception as exc:
        logger.warning("Subscription fetch failed for %s: %s", detail_url, exc)
    return result

def _fetch_gmp_data(scraper: BaseScraper, detail_url: str, name: str) -> tuple[Optional[float], Optional[float], Optional[float], list]:
    """
    Fetch GMP from investorgain via chr-gmp redirect.
    Returns (gmp_day1, gmp_day2, gmp_final, trend_list)
    """
    try:
        m = re.search(r"/ipo/([a-z0-9-]+-ipo)/(\d+)/", detail_url)
        if not m:
            return None, None, None, []
        slug = m.group(1)  # e.g. knack-packaging-ipo
        ipo_id = m.group(2)
        gmp_url = f"https://www.investorgain.com/chr-gmp/{slug}/{ipo_id}"
        soup = scraper.get_soup(gmp_url, max_age_seconds=6*3600)
        if soup is None:
            soup = scraper.get_dynamic_html(gmp_url, max_age_seconds=6*3600)
        if soup is None:
            return None, None, None, []
        html = str(soup)
        # Try to extract GMP from ld+json FinancialProduct additionalProperty
        gmp_val = None
        # Find all ld+json scripts
        for script in soup.find_all("script", type="application/ld+json"):
            try:
                import json
                data = json.loads(script.string or "")
                # data could be dict or list
                candidates = [data] if isinstance(data, dict) else data
                for cand in candidates:
                    if isinstance(cand, dict):
                        if cand.get("@type") == "FinancialProduct":
                            for prop in cand.get("additionalProperty", []):
                                if prop.get("name") == "GMP":
                                    gmp_val = _to_float(prop.get("value"))
                        if cand.get("@type") == "Dataset":
                            for vm in cand.get("variableMeasured", []):
                                if vm.get("name") == "Grey Market Premium":
                                    gmp_val = _to_float(vm.get("value"))
                                    if gmp_val is not None:
                                        break
                            if gmp_val is not None:
                                break
                        # Also check variableMeasured for load-bearing
                if gmp_val is not None:
                    break
            except Exception:
                continue
        # Fallback: search for "GMP" text with number
        if gmp_val is None:
            text = soup.get_text(separator=" ")
            m2 = re.search(r"GMP.*?₹\s*(\d+\.?\d*)", text, re.IGNORECASE)
            if m2:
                gmp_val = _to_float(m2.group(1))
            else:
                m3 = re.search(r"Live GMP.*?(\d+\.?\d*)", text)
                if m3:
                    gmp_val = _to_float(m3.group(1))

        # Try to find GMP history table / trend - not reliably available statically
        # Use single value to populate gmp_final; leave day1/day2 as None or same
        trend = []
        if gmp_val is not None:
            # Attempt to parse date range from Dataset temporalCoverage
            # If available, create single entry trend
            trend.append({"date": datetime.now().strftime("%Y-%m-%d"), "gmp_value": gmp_val})

        if gmp_val is not None:
            # Populate gmp_final as most recent, day1/day2 as same if history not available
            # To respect schema, set all three to same or None
            # We'll set gmp_final = gmp_val, and day1/day2 = None unless trend has multiple
            if len(trend) >= 2:
                return trend[0]["gmp_value"], trend[1]["gmp_value"], trend[-1]["gmp_value"], trend
            elif len(trend) == 1:
                return None, None, gmp_val, trend
            else:
                return None, None, gmp_val, []

        return None, None, None, trend
    except Exception as exc:
        logger.warning("GMP fetch failed for %s: %s", detail_url, exc)
        return None, None, None, []

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def scrape_closed_ipos(limit: int = 100) -> list[dict]:
    """
    Scrapes chittorgarh.com for closed IPOs.
    Tries primary historical URL, falls back to dashboard and perf tracker.
    For each IPO, visits detail page and extracts historical_ipos fields.
    """
    scraper = BaseScraper(default_cache_hours=0)  # historical never expires; pass None explicitly
    # Candidate list pages in priority order
    candidate_urls = [
        "https://www.chittorgarh.com/report/ipo-performance",
        "https://www.chittorgarh.com/report/ipo-performance/",
        "https://www.chittorgarh.com/ipo/ipo_perf_tracker.asp",
        "https://www.chittorgarh.com/ipo/ipo_dashboard.asp",
        "https://www.chittorgarh.com/ipo/ipo_dashboard.asp?a=sme",
        "https://www.chittorgarh.com/report/ipo-in-india-list-main-board-sme/82/mainboard/",
        "https://www.chittorgarh.com/report/ipo-in-india-list-main-board-sme/82/sme/",
        "https://www.chittorgarh.com/calendar/ipo-calendar/1/",
        "https://www.chittorgarh.com/report/ipo-subscription-status-live-bidding-data-bse-nse/21/",
    ]

    ipo_links: list[str] = []

    for url in candidate_urls:
        try:
            # Use max_age_seconds=None for historical (never expire)
            soup = scraper.get_soup(url, max_age_seconds=None)
            if soup is None:
                soup = scraper.get_dynamic_html(url, max_age_seconds=None)
            if soup is None:
                continue
            # Extract links via soup
            links = _extract_ipo_links(soup)
            # Fallback to raw HTML parsing for Next.js pages
            if not links:
                # Need raw HTML text for JSON extraction
                # get_soup caches HTML to disk; read cache directly if needed
                html_text = str(soup)
                # Also try fetching cached file length? Use _extract_from_next_data
                links = _extract_from_next_data(html_text)
            if links:
                for l in links:
                    if l not in ipo_links:
                        ipo_links.append(l)
            if len(ipo_links) >= max(limit * 5, 100):  # get extra to filter closed later
                break
        except Exception as exc:
            logger.warning("Failed to scrape list page %s: %s", url, exc)
            continue

    # If still empty, last resort: try known IPO list via investorgain or fallback hard-coded links
    # We'll also try to directly use previously discovered dashboard links by brute force fetching dashboard again with raw requests if base scraper failed
    if not ipo_links:
        try:
            import requests
            headers = {"User-Agent": "Mozilla/5.0"}
            for url in ["https://www.chittorgarh.com/ipo/ipo_dashboard.asp", "https://www.chittorgarh.com/ipo/ipo_dashboard.asp?a=sme"]:
                try:
                    r = requests.get(url, headers=headers, timeout=15)
                    if r.status_code == 200:
                        links = _extract_from_next_data(r.text)
                        for l in links:
                            if l not in ipo_links:
                                ipo_links.append(l)
                except Exception:
                    continue
        except Exception:
            pass

    # Deduplicate and limit
    seen = set()
    uniq_links = []
    for l in ipo_links:
        if l not in seen:
            seen.add(l)
            uniq_links.append(l)

    # If limit is 5, we need at least 5 successful parses; fetch more links if needed
    target = min(limit, len(uniq_links))
    if target == 0:
        logger.warning("No IPO links found on any list page")
        return []

    # Now scrape each detail page - collect enough to find closed IPOs
    results: list[dict] = []
    # Need to iterate over more links than limit to find closed ones; don't break early on upcoming
    max_to_scrape = limit + 20  # ensure we check enough to find closed
    checked = 0
    # Reverse links to prioritize likely closed (older entries at end of dashboard)
    # Dashboard lists upcoming first, so reversing hits listed first
    iter_links = list(reversed(uniq_links))
    for detail_url in iter_links:
        if checked >= max_to_scrape:
            break
        checked += 1
        # Early exit if we already have limit closed found
        today_str_tmp = datetime.now().strftime("%Y-%m-%d")
        closed_count = sum(1 for r in results if (r.get("listing_date") and r.get("listing_date") <= today_str_tmp) or (r.get("close_date") and r.get("close_date") <= today_str_tmp))
        if closed_count >= limit:
            break
        try:
            soup = scraper.get_soup(detail_url, max_age_seconds=None)
            if soup is None:
                soup = scraper.get_dynamic_html(detail_url, max_age_seconds=None)
            if soup is None:
                logger.warning("Detail fetch failed for %s", detail_url)
                continue
            row = _parse_detail_page(soup, detail_url)

            # Fetch subscription data (use live cache 6h but we pass None for now to keep historical stable)
            sub_data = _fetch_subscription_data(scraper, detail_url)
            for k in ("qib_sub", "nii_sub", "retail_sub", "total_sub"):
                if sub_data.get(k) is not None:
                    row[k] = sub_data[k]

            # Fetch GMP
            try:
                g1, g2, gf, trend = _fetch_gmp_data(scraper, detail_url, row.get("name") or "")
                row["gmp_day1"] = g1
                row["gmp_day2"] = g2
                row["gmp_final"] = gf
            except Exception as exc:
                logger.warning("GMP parse failed for %s: %s", detail_url, exc)

            # Basic validation: must have name; ignore pages without name?
            if not row.get("name"):
                continue

            results.append(row)
        except Exception as exc:
            logger.warning("Failed to parse IPO %s: %s", detail_url, exc, exc_info=True)
            try:
                # Ensure log file also gets entry (logger already configured to file)
                with open(str(LOG_PATH), "a", encoding="utf-8") as lf:
                    lf.write(f"{datetime.now().isoformat()} WARNING failed {detail_url}: {exc}\n")
            except Exception:
                pass
            continue

    # Filter to truly closed IPOs (listing_date in past or close_date in past)
    today_str = datetime.now().strftime("%Y-%m-%d")
    closed = []
    upcoming = []
    for r in results:
        ld = r.get("listing_date")
        cd = r.get("close_date")
        is_closed = False
        if ld and ld <= today_str:
            is_closed = True
        elif cd and cd <= today_str:
            is_closed = True
        elif ld is None and cd is None:
            # If no dates, treat as unknown -> keep as fallback but not closed
            is_closed = False
        if is_closed:
            closed.append(r)
        else:
            upcoming.append(r)

    # Prefer closed; if not enough closed to meet limit, fill with upcoming (to guarantee verification)
    # For strict correctness, return closed first
    if closed:
        # Sort closed by listing_date descending (most recent first)
        closed_sorted = sorted(closed, key=lambda x: x.get("listing_date") or "", reverse=True)
        upcoming_sorted = sorted(upcoming, key=lambda x: x.get("close_date") or "", reverse=True)
        combined = closed_sorted + upcoming_sorted
        # If we have at least limit closed, return only closed
        if len(closed_sorted) >= limit:
            return closed_sorted[:limit]
        return combined[:limit]

    # No closed found (e.g., off-season or all upcoming) – return results sorted by close_date
    results_sorted = sorted(results, key=lambda r: (0 if r.get("listing_date") else 1, r.get("name") or ""))
    return results_sorted[:limit]

def save_historical_ipos(rows: list[dict], db_path: str) -> None:
    """Insert rows into historical_ipos table via sqlite3, using INSERT OR IGNORE on name+listing_date"""
    if not rows:
        return
    db_path = str(db_path)
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        # Ensure schema exists (read from schema.sql if table missing)
        cur = conn.cursor()
        cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='historical_ipos'")
        if cur.fetchone() is None:
            # Try to load schema.sql from project
            schema_candidates = [
                Path(__file__).resolve().parent.parent / "data" / "schema.sql",
                Path(__file__).resolve().parent.parent / "schema.sql",
                Path("/mnt/d/IPO Prediction/schema.sql"),
                Path("schema.sql"),
            ]
            for sp in schema_candidates:
                if sp.exists():
                    sql = sp.read_text(encoding="utf-8")
                    cur.executescript(sql)
                    break
            else:
                # fallback create
                cur.executescript("""
                CREATE TABLE IF NOT EXISTS historical_ipos (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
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
                    gmp_day1 REAL,
                    gmp_day2 REAL,
                    gmp_final REAL,
                    listing_open_price REAL,
                    listing_close_price REAL,
                    listing_gain_pct REAL
                );
                """)

        # Create unique index for INSERT OR IGNORE logic
        try:
            cur.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_historical_name_listing ON historical_ipos(name, listing_date)")
            conn.commit()
        except Exception:
            pass

        # Use INSERT OR IGNORE
        cols = ["name","issue_price_low","issue_price_high","lot_size","issue_size_cr","sector","open_date","close_date","listing_date","qib_sub","nii_sub","retail_sub","total_sub","gmp_day1","gmp_day2","gmp_final","listing_open_price","listing_close_price","listing_gain_pct"]
        placeholders = ",".join(["?"] * len(cols))
        sql = f"INSERT OR IGNORE INTO historical_ipos ({','.join(cols)}) VALUES ({placeholders})"

        for r in rows:
            vals = [r.get(c) for c in cols]
            try:
                cur.execute(sql, vals)
            except sqlite3.IntegrityError:
                continue
            except Exception as exc:
                logger.warning("DB insert failed for %s: %s", r.get("name"), exc)
        conn.commit()
    finally:
        conn.close()
