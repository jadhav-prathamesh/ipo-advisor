"""
base_scraper.py

Shared scraping utilities: rate limiting, on-disk HTML caching, and
two fetch modes (static requests+BeautifulSoup, and JS-rendered via
Playwright). All other scrapers should subclass or use BaseScraper
rather than calling requests/playwright directly, so caching and
rate limiting stay consistent everywhere.
"""

import time
import hashlib
import logging
from pathlib import Path
from functools import wraps

import requests
from bs4 import BeautifulSoup

# Playwright is imported lazily inside get_dynamic_html so that
# `pip install` for pure-static use cases doesn't require browser
# binaries to be present.

CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "raw_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

LOG_PATH = Path(__file__).resolve().parent.parent / "data" / "scrape_errors.log"
logging.basicConfig(
    filename=str(LOG_PATH),
    level=logging.WARNING,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger("ipo_advisor.scraper")

USER_AGENT = (
    "IPOAdvisorBot/0.1 (personal research script; "
    "contact: set-your-email-here@example.com)"
)

_last_call_time = 0.0


def rate_limit(seconds: float = 4.0):
    """
    Decorator enforcing a minimum gap between successive calls to any
    function it wraps, process-wide. Chittorgarh has no published API
    rate limits, so 4 seconds is a conservative default for a personal
    scraper -- raise it if you see 429s or CAPTCHAs.
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            global _last_call_time
            elapsed = time.monotonic() - _last_call_time
            wait = seconds - elapsed
            if wait > 0:
                time.sleep(wait)
            try:
                result = func(*args, **kwargs)
            finally:
                _last_call_time = time.monotonic()
            return result
        return wrapper
    return decorator


def _cache_path(url: str) -> Path:
    url_hash = hashlib.sha256(url.encode("utf-8")).hexdigest()
    return CACHE_DIR / f"{url_hash}.html"


def _read_cache(url: str, max_age_seconds: float | None) -> str | None:
    path = _cache_path(url)
    if not path.exists():
        return None
    if max_age_seconds is not None:
        age = time.time() - path.stat().st_mtime
        if age > max_age_seconds:
            return None
    return path.read_text(encoding="utf-8", errors="ignore")


def _write_cache(url: str, html: str) -> None:
    _cache_path(url).write_text(html, encoding="utf-8")


class BaseScraper:
    """
    Base class for all Chittorgarh scrapers.

    Usage:
        scraper = BaseScraper()
        soup = scraper.get_soup(url)                 # static pages
        soup = scraper.get_dynamic_html(url, wait_selector=".gmp-table")  # JS pages

    Caching policy:
        - historical / closed-IPO pages: cache forever (max_age_seconds=None
          means "no expiry" is NOT the default -- pass max_age_seconds=None
          explicitly from the historical scraper since that data never changes).
        - live / open-IPO pages: cache for a few hours (default below),
          since subscription and GMP numbers update during the trading day.
    """

    def __init__(self, default_cache_hours: float = 6.0):
        self.default_max_age = default_cache_hours * 3600
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT})

    @rate_limit(4.0)
    def _fetch_static(self, url: str) -> str:
        resp = self.session.get(url, timeout=20)
        resp.raise_for_status()
        return resp.text

    def get_soup(self, url: str, max_age_seconds: float | None = None) -> BeautifulSoup | None:
        """
        Fetch a static page and return a parsed BeautifulSoup object.
        Checks the on-disk cache first. Returns None (and logs) on failure
        rather than raising, so one broken page never crashes a batch run.
        """
        effective_max_age = self.default_max_age if max_age_seconds is None else max_age_seconds
        cached = _read_cache(url, effective_max_age)
        if cached is not None:
            return BeautifulSoup(cached, "html.parser")

        try:
            html = self._fetch_static(url)
        except Exception as exc:
            logger.warning("Static fetch failed for %s: %s", url, exc)
            return None

        _write_cache(url, html)
        return BeautifulSoup(html, "html.parser")

    @rate_limit(4.0)
    def _fetch_dynamic(self, url: str, wait_selector: str | None, wait_ms: int) -> str:
        # Imported here so environments without Playwright installed can
        # still use get_soup() for everything that doesn't need JS rendering.
        from playwright.sync_api import sync_playwright

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(user_agent=USER_AGENT)
            page.goto(url, timeout=30000)
            if wait_selector:
                try:
                    page.wait_for_selector(wait_selector, timeout=15000)
                except Exception as exc:
                    logger.warning(
                        "Selector %s not found on %s: %s", wait_selector, url, exc
                    )
            else:
                page.wait_for_timeout(wait_ms)
            html = page.content()
            browser.close()
            return html

    def get_dynamic_html(
        self,
        url: str,
        wait_selector: str | None = None,
        wait_ms: int = 3000,
        max_age_seconds: float | None = None,
    ) -> BeautifulSoup | None:
        """
        Fetch a JS-rendered page via headless Chromium (Playwright) and
        return a parsed BeautifulSoup object of the rendered DOM.

        wait_selector: CSS selector to wait for before capturing HTML
                       (preferred -- more reliable than a fixed sleep).
        wait_ms:       fallback fixed wait if no selector given.

        Same caching policy as get_soup().
        """
        effective_max_age = self.default_max_age if max_age_seconds is None else max_age_seconds
        cached = _read_cache(url, effective_max_age)
        if cached is not None:
            return BeautifulSoup(cached, "html.parser")

        try:
            html = self._fetch_dynamic(url, wait_selector, wait_ms)
        except Exception as exc:
            logger.warning("Dynamic fetch failed for %s: %s", url, exc)
            return None

        _write_cache(url, html)
        return BeautifulSoup(html, "html.parser")
