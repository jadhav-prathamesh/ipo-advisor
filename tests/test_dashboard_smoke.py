"""Smoke test verifying dashboard/app.py renders quickly without crashing on a fresh clone."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "dashboard" / "app.py")


def test_dashboard_loads_cleanly_without_db(monkeypatch):
    monkeypatch.setenv("IPO_AUTO_SCRAPE", "0")
    monkeypatch.setenv("IPO_DB_PATH", "data/__nonexistent_smoke_test__.db")
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    assert not at.exception, f"Dashboard raised exception: {at.exception}"
    assert any("No cached live IPO snapshots" in i.value for i in at.info)
