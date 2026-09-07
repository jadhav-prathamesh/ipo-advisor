"""scheduler/refresh_job.py - Daily 18:00 IST refresh of live IPO snapshots."""
import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parent.parent))
import logging
from pathlib import Path
from datetime import datetime
import sqlite3

# Setup logging to data/scrape_errors.log (same as base_scraper)
LOG_PATH = Path(__file__).resolve().parent.parent / "data" / "scrape_errors.log"
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    filename=str(LOG_PATH),
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger("ipo_advisor.scheduler")

# Try pytz, fallback to zoneinfo
try:
    import pytz
    IST = pytz.timezone("Asia/Kolkata")
except ImportError:
    try:
        from zoneinfo import ZoneInfo
        IST = ZoneInfo("Asia/Kolkata")
    except Exception:
        IST = None
        print("Warning: No timezone library available, using naive IST (UTC+5:30)")

from apscheduler.schedulers.blocking import BlockingScheduler

def refresh_job():
    """Scrape live IPOs and GMP trends, save snapshots, log results."""
    start = datetime.now(IST) if IST else datetime.now()
    logger.info(f"Refresh job started at {start}")
    print(f"[{start}] Starting daily refresh ...")
    try:
        from scraper.live_scraper import scrape_open_ipos, get_ipo_gmp_trend, save_live_snapshot
        ipos = scrape_open_ipos()
        print(f"Scraped {len(ipos)} open IPOs")
        logger.info(f"Scraped {len(ipos)} open IPOs")
        if not ipos:
            logger.info("No open IPOs found during refresh")
            print("No open IPOs found")
            return

        # For each IPO, try to fetch GMP trend (best effort, don't stop pipeline on failure)
        for ipo in ipos:
            name = ipo.get("name", "unknown")
            try:
                trend = get_ipo_gmp_trend(name)
                logger.info(f"GMP trend for {name}: {len(trend)} points")
                print(f"  {name}: GMP trend {len(trend)} points, gmp={ipo.get('gmp_value')}")
            except Exception as e:
                logger.warning(f"GMP trend failed for {name}: {e}")
                print(f"  {name}: GMP trend failed: {e}")
                continue

        # Save via save_live_snapshot to both DBs for compatibility
        for db in ["data/ipo_data.db", "data/ipo.db"]:
            try:
                save_live_snapshot(ipos, db)
                logger.info(f"Saved {len(ipos)} live snapshots to {db}")
                print(f"Saved {len(ipos)} snapshots to {db}")
            except Exception as e:
                logger.error(f"Failed to save to {db}: {e}")
                print(f"Failed to save to {db}: {e}")

        end = datetime.now(IST) if IST else datetime.now()
        logger.info(f"Refresh job succeeded at {end}: {len(ipos)} IPOs")
        print(f"[{end}] Refresh succeeded: {len(ipos)} IPOs")

    except Exception as e:
        logger.error(f"Refresh job failed: {e}", exc_info=True)
        print(f"Refresh failed: {e}")

def main():
    scheduler = BlockingScheduler(timezone=IST)
    # Daily at 18:00 IST - use cron trigger
    if IST:
        scheduler.add_job(refresh_job, "cron", hour=18, minute=0, timezone=IST, id="daily_refresh")
    else:
        scheduler.add_job(refresh_job, "cron", hour=18, minute=0, id="daily_refresh")
    print("Scheduler started — daily refresh at 18:00 IST (Asia/Kolkata). Press Ctrl+C to exit.")
    logger.info("Scheduler started — daily refresh at 18:00 IST")
    # Optionally run once on startup? Spec says once daily, but helpful to run once now for demo
    # We will not auto-run, just schedule; user can trigger manually via python -m scheduler.refresh_job
    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        logger.info("Scheduler stopped")
        print("Scheduler stopped")

if __name__ == "__main__":
    main()
