"""scheduler/pipeline.py - Automated pipeline: scrape live -> validate -> features -> predict -> save -> dashboard data"""
import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parent.parent))
import logging
from pathlib import Path
from datetime import datetime
import sqlite3
import traceback

LOG_PATH = Path(__file__).resolve().parent.parent / "data" / "scrape_errors.log"
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
logging.basicConfig(filename=str(LOG_PATH), level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("ipo_advisor.pipeline")

try:
    import pytz
    IST = pytz.timezone("Asia/Kolkata")
except ImportError:
    try:
        from zoneinfo import ZoneInfo
        IST = ZoneInfo("Asia/Kolkata")
    except Exception:
        IST = None

def run_pipeline(db_path="data/ipo_data.db"):
    """Run full pipeline, log each step, never stop on single IPO failure."""
    start = datetime.now(IST) if IST else datetime.now()
    print(f"[{start}] Pipeline started")
    logger.info("Pipeline started")

    # 1. Scrape live IPOs
    try:
        from scraper.live_scraper import scrape_open_ipos, get_ipo_gmp_trend, save_live_snapshot
        ipos = scrape_open_ipos()
        print(f"1. Scraped {len(ipos)} live IPOs")
        logger.info(f"Scraped {len(ipos)} live IPOs")
    except Exception as e:
        logger.error(f"Scrape live failed: {e}", exc_info=True)
        print(f"Scrape live failed: {e}")
        return False

    # 2. Save snapshot (per IPO try/except so one failure doesn't stop)
    saved = 0
    for ipo in ipos:
        try:
            save_live_snapshot([ipo], db_path)
            saved += 1
        except Exception as e:
            logger.error(f"Save failed for {ipo.get('name')}: {e}")
            print(f"Save failed for {ipo.get('name')}: {e}")
    print(f"2. Saved {saved}/{len(ipos)} snapshots to {db_path}")
    logger.info(f"Saved {saved}/{len(ipos)} snapshots")

    # 3. Scrape GMP for each (best effort)
    for ipo in ipos:
        name = ipo.get("name","?")
        try:
            trend = get_ipo_gmp_trend(name)
            logger.info(f"GMP for {name}: {len(trend)} points")
        except Exception as e:
            logger.warning(f"GMP failed for {name}: {e}")
            print(f"GMP failed for {name}: {e}")
            continue

    # 4. Validate data
    try:
        from data_validation.validator import validate_live_data
        from data_validation.quality_report import generate_report
        report = validate_live_data(db_path)
        print(f"4. Validation: {report['valid_records']}/{report['total_records']} valid, {report['invalid_records']} invalid, {report['duplicates']} dups")
        logger.info(f"Validation: {report}")
        if report["invalid_records"]>0:
            logger.warning(f"Validation found {report['invalid_records']} invalid records")
    except Exception as e:
        logger.error(f"Validation failed: {e}")
        print(f"Validation failed: {e}")

    # 5. Build features
    try:
        import pandas as pd
        from features.feature_builder import build_features
        conn = sqlite3.connect(str(db_path))
        df = pd.read_sql_query("SELECT * FROM live_ipo_snapshots ORDER BY snapshot_date DESC", conn)
        conn.close()
        if not df.empty:
            df_feat = build_features(df)
            print(f"5. Built features for {len(df_feat)} rows, cols {len(df_feat.columns)}")
            logger.info(f"Built features: {df_feat.shape}")
        else:
            print("5. No live data to build features")
    except Exception as e:
        logger.error(f"Feature building failed: {e}", exc_info=True)
        print(f"Feature building failed: {e}")

    # 6. Load models
    try:
        import joblib
        clf_path = Path("model/saved_model.pkl")
        roi_path = Path("model/saved_roi_model.pkl")
        print(f"6. Models: classifier exists={clf_path.exists()}, roi exists={roi_path.exists()}")
        logger.info(f"Models check: clf {clf_path.exists()}, roi {roi_path.exists()}")
    except Exception as e:
        logger.error(f"Model load check failed: {e}")

    # 7. Generate predictions for each live IPO
    predictions = []
    try:
        from model.predict import predict_live_ipo
        for ipo in ipos:
            name = ipo.get("name")
            try:
                pred = predict_live_ipo(name, db_path)
                predictions.append(pred)
                print(f"  Predicted {name}: {pred.get('recommendation')} {pred.get('score')}/100")
            except Exception as e:
                logger.warning(f"Prediction failed for {name}: {e}")
                print(f"Prediction failed for {name}: {e}")
                continue
        logger.info(f"Generated {len(predictions)} predictions")
    except Exception as e:
        logger.error(f"Prediction generation failed: {e}", exc_info=True)
        print(f"Prediction generation failed: {e}")

    # 8. Save predictions (to predictions.json for dashboard)
    try:
        import json
        out = Path("data/predictions.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        # Convert numpy types
        def default(o):
            import numpy as np
            if isinstance(o, (np.integer, np.floating)):
                return float(o)
            raise TypeError
        out.write_text(json.dumps(predictions, indent=2, default=default))
        print(f"8. Saved {len(predictions)} predictions to {out}")
        logger.info(f"Saved predictions to {out}")
    except Exception as e:
        logger.error(f"Save predictions failed: {e}")

    # 9. Update dashboard data (already done via predictions.json)
    end = datetime.now(IST) if IST else datetime.now()
    print(f"[{end}] Pipeline completed: {len(predictions)} predictions")
    logger.info(f"Pipeline completed at {end}")
    return True

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--db", default="data/ipo_data.db")
    args = p.parse_args()
    run_pipeline(args.db)
