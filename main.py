#!/usr/bin/env python3
"""main.py - CLI for IPO Advisor end-to-end runnable system."""
import argparse
import sys
import sqlite3
from pathlib import Path
import subprocess
import json
from datetime import datetime
try:
    import pytz
    IST = pytz.timezone("Asia/Kolkata")
except ImportError:
    try:
        from zoneinfo import ZoneInfo
        IST = ZoneInfo("Asia/Kolkata")
    except Exception:
        IST = None

def _now_ist_str():
    now = datetime.now(IST) if IST else datetime.now()
    return now.strftime("%d-%m-%Y %H:%M IST") if IST else now.strftime("%Y-%m-%d %H:%M")

def cmd_init_db(args):
    schema_paths = [Path("data/schema.sql"), Path("schema.sql")]
    schema_file = next((p for p in schema_paths if p.exists()), None)
    if not schema_file:
        print("✗ schema.sql not found in data/ or ./")
        sys.exit(1)
    db_path = Path("data/ipo_data.db")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        sql = schema_file.read_text()
        sql += """
        CREATE TABLE IF NOT EXISTS prediction_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ipo_name TEXT NOT NULL,
            prediction_date TEXT NOT NULL,
            gmp REAL,
            gmp_pct REAL,
            total_subscription REAL,
            allotment_probability REAL,
            model_score REAL,
            recommendation TEXT,
            predicted_roi REAL,
            predicted_gain REAL,
            ml_confidence REAL,
            actual_listing_gain REAL
        );
        """
        conn = sqlite3.connect(str(db_path))
        conn.executescript(sql)
        # Ensure live columns exist (for old DBs)
        cur = conn.cursor()
        cur.execute("PRAGMA table_info(live_ipo_snapshots)")
        existing = {r[1] for r in cur.fetchall()}
        needed = {"issue_size_cr": "REAL", "sector": "TEXT", "open_date": "TEXT", "close_date": "TEXT", "listing_date": "TEXT"}
        for col, dtype in needed.items():
            if col not in existing:
                try:
                    cur.execute(f"ALTER TABLE live_ipo_snapshots ADD COLUMN {col} {dtype}")
                except Exception:
                    pass
        conn.commit()
        conn.close()
        legacy = Path("data/ipo.db")
        if not legacy.exists():
            conn2 = sqlite3.connect(str(legacy))
            conn2.executescript(sql)
            # add live columns for legacy too
            cur2 = conn2.cursor()
            cur2.execute("PRAGMA table_info(live_ipo_snapshots)")
            existing2 = {r[1] for r in cur2.fetchall()}
            for col, dtype in needed.items():
                if col not in existing2:
                    try:
                        cur2.execute(f"ALTER TABLE live_ipo_snapshots ADD COLUMN {col} {dtype}")
                    except Exception:
                        pass
            conn2.commit()
            conn2.close()
            print(f"✓ Also initialized legacy DB at {legacy} for compatibility")
        else:
            # Ensure legacy also has new columns
            try:
                conn2 = sqlite3.connect(str(legacy))
                cur2 = conn2.cursor()
                cur2.execute("PRAGMA table_info(live_ipo_snapshots)")
                existing2 = {r[1] for r in cur2.fetchall()}
                for col, dtype in needed.items():
                    if col not in existing2:
                        cur2.execute(f"ALTER TABLE live_ipo_snapshots ADD COLUMN {col} {dtype}")
                conn2.commit()
                conn2.close()
            except Exception:
                pass
        print(f"✓ DB initialized at {db_path} using {schema_file}")
    except Exception as e:
        print(f"✗ init-db failed: {e}")
        sys.exit(1)

def _format_date(iso):
    if not iso or iso in ("None","nan","NaT"):
        return "N/A"
    try:
        dt = datetime.strptime(str(iso), "%Y-%m-%d")
        return dt.strftime("%d-%m-%Y")
    except Exception:
        return str(iso)

def _display_live_table(rows):
    if not rows:
        print("\nNo currently open IPOs found.\n")
        return
    # Header
    print("\nCURRENTLY LIVE IPOs")
    print("="*100)
    header = f"{'IPO Name':<35} {'Start Date':<12} {'End Date':<12} {'Listing':<12} {'Price':<15} {'Lot':<6} {'GMP':<8} {'Sub':<8}"
    print(header)
    print("-"*100)
    for r in rows:
        name = r.get("name") or r.get("ipo_name") or "N/A"
        # Truncate name
        name_disp = name[:34]
        start = _format_date(r.get("open_date"))
        end = _format_date(r.get("close_date"))
        listing = _format_date(r.get("listing_date"))
        low = r.get("issue_price_low")
        high = r.get("issue_price_high")
        if low and high:
            price = f"₹{low:.0f}-{high:.0f}"
        elif high:
            price = f"₹{high:.0f}"
        elif low:
            price = f"₹{low:.0f}"
        else:
            price = "N/A"
        lot = r.get("lot_size") if r.get("lot_size") else "N/A"
        gmp = r.get("gmp_value")
        if gmp is None:
            gmp = r.get("gmp_final")
        gmp_s = f"₹{gmp:.0f}" if gmp not in (None, "N/A") else "N/A"
        sub = r.get("total_sub")
        if sub is None:
            sub = r.get("total_subscription")
        sub_s = f"{sub:.1f}x" if sub not in (None, "N/A") else "N/A"
        print(f"{name_disp:<35} {start:<12} {end:<12} {listing:<12} {price:<15} {str(lot):<6} {gmp_s:<8} {sub_s:<8}")
    print("-"*100)
    print(f"Total Live IPOs: {len(rows)}")
    print(f"Last Updated: {_now_ist_str()}")
    print("="*100 + "\n")

def cmd_scrape_live(args):
    print("Scraping live IPOs ...")
    try:
        from scraper.live_scraper import scrape_open_ipos, save_live_snapshot
        rows = scrape_open_ipos()
        if not rows:
            print("⚠ scrape-live: no open IPOs found (this is normal if none are open today).")
        for db in ["data/ipo_data.db", "data/ipo.db"]:
            try:
                if rows:
                    save_live_snapshot(rows, db)
                print(f"✓ Live snapshots saved to {db} ({len(rows)} rows)")
            except Exception as e:
                print(f"✗ Failed to save live to {db}: {e}")
        # Display table as per Part 5
        _display_live_table(rows)
        # Also show detailed where available
        if rows:
            print("Details (Issue Price, Lot Size, GMP, Subscription):")
            for r in rows[:10]:
                print(f"  - {r.get('name')}: Price ₹{r.get('issue_price_low')}-{r.get('issue_price_high')} Lot {r.get('lot_size')} GMP {r.get('gmp_value')} Sub QIB {r.get('qib_sub')} NII {r.get('nii_sub')} Retail {r.get('retail_sub')} Total {r.get('total_sub')}")
        print(f"✓ scrape-live success: {len(rows)} IPOs")
        if not rows:
            print("  (No open IPOs right now — try `python main.py backtest` for historical evaluation)")
    except Exception as e:
        print(f"✗ scrape-live failed: {e}")
        import traceback; traceback.print_exc()
        sys.exit(1)

def cmd_live_ipos(args):
    # Part 6: live-ipos command - scrape or refresh + display
    # If --refresh false, just display DB; but spec says scrape or refresh
    print("Fetching live IPOs ...")
    try:
        from scraper.live_scraper import scrape_open_ipos, save_live_snapshot
        # Always refresh to get latest
        rows = scrape_open_ipos()
        if rows:
            for db in ["data/ipo_data.db", "data/ipo.db"]:
                try:
                    save_live_snapshot(rows, db)
                except Exception:
                    pass
        else:
            # Fallback to DB if scrape returned empty (maybe cache)
            try:
                import pandas as pd, sqlite3
                conn = sqlite3.connect("data/ipo_data.db")
                df = pd.read_sql_query("SELECT * FROM live_ipo_snapshots ORDER BY snapshot_date DESC LIMIT 20", conn)
                # Deduplicate to latest per name
                if not df.empty:
                    df = df.sort_values("snapshot_date").groupby("name").last().reset_index()
                    rows = df.to_dict(orient="records")
                conn.close()
            except Exception:
                rows = []
        if not rows:
            print("\nNo currently open IPOs found.\n")
            return
        # Convert to expected fields for display
        # Ensure allotment prob is calculated if available
        try:
            from features.allotment_probability import retail_allotment_probability
        except ImportError:
            retail_allotment_probability = lambda x: 1.0 if x<=1 else 1/x

        # Display table
        print("\nCURRENTLY LIVE IPOs")
        print("="*100)
        print(f"{'IPO Name':<35} {'Start':<12} {'End':<12} {'Listing':<12} {'Price':<15} {'Lot':<6} {'GMP':<8} {'Sub':<8} {'Allotment':<10}")
        print("-"*100)
        for r in rows:
            name = r.get("name", "N/A")[:34]
            start = _format_date(r.get("open_date"))
            end = _format_date(r.get("close_date"))
            listing = _format_date(r.get("listing_date"))
            low = r.get("issue_price_low"); high = r.get("issue_price_high")
            price = f"₹{low:.0f}-{high:.0f}" if low and high else f"₹{high:.0f}" if high else "N/A"
            lot = r.get("lot_size") if r.get("lot_size") else "N/A"
            gmp = r.get("gmp_value") if r.get("gmp_value") is not None else r.get("gmp_final")
            gmp_s = f"₹{gmp:.0f}" if gmp not in (None, "N/A") else "N/A"
            sub = r.get("total_sub")
            sub_s = f"{sub:.1f}x" if sub not in (None, "N/A") else "N/A"
            retail = r.get("retail_sub")
            try:
                allot = retail_allotment_probability(float(retail)) if retail not in (None, "N/A") else None
                allot_s = f"{allot:.1%}" if allot is not None else "N/A"
            except Exception:
                allot_s = "N/A"
            print(f"{name:<35} {start:<12} {end:<12} {listing:<12} {price:<15} {str(lot):<6} {gmp_s:<8} {sub_s:<8} {allot_s:<10}")
        print("-"*100)
        print(f"Total Live IPOs: {len(rows)}")
        print(f"Last Updated: {_now_ist_str()}")
        print()
        print(f"✓ live-ipos: displayed {len(rows)} IPOs")
    except Exception as e:
        print(f"✗ live-ipos failed: {e}")
        import traceback; traceback.print_exc()
        sys.exit(1)

def cmd_analyze_live(args):
    print("Refreshing live IPO data ...")
    try:
        from scraper.live_scraper import scrape_open_ipos, save_live_snapshot
        rows = scrape_open_ipos()
        if rows:
            for db in ["data/ipo_data.db", "data/ipo.db"]:
                try:
                    save_live_snapshot(rows, db)
                except Exception:
                    pass
        if not rows:
            print("No currently open IPOs found.")
            return
        # Display numbered list
        print("\nSelect an IPO:")
        print("="*50)
        for i, r in enumerate(rows, 1):
            name = r.get("name", "N/A")
            start = _format_date(r.get("open_date"))
            end = _format_date(r.get("close_date"))
            print(f"{i}. {name} ({start} to {end})")
        print("="*50)
        # Interactive input
        try:
            choice = input("Enter number: ").strip()
        except EOFError:
            print("No input provided, aborting.")
            return
        if not choice:
            print("No selection, aborting.")
            return
        try:
            idx = int(choice) - 1
            if idx < 0 or idx >= len(rows):
                print(f"Invalid selection: {choice}. Must be 1-{len(rows)}")
                return
        except ValueError:
            print(f"Invalid number: {choice}")
            return
        selected = rows[idx].get("name")
        print(f"\nSelected: {selected}\n")
        # Run complete analysis via predict
        from model.predict import predict_live_ipo
        from model.investment_calculator import calculate_investment, scenario_table
        db = "data/ipo_data.db" if Path("data/ipo_data.db").exists() else "data/ipo.db"
        # Get investment amount
        try:
            inv_input = input("Enter investment amount [50000]: ").strip()
            investment = float(inv_input) if inv_input else 50000
        except Exception:
            investment = 50000
            print("Invalid investment, using 50000")
        result = predict_live_ipo(selected, db, investment_amount=investment)
        # Display complete analysis as per Part 8
        print("\n" + "="*50)
        print("IPO OVERVIEW")
        print("="*50)
        print(f"IPO Name: {result.get('ipo_name')}")
        print(f"Issue Price: ₹{result.get('issue_price')} (Lot Size: {result.get('lot_size')})")
        # Try to get more overview from DB row
        raw = rows[idx]
        print(f"Issue Size: {raw.get('issue_size_cr')} Cr" if raw.get('issue_size_cr') else "Issue Size: N/A")
        print(f"Sector: {raw.get('sector') or 'N/A'}")
        print(f"Application Start: {_format_date(raw.get('open_date'))}")
        print(f"Application End: {_format_date(raw.get('close_date'))}")
        print(f"Listing Date: {_format_date(raw.get('listing_date'))}")

        print("\n" + "="*50)
        print("MARKET DATA")
        print("="*50)
        gmp_val = raw.get("gmp_value")
        print(f"GMP: {'₹'+str(gmp_val) if gmp_val not in (None, 'N/A') else 'N/A'}")
        print(f"GMP %: {result.get('gmp_pct'):.2%}" if result.get('gmp_pct') is not None else "GMP %: N/A")
        # GMP Trend
        try:
            from scraper.live_scraper import get_ipo_gmp_trend
            trend = get_ipo_gmp_trend(selected)
            if trend:
                print(f"GMP Trend: {trend[0]['gmp_value']} → {trend[-1]['gmp_value']} ({len(trend)} points)")
            else:
                print("GMP Trend: N/A")
        except Exception:
            print("GMP Trend: N/A")
        print(f"QIB Subscription: {raw.get('qib_sub')}x" if raw.get('qib_sub') not in (None, "N/A") else "QIB Subscription: N/A")
        print(f"NII Subscription: {raw.get('nii_sub')}x" if raw.get('nii_sub') not in (None, "N/A") else "NII Subscription: N/A")
        print(f"Retail Subscription: {raw.get('retail_sub')}x" if raw.get('retail_sub') not in (None, "N/A") else "Retail Subscription: N/A")
        print(f"Total Subscription: {raw.get('total_sub')}x" if raw.get('total_sub') not in (None, "N/A") else "Total Subscription: N/A")
        print(f"Retail Allotment Probability: {result.get('allotment_probability_retail'):.2%}" if result.get('allotment_probability_retail') is not None else "Retail Allotment Probability: N/A")

        print("\n" + "="*50)
        print("MODEL PREDICTION")
        print("="*50)
        print(f"Predicted Listing Gain: {result.get('predicted_listing_gain_pct'):.2f}%" if result.get('predicted_listing_gain_pct') is not None else "Predicted Listing Gain: N/A")
        print(f"Predicted ROI: {result.get('predicted_roi_pct'):.2f}%" if result.get('predicted_roi_pct') is not None else "Predicted ROI: N/A")
        if result.get('lower_roi') is not None:
            print(f"Interval: {result.get('lower_roi'):.2f}% to {result.get('upper_roi'):.2f}%")
        elif result.get('roi_warning'):
            print(f"Warning: {result['roi_warning']}")
        print(f"ML Probability: {result.get('ml_probability'):.2%}" if result.get('ml_probability') is not None else "ML Probability: N/A")
        print(f"Model Confidence: {result.get('confidence'):.2%}" if result.get('confidence') is not None else "Model Confidence: N/A")
        print(f"Rule-Based Score: {result.get('rule_based_score')}/100 ({result.get('rule_based_recommendation')})")

        print("\n" + "="*50)
        print("INVESTMENT CALCULATOR")
        print("="*50)
        inv = result.get("investment")
        if inv:
            print(f"Investment amount: ₹{inv.get('investment_amount'):.0f}")
            print(f"Maximum lots: {inv.get('max_lots')}")
            print(f"Capital required: ₹{inv.get('capital_required'):.0f}" if inv.get('capital_required') not in (None, "N/A") else "Capital required: N/A")
            print(f"Expected listing price: ₹{inv.get('expected_listing_price'):.2f}" if inv.get('expected_listing_price') not in (None, "N/A") else "Expected listing price: N/A")
            print(f"Expected profit if allotted: ₹{inv.get('profit_per_lot_if_allotted'):.2f}" if inv.get('profit_per_lot_if_allotted') not in (None, "N/A") else "Expected profit if allotted: N/A")
            print(f"Expected ROI: {inv.get('roi_if_allotted_pct'):.2f}%" if inv.get('roi_if_allotted_pct') not in (None, "N/A") else "Expected ROI: N/A")
            print(f"Retail allotment probability: {inv.get('allotment_probability'):.2%}" if inv.get('allotment_probability') not in (None, "N/A") else "Retail allotment probability: N/A")
            print(f"Probability-adjusted expected profit: ₹{inv.get('probability_adjusted_expected_profit'):.2f}" if inv.get('probability_adjusted_expected_profit') not in (None, "N/A") else "Probability-adjusted expected profit: N/A")
            if inv.get("reason"):
                print(f"Note: {inv.get('reason')}")

        print("\n" + "="*50)
        print("FINAL DECISION")
        print("="*50)
        print(f"{result.get('recommendation')}")
        print(f"Score: {result.get('score'):.1f}/100")
        print(f"Risk: {result.get('risk_level')}")
        print(f"Confidence: {result.get('confidence'):.0%}" if result.get('confidence') is not None else "Confidence: N/A")
        print(f"Expected ROI: {result.get('predicted_roi_pct'):.2f}%" if result.get('predicted_roi_pct') is not None else "Expected ROI: N/A")
        if result.get('investment'):
            print(f"Expected Profit: ₹{result['investment'].get('probability_adjusted_expected_profit'):.2f}" if result['investment'].get('probability_adjusted_expected_profit') not in (None, "N/A") else "Expected Profit: N/A")

        print("\nWHY THIS DECISION?")
        print("\nPositive Factors:")
        for f in result.get("positive_factors", []):
            print(f"• {f}")
        print("\nRisk Factors:")
        for f in result.get("negative_factors", []):
            print(f"• {f}")
        print(f"\n{result.get('explanation')}")
        print("\n" + "="*50)
        print("Model output is a data-driven signal and not financial advice. IPO investments involve risk. GMP is an unregulated grey-market indicator and may differ significantly from actual listing performance.")
        print("="*50)

    except Exception as e:
        print(f"✗ analyze-live failed: {e}")
        import traceback; traceback.print_exc()

def cmd_scrape_historical(args):
    limit = args.limit
    print(f"Scraping historical IPOs (limit={limit}) ...")
    try:
        from scraper.historical_scraper import scrape_closed_ipos, save_historical_ipos
        rows = scrape_closed_ipos(limit=limit)
        if not rows:
            print("✗ scrape-historical: no rows returned (check scraper logs data/scrape_errors.log)")
            sys.exit(1)
        for db in ["data/ipo_data.db", "data/ipo.db"]:
            try:
                save_historical_ipos(rows, db)
                print(f"✓ Saved {len(rows)} historical rows to {db}")
            except Exception as e:
                print(f"✗ Failed to save to {db}: {e}")
        print(f"✓ scrape-historical success: {len(rows)} IPOs")
        for r in rows[:3]:
            print(f"  - {r.get('name')} ({r.get('listing_date')}) gain {r.get('listing_gain_pct')}")
    except Exception as e:
        print(f"✗ scrape-historical failed: {e}")
        import traceback; traceback.print_exc()
        sys.exit(1)

def cmd_train(args):
    print("Training classification model ...")
    try:
        from model.train import main as train_main
        train_main()
        print("✓ train completed")
    except Exception as e:
        print(f"✗ train failed: {e}")
        import traceback; traceback.print_exc()
        sys.exit(1)

def cmd_train_roi(args):
    print("Training ROI regression model ...")
    try:
        from model.roi_model import main as roi_main
        roi_main()
        print("✓ train-roi completed")
    except Exception as e:
        print(f"✗ train-roi failed: {e}")
        import traceback; traceback.print_exc()
        sys.exit(1)

def cmd_validate(args):
    print("Validating data ...")
    try:
        from data_validation.quality_report import generate_report
        db = "data/ipo_data.db"
        if not Path(db).exists():
            db = "data/ipo.db"
        generate_report(db)
        print("✓ validate-data completed")
    except Exception as e:
        print(f"✗ validate-data failed: {e}")
        import traceback; traceback.print_exc()
        sys.exit(1)

def cmd_backtest(args):
    print("Running backtest ...")
    try:
        from backtesting.backtester import run_backtest
        from backtesting.report import save_reports
        summary = run_backtest(db_path="data/ipo_data.db")
        if "error" in summary:
            print(f"✗ backtest error: {summary['error']}")
            sys.exit(1)
        save_reports(summary)
        print("✓ backtest completed")
    except Exception as e:
        print(f"✗ backtest failed: {e}")
        import traceback; traceback.print_exc()
        sys.exit(1)

def cmd_predict(args):
    name = args.ipo
    print(f"Predicting for IPO: {name}")
    try:
        from model.predict import predict_live_ipo
        db = "data/ipo_data.db" if Path("data/ipo_data.db").exists() else "data/ipo.db"
        result = predict_live_ipo(name, db)
        print(json.dumps(result, indent=2, default=str))
        print(f"\n✓ Prediction for {name}:")
        print(f"  GMP %: {result.get('gmp_pct'):.2%}" if result.get('gmp_pct') is not None else "  GMP %: N/A")
        print(f"  Total sub: {result.get('total_subscription')}")
        print(f"  Allotment prob: {result.get('allotment_probability_retail'):.2%}" if result.get('allotment_probability_retail') is not None else "  Allotment: N/A")
        print(f"  Rule: {result.get('rule_based_recommendation')} ({result.get('rule_based_score')})")
        print(f"  ML: {result.get('ml_recommendation')} ({result.get('ml_confidence')})")
        print(f"  Predicted gain: {result.get('predicted_listing_gain_pct')}%")
        print(f"  Predicted ROI: {result.get('predicted_roi_pct')}%")
        print(f"  Risk: {result.get('risk_level')} Confidence: {result.get('confidence')}")
        print(f"  Final: {result.get('recommendation')} Score {result.get('score')}")
        if result.get('roi_warning'):
            print(f"  ⚠ {result['roi_warning']}")
    except ValueError as ve:
        print(f"✗ predict failed: {ve}")
        sys.exit(1)
    except Exception as e:
        print(f"✗ predict failed: {e}")
        import traceback; traceback.print_exc()
        sys.exit(1)

def cmd_scenario(args):
    name = args.ipo
    amount = args.investment
    print(f"Scenario analysis for {name} with investment ₹{amount}")
    try:
        from model.predict import predict_live_ipo
        from model.investment_calculator import scenario_table
        db = "data/ipo_data.db" if Path("data/ipo_data.db").exists() else "data/ipo.db"
        pred = predict_live_ipo(name, db, investment_amount=amount)
        scenarios = pred.get("scenarios")
        if not scenarios:
            scenarios = scenario_table(pred.get("issue_price"), pred.get("lot_size"), pred.get("predicted_listing_gain_pct"), pred.get("allotment_probability_retail"), amount)
        print(f"\nBase predicted gain: {pred.get('predicted_listing_gain_pct')}%")
        print(f"{'Scenario':<10} {'Gain':<8} {'Price':<10} {'Profit/lot':<12} {'ROI':<6}")
        for s in scenarios:
            print(f"{s['scenario']:<10} {s['listing_gain_pct']:<8} {s['listing_price']:<10} {s['profit_per_lot']:<12} {s['roi_pct']:<6}")
        inv = pred.get("investment")
        if inv:
            print("\nInvestment details:")
            print(json.dumps(inv, indent=2, default=str))
        print("✓ scenario completed")
    except Exception as e:
        print(f"✗ scenario failed: {e}")
        import traceback; traceback.print_exc()
        sys.exit(1)

def cmd_dashboard(args):
    print("Starting Streamlit dashboard at http://localhost:8501 ...")
    # Ensure streamlit doesn't prompt for email
    import os
    os.environ.setdefault("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")
    # Try multiple ways to launch streamlit for Windows/Linux compatibility
    # Use headless to avoid email prompt on first run
    base_args = ["run", "dashboard/app.py", "--server.headless", "true", "--server.port", "8501"]
    candidates = [
        [sys.executable, "-m", "streamlit"] + base_args,
        ["streamlit"] + base_args,
        ["python", "-m", "streamlit"] + base_args,
        ["python3", "-m", "streamlit"] + base_args,
        ["py", "-m", "streamlit"] + base_args,
    ]
    last_err = None
    for cmd in candidates:
        try:
            print(f"Trying: {' '.join(cmd)}")
            subprocess.run(cmd, check=True)
            return
        except FileNotFoundError as e:
            last_err = e
            continue
        except subprocess.CalledProcessError as e:
            # 255 often means email prompt or already running; try next candidate
            print(f"✗ dashboard failed with {' '.join(cmd)}: {e}")
            last_err = e
            continue
        except KeyboardInterrupt:
            print("Dashboard stopped")
            return
    print("✗ streamlit not found. Install with:")
    print("  pip install -r requirements.txt")
    print("Or try one of these manually (Windows PowerShell):")
    print("  python -m streamlit run dashboard/app.py --server.headless true")
    print("  python3 -m streamlit run dashboard/app.py --server.headless true")
    print("  py -m streamlit run dashboard/app.py --server.headless true")
    print("On Windows, 'streamlit' alone may not be in PATH. Use 'python -m streamlit' and ensure venv is activated:")
    print("  .\\.venv\\Scripts\\Activate.ps1  # Windows PowerShell")
    print("  source .venv/bin/activate  # Linux/Mac")
    print("If you see 'No module named streamlit', run: pip install -r requirements.txt")
    if last_err:
        print(f"Last error: {last_err}")
    sys.exit(1)

def main():
    parser = argparse.ArgumentParser(prog="ipo_advisor", description="IPO Advisor CLI - Runnable IPO Decision Support System")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init-db", help="Initialize DB from data/schema.sql")
    p_init.set_defaults(func=cmd_init_db)

    p_hist = sub.add_parser("scrape-historical", help="Scrape historical IPOs")
    p_hist.add_argument("--limit", type=int, default=50, help="Number of historical IPOs to scrape")
    p_hist.set_defaults(func=cmd_scrape_historical)

    p_train = sub.add_parser("train", help="Train classification model")
    p_train.set_defaults(func=cmd_train)

    p_train_roi = sub.add_parser("train-roi", help="Train ROI regression model")
    p_train_roi.set_defaults(func=cmd_train_roi)

    p_valid = sub.add_parser("validate-data", help="Validate DB data quality")
    p_valid.set_defaults(func=cmd_validate)

    p_bt = sub.add_parser("backtest", help="Run historical backtest")
    p_bt.set_defaults(func=cmd_backtest)

    p_live = sub.add_parser("scrape-live", help="Scrape live IPOs")
    p_live.set_defaults(func=cmd_scrape_live)

    p_live_list = sub.add_parser("live-ipos", help="Display all currently live IPOs")
    p_live_list.set_defaults(func=cmd_live_ipos)

    p_analyze = sub.add_parser("analyze-live", help="Interactive live IPO analysis")
    p_analyze.set_defaults(func=cmd_analyze_live)

    p_pred = sub.add_parser("predict", help="Predict for a live IPO")
    p_pred.add_argument("--ipo", required=True, help="IPO name as in live_ipo_snapshots")
    p_pred.set_defaults(func=cmd_predict)

    p_scen = sub.add_parser("scenario", help="Scenario analysis")
    p_scen.add_argument("--ipo", required=True, help="IPO name")
    p_scen.add_argument("--investment", type=float, default=50000, help="Investment amount")
    p_scen.set_defaults(func=cmd_scenario)

    p_dash = sub.add_parser("dashboard", help="Run Streamlit dashboard")
    p_dash.set_defaults(func=cmd_dashboard)

    args = parser.parse_args()
    args.func(args)

if __name__ == "__main__":
    main()
