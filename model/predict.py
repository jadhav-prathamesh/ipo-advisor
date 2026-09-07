"""
predict.py - Live IPO prediction combining rule-based, ML classification and ROI regression with explainable recommendation.
"""
import sqlite3
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
import json
import re
import html
import unicodedata
from datetime import datetime

try:
    from features.feature_builder import build_features
    from model.rule_based_baseline import baseline_score
except ImportError:
    from feature_builder import build_features
    from rule_based_baseline import baseline_score

def _find_live_db(db_path: str | None = None) -> Path:
    if db_path:
        p = Path(db_path)
        if p.exists():
            return p
        if p.is_dir():
            for cand in [p / "ipo.db", p / "data.db", p / "historical.db", p / "ipo_data.db"]:
                if cand.exists():
                    return cand
        return p
    candidates = [Path("data/ipo_data.db"), Path("data/ipo.db"), Path("data/historical.db"), Path("data/database.db"), Path("data/db.sqlite"), Path("data/test.db"), Path("historical.db")]
    for c in candidates:
        if c.exists():
            return c
    data_dir = Path("data")
    if data_dir.exists():
        for f in list(data_dir.glob("*.db")) + list(data_dir.glob("*.sqlite")):
            return f
    for f in Path(".").glob("*.db"):
        return f
    return Path(db_path or "data/ipo_data.db")

def normalize_ipo_name(name: str) -> str:
    if not name:
        return ""
    s = html.unescape(str(name))
    s = unicodedata.normalize("NFKD", s)
    s = s.lower().strip()
    s = s.replace("&", " and ")
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\blimited\b", "ltd", s)
    s = re.sub(r"\bcompany\b", "co", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def find_live_ipo(ipo_name: str, db_path: str | Path) -> tuple[pd.DataFrame, list[str]]:
    """Robust lookup: exact, normalized, case-insensitive, partial. Returns (df_row, available_names)."""
    db_file = _find_live_db(str(db_path) if db_path else None)
    if not db_file.exists():
        raise ValueError(f"Database not found at {db_file}")
    conn = sqlite3.connect(str(db_file))
    try:
        cur = conn.cursor()
        cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='live_ipo_snapshots'")
        if cur.fetchone() is None:
            raise ValueError(f"Table live_ipo_snapshots not found in {db_file}")
        df_all = pd.read_sql_query("SELECT * FROM live_ipo_snapshots", conn)
        if df_all.empty:
            available = []
            raise ValueError(f"IPO '{ipo_name}' not found in live_ipo_snapshots (db: {db_file})\nNo live IPOs in DB. Run: python main.py scrape-live")
        # Get distinct latest per name (most recent snapshot_date)
        # For lookup we consider distinct names
        latest_idx = df_all.groupby("name")["snapshot_date"].idxmax() if "snapshot_date" in df_all.columns else df_all.groupby("name")["id"].idxmax() if "id" in df_all.columns else df_all.index
        distinct = df_all.loc[latest_idx].copy()
        available = distinct["name"].tolist()

        # 1. Exact match
        exact = distinct[distinct["name"] == ipo_name]
        if not exact.empty:
            return exact.iloc[[0]], available
        # 2. Case-insensitive exact
        ci = distinct[distinct["name"].str.lower() == ipo_name.lower()]
        if not ci.empty:
            return ci.iloc[[0]], available
        # 3. Normalized exact
        norm_input = normalize_ipo_name(ipo_name)
        # Build normalized map
        distinct["_norm"] = distinct["name"].apply(normalize_ipo_name)
        norm_match = distinct[distinct["_norm"] == norm_input]
        if not norm_match.empty:
            if len(norm_match) == 1:
                return norm_match.iloc[[0]].drop(columns=["_norm"]), available
            else:
                # multiple normalized matches
                names = norm_match["name"].tolist()
                raise ValueError(f"Multiple IPOs found for '{ipo_name}':\n" + "\n".join(f"{i+1}. {n}" for i,n in enumerate(names)) + "\nPlease select one.")
        # 4. Safe partial/fuzzy: if input is substring of stored or vice versa (normalized)
        partial = []
        for idx, row in distinct.iterrows():
            norm_stored = row["_norm"]
            if norm_input in norm_stored or norm_stored in norm_input:
                partial.append(row)
        if len(partial) == 1:
            dfp = pd.DataFrame([partial[0]]).drop(columns=["_norm"], errors="ignore")
            return dfp, available
        if len(partial) > 1:
            # Check if exactly one obvious token overlap >2 tokens
            # Score by token overlap
            input_tokens = set(norm_input.split())
            best = []
            best_score = 0
            for r in partial:
                tokens = set(r["_norm"].split())
                overlap = len(input_tokens & tokens)
                if overlap > best_score:
                    best_score = overlap
                    best = [r]
                elif overlap == best_score and overlap>0:
                    best.append(r)
            if len(best) == 1 and best_score >= 2:
                dfp = pd.DataFrame([best[0]]).drop(columns=["_norm"], errors="ignore")
                return dfp, available
            names = [r["name"] for r in partial]
            raise ValueError(f"Multiple IPOs found for '{ipo_name}':\n" + "\n".join(f"{i+1}. {n}" for i,n in enumerate(names)) + "\nPlease select one.")
        # No match
        avail_str = "\n".join(f"{i+1}. {n}" for i,n in enumerate(available[:20]))
        raise ValueError(f"IPO '{ipo_name}' not found in the latest live data.\nRun: python main.py scrape-live\nAvailable IPOs:\n{avail_str}\n")
    finally:
        conn.close()

def _load_roi_prediction(df_feat: pd.DataFrame, gmp_pct: float):
    model_path = Path("model/saved_roi_model.pkl")
    if not model_path.exists():
        alt = Path(__file__).parent / "saved_roi_model.pkl"
        if alt.exists():
            model_path = alt
    if model_path.exists():
        try:
            payload = joblib.load(str(model_path))
            if isinstance(payload, dict) and "model" in payload:
                model = payload["model"]
                feature_names = payload.get("feature_names", [])
            else:
                model = payload
                feature_names = getattr(model, "feature_names_in_", [])
            for col in feature_names:
                if col not in df_feat.columns:
                    df_feat[col] = 0
            X = df_feat[feature_names].apply(pd.to_numeric, errors="coerce").fillna(0).values if feature_names else df_feat.select_dtypes(include=[np.number]).fillna(0).values
            if X.size == 0:
                raise ValueError("No features for ROI")
            pred = float(model.predict(X)[0])
            lower = upper = None
            meta_path = Path("model/roi_model_metadata.json")
            if meta_path.exists():
                try:
                    meta = json.loads(meta_path.read_text())
                    std = meta.get("residual_std")
                    n = meta.get("n_rows", 0)
                    if std is not None and n and n >= 20:
                        lower = pred - std
                        upper = pred + std
                except Exception:
                    pass
            return pred, lower, upper
        except Exception as e:
            print(f"Warning: ROI prediction failed: {e}")
    heuristic = float(gmp_pct * 80)
    return heuristic, None, None

def _ensure_prediction_history(db_path: Path):
    try:
        conn = sqlite3.connect(str(db_path))
        cur = conn.cursor()
        cur.execute("""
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
            )
        """)
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"Warning: failed to ensure prediction_history: {e}")

def predict_live_ipo(ipo_name: str, db_path: str, investment_amount: float | None = None) -> dict:
    if not ipo_name or not isinstance(ipo_name, str):
        raise ValueError("ipo_name must be a non-empty string")
    # Use robust finder
    try:
        df, available = find_live_ipo(ipo_name, db_path)
    except ValueError as ve:
        # Re-raise with available list already formatted
        raise ve
    row = df.iloc[0]
    # Need db_file for history
    db_file = _find_live_db(db_path)
    # Build features
    df_one = pd.DataFrame([row.to_dict()])
    # Remove helper column if present
    if "_norm" in df_one.columns:
        df_one = df_one.drop(columns=["_norm"])
    df_feat = build_features(df_one)
    feat_row = df_feat.iloc[0]

    gmp_pct = float(feat_row.get("gmp_pct", 0) or 0)
    total_sub = float(feat_row.get("total_sub", 0) or feat_row.get("total_subscription", 0) or 0)
    if total_sub == 0:
        try:
            total_sub = float(row.get("total_sub", 0) or 0)
        except Exception:
            pass
    allot_prob = float(feat_row.get("allotment_probability_retail", feat_row.get("retail_allotment_probability", 0)) or 0)
    sub_mom = float(feat_row.get("sub_momentum", feat_row.get("subscription_momentum", 0)) or 0)

    gmp_trend = float(feat_row.get("gmp_trend_slope", 0) or 0)
    gmp_vol = float(feat_row.get("gmp_volatility", 0) or 0)
    qib_sub = float(feat_row.get("qib_sub", feat_row.get("qib_subscription", 0)) or 0)
    nii_sub = float(feat_row.get("nii_sub", feat_row.get("nii_subscription", 0)) or 0)
    retail_sub = float(feat_row.get("retail_sub", feat_row.get("retail_subscription", 0)) or 0)
    issue_price = float(feat_row.get("issue_price_high", row.get("issue_price_high", 0)) or 0)
    lot_size = int(feat_row.get("lot_size", row.get("lot_size", 0)) or 0)

    rule_res = baseline_score({"gmp_pct": gmp_pct, "total_sub": total_sub, "sub_momentum": sub_mom, "allotment_probability_retail": allot_prob})
    rule_rec = rule_res["recommendation"]
    rule_score = float(rule_res["score"])

    ml_recommendation = None
    ml_confidence = None
    ml_prob = None
    model_path = Path("model/saved_model.pkl")
    if not model_path.exists():
        alt = Path(__file__).parent / "saved_model.pkl"
        if alt.exists():
            model_path = alt
    if model_path.exists():
        try:
            payload = joblib.load(str(model_path))
            if isinstance(payload, dict) and "model" in payload:
                model = payload["model"]
                feature_names = payload.get("feature_names", [])
            else:
                model = payload
                feature_names = getattr(model, "feature_names_in_", [])
            if feature_names:
                for col in feature_names:
                    if col not in df_feat.columns:
                        df_feat[col] = 0
                X = df_feat[feature_names].apply(pd.to_numeric, errors="coerce").fillna(0).values
            else:
                exclude = {"label","listing_gain_pct","id","name","sector","open_date","close_date","listing_date","snapshot_date","issue_size_bucket","listing_open_price","listing_close_price"}
                cols = [c for c in df_feat.columns if c not in exclude]
                X = df_feat[cols].select_dtypes(include=[np.number]).fillna(0).values
            if X.size>0 and X.shape[1]>0:
                if hasattr(model, "predict_proba"):
                    proba = model.predict_proba(X)[0]
                    ml_prob = float(proba[1] if len(proba)>1 else proba[0])
                    ml_confidence = ml_prob
                    ml_recommendation = "INVEST" if ml_prob>0.5 else "AVOID"
                else:
                    pred = model.predict(X)[0]
                    ml_confidence = float(pred)
                    ml_prob = ml_confidence
                    ml_recommendation = "INVEST" if pred==1 else "AVOID"
        except Exception as e:
            print(f"Warning: ML prediction failed: {e}")

    predicted_gain, lower_roi, upper_roi = _load_roi_prediction(df_feat, gmp_pct)
    predicted_roi_pct = predicted_gain

    try:
        from model.recommendation_engine import recommend as rec_engine
    except ImportError:
        try:
            from recommendation_engine import recommend as rec_engine
        except ImportError:
            rec_engine = None

    if rec_engine:
        hist_acc = None
        n_train = None
        try:
            meta_path = Path("model/model_metadata.json")
            if meta_path.exists():
                meta = json.loads(meta_path.read_text())
                hist_acc = meta.get("metrics",{}).get("accuracy")
                n_train = meta.get("n_rows")
        except Exception:
            pass
        rec_res = rec_engine(
            gmp_pct=gmp_pct,
            gmp_trend_slope=gmp_trend,
            gmp_volatility=gmp_vol,
            total_sub=total_sub,
            qib_sub=qib_sub,
            nii_sub=nii_sub,
            retail_sub=retail_sub,
            allot_prob=allot_prob,
            predicted_gain=predicted_gain,
            predicted_roi=predicted_roi_pct,
            ml_prob=ml_prob,
            ml_confidence=ml_confidence,
            historical_accuracy=hist_acc,
            n_train_rows=n_train,
        )
        final_rec = rec_res["recommendation"]
        final_score = rec_res["score"]
        final_conf = rec_res["confidence"]
        risk_level = rec_res["risk_level"]
        positives = rec_res["positive_factors"]
        negatives = rec_res["negative_factors"]
        explanation = rec_res["explanation"]
    else:
        final_rec = rule_rec
        final_score = rule_score
        final_conf = ml_confidence if ml_confidence is not None else 0.6
        risk_level = "MEDIUM"
        positives = []
        negatives = []
        explanation = rule_res.get("recommendation", "")

    investment_info = None
    scenario_info = None
    if investment_amount is not None:
        try:
            from model.investment_calculator import calculate_investment, scenario_table
            investment_info = calculate_investment(investment_amount, issue_price, lot_size, predicted_gain, allot_prob)
            scenario_info = scenario_table(issue_price, lot_size, predicted_gain, allot_prob, investment_amount)
        except Exception as e:
            print(f"Investment calculator failed: {e}")

    try:
        _ensure_prediction_history(db_file)
        conn2 = sqlite3.connect(str(db_file))
        cur2 = conn2.cursor()
        gmp_raw = float(feat_row.get("gmp", gmp_pct*issue_price) or 0)
        cur2.execute("""
            INSERT INTO prediction_history (ipo_name, prediction_date, gmp, gmp_pct, total_subscription, allotment_probability, model_score, recommendation, predicted_roi, predicted_gain, ml_confidence)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (str(row["name"]), datetime.now().isoformat(), gmp_raw, gmp_pct, total_sub, allot_prob, final_score, final_rec, predicted_roi_pct, predicted_gain, ml_confidence))
        conn2.commit()
        conn2.close()
    except Exception as e:
        print(f"Warning: failed to save prediction_history: {e}")

    result = {
        "ipo_name": str(row["name"]),
        "gmp_pct": float(gmp_pct),
        "total_subscription": float(total_sub),
        "allotment_probability_retail": float(allot_prob),
        "rule_based_recommendation": str(rule_rec),
        "rule_based_score": float(rule_score),
        "ml_recommendation": ml_recommendation,
        "ml_confidence": float(ml_confidence) if ml_confidence is not None else None,
        "predicted_roi_pct": float(predicted_roi_pct) if predicted_roi_pct is not None else None,
        "predicted_listing_gain_pct": float(predicted_gain) if predicted_gain is not None else None,
        "lower_roi": float(lower_roi) if lower_roi is not None else None,
        "upper_roi": float(upper_roi) if upper_roi is not None else None,
        "recommendation": str(final_rec),
        "score": float(final_score),
        "confidence": float(final_conf),
        "risk_level": str(risk_level),
        "positive_factors": positives,
        "negative_factors": negatives,
        "explanation": explanation,
        "ml_probability": float(ml_prob) if ml_prob is not None else None,
        "issue_price": float(issue_price) if issue_price else None,
        "lot_size": int(lot_size) if lot_size else None,
    }
    if investment_info is not None:
        result["investment"] = investment_info
    if scenario_info is not None:
        result["scenarios"] = scenario_info
    if lower_roi is None and upper_roi is None and Path("model/saved_roi_model.pkl").exists():
        try:
            meta = json.loads(Path("model/roi_model_metadata.json").read_text())
            if meta.get("n_rows",0) <20:
                result["roi_warning"] = "Insufficient historical data for reliable ROI prediction."
        except Exception:
            pass
    elif not Path("model/saved_roi_model.pkl").exists():
        result["roi_warning"] = "Insufficient historical data for reliable ROI prediction. Using GMP heuristic."
    return result
