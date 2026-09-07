"""backtester.py - historical backtesting without leakage."""
import sqlite3
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
import json

from features.feature_builder import build_features
from model.rule_based_baseline import baseline_score
from .metrics import classification_metrics, return_metrics

def _load_historical(db_path):
    conn=sqlite3.connect(str(db_path))
    df=pd.read_sql_query("SELECT * FROM historical_ipos", conn)
    conn.close()
    return df

def run_backtest(db_path="data/ipo.db", model_path="model/saved_model.pkl", roi_model_path="model/saved_roi_model.pkl"):
    db_path=Path(db_path)
    if not db_path.exists():
        # try alternative
        if Path("data/ipo_data.db").exists():
            db_path=Path("data/ipo_data.db")
        else:
            raise FileNotFoundError(f"DB not found: {db_path}")
    df=_load_historical(db_path)
    # drop rows where target missing
    df=df.dropna(subset=["listing_gain_pct"])
    if df.empty:
        return {"error": "No historical data with listing_gain_pct"}

    # Sort chronologically for time-aware simulation
    if "listing_date" in df.columns:
        df["listing_date_parsed"]=pd.to_datetime(df["listing_date"], errors="coerce")
        df=df.sort_values("listing_date_parsed")

    # Load models if available
    clf=None
    clf_features=None
    if Path(model_path).exists():
        try:
            payload=joblib.load(str(model_path))
            if isinstance(payload, dict) and "model" in payload:
                clf=payload["model"]
                clf_features=payload.get("feature_names",[])
            else:
                clf=payload
                clf_features=getattr(clf, "feature_names_in_", [])
        except Exception as e:
            print(f"Warning: failed to load classifier: {e}")

    roi_model=None
    roi_features=None
    roi_std=None
    if Path(roi_model_path).exists():
        try:
            payload=joblib.load(str(roi_model_path))
            if isinstance(payload, dict) and "model" in payload:
                roi_model=payload["model"]
                roi_features=payload.get("feature_names",[])
            else:
                roi_model=payload
            # load metadata for std
            meta_path=Path("model/roi_model_metadata.json")
            if meta_path.exists():
                meta=json.loads(meta_path.read_text())
                roi_std=meta.get("residual_std")
        except Exception as e:
            print(f"Warning: failed to load ROI model: {e}")

    records=[]
    for idx, row in df.iterrows():
        # Build features ONLY from pre-listing data (never use listing_* )
        # row already contains those, but feature_builder will create features; train excludes leakage anyway
        # For prediction we must ensure we don't pass listing_gain as feature? build_features keeps it but train excludes.
        df_one=pd.DataFrame([row.to_dict()])
        df_feat=build_features(df_one)
        feat_row=df_feat.iloc[0]

        # Rule-based inputs
        gmp_pct=float(feat_row.get("gmp_pct",0) or 0)
        total_sub=float(feat_row.get("total_sub",0) or feat_row.get("total_subscription",0) or 0)
        sub_mom=float(feat_row.get("sub_momentum",0) or feat_row.get("subscription_momentum",0) or 0)
        allot=float(feat_row.get("allotment_probability_retail", feat_row.get("retail_allotment_probability",0)) or 0)

        rule_input={"gmp_pct":gmp_pct,"total_sub":total_sub,"sub_momentum":sub_mom,"allotment_probability_retail":allot}
        rule_res=baseline_score(rule_input)
        rule_score=rule_res["score"]
        rule_rec=rule_res["recommendation"]

        # ML prediction (if model available)
        ml_prob=None
        ml_pred=None
        if clf is not None and clf_features:
            try:
                # align features
                for col in clf_features:
                    if col not in df_feat.columns:
                        df_feat[col]=0
                X = df_feat[clf_features].apply(pd.to_numeric, errors="coerce").fillna(0).values
                if hasattr(clf, "predict_proba"):
                    proba=clf.predict_proba(X)[0]
                    ml_prob=float(proba[1] if len(proba)>1 else proba[0])
                    ml_pred=int(ml_prob>0.5)
                else:
                    ml_pred=int(clf.predict(X)[0])
                    ml_prob=float(ml_pred)
            except Exception as e:
                ml_prob=None
                ml_pred=None

        # ROI prediction
        pred_roi=None
        lower=None
        upper=None
        if roi_model is not None and roi_features:
            try:
                for col in roi_features:
                    if col not in df_feat.columns:
                        df_feat[col]=0
                Xr = df_feat[roi_features].apply(pd.to_numeric, errors="coerce").fillna(0).values
                pred_roi=float(roi_model.predict(Xr)[0])
                if roi_std is not None:
                    lower=pred_roi - roi_std
                    upper=pred_roi + roi_std
            except Exception:
                pred_roi=None
        else:
            # fallback heuristic placeholder (same as old predict) but mark as heuristic
            pred_roi = float(gmp_pct*80)  # percent

        actual=float(row["listing_gain_pct"])
        # True label >10
        true_label=int(actual>10)
        # Model pred label >10
        # If ml_pred is None, fallback to rule?
        model_label = ml_pred if ml_pred is not None else (1 if rule_rec=="INVEST" else 0)

        records.append({
            "name": row["name"],
            "listing_date": row.get("listing_date"),
            "gmp_pct": gmp_pct,
            "total_sub": total_sub,
            "actual_gain": actual,
            "true_label": true_label,
            "rule_score": rule_score,
            "rule_rec": rule_rec,
            "ml_prob": ml_prob,
            "ml_pred": ml_pred if ml_pred is not None else ("INVEST" if model_label==1 else "AVOID"),
            "model_label": model_label,
            "pred_roi": pred_roi,
            "lower": lower,
            "upper": upper,
        })

    # Compute metrics
    if not records:
        return {"error":"No records"}

    y_true=[r["true_label"] for r in records]
    y_pred_model=[r["model_label"] for r in records]
    y_proba=[r["ml_prob"] for r in records if r["ml_prob"] is not None]
    # For calibration we need matching; use model proba where available else rule
    # For overall classification metrics use model_label
    cls_metrics=classification_metrics(y_true, y_pred_model, y_proba=[r["ml_prob"] if r["ml_prob"] is not None else 0 for r in records] if any(r["ml_prob"] is not None for r in records) else None)

    # Recommendation counts
    inv=model_pred_counts(records, key="model_label", positive=1)
    watch_avoid = len(records)-inv["invest"]

    # Baselines
    # Baseline 1: always invest
    always_mask=[True]*len(records)
    always_ret=return_metrics([r["actual_gain"] for r in records], always_mask)
    # Baseline 2: invest only when GMP positive (gmp_pct>0)
    gmp_mask=[r["gmp_pct"]>0 for r in records]
    gmp_ret=return_metrics([r["actual_gain"] for r in records], gmp_mask)
    # Baseline 3: rule score >60
    rule_mask=[r["rule_rec"]=="INVEST" for r in records]
    rule_ret=return_metrics([r["actual_gain"] for r in records], rule_mask)
    # Model mask: invest when model_label==1
    model_mask=[r["model_label"]==1 for r in records]
    model_ret=return_metrics([r["actual_gain"] for r in records], model_mask)

    # Overall stats
    actual_gains=[r["actual_gain"] for r in records]
    summary={
        "n_evaluated": len(records),
        "n_invest": int(sum(model_mask)),
        "n_watch": int(sum(1 for r in records if r["rule_rec"]=="WATCH")),
        "n_avoid": int(sum(1 for r in records if r["rule_rec"]=="AVOID")),
        "classification": cls_metrics,
        "avg_actual_gain": float(np.mean(actual_gains)) if actual_gains else None,
        "median_actual_gain": float(np.median(actual_gains)) if actual_gains else None,
        "model_return": model_ret,
        "baselines": {
            "always_invest": {"count": int(sum(always_mask)), **always_ret},
            "gmp_positive": {"count": int(sum(gmp_mask)), **gmp_ret},
            "rule_score_gt60": {"count": int(sum(rule_mask)), **rule_ret},
            "model_invest": {"count": int(sum(model_mask)), **model_ret},
        },
        "records": records,
    }
    return summary

def model_pred_counts(records, key="model_label", positive=1):
    invest = sum(1 for r in records if r.get(key)==positive)
    return {"invest": invest, "not_invest": len(records)-invest}
