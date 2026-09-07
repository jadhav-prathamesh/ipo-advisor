"""
roi_model.py - Real regression for listing_gain_pct
Uses RandomForest, GradientBoosting, XGBoost regressors.
"""
import sqlite3
from pathlib import Path
import json
import pandas as pd
import numpy as np
import joblib
from datetime import datetime

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit, cross_validate
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, make_scorer

try:
    from xgboost import XGBRegressor
except ImportError:
    XGBRegressor = None

try:
    from features.feature_builder import build_features
except ImportError:
    from feature_builder import build_features

LEAKAGE = {"listing_open_price","listing_close_price","listing_gain_pct"}

def _find_db():
    for p in [Path("data/ipo_data.db"), Path("data/ipo.db"), Path("data/historical.db")]:
        if p.exists():
            return p
    for f in Path("data").glob("*.db"):
        return f
    for f in Path(".").glob("*.db"):
        return f
    return None

def _load():
    db=_find_db()
    if db is None or not db.exists():
        print("Warning: No DB found for ROI training")
        return pd.DataFrame()
    try:
        conn=sqlite3.connect(str(db))
        cur=conn.cursor()
        cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='historical_ipos'")
        if cur.fetchone() is None:
            conn.close()
            return pd.DataFrame()
        df=pd.read_sql_query("SELECT * FROM historical_ipos", conn)
        conn.close()
        print(f"Loaded {len(df)} rows from {db} for ROI")
        return df
    except Exception as e:
        print(f"Failed to load: {e}")
        return pd.DataFrame()

def main():
    df_raw=_load()
    if df_raw.empty:
        print("Only 0 historical IPOs available for ROI — insufficient data for reliable ROI prediction.")
        return
    before=len(df_raw)
    df=df_raw.dropna(subset=["listing_gain_pct"])
    after=len(df)
    if before!=after:
        print(f"Dropped {before-after} rows where listing_gain_pct is null")
    if df.empty:
        print("No labeled rows for ROI. Skipping.")
        return
    n=len(df)
    if n < 20:
        print(f"Only {n} historical IPOs available for ROI — insufficient historical data for reliable ROI prediction. Model will be trained but treat predictions with caution (need >=20).")
    elif n < 30:
        print(f"Only {n} historical IPOs for ROI — limited data. Treat ROI predictions as low confidence.")

    if "listing_date" in df.columns:
        try:
            df["listing_date_parsed"]=pd.to_datetime(df["listing_date"], errors="coerce")
            df=df.sort_values("listing_date_parsed")
        except Exception:
            pass
    df_feat=build_features(df)
    # target
    y=df_feat["listing_gain_pct"].values
    exclude={"listing_gain_pct","id","name","sector","open_date","close_date","listing_date","snapshot_date","issue_size_bucket","listing_open_price","listing_close_price","listing_date_parsed","label"}
    # remove leakage
    feature_cols=[c for c in df_feat.columns if c not in exclude and c not in LEAKAGE]
    X_df=df_feat[feature_cols].copy()
    obj_cols=X_df.select_dtypes(include=["object"]).columns.tolist()
    if obj_cols:
        X_df=pd.get_dummies(X_df, columns=obj_cols, dtype=float)
    X_df=X_df.apply(pd.to_numeric, errors="coerce").fillna(0)
    for col in LEAKAGE:
        if col in X_df.columns:
            X_df=X_df.drop(columns=[col])
    X=X_df.values
    feature_names=X_df.columns.tolist()
    if len(feature_names)==0:
        print("No features for ROI. Skipping.")
        return
    print(f"ROI Training on {len(y)} samples, {len(feature_names)} features")
    # CV
    n_splits=min(5, max(2, len(y)//2))
    n_splits=min(n_splits, len(y)-1)
    n_splits=max(2, n_splits)
    if n_splits>5:
        n_splits=5
    print(f"Using TimeSeriesSplit n_splits={n_splits}")
    cv=TimeSeriesSplit(n_splits=n_splits)
    # scorers: MAE, RMSE, R2 -> for cross_validate we need negative for MAE/RMSE
    scoring={
        "neg_mae": "neg_mean_absolute_error",
        "neg_rmse": "neg_root_mean_squared_error",
        "r2": "r2",
    }
    models=[]
    models.append(("RandomForest", RandomForestRegressor(n_estimators=100, random_state=42)))
    models.append(("GradientBoosting", GradientBoostingRegressor(random_state=42)))
    if XGBRegressor is not None:
        models.append(("XGBoost", XGBRegressor(verbosity=0, eval_metric="rmse")))
    else:
        print("XGBoost regressor not available, skipping")

    best=None
    best_score=float("inf")  # lower MAE is better
    best_name=None
    best_metrics=None
    all_res={}
    for name, model in models:
        try:
            cv_res=cross_validate(model, X, y, cv=cv, scoring=scoring, return_train_score=False, error_score=np.nan)
            mae=-np.nanmean(cv_res["test_neg_mae"])
            rmse=-np.nanmean(cv_res["test_neg_rmse"])
            r2=np.nanmean(cv_res["test_r2"])
            print(f"{name} - MAE: {mae:.3f}, RMSE: {rmse:.3f}, R²: {r2:.3f} (CV n_splits={n_splits})")
            model.fit(X,y)
            # feature importances if available
            imp=getattr(model, "feature_importances_", None)
            if imp is not None:
                idx=np.argsort(imp)[::-1]
                print(f"{name} importances top 5:")
                for i in idx[:5]:
                    print(f"  {feature_names[i]}: {imp[i]:.4f}")
            metrics={"mae":float(mae),"rmse":float(rmse),"r2":float(r2) if not np.isnan(r2) else None}
            all_res[name]=(mae, model, metrics)
            if mae < best_score:
                best_score=mae
                best=model
                best_name=name
                best_metrics=metrics
        except Exception as e:
            print(f"{name} CV failed: {e}")
            try:
                model.fit(X,y)
                preds=model.predict(X)
                mae=mean_absolute_error(y,preds); rmse=np.sqrt(mean_squared_error(y,preds)); r2=r2_score(y,preds)
                print(f"{name} (fallback) - MAE: {mae:.3f}, RMSE: {rmse:.3f}, R²: {r2:.3f}")
                metrics={"mae":float(mae),"rmse":float(rmse),"r2":float(r2)}
                all_res[name]=(mae, model, metrics)
                if mae < best_score:
                    best_score=mae
                    best=model
                    best_name=name
                    best_metrics=metrics
            except Exception as e2:
                print(f"{name} fallback also failed: {e2}")
    if best is not None:
        out=Path("model/saved_roi_model.pkl")
        out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model":best,"feature_names":feature_names}, str(out))
        # Estimate uncertainty: residual std on full fit
        try:
            preds=best.predict(X)
            residuals=np.abs(y-preds)
            std=np.std(residuals)
            # 1 sigma ~68% interval
            meta={
                "training_date":datetime.now().isoformat(),
                "n_rows":int(len(y)),
                "feature_names":feature_names,
                "target":"listing_gain_pct",
                "validation":f"TimeSeriesSplit n_splits={n_splits}",
                "model_type":best_name,
                "metrics":best_metrics,
                "all_models":{k: v[2] for k,v in all_res.items()},
                "residual_std":float(std),
                "note": "predicted_roi interval = prediction +/- residual_std (approx 68% confidence). If n<20, interval is unreliable."
            }
        except Exception:
            meta={
                "training_date":datetime.now().isoformat(),
                "n_rows":int(len(y)),
                "feature_names":feature_names,
                "target":"listing_gain_pct",
                "validation":f"TimeSeriesSplit n_splits={n_splits}",
                "model_type":best_name,
                "metrics":best_metrics,
            }
        Path("model/roi_model_metadata.json").write_text(json.dumps(meta, indent=2))
        print(f"Saved best ROI model ({best_name}, MAE {best_score:.3f}) to {out}")
        print(f"Metadata saved to model/roi_model_metadata.json")
        if len(y) < 20:
            print("Insufficient historical data for reliable ROI prediction. Treat ROI intervals with caution.")
    else:
        print("No ROI model was successfully trained.")

if __name__=="__main__":
    main()
