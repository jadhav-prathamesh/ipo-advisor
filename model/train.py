"""
train.py - Classification model for listing_gain > 10%
Compares Logistic Regression, Random Forest, XGBoost with time-aware CV.
No leakage: listing_* columns are excluded from features.
"""
import sqlite3
from pathlib import Path
import json
import pandas as pd
import numpy as np
import joblib
from datetime import datetime

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit, cross_validate
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, make_scorer

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

try:
    from features.feature_builder import build_features
except ImportError:
    from feature_builder import build_features

LEAKAGE_COLS = {"listing_open_price","listing_close_price","listing_gain_pct"}

def _find_db_path():
    candidates = [Path("data/ipo_data.db"), Path("data/ipo.db"), Path("data/historical.db"), Path("data/database.db")]
    for p in candidates:
        if p.exists():
            return p
    data_dir = Path("data")
    if data_dir.exists():
        for f in list(data_dir.glob("*.db"))+list(data_dir.glob("*.sqlite*")):
            return f
    for f in Path(".").glob("*.db"):
        return f
    return None

def _load_historical():
    db_path = _find_db_path()
    if db_path is None or not db_path.exists():
        print("Warning: No sqlite DB found. Proceeding with empty dataset.")
        return pd.DataFrame()
    try:
        conn = sqlite3.connect(str(db_path))
        cur = conn.cursor()
        cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='historical_ipos'")
        if cur.fetchone() is None:
            print(f"Warning: Table historical_ipos not found in {db_path}")
            conn.close()
            return pd.DataFrame()
        df = pd.read_sql_query("SELECT * FROM historical_ipos", conn)
        conn.close()
        print(f"Loaded {len(df)} rows from {db_path} (historical_ipos)")
        return df
    except Exception as e:
        print(f"Warning: Failed to load historical_ipos: {e}")
        return pd.DataFrame()

def main():
    df_raw = _load_historical()
    if df_raw.empty:
        print("Only 0 historical IPOs available — ML model will be unreliable. Trust rule_based_baseline.py until more historical data is scraped.")
        print("No data to train. Skipping model training.")
        return
    before = len(df_raw)
    df_labeled = df_raw.dropna(subset=["listing_gain_pct"])
    after = len(df_labeled)
    if before != after:
        print(f"Dropped {before-after} rows where listing_gain_pct is null (can't label)")
    if df_labeled.empty:
        print("Only 0 historical IPOs available — ML model will be unreliable. Trust rule_based_baseline.py until more historical data is scraped.")
        print("No labeled rows after filtering. Skipping training.")
        return
    n_labeled = len(df_labeled)
    if n_labeled < 30:
        print(f"Only {n_labeled} historical IPOs available — ML model will be unreliable. Trust rule_based_baseline.py until more historical data is scraped.")

    # Sort chronologically if listing_date available for time-aware split
    if "listing_date" in df_labeled.columns:
        try:
            df_labeled["listing_date_parsed"] = pd.to_datetime(df_labeled["listing_date"], errors="coerce")
            df_labeled = df_labeled.sort_values("listing_date_parsed")
        except Exception:
            pass

    df_feat = build_features(df_labeled)
    df_feat["label"] = (df_feat["listing_gain_pct"] > 10).astype(int)

    exclude = {"label","listing_gain_pct","id","name","sector","open_date","close_date","listing_date","snapshot_date","issue_size_bucket","listing_open_price","listing_close_price","listing_date_parsed"}
    feature_cols = [c for c in df_feat.columns if c not in exclude and c not in LEAKAGE_COLS]
    X_df = df_feat[feature_cols].copy()
    obj_cols = X_df.select_dtypes(include=["object"]).columns.tolist()
    if obj_cols:
        X_df = pd.get_dummies(X_df, columns=obj_cols, dtype=float)
    X_df = X_df.apply(pd.to_numeric, errors="coerce").fillna(0)
    # Drop leakage if any slipped
    for col in LEAKAGE_COLS:
        if col in X_df.columns:
            X_df = X_df.drop(columns=[col])
    y = df_feat["label"].values
    X = X_df.values
    feature_names = X_df.columns.tolist()
    if len(feature_names)==0:
        print("No feature columns available. Skipping training.")
        return
    print(f"Training on {len(y)} samples, {len(feature_names)} features")
    print(f"Label distribution: {int((y==1).sum())} positive, {int((y==0).sum())} negative")
    print(f"Features (sample): {feature_names[:8]}")

    unique, counts = np.unique(y, return_counts=True)
    min_class_count = int(counts.min()) if len(counts)>0 else 0
    # Choose CV: time-aware if chronological, else stratified
    use_time = "listing_date_parsed" in df_labeled.columns and df_labeled["listing_date_parsed"].notna().sum() > 5
    if use_time:
        # TimeSeriesSplit with n_splits limited by data size
        n_splits = min(5, len(y)//2)
        n_splits = max(2, min(n_splits, min_class_count if min_class_count>=2 else 2))
        n_splits = min(n_splits, len(y)-1)
        print(f"Using TimeSeriesSplit (chronological) with n_splits={n_splits}")
        cv = TimeSeriesSplit(n_splits=n_splits)
        # For time series, we need to ensure each fold has both classes? Not guaranteed; handle gracefully
    else:
        n_splits = min(5, min_class_count, len(y))
        if n_splits <2:
            n_splits=2
        n_splits = min(n_splits, len(y))
        print(f"Using StratifiedKFold with n_splits={n_splits}")
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    if len(unique)<2:
        print(f"Warning: Only one class present (all {unique[0]}). StratifiedKFold not possible. Training on full data without CV.")
        from sklearn.metrics import accuracy_score as acc, precision_score as prec, recall_score as rec, f1_score as f1, roc_auc_score as auc
        results={}
        for name, model in [("LogisticRegression", LogisticRegression(max_iter=1000)), ("RandomForest", RandomForestClassifier(n_estimators=100, random_state=42)), ("XGBoost", XGBClassifier(use_label_encoder=False, eval_metric="logloss", verbosity=0) if XGBClassifier else None)]:
            if model is None:
                print("XGBoost not installed, skipping")
                continue
            try:
                model.fit(X,y)
                preds=model.predict(X)
                a=acc(y,preds); p=prec(y,preds, zero_division=0); r=rec(y,preds, zero_division=0); f=f1(y,preds, zero_division=0)
                try:
                    roc=auc(y, model.predict_proba(X)[:,1])
                except Exception:
                    roc=float('nan')
                print(f"{name} (full data) - Accuracy: {a:.3f}, Precision: {p:.3f}, Recall: {r:.3f}, F1: {f:.3f}, ROC-AUC: {roc:.3f}")
                if name=="LogisticRegression":
                    coefs=model.coef_[0]
                    print(f"{name} coefficients top 5:")
                    idx=np.argsort(np.abs(coefs))[::-1][:5]
                    for i in idx:
                        print(f"  {feature_names[i]}: {coefs[i]:.4f}")
                else:
                    imp=getattr(model,"feature_importances_",None)
                    if imp is not None:
                        print(f"{name} importances top 5:")
                        idx=np.argsort(imp)[::-1][:5]
                        for i in idx:
                            print(f"  {feature_names[i]}: {imp[i]:.4f}")
                results[name]=(a,model, {"accuracy":a,"precision":p,"recall":r,"f1":f,"roc_auc":roc})
            except Exception as e:
                print(f"{name} training failed: {e}")
        if results:
            best_name=max(results, key=lambda k: results[k][0])
            best_model=results[best_name][1]
            metrics=results[best_name][2]
            out_path=Path("model/saved_model.pkl")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump({"model":best_model,"feature_names":feature_names}, str(out_path))
            meta={"training_date":datetime.now().isoformat(),"n_rows":int(len(y)),"feature_names":feature_names,"target":"listing_gain_pct > 10","validation":"single-class fallback","model_type":best_name,"metrics":metrics}
            Path("model/model_metadata.json").write_text(json.dumps(meta, indent=2))
            print(f"Saved {best_name} to {out_path}")
        return

    # roc_auc needs predict_proba - use response_method for sklearn>=1.4
    try:
        roc_scorer = make_scorer(roc_auc_score, response_method="predict_proba")
    except TypeError:
        # fallback for older sklearn
        roc_scorer = make_scorer(roc_auc_score, needs_proba=True)
    scoring = {
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "f1": make_scorer(f1_score, zero_division=0),
        "roc_auc": roc_scorer,
    }

    models = [
        ("LogisticRegression", LogisticRegression(max_iter=1000)),
        ("RandomForest", RandomForestClassifier(n_estimators=100, random_state=42)),
    ]
    if XGBClassifier is not None:
        models.append(("XGBoost", XGBClassifier(use_label_encoder=False, eval_metric="logloss", verbosity=0)))
    else:
        print("XGBoost not installed, skipping")

    best_model=None
    best_score=-1
    best_name=None
    best_metrics=None
    all_results={}

    for name, model in models:
        try:
            cv_results=cross_validate(model, X, y, cv=cv, scoring=scoring, return_train_score=False, error_score=np.nan)
            acc_mean=np.nanmean(cv_results["test_accuracy"])
            prec_mean=np.nanmean(cv_results["test_precision"])
            rec_mean=np.nanmean(cv_results["test_recall"])
            f1_mean=np.nanmean(cv_results["test_f1"])
            try:
                roc_mean=np.nanmean(cv_results["test_roc_auc"])
            except Exception:
                roc_mean=float('nan')
            print(f"{name} - Accuracy: {acc_mean:.3f}, Precision: {prec_mean:.3f}, Recall: {rec_mean:.3f}, F1: {f1_mean:.3f}, ROC-AUC: {roc_mean:.3f} (CV n_splits={n_splits})")
            model.fit(X,y)
            if name=="LogisticRegression":
                coefs=model.coef_[0]
                print(f"{name} coefficients:")
                idx=np.argsort(np.abs(coefs))[::-1]
                for i in idx[:10]:
                    print(f"  {feature_names[i]}: {coefs[i]:.4f}")
            else:
                imp=getattr(model,"feature_importances_",None)
                if imp is not None:
                    print(f"{name} feature importances:")
                    idx=np.argsort(imp)[::-1]
                    for i in idx[:10]:
                        print(f"  {feature_names[i]}: {imp[i]:.4f}")
            # Choose best by ROC-AUC if available else F1 else accuracy
            score_for_rank = roc_mean if not np.isnan(roc_mean) else f1_mean if not np.isnan(f1_mean) else acc_mean
            metrics = {"accuracy":float(acc_mean),"precision":float(prec_mean),"recall":float(rec_mean),"f1":float(f1_mean),"roc_auc":float(roc_mean) if not np.isnan(roc_mean) else None}
            all_results[name]=(score_for_rank, model, metrics)
            if score_for_rank > best_score:
                best_score=score_for_rank
                best_model=model
                best_name=name
                best_metrics=metrics
        except Exception as e:
            print(f"{name} CV failed: {e}")
            try:
                model.fit(X,y)
                preds=model.predict(X)
                a=accuracy_score(y,preds); p=precision_score(y,preds, zero_division=0); r=recall_score(y,preds, zero_division=0); f=f1_score(y,preds, zero_division=0)
                try:
                    roc=roc_auc_score(y, model.predict_proba(X)[:,1])
                except Exception:
                    roc=float('nan')
                print(f"{name} (fallback) - Accuracy: {a:.3f}, Precision: {p:.3f}, Recall: {r:.3f}, F1: {f:.3f}, ROC-AUC: {roc:.3f}")
                score_for_rank = roc if not np.isnan(roc) else f if not np.isnan(f) else a
                metrics={"accuracy":float(a),"precision":float(p),"recall":float(r),"f1":float(f),"roc_auc":float(roc) if not np.isnan(roc) else None}
                all_results[name]=(score_for_rank, model, metrics)
                if score_for_rank > best_score:
                    best_score=score_for_rank
                    best_model=model
                    best_name=name
                    best_metrics=metrics
            except Exception as e2:
                print(f"{name} fallback also failed: {e2}")

    if best_model is not None:
        out_path=Path("model/saved_model.pkl")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model":best_model,"feature_names":feature_names}, str(out_path))
        meta={
            "training_date":datetime.now().isoformat(),
            "n_rows":int(len(y)),
            "feature_names":feature_names,
            "target":"listing_gain_pct > 10",
            "validation": f"{type(cv).__name__} n_splits={n_splits}",
            "model_type":best_name,
            "metrics":best_metrics,
            "all_models": {k: v[2] for k,v in all_results.items()}
        }
        Path("model/model_metadata.json").write_text(json.dumps(meta, indent=2))
        print(f"Saved best model ({best_name}, score {best_score:.3f}) to {out_path}")
        print(f"Metadata saved to model/model_metadata.json")
    else:
        print("No model was successfully trained. Nothing saved.")

if __name__=="__main__":
    main()
