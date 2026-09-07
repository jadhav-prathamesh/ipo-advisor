"""
feature_builder.py
Builds model-ready features from historical_ipos or live_ipo_snapshots dataframes.
Keeps backward compatibility while adding comprehensive GMP, subscription, IPO and allotment features.
Never uses listing_* as input features during training (handled in train.py).
"""
import pandas as pd
import numpy as np
from datetime import datetime

try:
    from features.allotment_probability import retail_allotment_probability
except ImportError:
    from allotment_probability import retail_allotment_probability

# Columns that are targets / post-listing leakage – never use as features for training
LEAKAGE_COLS = {"listing_open_price", "listing_close_price", "listing_gain_pct"}

def _to_datetime(series):
    return pd.to_datetime(series, errors="coerce")

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    df = df.copy()

    expected_numeric = [
        "issue_price_high","issue_price_low","lot_size","issue_size_cr",
        "qib_sub","nii_sub","retail_sub","total_sub",
        "gmp_value","gmp_final","gmp_day1","gmp_day2","listing_gain_pct",
        "listing_open_price","listing_close_price",
    ]
    expected_categorical = ["sector","name","open_date","close_date","listing_date","snapshot_date"]

    missing_numeric = [c for c in expected_numeric if c not in df.columns]
    missing_categorical = [c for c in expected_categorical if c not in df.columns]
    for col in missing_numeric:
        df[col] = 0
    for col in missing_categorical:
        df[col] = "unknown"

    for col in expected_numeric:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    for col in expected_categorical:
        if col in df.columns:
            df[col] = df[col].fillna("unknown").replace("", "unknown").astype(str).str.strip().replace("", "unknown")

    for col in df.columns:
        if col in expected_numeric or col in expected_categorical:
            continue
        if df[col].dtype.kind in "biufc":
            df[col] = df[col].fillna(0)
        elif df[col].dtype == object:
            df[col] = df[col].fillna("unknown")

    filled = missing_numeric + missing_categorical
    if filled:
        print(f"Warning: Missing columns filled with defaults: {filled}")

    # --- Core GMP handling: unified gmp series for pct ---
    if "gmp_value" in df.columns and "gmp_final" in df.columns:
        gmp_series = df["gmp_value"].where(df["gmp_value"] != 0, df["gmp_final"])
        gmp_for_pct = gmp_series.fillna(0)
    elif "gmp_value" in df.columns:
        gmp_for_pct = df["gmp_value"].fillna(0)
    elif "gmp_final" in df.columns:
        gmp_for_pct = df["gmp_final"].fillna(0)
    else:
        gmp_for_pct = pd.Series([0]*len(df), index=df.index)

    df["gmp_pct"] = np.where(df["issue_price_high"] != 0, gmp_for_pct / df["issue_price_high"], 0.0)
    df["gmp_pct"] = df["gmp_pct"].fillna(0).astype(float)

    # Keep a canonical gmp column for charting (prefer final/value)
    df["gmp"] = gmp_for_pct.astype(float)

    # --- Comprehensive GMP features from triple ---
    # Need gmp_day1, day2, final exist (filled with 0 if missing)
    # Compute: average, min, max, volatility (std), change, change_pct, trend slope, acceleration
    # If no real GMP (all zero) -> all 0, volatility 0
    has_triple = all(c in df.columns for c in ["gmp_day1","gmp_day2","gmp_final"])
    # Ensure columns exist numeric
    for c in ["gmp_day1","gmp_day2","gmp_final"]:
        if c not in df.columns:
            df[c] = 0
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)

    # gmp_average, min, max, volatility
    gmp_matrix = df[["gmp_day1","gmp_day2","gmp_final"]].values.astype(float)
    df["gmp_average"] = np.mean(gmp_matrix, axis=1)
    df["gmp_min"] = np.min(gmp_matrix, axis=1)
    df["gmp_max"] = np.max(gmp_matrix, axis=1)
    # volatility = std, 0 if flat
    df["gmp_volatility"] = np.std(gmp_matrix, axis=1, ddof=0)

    # gmp_change = final - day1 (if day1 is 0 and final non-zero, treat as final)
    df["gmp_change"] = df["gmp_final"] - df["gmp_day1"]
    # For cases where day1 is 0 (no history), use 0 change
    # change_pct = change / (|day1| if day1 !=0 else final or 1) -> avoid div0
    df["gmp_change_pct"] = np.where(
        df["gmp_day1"] != 0,
        df["gmp_change"] / np.abs(df["gmp_day1"]),
        np.where(df["gmp_final"] != 0, 0.0, 0.0)
    )

    # gmp_trend_slope via polyfit on [0,1,2]
    df["gmp_trend_slope"] = 0.0
    def _slope(row):
        vals = [row["gmp_day1"], row["gmp_day2"], row["gmp_final"]]
        y = np.array(vals, dtype=float)
        if np.all(y == 0):
            return 0.0
        try:
            return float(np.polyfit([0,1,2], y, 1)[0])
        except Exception:
            return 0.0
    df["gmp_trend_slope"] = df.apply(_slope, axis=1)

    # gmp_acceleration = second derivative approx: (final -2*day2 + day1)
    df["gmp_acceleration"] = (df["gmp_final"] - 2*df["gmp_day2"] + df["gmp_day1"]).astype(float)
    df["gmp_acceleration"] = df["gmp_acceleration"].fillna(0).astype(float)

    # If we have live history via snapshot_date+gmp_value grouping, override slope/acceleration with time-series version when available
    if "snapshot_date" in df.columns and "gmp_value" in df.columns and "name" in df.columns:
        if df["name"].nunique() < len(df):
            # there is history
            slope_map = {}
            acc_map = {}
            avg_map = {}
            for name, grp in df.groupby("name"):
                if len(grp) < 2:
                    continue
                try:
                    g = grp.sort_values("snapshot_date")
                    y = g["gmp_value"].astype(float).values
                    x = np.arange(len(y), dtype=float)
                    if np.all(y==0):
                        slope_map[name]=0.0
                        acc_map[name]=0.0
                    else:
                        slope = float(np.polyfit(x, y, 1)[0])
                        slope_map[name]=slope
                        # acceleration via second order polyfit if >=3 points
                        if len(y) >=3:
                            acc = float(np.polyfit(x, y, 2)[0]*2)  # second derivative of quadratic
                            acc_map[name]=acc
                        else:
                            acc_map[name]=0.0
                    avg_map[name]=float(np.mean(y))
                except Exception:
                    continue
            for idx, row in df.iterrows():
                name=row["name"]
                if name in slope_map and df.at[idx,"gmp_trend_slope"]==0:
                    df.at[idx,"gmp_trend_slope"]=slope_map[name]
                if name in acc_map:
                    # only override if we have more history than triple
                    if len(df[df["name"]==name])>2:
                        df.at[idx,"gmp_acceleration"]=acc_map[name]

    # --- Subscription features ---
    # Aliases for spec naming
    df["total_subscription"] = df["total_sub"].astype(float)
    df["qib_subscription"] = df["qib_sub"].astype(float)
    df["nii_subscription"] = df["nii_sub"].astype(float)
    df["retail_subscription"] = df["retail_sub"].astype(float)

    # Ratios (avoid div0)
    df["qib_to_total_ratio"] = np.where(df["total_subscription"]!=0, df["qib_subscription"]/df["total_subscription"], 0)
    df["nii_to_total_ratio"] = np.where(df["total_subscription"]!=0, df["nii_subscription"]/df["total_subscription"], 0)
    df["retail_to_total_ratio"] = np.where(df["total_subscription"]!=0, df["retail_subscription"]/df["total_subscription"], 0)
    df["qib_to_retail_ratio"] = np.where(df["retail_subscription"]!=0, df["qib_subscription"]/df["retail_subscription"], 0)
    df["nii_to_retail_ratio"] = np.where(df["retail_subscription"]!=0, df["nii_subscription"]/df["retail_subscription"], 0)

    # subscription_momentum and acceleration via history if available
    df["subscription_momentum"] = 0.0
    df["sub_momentum"] = 0.0  # keep legacy name
    df["subscription_acceleration"] = 0.0

    if "snapshot_date" in df.columns and "total_subscription" in df.columns and "name" in df.columns:
        if df["name"].nunique() < len(df):
            mom_map={}
            acc_map2={}
            for name, grp in df.groupby("name"):
                if len(grp)<2:
                    continue
                try:
                    g=grp.sort_values("snapshot_date")
                    first=float(g["total_subscription"].iloc[0])
                    last=float(g["total_subscription"].iloc[-1])
                    mom = (last-first)/first if first!=0 else 0.0
                    mom_map[name]=mom
                    if len(g)>=3:
                        y=g["total_subscription"].astype(float).values
                        x=np.arange(len(y),dtype=float)
                        # acceleration as change in momentum: second diff
                        # simple: (y[-1]-y[-2]) - (y[1]-y[0])
                        acc = (y[-1]-y[-2]) - (y[1]-y[0])
                        acc_map2[name]=float(acc)
                except Exception:
                    continue
            for idx,row in df.iterrows():
                name=row["name"]
                if name in mom_map:
                    df.at[idx,"subscription_momentum"]=mom_map[name]
                    df.at[idx,"sub_momentum"]=mom_map[name]
                if name in acc_map2:
                    df.at[idx,"subscription_acceleration"]=acc_map2[name]
    # fallback single-row momentum stays 0

    # --- IPO features ---
    df["issue_size"] = df["issue_size_cr"].astype(float)
    # issue_size_bucket already spec but recreate consistently
    def _bucket(x):
        try:
            v=float(x)
        except Exception:
            return "unknown"
        if v < 50:
            return "small"
        elif v <= 500:
            return "mid"
        else:
            return "large"
    df["issue_size_bucket"] = df["issue_size_cr"].apply(_bucket)

    # lot_size already exists numeric
    # price_band_width
    df["price_band_width"] = (df["issue_price_high"] - df["issue_price_low"]).astype(float)
    df["price_band_width"] = df["price_band_width"].fillna(0).clip(lower=0)

    # sector already categorical, will be one-hot later
    # days_to_close, days_to_listing
    df["days_to_close"] = np.nan
    df["days_to_listing"] = np.nan
    try:
        open_dt = _to_datetime(df["open_date"])
        close_dt = _to_datetime(df["close_date"])
        listing_dt = _to_datetime(df["listing_date"])
        df["days_to_close"] = (close_dt - open_dt).dt.days
        df["days_to_listing"] = (listing_dt - close_dt).dt.days
        # fill NaN with 0 or median? Use 0
        df["days_to_close"] = df["days_to_close"].fillna(0).astype(float)
        df["days_to_listing"] = df["days_to_listing"].fillna(0).astype(float)
        # sanity: negative -> 0
        df["days_to_close"] = df["days_to_close"].clip(lower=0)
        df["days_to_listing"] = df["days_to_listing"].clip(lower=0)
    except Exception:
        df["days_to_close"] = 0.0
        df["days_to_listing"] = 0.0

    # --- sector_encoded one-hot ---
    if "sector" not in df.columns:
        df["sector"] = "unknown"
    else:
        df["sector"] = df["sector"].fillna("unknown").replace("", "unknown").astype(str).str.strip().replace("", "unknown")
    dummies = pd.get_dummies(df["sector"], prefix="sector", dtype=float)
    if dummies.empty:
        dummies = pd.DataFrame({"sector_unknown": [0.0]*len(df)}, index=df.index)
    df = pd.concat([df, dummies], axis=1)

    # --- allotment probability ---
    def _prob(v):
        try:
            fv=float(v)
            if np.isnan(fv):
                fv=0
        except Exception:
            fv=0
        try:
            return float(retail_allotment_probability(fv))
        except Exception:
            return 1.0 if fv<=1 else 0.0
    df["retail_allotment_probability"] = df["retail_sub"].apply(_prob).astype(float)
    df["allotment_probability_retail"] = df["retail_allotment_probability"]  # alias for backward compat

    # Also keep subscription_momentum alias already done
    # Ensure all new features are float where appropriate
    for col in ["gmp_pct","gmp_average","gmp_min","gmp_max","gmp_volatility","gmp_change","gmp_change_pct","gmp_trend_slope","gmp_acceleration",
                "total_subscription","qib_subscription","nii_subscription","retail_subscription",
                "qib_to_total_ratio","nii_to_total_ratio","retail_to_total_ratio","qib_to_retail_ratio","nii_to_retail_ratio",
                "subscription_momentum","subscription_acceleration","issue_size","price_band_width","days_to_close","days_to_listing"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(float)

    return df
