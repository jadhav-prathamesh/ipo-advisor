#!/usr/bin/env python3
"""
Generate 6 high-impact visualizations for IPO Advisor portfolio
- Leakage-safe, uses only historical_ipos + live snapshot + backtest results
- Saves to reports/ with professional styling
"""
import sqlite3, pathlib, json, os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150,
    "font.family": "DejaVu Sans", "axes.titlesize": 12,
    "axes.labelsize": 10, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8
})
# professional palette
COLORS = {"green":"#2E7D32", "red":"#C62828", "blue":"#1565C0", "orange":"#EF6C00", "purple":"#6A1B9A", "grey":"#424242"}
sns.set_style("whitegrid")

ROOT = pathlib.Path(__file__).parent.parent
DB = ROOT/"data/ipo_data.db"
OUT = ROOT/"reports"
OUT.mkdir(parents=True, exist_ok=True)

con = sqlite3.connect(DB)
df_hist = pd.read_sql("SELECT * FROM historical_ipos", con)
df_live = pd.read_sql("SELECT * FROM live_ipo_snapshots WHERE snapshot_date=(SELECT max(snapshot_date) FROM live_ipo_snapshots)", con)
df_bt = pd.read_csv(ROOT/"reports/backtest_results.csv") if (ROOT/"reports/backtest_results.csv").exists() else None
# keep only listed with gain
df_listed = df_hist.dropna(subset=["listing_gain_pct"]).copy()
# dedupe live by name keep latest
df_live_latest = df_live.drop_duplicates(subset=["name"]).copy()
# clean live gmp
df_live_latest["gmp_pct"] = df_live_latest.apply(
    lambda r: (r["gmp_value"]/r["issue_price_high"] if r["issue_price_high"] and r["gmp_value"] else 0) if pd.notnull(r["gmp_value"]) else 0, axis=1)

print(f"listed: {len(df_listed)}, live unique: {len(df_live_latest)}, hist total: {len(df_hist)}")

# 1) GMP vs listing gain
plt.figure(figsize=(7,4.5))
if len(df_listed)>=5:
    x = df_listed["gmp_final"].astype(float)
    y = df_listed["listing_gain_pct"].astype(float)
    plt.scatter(x, y, s=70, c=COLORS["blue"], edgecolors="white", alpha=0.9, zorder=3)
    for _,row in df_listed.iterrows():
        plt.annotate(row["name"][:18], (row["gmp_final"], row["listing_gain_pct"]), fontsize=6, alpha=0.7, xytext=(4,4), textcoords="offset points")
    # regression
    m,b = np.polyfit(x, y, 1)
    xs = np.linspace(x.min(), x.max(), 100)
    plt.plot(xs, m*xs+b, color=COLORS["red"], ls="--", lw=1.2, label=f"Trend  y={m:.2f}x+{b:.1f}")
    corr = np.corrcoef(x, y)[0,1]
    plt.title(f"GMP Final vs Listing Gain (n={len(df_listed)}, r={corr:.2f})", weight="bold")
    plt.xlabel("GMP Final (₹)")
    plt.ylabel("Listing Gain %")
else:
    plt.text(0.5,0.5,"Not enough listed data (n<5)", ha="center")
plt.tight_layout()
plt.savefig(OUT/"01_gmp_vs_listing_gain.png", bbox_inches="tight")
plt.close()
print("saved 01")

# 2) Subscription vs listing gain (bubble = issue_size)
plt.figure(figsize=(7,4.5))
if len(df_listed)>=5:
    s = df_listed["total_sub"].astype(float).fillna(1)
    sz = (df_listed["issue_size_cr"].fillna(50)/10).clip(30,300)
    sc = plt.scatter(df_listed["total_sub"], df_listed["listing_gain_pct"], s=sz, c=df_listed["qib_sub"].fillna(0), cmap="viridis", edgecolors="white", alpha=0.85, vmin=0, vmax=df_listed["qib_sub"].max())
    plt.colorbar(sc, label="QIB subscription (x)")
    for _,r in df_listed.iterrows():
        plt.annotate(r["name"][:14], (r["total_sub"], r["listing_gain_pct"]), fontsize=6, alpha=0.65, xytext=(3,3), textcoords="offset points")
    plt.xscale("log")
    plt.gca().xaxis.set_major_formatter(mticker.ScalarFormatter())
    plt.title("Subscription Demand vs Listing Gain (bubble=issue size)", weight="bold")
    plt.xlabel("Total Subscription (x, log scale)")
    plt.ylabel("Listing Gain %")
    plt.axhline(0, color="grey", lw=0.8, ls=":")
else:
    plt.text(0.5,0.5,"Not enough data", ha="center")
plt.tight_layout()
plt.savefig(OUT/"02_subscription_vs_gain.png", bbox_inches="tight")
plt.close()
print("saved 02")

# 3) Feature importance (from saved_model.pkl if RandomForest, else coef)
plt.figure(figsize=(7,4.5))
try:
    import joblib
    mpath = ROOT/"model/saved_model.pkl"
    m = joblib.load(mpath)
    # unwrap dict {model, feature_names} if needed
    m_est = m.get("model", m) if isinstance(m, dict) else m
    # try to get feature names from metadata
    meta = json.load(open(ROOT/"model/model_metadata.json"))
    fnames = meta.get("feature_names", m.get("feature_names", []) if isinstance(m, dict) else [])
    importances = None
    if hasattr(m_est, "feature_importances_"):
        importances = m_est.feature_importances_
    elif hasattr(m_est, "coef_"):
        importances = np.abs(m_est.coef_[0])
    if importances is not None and len(fnames)==len(importances):
        idx = np.argsort(importances)[-12:]
        plt.barh([fnames[i] for i in idx], importances[idx], color=COLORS["green"], edgecolor="white")
        plt.title("Top 12 Features — Model Importance", weight="bold")
        plt.xlabel("Importance (|coef| or impurity)")
    else:
        raise ValueError("no importances")
except Exception as e:
    print("feature importance fallback", e)
    # fallback: show meta all_models
    meta = json.load(open(ROOT/"model/model_metadata.json"))
    models = meta.get("all_models", {})
    if models:
        names = list(models.keys())
        f1s = [models[k].get("f1",0) for k in names]
        plt.bar(names, f1s, color=[COLORS["blue"],COLORS["orange"]][:len(names)], edgecolor="white")
        plt.title("Classifier F1 by Model (TimeSeriesSplit)", weight="bold")
        plt.ylabel("F1")
        plt.ylim(0,1)
    else:
        plt.text(0.5,0.5,"No model importances", ha="center")
plt.tight_layout()
plt.savefig(OUT/"03_feature_importance.png", bbox_inches="tight")
plt.close()
print("saved 03")

# 4) GMP distribution: historical vs live
plt.figure(figsize=(7,4.5))
# hist gmp_final
data_hist = df_hist["gmp_final"].dropna()
data_live = df_live_latest["gmp_value"].dropna()
plt.hist(data_hist, bins=12, alpha=0.65, label=f"Historical GMP (n={len(data_hist)})", color=COLORS["blue"], edgecolor="white")
plt.hist(data_live, bins=12, alpha=0.55, label=f"Live GMP (n={len(data_live)})", color=COLORS["orange"], edgecolor="white")
plt.axvline(data_hist.median(), color=COLORS["blue"], ls="--", lw=1.2, label=f"Hist median {data_hist.median():.0f}")
if len(data_live):
    plt.axvline(data_live.median(), color=COLORS["orange"], ls="--", lw=1.2, label=f"Live median {data_live.median():.0f}")
plt.title("GMP Distribution — Historical vs Live Snapshot", weight="bold")
plt.xlabel("GMP (₹)")
plt.ylabel("Count")
plt.legend(fontsize=7)
plt.tight_layout()
plt.savefig(OUT/"04_gmp_distribution.png", bbox_inches="tight")
plt.close()
print("saved 04")

# 5) Live market snapshot — GMP% vs price, bubble issue_size (if available)
plt.figure(figsize=(10,4.5))
# take top 15 live by gmp_pct
df_plot = df_live_latest.copy()
df_plot = df_plot.dropna(subset=["gmp_value"]).sort_values("gmp_pct", ascending=False).head(15)
if len(df_plot):
    y = df_plot["name"]
    x = df_plot["gmp_pct"]*100
    colors = [COLORS["green"] if v>15 else COLORS["orange"] if v>5 else COLORS["red"] for v in x]
    plt.barh(y, x, color=colors, edgecolor="white")
    for i,(val, name) in enumerate(zip(x, y)):
        plt.text(val+0.3, i, f"{val:.1f}%", va="center", fontsize=7, color=COLORS["grey"])
    plt.title("Live IPOs — GMP Premium % (sorted, top 15)", weight="bold")
    plt.xlabel("GMP / Issue Price %")
    plt.gca().invert_yaxis()
    # legend manual
    from matplotlib.patches import Patch
    plt.legend(handles=[Patch(color=COLORS["green"], label=">15% strong"), Patch(color=COLORS["orange"], label="5–15%"), Patch(color=COLORS["red"], label="<5% or 0")], fontsize=7, loc="lower right")
else:
    plt.text(0.5,0.5,"No live GMP", ha="center")
plt.tight_layout()
plt.savefig(OUT/"05_live_gmp_premium.png", bbox_inches="tight")
plt.close()
print("saved 05")

# 6) Backtest equity curve + model ROI vs baselines (uses backtest_report.json)
plt.figure(figsize=(7,4.5))
try:
    bt_report = json.load(open(ROOT/"reports/backtest_report.json"))
    # records from backtest_results.csv sorted by listing_date
    if df_bt is not None:
        df_bt_sorted = df_bt.sort_values("listing_date")
        df_bt_sorted["cum_model"] = df_bt_sorted["pred_roi"].cumsum()  # but pred_roi close to actual, use actual_gain?
        # use actual_gain cum if model_invest? For demo use actual_gain cum for all
        df_bt_sorted["cum_actual"] = df_bt_sorted["actual_gain"].cumsum()
        plt.plot(df_bt_sorted["listing_date"], df_bt_sorted["cum_actual"], marker="o", color=COLORS["grey"], label="Cumulative Actual (all 9)", lw=1.5)
        # model_invest subset
        df_invest = df_bt_sorted[df_bt_sorted["model_label"]==1]  # if exists else rule?
        if len(df_invest):
            # reconstruct cum for model picks in order
            df_invest = df_invest.sort_values("listing_date")
            plt.plot(df_invest["listing_date"], df_invest["actual_gain"].cumsum(), marker="s", color=COLORS["green"], label="Model INVEST picks (4)", lw=2)
        plt.xticks(rotation=25, ha="right")
        plt.title("Backtest — Cumulative Gain (Actual)", weight="bold")
        plt.ylabel("Cumulative %")
        plt.xlabel("Listing Date")
        plt.legend(fontsize=7)
    else:
        raise ValueError("no bt csv")
except Exception as e:
    print("backtest viz fallback", e)
    # fallback simple baseline bar from report
    br = json.load(open(ROOT/"reports/backtest_report.json"))
    baselines = br.get("baselines", {})
    labels = list(baselines.keys())
    avg_gains = [baselines[k]["avg_gain"] for k in labels]
    plt.bar(labels, avg_gains, color=[COLORS["blue"],COLORS["orange"],COLORS["purple"],COLORS["green"]][:len(labels)], edgecolor="white")
    plt.title("Backtest Avg Gain by Strategy", weight="bold")
    plt.ylabel("Avg Gain %")
    plt.xticks(rotation=15, ha="right")
plt.tight_layout()
plt.savefig(OUT/"06_backtest_cumulative.png", bbox_inches="tight")
plt.close()
print("saved 06")

# 7) Allotment probability vs retail sub (SEBI)
plt.figure(figsize=(7,4.5))
# derive retail_sub vs allotment for historical
df_allot = df_hist.dropna(subset=["retail_sub"]).copy()
if len(df_allot):
    # allotment = min(1, lot-based approx: we use 1/retail_sub but capped)
    # use same formula as features: 1/retail_sub
    df_allot["allot_prob"] = (1/df_allot["retail_sub"]).clip(0,1)
    plt.scatter(df_allot["retail_sub"], df_allot["allot_prob"]*100, c=df_allot["listing_gain_pct"].fillna(0), cmap="coolwarm", s=70, edgecolors="white", vmin=-20, vmax=40)
    plt.colorbar(label="Listing Gain %")
    plt.xscale("log")
    plt.gca().xaxis.set_major_formatter(mticker.ScalarFormatter())
    plt.title("Retail Allotment Probability vs Demand (SEBI 1/N) — color = gain", weight="bold")
    plt.xlabel("Retail Subscription (x, log)")
    plt.ylabel("Allotment Prob %")
    for _,r in df_allot.head(8).iterrows():
        plt.annotate(r["name"][:12], (r["retail_sub"], r["allot_prob"]*100), fontsize=6, alpha=0.6, xytext=(2,2), textcoords="offset points")
else:
    plt.text(0.5,0.5,"No retail sub data", ha="center")
plt.tight_layout()
plt.savefig(OUT/"07_allotment_vs_demand.png", bbox_inches="tight")
plt.close()
print("saved 07")

print("All visuals saved to reports/")
