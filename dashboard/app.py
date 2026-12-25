"""dashboard/app.py - IPO Advisor — User-friendly, inspired by Chittorgarh + InvestorGain"""
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st
import pandas as pd
import sqlite3
import json
from datetime import datetime, date
try:
    import pytz
    IST = pytz.timezone("Asia/Kolkata")
except ImportError:
    try:
        from zoneinfo import ZoneInfo
        IST = ZoneInfo("Asia/Kolkata")
    except Exception:
        IST = None

st.set_page_config(page_title="IPO Advisor — Live", layout="wide", page_icon="📈", initial_sidebar_state="expanded")
DISCLAIMER = "Model output is a data-driven signal and not financial advice. IPO investments involve risk. GMP is an unregulated grey-market indicator and may differ significantly from actual listing performance."

# ---------- Helpers ----------
def get_db_path():
    env_db = os.getenv("IPO_DB_PATH")
    if env_db:
        return Path(env_db)
    for p in [Path("data/ipo_data.db"), Path("data/ipo.db")]:
        if p.exists():
            return p
    return Path("data/ipo_data.db")

def format_date(iso):
    if not iso or str(iso).strip() in ("None","nan","NaT","","N/A"):
        return "N/A"
    try:
        return datetime.strptime(str(iso), "%Y-%m-%d").strftime("%d %b '%y")
    except Exception:
        return str(iso)

def fmt_price(low, high):
    if low and high and low!=high:
        return f"₹{low:.0f} – ₹{high:.0f}"
    if high:
        return f"₹{high:.0f}"
    if low:
        return f"₹{low:.0f}"
    return "N/A"

def status_badge(open_date, close_date):
    if not open_date or not close_date or open_date=="N/A" or close_date=="N/A":
        return "Upcoming", "secondary"
    try:
        o = datetime.strptime(open_date, "%Y-%m-%d").date() if "-" in open_date else None
        c = datetime.strptime(close_date, "%Y-%m-%d").date() if "-" in close_date else None
        today = date.today()
        if c and (c - today).days == 0:
            return "Closing Today", "orange"
        if c and c < today:
            return "Closed", "secondary"
        if o and o > today:
            days = (o - today).days
            return f"Opens in {days}d", "blue"
        if o and c and o <= today <= c:
            left = (c - today).days
            return f"Open • {left}d left", "green"
    except Exception:
        pass
    return "Live", "green"

def load_live_from_db():
    db = get_db_path()
    if not db.exists():
        return []
    try:
        conn = sqlite3.connect(str(db))
        df = pd.read_sql_query("SELECT * FROM live_ipo_snapshots ORDER BY snapshot_date DESC, id DESC", conn)
        conn.close()
        if df.empty:
            return []
        df = df.sort_values("snapshot_date").groupby("name", as_index=False).last()
        return df.to_dict(orient="records")
    except Exception:
        return []

# ---------- CSS ----------
st.markdown("""
<style>
  .kpi-card {background: var(--secondary-background-color); border:1px solid #e5e7eb; border-radius:12px; padding:14px 16px;}
  .rec-invest {background: #ecfdf5; border-left: 6px solid #10b981; padding:16px; border-radius:8px;}
  .rec-watch {background: #fffbeb; border-left: 6px solid #f59e0b; padding:16px; border-radius:8px;}
  .rec-avoid {background: #fef2f2; border-left: 6px solid #ef4444; padding:16px; border-radius:8px;}
  .pill-green{ background:#dcfce7; color:#166534; padding:2px 8px; border-radius:999px; font-size:12px; font-weight:600}
  .pill-orange{ background:#ffedd5; color:#9a3412; padding:2px 8px; border-radius:999px; font-size:12px; font-weight:600}
  .pill-blue{ background:#dbeafe; color:#1e40af; padding:2px 8px; border-radius:999px; font-size:12px; font-weight:600}
  .pill-secondary{ background:#f3f4f6; color:#374151; padding:2px 8px; border-radius:999px; font-size:12px; font-weight:600}
  small {color: #6b7280}
</style>
""", unsafe_allow_html=True)

# ---------- SIDEBAR ----------
with st.sidebar:
    st.image("https://cdn.jsdelivr.net/gh/twitter/twemoji@14.0.2/assets/72x72/1f4c8.png", width=48)
    st.title("IPO Advisor")
    st.caption("Data-driven • Explainable • No hype")
    st.divider()
    # Quick stats will be filled after load
    st.subheader("Quick actions")
    if st.button("🔄 Refresh live data", use_container_width=True, help="Scrape Chittorgarh + GMP now"):
        with st.spinner("Refreshing… (20-30s, cached for 5 min)"):
            try:
                try:
                    st.cache_data.clear()
                except Exception:
                    pass
                from scraper.live_scraper import scrape_open_ipos, save_live_snapshot
                ipos = scrape_open_ipos()
                if ipos:
                    for db in ["data/ipo_data.db","data/ipo.db"]:
                        try: save_live_snapshot(ipos, db)
                        except Exception: pass
                    st.toast(f"Refreshed {len(ipos)} IPOs", icon="✅")
                    st.rerun()
                else:
                    st.warning("No live IPOs found")
            except Exception as e:
                st.error(f"Refresh failed: {e}")
    st.caption("Auto-refresh daily 18:00 IST via scheduler")
    st.divider()
    st.markdown("**How to use**\n1. Pick an IPO below\n2. Adjust investment\n3. Check Score → Why\n4. Compare Bear/Base/Bull")
    st.divider()
    st.caption(DISCLAIMER)
    st.caption("Tip: Search supports `ltd` ⇄ `limited`, `co` ⇄ `company`, case & spaces ignored.")

# ---------- HEADER + KPIs ----------
st.title("IPO ADVISOR")
st.caption("Live market • Explainable prediction • Investment math  •  " + DISCLAIMER)
# Load live - FAST: use DB first, scrape only on demand (cached)
open_ipos = []
load_error = None

@st.cache_data(ttl=300, show_spinner=False)
def _cached_scrape():
    try:
        from scraper.live_scraper import scrape_open_ipos
        return scrape_open_ipos()
    except Exception as e:
        return []

@st.cache_data(ttl=600, show_spinner=False)
def _cached_gmp(name: str):
    try:
        from scraper.live_scraper import get_ipo_gmp_trend
        return get_ipo_gmp_trend(name)
    except Exception:
        return []

# Prefer DB for instant load; only auto-scrape on startup when opted in via IPO_AUTO_SCRAPE=1.
open_ipos = load_live_from_db()
auto_scrape = os.getenv("IPO_AUTO_SCRAPE", "0").strip().lower() in ("1", "true", "yes")
if not open_ipos and auto_scrape:
    with st.spinner("Loading live IPOs… (first fetch may take 20s)"):
        try:
            scraped = _cached_scrape()
            if scraped:
                open_ipos = scraped
                # save to DB for next load
                try:
                    from scraper.live_scraper import save_live_snapshot
                    for db in ["data/ipo_data.db","data/ipo.db"]:
                        try: save_live_snapshot(scraped, db)
                        except Exception: pass
                except Exception:
                    pass
            if not open_ipos:
                open_ipos = load_live_from_db()
        except Exception as e:
            load_error = str(e)
            open_ipos = load_live_from_db()
elif not open_ipos:
    st.info(
        "No cached live IPO snapshots found yet. Click **Refresh live data** in the sidebar, "
        "run `python main.py init-db && python main.py scrape-live`, or set `IPO_AUTO_SCRAPE=1`.",
        icon="ℹ️",
    )

if load_error:
    st.warning(f"Live scrape warning: {load_error}")

# KPI strip
if open_ipos:
    # compute aggregates
    avg_gmp = sum([r.get("gmp_value") or 0 for r in open_ipos])/len(open_ipos) if open_ipos else 0
    closing_today = sum(1 for r in open_ipos if format_date(r.get("close_date")) == datetime.now().strftime("%d %b '%y") if r.get("close_date"))
    # better: count where close == today
    try:
        today_iso = date.today().isoformat()
        closing_today = sum(1 for r in open_ipos if r.get("close_date")==today_iso)
        opening_soon = sum(1 for r in open_ipos if r.get("open_date") and r.get("open_date")>today_iso)
    except Exception:
        closing_today = 0
        opening_soon = 0
    k1,k2,k3,k4 = st.columns(4)
    k1.metric("Live IPOs", len(open_ipos), help="Mainboard + SME from Chittorgarh dashboard")
    k2.metric("Avg GMP", f"₹{avg_gmp:.0f}", help="Average grey-market premium across live")
    k3.metric("Closing today", closing_today, help="IPOs where close_date == today")
    k4.metric("Upcoming opens", opening_soon, help="Opens in future")
else:
    st.info("No currently open IPOs found. Try **Refresh** or `python main.py scrape-live`. Backtest on historical is still available.")

# Last updated
try:
    db = get_db_path()
    if db.exists():
        mtime = datetime.fromtimestamp(db.stat().st_mtime, tz=IST) if IST else datetime.fromtimestamp(db.stat().st_mtime)
        last_str = mtime.strftime("%d %b %Y, %H:%M IST") if IST else mtime.strftime("%Y-%m-%d %H:%M")
        st.caption(f"Last updated: {last_str} • Source: Chittorgarh (price/subs) + InvestorGain (GMP)")
except Exception:
    pass

if not open_ipos:
    st.stop()

# ---------- SECTION 1: LIVE TABLE with search/sort/status ----------
st.header("SECTION 1 — LIVE IPOs")
st.caption("Inspired by Chittorgarh dashboard + Investorgain GMP table — search, status, and sort")

# Controls row
c_search, c_sort, c_filter, c_dl = st.columns([2,1,1,1])
with c_search:
    q = st.text_input("🔍 Search IPO", placeholder="e.g. manika, veegaland, lcc", label_visibility="collapsed")
with c_sort:
    sort_by = st.selectbox("Sort by", ["Close Date ↑", "GMP ↓", "Price ↓", "Name A-Z"], label_visibility="collapsed")
with c_filter:
    status_filter = st.selectbox("Status", ["All", "Open now", "Closing Today", "Upcoming"], label_visibility="collapsed")
with c_dl:
    # Download CSV
    df_dl = pd.DataFrame([{
        "IPO Name": r.get("name"), "Start": format_date(r.get("open_date")), "End": format_date(r.get("close_date")),
        "Price": fmt_price(r.get("issue_price_low"), r.get("issue_price_high")), "Lot": r.get("lot_size"), "GMP": r.get("gmp_value"), "Sub": r.get("total_sub")
    } for r in open_ipos])
    st.download_button("⬇ CSV", df_dl.to_csv(index=False).encode("utf-8"), "live_ipos.csv", "text/csv", use_container_width=True)

# Filter by search
filtered = open_ipos
if q:
    from scraper.live_scraper import normalize_ipo_name
    nq = normalize_ipo_name(q)
    filtered = [r for r in filtered if nq in normalize_ipo_name(r.get("name",""))]

# Filter by status
if status_filter != "All":
    tmp=[]
    for r in filtered:
        s,_ = status_badge(r.get("open_date"), r.get("close_date"))
        if status_filter=="Open now" and "Open" in s:
            tmp.append(r)
        elif status_filter=="Closing Today" and "Closing Today" in s:
            tmp.append(r)
        elif status_filter=="Upcoming" and "Opens" in s:
            tmp.append(r)
        elif status_filter=="All":
            tmp.append(r)
    # if filter was All we already handled; for other, replace
    if status_filter!="All":
        filtered = tmp

# Sort
if sort_by=="GMP ↓":
    filtered = sorted(filtered, key=lambda x: (x.get("gmp_value") or -1), reverse=True)
elif sort_by=="Price ↓":
    filtered = sorted(filtered, key=lambda x: (x.get("issue_price_high") or 0), reverse=True)
elif sort_by=="Name A-Z":
    filtered = sorted(filtered, key=lambda x: x.get("name",""))
else: # Close Date ↑
    filtered = sorted(filtered, key=lambda x: x.get("close_date") or "9999-12-31")

# Build display table with status pills
table_rows=[]
for r in filtered:
    status, color = status_badge(r.get("open_date"), r.get("close_date"))
    table_rows.append({
        "IPO Name": r.get("name"),
        "Status": f"{status}",
        "Start": format_date(r.get("open_date")),
        "End": format_date(r.get("close_date")),
        "Price": fmt_price(r.get("issue_price_low"), r.get("issue_price_high")),
        "Lot": r.get("lot_size") if r.get("lot_size") else "—",
        "GMP": f"₹{r.get('gmp_value'):.0f}" if r.get("gmp_value") not in (None, "N/A") else "—",
        "GMP %": f"{(r.get('gmp_value')/r.get('issue_price_high')*100):.1f}%" if r.get("gmp_value") and r.get("issue_price_high") else "—",
        "Sub": f"{r.get('total_sub'):.1f}x" if r.get("total_sub") not in (None, "N/A") else "—",
    })
df_table = pd.DataFrame(table_rows)
# Use column_config for better UX
st.dataframe(
    df_table,
    use_container_width=True,
    hide_index=True,
    column_config={
        "IPO Name": st.column_config.TextColumn("IPO Name", width="large"),
        "Status": st.column_config.TextColumn("Status"),
        "GMP": st.column_config.TextColumn("GMP"),
    }
)
st.caption(f"Showing {len(filtered)} of {len(open_ipos)} live IPOs • Tip: click column headers to sort, use search for `ltd`/`limited` tolerant matching")

# ---------- SECTION 2: SELECT ----------
st.header("SECTION 2 — SELECT IPO")
# Keep selection sticky to filtered list
ipo_names = [r.get("name") for r in filtered if r.get("name")]
if not ipo_names:
    ipo_names = [r.get("name") for r in open_ipos if r.get("name")]
# default to first filtered or first overall
default_idx = 0
# Remember last selection via session_state
if "selected_ipo" in st.session_state and st.session_state["selected_ipo"] in ipo_names:
    default_idx = ipo_names.index(st.session_state["selected_ipo"])

col_sel, col_manual = st.columns([2,1])
with col_sel:
    selected_ipo = st.selectbox("Choose an IPO (search-tolerant: `LCC Projects Ltd` finds `LCC Projects`)", options=ipo_names, index=default_idx, key="select_ipo")
    st.session_state["selected_ipo"] = selected_ipo
with col_manual:
    manual = st.text_input("Or type name (fuzzy)", placeholder="Asset Reconstruction Company...", key="manual_ipo2")
    if manual.strip():
        selected_ipo = manual.strip()
help_text = st.caption(f"Selected: **{selected_ipo}** • Normalized: `{__import__('scraper.live_scraper', fromlist=['normalize_ipo_name']).normalize_ipo_name(selected_ipo)}`")

# Fetch prediction (single call, reused)
pred = None
pred_error=None
# Investment is needed for pred, but we will fetch with default and then re-fetch after slider (to avoid double call we use session_state)
if "investment_amount" not in st.session_state:
    st.session_state["investment_amount"] = 50000

try:
    from model.predict import predict_live_ipo
    db_path = str(get_db_path())
    pred = predict_live_ipo(selected_ipo, db_path, investment_amount=st.session_state["investment_amount"])
except Exception as e:
    pred_error=str(e)
    st.error(f"Prediction failed for '{selected_ipo}': {e}")
    if "Available IPOs" in str(e):
        st.info(str(e))
    st.stop()
if not pred:
    st.error("No prediction")
    st.stop()

raw_record = next((x for x in open_ipos if x.get("name")==selected_ipo), {})
# Fallback overview from DB
overview={}
try:
    conn = sqlite3.connect(str(get_db_path()))
    df_live = pd.read_sql_query("SELECT * FROM live_ipo_snapshots WHERE name=? ORDER BY snapshot_date DESC LIMIT 1", conn, params=(selected_ipo,))
    if not df_live.empty:
        overview = df_live.iloc[0].to_dict()
    else:
        from scraper.live_scraper import normalize_ipo_name
        import pandas as pd
        df_all = pd.read_sql_query("SELECT * FROM live_ipo_snapshots", conn)
        if not df_all.empty:
            norm_sel = normalize_ipo_name(selected_ipo)
            for _, row in df_all.iterrows():
                if normalize_ipo_name(row["name"]) == norm_sel:
                    overview = row.to_dict()
                    break
            if not overview:
                overview = raw_record
        else:
            overview = raw_record
    conn.close()
except Exception:
    overview = raw_record

# For better UX, use tabs to group 10 sections without endless scroll
tab_overview, tab_market, tab_model, tab_calc = st.tabs(["📋 Overview & Market", "📈 GMP & Subscription", "🤖 Prediction & Why", "💰 Calculator & Scenarios"])

with tab_overview:
    # SECTION 3: IPO OVERVIEW
    st.subheader("SECTION 3 — IPO OVERVIEW")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("IPO", pred.get("ipo_name","N/A"), help="Normalized name used for matching")
    c2.metric("Issue Price", fmt_price(overview.get("issue_price_low"), overview.get("issue_price_high")) if overview.get("issue_price_high") else f"₹{pred.get('issue_price'):.0f}" if pred.get('issue_price') else "N/A", help="Price band from Chittorgarh detail")
    c3.metric("Lot Size", f"{pred.get('lot_size')} shares" if pred.get('lot_size') else f"{overview.get('lot_size')}" if overview.get('lot_size') else "N/A", help="Shares per lot")
    c4.metric("Issue Size", f"₹{overview.get('issue_size_cr'):.0f} Cr" if overview.get("issue_size_cr") else "N/A", help="Total issue size")
    c5,c6,c7,c8 = st.columns(4)
    c5.metric("Sector", overview.get("sector") if overview.get("sector") and overview.get("sector")!="unknown" else "—", help="Sector may be N/A for SME")
    c6.metric("Open", format_date(overview.get("open_date")), help="Application start")
    c7.metric("Close", format_date(overview.get("close_date")), help="Application end")
    c8.metric("Listing", format_date(overview.get("listing_date")), help="Tentative listing")
    # Status pill
    status, color = status_badge(overview.get("open_date"), overview.get("close_date"))
    st.markdown(f"<span class='pill-{color}'>{status}</span> &nbsp; <small>Dates are actual Chittorgarh `IPO Date` / `Listing Date`</small>", unsafe_allow_html=True)

with tab_market:
    # SECTION 4: GMP
    st.subheader("SECTION 4 — GMP (InvestorGain)")
    gmp = overview.get("gmp_value") if overview.get("gmp_value") not in (None, "N/A") else raw_record.get("gmp_value")
    gmp_pct = pred.get("gmp_pct",0)
    expected_price = (pred.get("issue_price") or 0) + (gmp or 0)
    cg1,cg2,cg3 = st.columns(3)
    cg1.metric("Current GMP", f"₹{gmp:.0f}" if gmp not in (None, "N/A",0) else "N/A", delta=f"{gmp_pct:.1%} vs issue" if gmp_pct else None, help="Unregulated grey-market premium")
    cg2.metric("GMP %", f"{gmp_pct:.1%}" if gmp_pct else "N/A", help="GMP / issue_price_high")
    cg3.metric("Expected listing", f"₹{expected_price:.0f}" if expected_price else "N/A", help="issue_price_high + GMP")
    st.caption("GMP is unregulated and may diverge. Shown as reported on InvestorGain.")
    # Trend
    try:
        trend = _cached_gmp(selected_ipo)
        if trend and len(trend)>1:
            df_trend = pd.DataFrame(trend)
            df_trend["date"] = pd.to_datetime(df_trend["date"], errors="coerce")
            df_trend = df_trend.sort_values("date")
            st.area_chart(df_trend.set_index("date")["gmp_value"], height=180)
            st.caption(f"GMP trend: {trend[0]['gmp_value']} → {trend[-1]['gmp_value']} over {len(trend)} points")
        elif trend and len(trend)==1:
            st.info(f"Single GMP point: ₹{trend[0]['gmp_value']} on {trend[0]['date']} — trend will appear as more points accumulate.")
            # still show as bar
            st.bar_chart(pd.DataFrame(trend).set_index("date")["gmp_value"])
        else:
            st.info("GMP: N/A — No history yet (new IPO or GMP not started).")
    except Exception as e:
        st.warning(f"GMP trend unavailable: {e}")

    st.divider()
    # SECTION 5: SUBSCRIPTION
    st.subheader("SECTION 5 — SUBSCRIPTION (BSE/NSE bidding)")
    qib = overview.get("qib_sub", raw_record.get("qib_sub", "N/A"))
    nii = overview.get("nii_sub", raw_record.get("nii_sub", "N/A"))
    retail = overview.get("retail_sub", raw_record.get("retail_sub", "N/A"))
    total = overview.get("total_sub", raw_record.get("total_sub", "N/A"))
    total_pred = pred.get("total_subscription", total)
    def fmt(v):
        try:
            if v is None or str(v) in ("N/A","nan","None",""):
                return "N/A"
            return f"{float(v):.1f}x"
        except Exception:
            return "N/A"
    s1,s2,s3,s4 = st.columns(4)
    s1.metric("QIB", fmt(qib), help="Qualified Institutional Buyers")
    s2.metric("NII", fmt(nii), help="Non-Institutional (HNI)")
    s3.metric("Retail", fmt(retail), help="Retail Individual Investors")
    s4.metric("Total", fmt(total if total not in (None, "N/A") else total_pred), help="Overall subscription")
    # Progress bars like Chittorgarh
    def sub_bar(label, val):
        v = 0
        try: v = float(val)
        except: v = 0
        pct = min(v/10*100, 100) if v else 0  # 10x = full
        st.write(f"**{label}** {fmt(val)}")
        st.progress(int(pct) if pct else 0)
    cqa, cqb, cqc = st.columns(3)
    with cqa: sub_bar("QIB", qib)
    with cqb: sub_bar("NII", nii)
    with cqc: sub_bar("Retail", retail)
    if all(x in (None, "N/A", "nan", "", 0) or (isinstance(x, str) and x=="N/A") or (isinstance(x, float) and str(x)=="nan") for x in [qib,nii,retail,total]):
        st.info("Subscription: N/A — bidding data not yet available (IPO may not have opened). Check after open date.")

    st.divider()
    # SECTION 6: ALLOTMENT
    st.subheader("SECTION 6 — ALLOTMENT")
    allot = pred.get("allotment_probability_retail",0)
    if allot is None or (allot==0 and retail in (None, "N/A", "nan")):
        st.info("Retail Allotment Probability: N/A — subscription data unavailable. Formula: 1/N if oversubscribed >1x else 1.0 (SEBI lottery).")
    else:
        # Gauge-like: show big number + interpretation
        ca, cb = st.columns([1,2])
        with ca:
            st.metric("Retail Allotment Probability", f"{allot:.1%}", help="SEBI: 1 / retail_sub if >1 else 1.0")
        with cb:
            if allot >= 0.5:
                st.success("High chance – undersubscribed or ~2x. Most retail applicants likely to get at least one lot.")
            elif allot >= 0.2:
                st.warning("Moderate – lottery for ~1 in 5.")
            elif allot > 0:
                st.error(f"Low – ~1 in {1/allot:.0f} lottery if oversubscribed {retail}x.")
            else:
                st.info("N/A")
        st.caption("Not financial advice. Assumes uniform lot size & retail pool.")

with tab_model:
    # SECTION 7: MODEL
    st.subheader("SECTION 7 — MODEL")
    pred_gain = pred.get("predicted_listing_gain_pct")
    pred_roi = pred.get("predicted_roi_pct")
    ml_prob = pred.get("ml_probability") if pred.get("ml_probability") is not None else pred.get("ml_confidence")
    ml_conf = pred.get("confidence", pred.get("ml_confidence"))
    m1,m2,m3,m4 = st.columns(4)
    m1.metric("Predicted Gain", f"{pred_gain:.1f}%" if pred_gain not in (None, "N/A") else "N/A", help="ROI model (XGBoost) or GMP heuristic if data <20")
    m2.metric("Predicted ROI", f"{pred_roi:.1f}%" if pred_roi not in (None, "N/A") else "N/A")
    m3.metric("ML Prob >10%", f"{ml_prob:.0%}" if ml_prob not in (None, "N/A") else "N/A", help="Classifier P(listing_gain>10%)")
    m4.metric("Confidence", f"{ml_conf:.0%}" if ml_conf not in (None, "N/A") else "N/A", help="Model confidence ≠ historical accuracy")
    if pred.get("lower_roi") is not None and pred.get("upper_roi") is not None:
        st.caption(f"Uncertainty 1σ: {pred['lower_roi']:.1f}% → {pred['upper_roi']:.1f}% (residual std)")
        st.progress(50, text="Interval ≈ 68% confidence if n≥20")
    elif pred.get("roi_warning"):
        st.warning(pred["roi_warning"] + " — showing GMP heuristic (gmp_pct*0.8).")
    else:
        st.caption("ROI intervals unavailable — insufficient history.")

    st.divider()
    # SECTION 9: FINAL DECISION (prominent)
    st.subheader("SECTION 9 — FINAL DECISION")
    rec = pred.get("recommendation", pred.get("rule_based_recommendation","N/A"))
    score = pred.get("score", pred.get("rule_based_score",0))
    risk = pred.get("risk_level","N/A")
    # Large card
    if rec == "INVEST":
        st.markdown(f"<div class='rec-invest'><h2 style='margin:0'>✅ {rec} — {score}/100</h2><p>Score 60-100: data leans positive. Still verify fundamentals.</p></div>", unsafe_allow_html=True)
    elif rec == "WATCH":
        st.markdown(f"<div class='rec-watch'><h2 style='margin:0'>👀 {rec} — {score}/100</h2><p>Score 40-59: mixed signals. Wait for subscription/GMP momentum.</p></div>", unsafe_allow_html=True)
    else:
        st.markdown(f"<div class='rec-avoid'><h2 style='margin:0'>🚫 {rec} — {score}/100</h2><p>Score <40 or negative signals. High risk of weak listing.</p></div>", unsafe_allow_html=True)
    c1,c2,c3 = st.columns(3)
    c1.metric("Decision Score", f"{score}/100", help="Weighted: GMP 22%, total 15%, QIB 10%, trend 8%, vol 7%, pred 15%, ML 13%, allot 10% + safeguards")
    c2.metric("Risk Level", risk, help="LOW/MEDIUM/HIGH based on allotment, volatility, data size")
    try:
        c3.metric("Confidence", f"{pred.get('confidence',0):.0%}" if isinstance(pred.get('confidence'), (int,float)) else str(pred.get('confidence')))
    except Exception:
        c3.metric("Confidence", str(pred.get('confidence')))
    st.caption(f"Rule: {pred.get('rule_based_recommendation')} ({pred.get('rule_based_score')}/100) • ML: {pred.get('ml_recommendation')} ({pred.get('ml_confidence')}) • Expected ROI: {pred.get('predicted_roi_pct'):.1f}%" if pred.get('predicted_roi_pct') not in (None, "N/A") else "Expected ROI: N/A")

    st.divider()
    # SECTION 10: EXPLANATION
    st.subheader("SECTION 10 — EXPLANATION")
    col_pos, col_neg = st.columns(2)
    with col_pos:
        st.markdown("**Positive Factors**")
        for f in pred.get("positive_factors", []):
            st.markdown(f"<span style='color:#065f46'>✅</span> {f}", unsafe_allow_html=True)
        if not pred.get("positive_factors"):
            st.write("—")
    with col_neg:
        st.markdown("**Risk Factors**")
        for f in pred.get("negative_factors", []):
            st.markdown(f"<span style='color:#991b1b'>⚠️</span> {f}", unsafe_allow_html=True)
        if not pred.get("negative_factors"):
            st.write("—")
    with st.expander("Plain-English explanation", expanded=True):
        st.write(pred.get("explanation","N/A"))
        st.caption("Explainability: factors are generated from actual features (GMP, subs, trend, allotment, ML prob, historical accuracy). Never fabricated.")

with tab_calc:
    # SECTION 8: INVESTMENT CALCULATOR
    st.subheader("SECTION 8 — INVESTMENT CALCULATOR")
    st.caption("Adjust and see *your* lots, capital, and probability-adjusted profit. Retail lottery assumes uniform lots (SEBI).")
    # Use slider in sidebar alternative, but keep here for focus
    investment_amount = st.slider("Investment Amount (₹)", min_value=0, max_value=500000, value=st.session_state.get("investment_amount",50000), step=5000, help="Total you are willing to deploy. Max lots = floor(amount / (price*lot))")
    st.session_state["investment_amount"] = investment_amount
    # Re-predict with new amount to update investment block (reuse pred but with new amount)
    try:
        from model.predict import predict_live_ipo as pred2
        # Re-run with new amount to get updated investment math (pred already has it if we passed, but we need fresh)
        pred_inv = pred2(selected_ipo, str(get_db_path()), investment_amount=investment_amount)
        inv = pred_inv.get("investment", {})
        # Use pred_inv for scenarios too
        pred_for_scen = pred_inv
    except Exception:
        inv = pred.get("investment", {})
        pred_for_scen = pred

    if inv and isinstance(inv, dict) and "max_lots" in inv:
        ic1, ic2, ic3 = st.columns(3)
        ic1.metric("Lots possible", f"{inv.get('max_lots')} × {inv.get('lot_size', pred.get('lot_size'))} shares", help="Floor division")
        ic2.metric("Capital required", f"₹{inv.get('capital_required'):,.0f}" if isinstance(inv.get('capital_required'), (int,float)) else "N/A", help="max_lots × price × lot")
        # Effective capital vs investment
        eff = inv.get('capital_required',0)
        if isinstance(eff, (int,float)) and eff and investment_amount:
            st.progress(min(int(eff/investment_amount*100),100), text=f"Deploying ₹{eff:,.0f} of ₹{investment_amount:,.0f}")
        ic3.metric("Expected profit if allotted (1 lot)", f"₹{inv.get('profit_per_lot_if_allotted'):,.0f}" if isinstance(inv.get('profit_per_lot_if_allotted'), (int,float)) else "N/A", help="(expected_price - issue_price) * lot")
        ic4, ic5 = st.columns(2)
        ic4.metric("Expected ROI (if allotted)", f"{inv.get('roi_if_allotted_pct'):.1f}%" if isinstance(inv.get('roi_if_allotted_pct'), (int,float)) else "N/A")
        ic5.metric("Allotment prob.", f"{inv.get('allotment_probability',0):.1%}" if inv.get('allotment_probability') not in (None, "N/A") else "N/A")
        # Big adjusted profit
        adj = inv.get('probability_adjusted_expected_profit')
        if isinstance(adj, (int,float)):
            color = "green" if adj>0 else "red" if adj<0 else "gray"
            st.markdown(f"<div style='text-align:center; padding:12px; background:{'#ecfdf5' if adj>0 else '#fef2f2' if adj<0 else '#f3f4f6'}; border-radius:8px;'><div style='font-size:14px; color:#6b7280'>Probability-adjusted expected profit</div><div style='font-size:28px; font-weight:800; color:{color}'>₹{adj:,.0f}</div><small>profit_per_lot × allotment_prob (oversubscribed → at most 1 lot)</small></div>", unsafe_allow_html=True)
        if inv.get("reason"):
            st.caption(inv.get("reason"))
        # Also show total if all lots allotted (for undersubscribed case)
        if isinstance(inv.get('total_profit_if_allotted'), (int,float)) and inv.get('total_profit_if_allotted') != inv.get('profit_per_lot_if_allotted'):
            st.caption(f"If fully allotted (undersubscribed): total profit ₹{inv.get('total_profit_if_allotted'):,.0f}")
    else:
        st.info("Investment calculation unavailable — missing lot size or issue price (IPO may be pre-price).")
        st.write(f"Predicted gain: {pred.get('predicted_listing_gain_pct')}% → Lot size {pred.get('lot_size')} Price ₹{pred.get('issue_price')}")

    st.divider()
    st.subheader("Scenario Analysis — Bear / Base / Bull")
    st.caption("Bear = Base − σ, Bull = Base + σ (σ = residual_std from ROI model, fallback ±10%). Not arbitrary.")
    scenarios = inv.get("scenarios") if isinstance(inv, dict) else None
    # Actually scenarios are at pred level, not inv
    scenarios = pred_for_scen.get("scenarios", []) if pred_for_scen else []
    if not scenarios:
        try:
            from model.investment_calculator import scenario_table
            scenarios = scenario_table(pred.get("issue_price",0), pred.get("lot_size",0), pred.get("predicted_listing_gain_pct",0), pred.get("allotment_probability_retail",0), investment_amount)
        except Exception:
            scenarios = []
    if scenarios:
        # Color the gain
        df_scen = pd.DataFrame(scenarios)
        # Format for display
        st.dataframe(
            df_scen,
            use_container_width=True,
            column_config={
                "scenario": st.column_config.TextColumn("Scenario"),
                "listing_gain_pct": st.column_config.NumberColumn("Gain %", format="%.1f%%"),
                "listing_price": st.column_config.NumberColumn("Price", format="₹%.2f"),
                "profit_per_lot": st.column_config.NumberColumn("Profit/lot", format="₹%.0f"),
                "roi_pct": st.column_config.NumberColumn("ROI", format="%.1f%%"),
            }
        )
        # Simple visual
        try:
            st.bar_chart(df_scen.set_index("scenario")["profit_per_lot"])
        except Exception:
            pass
    else:
        st.info("Scenario analysis not available (insufficient data).")

# ---------- MODEL RELIABILITY (always visible, collapsed) ----------
with st.expander("📊 Model Reliability & Data Quality — click to expand", expanded=False):
    meta_path = Path("model/model_metadata.json")
    roi_meta_path = Path("model/roi_model_metadata.json")
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Classification (listing_gain >10%)**")
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text())
                st.metric("Historical IPOs", meta.get("n_rows","N/A"))
                metrics = meta.get("metrics",{})
                c1,c2,c3,c4 = st.columns(4)
                c1.metric("Accuracy", f"{metrics.get('accuracy',0):.0%}" if metrics.get("accuracy") is not None else "N/A")
                c2.metric("Precision", f"{metrics.get('precision',0):.0%}" if metrics.get("precision") is not None else "N/A")
                c3.metric("Recall", f"{metrics.get('recall',0):.0%}" if metrics.get("recall") is not None else "N/A")
                c4.metric("F1", f"{metrics.get('f1',0):.0%}" if metrics.get("f1") is not None else "N/A")
                st.caption(f"ROC-AUC: {metrics.get('roc_auc','N/A')} • Model: {meta.get('model_type')} • {meta.get('validation')} • {meta.get('training_date')[:10]}")
            except Exception as e:
                st.warning(f"Could not load model metadata: {e}")
        else:
            st.warning("No classification model yet — run `python main.py train`.")
        if meta_path.exists():
            try:
                import json as _j
                _meta = _j.loads(meta_path.read_text())
                if _meta.get("n_rows",0) < 30:
                    st.warning("WARNING: Limited historical training data. Prediction confidence is low. Trust rule-based baseline.")
            except Exception:
                pass
    with col_b:
        st.markdown("**ROI Regression (listing_gain %)**")
        if roi_meta_path.exists():
            try:
                rmeta = json.loads(roi_meta_path.read_text())
                st.metric("MAE", f"{rmeta.get('metrics',{}).get('mae',0):.2f}%")
                st.caption(f"RMSE: {rmeta.get('metrics',{}).get('rmse','N/A')} • R²: {rmeta.get('metrics',{}).get('r2','N/A')} • Residual σ: {rmeta.get('residual_std','N/A')}")
            except Exception:
                pass
        else:
            st.info("ROI model not yet trained — run `python main.py train-roi`.")
    bt_path = Path("reports/backtest_report.json")
    if bt_path.exists():
        try:
            bt = json.loads(bt_path.read_text())
            st.metric("Backtest INVEST success", f"{bt.get('model_return',{}).get('success_rate',0):.0%} on {bt.get('n_evaluated')} IPOs — Avg actual {bt.get('avg_actual_gain'):.1f}%")
        except Exception:
            pass
    else:
        st.caption("No backtest yet — run `python main.py backtest`.")
    # Data quality
    try:
        from data_validation.validator import validate_historical_data, validate_live_data
        db = get_db_path()
        hist = validate_historical_data(db)
        live = validate_live_data(db)
        st.caption(f"Data quality — Historical: {hist['valid_records']}/{hist['total_records']} valid, {hist['duplicates']} dups • Live: {live['valid_records']}/{live['total_records']} valid")
    except Exception:
        pass

# ---------- DISCLAIMER ----------
st.divider()
st.warning(DISCLAIMER)
st.caption("Never claim certainty. Use probabilities, expected values, confidence, and historical performance. • Dashboard last refreshed: " + pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S IST"))
st.caption("Feedback: https://github.com/anomalyco/opencode • Muse Spark")
