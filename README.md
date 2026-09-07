# 📈 IPO Advisor — Explainable IPO Decision Support System

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/XGBoost-EC5500?style=for-the-badge&logo=xgboost&logoColor=white" />
  <img src="https://img.shields.io/badge/Scikit_Learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Data-Chittorgarh%20%7C%20InvestorGain-2E7D32?style=flat-square" />
  <img src="https://img.shields.io/badge/ML-Explainable-6A1B9A?style=flat-square" />
  <img src="https://img.shields.io/badge/CV-TimeSeriesSplit-00897B?style=flat-square" />
  <img src="https://img.shields.io/badge/Not%20Financial%20Advice-C62828?style=flat-square" />
</p>

> **Live GMP + Subscription Momentum + Allotment Probability + ML → INVEST / WATCH / AVOID — with WHY.**

No hype. No *guaranteed listing gains*. Just probabilities, expected value, and backtested evidence. Grey Market Premium is an unregulated signal — this system treats it as *one feature*, not gospel.

---

## ✨ Live Demo (30 seconds)

```bash
python -m streamlit run dashboard/app.py
# → Search "Manika Plastech" → See: GMP trend, subscription bars, allotment gauge, score 29.6/100 → AVOID
```

<p align="center">
  <img src="reports/pred_vs_actual.png" width="49%" />
  <img src="reports/baseline_comparison.png" width="49%" />
  <br/>
  <em>Left: Predicted vs Actual listing gain • Right: Model vs Rule Baseline</em>
</p>

---

## 🧠 How It Decides (Transparent, No Black Box)

**Every prediction shows the math.** Score = weighted sum → 0–100:

| Signal | Weight | What it measures |
| :--- | :---: | :--- |
| **GMP %** | 22% | Grey market premium / issue price |
| **Total Subscription** | 15% | Overall demand |
| **QIB Subscription** | 10% | Institutional confidence |
| **GMP Trend Slope** | 8% | Rising / falling momentum |
| **GMP Volatility** | 7% | Stability |
| **Predicted Gain (Regressor)** | 15% | ML ROI estimate |
| **ML Prob (Classifier)** | 13% | P(listing_gain > 10%) |
| **Allotment Probability** | 10% | SEBI 1/N retail odds |

**Decision:**
- `60–100` → **INVEST** 🟢
- `40–59` → **WATCH** 🟡
- `0–39` → **AVOID** 🔴

**Safeguards:** Small data dampens confidence. Low ML probability caps at WATCH. High volatility → HIGH risk. No single signal can force INVEST.

**Example output for `LCC Projects Ltd` (09 Sep 2026):**

```json
{
  "ipo_name": "LCC Projects",
  "gmp_pct": 0.164,
  "total_subscription": 0.0,
  "allotment_probability_retail": 1.0,
  "predicted_gain": -0.79,
  "ml_probability": 0.31,
  "recommendation": "AVOID",
  "score": 25.9,
  "risk_level": "HIGH",
  "explanation": "GMP 16.4% over issue with 0.0x subscription. Retail odds 100% but no institutional flow. Regime negative."
}
```

Each result includes **Positive Factors**, **Risk Factors**, and a plain-English **Why**.

---

## 📊 Live Table — Real Scrape 07 Sep 2026 (Open IPOs)

| IPO | Start | End | Price Band | GMP* |
| :--- | :--- | :--- | :--- | :--- |
| Manika Plastech | 11-09-2026 | 16-09-2026 | ₹40–43 | ₹17 |
| Veegaland Developers | 10-09-2026 | 15-09-2026 | ₹130–140 | ₹30 |
| LCC Projects | 09-09-2026 | 11-09-2026 | ₹139–146 | ₹24 |
| Anik Industries | 08-09-2026 | 10-09-2026 | ₹85–90 | — |

*GMP from InvestorGain, cached 6h. `—` = N/A (not yet open / not quoted). Table updates via `Refresh Live Data`.*

---

## 🏗️ Architecture — Leakage-Safe, Rate-Limited

```mermaid
flowchart LR
    A[Chittorgarh\nPrice / Sub / Dates] --> C[(SQLite\nipo_data.db\n6h Cache)]
    B[InvestorGain\nGMP] --> C
    C --> D[feature_builder\n40+ leakage-safe features\n+ SEBI allotment 1/N]
    D --> E[train.py\nClassifier: gain >10%\nTimeSeriesSplit=4]
    D --> F[roi_model.py\nRegressor: gain %\nRF / XGB]
    E --> G[recommendation_engine\n0-100 Explainable]
    F --> G
    G --> H[Streamlit Dashboard\n10 sections + Calculator]
    G --> I[CLI: predict / scenario / backtest]
    C --> J[Scheduler 18:00 IST\nrefresh_job + pipeline]
```

*   **Scraper:** `scraper/base_scraper.py` — Playwright `chromium`, `time.sleep(4)` respect, `.html` file cache in `data/raw_cache/`, fallback URLs when Chittorgarh changes.
*   **Features:** `feature_builder.py` — `gmp_volatility`, `subscription_momentum`, `qib_to_retail_ratio`, `gmp_trend_slope`, `retail_allotment_probability`. No post-listing leakage.
*   **Validation:** `data_validation/validator.py` — TimeSeriesSplit, not ShuffleSplit.

---

## 🚀 Quickstart — Full Pipeline in 5 Minutes

```bash
# 0. One-time setup
pip install -r requirements.txt
playwright install chromium

# 1. Init & ingest
python main.py init-db                          # data/ipo_data.db from schema.sql
python main.py scrape-historical --limit 50     # closed IPOs for training
python main.py scrape-live                      # 22 live → table with Start/End/GMP

# 2. Train
python main.py train                            # classifier → model/model_metadata.json
python main.py train-roi                        # regressor  → model/roi_model_metadata.json

# 3. Evaluate
python main.py validate-data
python main.py backtest                         # writes reports/*.png + reports/backtest_report.json

# 4. Predict
python main.py live-ipos                        # pretty table
python main.py predict --ipo "Manika Plastech"  # tolerant: Ltd = Limited, Co = Company
python main.py scenario --ipo "Manika Plastech" --investment 50000  # Bear/Base/Bull
python main.py analyze-live                     # interactive pick 1..N

# 5. Dashboard
python -m streamlit run dashboard/app.py        # preferred
# or
python main.py dashboard                        # wraps streamlit
```

**Tolerant IPO lookup:** `Ltd` ↔ `Limited`, `Co.` ↔ `Co` ↔ `Company`, case/space/punctuation ignored. Fuzzy partial match if exact misses.

---

## 🖥️ Dashboard — 10 Sections

`dashboard/app.py` — no black box:

1.  **Live Table** — searchable, sortable, pills for `Closing Today`, color-coded subscription
2.  **Select IPO** — tolerant dropdown (normalized names)
3.  **Overview** — price band, lot size, issue size, sector, dates
4.  **GMP Trend** — InvestorGain sparkline (cached), `N/A` handled
5.  **Subscription** — QIB / NII / Retail bars vs total
6.  **Allotment** — SEBI retail probability gauge
7.  **Model** — Classifier prob + Regressor gain % with confidence interval
8.  **Calculator** — lots, capital, break-even
9.  **Decision** — INVEST/WATCH/AVOID pill + 0–100 score bar
10. **Explanation** — Positive vs Risk factors, plain English

`🔄 Refresh Live IPO Data` — rescrapes Chittorgarh + InvestorGain, updates DB. DB-first cache → dashboard loads in <1s; scrape only on demand (cached 5 min).

**Scheduler:** `scheduler/refresh_job.py` (daily 18:00 IST) + `scheduler/pipeline.py` (full ingest → train → predict). APScheduler-based.

---

## 📊 Visual Insights — 7 New Charts (for portfolio impact)

> All charts generated via `python reports/generate_visuals.py` — leakage-safe, reproducible.

| | Chart | What it shows | Insight |
|---|---|---|---|
| <img src="reports/01_gmp_vs_listing_gain.png" width="220" /> | **GMP vs Listing Gain** `01` | Historical GMP (₹) vs actual gain % + trend | Correlation check: does grey market predict listing? |
| <img src="reports/02_subscription_vs_gain.png" width="220" /> | **Subscription vs Gain** `02` | Total sub (log, bubble=issue size, color=QIB) vs gain | Demand without QIB often fizzles |
| <img src="reports/03_feature_importance.png" width="220" /> | **Feature Importance** `03` | Top 12 `|coef|` from LogisticRegression | Which signals actually drive the model |
| <img src="reports/04_gmp_distribution.png" width="220" /> | **GMP Distribution** `04` | Hist vs Live GMP histogram | Live premium regime vs history |
| <img src="reports/05_live_gmp_premium.png" width="220" /> | **Live GMP Premium %** `05` | 15 live IPOs ranked by GMP/price % | Instant market heatmap |
| <img src="reports/06_backtest_cumulative.png" width="220" /> | **Backtest Equity** `06` | Cumulative actual gain: all vs Model INVEST (4) | Model picks 60.5% avg vs 25.9% baseline |
| <img src="reports/07_allotment_vs_demand.png" width="220" /> | **Allotment vs Demand** `07` | Retail prob = 1/N vs sub (log, color=gain) | Why high sub kills retail odds |

**Quick view in repo:** `reports/01_*.png` … `07_*.png` + `pred_vs_actual.png` + `baseline_comparison.png`. Regenerate anytime: `python reports/generate_visuals.py`.

---

## 📁 Project Structure

```
.
├── scraper/            # base_scraper, historical_scraper, live_scraper (cached, rate-limited)
├── features/           # allotment_probability (1/N), feature_builder (40+)
├── model/              # rule_based_baseline, train, roi_model, predict, recommendation_engine, investment_calculator
├── data_validation/    # cleaner, validator, quality_report
├── backtesting/        # backtester, metrics, report
├── dashboard/app.py    # Streamlit 10-section app (DB-first, cached GMP)
├── scheduler/          # refresh_job (18:00 IST), pipeline
├── data/
│   ├── schema.sql
│   ├── ipo_data.db     # (git-ignored, regeneratable)
│   └── raw_cache/      # (git-ignored, .html file cache)
├── main.py             # 11 CLI commands
├── schema.sql
└── tests/              # 63 tests (allotment, features, model, calculator, live-ipo)
```

---

## 🧪 Test & Metrics

```bash
python -m pytest tests -q  # 63 tests
```

**Current training snapshot (9 labeled rows, TimeSeriesSplit=4 — tiny, not robustly claimed):**
*   `LogisticRegression`: Accuracy 1.0, Precision 0.50, Recall 0.50, F1 0.50
*   `RandomForest`: Accuracy 0.75, Precision 0.25 — shows need for more data.
*   Backtest writes `reports/backtest_results.csv`, `reports/backtest_report.json`.

> Small data dampening is intentional — scores stay conservative until more IPOs ingested.

---

## 🔧 CLI Reference

| Command | What it does |
| :--- | :--- |
| `init-db` | Create `data/ipo_data.db` from `schema.sql` |
| `scrape-historical --limit N` | Scrape N closed IPOs (training data) |
| `scrape-live` | Scrape currently open IPOs |
| `live-ipos` | Show live table (tolerant names, dates, GMP) |
| `analyze-live` | Pick number 1..N → full analysis |
| `train` | Train classifier: `listing_gain >10%` |
| `train-roi` | Train regressor: `listing_gain %` |
| `validate-data` | Data quality report |
| `backtest` | Historical backtest → `reports/` |
| `predict --ipo "Name"` | Predict for one live IPO (fuzzy) |
| `scenario --ipo "Name" --investment 50000` | Bear/Base/Bull PnL |
| `dashboard` | Launch Streamlit (`--server.headless true`) |

---

## ⚠️ Disclaimer

> This tool provides a **data-driven signal**, not financial advice. GMP is an **unregulated grey-market indicator** and can diverge significantly from actual listing performance. IPO investing carries real risk of loss. Use allotment probability, expected value, and backtested signals to inform — not replace — your diligence. Past backtest performance on a small historical sample does not guarantee future listing gains.

---

<p align="center">
  <em>Built explainability-first — every INVEST shows Positive/Risk factors and plain-English WHY.</em> <br/>
  <a href="https://github.com/jadhav-prathamesh/ipo-advisor">jadhav-prathamesh/ipo-advisor</a> • Python 3.12 • 63 tests passing
</p>
