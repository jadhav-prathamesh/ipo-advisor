<div align="center">

<img src="assets/banner.svg" width="100%" alt="IPO Advisor Banner"/>

<br/>

<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=22&pause=1000&color=10B981&center=true&vCenter=true&width=680&height=44&lines=Explainable%200-100%20Score%20-%3E%20INVEST%20%2F%20WATCH%20%2F%20AVOID;TimeSeriesSplit%20CV%20%C2%B7%20SEBI%201%2FN%20Allotment%20Odds;12%20CLI%20Commands%20%C2%B7%2063%20Offline%20Tests%20Passing" alt="IPO Advisor Typing Animation"/>

<br/>

[![CI](https://github.com/jadhav-prathamesh/ipo-advisor/actions/workflows/ci.yml/badge.svg?style=for-the-badge)](https://github.com/jadhav-prathamesh/ipo-advisor/actions/workflows/ci.yml)
[![Tests](https://img.shields.io/badge/tests-63%20offline%20passing-10b981?style=for-the-badge&logo=pytest&logoColor=white)](tests/)
[![Explore the diagram](https://img.shields.io/badge/Explore%20the%20diagram-GitDiagram-6d28d9?style=for-the-badge&logo=mermaid&logoColor=white)](https://gitdiagram.com/jadhav-prathamesh/ipo-advisor)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](requirements.txt)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.37-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](dashboard/app.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-f59e0b?style=for-the-badge)](LICENSE)

<br/>

**Live GMP + Subscription Momentum + SEBI Allotment Probability + ML → `INVEST` / `WATCH` / `AVOID` — with plain-English reasoning.**

*No hype. No guaranteed listing gains. Not financial advice.*

[📐 **Architecture**](#-architecture) &nbsp;·&nbsp;
[🧠 **Decision Logic**](#-how-it-decides-transparent-no-black-box) &nbsp;·&nbsp;
[📊 **Visual Insights**](#-visual-insights) &nbsp;·&nbsp;
[⚙️ **Quick Start**](#-quick-start) &nbsp;·&nbsp;
[🔧 **CLI & Config**](#-cli-reference-12-commands)

</div>

---

## 🎯 The Problem

Retail IPO investors often rely on a single unregulated number (Grey Market Premium) while ignoring **subscription quality (QIB vs. Retail)**, **allotment probability**, and **capital lock-up**. IPO Advisor combines those signals into an **explainable 0–100 score**, shows exact positive and risk factors, models Bear/Base/Bull scenarios, and enforces conservative safeguards when labeled historical data is small.

---

## 📐 Architecture — Leakage-Safe & Rate-Limited

```mermaid
flowchart LR
    classDef src fill:#334155,stroke:#94a3b8,color:#ffffff,stroke-width:1.5px
    classDef db fill:#1d4ed8,stroke:#93c5fd,color:#ffffff,stroke-width:2px
    classDef ml fill:#0f766e,stroke:#5eead4,color:#ffffff,stroke-width:1.5px
    classDef out fill:#6d28d9,stroke:#c4b5fd,color:#ffffff,stroke-width:1.5px

    A["Chittorgarh<br/>Price / Sub / Dates"]:::src
    B["InvestorGain<br/>GMP"]:::src
    C[("SQLite<br/>data/ipo_data.db<br/>+ raw_cache/")]:::db
    D["feature_builder.py<br/>41 leakage-safe features<br/>+ SEBI 1/N allotment"]:::ml
    E["model/train.py<br/>Classifier: gain &gt; 10%<br/>TimeSeriesSplit=4"]:::ml
    F["model/roi_model.py<br/>Regressor: gain %<br/>RF / GradientBoosting"]:::ml
    G["recommendation_engine<br/>0–100 explainable score"]:::ml
    H["Streamlit Dashboard<br/>dashboard/app.py"]:::out
    I["CLI (12 commands)<br/>main.py"]:::out
    J["Scheduler (18:00 IST)<br/>scheduler/refresh_job.py"]:::src

    A --> C
    B --> C
    C --> D
    D --> E --> G
    D --> F --> G
    G --> H
    G --> I
    C --> J
```

---

## 🧠 How It Decides (Transparent, No Black Box)

| Signal | Weight | What it measures |
| :--- | :---: | :--- |
| **GMP %** | `22%` | Grey market premium / issue price |
| **Total Subscription** | `15%` | Overall demand |
| **Predicted Gain (Regressor)** | `15%` | ML ROI estimate |
| **ML Prob (Classifier)** | `13%` | `P(listing_gain > 10%)` |
| **QIB Subscription** | `10%` | Institutional confidence |
| **Allotment Probability** | `10%` | SEBI `1/N` retail odds |
| **GMP Trend Slope** | `8%` | Rising / falling momentum |
| **GMP Volatility** | `7%` | Stability |

**Decision bands:** `60–100` → **INVEST** · `40–59` → **WATCH** · `0–39` → **AVOID**

**Safeguards:** Small training sets dampen confidence; low ML probability caps at `WATCH`; high volatility sets `HIGH` risk.

<p align="center">
  <img src="reports/pred_vs_actual.png" width="49%" alt="Predicted vs Actual"/>
  <img src="reports/baseline_comparison.png" width="49%" alt="Model vs Rule Baseline"/>
  <br/>
  <em>Left: Predicted vs Actual listing gain &nbsp;·&nbsp; Right: Model vs Rule Baseline</em>
</p>

---

## 📊 Visual Insights

Generated reproducibly via `python reports/generate_visuals.py`:

| Preview | Chart | What it shows |
| :--- | :--- | :--- |
| <img src="reports/01_gmp_vs_listing_gain.png" width="210" alt="GMP vs listing gain"/> | **GMP vs Listing Gain** | Historical GMP (₹) vs actual listing gain % |
| <img src="reports/02_subscription_vs_gain.png" width="210" alt="Subscription vs gain"/> | **Subscription vs Gain** | Total subscription (log, color = QIB) vs gain |
| <img src="reports/03_feature_importance.png" width="210" alt="Feature importance"/> | **Feature Importance** | Top 12 `\|coef\|` from LogisticRegression |
| <img src="reports/04_gmp_distribution.png" width="210" alt="GMP distribution"/> | **GMP Distribution** | Historical vs live GMP distribution |
| <img src="reports/05_live_gmp_premium.png" width="210" alt="Live GMP premium"/> | **Live GMP Premium %** | Live IPOs ranked by GMP/price % |
| <img src="reports/06_backtest_cumulative.png" width="210" alt="Backtest equity"/> | **Backtest Cumulative Gain** | Historical sample: all vs Model INVEST picks |
| <img src="reports/07_allotment_vs_demand.png" width="210" alt="Allotment vs demand"/> | **Allotment vs Demand** | Retail probability (`1/N`) vs subscription |

---

## ⚙️ Quick Start

```bash
git clone https://github.com/jadhav-prathamesh/ipo-advisor.git
cd ipo-advisor

python -m venv .venv
source .venv/bin/activate          # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
playwright install chromium        # required only for live scraping

# 1. Initialize DB & ingest data
python main.py init-db
python main.py scrape-historical --limit 50
python main.py scrape-live

# 2. Train & evaluate
python main.py train               # updates model/model_metadata.json
python main.py train-roi           # updates model/roi_model_metadata.json
python main.py backtest

# 3. Launch dashboard (opens instantly even before scraping)
python -m streamlit run dashboard/app.py
```

### Run with Docker *(optional)*

```bash
docker build -t ipo-advisor .
docker run --rm -p 8501:8501 ipo-advisor
```

> *Note:* Docker is not installed on the authoring machine, so verify `docker build` in a Docker-enabled environment.

### Run Tests

```bash
# Fast deterministic offline suite (63 tests — matches CI)
python -m pytest -m "not network" -v

# Optional live-network scraper smoke test
python -m pytest -m network -v
```

---

## 🔧 CLI Reference (12 commands)

| Command | Purpose |
| :--- | :--- |
| `init-db` | Create `data/ipo_data.db` from `data/schema.sql` |
| `scrape-historical --limit N` | Scrape N closed IPOs for training |
| `scrape-live` | Scrape currently open IPOs |
| `live-ipos` | Print live IPO table (normalized names, dates, GMP) |
| `analyze-live` | Interactive picker `1..N` → full analysis |
| `train` | Train classifier (`listing_gain_pct > 10`) |
| `train-roi` | Train ROI regressor (`listing_gain_pct`) |
| `validate-data` | Run data quality checks on DB |
| `backtest` | Run historical backtest → `reports/` |
| `predict --ipo "Name"` | Predict for one live IPO (fuzzy lookup) |
| `scenario --ipo "Name" --investment 50000` | Bear / Base / Bull PnL breakdown |
| `dashboard` | Launch Streamlit (`dashboard/app.py`) |

## ⚙️ Configuration

Copy `.env.example` to `.env` if overriding defaults (no API keys required):

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `IPO_DB_PATH` | `data/ipo_data.db` | Override SQLite database path |
| `IPO_AUTO_SCRAPE` | `0` | Set to `1` to auto-scrape live sites on dashboard startup when the DB is empty |
| `STREAMLIT_SERVER_PORT` | `8501` | Port exposed by Streamlit / Docker |

---

## 📂 Project Structure

```text
.
├── .github/workflows/ci.yml        # CLI smoke check + offline pytest (Python 3.12)
├── backtesting/                    # backtester, metrics, report
├── dashboard/app.py                # 10-section Streamlit app (fast empty-DB boot)
├── data/schema.sql                 # SQLite schema (ipo_data.db & raw_cache/ gitignored)
├── data_validation/                # cleaner, validator, quality_report
├── features/                       # SEBI 1/N allotment odds + 41-feature builder
├── model/                          # classifier, ROI regressor, metadata JSON, calculator
├── reports/                        # generate_visuals.py + 9 generated chart PNGs
├── scheduler/                      # APScheduler daily 18:00 IST refresh job
├── scraper/                        # Chittorgarh & InvestorGain scrapers (rate-limited)
├── tests/                          # 63 offline unit/smoke tests + 1 network test
├── .env.example
├── Dockerfile
├── pytest.ini
├── requirements.txt
└── LICENSE                         # MIT License
```

---

## 🧪 Current Model Metadata & Honest Limitations

From `model/model_metadata.json` and `model/roi_model_metadata.json` (**`n_rows = 9`** labeled IPOs, `TimeSeriesSplit n_splits = 4`):

- **Classifier (`LogisticRegression`):** Accuracy `1.0`, Precision `0.50`, Recall `0.50`, F1 `0.50`, ROC-AUC `null`
- **Classifier (`RandomForest`):** Accuracy `0.75`, Precision `0.25`, Recall `0.25`, F1 `0.25`
- **ROI Regressor (`GradientBoosting`):** MAE `26.15`, RMSE `26.15`, R² `null`
- **ROI Regressor (`RandomForest`):** MAE `27.76`, RMSE `27.76`, R² `null`

> [!WARNING]
> **Small sample size & financial disclaimer:** Only **9 labeled historical IPOs** are reflected in the committed metadata JSONs — metrics and confidence intervals are **not statistically robust** until more closed IPOs are scraped and retrained. This project is for **educational / decision-support purposes only** and is **not financial advice**. Grey Market Premium (GMP) is unregulated and can diverge sharply from listing price.

---

<div align="center">

Built by [Prathamesh Jadhav](https://github.com/jadhav-prathamesh) · [LinkedIn](https://www.linkedin.com/in/prathmesh--jadhav) · [MIT License](LICENSE)

<sub><em>Explainability-first · every score shows Positive & Risk factors.</em></sub>

</div>
