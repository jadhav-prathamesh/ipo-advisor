# IPO Advisor

Data-driven IPO decision support — scrape, predict, explain. **Not financial advice.**

## Setup

```bash
pip install -r requirements.txt
playwright install chromium
```

Python 3.12

## Run

```bash
# 1. Init DB
python main.py init-db

# 2. Get data
python main.py scrape-historical --limit 50
python main.py scrape-live

# 3. Train
python main.py train
python main.py train-roi

# 4. Check
python main.py validate-data
python main.py backtest

# 5. Predict
python main.py live-ipos
python main.py predict --ipo "Manika Plastech"
python main.py scenario --ipo "Manika Plastech" --investment 50000
python main.py analyze-live   # interactive pick

# 6. Dashboard
python -m streamlit run dashboard/app.py
# or
python main.py dashboard
```

## CLI

| Command | What it does |
|---------|--------------|
| `init-db` | Create `data/ipo_data.db` from `schema.sql` |
| `scrape-historical --limit N` | Scrape closed IPOs |
| `scrape-live` | Scrape currently open IPOs |
| `live-ipos` | Show live IPOs table |
| `analyze-live` | Pick IPO number → full analysis |
| `train` | Train listing-gain classifier |
| `train-roi` | Train ROI regressor |
| `validate-data` | Data quality report |
| `backtest` | Historical backtest + `reports/` |
| `predict --ipo "Name"` | Predict for one live IPO |
| `scenario --ipo "Name" --investment 50000` | Bear/Base/Bull |
| `dashboard` | Launch Streamlit |

Names are tolerant: `Ltd` = `Limited`, `Co` = `Company`, case/space/punctuation ignored.

## Dashboard

`dashboard/app.py` — 10 sections: Live table, Select, Overview, GMP, Subscription, Allotment, Model, Calculator, Decision, Explanation.  
`🔄 Refresh Live IPO Data` rescrapes. Handles `GMP: N/A` / `Subscription: N/A` when not yet open.

Scheduler: `python scheduler/refresh_job.py` — daily 18:00 IST. `python scheduler/pipeline.py` — full pipeline.

## Test

```bash
python -m pytest tests -q
```

## Structure

```
.
├── scraper/        # base, historical, live (cached, rate-limited)
├── features/       # allotment_probability, feature_builder
├── model/          # rule_baseline, train, roi_model, predict, recommendation, investment
├── data_validation/# cleaner, validator, quality_report
├── backtesting/    # backtester, metrics, report
├── dashboard/app.py
├── scheduler/      # refresh_job, pipeline
├── data/schema.sql
├── main.py
└── tests/
```

## Disclaimer

This tool provides a data-driven signal, not financial advice. GMP is an unregulated grey-market indicator and can diverge significantly from actual listing performance. IPO investing carries real risk of loss.
