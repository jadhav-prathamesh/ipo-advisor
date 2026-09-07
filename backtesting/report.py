"""report.py - save backtest reports and charts."""
import json
from pathlib import Path
import pandas as pd

def save_reports(summary: dict, out_json="reports/backtest_report.json", out_csv="reports/backtest_results.csv"):
    out_json=Path(out_json)
    out_csv=Path(out_csv)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    # Save JSON (exclude records for brevity? keep summary without records)
    json_summary={k: v for k,v in summary.items() if k!="records"}
    json_summary["records_count"]=len(summary.get("records",[]))
    out_json.write_text(json.dumps(json_summary, indent=2))
    print(f"Saved JSON report to {out_json}")

    # Save CSV of per-IPO results
    records=summary.get("records",[])
    if records:
        df=pd.DataFrame(records)
        df.to_csv(str(out_csv), index=False)
        print(f"Saved CSV results to {out_csv} ({len(df)} rows)")

        # Try to generate charts if matplotlib available
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            # Chart 1: actual vs predicted ROI
            if "pred_roi" in df.columns and "actual_gain" in df.columns:
                plt.figure(figsize=(6,4))
                plt.scatter(df["pred_roi"], df["actual_gain"], alpha=0.7)
                plt.xlabel("Predicted ROI (%)")
                plt.ylabel("Actual Gain (%)")
                plt.title("Predicted vs Actual Listing Gain")
                plt.grid(True, alpha=0.3)
                plt.tight_layout()
                plt.savefig("reports/pred_vs_actual.png")
                plt.close()
                print("Saved chart reports/pred_vs_actual.png")
            # Chart 2: baseline comparison total return
            baselines=summary.get("baselines",{})
            if baselines:
                labels=list(baselines.keys())
                totals=[baselines[k].get("total_return",0) or 0 for k in labels]
                plt.figure(figsize=(7,4))
                plt.bar(labels, totals)
                plt.title("Total Simulated Return by Strategy")
                plt.ylabel("Total Return (%)")
                plt.xticks(rotation=15)
                plt.tight_layout()
                plt.savefig("reports/baseline_comparison.png")
                plt.close()
                print("Saved chart reports/baseline_comparison.png")
        except Exception as e:
            print(f"Chart generation skipped: {e}")

    # Print summary to console
    print("\nBacktest Summary:")
    print(f"  Evaluated: {summary.get('n_evaluated')}, INVEST: {summary.get('n_invest')}, WATCH: {summary.get('n_watch')}, AVOID: {summary.get('n_avoid')}")
    cls=summary.get("classification",{})
    print(f"  Accuracy: {cls.get('accuracy')}, Precision: {cls.get('precision')}, Recall: {cls.get('recall')}, F1: {cls.get('f1')}, ROC-AUC: {cls.get('roc_auc')}")
    print(f"  Avg actual gain: {summary.get('avg_actual_gain'):.2f}%, Median: {summary.get('median_actual_gain'):.2f}%")
    mr=summary.get("model_return",{})
    print(f"  Model INVEST success rate: {mr.get('success_rate')}, Avg return after INVEST: {mr.get('avg_gain')}")
    print(f"  Total simulated return (model): {mr.get('total_return')}")
    for name, data in summary.get("baselines",{}).items():
        print(f"  Baseline {name}: count {data.get('count')}, total {data.get('total_return')}, avg {data.get('avg_gain')}")
