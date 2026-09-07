"""calibration.py - probability calibration evaluation."""
import numpy as np
from sklearn.calibration import calibration_curve
from pathlib import Path
import json

def evaluate_calibration(y_true, y_proba, n_bins=5):
    """Bin predicted prob vs actual frequency, return report."""
    if len(np.unique(y_true))<2 or len(y_true)<5:
        return {"note": "Insufficient data for calibration (need both classes and >=5 samples)"}
    try:
        prob_true, prob_pred = calibration_curve(y_true, y_proba, n_bins=n_bins, strategy="uniform")
        # Brier score
        brier = float(np.mean((y_proba - y_true)**2))
        return {
            "n_bins": n_bins,
            "prob_true": prob_true.tolist(),
            "prob_pred": prob_pred.tolist(),
            "brier_score": brier,
            "note": "Perfect calibration: prob_true == prob_pred. Lower Brier is better."
        }
    except Exception as e:
        return {"error": str(e)}

def generate_calibration_report(y_true, y_proba, out_path="reports/calibration.json"):
    report = evaluate_calibration(y_true, y_proba)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(report, indent=2))
    print(f"Calibration report saved to {out_path}: {report}")
    # also print distinction
    print("Model confidence (per-prediction prob) != Historical accuracy (overall CV accuracy). Confidence is per-IPO, accuracy is aggregate.")
    return report
