"""
recommendation_engine.py - transparent 0-100 score combining GMP, subscription, ML, ROI, allotment, historical performance and risk safeguards.
"""
import json
from pathlib import Path
import numpy as np

def _load_meta():
    meta_path=Path("model/model_metadata.json")
    if meta_path.exists():
        try:
            return json.loads(meta_path.read_text())
        except Exception:
            return {}
    return {}

def recommend(
    gmp_pct: float = 0,
    gmp_trend_slope: float = 0,
    gmp_volatility: float = 0,
    total_sub: float = 0,
    qib_sub: float = 0,
    nii_sub: float = 0,
    retail_sub: float = 0,
    allot_prob: float = 0,
    predicted_gain: float | None = 0,
    predicted_roi: float | None = 0,
    ml_prob: float | None = None,
    ml_confidence: float | None = None,
    historical_accuracy: float | None = None,
    n_train_rows: int | None = None,
) -> dict:
    """
    Returns {
      recommendation, score, confidence, risk_level,
      positive_factors, negative_factors, explanation
    }
    """
    # Normalize components 0-100
    # gmp_pct: 0-1 -> 0-100 cap 100%
    gmp_norm = min(max(gmp_pct,0)*100,100)
    # total sub cap 50x
    total_norm = min(max(total_sub,0)/50*100,100)
    qib_norm = min(max(qib_sub,0)/50*100,100)  # qib strong if >30x
    retail_norm = min(max(retail_sub,0)/50*100,100)
    # trend slope: normalize -10 to +10 -> 0-100 (assume GMP slope range)
    slope_clamped = max(min(gmp_trend_slope,10),-10)
    slope_norm = (slope_clamped+10)/20*100
    # volatility inverse: high vol is negative
    vol_norm = max(0, 100 - min(gmp_volatility,20)/20*100) # low vol -> high score

    # predicted gain: cap -20 to +50% -> 0-100
    pred_gain = predicted_gain if predicted_gain is not None else gmp_pct*100
    pred_gain_norm = min(max((pred_gain+20)/70*100,0),100)

    # ml prob 0-1 -> 0-100, missing -> 50 (neutral)
    if ml_prob is not None:
        try:
            ml_norm = float(ml_prob)*100
        except Exception:
            ml_norm=50
    else:
        ml_norm=50

    # allot prob 0-1 -> 0-100 but high allot is good for expected value, but we treat separately for risk
    allot_norm = min(max(allot_prob,0),1)*100

    # Weighted sum (tuned heuristic, not overfit)
    # Weights sum to 100
    score = (
        0.22 * gmp_norm +
        0.15 * total_norm +
        0.10 * qib_norm +
        0.08 * slope_norm +
        0.07 * vol_norm +
        0.15 * pred_gain_norm +
        0.13 * ml_norm +
        0.10 * allot_norm
    )
    # This sums to 1.0? 0.22+0.15+0.10+0.08+0.07+0.15+0.13+0.10=1.0 correct

    # Risk/confidence safeguards
    confidence_factors=[]
    # Model confidence vs historical accuracy
    meta=_load_meta()
    historical_acc = meta.get("metrics",{}).get("accuracy") if isinstance(meta.get("metrics"), dict) else None
    n_rows = meta.get("n_rows")

    # If training data small (<30), reduce confidence
    if n_rows is not None and n_rows <30:
        score *= 0.9  # dampen
        confidence_factors.append("Limited historical data")
    # If ml confidence very low (<0.55 and >0.45) -> uncertain -> dampen to WATCH
    if ml_prob is not None and 0.45 <= ml_prob <= 0.55:
        # highly uncertain
        score = min(score, 58)  # cap to WATCH
        confidence_factors.append("ML uncertainty high")

    # If GMP negative and prediction negative -> strong avoid
    if gmp_pct <0 and pred_gain <0:
        score = min(score, 35)

    # If retail allot prob very low (<5%) and not QIB strong, increase risk
    risk_level="MEDIUM"
    if allot_prob <0.05 and qib_sub <10:
        risk_level="HIGH"
    elif gmp_volatility > 10 or (n_rows is not None and n_rows<15):
        risk_level="HIGH"
    elif score>70 and ml_prob is not None and ml_prob>0.7 and gmp_volatility<5:
        risk_level="LOW"
    elif score<40:
        risk_level="HIGH" if gmp_pct<0 else "MEDIUM"

    # Clamp 0-100
    score = max(0, min(100, round(float(score),1)))

    # Confidence overall: combine ml_confidence and historical accuracy
    # confidence is 0-1
    if ml_confidence is not None:
        base_conf = float(ml_confidence)
    elif ml_prob is not None:
        base_conf = 0.5 + abs(ml_prob-0.5) # distance from 0.5
    else:
        base_conf = 0.6  # rule-based baseline
    # Adjust for data size
    if n_rows is not None:
        if n_rows <10:
            base_conf *= 0.5
        elif n_rows <30:
            base_conf *= 0.75
    confidence = max(0, min(1, round(float(base_conf),2)))

    # Positive / negative factors (explainable)
    positives=[]
    negatives=[]
    if gmp_pct>0.15:
        positives.append("GMP is significantly above the issue price.")
    elif gmp_pct>0.05:
        positives.append("GMP is moderately above the issue price.")
    elif gmp_pct<0:
        negatives.append("GMP is negative / at discount to issue price.")
    else:
        negatives.append("GMP is flat / low premium.")

    if qib_sub>30:
        positives.append("QIB subscription is very strong (institutional demand).")
    elif qib_sub>10:
        positives.append("QIB subscription is strong.")
    elif qib_sub<2:
        negatives.append("QIB subscription is weak.")

    if total_sub>20:
        positives.append(f"Overall subscription is strong at {total_sub:.1f}x.")
    elif total_sub<2:
        negatives.append(f"Overall subscription is weak at {total_sub:.1f}x.")

    if gmp_trend_slope>2:
        positives.append("GMP trend is rising (positive momentum).")
    elif gmp_trend_slope<-2:
        negatives.append("GMP trend is declining.")

    if gmp_volatility>8:
        negatives.append("GMP has high volatility (price uncertainty).")
    elif gmp_volatility<3 and gmp_pct>0:
        positives.append("GMP is stable.")

    if pred_gain is not None and pred_gain>15:
        positives.append(f"Model predicts strong listing gain (~{pred_gain:.1f}%).")
    elif pred_gain is not None and pred_gain<0:
        negatives.append(f"Model predicts negative listing gain (~{pred_gain:.1f}%).")

    if allot_prob<0.05:
        negatives.append(f"Retail allotment probability is very low (~{allot_prob:.1%}).")
    elif allot_prob>0.2:
        positives.append(f"Retail allotment odds are favorable (~{allot_prob:.1%}).")

    if ml_prob is not None:
        if ml_prob>0.7:
            positives.append(f"ML model confidence is high ({ml_prob:.0%}).")
        elif ml_prob<0.4:
            negatives.append(f"ML model probability is low ({ml_prob:.0%}).")

    if n_rows is not None and n_rows<30:
        negatives.append(f"Historical sample size is limited ({n_rows} IPOs) — treat with caution.")
    elif historical_acc is not None and historical_acc<0.6:
        negatives.append(f"Historical model accuracy is modest ({historical_acc:.0%}).")
    elif historical_acc is not None and historical_acc>0.75:
        positives.append(f"Historical model accuracy is solid ({historical_acc:.0%}).")

    if not positives:
        positives.append("No strong positive signals detected.")
    if not negatives:
        negatives.append("No major risk flags detected.")

    # Explanation paragraph
    # Build plain English
    expl_parts=[]
    expl_parts.append(f"GMP is {gmp_pct:.1%} over issue price with {total_sub:.1f}x overall subscription (QIB {qib_sub:.1f}x, Retail {retail_sub:.1f}x).")
    expl_parts.append(f"Retail allotment odds are roughly {allot_prob:.1%}.")
    if pred_gain is not None:
        expl_parts.append(f"Predicted listing gain is {pred_gain:.1f}% (ROI ~{predicted_roi if predicted_roi is not None else pred_gain:.1f}%).")
    if ml_prob is not None:
        expl_parts.append(f"ML model assigns {ml_prob:.0%} probability to >10% gain.")
    expl_parts.append(f"Risk level is {risk_level} (confidence {confidence:.0%}).")
    explanation=" ".join(expl_parts)

    # Final recommendation with thresholds
    if score >=60:
        rec="INVEST"
    elif score>=40:
        rec="WATCH"
    else:
        rec="AVOID"
    # Safeguard: if confidence extremely low (<0.4) and score in INVEST, downgrade to WATCH
    if confidence <0.4 and rec=="INVEST":
        rec="WATCH"
        explanation += " Downgraded due to low model confidence."

    return {
        "recommendation": rec,
        "score": score,
        "confidence": confidence,
        "risk_level": risk_level,
        "positive_factors": positives,
        "negative_factors": negatives,
        "explanation": explanation,
    }
