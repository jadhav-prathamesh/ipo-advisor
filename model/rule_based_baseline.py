"""
rule_based_baseline.py
Heuristic baseline scoring for IPO attractiveness.

Weights are a starting heuristic, not derived from data, and should be
revisited once the ML model in train.py has enough historical rows to trust.
"""


def baseline_score(features: dict) -> dict:
    """
    Compute a baseline IPO score from hand-crafted heuristics.

    Weights (heuristic, not data-derived — revisit after train.py has enough data):
      - 40% gmp_pct (cap at 100% gmp = 100 pts)
      - 30% total_sub (cap at 50x = 100 pts)
      - 20% sub_momentum (-1 to +1 maps to 0-100)
      - 10% allotment_probability_retail (0-1 -> 0-100)

    Each component is normalized to 0-100 before weighting.

    Args:
        features: dict containing at least:
            - gmp_pct (float, e.g. 0.15 = 15%)
            - total_sub (float, subscription multiple)
            - sub_momentum (float, -1 to 1)
            - allotment_probability_retail (float, 0-1)
            Missing keys default to 0.

    Returns:
        {"score": float (0-100), "recommendation": str}
        recommendation is "INVEST" if score >60, "WATCH" if 40-60, "AVOID" if <40.

    Docstring note: These weights are a starting heuristic, not derived from
    data, and should be revisited once the ML model in train.py has enough
    historical rows to trust.
    """
    # Extract with defaults
    gmp_pct = float(features.get("gmp_pct", 0) or 0)
    total_sub = float(features.get("total_sub", 0) or 0)
    sub_momentum = float(features.get("sub_momentum", 0) or 0)
    allot_prob = float(features.get("allotment_probability_retail", 0) or 0)

    # Normalize each to 0-100
    # 40% gmp_pct: cap at 100% gmp_pct (i.e. gmp_pct=1.0 -> 100)
    # gmp_pct may be e.g. 0.2 = 20% premium -> 20 points before weighting
    # Cap at 1.0
    gmp_norm = min(max(gmp_pct, 0) * 100, 100)  # gmp_pct 0-1 -> 0-100, negative ->0

    # 30% total_sub: cap at 50x -> 100 points, linear
    total_norm = min(max(total_sub, 0) / 50 * 100, 100)

    # 20% sub_momentum: -1 to +1 maps to 0-100
    # Clamp momentum to [-1,1]
    mom_clamped = max(min(sub_momentum, 1), -1)
    mom_norm = (mom_clamped + 1) / 2 * 100  # -1->0, 0->50, 1->100

    # 10% allotment_probability_retail: 0-1 -> 0-100
    allot_norm = min(max(allot_prob, 0), 1) * 100

    score = (
        0.40 * gmp_norm
        + 0.30 * total_norm
        + 0.20 * mom_norm
        + 0.10 * allot_norm
    )

    # Clamp score 0-100 and round to 2 decimals for readability
    score = max(0, min(100, score))
    score = round(float(score), 2)

    if score > 60:
        recommendation = "INVEST"
    elif score >= 40:
        recommendation = "WATCH"
    else:
        recommendation = "AVOID"

    return {"score": score, "recommendation": recommendation}
