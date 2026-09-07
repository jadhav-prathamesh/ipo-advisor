"""investment_calculator.py - lots, profit, probability-adjusted expected profit."""
import math

def calculate_investment(
    investment_amount: float,
    issue_price: float,
    lot_size: int,
    predicted_gain_pct: float,
    allotment_probability: float,
) -> dict:
    """
    investment_amount: rupees user willing to invest
    issue_price: per share price (use high)
    lot_size: shares per lot
    predicted_gain_pct: predicted listing gain in percent (e.g., 18 for 18%)
    allotment_probability: 0-1
    Returns dict with lots, capital, expected prices, profit, roi, expected_profit
    """
    if issue_price is None or issue_price<=0:
        return {
            "investment_amount": investment_amount,
            "lot_size": lot_size,
            "issue_price": issue_price,
            "max_lots": "N/A",
            "capital_required": "N/A",
            "expected_listing_price": "N/A",
            "profit_per_lot_if_allotted": "N/A",
            "roi_if_allotted_pct": "N/A",
            "allotment_probability": allotment_probability,
            "probability_adjusted_expected_profit": "N/A",
            "reason": "Invalid issue price"
        }
    if lot_size is None or lot_size<=0:
        return {
            "investment_amount": investment_amount,
            "lot_size": lot_size,
            "issue_price": issue_price,
            "max_lots": "N/A",
            "capital_required": "N/A",
            "expected_listing_price": "N/A",
            "profit_per_lot_if_allotted": "N/A",
            "roi_if_allotted_pct": "N/A",
            "allotment_probability": allotment_probability,
            "probability_adjusted_expected_profit": "N/A",
            "reason": "Invalid lot size"
        }

    lot_cost = issue_price * lot_size
    max_lots = int(investment_amount // lot_cost) if lot_cost>0 else 0
    if max_lots==0:
        # cannot afford one lot
        capital_required=0
        expected_listing_price=issue_price * (1+ predicted_gain_pct/100) if predicted_gain_pct is not None else None
        return {
            "investment_amount": float(investment_amount),
            "lot_size": int(lot_size),
            "issue_price": float(issue_price),
            "max_lots": 0,
            "capital_required": 0,
            "expected_listing_price": float(expected_listing_price) if expected_listing_price is not None else "N/A",
            "profit_per_lot_if_allotted": 0,
            "roi_if_allotted_pct": float(predicted_gain_pct) if predicted_gain_pct is not None else "N/A",
            "allotment_probability": float(allotment_probability) if allotment_probability is not None else 0,
            "probability_adjusted_expected_profit": 0,
            "reason": "Investment amount less than one lot cost"
        }

    capital_required = max_lots * lot_cost
    expected_listing_price = issue_price * (1 + (predicted_gain_pct or 0)/100)
    profit_per_lot = (expected_listing_price - issue_price) * lot_size
    total_profit_if_allotted = profit_per_lot * max_lots  # but actually only one lot allotted in retail oversubscribed? For simplicity assume max_lots allotted proportionally? Real retail lottery gives at most 1 lot if oversubscribed. We simplify: profit per lot * max_lots * prob? Use single lot logic.
    # More accurate retail: if oversubscribed, you get at most 1 lot, so expected profit = profit_per_lot * allot_prob
    # If undersubscribed, you get all lots
    if allotment_probability is not None and allotment_probability <1:
        # oversubscribed: expect 1 lot max
        probability_adjusted = profit_per_lot * allotment_probability
        # also cap max_lots to 1 in expectation? But capital is still for max_lots applied, but allotted is 1
        # For display, show probability_adjusted
    else:
        probability_adjusted = total_profit_if_allotted

    roi_if_allotted = float(predicted_gain_pct) if predicted_gain_pct is not None else 0

    return {
        "investment_amount": float(investment_amount),
        "lot_size": int(lot_size),
        "issue_price": float(issue_price),
        "max_lots": int(max_lots),
        "capital_required": float(capital_required),
        "expected_listing_price": float(expected_listing_price),
        "profit_per_lot_if_allotted": float(profit_per_lot),
        "total_profit_if_allotted": float(total_profit_if_allotted),
        "roi_if_allotted_pct": float(roi_if_allotted),
        "allotment_probability": float(allotment_probability) if allotment_probability is not None else 0,
        "probability_adjusted_expected_profit": float(probability_adjusted),
    }

def scenario_table(
    issue_price: float,
    lot_size: int,
    base_gain: float,
    allot_prob: float,
    investment_amount: float = 50000,
):
    """
    Bear/Base/Bull using model-supported estimates:
    Bear = base - 1 std (or -50% if std unknown), Base = base, Bull = base + std
    If base is None, use gmp heuristic? We use base_gain and estimate std from historical residuals if available.
    """
    import json
    from pathlib import Path
    # try to load roi std
    std=None
    try:
        meta=json.loads(Path("model/roi_model_metadata.json").read_text())
        std=meta.get("residual_std")
    except Exception:
        std=None
    if std is None or std==0:
        # fallback: 10% absolute
        std=10.0
    # clamp std to reasonable 5-15
    std=float(std)
    if std<5:
        std=5
    if std>20:
        std=20
    base = float(base_gain) if base_gain is not None else 0
    scenarios={
        "Bear": base - std,
        "Base": base,
        "Bull": base + std,
    }
    rows=[]
    for name, gain in scenarios.items():
        listing_price = issue_price * (1+ gain/100) if issue_price else None
        profit_per_lot = (listing_price - issue_price)*lot_size if listing_price and issue_price and lot_size else None
        # For max lots as before
        lot_cost = issue_price*lot_size if issue_price and lot_size else None
        max_lots = int(investment_amount // lot_cost) if lot_cost else 0
        # total profit if allotted
        total_profit = profit_per_lot * max_lots if profit_per_lot is not None else None
        # probability adjusted (single lot expected)
        adj = profit_per_lot * (allot_prob if allot_prob is not None else 0) if profit_per_lot is not None else None
        rows.append({
            "scenario": name,
            "listing_gain_pct": round(float(gain),1),
            "listing_price": round(float(listing_price),2) if listing_price else "N/A",
            "profit_per_lot": round(float(profit_per_lot),2) if profit_per_lot is not None else "N/A",
            "total_profit_if_allotted": round(float(total_profit),2) if total_profit is not None else "N/A",
            "roi_pct": round(float(gain),1),
            "probability_adjusted_profit": round(float(adj),2) if adj is not None else "N/A",
        })
    return rows
