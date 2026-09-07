from model.investment_calculator import calculate_investment, scenario_table

def test_calculation_normal():
    res = calculate_investment(50000, 100, 15, 18, 0.2)
    assert res["max_lots"] == 33  # 50000 // (100*15)=33 (1500 per lot)
    assert res["capital_required"] == 33*1500
    assert res["profit_per_lot_if_allotted"] == (118-100)*15  # 270
    assert res["roi_if_allotted_pct"] == 18
    # probability adjusted should be profit_per_lot * 0.2 (since oversubscribed)
    assert abs(res["probability_adjusted_expected_profit"] - 270*0.2) < 1e-6

def test_calculation_less_than_one_lot():
    res = calculate_investment(1000, 100, 15, 10, 0.5)
    assert res["max_lots"] == 0
    assert res["reason"] == "Investment amount less than one lot cost"

def test_calculation_invalid_price():
    res = calculate_investment(50000, 0, 15, 10, 0.5)
    assert res["max_lots"] == "N/A"
    assert "Invalid issue price" in res["reason"]

def test_calculation_invalid_lot():
    res = calculate_investment(50000, 100, 0, 10, 0.5)
    assert res["max_lots"] == "N/A"

def test_scenario_table():
    rows = scenario_table(100, 15, 18, 0.2, 50000)
    assert len(rows)==3
    assert rows[0]["scenario"]=="Bear"
    assert rows[1]["scenario"]=="Base"
    assert rows[2]["scenario"]=="Bull"
    # Base gain should be 18
    assert rows[1]["listing_gain_pct"]==18
    # Check bear < base < bull
    assert rows[0]["listing_gain_pct"] < rows[1]["listing_gain_pct"] < rows[2]["listing_gain_pct"]
    for r in rows:
        assert "profit_per_lot" in r
        assert "roi_pct" in r

def test_scenario_with_none_gain():
    rows = scenario_table(100, 15, None, 0.2, 50000)
    assert len(rows)==3
    # base should be 0 if None
    assert rows[1]["listing_gain_pct"]==0
