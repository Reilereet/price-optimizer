import pytest

from priceopt.economics import UnitCosts


def test_unit_profit_and_margin():
    c = UnitCosts(cost=500, logistics=100, commission=0.15, acquiring=0.05)
    assert c.keep_share == pytest.approx(0.8)
    assert c.unit_profit(1000) == pytest.approx(200)
    assert c.margin(1000) == pytest.approx(0.2)


def test_break_even_and_min_price_for_margin():
    c = UnitCosts(cost=500, logistics=100, commission=0.15, acquiring=0.05)
    assert c.break_even() == pytest.approx(750)
    p = c.min_price_for_margin(0.1)
    assert c.margin(p) == pytest.approx(0.1)


@pytest.mark.parametrize("kwargs", [dict(cost=-1), dict(cost=1, commission=0.9, acquiring=0.2)])
def test_invalid_costs_rejected(kwargs):
    with pytest.raises(ValueError):
        UnitCosts(**kwargs)


def test_impossible_margin_rejected():
    with pytest.raises(ValueError):
        UnitCosts(cost=100).min_price_for_margin(0.9)
