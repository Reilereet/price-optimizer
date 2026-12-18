import numpy as np
import pytest

from priceopt.demand import ElasticityEstimate
from priceopt.economics import UnitCosts
from priceopt.optimizer import Guardrails, optimal_price, recommend, round_price

COSTS = UnitCosts(cost=1100, logistics=90, commission=0.17, acquiring=0.015)


def est(total, reliable=True, eta=0.0):
    hi = total + 0.5 if reliable else -0.5
    return ElasticityEstimate(total - eta, eta, 1e6, total - 0.5, hi, 60)


@pytest.mark.parametrize("eps", [-1.3, -2.0, -2.8, -4.5])
def test_closed_form_matches_grid_search(eps):
    prices = np.linspace(COSTS.break_even() * 1.01, 20000, 200_000)
    profit = prices ** eps * (prices * COSTS.keep_share - COSTS.fixed)
    assert optimal_price(COSTS, eps) == pytest.approx(prices[profit.argmax()], rel=1e-3)


def test_no_finite_optimum_for_inelastic_demand():
    with pytest.raises(ValueError):
        optimal_price(COSTS, -0.8)


def test_rounding_endings():
    assert round_price(2271, "90") == 2290
    assert round_price(2236, "90") == 2190
    assert round_price(1234, "10") == 1230
    assert round_price(1234.6, None) == 1235


def test_step_limit_applies_from_current_price():
    rec = recommend(COSTS, est(-2.8), current_price=1990, competitor_price=None, guard=Guardrails(max_step=0.05, rounding=None))
    assert rec.price == pytest.approx(1990 * 1.05, abs=1)
    assert any("не больше 5%" in r for r in rec.reasons)


def test_competitor_cap():
    rec = recommend(COSTS, est(-2.8), current_price=2000, competitor_price=1800,
                    guard=Guardrails(max_step=1.0, max_premium=0.10, rounding=None))
    assert rec.price == pytest.approx(1980, abs=1)


def test_min_margin_beats_competitor():
    """Конкурент демпингует ниже нашей минимальной маржи: в минус не уходим."""
    floor = COSTS.min_price_for_margin(0.10)
    rec = recommend(COSTS, est(-6.0), current_price=1800, competitor_price=1200,
                    guard=Guardrails(max_step=1.0, rounding=None))
    assert rec.price >= floor - 1
    assert any("минимальной маржи" in r for r in rec.reasons)


def test_unreliable_estimate_halves_the_step():
    rec = recommend(COSTS, est(-2.8, reliable=False), current_price=1990, guard=Guardrails(max_step=0.10, rounding=None))
    assert rec.price == pytest.approx(1990 * 1.05, abs=1)


def test_inelastic_estimate_moves_up_by_one_step():
    rec = recommend(COSTS, est(-0.7), current_price=1990, guard=Guardrails(max_step=0.10, rounding=None))
    assert rec.unconstrained is None
    assert rec.price == pytest.approx(2189, abs=1)


def test_rounding_never_breaks_min_margin():
    rng = np.random.default_rng(0)
    for _ in range(300):
        cur = float(rng.uniform(1500, 4000))
        comp = float(rng.uniform(1000, 4000))
        rec = recommend(COSTS, est(float(rng.uniform(-6, -1.2))), cur, comp, Guardrails())
        assert COSTS.margin(rec.price) >= 0.10 - 1e-9


def test_rounded_price_does_not_get_stuck_below_target():
    """Регрессия: шаг 5% от 1990 даёт 2089,5, и цена не должна навсегда застрять на 1990."""
    p = 1990.0
    for _ in range(5):
        p = recommend(COSTS, est(-2.8, reliable=False), p, None, Guardrails()).price
    assert p > 2190
