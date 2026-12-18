import numpy as np
import pytest

from priceopt.demand import DemandModel, estimate_elasticity, fit_elasticity


def simulate(eps=-2.5, eta=0.0, days=200, seed=0, weekend_lift=1.0, with_comp=False):
    rng = np.random.default_rng(seed)
    model = DemandModel(5 / 2000 ** eps, eps, eta)
    p = 2000 * np.exp(rng.normal(0, 0.08, days))
    pc = 2000 * np.exp(rng.normal(0, 0.08, days)) if with_comp else None
    wk = np.arange(days) % 7 >= 5
    lam = np.array([model.expected_units(a, None if pc is None else b) for a, b in zip(p, pc if pc is not None else p)])
    u = rng.poisson(lam * np.where(wk, weekend_lift, 1.0))
    return p, u, pc, wk


def test_recovers_own_elasticity():
    p, u, _, _ = simulate(eps=-2.5)
    eps, eta, _ = fit_elasticity(p, u)
    assert eps == pytest.approx(-2.5, abs=0.4) and eta == 0


def test_recovers_total_elasticity_with_competitor():
    errors = []
    for seed in range(10):
        p, u, pc, _ = simulate(eps=-1.6, eta=-1.2, seed=seed, with_comp=True)
        e, h, _ = fit_elasticity(p, u, pc)
        errors.append(e + h + 2.8)
    assert abs(np.mean(errors)) < 0.2  # без смещения в среднем


def test_weekend_flag_is_accepted_and_keeps_estimate_unbiased():
    p, u, _, wk = simulate(eps=-2.0, weekend_lift=1.3, days=400, seed=3)
    eps, _, _ = fit_elasticity(p, u, weekend=wk)
    assert eps == pytest.approx(-2.0, abs=0.35)


def test_confidence_interval_contains_truth_and_flags():
    p, u, _, _ = simulate(eps=-2.5, seed=5)
    est = estimate_elasticity(p, u, n_boot=200, seed=1)
    assert est.ci_low < -2.5 < est.ci_high
    assert est.is_elastic and est.is_reliable


@pytest.mark.parametrize("prices", [[1000] * 30, [1000, 1100, 1050]])
def test_bad_history_is_rejected(prices):
    with pytest.raises(ValueError):
        fit_elasticity(prices, [1] * len(prices))
