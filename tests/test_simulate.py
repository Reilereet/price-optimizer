import numpy as np

from priceopt.simulate import Scenario, backtest

SC = Scenario(days=80)


def test_backtest_is_reproducible():
    a = [r.total_profit for r in backtest(SC, seed=3)]
    b = [r.total_profit for r in backtest(SC, seed=3)]
    assert a == b


def test_optimizer_beats_simple_rules_on_average():
    totals = {}
    for seed in range(5):
        for run in backtest(SC, seed=seed):
            totals.setdefault(run.strategy, []).append(run.total_profit)
    mean = {k: np.mean(v) for k, v in totals.items()}
    fixed, undercut, opt, oracle = (mean[k] for k in totals)  # порядок стратегий фиксирован
    assert opt > fixed and opt > undercut
    assert oracle >= opt * 0.97  # «знающая» стратегия -- верхняя планка
