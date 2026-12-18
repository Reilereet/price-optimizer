"""Оптимизатор цен из командной строки.

    python cli.py recommend data/sample_history.csv --cost 1100 --logistics 90 --current-price 1990 --competitor 1990
    python cli.py backtest --seeds 20 --chart docs/backtest.png
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from priceopt.demand import estimate_elasticity
from priceopt.economics import UnitCosts
from priceopt.optimizer import Guardrails, recommend

rub = lambda x: f"{x:,.0f} ₽".replace(",", " ")  # noqa: E731


def read_history(path: Path):
    prices, units, comp, weekend = [], [], [], []
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            prices.append(float(row["price"]))
            units.append(int(row["units"]))
            if row.get("competitor_price"):
                comp.append(float(row["competitor_price"]))
            if row.get("weekend") is not None:
                weekend.append(row["weekend"].strip() in ("1", "true", "да"))
    return prices, units, (comp if len(comp) == len(prices) else None), (weekend if len(weekend) == len(prices) else None)


def cmd_recommend(a) -> int:
    costs = UnitCosts(a.cost, a.logistics, a.commission, a.acquiring)
    prices, units, comp, weekend = read_history(Path(a.history))
    est = estimate_elasticity(prices, units, comp, weekend, n_boot=300)
    guard = Guardrails(min_margin=a.min_margin, max_step=a.max_step, max_premium=a.max_premium)
    rec = recommend(costs, est, a.current_price, a.competitor, guard)
    ci = f"[{est.ci_low:.2f}; {est.ci_high:.2f}]" if est.ci_low is not None else "не оценён"
    verdict = "надёжно эластичен" if est.is_reliable else ("эластичен, но оценка неуверенная" if est.is_elastic else "по оценке неэластичен")
    print(f"История: {len(prices)} дней, {sum(units)} продаж")
    print(f"Эластичность спроса: {est.total:.2f}, 90% интервал {ci} — {verdict}")
    print(f"Безубыточная цена: {rub(costs.break_even())}; минимум при марже {a.min_margin:.0%}: {rub(costs.min_price_for_margin(a.min_margin))}")
    for r in rec.reasons:
        print(f"  · {r}")
    print(f"Рекомендованная цена: {rub(rec.price)} (сейчас {rub(a.current_price)})")
    if rec.expected_profit is not None:
        change = rec.expected_profit / rec.current_expected_profit - 1 if rec.current_expected_profit > 0 else float("nan")
        print(f"Ожидаемая прибыль в будний день по модели: {rub(rec.current_expected_profit)} → {rub(rec.expected_profit)} ({change:+.1%})")
    return 0


def cmd_backtest(a) -> int:
    from priceopt.simulate import Scenario, compare
    res = compare(Scenario(), seeds=range(a.seeds))
    print(f"{'Стратегия':45s} {'прибыль за 99 дней':>18s}  прирост к наценке 60%")
    for name, v in res.items():
        print(f"{name:45s} {rub(v['mean_profit']):>18s}  {v['uplift']:+.1%} ± {v['uplift_ci']:.1%}")
    if a.chart:
        from priceopt.report import backtest_chart
        backtest_chart(a.chart)
        print(f"График: {a.chart}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Оптимизатор цен для продавца маркетплейса")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("recommend", help="рекомендовать цену по истории продаж")
    r.add_argument("history", help="CSV: date,price,units[,competitor_price][,weekend]")
    r.add_argument("--cost", type=float, required=True)
    r.add_argument("--logistics", type=float, default=0.0)
    r.add_argument("--commission", type=float, default=0.17)
    r.add_argument("--acquiring", type=float, default=0.015)
    r.add_argument("--current-price", type=float, required=True)
    r.add_argument("--competitor", type=float, default=None, help="текущая минимальная цена конкурента")
    r.add_argument("--min-margin", type=float, default=0.10)
    r.add_argument("--max-step", type=float, default=0.10)
    r.add_argument("--max-premium", type=float, default=0.15)
    r.set_defaults(func=cmd_recommend)
    b = sub.add_parser("backtest", help="сравнить стратегии на синтетическом рынке")
    b.add_argument("--seeds", type=int, default=20)
    b.add_argument("--chart", default=None)
    b.set_defaults(func=cmd_backtest)
    a = p.parse_args(argv)
    try:
        return a.func(a)
    except ValueError as e:
        print(f"Ошибка: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
