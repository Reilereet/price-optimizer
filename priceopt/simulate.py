"""Бэктест стратегий ценообразования на синтетическом рынке.

«Истинный» спрос известен только симулятору: q = A·p^ε·(p/p_c)^η, плюс
выходные (+20%) и пуассоновский шум. Цена конкурента гуляет и иногда
проваливается в акции. Все стратегии видят одну и ту же историю
первых дней, дальше каждая живёт со своими ценами и своими продажами.
Оптимизатор не знает истинного спроса: раз в неделю переоценивает его по
тому, что сам наблюдал, и чуть-чуть варьирует цену, чтобы было на чём учиться.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .demand import DemandModel, ElasticityEstimate, estimate_elasticity
from .economics import UnitCosts
from .optimizer import Guardrails, optimal_price, recommend, round_price


@dataclass(frozen=True)
class Scenario:
    name: str = "Перчатки мото"
    costs: UnitCosts = UnitCosts(cost=1100, logistics=90, commission=0.17, acquiring=0.015)
    elasticity: float = -1.6         # собственная эластичность
    competitor_sens: float = -1.2    # чувствительность к превышению цены конкурента
    p0: float = 1990                 # цена до начала эксперимента
    units_at_p0: float = 6.0         # продаж в день при p0 и равной цене конкурента
    competitor_base: float = 1990
    days: int = 120
    history_days: int = 21

    def demand(self) -> DemandModel:
        scale = self.units_at_p0 / self.p0 ** self.elasticity
        return DemandModel(scale, self.elasticity, self.competitor_sens)


@dataclass
class Run:
    strategy: str
    prices: list[float] = field(default_factory=list)
    units: list[int] = field(default_factory=list)
    profit: list[float] = field(default_factory=list)

    @property
    def total_profit(self) -> float:
        return float(sum(self.profit))

    @property
    def total_revenue(self) -> float:
        return float(sum(p * u for p, u in zip(self.prices, self.units)))


def competitor_path(sc: Scenario, rng) -> np.ndarray:
    path, level, promo = [], sc.competitor_base, 0
    for _ in range(sc.days):
        level *= float(np.exp(rng.normal(0, 0.01)))
        level = min(max(level, sc.competitor_base * 0.85), sc.competitor_base * 1.15)
        if promo == 0 and rng.random() < 0.05:
            promo = 3
        price = level * (0.85 if promo else 1.0)
        promo = max(promo - 1, 0)
        path.append(round(price, 2))
    return np.array(path)


def _sell(sc, demand, price, comp, day, rng) -> int:
    season = 1.2 if day % 7 in (5, 6) else 1.0
    return int(rng.poisson(demand.expected_units(price, comp) * season))


# --- стратегии: (день, история) -> цена -------------------------------------------------

def fixed_markup(markup=1.6):
    def rule(sc, day, comp, hist, rng):
        return round_price(sc.costs.cost * markup, "90")
    return "Наценка 60% к себестоимости", rule


def undercut(discount=0.01, min_margin=0.10):
    def rule(sc, day, comp, hist, rng):
        floor = sc.costs.min_price_for_margin(min_margin)
        price = round_price(max(comp * (1 - discount), floor), "10")
        return price if price >= floor else float(math.ceil(floor / 10) * 10)  # округление не ломает маржу
    return "Дешевле конкурента на 1%", rule


def optimizer(guard=Guardrails(), every=7, explore=0.03, n_boot=40):
    state = {"est": None, "base": None}

    def rule(sc, day, comp, hist, rng):
        if state["base"] is None:
            state["base"] = hist["prices"][-1]
        if day % every == 0:
            try:
                weekend = [d % 7 in (5, 6) for d in range(len(hist["prices"]))]
                state["est"] = estimate_elasticity(hist["prices"], hist["units"], hist["comp"], weekend,
                                                   n_boot=n_boot, seed=day)
            except ValueError:
                pass
        if state["est"] is not None:
            rec = recommend(sc.costs, state["est"], state["base"], comp, guard)
            state["base"] = rec.price
        # небольшая вариация цены вокруг рекомендованной: без неё эластичность нечем оценивать
        return round(state["base"] * (1 + rng.uniform(-explore, explore)), 2)
    return "Оптимизатор (оценка спроса + ограничения)", rule


def oracle(guard=Guardrails(max_step=1.0)):
    def rule(sc, day, comp, hist, rng):
        est = ElasticityEstimate(sc.elasticity, sc.competitor_sens, sc.demand().scale, -9, -9)
        return recommend(sc.costs, est, comp, comp, guard).price
    return "Знает истинный спрос (потолок)", rule


def backtest(sc: Scenario = Scenario(), seed: int = 0, strategies=None) -> list[Run]:
    rng = np.random.default_rng(seed)
    demand = sc.demand()
    comp = competitor_path(sc, rng)
    # общая история: цена колебалась вокруг p0 (обычные скидки и акции продавца)
    h_prices = [round(sc.p0 * float(np.exp(rng.normal(0, 0.05))), 2) for _ in range(sc.history_days)]
    h_units = [_sell(sc, demand, p, comp[d], d, rng) for d, p in enumerate(h_prices)]
    strategies = strategies or [fixed_markup(), undercut(), optimizer(), oracle()]
    runs = []
    for i, (name, rule) in enumerate(strategies):
        srng = np.random.default_rng([seed, i])  # у каждой стратегии свой, но воспроизводимый шум
        hist = {"prices": list(h_prices), "units": list(h_units), "comp": list(comp[: sc.history_days])}
        run = Run(name)
        for day in range(sc.history_days, sc.days):
            price = rule(sc, day, comp[day], hist, srng)
            units = _sell(sc, demand, price, comp[day], day, srng)
            hist["prices"].append(price)
            hist["units"].append(units)
            hist["comp"].append(comp[day])
            run.prices.append(price)
            run.units.append(units)
            run.profit.append(units * sc.costs.unit_profit(price))
        runs.append(run)
    return runs


def compare(sc: Scenario = Scenario(), seeds=range(20)) -> dict[str, dict]:
    """Средняя прибыль по стратегиям на многих запусках и прирост к «наценке 60%» с 95% интервалом."""
    totals: dict[str, list[float]] = {}
    for s in seeds:
        for run in backtest(sc, seed=s):
            totals.setdefault(run.strategy, []).append(run.total_profit)
    base = np.array(next(iter(totals.values())))
    out = {}
    for name, vals in totals.items():
        v = np.array(vals)
        uplift = v / base - 1
        half = 1.96 * uplift.std(ddof=1) / np.sqrt(len(uplift)) if len(uplift) > 1 else 0.0
        out[name] = {"mean_profit": float(v.mean()), "uplift": float(uplift.mean()), "uplift_ci": float(half)}
    return out
