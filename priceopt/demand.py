"""Спрос с постоянной эластичностью и его оценка по истории продаж.

Модель: среднее число продаж в день  q = A · p^ε · (p / p_c)^η,
где ε -- собственная эластичность по цене, η -- чувствительность к цене
конкурента p_c (если она известна). Продажи за день -- счётные данные
с большим числом нулей, поэтому оценка идёт пуассоновской регрессией
с логарифмической связью, а не обычной регрессией по логарифмам
(log(0) не определён, а замена нуля на 0,5 искажает оценку).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import PoissonRegressor


@dataclass(frozen=True)
class DemandModel:
    scale: float          # A
    elasticity: float     # ε
    competitor_sens: float = 0.0  # η

    def expected_units(self, price: float, competitor_price: float | None = None) -> float:
        q = self.scale * price ** self.elasticity
        if competitor_price and self.competitor_sens:
            q *= (price / competitor_price) ** self.competitor_sens
        return q


@dataclass(frozen=True)
class ElasticityEstimate:
    elasticity: float
    competitor_sens: float
    scale: float
    ci_low: float | None = None   # 90% интервал для полной эластичности ε+η
    ci_high: float | None = None
    n_days: int = 0

    @property
    def total(self) -> float:
        """Полная эластичность ε+η: как продажи реагируют на свою цену при неизменной цене конкурента."""
        return self.elasticity + self.competitor_sens

    @property
    def is_elastic(self) -> bool:
        """Спрос эластичен (полная эластичность < -1): только тогда есть конечная оптимальная цена."""
        return self.total < -1

    @property
    def is_reliable(self) -> bool:
        """Весь 90% интервал полной эластичности левее -1: вывод «спрос эластичен» не случайность."""
        return self.ci_high is not None and self.ci_high < -1

    def model(self) -> DemandModel:
        return DemandModel(self.scale, self.elasticity, self.competitor_sens)


def _features(prices, competitor_prices, weekend=None):
    """Признаки регрессии: log p, log p_c (если известна) и флаг выходного дня (если передан).

    Модель q = A·p^ε·(p/p_c)^η = A·p^(ε+η)·p_c^(−η), поэтому коэффициент при
    log p -- это сразу «полная» эластичность ε+η, которая и нужна для цены, а при
    log p_c -- это −η. Флаг выходного убирает смещение: если цена случайно
    оказывается выше по выходным, а по выходным и так покупают больше, без
    этого флага регрессия приписала бы рост спроса цене.
    """
    cols = [np.log(np.asarray(prices, dtype=float))]
    if competitor_prices is not None:
        cols.append(np.log(np.asarray(competitor_prices, dtype=float)))
    if weekend is not None:
        cols.append(np.asarray(weekend, dtype=float))
    return np.column_stack(cols)


def fit_elasticity(prices, units, competitor_prices=None, weekend=None) -> tuple[float, float, float]:
    """Возвращает (ε, η, A). Для оценки нужна хоть какая-то вариация цены."""
    prices = np.asarray(prices, dtype=float)
    units = np.asarray(units, dtype=float)
    if len(prices) < 7:
        raise ValueError("слишком мало дней истории: нужно хотя бы 7")
    if np.ptp(np.log(prices)) < 1e-6:
        raise ValueError("цена в истории не менялась: эластичность оценить нельзя")
    X = _features(prices, competitor_prices, weekend)
    # Центрируем признаки: логарифмы цен около 7–8 и почти не меняются, без
    # центрирования задача плохо обусловлена и решатель останавливается раньше времени.
    center = X.mean(axis=0)
    reg = PoissonRegressor(alpha=1e-8, max_iter=1000, tol=1e-8).fit(X - center, units)
    total = float(reg.coef_[0])                        # ε + η
    eta = -float(reg.coef_[1]) if competitor_prices is not None else 0.0
    # масштаб A -- для будней (флаг выходного = 0)
    k = 2 if competitor_prices is not None else 1
    log_scale = float(reg.intercept_ - reg.coef_[:k] @ center[:k] - (reg.coef_[k] * center[k] if weekend is not None else 0.0))
    return total - eta, eta, float(np.exp(log_scale))


def estimate_elasticity(prices, units, competitor_prices=None, weekend=None, n_boot: int = 200, seed: int = 0) -> ElasticityEstimate:
    """Оценка эластичности с 90% доверительным интервалом бутстрепом по дням."""
    eps, eta, scale = fit_elasticity(prices, units, competitor_prices, weekend)
    rng = np.random.default_rng(seed)
    prices = np.asarray(prices, dtype=float)
    units = np.asarray(units, dtype=float)
    comp = None if competitor_prices is None else np.asarray(competitor_prices, dtype=float)
    wknd = None if weekend is None else np.asarray(weekend, dtype=float)
    boot = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(prices), len(prices))
        try:
            e, h, _ = fit_elasticity(prices[idx], units[idx], None if comp is None else comp[idx],
                                     None if wknd is None else wknd[idx])
            boot.append(e + h)  # интервал строится для полной эластичности ε+η
        except ValueError:
            continue  # в выборке не оказалось вариации цены
    lo, hi = (np.percentile(boot, [5, 95]) if len(boot) >= 20 else (None, None))
    return ElasticityEstimate(eps, eta, scale, None if lo is None else float(lo), None if hi is None else float(hi), len(prices))
