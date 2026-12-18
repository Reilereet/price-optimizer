"""Рекомендация цены: оптимум по модели спроса плюс бизнес-ограничения.

Прибыль в день: π(p) = q(p) · (k·p − m), где q(p) = A·p^ε,
k -- доля цены, остающаяся продавцу, m -- себестоимость + логистика.
Из dπ/dp = 0 получается p* = m/k · ε/(1+ε) (при ε < −1).
Это правило Лернера с поправкой на процентные удержания маркетплейса.
Если учтён конкурент с чувствительностью η, вместо ε берётся ε + η.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .demand import ElasticityEstimate
from .economics import UnitCosts


@dataclass(frozen=True)
class Guardrails:
    min_margin: float = 0.10            # маржа не ниже 10% от цены
    max_step: float = 0.10              # за один раз цена меняется не больше чем на 10%
    max_premium: float | None = 0.15    # не дороже минимальной цены конкурента больше чем на 15%
    floor: float | None = None          # нижняя граница (например, рекомендованная цена бренда)
    ceiling: float | None = None
    rounding: str | None = "90"         # "90": цена оканчивается на 90; "10": кратна 10; None: до рубля


@dataclass
class Recommendation:
    price: float
    unconstrained: float | None
    reasons: list[str] = field(default_factory=list)
    expected_units: float | None = None
    expected_profit: float | None = None
    current_expected_profit: float | None = None


def optimal_price(costs: UnitCosts, elasticity: float) -> float:
    if elasticity >= -1:
        raise ValueError("при ε ≥ −1 прибыль растёт с ценой без предела: конечного оптимума нет")
    return costs.fixed / costs.keep_share * elasticity / (1 + elasticity)


def round_price(price: float, mode: str | None) -> float:
    if mode == "90":
        base = math.floor(price / 100) * 100
        candidates = [base - 10, base + 90, base + 190]
        return float(min((c for c in candidates if c > 0), key=lambda c: abs(c - price)))
    if mode == "10":
        return float(round(price / 10) * 10)
    return float(round(price))


def _round_within(price: float, mode: str | None, low: float, high: float, hard_low: float) -> float:
    """Округлить цену и по возможности остаться в коридоре [low, high].

    Минимальная маржа (hard_low) важнее «красивого» окончания и шага: если
    округление её ломает, берётся ближайшая красивая цена выше.
    """
    if mode is None:
        return float(round(price))
    unit = 100 if mode == "90" else 10
    offset = 90 if mode == "90" else 0
    k0 = math.floor((price - offset) / unit)
    candidates = [k * unit + offset for k in range(k0 - 2, k0 + 4) if k * unit + offset > 0]
    # допуск в пол-шага сетки: иначе при шаге 5% и сетке 100 ₽ цена может
    # навсегда застрять у границы (1990 + 5% = 2089,5 < 2090)
    tol = unit / 2
    inside = [c for c in candidates if low - tol <= c <= high + tol]
    pool = inside or [c for c in candidates if c >= hard_low] or candidates
    return float(min(pool, key=lambda c: abs(c - price)))


def recommend(costs: UnitCosts, est: ElasticityEstimate, current_price: float,
              competitor_price: float | None = None, guard: Guardrails = Guardrails()) -> Recommendation:
    reasons: list[str] = []
    eff = est.total if competitor_price else est.elasticity
    step = guard.max_step
    if eff < -1:
        unconstrained = optimal_price(costs, eff)
        target = unconstrained
        reasons.append(f"оптимум по модели спроса: {unconstrained:.0f} ₽ (эластичность {eff:.2f})")
        if not est.is_reliable:
            step = guard.max_step / 2
            reasons.append("оценка эластичности неуверенная (интервал задевает −1): шаг изменения вдвое меньше")
    else:
        unconstrained = None
        target = current_price * (1 + guard.max_step)
        reasons.append(f"по оценке спрос неэластичен (ε = {eff:.2f}): осторожно поднимаем цену на шаг")

    lo = costs.min_price_for_margin(guard.min_margin)
    if guard.floor:
        lo = max(lo, guard.floor)
    hi = guard.ceiling or math.inf
    if competitor_price and guard.max_premium is not None:
        cap = competitor_price * (1 + guard.max_premium)
        if cap < lo:
            reasons.append(f"конкурент слишком дёшев ({competitor_price:.0f} ₽): ниже {lo:.0f} ₽ опускаться нельзя из-за минимальной маржи")
        else:
            hi = min(hi, cap)

    clamped = min(max(target, lo), hi)
    if clamped > target:
        reasons.append(f"поднято до {clamped:.0f} ₽: минимальная маржа {guard.min_margin:.0%}" + (" и нижняя граница" if guard.floor else ""))
    elif clamped < target:
        reasons.append(f"ограничено {clamped:.0f} ₽: не дороже конкурента больше чем на {guard.max_premium:.0%}" if competitor_price else f"ограничено потолком {clamped:.0f} ₽")

    step_lo, step_hi = current_price * (1 - step), current_price * (1 + step)
    final = min(max(clamped, step_lo), step_hi)
    if final != clamped:
        reasons.append(f"изменение за раз не больше {step:.0%}: {current_price:.0f} → {final:.0f} ₽")

    final = _round_within(final, guard.rounding, max(lo, step_lo), min(hi, step_hi), lo)

    model = est.model()
    units = model.expected_units(final, competitor_price)
    current_units = model.expected_units(current_price, competitor_price)
    return Recommendation(final, unconstrained, reasons, units, units * costs.unit_profit(final),
                          current_units * costs.unit_profit(current_price))
