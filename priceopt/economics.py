"""Юнит-экономика товара на маркетплейсе.

С каждой продажи маркетплейс удерживает комиссию и эквайринг (доли от цены),
продавец платит логистику (фиксированно за единицу) и несёт себестоимость.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class UnitCosts:
    cost: float              # себестоимость единицы, ₽
    logistics: float = 0.0   # логистика за единицу, ₽
    commission: float = 0.17  # комиссия маркетплейса, доля от цены
    acquiring: float = 0.015  # эквайринг и прочие проценты, доля от цены

    def __post_init__(self):
        if self.cost < 0 or self.logistics < 0:
            raise ValueError("себестоимость и логистика не могут быть отрицательными")
        if not 0 <= self.commission + self.acquiring < 1:
            raise ValueError("сумма процентных удержаний должна быть в диапазоне [0, 1)")

    @property
    def keep_share(self) -> float:
        """Какая доля цены остаётся продавцу после процентных удержаний (k)."""
        return 1 - self.commission - self.acquiring

    @property
    def fixed(self) -> float:
        """Фиксированные затраты на единицу (m): себестоимость + логистика."""
        return self.cost + self.logistics

    def unit_profit(self, price: float) -> float:
        return price * self.keep_share - self.fixed

    def margin(self, price: float) -> float:
        """Маржа: прибыль с единицы как доля цены."""
        return self.unit_profit(price) / price if price > 0 else float("-inf")

    def break_even(self) -> float:
        """Цена, при которой прибыль с единицы равна нулю."""
        return self.fixed / self.keep_share

    def min_price_for_margin(self, min_margin: float) -> float:
        """Минимальная цена, при которой маржа не ниже min_margin."""
        if min_margin >= self.keep_share:
            raise ValueError("такую маржу нельзя получить при этих удержаниях")
        return self.fixed / (self.keep_share - min_margin)
