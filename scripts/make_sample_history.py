"""Синтетическая история продаж для примера: 60 дней, цена колеблется вокруг 1990 ₽ (seed 7)."""
import csv
from datetime import date, timedelta
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from priceopt.simulate import Scenario, competitor_path  # noqa: E402

sc = Scenario()
rng = np.random.default_rng(7)
comp = competitor_path(sc, rng)
demand = sc.demand()
start = date(2026, 10, 18)
out = Path(__file__).resolve().parent.parent / "data" / "sample_history.csv"
with out.open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["date", "price", "units", "competitor_price", "weekend"])
    for d in range(60):
        day = start + timedelta(days=d)
        price = round(sc.p0 * float(np.exp(rng.normal(0, 0.06))) / 10) * 10
        weekend = day.weekday() >= 5
        units = int(rng.poisson(demand.expected_units(price, comp[d]) * (1.2 if weekend else 1.0)))
        w.writerow([day.isoformat(), price, units, round(comp[d]), int(weekend)])
print(out)
