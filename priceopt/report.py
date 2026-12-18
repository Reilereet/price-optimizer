"""График бэктеста: накопленная прибыль стратегий и цены против цены конкурента."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .simulate import Scenario, backtest, competitor_path  # noqa: E402

COLORS = ["#9aa4b2", "#f0a35c", "#4f46e5", "#1b9e77"]


def backtest_chart(path: str, sc: Scenario = Scenario(), seed: int = 0) -> None:
    runs = backtest(sc, seed=seed)
    comp = competitor_path(sc, np.random.default_rng(seed))[sc.history_days:]
    days = np.arange(sc.history_days, sc.days)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2), dpi=110)
    for run, color in zip(runs, COLORS):
        ax1.plot(days, np.cumsum(run.profit) / 1000, label=run.strategy, color=color, lw=2)
        ax2.plot(days, run.prices, color=color, lw=1.6)
    ax2.plot(days, comp, color="#c0362c", lw=1.2, ls="--", label="цена конкурента")
    ax1.set_title("Накопленная прибыль, тыс. ₽")
    ax2.set_title("Цена, ₽")
    ax1.set_xlabel("день")
    ax2.set_xlabel("день")
    ax1.legend(fontsize=8, frameon=False)
    ax2.legend(fontsize=8, frameon=False, loc="lower left")
    for ax in (ax1, ax2):
        ax.grid(alpha=.25)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
