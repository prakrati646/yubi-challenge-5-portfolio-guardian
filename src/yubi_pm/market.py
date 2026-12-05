"""Seeded synthetic market: market factor + sector factors + idiosyncratic noise,
two-state volatility regime, and a scripted crash. Deterministic for a given seed."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .universe import SECTORS, Universe

SIGMA_MKT_DAILY = 0.0085
SIGMA_SECTOR_DAILY = 0.007


@dataclass
class Market:
    prices: np.ndarray    # shape (days + 1, N); row t = close of day t
    regimes: np.ndarray   # shape (days + 1,), 1 = stress


def simulate_market(universe: Universe, days: int, seed: int,
                    crash_day: Optional[int] = 250, crash_size: float = -0.07) -> Market:
    rng = np.random.default_rng(seed)
    n = len(universe.order)
    T = days + 1

    # two-state Markov regime
    regimes = np.zeros(T, dtype=np.int8)
    for t in range(1, T):
        p = 0.06 if regimes[t - 1] else 0.010
        regimes[t] = (1 - regimes[t - 1]) if rng.random() < p else regimes[t - 1]
    if crash_day is not None and crash_day < T:
        regimes[crash_day:crash_day + 20] = 1

    f_mkt = rng.standard_normal(T)
    f_sec = rng.standard_normal((T, len(SECTORS)))
    eps = rng.standard_normal((T, n))

    mult = np.where(regimes == 1, 2.0, 1.0)
    market_ret = f_mkt * SIGMA_MKT_DAILY * mult - 0.0015 * regimes
    if crash_day is not None and crash_day < T:
        market_ret[crash_day] = crash_size
    sec_ret = f_sec * SIGMA_SECTOR_DAILY * mult[:, None]

    rets = np.zeros((T, n))
    for iid in universe.order:
        k = universe.index[iid]
        p = universe.params[iid]
        sig_d = p.sigma / np.sqrt(252)
        sys_var = (p.beta * SIGMA_MKT_DAILY) ** 2 + (SIGMA_SECTOR_DAILY ** 2 if p.sector else 0.0)
        idio = np.sqrt(max(sig_d ** 2 - sys_var, (0.25 * sig_d) ** 2))
        r = p.mu / 252 + p.beta * market_ret + idio * np.where(regimes == 1, 1.3, 1.0) * eps[:, k]
        if p.sector:
            r = r + sec_ret[:, SECTORS.index(p.sector)]
        rets[:, k] = r
    rets[0, :] = 0.0
    rets = np.clip(rets, -0.5, 0.5)

    start = 100.0 + 10.0 * (np.arange(n) % 7)
    prices = start * np.cumprod(1.0 + rets, axis=0)
    return Market(prices=np.maximum(prices, 0.01), regimes=regimes)
