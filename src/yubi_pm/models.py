"""Core domain types. Everything here is plain data; no business rules."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Deque, Dict, Tuple


class AssetClass(str, Enum):
    EQUITY = "EQUITY"
    GOV_BOND = "GOV_BOND"
    IG_CREDIT = "IG_CREDIT"
    HY_CREDIT = "HY_CREDIT"
    COMMODITY = "COMMODITY"
    CRYPTO = "CRYPTO"


class Side(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


@dataclass(frozen=True)
class Instrument:
    id: str
    asset_class: AssetClass
    sector: str
    issuer: str
    risk_level: int            # 1 (safest) .. 5 (riskiest); must be <= client tolerance to hold
    adv: float                 # average daily traded notional (currency units)
    spread_bps: float          # full bid/ask spread proxy
    complex_product: bool = False
    diversified: bool = False  # funds / sovereigns: exempt from single-issuer & sector caps


@dataclass(frozen=True)
class ClientProfile:
    """KYC / suitability profile. Limits are HARD limits enforced by the gate."""
    client_id: str
    risk_tolerance: int                 # 1..5
    sophisticated: bool                 # may hold complex products (also needs tolerance >= 4)
    excluded_sectors: frozenset         # e.g. ESG / religious exclusions
    max_issuer: float                   # max weight per issuer (non-diversified)
    max_sector: float                   # max weight per sector (non-diversified)
    max_equity: float                   # max total equity weight
    max_high_risk: float                # max weight in instruments with risk_level >= 4
    min_cash: float                     # liquidity buffer (weight of NAV)
    turnover_cap: float                 # max one-way turnover per rolling 21 days
    initial_capital: float
    monthly_contribution: float = 0.0


@dataclass(frozen=True)
class Order:
    """An *untrusted proposal*. Nothing in the system trusts an Order."""
    client_id: str
    instrument_id: str
    side: Side
    units: int
    day: int
    origin: str = "unknown"


@dataclass
class Portfolio:
    client_id: str
    cash: float
    opened_day: int = 0
    units: Dict[str, int] = field(default_factory=dict)
    version: int = 0
    trades: Deque[Tuple[int, float]] = field(default_factory=deque)  # (day, notional)

    def nav(self, prices) -> float:
        return self.cash + sum(u * prices[i] for i, u in self.units.items() if u)

    def turnover_notional(self, day: int, window: int) -> float:
        return sum(n for d, n in self.trades if day - d < window)
