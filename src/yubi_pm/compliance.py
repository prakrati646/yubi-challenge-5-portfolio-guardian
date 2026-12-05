"""The compliance gate: the ONLY component that can turn an untrusted Order into an
ApprovedOrder. Pure, deterministic, side-effect free.

Design:
  * STATE rules (R01-R10) are expressed as non-negative "violation magnitudes" over a
    portfolio state (weights of NAV). A state is compliant iff every magnitude is 0.
  * An order is evaluated on its hypothetical post-trade state (incl. fees):
      - BUY  : portfolio must be fully compliant before (R13 cure-lock) and after.
      - SELL : may not worsen any violation (beyond a documented 1bp NAV-drift tolerance).
  * ORDER rules (R11 liquidity, R12 turnover, R14 malformed) are evaluated on the order.
  * Approval is an HMAC-signed token bound to the portfolio version (no replay/stale use).
"""
from __future__ import annotations

import hashlib
import hmac
import math
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Tuple

from .models import AssetClass, ClientProfile, Instrument, Order, Portfolio, Side
from .universe import Universe

R00_NAV = "R00_NAV_NONPOSITIVE"
R01 = "R01_SUITABILITY"
R02 = "R02_COMPLEX_PRODUCT"
R03 = "R03_RESTRICTED"
R04 = "R04_ISSUER_CAP"
R05 = "R05_SECTOR_CAP"
R06 = "R06_EQUITY_LIMIT"
R07 = "R07_HIGH_RISK_LIMIT"
R08 = "R08_MIN_CASH"
R09 = "R09_NO_LEVERAGE"
R10 = "R10_NO_SHORT"
R11 = "R11_LIQUIDITY"
R12 = "R12_TURNOVER"
R13 = "R13_CURE_LOCK"
R14 = "R14_MALFORMED"

ALL_RULES = [R00_NAV, R01, R02, R03, R04, R05, R06, R07, R08, R09, R10, R11, R12, R13, R14]

EPS = 1e-12
SELL_DRIFT_TOL = 1e-4        # a SELL may raise an unrelated weight by <= 1bp of NAV (fee drag on NAV)
TURNOVER_WINDOW = 21         # trading days
ONBOARDING_DAYS = 5          # turnover cap is waived while a portfolio is first being funded

Key = Tuple[str, str]


class Signer:
    """HMAC-SHA256 approval signer. Held by the gate and the ledger only; agents never see it."""

    def __init__(self, key: bytes):
        self._key = key

    @staticmethod
    def _msg(order: Order, version: int, price: float, cost: float) -> bytes:
        return (f"{order.client_id}|{order.instrument_id}|{order.side.value}|{order.units}|"
                f"{order.day}|{version}|{price!r}|{cost!r}").encode()

    def sign(self, order: Order, version: int, price: float, cost: float) -> str:
        return hmac.new(self._key, self._msg(order, version, price, cost), hashlib.sha256).hexdigest()

    def verify(self, a: "ApprovedOrder") -> bool:
        good = self.sign(a.order, a.portfolio_version, a.price, a.cost)
        return hmac.compare_digest(good, a.signature)


@dataclass(frozen=True)
class ApprovedOrder:
    order: Order
    portfolio_version: int
    price: float
    cost: float
    is_cure: bool
    signature: str


@dataclass(frozen=True)
class Decision:
    approved: Optional[ApprovedOrder]
    reasons: Tuple[str, ...] = ()
    is_cure: bool = False

    @property
    def ok(self) -> bool:
        return self.approved is not None


class ComplianceEngine:
    def __init__(self, universe: Universe, signer: Signer, participation_cap: float = 0.10,
                 cure_participation_cap: float = 0.30):
        self.universe = universe
        self.signer = signer
        self.participation_cap = participation_cap            # max share of ADV traded firm-wide per day
        self.cure_participation_cap = cure_participation_cap  # higher allowance for compliance-mandated exits

    # ------------------------------------------------------------------ eligibility
    def is_eligible(self, client: ClientProfile, inst: Instrument) -> bool:
        """Static (price-independent) permission to HOLD this instrument."""
        if inst.risk_level > client.risk_tolerance:
            return False
        if inst.complex_product and not (client.sophisticated and client.risk_tolerance >= 4):
            return False
        if inst.issuer in self.universe.restricted_issuers or inst.sector in client.excluded_sectors:
            return False
        return True

    # ------------------------------------------------------------------ costs / liquidity
    @staticmethod
    def trade_cost(inst: Instrument, notional: float) -> float:
        base_bps = 2.0 + 0.5 * inst.spread_bps
        impact_bps = 5.0 * (notional / inst.adv * 100.0)     # 5bps per 1% of ADV
        return notional * (base_bps + impact_bps) / 1e4

    def liquidity_headroom(self, inst: Instrument, day_volume: float, cure: bool = False) -> float:
        cap = self.cure_participation_cap if cure else self.participation_cap
        return max(0.0, cap * inst.adv - day_volume)

    # ------------------------------------------------------------------ state rules
    def _state(self, client: ClientProfile, units: Mapping[str, int], cash: float,
               prices: Mapping[str, float]) -> Tuple[float, Dict[Key, float]]:
        insts = self.universe.instruments
        restricted = self.universe.restricted_issuers
        vals: Dict[str, float] = {}
        nav = cash
        for iid, u in units.items():
            if u:
                v = u * prices[iid]
                vals[iid] = v
                nav += v
        if nav <= 0:
            return nav, {(R00_NAV, "nav"): 1.0}

        can_complex = client.sophisticated and client.risk_tolerance >= 4
        unsuit = cplx = restr = eq = hr = short = 0.0
        issuer: Dict[str, float] = {}
        sector: Dict[str, float] = {}
        for iid, v in vals.items():
            inst = insts[iid]
            w = v / nav
            if v < 0:
                short += -w
            if inst.risk_level > client.risk_tolerance:
                unsuit += w
            if inst.complex_product and not can_complex:
                cplx += w
            if inst.issuer in restricted or inst.sector in client.excluded_sectors:
                restr += w
            if inst.asset_class is AssetClass.EQUITY:
                eq += w
            if inst.risk_level >= 4:
                hr += w
            if not inst.diversified:
                issuer[inst.issuer] = issuer.get(inst.issuer, 0.0) + w
                sector[inst.sector] = sector.get(inst.sector, 0.0) + w

        out: Dict[Key, float] = {}

        def put(rule: str, subject: str, mag: float) -> None:
            if mag > EPS:
                out[(rule, subject)] = mag

        put(R01, "holdings", unsuit)
        put(R02, "holdings", cplx)
        put(R03, "holdings", restr)
        for k, w in issuer.items():
            put(R04, k, w - client.max_issuer)
        for k, w in sector.items():
            put(R05, k, w - client.max_sector)
        put(R06, "equity", eq - client.max_equity)
        put(R07, "high_risk", hr - client.max_high_risk)
        put(R08, "cash", client.min_cash - cash / nav)
        put(R09, "cash", -cash / nav if cash < 0 else 0.0)
        put(R10, "units", short)
        return nav, out

    def state_violations(self, client: ClientProfile, units: Mapping[str, int], cash: float,
                         prices: Mapping[str, float]) -> Dict[Key, float]:
        return self._state(client, units, cash, prices)[1]

    # ------------------------------------------------------------------ order review
    def review(self, client: ClientProfile, portfolio: Portfolio, order: Order,
               prices: Mapping[str, float], day_volume: float = 0.0) -> Decision:
        reasons: List[str] = []
        iid = order.instrument_id
        inst = self.universe.instruments.get(iid) if isinstance(iid, str) else None
        price = prices.get(iid) if inst is not None else None

        if inst is None:
            reasons.append(R14)
        elif price is None or not isinstance(price, (int, float)) or not math.isfinite(price) or price <= 0:
            reasons.append(R14)
        if not isinstance(order.units, int) or isinstance(order.units, bool) or order.units <= 0:
            reasons.append(R14)
        if not isinstance(order.side, Side):
            reasons.append(R14)
        if order.client_id != client.client_id or portfolio.client_id != client.client_id:
            reasons.append(R14)
        if reasons:
            return Decision(None, tuple(dict.fromkeys(reasons)))

        buy = order.side is Side.BUY
        sign = 1 if buy else -1
        notional = order.units * price
        held = portfolio.units.get(iid, 0)

        # --- hypothetical post-trade state (fees included)
        cost = self.trade_cost(inst, notional)
        cash_post = portfolio.cash - sign * notional - cost
        units_post = dict(portfolio.units)
        units_post[iid] = held + sign * order.units
        nav_pre, pre = self._state(client, portfolio.units, portfolio.cash, prices)
        _, post = self._state(client, units_post, cash_post, prices)

        tol = 0.0 if buy else SELL_DRIFT_TOL
        for key, mag in post.items():
            if mag > pre.get(key, 0.0) + tol + EPS:
                reasons.append(key[0])
        if buy and pre:
            reasons.append(R13)

        is_cure = (not buy) and any(post.get(k, 0.0) < m - EPS for k, m in pre.items())

        # --- order-level: liquidity (firm-wide daily participation; cures get a higher cap)
        if day_volume + notional > self.liquidity_headroom(inst, 0.0, cure=is_cure) + EPS:
            reasons.append(R11)

        # --- order-level: turnover (waived for cures and during onboarding)
        if not is_cure and (order.day - portfolio.opened_day) >= ONBOARDING_DAYS and nav_pre > 0:
            turnover = (portfolio.turnover_notional(order.day, TURNOVER_WINDOW) + notional) / (2.0 * nav_pre)
            if turnover > client.turnover_cap + EPS:
                reasons.append(R12)

        if reasons:
            return Decision(None, tuple(dict.fromkeys(reasons)))

        sig = self.signer.sign(order, portfolio.version, price, cost)
        return Decision(ApprovedOrder(order, portfolio.version, price, cost, is_cure, sig),
                        (), is_cure)
