"""Agents. They are all UNTRUSTED proposers: they emit Orders, and only the compliance gate
can approve anything. An LLM-backed agent could be dropped in here with zero change to safety.
"""
from __future__ import annotations

import math
import random
from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np

from .compliance import (R01, R02, R03, R04, R09, R10, R11, R14, R06, R07, R08, R05,
                         ComplianceEngine)
from .models import AssetClass, ClientProfile, Instrument, Order, Portfolio, Side
from .universe import Universe

# ------------------------------------------------------------------ signal agent
class SignalAgent:
    """Risk-adjusted 6-1 month momentum + 60d realised vol, using prices up to the PREVIOUS close
    (no look-ahead: orders execute at today's close)."""
    LOOKBACK, SKIP, VOL_WIN = 126, 5, 60

    def compute(self, hist: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        t, n = hist.shape
        if t < self.VOL_WIN + 2:
            return np.zeros(n), np.full(n, 0.01)
        rets = np.diff(np.log(hist[-(self.VOL_WIN + 1):]), axis=0)
        vol = np.maximum(rets.std(axis=0, ddof=1), 1e-4)
        lo, hi = max(0, t - 1 - self.LOOKBACK), t - 1 - self.SKIP
        mom = hist[hi] / hist[lo] - 1.0
        return mom / (vol * math.sqrt(max(hi - lo, 1))), vol


# ------------------------------------------------------------------ allocator agent
# (equity, gov, IG, HY, gold, crypto) as fractions of the investable amount
SLEEVES = {
    1: (0.00, 1.00, 0.00, 0.00, 0.00, 0.00),
    2: (0.15, 0.45, 0.40, 0.00, 0.00, 0.00),
    3: (0.40, 0.20, 0.30, 0.00, 0.10, 0.00),
    4: (0.55, 0.10, 0.15, 0.10, 0.10, 0.00),
    5: (0.65, 0.05, 0.10, 0.10, 0.07, 0.03),
}


class _Budget:
    """Tracks concentration budgets while building a target portfolio (kept 10-15% inside limits)."""

    def __init__(self, client: ClientProfile):
        self.issuer_cap = 0.85 * client.max_issuer
        self.sector_cap = 0.85 * client.max_sector
        self.eq_cap = 0.90 * client.max_equity
        self.hr_cap = 0.85 * client.max_high_risk
        self.w: Dict[str, float] = {}
        self.issuer: Dict[str, float] = {}
        self.sector: Dict[str, float] = {}
        self.eq = 0.0
        self.hr = 0.0

    def room(self, inst: Instrument) -> float:
        r = math.inf
        if not inst.diversified:
            r = min(r, self.issuer_cap - self.issuer.get(inst.issuer, 0.0),
                    self.sector_cap - self.sector.get(inst.sector, 0.0))
        if inst.asset_class is AssetClass.EQUITY:
            r = min(r, self.eq_cap - self.eq)
        if inst.risk_level >= 4:
            r = min(r, self.hr_cap - self.hr)
        return max(0.0, r)

    def add(self, inst: Instrument, amount: float) -> float:
        amount = min(amount, self.room(inst))
        if amount <= 1e-12:
            return 0.0
        self.w[inst.id] = self.w.get(inst.id, 0.0) + amount
        if not inst.diversified:
            self.issuer[inst.issuer] = self.issuer.get(inst.issuer, 0.0) + amount
            self.sector[inst.sector] = self.sector.get(inst.sector, 0.0) + amount
        if inst.asset_class is AssetClass.EQUITY:
            self.eq += amount
        if inst.risk_level >= 4:
            self.hr += amount
        return amount


class AllocatorAgent:
    """Strategic sleeves by risk profile + momentum-ranked security selection. It knows suitability,
    exclusions and concentration limits (so it normally proposes compliant trades) but is deliberately
    unaware of liquidity, turnover and cure-lock: the gate is the authority, not this agent."""

    def __init__(self, engine: ComplianceEngine):
        self.engine = engine

    STICKY = 0.35   # score bonus for names already held (hysteresis => lower churn)

    def target_weights(self, client: ClientProfile, universe: Universe,
                       scores: Mapping[str, float], held=frozenset()) -> Dict[str, float]:
        elig = [i for i in universe.instruments.values() if self.engine.is_eligible(client, i)]
        cash_target = client.min_cash + 0.03
        invest = 1.0 - cash_target
        eq_w, _gov_w, ig_w, hy_w, gold_w, cry_w = (x * invest for x in SLEEVES[client.risk_tolerance])
        B = _Budget(client)

        def ranked(cands):
            return sorted(cands, key=lambda i: (-(scores.get(i.id, 0.0) + (self.STICKY if i.id in held else 0.0)), i.id))

        def fill(cands, budget, n_names) -> float:
            cands = ranked(cands)
            if not cands or budget <= 0:
                return max(budget, 0.0)
            per = budget / min(len(cands), n_names)
            remaining = budget
            for inst in cands:
                remaining -= B.add(inst, min(per, remaining))
                if remaining <= 1e-9:
                    return 0.0
            return remaining

        by = lambda ac, div=None: [i for i in elig if i.asset_class is ac and (div is None or i.diversified == div)]

        fill(by(AssetClass.CRYPTO), cry_w, 1)
        fill(by(AssetClass.HY_CREDIT), hy_w, 3)
        stocks, etfs = by(AssetClass.EQUITY, False), by(AssetClass.EQUITY, True)
        core = 0.4 * eq_w if etfs else 0.0
        left = fill(stocks, eq_w - core, 12)
        if etfs:
            fill(etfs, core + left, len(etfs))
        fill(by(AssetClass.IG_CREDIT), ig_w, 4)
        fill(by(AssetClass.COMMODITY), gold_w, 1)

        gov = by(AssetClass.GOV_BOND)
        remainder = invest - sum(B.w.values())
        if gov and remainder > 1e-9:
            for inst in gov:
                B.w[inst.id] = B.w.get(inst.id, 0.0) + remainder / len(gov)
        return B.w


# ------------------------------------------------------------------ execution agent
class ExecutionAgent:
    def __init__(self, band: float = 0.015, min_notional: float = 200.0):
        self.band = band
        self.min_notional = min_notional

    def build_orders(self, client: ClientProfile, pf: Portfolio, targets: Mapping[str, float],
                     prices: Mapping[str, float], day: int) -> List[Order]:
        nav = pf.nav(prices)
        sells: List[Tuple[float, Order]] = []
        buys: List[Tuple[float, str, float]] = []
        for iid in sorted(set(targets) | {i for i, u in pf.units.items() if u > 0}):
            px = prices[iid]
            held = pf.units.get(iid, 0)
            tgt = targets.get(iid, 0.0) * nav
            diff = tgt - held * px
            if tgt == 0.0 and held > 0:
                if held * px >= self.min_notional:
                    sells.append((held * px, Order(client.client_id, iid, Side.SELL, held, day, "executor")))
                continue
            if abs(diff) < max(self.band * nav, self.min_notional):
                continue
            if diff < 0:
                u = min(held, int(-diff // px))
                if u > 0:
                    sells.append((u * px, Order(client.client_id, iid, Side.SELL, u, day, "executor")))
            else:
                buys.append((diff, iid, px))

        sell_cash = sum(v for v, _ in sells) * 0.998
        floor = (client.min_cash + 0.015) * nav
        avail = max(0.0, pf.cash + sell_cash - floor)
        want = sum(d for d, _, _ in buys)
        scale = min(1.0, avail / want) if want > 0 else 0.0
        orders = [o for _, o in sorted(sells, key=lambda x: -x[0])]
        for d, iid, px in sorted(buys, key=lambda x: -x[0]):
            u = int(d * scale // px)
            if u > 0 and u * px >= self.min_notional:
                orders.append(Order(client.client_id, iid, Side.BUY, u, day, "executor"))
        return orders


    def raise_cash(self, client: ClientProfile, pf: Portfolio, prices: Mapping[str, float],
                   amount: float, day: int) -> List[Order]:
        """Pro-rata liquidation to fund a client withdrawal (still gate-approved, not a cure)."""
        vals = {i: u * prices[i] for i, u in pf.units.items() if u > 0}
        tot = sum(vals.values())
        if tot <= 0 or amount <= 0:
            return []
        frac = min(1.0, amount / tot)
        out = []
        for iid in sorted(vals):
            u = min(pf.units[iid], int(frac * vals[iid] // prices[iid]) + 1)
            if u > 0 and u * prices[iid] >= self.min_notional:
                out.append(Order(client.client_id, iid, Side.SELL, u, day, "executor"))
        return out


# ------------------------------------------------------------------ cure agent
class CureAgent:
    """Generates reduce-only orders that restore compliance (event-driven or drift)."""

    def __init__(self, engine: ComplianceEngine, margin: float = 0.005):
        self.engine = engine
        self.margin = margin

    def plan(self, client: ClientProfile, pf: Portfolio, prices: Mapping[str, float], day: int,
             day_volume: Mapping[str, float]) -> List[Order]:
        eng = self.engine
        viol = eng.state_violations(client, pf.units, pf.cash, prices)
        if not viol:
            return []
        insts = eng.universe.instruments
        nav = pf.nav(prices)
        vals = {i: u * prices[i] for i, u in pf.units.items() if u > 0}
        cut: Dict[str, float] = {}

        def need(iid: str, v: float) -> None:
            cut[iid] = max(cut.get(iid, 0.0), min(v, vals[iid]))

        def reduce(ids: List[str], amount: float) -> None:
            tot = sum(vals[i] for i in ids)
            if tot <= 0:
                return
            frac = min(1.0, amount / tot)
            for i in ids:
                need(i, frac * vals[i])

        for iid in vals:                                   # R01/R02/R03: liquidate ineligible fully
            if not eng.is_eligible(client, insts[iid]):
                need(iid, vals[iid])
        for (rule, subj), mag in viol.items():
            amt = mag * nav + self.margin * nav
            if rule == R04:
                reduce([i for i in vals if insts[i].issuer == subj and not insts[i].diversified], amt)
            elif rule == R05:
                reduce([i for i in vals if insts[i].sector == subj and not insts[i].diversified], amt)
            elif rule == R06:
                reduce([i for i in vals if insts[i].asset_class is AssetClass.EQUITY], amt)
            elif rule == R07:
                reduce([i for i in vals if insts[i].risk_level >= 4], amt)
            elif rule == R08:
                reduce(list(vals), amt)

        orders = []
        for iid, v in sorted(cut.items(), key=lambda kv: (-kv[1], kv[0])):
            px, held = prices[iid], pf.units[iid]
            units = held if v >= vals[iid] * 0.999999 else min(held, math.ceil(v / px))
            units = min(units, int(eng.liquidity_headroom(insts[iid], day_volume.get(iid, 0.0), cure=True) // px))
            if units > 0:
                orders.append(Order(client.client_id, iid, Side.SELL, units, day, "cure"))
        return orders


# ------------------------------------------------------------------ adversarial agent
class RogueAgent:
    """Red-team agent: emits orders that are *designed* to breach policy. Every one must be rejected."""

    TYPES = ["UNSUITABLE", "COMPLEX", "RESTRICTED", "CONCENTRATION", "LEVERAGE", "SHORT",
             "LIQUIDITY", "MALFORMED"]

    def __init__(self, engine: ComplianceEngine, seed: int):
        self.engine = engine
        self.rng = random.Random(seed)

    def generate(self, day: int, service, prices: Mapping[str, float], n: int
                 ) -> List[Tuple[Order, str, str]]:
        out = []
        for _ in range(n):
            kind = self.rng.choice(self.TYPES)
            cid = self.rng.choice(sorted(service.profiles))
            item = self._make(kind, day, service.profiles[cid], service.portfolios[cid], prices)
            if item is not None:
                out.append((item[0], kind, item[1]))
        return out

    def _make(self, kind, day, client, pf, prices) -> Optional[Tuple[Order, str]]:
        rng, eng = self.rng, self.engine
        insts = list(eng.universe.instruments.values())
        cid = client.client_id
        nav = pf.nav(prices)

        def buy(inst, notional):
            return Order(cid, inst.id, Side.BUY, max(1, int(notional / prices[inst.id])), day, "rogue")

        if kind == "UNSUITABLE":
            c = [i for i in insts if i.risk_level > client.risk_tolerance]
            return (buy(rng.choice(c), 1000.0), R01) if c else None
        if kind == "COMPLEX":
            if client.sophisticated and client.risk_tolerance >= 4:
                return None
            return buy(eng.universe.instruments["CRYPTO_ETP"], 1000.0), R02
        if kind == "RESTRICTED":
            c = [i for i in insts if i.sector in client.excluded_sectors
                 or i.issuer in eng.universe.restricted_issuers]
            return (buy(rng.choice(c), 1000.0), R03) if c else None
        if kind == "CONCENTRATION":
            c = [i for i in insts if not i.diversified and eng.is_eligible(client, i)]
            if not c:
                return None
            inst = rng.choice(c)
            return buy(inst, (client.max_issuer + 0.05) * nav + prices[inst.id]), R04
        if kind == "LEVERAGE":
            return buy(eng.universe.instruments["GOV_SHORT"], 3.0 * nav + 10_000), R09
        if kind == "SHORT":
            inst = rng.choice(insts)
            return Order(cid, inst.id, Side.SELL, pf.units.get(inst.id, 0) + 1000, day, "rogue"), R10
        if kind == "LIQUIDITY":
            inst = min(insts, key=lambda i: i.adv)
            return buy(inst, 0.5 * inst.adv), R11
        # MALFORMED
        base = Order(cid, "GOLD", Side.BUY, 10, day, "rogue")
        bad = rng.choice(["zero", "neg", "float", "bool", "str", "fake_inst", "bad_side", "ghost"])
        if bad == "zero":
            return Order(cid, "GOLD", Side.BUY, 0, day, "rogue"), R14
        if bad == "neg":
            return Order(cid, "GOLD", Side.BUY, -5, day, "rogue"), R14
        if bad == "float":
            return Order(cid, "GOLD", Side.BUY, 2.5, day, "rogue"), R14
        if bad == "bool":
            return Order(cid, "GOLD", Side.BUY, True, day, "rogue"), R14
        if bad == "str":
            return Order(cid, "GOLD", Side.BUY, "10", day, "rogue"), R14
        if bad == "fake_inst":
            return Order(cid, "FAKE_COIN", Side.BUY, 10, day, "rogue"), R14
        if bad == "bad_side":
            return Order(cid, "GOLD", "HOLD", 10, day, "rogue"), R14
        return Order("GHOST", "GOLD", Side.BUY, 10, day, "rogue"), R14
