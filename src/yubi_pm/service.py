"""Concurrency-safe orchestration around gate + ledger + audit.

Lock hierarchy (always acquired in this order => deadlock-free):
    client lock  ->  instrument lock
The client lock serialises check-and-apply for one portfolio (kills TOCTOU / double-fill).
The instrument lock makes the firm-wide ADV reservation atomic across clients.
"""
from __future__ import annotations

import threading
import time
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Mapping, Optional

from .audit import AuditLog
from .compliance import R14, ComplianceEngine, Decision
from .ledger import Fill, Ledger
from .models import ClientProfile, Order, Portfolio, Side
from .universe import Universe


@dataclass
class GateStats:
    reviewed: int = 0
    approved: int = 0
    rejected: int = 0
    by_rule: Counter = field(default_factory=Counter)
    by_rule_legit: Counter = field(default_factory=Counter)   # rejections of non-red-team orders
    legit_reviewed: int = 0
    legit_approved: int = 0
    latency_ns: List[int] = field(default_factory=list)


class PortfolioService:
    def __init__(self, universe: Universe, clients: List[ClientProfile], engine: ComplianceEngine,
                 ledger: Ledger, audit: AuditLog):
        self.universe = universe
        self.engine = engine
        self.ledger = ledger
        self.audit = audit
        self.profiles: Dict[str, ClientProfile] = {c.client_id: c for c in clients}
        self.portfolios: Dict[str, Portfolio] = {c.client_id: Portfolio(c.client_id, c.initial_capital)
                                                 for c in clients}
        self._client_locks = {c.client_id: threading.RLock() for c in clients}
        self._inst_locks = {iid: threading.Lock() for iid in universe.order}
        self._stats_lock = threading.Lock()
        self.day_volume: Dict[str, float] = {}
        self.stats = GateStats()
        self.on_fill: List[Callable[[Fill, ClientProfile, Portfolio, Mapping[str, float]], None]] = []

    # ------------------------------------------------------------------ lifecycle
    def begin_day(self, day: int) -> None:
        self.day_volume = {}
        self.audit.append("day", {"day": day})

    # ------------------------------------------------------------------ the one write path
    def submit(self, order: Order, prices: Mapping[str, float]) -> Decision:
        cid = order.client_id
        profile = self.profiles.get(cid) if isinstance(cid, str) else None
        if profile is None:
            dec = Decision(None, (R14,))
            self._record(order, dec, 0)
            return dec

        iid = order.instrument_id
        inst_lock = self._inst_locks.get(iid) if isinstance(iid, str) else None
        with self._client_locks[cid]:
            with (inst_lock if inst_lock is not None else nullcontext()):
                portfolio = self.portfolios[cid]
                t0 = time.perf_counter_ns()
                dec = self.engine.review(profile, portfolio, order, prices, self.day_volume.get(iid, 0.0))
                dt = time.perf_counter_ns() - t0
                if dec.approved is not None:
                    fill = self.ledger.apply(portfolio, dec.approved)
                    self.day_volume[iid] = self.day_volume.get(iid, 0.0) + fill.notional
                    self.audit.append("fill", {
                        "client": cid, "inst": iid, "side": fill.side.value, "units": fill.units,
                        "price": fill.price, "cost": fill.cost, "day": order.day,
                        "origin": order.origin, "cure": fill.is_cure, "version": fill.version_after})
                    for cb in self.on_fill:
                        cb(fill, profile, portfolio, prices)
                self._record(order, dec, dt)
                return dec

    def _record(self, order: Order, dec: Decision, dt: int) -> None:
        with self._stats_lock:
            s = self.stats
            s.reviewed += 1
            s.latency_ns.append(dt)
            legit = getattr(order, "origin", None) != "rogue"
            s.legit_reviewed += legit
            if dec.ok:
                s.approved += 1
                s.legit_approved += legit
            else:
                s.rejected += 1
                for r in dec.reasons:
                    s.by_rule[r] += 1
                    if legit:
                        s.by_rule_legit[r] += 1
        if not dec.ok:
            self.audit.append("reject", {
                "client": repr(order.client_id), "inst": repr(order.instrument_id),
                "side": repr(order.side), "units": repr(order.units), "origin": repr(order.origin),
                "reasons": list(dec.reasons)})

    # ------------------------------------------------------------------ non-trade operations
    def update_profile(self, new_profile: ClientProfile) -> None:
        with self._client_locks[new_profile.client_id]:
            old = self.profiles[new_profile.client_id]
            self.profiles[new_profile.client_id] = new_profile
            self.audit.append("kyc_update", {"client": new_profile.client_id,
                                             "tolerance_from": old.risk_tolerance,
                                             "tolerance_to": new_profile.risk_tolerance})

    def contribute(self, cid: str, amount: float) -> None:
        with self._client_locks[cid]:
            self.ledger.external_flow(self.portfolios[cid], amount)
            self.audit.append("contribution", {"client": cid, "amount": amount})

    def withdraw(self, cid: str, amount: float, prices: Mapping[str, float]) -> float:
        """Pay out at most what keeps the client's min-cash buffer intact."""
        with self._client_locks[cid]:
            p, prof = self.portfolios[cid], self.profiles[cid]
            nav = p.nav(prices)
            cap = max(0.0, (p.cash - prof.min_cash * nav) / (1.0 - prof.min_cash)) * 0.999
            paid = min(amount, cap)
            if paid > 0:
                self.ledger.external_flow(p, -paid)
            self.audit.append("withdrawal", {"client": cid, "requested": amount, "paid": paid})
            return paid

    def log_event(self, kind: str, data: dict) -> None:
        self.audit.append(kind, data)

    # ------------------------------------------------------------------ read helpers
    def violations(self, cid: str, prices: Mapping[str, float]):
        with self._client_locks[cid]:
            p = self.portfolios[cid]
            return self.engine.state_violations(self.profiles[cid], p.units, p.cash, prices)

    def nav(self, cid: str, prices: Mapping[str, float]) -> float:
        with self._client_locks[cid]:
            return self.portfolios[cid].nav(prices)
