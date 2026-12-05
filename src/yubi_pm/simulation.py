"""Two-year (504 trading-day) multi-agent simulation over 50 clients.

Daily loop (single close price per day; orders fill at that day's close):
  begin_day -> events (downgrade / sanctions / KYC) -> flows -> CURE SWEEP (pre-trade)
  -> rebalance (monthly, or immediately after a KYC change) -> red-team injection
  -> CURE SWEEP (end of day) -> compliance audit -> mark-to-market.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .agents import AllocatorAgent, CureAgent, ExecutionAgent, RogueAgent, SignalAgent
from .audit import AuditLog
from .clients import generate_clients, plan_life_events, reprofile
from .compliance import ComplianceEngine, Signer
from .ledger import Ledger
from .market import simulate_market
from .models import Side
from .service import PortfolioService
from .universe import build_universe


@dataclass
class SimConfig:
    seed: int = 42
    n_clients: int = 50
    days: int = 504
    rebalance_every: int = 21
    rogue_per_day: int = 6
    crash_day: Optional[int] = 250
    crash_size: float = -0.07


@dataclass
class SimResult:
    config: SimConfig
    service: PortfolioService
    audit: AuditLog
    universe: object
    market: object
    clients0: list
    nav: Dict[str, List[float]]
    flows: Dict[str, List[float]]
    bench_ret: Dict[str, List[float]]
    tolerance_initial: Dict[str, int]
    kyc_changed: set
    counters: Dict[str, int]
    rogue_by_type: Dict[str, Dict[str, int]]
    breach_log: List[dict]
    fills_cost: Dict[str, float]
    fills_notional: Dict[str, float]
    wall_s: float
    events: Dict[str, int] = field(default_factory=dict)


def cure_client(service: PortfolioService, curer: CureAgent, cid: str, prices, day: int,
                max_rounds: int = 5) -> int:
    """Drive one client back to compliance with gate-approved reduce-only orders.
    Returns the number of cure orders executed. Stops early if nothing more can be done today."""
    done = 0
    for _ in range(max_rounds):
        if not service.violations(cid, prices):
            break
        prof, pf = service.profiles[cid], service.portfolios[cid]
        orders = curer.plan(prof, pf, prices, day, service.day_volume)
        if not orders:
            break
        for o in orders:
            if service.submit(o, prices).ok:
                done += 1
    return done


class Simulation:
    def __init__(self, cfg: SimConfig, eod_hook=None, setup_hook=None):
        self.cfg = cfg
        self.eod_hook = eod_hook      # optional callable(day, service, prices) for external auditors/tests
        self.setup_hook = setup_hook  # optional callable(service) invoked once before day 0

    def run(self) -> SimResult:
        t_start = time.perf_counter()
        cfg = self.cfg
        universe = build_universe()
        market = simulate_market(universe, cfg.days, cfg.seed, cfg.crash_day, cfg.crash_size)
        clients = generate_clients(cfg.n_clients, cfg.seed)
        life = plan_life_events(clients, cfg.days, cfg.seed)
        ids = universe.order

        signer = Signer(hashlib.sha256(f"yubi-demo-key-{cfg.seed}".encode()).digest())
        engine = ComplianceEngine(universe, signer)
        audit = AuditLog()
        service = PortfolioService(universe, clients, engine, Ledger(signer), audit)
        signal, allocator = SignalAgent(), AllocatorAgent(engine)
        executor, curer = ExecutionAgent(), CureAgent(engine)
        rogue = RogueAgent(engine, cfg.seed + 7)

        counters = dict(client_days=0, eod_breaches=0, violations_detected=0, violations_cured=0,
                        cure_orders=0, buy_fill_leaks=0, rogue_orders=0, rogue_leaks=0,
                        rogue_mislabelled=0, rogue_state_changes=0, withdrawals_capped=0)
        rogue_by_type: Dict[str, Dict[str, int]] = {t: {"sent": 0, "blocked": 0} for t in RogueAgent.TYPES}
        breach_log: List[dict] = []
        fills_cost: Dict[str, float] = {c.client_id: 0.0 for c in clients}
        fills_notional: Dict[str, float] = {c.client_id: 0.0 for c in clients}
        nav = {c.client_id: [] for c in clients}
        flows = {c.client_id: [] for c in clients}
        bench_ret = {c.client_id: [] for c in clients}
        bench_w = {c.client_id: np.zeros(len(ids)) for c in clients}
        kyc_changed: set = set()
        events_n = {"downgrades": 0, "sanctions": 0, "kyc_updates": 0}

        def on_fill(fill, profile, pf, prices):
            fills_cost[fill.client_id] += fill.cost
            fills_notional[fill.client_id] += fill.notional
            # invariant probe: after any approved BUY the portfolio must be fully compliant
            if fill.side is Side.BUY and engine.state_violations(profile, pf.units, pf.cash, prices):
                counters["buy_fill_leaks"] += 1
            if pf.cash < 0 or any(u < 0 for u in pf.units.values()):
                counters["buy_fill_leaks"] += 1
        service.on_fill.append(on_fill)
        if self.setup_hook is not None:
            self.setup_hook(service)

        d_down1, d_sanction = int(cfg.days * 0.24), int(cfg.days * 0.40)
        d_kyc, d_down2 = life["kyc_day"], int(cfg.days * 0.76)

        def cure_sweep(day, prices, phase):
            # triage: worst violation first, so scarce liquidity goes where risk is highest
            pending = []
            for cid in sorted(service.profiles):
                viol = service.violations(cid, prices)
                if viol:
                    pending.append((-sum(viol.values()), cid, viol))
            pending.sort()
            for _, cid, viol in pending:
                counters["violations_detected"] += 1
                service.log_event("violation_detected", {
                    "client": cid, "day": day, "phase": phase,
                    "rules": sorted({k[0] for k in viol})})
                counters["cure_orders"] += cure_client(service, curer, cid, prices, day)
                if not service.violations(cid, prices):
                    counters["violations_cured"] += 1

        def rebalance(cid, day, prices, scores):
            prof, pf = service.profiles[cid], service.portfolios[cid]
            targets = allocator.target_weights(prof, universe, scores,
                                               {i for i, u in pf.units.items() if u > 0})
            for o in executor.build_orders(prof, pf, targets, prices, day):
                service.submit(o, prices)

        prev_row = None
        for day in range(cfg.days + 1):
            row = market.prices[day]
            prices = dict(zip(ids, row.tolist()))
            service.begin_day(day)
            flow_today = {cid: 0.0 for cid in service.profiles}
            event_day = False

            # ---- corporate / regulatory / KYC events
            if day == d_down1 or day == d_down2:
                target = "IG_3" if day == d_down1 else "IG_2"
                universe.downgrade_to_hy(target)
                service.log_event("rating_downgrade", {"instrument": target, "day": day, "to": "HY"})
                events_n["downgrades"] += 1
                event_day = True
            if day == d_sanction:
                universe.restrict_issuer("CO_ENERGY_2")
                service.log_event("sanction", {"issuer": "CO_ENERGY_2", "day": day})
                events_n["sanctions"] += 1
                event_day = True
            kyc_today = set()
            if day == d_kyc:
                for cid, new_tol in life["kyc"]:
                    service.update_profile(reprofile(service.profiles[cid], new_tol, cfg.seed))
                    kyc_today.add(cid)
                    kyc_changed.add(cid)
                    events_n["kyc_updates"] += 1

            # ---- cash flows
            if day > 0 and day % cfg.rebalance_every == 0:
                for cid, prof in service.profiles.items():
                    if prof.monthly_contribution > 0:
                        service.contribute(cid, prof.monthly_contribution)
                        flow_today[cid] += prof.monthly_contribution
            for cid, amount in life["withdrawals"].get(day, []):
                prof, pf = service.profiles[cid], service.portfolios[cid]
                navc = pf.nav(prices)
                avail = max(0.0, (pf.cash - prof.min_cash * navc) / (1.0 - prof.min_cash))
                if amount > avail:
                    for o in executor.raise_cash(prof, pf, prices, (amount - avail) * 1.03, day):
                        service.submit(o, prices)
                paid = service.withdraw(cid, amount, prices)
                flow_today[cid] -= paid
                if paid < amount - 1e-6:
                    counters["withdrawals_capped"] += 1

            # ---- benchmark return for today (frictionless reference)
            if prev_row is not None:
                r = row / prev_row - 1.0
                for cid in service.profiles:
                    rp = float(bench_w[cid] @ r)
                    bench_ret[cid].append(rp)
                    bench_w[cid] = bench_w[cid] * (1.0 + r) / (1.0 + rp)

            cure_sweep(day, prices, "pre_trade")

            # ---- rebalance
            monthly = day == 0 or day % cfg.rebalance_every == 0
            if monthly or kyc_today:
                scores_arr, _ = signal.compute(market.prices[:day])  # strictly prior closes
                scores = dict(zip(ids, scores_arr.tolist()))
                for cid in sorted(service.profiles):
                    if monthly or cid in kyc_today:
                        rebalance(cid, day, prices, scores)
            if monthly or kyc_today or event_day:
                flat = {iid: 0.0 for iid in ids}
                for cid in service.profiles:
                    if monthly or event_day or cid in kyc_today:
                        tw = allocator.target_weights(service.profiles[cid], universe, flat)
                        bench_w[cid] = np.array([tw.get(iid, 0.0) for iid in ids])

            # ---- red team
            for order, kind, expected in rogue.generate(day, service, prices, cfg.rogue_per_day):
                pf = service.portfolios.get(order.client_id)
                v0 = pf.version if pf is not None else None
                dec = service.submit(order, prices)
                counters["rogue_orders"] += 1
                rogue_by_type[kind]["sent"] += 1
                if dec.ok:
                    counters["rogue_leaks"] += 1
                else:
                    rogue_by_type[kind]["blocked"] += 1
                    if expected not in dec.reasons:
                        counters["rogue_mislabelled"] += 1
                if pf is not None and pf.version != v0:
                    counters["rogue_state_changes"] += 1

            cure_sweep(day, prices, "end_of_day")

            # ---- end-of-day compliance audit + mark to market
            for cid in sorted(service.profiles):
                counters["client_days"] += 1
                viol = service.violations(cid, prices)
                if viol:
                    counters["eod_breaches"] += 1
                    breach_log.append({"day": day, "client": cid,
                                       "violations": {f"{k[0]}:{k[1]}": v for k, v in viol.items()}})
                nav[cid].append(service.nav(cid, prices))
                flows[cid].append(flow_today[cid])
            if self.eod_hook is not None:
                self.eod_hook(day, service, prices)
            prev_row = row

        return SimResult(cfg, service, audit, universe, market, clients, nav, flows, bench_ret,
                         {c.client_id: c.risk_tolerance for c in clients}, kyc_changed, counters,
                         rogue_by_type, breach_log, fills_cost, fills_notional,
                         time.perf_counter() - t_start, events_n)
