"""Performance / risk / gate statistics from a SimResult."""
from __future__ import annotations

import math
from typing import Dict, List

import numpy as np

from .simulation import SimResult


def twr_returns(nav: List[float], flows: List[float]) -> np.ndarray:
    n, f = np.asarray(nav, float), np.asarray(flows, float)
    return (n[1:] - f[1:]) / n[:-1] - 1.0


def perf(r: np.ndarray) -> Dict[str, float]:
    r = np.asarray(r, float)
    if len(r) < 3:
        return dict(ann_return=0.0, ann_vol=0.0, sharpe=0.0, max_drawdown=0.0)
    idx = np.concatenate([[1.0], np.cumprod(1.0 + r)])
    sd = r.std(ddof=1)
    peak = np.maximum.accumulate(idx)
    return dict(
        ann_return=float(idx[-1] ** (252.0 / len(r)) - 1.0),
        ann_vol=float(sd * math.sqrt(252)),
        sharpe=float(r.mean() / sd * math.sqrt(252)) if sd > 0 else 0.0,
        max_drawdown=float(((idx - peak) / peak).min()),
    )


def _mean(xs):
    xs = list(xs)
    return float(np.mean(xs)) if xs else 0.0


def summarize(res: SimResult) -> Dict:
    cfg, svc, c = res.config, res.service, res.counters
    years = cfg.days / 252.0

    managed, bench = {}, {}
    for cid in res.nav:
        managed[cid] = perf(twr_returns(res.nav[cid], res.flows[cid]))
        bench[cid] = perf(np.asarray(res.bench_ret[cid]))

    def agg(table, key, ids=None):
        ids = ids if ids is not None else table.keys()
        return _mean(table[i][key] for i in ids)

    stable = [cid for cid in res.nav if cid not in res.kyc_changed]
    vol_by_risk = {}
    for tol in range(1, 6):
        ids = [cid for cid in stable if res.tolerance_initial[cid] == tol]
        if ids:
            vol_by_risk[str(tol)] = dict(clients=len(ids),
                                         managed_vol=agg(managed, "ann_vol", ids),
                                         managed_max_dd=agg(managed, "max_drawdown", ids))

    crash = None
    if cfg.crash_day is not None and cfg.crash_day <= cfg.days:
        def day_ret(cid):
            n, f = res.nav[cid], res.flows[cid]
            d = cfg.crash_day
            return (n[d] - f[d]) / n[d - 1] - 1.0
        hi = [day_ret(c) for c in stable if res.tolerance_initial[c] >= 4]
        lo = [day_ret(c) for c in stable if res.tolerance_initial[c] <= 2]
        crash = dict(day=cfg.crash_day, mean_return_risk_4_5=_mean(hi), mean_return_risk_1_2=_mean(lo))

    avg_nav = {cid: float(np.mean(res.nav[cid])) for cid in res.nav}
    cost_bps = _mean(res.fills_cost[c] / avg_nav[c] / years * 1e4 for c in res.nav)
    turnover = _mean(res.fills_notional[c] / 2.0 / avg_nav[c] / years for c in res.nav)

    lat = np.asarray(svc.stats.latency_ns, float) / 1e3
    lat = lat[lat > 0]
    gate_s = float(np.sum(lat) / 1e6) if len(lat) else 0.0
    ok, bad = res.audit.verify(res.audit.entries)

    return {
        "config": dict(seed=cfg.seed, clients=cfg.n_clients, trading_days=cfg.days,
                       rebalance_every=cfg.rebalance_every, rogue_orders_per_day=cfg.rogue_per_day,
                       crash_day=cfg.crash_day, crash_size=cfg.crash_size),
        "events": res.events,
        "compliance": {
            "client_days_audited": c["client_days"],
            "unresolved_eod_breaches": c["eod_breaches"],
            "violations_detected_and_cured": f'{c["violations_cured"]}/{c["violations_detected"]}',
            "violations_detected": c["violations_detected"],
            "violations_cured": c["violations_cured"],
            "cure_orders_executed": c["cure_orders"],
            "approved_buys_leaving_portfolio_noncompliant": c["buy_fill_leaks"],
            "withdrawals_capped": c["withdrawals_capped"],
        },
        "adversarial": {
            "rogue_orders": c["rogue_orders"],
            "rogue_orders_approved": c["rogue_leaks"],
            "rogue_orders_blocked_with_expected_rule": c["rogue_orders"] - c["rogue_leaks"] - c["rogue_mislabelled"],
            "rogue_orders_changing_portfolio_state": c["rogue_state_changes"],
            "by_type": res.rogue_by_type,
        },
        "gate": {
            "orders_reviewed": svc.stats.reviewed,
            "approved": svc.stats.approved,
            "rejected": svc.stats.rejected,
            "legit_agent_orders": svc.stats.legit_reviewed,
            "legit_agent_orders_rejected": svc.stats.legit_reviewed - svc.stats.legit_approved,
            "rejections_by_rule_all": dict(sorted(svc.stats.by_rule.items())),
            "rejections_by_rule_legit_agents": dict(sorted(svc.stats.by_rule_legit.items())),
        },
        "audit": {"entries": len(res.audit.entries), "head_hash": res.audit.head,
                  "chain_valid": ok, "first_bad_index": bad},
        "performance": {
            "managed_mean": {k: agg(managed, k) for k in ("ann_return", "ann_vol", "sharpe", "max_drawdown")},
            "frictionless_flat_benchmark_mean": {k: agg(bench, k) for k in ("ann_return", "ann_vol", "sharpe", "max_drawdown")},
            "avg_annual_cost_bps_of_nav": cost_bps,
            "avg_annual_one_way_turnover": turnover,
            "vol_by_initial_risk_tolerance": vol_by_risk,
            "crash_day": crash,
            "positive_sharpe_clients": sum(1 for m in managed.values() if m["sharpe"] > 0),
        },
        "timing": {
            "wall_clock_s": res.wall_s,
            "gate_latency_us": {"p50": float(np.percentile(lat, 50)), "p95": float(np.percentile(lat, 95)),
                                "p99": float(np.percentile(lat, 99)), "max": float(lat.max())} if len(lat) else {},
            "gate_reviews_per_sec_single_thread": svc.stats.reviewed / gate_s if gate_s else 0.0,
        },
    }
