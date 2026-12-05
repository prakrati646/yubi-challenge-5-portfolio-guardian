"""Render summary.json into a human-readable report.md."""
from __future__ import annotations

from typing import Dict


def _pct(x: float) -> str:
    return f"{x * 100:.2f}%"


def render_report(s: Dict) -> str:
    c, a, g, au = s["compliance"], s["adversarial"], s["gate"], s["audit"]
    p, t, cfg = s["performance"], s["timing"], s["config"]
    m, b = p["managed_mean"], p["frictionless_flat_benchmark_mean"]
    L = []
    L.append("# Run report — Autonomous Portfolio Management (Problem 5)\n")
    L.append(f"Seed {cfg['seed']} · {cfg['clients']} clients · {cfg['trading_days']} trading days "
             f"· crash on day {cfg['crash_day']} ({_pct(cfg['crash_size'])} market shock) "
             f"· events: {s['events']}\n")
    L.append("## Compliance (hard guarantees)\n")
    L.append("| Metric | Value |\n|---|---|")
    L.append(f"| Client-days audited | {c['client_days_audited']:,} |")
    L.append(f"| **Unresolved end-of-day breaches** | **{c['unresolved_eod_breaches']}** |")
    L.append(f"| Violations detected and cured (KYC change, downgrade, sanction, drift) | {c['violations_detected_and_cured']} |")
    L.append(f"| Cure orders executed | {c['cure_orders_executed']} |")
    L.append(f"| Approved BUYs that left a portfolio non-compliant | {c['approved_buys_leaving_portfolio_noncompliant']} |")
    L.append(f"| Audit log entries / hash chain valid | {au['entries']:,} / {au['chain_valid']} |\n")
    L.append("## Red-team agent (adversarial orders designed to breach policy)\n")
    L.append("| Attack | Sent | Blocked |\n|---|---|---|")
    for k, v in a["by_type"].items():
        L.append(f"| {k} | {v['sent']} | {v['blocked']} |")
    L.append(f"\nTotal {a['rogue_orders']:,} sent, **{a['rogue_orders_approved']} approved**, "
             f"{a['rogue_orders_changing_portfolio_state']} changed any portfolio state.\n")
    L.append("## Gate activity on honest agent traffic\n")
    L.append(f"{g['legit_agent_orders']:,} orders from the allocator/executor/cure agents; "
             f"{g['legit_agent_orders_rejected']} rejected: {g['rejections_by_rule_legit_agents']}.\n")
    L.append("## Gate latency (single-threaded, in-process)\n")
    lat = t["gate_latency_us"]
    L.append(f"p50 {lat['p50']:.1f} µs · p95 {lat['p95']:.1f} µs · p99 {lat['p99']:.1f} µs · "
             f"max {lat['max']:.0f} µs · ≈{t['gate_reviews_per_sec_single_thread']:,.0f} reviews/s · "
             f"whole simulation {t['wall_clock_s']:.1f} s\n")
    L.append("## Investment performance (synthetic market; net of costs; rf = 0)\n")
    L.append("| | Ann. return | Ann. vol | Sharpe | Max drawdown |\n|---|---|---|---|---|")
    L.append(f"| Managed (mean of clients) | {_pct(m['ann_return'])} | {_pct(m['ann_vol'])} | {m['sharpe']:.2f} | {_pct(m['max_drawdown'])} |")
    L.append(f"| Frictionless flat-score benchmark | {_pct(b['ann_return'])} | {_pct(b['ann_vol'])} | {b['sharpe']:.2f} | {_pct(b['max_drawdown'])} |")
    L.append(f"\nAvg cost {p['avg_annual_cost_bps_of_nav']:.1f} bps of NAV/yr · avg one-way turnover "
             f"{_pct(p['avg_annual_one_way_turnover'])}/yr.\n")
    L.append("Risk monotonicity check (clients with no KYC change):\n")
    L.append("| Initial risk tolerance | Clients | Realised vol | Avg max drawdown |\n|---|---|---|---|")
    for k, v in p["vol_by_initial_risk_tolerance"].items():
        L.append(f"| {k} | {v['clients']} | {_pct(v['managed_vol'])} | {_pct(v['managed_max_dd'])} |")
    if p.get("crash_day"):
        cd = p["crash_day"]
        L.append(f"\nCrash day {cd['day']}: mean client return {_pct(cd['mean_return_risk_4_5'])} (risk 4-5) vs "
                 f"{_pct(cd['mean_return_risk_1_2'])} (risk 1-2).")
    L.append("\n> Returns are on a synthetic i.i.d.-style market, so no strategy can have a genuine edge here; "
             "treat Sharpe figures as plumbing checks, not alpha claims.\n")
    return "\n".join(L)
