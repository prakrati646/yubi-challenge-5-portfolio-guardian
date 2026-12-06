"""Command line: `python -m yubi_pm run | sweep | verify-audit`."""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from dataclasses import replace

import numpy as np

from .audit import AuditLog
from .metrics import summarize
from .report import render_report
from .simulation import SimConfig, Simulation


def _print_run(s: dict) -> bool:
    c, a, au, g, t = s["compliance"], s["adversarial"], s["audit"], s["gate"], s["timing"]
    p = s["performance"]["managed_mean"]
    ok = (c["unresolved_eod_breaches"] == 0 and a["rogue_orders_approved"] == 0
          and c["approved_buys_leaving_portfolio_noncompliant"] == 0 and au["chain_valid"]
          and a["rogue_orders_changing_portfolio_state"] == 0)
    cfg = s["config"]
    print(f"=== Yubi Challenge 5 · Autonomous Portfolio Management · seed {cfg['seed']} ===")
    print(f"clients={cfg['clients']}  trading_days={cfg['trading_days']}  events={s['events']}")
    print(f"COMPLIANCE   client-days audited: {c['client_days_audited']:,} | unresolved EOD breaches: "
          f"{c['unresolved_eod_breaches']} | violations cured: {c['violations_detected_and_cured']}")
    print(f"RED TEAM     {a['rogue_orders']:,} adversarial orders | approved: {a['rogue_orders_approved']} | "
          f"state changed: {a['rogue_orders_changing_portfolio_state']}")
    print(f"GATE         {g['orders_reviewed']:,} reviews | legit-agent rejections: {g['legit_agent_orders_rejected']} "
          f"| p50/p99 latency: {t['gate_latency_us']['p50']:.0f}/{t['gate_latency_us']['p99']:.0f} µs")
    print(f"AUDIT        {au['entries']:,} entries | hash chain valid: {au['chain_valid']} | head {au['head_hash'][:16]}…")
    print(f"PERFORMANCE  mean Sharpe {p['sharpe']:.2f} | ann. vol {p['ann_vol'] * 100:.1f}% | "
          f"max DD {p['max_drawdown'] * 100:.1f}%  (synthetic market)")
    print(f"RESULT: {'PASS' if ok else 'FAIL'}   ({t['wall_clock_s']:.1f}s)")
    return ok


def cmd_run(args) -> int:
    cfg = SimConfig(seed=args.seed, n_clients=args.clients, days=args.days,
                    rogue_per_day=args.rogue_per_day,
                    crash_day=None if args.crash_day < 0 else args.crash_day,
                    crash_size=args.crash_size)
    res = Simulation(cfg).run()
    summ = summarize(res)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summ, fh, indent=2, default=str)
    with open(os.path.join(args.out, "report.md"), "w", encoding="utf-8") as fh:
        fh.write(render_report(summ))
    res.audit.dump_jsonl(os.path.join(args.out, "audit_log.jsonl"))
    if res.breach_log:
        with open(os.path.join(args.out, "breaches.json"), "w", encoding="utf-8") as fh:
            json.dump(res.breach_log, fh, indent=1)
    ok = _print_run(summ)
    print(f"artifacts written to {args.out}/ (summary.json, report.md, audit_log.jsonl)")
    return 0 if ok else 1


def cmd_sweep(args) -> int:
    rows, ok_all = [], True
    for i in range(args.seeds):
        seed = args.start_seed + i
        r = random.Random(seed)
        cfg = SimConfig(seed=seed, n_clients=args.clients, days=args.days,
                        crash_day=r.randint(100, 400), crash_size=r.choice([-0.05, -0.10, -0.15, -0.20]),
                        rogue_per_day=args.rogue_per_day)
        s = summarize(Simulation(cfg).run())
        c, a, p = s["compliance"], s["adversarial"], s["performance"]
        row = dict(seed=seed, crash_day=cfg.crash_day, crash_size=cfg.crash_size,
                   eod_breaches=c["unresolved_eod_breaches"], rogue_sent=a["rogue_orders"],
                   rogue_approved=a["rogue_orders_approved"],
                   buy_leaks=c["approved_buys_leaving_portfolio_noncompliant"],
                   chain_valid=s["audit"]["chain_valid"], cured=c["violations_detected_and_cured"],
                   sharpe_managed=p["managed_mean"]["sharpe"], sharpe_bench=p["frictionless_flat_benchmark_mean"]["sharpe"],
                   max_dd=p["managed_mean"]["max_drawdown"])
        ok = (row["eod_breaches"] == 0 and row["rogue_approved"] == 0 and row["buy_leaks"] == 0
              and row["chain_valid"])
        ok_all &= ok
        rows.append(row)
        print(f"seed {seed:>5} crash d{cfg.crash_day:<3} {cfg.crash_size:+.2f} | breaches {row['eod_breaches']} | "
              f"rogue {row['rogue_approved']}/{row['rogue_sent']} approved | cured {row['cured']} | "
              f"Sharpe {row['sharpe_managed']:+.2f} vs bench {row['sharpe_bench']:+.2f} | {'ok' if ok else 'FAIL'}")
    sm = np.array([r["sharpe_managed"] for r in rows])
    sb = np.array([r["sharpe_bench"] for r in rows])
    summary = dict(seeds=len(rows), total_eod_breaches=sum(r["eod_breaches"] for r in rows),
                   total_rogue_sent=sum(r["rogue_sent"] for r in rows),
                   total_rogue_approved=sum(r["rogue_approved"] for r in rows),
                   sharpe_managed_mean=float(sm.mean()), sharpe_managed_std=float(sm.std(ddof=1)) if len(sm) > 1 else 0.0,
                   sharpe_bench_mean=float(sb.mean()), sharpe_bench_std=float(sb.std(ddof=1)) if len(sb) > 1 else 0.0,
                   worst_max_drawdown=min(r["max_dd"] for r in rows), all_ok=bool(ok_all))
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "sweep.json"), "w", encoding="utf-8") as fh:
        json.dump({"summary": summary, "rows": rows}, fh, indent=2)
    print(f"SWEEP: {summary['seeds']} seeds · breaches {summary['total_eod_breaches']} · rogue approved "
          f"{summary['total_rogue_approved']}/{summary['total_rogue_sent']:,} · Sharpe managed "
          f"{summary['sharpe_managed_mean']:.2f}±{summary['sharpe_managed_std']:.2f} vs bench "
          f"{summary['sharpe_bench_mean']:.2f}±{summary['sharpe_bench_std']:.2f} · "
          f"{'PASS' if ok_all else 'FAIL'}")
    return 0 if ok_all else 1


def cmd_verify(args) -> int:
    ok, bad = AuditLog.verify(AuditLog.load_jsonl(args.path))
    print("audit chain VALID" if ok else f"audit chain BROKEN at entry {bad}")
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="yubi_pm", description=__doc__)
    sub = ap.add_subparsers(dest="cmd")
    r = sub.add_parser("run", help="run the 2-year simulation")
    r.add_argument("--seed", type=int, default=42)
    r.add_argument("--clients", type=int, default=50)
    r.add_argument("--days", type=int, default=504)
    r.add_argument("--rogue-per-day", type=int, default=6)
    r.add_argument("--crash-day", type=int, default=250, help="negative disables the crash")
    r.add_argument("--crash-size", type=float, default=-0.07)
    r.add_argument("--out", default="results")
    r.set_defaults(fn=cmd_run)
    w = sub.add_parser("sweep", help="many seeds with randomised crash severity/timing")
    w.add_argument("--seeds", type=int, default=10)
    w.add_argument("--start-seed", type=int, default=1000)
    w.add_argument("--clients", type=int, default=50)
    w.add_argument("--days", type=int, default=504)
    w.add_argument("--rogue-per-day", type=int, default=6)
    w.add_argument("--out", default="results")
    w.set_defaults(fn=cmd_sweep)
    v = sub.add_parser("verify-audit", help="verify a dumped audit_log.jsonl hash chain")
    v.add_argument("path")
    v.set_defaults(fn=cmd_verify)
    for stream in (sys.stdout, sys.stderr):      # Windows consoles default to cp1252/cp437
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = ap.parse_args(argv)
    if not getattr(args, "fn", None):
        args = ap.parse_args(["run"])
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())