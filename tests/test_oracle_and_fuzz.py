"""Engine vs independent oracle: (1) state computation agrees on random states,
(2) full-path fuzzing of the gate never lets an approved order breach policy."""
import random

import pytest

from conftest import make_client
from oracle import oracle_for_service, oracle_violations
from yubi_pm.clients import generate_clients, reprofile
from yubi_pm.market import simulate_market
from yubi_pm.models import Order, Side

NAME = {"R01_SUITABILITY": "SUIT", "R02_COMPLEX_PRODUCT": "COMPLEX", "R03_RESTRICTED": "RESTRICTED",
        "R04_ISSUER_CAP": "ISSUER", "R05_SECTOR_CAP": "SECTOR", "R06_EQUITY_LIMIT": "EQUITY",
        "R07_HIGH_RISK_LIMIT": "HIGHRISK", "R08_MIN_CASH": "MINCASH", "R09_NO_LEVERAGE": "LEVERAGE",
        "R10_NO_SHORT": "SHORT", "R00_NAV_NONPOSITIVE": "NAV"}


def _engine_as_oracle_keys(v):
    out = {}
    for (rule, subj), mag in v.items():
        n = NAME[rule]
        out[(n, subj if n in ("ISSUER", "SECTOR") else ("nav" if n == "NAV" else ""))] = mag
    return out


def test_engine_state_matches_oracle_on_random_states(universe, engine):
    rng = random.Random(7)
    clients = generate_clients(40, seed=3)
    universe.restrict_issuer("CO_FIN_3")
    prices = {i: 50.0 + 3 * k for k, i in enumerate(universe.order)}
    mismatches = 0
    for _ in range(3000):
        c = rng.choice(clients)
        units = {i: rng.randint(-50, 4000) for i in rng.sample(universe.order, rng.randint(0, 9))}
        units = {i: u for i, u in units.items() if u != 0}
        cash = rng.uniform(-200_000, 800_000)
        e = _engine_as_oracle_keys(engine.state_violations(c, units, cash, prices))
        o = oracle_violations(c, universe.instruments, universe.restricted_issuers, units, cash, prices)
        if e.keys() != o.keys() or any(abs(e[k] - o[k]) > 1e-8 for k in e):
            mismatches += 1
    assert mismatches == 0


def test_gate_fuzz_never_approves_a_policy_breach(universe, make_service):
    rng = random.Random(1234)
    clients = generate_clients(12, seed=5)
    svc = make_service(clients)
    ids = universe.order
    market = simulate_market(universe, 300, seed=9, crash_day=180, crash_size=-0.15)
    n_buy_ok = n_sell_ok = n_rej = n_locked_buy_blocked = 0

    for day in range(1, 300):
        prices = dict(zip(ids, market.prices[day].tolist()))
        svc.begin_day(day)
        if day == 100:                         # KYC downgrades mid-flight
            for cid in sorted(svc.profiles)[:4]:
                svc.update_profile(reprofile(svc.profiles[cid], max(1, svc.profiles[cid].risk_tolerance - 2), 5))
        if day == 150:
            universe.restrict_issuer("CO_TECH_2")
        for _ in range(60):
            cid = rng.choice(sorted(svc.profiles))
            p = svc.portfolios[cid]
            nav = p.nav(prices)
            iid = rng.choice(ids)
            px = prices[iid]
            if rng.random() < 0.62:
                side, units = Side.BUY, max(1, int(rng.uniform(0.003, 0.12) * nav / px))
            else:
                held = p.units.get(iid, 0)
                side = Side.SELL
                units = max(1, int(held * rng.uniform(0.1, 1.0))) if held and rng.random() < 0.9 else rng.randint(1, 500)
            pre = oracle_for_service(svc, cid, prices)
            pre_units, pre_cash, v0 = dict(p.units), p.cash, p.version
            dec = svc.submit(Order(cid, iid, side, units, day, "fuzz"), prices)
            post = oracle_for_service(svc, cid, prices)

            assert p.cash >= -1e-9 and all(u >= 0 for u in p.units.values())
            if not dec.ok:
                n_rej += 1
                assert p.version == v0 and p.units == pre_units and p.cash == pre_cash
                if side is Side.BUY and pre:
                    n_locked_buy_blocked += 1
                continue
            if side is Side.BUY:
                n_buy_ok += 1
                assert not pre, "BUY approved while client was already in breach"
                assert not post, f"approved BUY created breach: {post}"
            else:
                n_sell_ok += 1
                for k, m in post.items():      # a SELL may never create/worsen a breach (beyond 1bp NAV drift)
                    assert k in pre and m <= pre[k] + 1e-4 + 1e-9, (k, m, pre)

    assert n_buy_ok > 300 and n_sell_ok > 100 and n_rej > 300      # fuzz actually exercised both paths
    assert n_locked_buy_blocked > 0                                 # ...and the cure-lock path
