"""Check-and-apply must be atomic per client; ADV reservation atomic per instrument."""
import random
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest

from conftest import buy, make_client
from oracle import oracle_for_service
from yubi_pm.audit import AuditLog
from yubi_pm.clients import generate_clients
from yubi_pm.market import simulate_market
from yubi_pm.models import Order, Side


@pytest.fixture(autouse=True)
def aggressive_thread_switching():
    """Force the interpreter to switch threads ~every microsecond so missing locks actually race."""
    old = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    yield
    sys.setswitchinterval(old)


def _prices(universe, day=50):
    m = simulate_market(universe, 60, seed=21, crash_day=None)
    return dict(zip(universe.order, m.prices[day].tolist()))


def test_concurrent_random_orders_preserve_every_invariant(universe, make_service):
    clients = generate_clients(8, seed=3)
    svc = make_service(clients)
    prices = _prices(universe)
    svc.begin_day(51)
    rng = random.Random(99)
    orders = []
    for _ in range(4000):
        c = rng.choice(clients)
        iid = rng.choice(universe.order)
        side = Side.BUY if rng.random() < 0.75 else Side.SELL
        units = max(1, int(rng.uniform(0.004, 0.08) * c.initial_capital / prices[iid]))
        orders.append(Order(c.client_id, iid, side, units, 51, "thread"))

    with ThreadPoolExecutor(max_workers=16) as ex:
        decisions = list(ex.map(lambda o: svc.submit(o, prices), orders))
    assert sum(d.ok for d in decisions) > 100 and sum(not d.ok for d in decisions) > 200

    # 1. portfolios are legal and compliant
    for cid, p in svc.portfolios.items():
        assert p.cash >= -1e-9 and all(u > 0 for u in p.units.values())
        assert oracle_for_service(svc, cid, prices) == {}
    # 2. audit chain intact despite 16 writers
    assert AuditLog.verify(svc.audit.entries)[0]
    # 3. no lost update / double fill: replaying the audit reproduces every final state exactly
    state = {c.client_id: [c.initial_capital, {}] for c in clients}
    fills = {c.client_id: 0 for c in clients}
    for e in svc.audit.entries:
        if e["kind"] != "fill":
            continue
        d = e["data"]
        cash, units = state[d["client"]]
        notional = d["units"] * d["price"]
        if d["side"] == "BUY":
            state[d["client"]][0] = cash - notional - d["cost"]
            units[d["inst"]] = units.get(d["inst"], 0) + d["units"]
        else:
            state[d["client"]][0] = cash + notional - d["cost"]
            units[d["inst"]] = units.get(d["inst"], 0) - d["units"]
            if units[d["inst"]] == 0:
                del units[d["inst"]]
        fills[d["client"]] += 1
    for cid, p in svc.portfolios.items():
        assert p.units == state[cid][1]
        assert p.cash == pytest.approx(state[cid][0], abs=1e-6)
        assert p.version == fills[cid]
    # 4. firm-wide ADV cap never exceeded (all fills happened on one day)
    traded = {}
    for e in svc.audit.entries:
        if e["kind"] == "fill":
            d = e["data"]
            traded[d["inst"]] = traded.get(d["inst"], 0.0) + d["units"] * d["price"]
    for iid, v in traded.items():
        cap = max(svc.engine.participation_cap, svc.engine.cure_participation_cap) * universe.instruments[iid].adv
        assert v <= cap + 1e-6


def test_identical_orders_hammering_one_client_match_sequential_outcome(universe, make_service):
    c = make_client()
    prices = {i: 100.0 for i in universe.order}
    order = buy("GOLD", 800, day=60)

    seq = make_service([c])
    n_seq = sum(seq.submit(order, prices).ok for _ in range(64))

    con = make_service([make_client()])
    with ThreadPoolExecutor(max_workers=16) as ex:
        n_con = sum(ex.map(lambda _: con.submit(order, prices).ok, range(64)))

    assert 3 <= n_seq < 64                       # some approved, the rest blocked (turnover/cash)
    assert n_con == n_seq                        # concurrency neither over- nor under-approves
    assert con.portfolios["T1"].units == seq.portfolios["T1"].units
    assert con.portfolios["T1"].cash == pytest.approx(seq.portfolios["T1"].cash)


def test_firm_wide_adv_reservation_is_atomic_across_clients(universe, make_service):
    """Many rich clients race to buy the thinnest instrument: total must stay under the ADV cap."""
    clients = [make_client(f"R{i}", risk_tolerance=4, max_high_risk=0.3, initial_capital=1e9,
                           max_issuer=1.0, max_sector=1.0, turnover_cap=10.0) for i in range(16)]
    svc = make_service(clients)
    prices = {i: 100.0 for i in universe.order}
    svc.begin_day(60)
    adv = universe.instruments["HY_3"].adv
    orders = [Order(c.client_id, "HY_3", Side.BUY, 4_000, 60, "race") for c in clients for _ in range(10)]  # 400k each
    with ThreadPoolExecutor(max_workers=16) as ex:
        res = list(ex.map(lambda o: svc.submit(o, prices), orders))
    total = sum(4_000 * 100.0 for d in res if d.ok)
    assert total <= svc.engine.participation_cap * adv + 1e-6
    assert total >= svc.engine.participation_cap * adv - 400_000     # and the cap was actually used up


def test_same_client_different_instruments_race(universe, make_service):
    """Threads hit ONE client through DIFFERENT instrument locks: only the per-client lock protects the
    review->apply window. Without it a stale approval (or a lost update) shows up."""
    c = make_client(turnover_cap=100.0, max_issuer=1.0, max_sector=1.0, max_equity=1.0, min_cash=0.0)
    svc = make_service([c])
    prices = {i: 100.0 for i in universe.order}
    gov = ["GOV_SHORT", "GOV_MID", "GOV_TIPS", "GOLD", "ETF_BROAD", "ETF_WORLD"]
    orders = [buy(gov[k % len(gov)], 1 + k % 7, day=60) for k in range(6000)]
    with ThreadPoolExecutor(max_workers=16) as ex:
        res = list(ex.map(lambda o: svc.submit(o, prices), orders))      # any StaleApproval would raise here
    p = svc.portfolios["T1"]
    approved = [d for d in res if d.ok]
    assert p.version == len(approved) > 1000
    assert sum(p.units.values()) == sum(d.approved.order.units for d in approved)   # no lost updates
    spent = sum(d.approved.order.units * 100.0 + d.approved.cost for d in approved)
    assert p.cash == pytest.approx(c.initial_capital - spent, abs=1e-6)
