"""The ledger must be impossible to drive into an illegal state, even by a buggy/hostile caller."""
from dataclasses import replace

import pytest

from conftest import buy, make_client, pf, sell
from yubi_pm.compliance import ApprovedOrder
from yubi_pm.ledger import InvalidApproval, InvariantViolation, Ledger, StaleApproval
from yubi_pm.models import Order, Side


@pytest.fixture
def ledger(signer):
    return Ledger(signer)


def approve(engine, prices, portfolio, order, client=None):
    d = engine.review(client or make_client(), portfolio, order, prices)
    assert d.ok, d.reasons
    return d.approved


def test_ledger_rejects_raw_orders(ledger):
    with pytest.raises(InvalidApproval):
        ledger.apply(pf(1e6), buy("GOLD", 10))


def test_forged_signature_rejected(engine, ledger, flat_prices):
    p = pf(1e6)
    a = approve(engine, flat_prices, p, buy("GOLD", 10))
    with pytest.raises(InvalidApproval):
        ledger.apply(p, replace(a, signature="0" * 64))


def test_tampering_with_units_after_approval_is_detected(engine, ledger, flat_prices):
    p = pf(1e6)
    a = approve(engine, flat_prices, p, buy("GOLD", 10))
    evil = replace(a, order=replace(a.order, units=9_000))
    with pytest.raises(InvalidApproval):
        ledger.apply(p, evil)
    tampered_price = replace(a, price=0.01)
    with pytest.raises(InvalidApproval):
        ledger.apply(p, tampered_price)
    assert p.cash == 1e6 and p.units == {} and p.version == 0     # nothing leaked through


def test_approval_cannot_be_replayed_double_fill(engine, ledger, flat_prices):
    p = pf(1e6)
    a = approve(engine, flat_prices, p, buy("GOLD", 10))
    ledger.apply(p, a)
    with pytest.raises(StaleApproval):
        ledger.apply(p, a)
    assert p.units == {"GOLD": 10}


def test_stale_approval_after_state_change_rejected(engine, ledger, flat_prices):
    p = pf(1e6)
    a1 = approve(engine, flat_prices, p, buy("GOLD", 10))
    a2 = approve(engine, flat_prices, p, buy("ETF_BROAD", 10))     # both approved against v0
    ledger.apply(p, a1)
    with pytest.raises(StaleApproval):
        ledger.apply(p, a2)


def test_approval_for_one_client_cannot_be_applied_to_another(engine, ledger, flat_prices):
    p1, p2 = pf(1e6, cid="T1"), pf(1e6, cid="T2")
    a = approve(engine, flat_prices, p1, buy("GOLD", 10))
    with pytest.raises(InvalidApproval):
        ledger.apply(p2, a)


def test_ledger_rechecks_cash_and_short_invariants(signer, ledger):
    """Defence in depth: even a *validly signed* order cannot overdraft or short."""
    p = pf(100.0)
    o = Order("T1", "GOLD", Side.BUY, 10, 1)
    price, cost = 100.0, 0.5
    bad = ApprovedOrder(o, 0, price, cost, False, signer.sign(o, 0, price, cost))
    with pytest.raises(InvariantViolation):
        ledger.apply(p, bad)
    o2 = Order("T1", "GOLD", Side.SELL, 1, 1)
    bad2 = ApprovedOrder(o2, 0, price, 0.0, False, signer.sign(o2, 0, price, 0.0))
    with pytest.raises(InvariantViolation):
        ledger.apply(p, bad2)
    assert p.cash == 100.0 and p.units == {}


def test_withdrawal_cannot_overdraft(ledger):
    p = pf(100.0)
    with pytest.raises(InvariantViolation):
        ledger.external_flow(p, -100.01)
    ledger.external_flow(p, -100.0)
    assert p.cash == 0.0


def test_accounting_identity_after_many_trades(engine, ledger, flat_prices):
    c = make_client(turnover_cap=100.0)
    p = pf(1_000_000)
    nav0, cost_total = p.nav(flat_prices), 0.0
    seq = [buy("ETF_BROAD", 300), buy("GOV_MID", 700), sell("ETF_BROAD", 100), buy("GOLD", 200),
           sell("GOV_MID", 700), buy("IG_1", 400)]
    for o in seq:
        a = approve(engine, flat_prices, p, o, c)
        ledger.apply(p, a)
        cost_total += a.cost
    assert p.nav(flat_prices) == pytest.approx(nav0 - cost_total, abs=1e-6)   # NAV only falls by fees
    assert p.version == len(seq)
    assert all(u > 0 for u in p.units.values())
