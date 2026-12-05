import random

import numpy as np

from conftest import make_client, pf
from oracle import oracle_for_service
from yubi_pm.agents import AllocatorAgent, CureAgent, SignalAgent
from yubi_pm.clients import generate_clients, reprofile
from yubi_pm.market import simulate_market
from yubi_pm.models import Order, Side
from yubi_pm.simulation import cure_client


def test_allocator_output_is_compliant_ex_ante(universe, engine):
    """Materialise targets at NAV=10M for 300 random clients under shocks: must pass the gate's own rules."""
    rng = random.Random(3)
    alloc = AllocatorAgent(engine)
    universe.restrict_issuer("CO_ENERGY_2")
    universe.downgrade_to_hy("IG_3")
    prices = {i: 100.0 for i in universe.order}
    for c in generate_clients(300, seed=11):
        scores = {i: rng.gauss(0, 1) for i in universe.order}
        w = alloc.target_weights(c, universe, scores)
        assert sum(w.values()) <= 1 - c.min_cash + 1e-9
        units = {i: int(x * 10_000_000 / 100.0) for i, x in w.items()}
        cash = 10_000_000 - sum(units.values()) * 100.0
        assert engine.state_violations(c, units, cash, prices) == {}, c


def test_signal_uses_only_past_prices(universe):
    m = simulate_market(universe, 200, seed=1, crash_day=None)
    sig = SignalAgent()
    base, _ = sig.compute(m.prices[:150])
    perturbed = m.prices.copy()
    perturbed[150:] *= 3.0                        # the future changes wildly
    again, _ = sig.compute(perturbed[:150])
    assert np.array_equal(base, again)


def _setup(make_service, universe, client, units, cash):
    svc = make_service([client])
    p = svc.portfolios[client.client_id]
    p.units.update(units)
    p.cash = cash
    return svc, p


def test_cure_after_kyc_downgrade_sells_only_and_restores_compliance(universe, make_service, flat_prices):
    c = make_client(risk_tolerance=4, max_high_risk=0.3, max_equity=0.8)
    svc, p = _setup(make_service, universe, c,
                    {"TECH_2": 900, "HY_2": 900, "ETF_BROAD": 2000, "GOV_MID": 3000}, 1_000_000 - 680_000)
    assert oracle_for_service(svc, "T1", flat_prices) == {}
    svc.update_profile(reprofile(c, 2, 1))        # now only risk<=2 assets are allowed
    assert oracle_for_service(svc, "T1", flat_prices) != {}
    n = cure_client(svc, CureAgent(svc.engine), "T1", flat_prices, day=100)
    assert n >= 3 and oracle_for_service(svc, "T1", flat_prices) == {}
    assert all(e["data"]["side"] == "SELL" for e in svc.audit.entries if e["kind"] == "fill")


def test_cure_after_sanction(universe, make_service, flat_prices):
    c = make_client()
    svc, _ = _setup(make_service, universe, c, {"ENERGY_2": 500, "IG_3": 300, "GOV_MID": 3000}, 620_000)
    universe.restrict_issuer("CO_ENERGY_2")
    cure_client(svc, CureAgent(svc.engine), "T1", flat_prices, day=100)
    assert oracle_for_service(svc, "T1", flat_prices) == {}
    assert "ENERGY_2" not in svc.portfolios["T1"].units


def test_cure_after_price_drift_breaches_concentration(universe, make_service, flat_prices):
    c = make_client()
    svc, _ = _setup(make_service, universe, c, {"FIN_1": 900, "GOV_MID": 5000}, 410_000)
    drift = dict(flat_prices, FIN_1=200.0)                     # position doubles in value -> ~30% weight
    assert oracle_for_service(svc, "T1", drift) != {}
    cure_client(svc, CureAgent(svc.engine), "T1", drift, day=100)
    assert oracle_for_service(svc, "T1", drift) == {}


def test_cure_restores_min_cash(universe, make_service, flat_prices):
    c = make_client()
    svc, _ = _setup(make_service, universe, c, {"GOV_MID": 5000, "ETF_BROAD": 5000}, 0.0)
    assert oracle_for_service(svc, "T1", flat_prices) != {}
    cure_client(svc, CureAgent(svc.engine), "T1", flat_prices, day=100)
    assert oracle_for_service(svc, "T1", flat_prices) == {}


def test_liquidity_constrained_cure_is_partial_and_never_worsens(universe, make_service, flat_prices):
    c = make_client(risk_tolerance=2, initial_capital=10e6)
    svc, _ = _setup(make_service, universe, c, {"HY_3": 100_000}, 0.0)     # 10M position, cure cap 7.5M/day
    svc.begin_day(100)
    cure_client(svc, CureAgent(svc.engine), "T1", flat_prices, day=100)
    left = svc.portfolios["T1"].units.get("HY_3", 0)
    assert 0 < left < 100_000                                   # partially cured today
    svc.begin_day(101)
    cure_client(svc, CureAgent(svc.engine), "T1", flat_prices, day=101)
    assert "HY_3" not in svc.portfolios["T1"].units             # finished next day
