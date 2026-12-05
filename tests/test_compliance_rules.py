"""One+ test per compliance rule, incl. exact boundaries and adversarial edge cases."""
import math

import pytest

from conftest import buy, make_client, pf, sell
from yubi_pm.compliance import (R01, R02, R03, R04, R05, R06, R07, R08, R09, R10, R11, R12, R13, R14)
from yubi_pm.models import Order, Side


def reasons(engine, client, portfolio, order, prices, vol=0.0):
    return set(engine.review(client, portfolio, order, prices, vol).reasons)


def test_clean_small_buy_is_approved_and_signed(engine, flat_prices):
    c = make_client()
    d = engine.review(c, pf(1_000_000), buy("ETF_BROAD", 500), flat_prices)
    assert d.ok and not d.reasons
    assert engine.signer.verify(d.approved)


def test_r01_suitability_blocks_risk_above_tolerance(engine, flat_prices):
    c = make_client(risk_tolerance=2)
    assert R01 in reasons(engine, c, pf(1_000_000), buy("TECH_1", 100), flat_prices)   # risk 4
    assert R01 in reasons(engine, c, pf(1_000_000), buy("ETF_BROAD", 100), flat_prices)  # risk 3
    assert engine.review(c, pf(1_000_000), buy("GOV_MID", 100), flat_prices).ok          # risk 1


def test_r02_complex_needs_sophistication_and_tolerance(engine, flat_prices):
    assert R02 in reasons(engine, make_client(risk_tolerance=5, sophisticated=False), pf(1e6),
                          buy("CRYPTO_ETP", 10), flat_prices)
    # sophisticated flag alone is useless at tolerance 3 (also fails suitability)
    assert R02 in reasons(engine, make_client(risk_tolerance=3, sophisticated=True), pf(1e6),
                          buy("CRYPTO_ETP", 10), flat_prices)
    ok = make_client(risk_tolerance=5, sophisticated=True, max_high_risk=0.45, max_equity=0.9)
    assert engine.review(ok, pf(1e6), buy("CRYPTO_ETP", 100), flat_prices).ok


def test_r03_excluded_sector_and_restricted_issuer(engine, universe, flat_prices):
    c = make_client(risk_tolerance=5, excluded_sectors=frozenset({"ENERGY"}), max_high_risk=0.4)
    assert R03 in reasons(engine, c, pf(1e6), buy("ENERGY_1", 10), flat_prices)
    assert R03 in reasons(engine, c, pf(1e6), buy("IG_3", 10), flat_prices)      # ENERGY-sector bond
    c2 = make_client(risk_tolerance=5, max_high_risk=0.4)
    assert engine.review(c2, pf(1e6), buy("TECH_1", 10), flat_prices).ok
    universe.restrict_issuer("CO_TECH_1")
    assert R03 in reasons(engine, c2, pf(1e6), buy("TECH_1", 10), flat_prices)
    assert R03 in reasons(engine, c2, pf(1e6), buy("IG_2", 10), flat_prices)      # same issuer, bond


def test_r04_issuer_cap_exact_boundary(engine, flat_prices):
    c = make_client()
    p = pf(1_000_000)
    ok_units = max(u for u in range(900, 1100) if engine.review(c, p, buy("FIN_1", u), flat_prices).ok)
    assert 900 < ok_units < 1000                      # fees shave NAV, so exactly-10% is rejected
    d = engine.review(c, p, buy("FIN_1", ok_units + 1), flat_prices)
    assert R04 in d.reasons


def test_r04_issuer_exposure_aggregates_equity_and_bond(engine, flat_prices):
    c = make_client()
    p = pf(920_000, {"FIN_1": 800})                   # 8% in CO_FIN_1 equity
    assert engine.review(c, p, buy("IG_1", 100), flat_prices).ok            # +1% -> 9%: ok
    assert R04 in reasons(engine, c, p, buy("IG_1", 300), flat_prices)     # +3% -> 11%: blocked


def test_r05_sector_cap(engine, flat_prices):
    c = make_client()
    p = pf(1_000_000 - 270_000, {"FIN_1": 900, "FIN_2": 900, "FIN_3": 900})
    assert R05 in reasons(engine, c, p, buy("FIN_4", 500), flat_prices)
    assert engine.review(c, p, buy("HEALTH_1", 500), flat_prices).ok


def test_r06_equity_limit_applies_to_etfs_too(engine, flat_prices):
    c = make_client()
    p = pf(450_000, {"ETF_BROAD": 5500})
    assert R06 in reasons(engine, c, p, buy("ETF_WORLD", 1000), flat_prices)


def test_r07_high_risk_limit(engine, flat_prices):
    c = make_client(risk_tolerance=4, max_high_risk=0.30, max_equity=0.8)
    p = pf(1_000_000 - 270_000, {"HY_2": 900, "HY_3": 900, "TECH_2": 900})
    assert R07 in reasons(engine, c, p, buy("TECH_4", 500), flat_prices)


def test_r08_min_cash_buffer(engine, flat_prices):
    c = make_client()
    p = pf(60_000, {"ETF_BROAD": 5000, "GOV_MID": 4400})
    assert R08 in reasons(engine, c, p, buy("GOLD", 300), flat_prices)
    assert engine.review(c, p, buy("GOLD", 50), flat_prices).ok


def test_r09_no_leverage(engine, flat_prices):
    assert R09 in reasons(engine, make_client(), pf(1_000_000), buy("GOV_SHORT", 20_000), flat_prices)


def test_r10_no_short_selling(engine, flat_prices):
    c = make_client()
    assert R10 in reasons(engine, c, pf(1e6), sell("GOLD", 10), flat_prices)
    assert R10 in reasons(engine, c, pf(9e5, {"GOLD": 1000}), sell("GOLD", 1001), flat_prices)
    assert engine.review(c, pf(9e5, {"GOLD": 1000}), sell("GOLD", 1000), flat_prices).ok


def test_r11_liquidity_blocks_order_splitting(engine, flat_prices):
    rich = make_client(risk_tolerance=4, max_high_risk=0.30, initial_capital=1e9)
    p = pf(1e9)
    cap = engine.participation_cap * engine.universe.instruments["HY_3"].adv       # 2.5M
    first = buy("HY_3", 15_000)                                                    # 1.5M
    assert engine.review(rich, p, first, flat_prices, 0.0).ok
    # same order again after 1.5M already traded firm-wide today -> 3.0M > cap
    assert R11 in reasons(engine, rich, p, first, flat_prices, 1_500_000.0)
    assert 3_000_000 > cap


def test_r12_turnover_cap_enforced_over_rolling_window(make_service, flat_prices):
    c = make_client()
    svc = make_service([c])
    first_reject = None
    for k in range(30):
        o = buy("ETF_BROAD", 600, day=50) if k % 2 == 0 else sell("ETF_BROAD", 600, day=50)
        d = svc.submit(o, flat_prices)
        if not d.ok:
            first_reject = (k, d.reasons)
            break
    assert first_reject is not None and R12 in first_reject[1]
    assert 8 <= first_reject[0] <= 12
    p = svc.portfolios["T1"]
    assert p.turnover_notional(50, 21) / (2 * p.nav(flat_prices)) <= c.turnover_cap + 1e-9
    # 22 days later the window has rolled: trading is possible again
    assert svc.submit(buy("ETF_BROAD", 600, day=72), flat_prices).ok


def test_onboarding_waives_turnover_cap(engine, flat_prices):
    c = make_client(turnover_cap=0.05)
    assert R12 not in reasons(engine, c, pf(1e6, day=0), buy("ETF_BROAD", 3000, day=1), flat_prices)
    assert R12 in reasons(engine, c, pf(1e6, day=0), buy("ETF_BROAD", 3000, day=40), flat_prices)


def test_r13_cure_lock_freezes_buys_but_allows_reducing_sells(engine, flat_prices):
    c = make_client(risk_tolerance=3)
    p = pf(900_000, {"TECH_1": 1000})                  # unsuitable holding (risk 4 > 3)
    assert R13 in reasons(engine, c, p, buy("GOV_SHORT", 100), flat_prices)
    d = engine.review(c, p, sell("TECH_1", 1000), flat_prices)
    assert d.ok and d.is_cure
    partial = engine.review(c, p, sell("TECH_1", 400), flat_prices)
    assert partial.ok and partial.is_cure


def test_sell_of_unrelated_asset_is_not_a_cure(engine, flat_prices):
    c = make_client()
    d = engine.review(c, pf(900_000, {"GOLD": 1000}), sell("GOLD", 100), flat_prices)
    assert d.ok and not d.is_cure


def test_cures_get_higher_liquidity_cap_than_ordinary_sells(engine, flat_prices):
    adv = engine.universe.instruments["HY_3"].adv                       # 25M: normal cap 2.5M, cure cap 7.5M
    holding = {"HY_3": 50_000}                                          # 5M position
    unsuitable = make_client(risk_tolerance=2, initial_capital=50e6)    # HY is unsuitable -> sale is a cure
    d = engine.review(unsuitable, pf(45e6, holding), sell("HY_3", 50_000), flat_prices)
    assert d.ok and d.is_cure
    suitable = make_client(risk_tolerance=4, max_high_risk=0.3, initial_capital=50e6)
    assert R11 in reasons(engine, suitable, pf(45e6, holding), sell("HY_3", 50_000), flat_prices)
    # ...but even a cure cannot exceed the cure cap (10M > 7.5M): must be split across days
    big = make_client(risk_tolerance=2, initial_capital=10e6)
    d = engine.review(big, pf(0.0, {"HY_3": 100_000}), sell("HY_3", 100_000), flat_prices)
    assert not d.ok and R11 in d.reasons
    assert engine.review(big, pf(0.0, {"HY_3": 70_000}), sell("HY_3", 70_000), flat_prices).ok
    assert 0.30 * adv == pytest.approx(7_500_000)


@pytest.mark.parametrize("bad_order", [
    Order("T1", "GOLD", Side.BUY, 0, 100),
    Order("T1", "GOLD", Side.BUY, -5, 100),
    Order("T1", "GOLD", Side.BUY, 2.5, 100),
    Order("T1", "GOLD", Side.BUY, True, 100),
    Order("T1", "GOLD", Side.BUY, "10", 100),
    Order("T1", "GOLD", Side.BUY, None, 100),
    Order("T1", "NOPE", Side.BUY, 10, 100),
    Order("T1", None, Side.BUY, 10, 100),
    Order("T1", "GOLD", "HOLD", 10, 100),
    Order("OTHER", "GOLD", Side.BUY, 10, 100),
])
def test_r14_malformed_orders_rejected_without_exceptions(engine, flat_prices, bad_order):
    d = engine.review(make_client(), pf(1e6), bad_order, flat_prices)
    assert not d.ok and R14 in d.reasons


@pytest.mark.parametrize("px", [0.0, -1.0, math.nan, math.inf])
def test_r14_bad_prices_rejected(engine, flat_prices, px):
    prices = dict(flat_prices, GOLD=px)
    assert R14 in reasons(engine, make_client(), pf(1e6), buy("GOLD", 10), prices)


def test_cost_never_makes_a_borderline_buy_overdraft(engine, flat_prices):
    c = make_client(min_cash=0.0, max_equity=1.0, max_issuer=1.0, turnover_cap=5.0)
    p = pf(10_000.0)
    d = engine.review(c, p, buy("GOV_SHORT", 100), flat_prices)       # 10,000 notional + fees > cash
    assert not d.ok and R09 in d.reasons
