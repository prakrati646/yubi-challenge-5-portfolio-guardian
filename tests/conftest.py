import hashlib
from dataclasses import replace

import pytest

from yubi_pm.audit import AuditLog
from yubi_pm.clients import generate_clients
from yubi_pm.compliance import ComplianceEngine, Signer
from yubi_pm.ledger import Ledger
from yubi_pm.market import simulate_market
from yubi_pm.models import ClientProfile, Order, Portfolio, Side
from yubi_pm.service import PortfolioService
from yubi_pm.universe import build_universe


def make_client(cid="T1", **kw) -> ClientProfile:
    base = dict(client_id=cid, risk_tolerance=3, sophisticated=False, excluded_sectors=frozenset(),
                max_issuer=0.10, max_sector=0.30, max_equity=0.60, max_high_risk=0.0, min_cash=0.05,
                turnover_cap=0.30, initial_capital=1_000_000.0)
    base.update(kw)
    return ClientProfile(**base)


@pytest.fixture
def universe():
    return build_universe()


@pytest.fixture
def signer():
    return Signer(hashlib.sha256(b"test-key").digest())


@pytest.fixture
def engine(universe, signer):
    return ComplianceEngine(universe, signer)


@pytest.fixture
def flat_prices(universe):
    return {iid: 100.0 for iid in universe.order}


@pytest.fixture
def make_service(universe, engine, signer):
    def _make(clients):
        return PortfolioService(universe, clients, engine, Ledger(signer), AuditLog())
    return _make


def pf(cash, units=None, day=0, cid="T1") -> Portfolio:
    return Portfolio(cid, cash, opened_day=day, units=dict(units or {}))


def buy(iid, units, day=100, cid="T1"):
    return Order(cid, iid, Side.BUY, units, day, "test")


def sell(iid, units, day=100, cid="T1"):
    return Order(cid, iid, Side.SELL, units, day, "test")
