"""The ledger is the only code that mutates a Portfolio. It accepts ONLY signed, version-bound
ApprovedOrders, re-checks the hard accounting invariants (no short, no overdraft) and commits
atomically (new state computed first, then swapped in)."""
from __future__ import annotations

from dataclasses import dataclass

from .compliance import ApprovedOrder, Signer
from .models import Portfolio, Side


class InvariantViolation(Exception):
    pass


class InvalidApproval(InvariantViolation):
    pass


class StaleApproval(InvariantViolation):
    pass


@dataclass(frozen=True)
class Fill:
    client_id: str
    instrument_id: str
    side: Side
    units: int
    price: float
    cost: float
    notional: float
    version_after: int
    is_cure: bool


class Ledger:
    def __init__(self, signer: Signer):
        self._signer = signer

    def apply(self, portfolio: Portfolio, approved: ApprovedOrder) -> Fill:
        if not isinstance(approved, ApprovedOrder):
            raise InvalidApproval("ledger accepts only ApprovedOrder (raw orders are rejected)")
        o = approved.order
        if o.client_id != portfolio.client_id:
            raise InvalidApproval("approval belongs to a different client")
        if not self._signer.verify(approved):
            raise InvalidApproval("bad signature")
        if approved.portfolio_version != portfolio.version:
            raise StaleApproval(f"approval for v{approved.portfolio_version}, portfolio at v{portfolio.version}")

        notional = o.units * approved.price
        held = portfolio.units.get(o.instrument_id, 0)
        if o.side is Side.SELL:
            new_units, new_cash = held - o.units, portfolio.cash + notional - approved.cost
        else:
            new_units, new_cash = held + o.units, portfolio.cash - notional - approved.cost
        if new_units < 0:
            raise InvariantViolation("short position")
        if new_cash < -1e-9:
            raise InvariantViolation("negative cash")

        # ---- commit
        if new_units == 0:
            portfolio.units.pop(o.instrument_id, None)
        else:
            portfolio.units[o.instrument_id] = new_units
        portfolio.cash = max(0.0, new_cash)
        portfolio.version += 1
        if not approved.is_cure:           # compliance-mandated cures don't consume the turnover budget
            portfolio.trades.append((o.day, notional))
        while portfolio.trades and portfolio.trades[0][0] < o.day - 63:
            portfolio.trades.popleft()
        return Fill(o.client_id, o.instrument_id, o.side, o.units, approved.price,
                    approved.cost, notional, portfolio.version, approved.is_cure)

    @staticmethod
    def external_flow(portfolio: Portfolio, amount: float) -> None:
        """Client cash contribution (+) or withdrawal (-). Never allowed to overdraft."""
        if portfolio.cash + amount < -1e-9:
            raise InvariantViolation("withdrawal exceeds cash")
        portfolio.cash = max(0.0, portfolio.cash + amount)
        portfolio.version += 1
