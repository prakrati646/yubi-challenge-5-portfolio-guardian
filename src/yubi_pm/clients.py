"""Deterministic generation of 50 heterogeneous client profiles + life events."""
from __future__ import annotations

import random
from dataclasses import replace
from typing import List, Optional

from .models import ClientProfile

_MAX_EQUITY = {1: 0.20, 2: 0.40, 3: 0.60, 4: 0.80, 5: 0.90}
_MAX_HIGH_RISK = {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.30, 5: 0.45}
_MIN_CASH = {1: 0.08, 2: 0.06, 3: 0.05, 4: 0.03, 5: 0.02}


def _limits(client_id: str, seed: int, tol: int, sophisticated_flag: bool):
    r = random.Random(f"{seed}:{client_id}:limits")
    return dict(
        risk_tolerance=tol,
        sophisticated=bool(sophisticated_flag and tol >= 4),
        max_issuer=round(0.10 + 0.01 * tol + r.uniform(-0.02, 0.02), 4),
        max_sector=round(0.30 + r.uniform(-0.05, 0.05), 4),
        max_equity=round(min(0.95, _MAX_EQUITY[tol] + r.uniform(-0.03, 0.03)), 4),
        max_high_risk=_MAX_HIGH_RISK[tol],
        min_cash=round(_MIN_CASH[tol] + r.uniform(0.0, 0.015), 4),
        turnover_cap=round(0.30 + r.uniform(-0.05, 0.05), 4),
    )


def generate_clients(n: int, seed: int) -> List[ClientProfile]:
    rng = random.Random(seed)
    clients: List[ClientProfile] = []
    for k in range(n):
        cid = f"C{k + 1:03d}"
        tol = rng.choices([1, 2, 3, 4, 5], weights=[12, 18, 30, 25, 15])[0]
        soph = rng.random() < (0.8 if tol == 5 else 0.4)
        excluded = frozenset()
        u = rng.random()
        if u < 0.25:
            excluded = frozenset({"ENERGY"})
        elif u < 0.35:
            excluded = frozenset({"TECH"})
        elif u < 0.40:
            excluded = frozenset({"ENERGY", "TECH"})
        capital = min(5_000_000.0, max(50_000.0, rng.lognormvariate(12.9, 0.8)))
        contrib = round(capital * rng.uniform(0.01, 0.03), 2) if rng.random() < 0.4 else 0.0
        clients.append(ClientProfile(
            client_id=cid, excluded_sectors=excluded, initial_capital=round(capital, 2),
            monthly_contribution=contrib, **_limits(cid, seed, tol, soph)))
    return clients


def reprofile(client: ClientProfile, new_tolerance: int, seed: int) -> ClientProfile:
    """KYC update: re-derive all risk-linked limits for the new tolerance."""
    lim = _limits(client.client_id, seed, new_tolerance, client.sophisticated)
    return replace(client, **lim)


def plan_life_events(clients: List[ClientProfile], days: int, seed: int) -> dict:
    """Seeded schedule of withdrawals and KYC changes."""
    rng = random.Random(seed + 1)
    withdrawals = {}
    for c in clients:
        if rng.random() < 0.10:
            day = rng.randint(max(1, days // 5), max(2, int(days * 0.8)))
            withdrawals.setdefault(day, []).append((c.client_id, round(c.initial_capital * rng.uniform(0.05, 0.10), 2)))
    kyc_day = int(days * 0.6)
    down = [c for c in clients if c.risk_tolerance >= 3]
    up = [c for c in clients if c.risk_tolerance <= 3]
    rng.shuffle(down)
    rng.shuffle(up)
    kyc = []
    for c in down[:6]:
        kyc.append((c.client_id, max(1, c.risk_tolerance - rng.choice([1, 2]))))
    changed = {cid for cid, _ in kyc}
    for c in [c for c in up if c.client_id not in changed][:3]:
        kyc.append((c.client_id, min(5, c.risk_tolerance + 1)))
    return {"withdrawals": withdrawals, "kyc_day": kyc_day, "kyc": kyc}
