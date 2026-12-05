"""Investable universe (35 instruments) plus the market-model parameters of each."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, FrozenSet, List

from .models import AssetClass, Instrument

SECTORS = ["TECH", "FIN", "ENERGY", "HEALTH", "CONSUMER"]
_SECTOR_RISK = {"TECH": 4, "ENERGY": 4, "FIN": 3, "HEALTH": 3, "CONSUMER": 2}
_SECTOR_BETA = {"TECH": 1.4, "ENERGY": 1.1, "FIN": 1.2, "HEALTH": 0.8, "CONSUMER": 0.7}
_SECTOR_VOL = {"TECH": 0.34, "ENERGY": 0.30, "FIN": 0.26, "HEALTH": 0.20, "CONSUMER": 0.18}


@dataclass(frozen=True)
class MarketParams:
    mu: float      # annual drift (total-return index: bond carry is folded into drift)
    sigma: float   # annual target volatility
    beta: float    # loading on market factor
    sector: str    # sector-factor group ("" = none)


class Universe:
    """Mutable registry so corporate events (downgrades, sanctions) can be applied."""

    def __init__(self, instruments: List[Instrument], params: Dict[str, MarketParams]):
        self.instruments: Dict[str, Instrument] = {i.id: i for i in instruments}
        self.order: List[str] = [i.id for i in instruments]
        self.index: Dict[str, int] = {iid: k for k, iid in enumerate(self.order)}
        self.params = params
        self.restricted_issuers: FrozenSet[str] = frozenset()

    def replace(self, inst: Instrument) -> None:
        self.instruments[inst.id] = inst

    def restrict_issuer(self, issuer: str) -> None:
        self.restricted_issuers = self.restricted_issuers | {issuer}

    def downgrade_to_hy(self, instrument_id: str) -> Instrument:
        old = self.instruments[instrument_id]
        new = Instrument(
            id=old.id, asset_class=AssetClass.HY_CREDIT, sector=old.sector, issuer=old.issuer,
            risk_level=4, adv=old.adv * 0.5, spread_bps=old.spread_bps * 3,
            complex_product=old.complex_product, diversified=old.diversified,
        )
        self.replace(new)
        return new


def build_universe() -> Universe:
    insts: List[Instrument] = []
    params: Dict[str, MarketParams] = {}

    # 20 single-name equities: 4 per sector
    for sector in SECTORS:
        for k in range(1, 5):
            iid = f"{sector}_{k}"
            insts.append(Instrument(iid, AssetClass.EQUITY, sector, f"CO_{sector}_{k}",
                                    _SECTOR_RISK[sector], adv=200e6, spread_bps=4.0))
            params[iid] = MarketParams(0.06 + 0.012 * k, _SECTOR_VOL[sector] + 0.01 * (k - 2),
                                       _SECTOR_BETA[sector] + 0.05 * (k - 2), sector)

    # 2 diversified equity ETFs
    for iid, mu in (("ETF_BROAD", 0.075), ("ETF_WORLD", 0.07)):
        insts.append(Instrument(iid, AssetClass.EQUITY, "BROAD", iid, 3, adv=800e6,
                                spread_bps=2.0, diversified=True))
        params[iid] = MarketParams(mu, 0.15, 1.0, "")

    # 4 sovereign bond funds (exempt from issuer caps)
    for iid, risk, sigma, mu in (("GOV_SHORT", 1, 0.02, 0.030), ("GOV_MID", 1, 0.05, 0.035),
                                 ("GOV_LONG", 2, 0.09, 0.040), ("GOV_TIPS", 1, 0.045, 0.032)):
        insts.append(Instrument(iid, AssetClass.GOV_BOND, "SOVEREIGN", "SOV", risk, adv=600e6,
                                spread_bps=1.0, diversified=True))
        params[iid] = MarketParams(mu, sigma, -0.05, "")

    # 4 investment-grade corporates; issuers deliberately overlap with equity issuers
    for k, (sector, ek) in enumerate((("FIN", 1), ("TECH", 1), ("ENERGY", 1), ("HEALTH", 1)), 1):
        iid = f"IG_{k}"
        insts.append(Instrument(iid, AssetClass.IG_CREDIT, sector, f"CO_{sector}_{ek}", 2,
                                adv=60e6, spread_bps=8.0))
        params[iid] = MarketParams(0.045, 0.06, 0.10, "")

    # 3 high-yield corporates
    for k, (sector, ek) in enumerate((("ENERGY", 2), ("CONSUMER", 2), ("TECH", 3)), 1):
        iid = f"HY_{k}"
        insts.append(Instrument(iid, AssetClass.HY_CREDIT, sector, f"CO_{sector}_{ek}", 4,
                                adv=25e6, spread_bps=20.0))
        params[iid] = MarketParams(0.075, 0.11, 0.35, "")

    insts.append(Instrument("GOLD", AssetClass.COMMODITY, "COMMODITY", "GOLD", 3, adv=400e6,
                            spread_bps=3.0, diversified=True))
    params["GOLD"] = MarketParams(0.04, 0.15, 0.0, "")

    insts.append(Instrument("CRYPTO_ETP", AssetClass.CRYPTO, "CRYPTO", "CRYPTO", 5, adv=150e6,
                            spread_bps=25.0, complex_product=True, diversified=True))
    params["CRYPTO_ETP"] = MarketParams(0.10, 0.65, 1.5, "")

    return Universe(insts, params)
