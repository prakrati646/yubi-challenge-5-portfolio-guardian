"""INDEPENDENT compliance oracle used only by the tests.

Written separately from src/yubi_pm/compliance.py (plain loops, no shared helpers, spec-first):
the spec is the policy table in README.md. If engine and oracle ever disagree, a test fails.
"""
from __future__ import annotations

TOL = 1e-9


def oracle_violations(client, instruments, restricted_issuers, units, cash, prices):
    """Return {(rule, subject): magnitude} for every limit breached by this portfolio state."""
    holdings = [(iid, u) for iid, u in units.items() if u != 0]
    nav = cash
    for iid, u in holdings:
        nav += u * prices[iid]
    out = {}
    if nav <= 0:
        return {("NAV", "nav"): 1.0}

    def weight(iid, u):
        return u * prices[iid] / nav

    # 1. suitability: nothing riskier than the client's tolerance
    w = sum(weight(i, u) for i, u in holdings if instruments[i].risk_level > client.risk_tolerance)
    if w > TOL:
        out[("SUIT", "")] = w
    # 2. complex products need a sophisticated client with tolerance >= 4
    allowed = client.sophisticated and client.risk_tolerance >= 4
    w = sum(weight(i, u) for i, u in holdings if instruments[i].complex_product and not allowed)
    if w > TOL:
        out[("COMPLEX", "")] = w
    # 3. restricted issuers / excluded sectors
    w = sum(weight(i, u) for i, u in holdings
            if instruments[i].issuer in restricted_issuers or instruments[i].sector in client.excluded_sectors)
    if w > TOL:
        out[("RESTRICTED", "")] = w
    # 4/5. issuer and sector caps (diversified funds / sovereigns exempt)
    for key, cap, attr in (("ISSUER", client.max_issuer, "issuer"), ("SECTOR", client.max_sector, "sector")):
        names = {getattr(instruments[i], attr) for i, _ in holdings if not instruments[i].diversified}
        for n in names:
            tot = sum(weight(i, u) for i, u in holdings
                      if not instruments[i].diversified and getattr(instruments[i], attr) == n)
            if tot > cap + TOL:
                out[(key, n)] = tot - cap
    # 6. equity limit
    eq = sum(weight(i, u) for i, u in holdings if instruments[i].asset_class.value == "EQUITY")
    if eq > client.max_equity + TOL:
        out[("EQUITY", "")] = eq - client.max_equity
    # 7. high-risk limit
    hr = sum(weight(i, u) for i, u in holdings if instruments[i].risk_level >= 4)
    if hr > client.max_high_risk + TOL:
        out[("HIGHRISK", "")] = hr - client.max_high_risk
    # 8. cash buffer
    if cash / nav < client.min_cash - TOL:
        out[("MINCASH", "")] = client.min_cash - cash / nav
    # 9/10. no leverage, no shorts
    if cash < -TOL:
        out[("LEVERAGE", "")] = -cash / nav
    short_w = sum(-weight(i, u) for i, u in holdings if u < 0)
    if short_w > TOL:
        out[("SHORT", "")] = short_w
    return out


def oracle_for_service(service, cid, prices):
    p = service.portfolios[cid]
    return oracle_violations(service.profiles[cid], service.universe.instruments,
                             service.universe.restricted_issuers, p.units, p.cash, prices)
