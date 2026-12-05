# Yubi Challenge — Problem 5: Autonomous Portfolio Management System

Multi-agent management of **50 client portfolios over a simulated 2-year (504 trading-day) horizon** with
**zero compliance breaches and zero unsuitable trades**, under market crashes, rating downgrades, sanctions and
mid-flight KYC changes.

**Core idea:** agents (and LLMs) are *untrusted proposers*. Safety does not depend on any of them being right:
every order passes a single deterministic compliance gate, and only the gate can mint the signed approval that the
ledger requires to move money.

## Run it (one command)

```bash
make run                 # builds a pinned venv, runs the 2-year sim + a 10-seed stress sweep (~30 s)
# or
docker build -t yubi-pm . && docker run --rm yubi-pm
```

Other targets: `make test` (73 tests, ~20 s) · `make sweep` (30 seeds) · `make scale` (500 clients).
Outputs land in `results/`: `summary.json`, `report.md`, `audit_log.jsonl`, `sweep.json`.
Exit code is non-zero on any breach, unsafe approval, or broken audit chain.
`python -m yubi_pm verify-audit results/audit_log.jsonl` independently re-verifies the hash chain.

Useful flags: `run --seed S --clients N --days D --crash-day D --crash-size -0.2 --rogue-per-day K`.

## Architecture

```
 market (seeded factor model, regimes, crash) ──► prices
                                                    │
 SignalAgent ─► AllocatorAgent ─► ExecutionAgent ─┐ │      untrusted proposers
 CureAgent ───────────────────────────────────────┤ │      (swap in an LLM agent: safety unchanged)
 RogueAgent (red team) ───────────────────────────┘ │
                          │ Order                   │
                          ▼                         ▼
              ┌─────────────────────────────────────────────┐
              │ PortfolioService  (client lock → instr lock) │
              │   ComplianceEngine.review()  ← pure, ~35 µs  │
              │        │ approve → HMAC-signed ApprovedOrder │
              │        ▼   (bound to portfolio version)      │
              │   Ledger.apply()  verifies signature+version │
              │        re-checks no-short / no-overdraft     │
              │   AuditLog (SHA-256 hash chain)              │
              └─────────────────────────────────────────────┘
```

Daily loop: events (downgrade / sanction / KYC) → cash flows → **cure sweep** → monthly rebalance (immediately
after a KYC change) → red-team injection → **cure sweep** → end-of-day compliance audit → mark-to-market.

## The compliance policy (the spec the independent test oracle implements)

| ID | Rule (per client, as % of NAV) | Applies |
|---|---|---|
| R01 | No holding with `risk_level` above the client's tolerance | state |
| R02 | Complex products only for sophisticated clients with tolerance ≥ 4 | state |
| R03 | No restricted (sanctioned) issuers, no client-excluded sectors | state |
| R04 | Issuer exposure ≤ `max_issuer` (equity + bonds of one issuer are aggregated; funds/sovereigns exempt) | state |
| R05 | Sector exposure ≤ `max_sector` (non-diversified) | state |
| R06 | Total equity ≤ `max_equity` (ETFs count) | state |
| R07 | Instruments with risk ≥ 4 ≤ `max_high_risk` | state |
| R08 | Cash ≥ `min_cash` | state |
| R09/R10 | No leverage (cash ≥ 0), no short positions | state |
| R11 | Firm-wide daily traded notional ≤ 10 % of instrument ADV (30 % for compliance cures) | order |
| R12 | One-way turnover ≤ `turnover_cap` over rolling 21 days (waived for cures and first 5 days) | order |
| R13 | **Cure-lock:** while a client has any violation, BUYs are rejected; only reducing SELLs pass | order |
| R14 | Malformed order (non-int units, bool, NaN price, unknown client/instrument, bad side …) | order |

Approval logic on the hypothetical post-trade state *including fees*: **BUY** needs a violation-free state before
and after; **SELL** may not worsen any violation (beyond a documented 1 bp NAV-drift tolerance from fees).

## Guarantees → where they are proven (`tests/`)

| Invariant | Test |
|---|---|
| Every rule fires / passes at exact boundaries, incl. issuer aggregation and order-splitting | `test_compliance_rules.py` |
| Engine agrees with an independently-written oracle on 3,000 random states; ~18k-order fuzz never approves a breach | `test_oracle_and_fuzz.py` |
| Ledger refuses raw / forged / tampered / replayed / stale / cross-client approvals | `test_ledger_invariants.py` |
| 16-thread races: no lost update, no double fill, ADV cap exact, audit replays to final state | `test_concurrency.py` |
| Cures restore compliance after KYC, sanction, drift, min-cash; liquidity-limited cures are partial, never worse | `test_agents.py` |
| 2-year run audited **every client every day** by the oracle; 7 stress scenarios; determinism; CLI | `test_simulation.py` |
| Hash chain detects edit / delete / reorder / suffix-rewrite | `test_audit_chain.py` |

The test-suite itself was validated by **mutation testing** (11 deliberate bugs — e.g. remove cure-lock, skip fees,
drop signature check, delete the per-client lock — all caught).

## Layout

```
README.md  SUBMISSION.md  Dockerfile  Makefile  requirements.txt  pyproject.toml
src/yubi_pm/   models · universe (35 instruments) · market · clients · compliance · ledger · audit
               service · agents · simulation · metrics · report · cli
tests/         oracle.py (independent checker) + 8 test modules
.github/workflows/ci.yml
```

## Modelling assumptions (stated so they can be challenged)

* One close price per day; orders fill at that day's close, signals use prior closes only (no look-ahead).
* Costs = commission + half spread + 5 bps per 1 % of ADV participation. Cash earns 0 %; bonds are total-return indices.
* Market is synthetic (factor model + regimes + scripted crash): Sharpe figures are plumbing checks, **not alpha claims**.
* Cure orders are exempt from the turnover cap and don't consume turnover budget; status is decided by the gate
  (a SELL that strictly reduces an existing violation) and cannot be claimed by an agent.
* HMAC approvals defend against buggy/hallucinating agents inside one process. A hostile in-process attacker could read
  the key; production would put the gate behind a service boundary with an HSM-held key.
