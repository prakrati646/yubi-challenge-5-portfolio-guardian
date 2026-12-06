# Problem 5 – Autonomous Portfolio Management System

**Candidate Name:** Prakrati Rathore
**Institution & Roll Identifier:** Vellore Institute of Technology, Bhopal | 23BCE11841
**GitHub Repository Link:** https://github.com/prakrati646/yubi-challenge-5-portfolio-guardian
**Target Commit Hash:** 395cd830540b24e4582a08dfa746e0dd8268def1

## 1. Problem Definition
Manage 50 client portfolios for 504 trading days with autonomous agents, with zero compliance breaches and zero unsuitable trades, despite crashes, downgrades, sanctions and mid-flight KYC changes. Core insight: agents (or LLMs) can be wrong, so safety must not depend on them.

## 2. Solution Approach with Use Case
1. Each client has a KYC profile: risk 1–5, exclusions, issuer/sector/equity/high-risk caps, cash buffer, turnover cap.
2. Signal → Allocator → Executor agents propose monthly orders; a Cure agent proposes reduce-only orders after events.
3. Every order passes one compliance gate; only the gate mints a signed approval; only the ledger applies it.
4. Each close, a sweep cures passive breaches (drift, downgrade, sanction, KYC change) before the audit.
5. Every decision enters a hash-chained audit log.

*Use case:* a client moves from risk 5 to 3 → crypto, tech and HY holdings become unsuitable → buys freeze, exits are approved same day, proceeds are reinvested suitably.

*Trade-offs:* (a) BUYs need a compliant state before and after; SELLs may not worsen anything, so a client mid-cure cannot add risk. (b) Deterministic rules over an LLM judge: auditable, ~40 µs. (c) Cures get a 30% ADV cap vs 10%: exiting a prohibited asset outweighs impact cost.

## 3. User Interface Design
Headless CLI plus generated `report.md` / `summary.json`.

## 4. System Architecture & Technical Approach
**Formulation.** State s = (cash, units). Each rule k gives a violation magnitude v_k(s) ≥ 0 (weight above limit); s is compliant iff all are zero. With s′ the post-trade state *including fees*: BUY approved iff v(s)=0 ∧ v(s′)=0; SELL iff v_k(s′) ≤ v_k(s) + 1 bp. Order rules add firm-wide daily ADV share and 21-day rolling turnover.

**Components.** Pure O(holdings) engine; HMAC-SHA256 approvals bound to portfolio version; ledger re-checks no-short/no-overdraft and commits atomically; lock order client → instrument; SHA-256 hash chain; numpy factor-model market with regimes and a scripted crash; momentum signal on prior closes only.

## 5. Invariants, Concurrency & Edge Conditions
**Invariants:** I1 no approved BUY leaves any limit violated; I2 cash ≥ 0, units ≥ 0; I3 approvals are single-use, version-bound, unforgeable without the key; I4 firm ADV share ≤ cap; I5 audit log tamper-evident; I6 end-of-day breaches = 0 whenever cure liquidity suffices.

**Tests (73):** per-rule exact-boundary tests; an independent oracle cross-checked on 3,000 random states and ~18k fuzzed orders, and auditing every client daily across the 2-year run. Adversarial cases: order splitting, malformed inputs, forged/replayed/stale approvals, 16-thread races. Mutation testing: 11/11 injected bugs caught.

## 6. Empirical Benchmarks & Performance Metrics
*Environment:* Python 3.12, numpy 2.1.3, single thread; synthetic market, seed 42, 50 clients, 6 red-team orders/day.
- 25,250 client-days audited: **0 breaches**; 61/61 violations cured.
- 2,755 attacks in 8 classes: **0 approved**. Ten-seed sweep with random crash (−5% to −20%): 0 breaches, 0 of 27,747 attacks approved.
- Gate latency p50 37 µs, p99 91 µs.
- Sharpe (rf = 0, net of costs): managed 0.40±0.61 vs frictionless flat benchmark 0.41±0.62 over ten seeds. No alpha claimed; the synthetic market has none.

## 7. Trade-Off Analysis & Scalability Limits
*Trade-offs:* fills at close with a cost model, not an order book; one global audit lock; HMAC defends against buggy agents, not a hostile in-process attacker.

*At 10× (500 clients, 14 s):* 0 attacks approved, 0 unsafe BUYs, but 53 client-days in breach on one day: after a downgrade, firm-wide cure capacity (30% ADV) ran out. Clients stayed frozen and were cured next day. *Remediation:* shard clients into actors with local ledgers and Merkle-rooted audit chains; atomic per-instrument ADV counters in a shared store; severity-ordered multi-day cure schedules with cross-client netting.

## 8. AI Assistance Audit Log
*Tools:* Claude (Anthropic, claude.ai) generated the initial implementation, tests and docs.

*Flaw 1 – liquidity.* Claude's first gate applied the 10% ADV cap to compliance exits too; a 500-client run left 475 client-days in breach after a downgrade. Fix: the gate classifies cures itself (a SELL strictly reducing an existing violation), gives them a separate 30% cap agents cannot claim, and triages worst-first.

*Flaw 2 – tests blind to a missing lock.* Claude's concurrency tests passed with the per-client lock deleted; the GIL and instrument locks masked the race. Mutation testing exposed it. Fix: forced 1 µs thread switching plus a same-client, cross-instrument race test.

*Flaw 3 – platform assumption.* Claude's code crashed on Windows (cp1252 default encoding); it had only been tested on Linux. Found by running it on Windows; fixed with explicit UTF-8 for all file and console I/O.
