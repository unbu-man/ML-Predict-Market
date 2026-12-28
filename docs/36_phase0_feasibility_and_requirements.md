# Chapter XXXVI — Phase 0 Feasibility and System Requirements

**Version:** 1.0  
**Date:** 28 December 2026  
**Status:** Feasible with dependencies and open gates

## 1. Executive feasibility assessment

The project is feasible as a staged research and engineering program. The unknown desktop specifications do not block documentation, data-contract design, statistical analysis or CPU-friendly baseline work.

The main constraints are not just compute. They are lawful data use, exact instrument identity, broker/account availability, point-in-time data quality, realistic execution simulation and the ability to demonstrate generalization on unseen periods.

| Workstream | Feasibility | Blocking dependency |
|---|---|---|
| BTC spot statistical research | High | Authorized exact-quote data source |
| BTC spot historical ingestion | High | Provider coverage, license and API verification |
| XAU/USD research | High | Broker eligibility, instrument metadata and history |
| Classical ML | High | Sufficient authorized data and validation |
| Deep learning | Conditional | Dataset size, architecture and available compute |
| RL | Conditional | Credible simulator, reward design and compute budget |
| Backtesting | High | Quote-side prices, fees, spread, slippage and market rules |
| Paper execution | High | Stable data and demo/paper interface |
| Live execution | Not approved | Validation, broker, legal, security and risk gates |

## 2. Time and effort budget

Planning baseline: 5 hours/day × 5 days/week = 25 hours/week.

```math
H_{	ext{total}}=30\text{ weeks}\times25\text{ hours/week}=750\text{ hours}
```

This estimate excludes unexpected coursework, employment, provider approval delays and extended debugging. The schedule is a capacity plan, not a promise that all advanced models will be completed.

Recommended weekly allocation:
- 12 hours: mathematics and quantitative finance study.
- 8 hours: implementation and testing.
- 3 hours: experiment review and documentation.
- 2 hours: GitHub maintenance and weekly planning.

Adjust allocation when a phase requires more coding or mathematical derivation, but retain experiment records and tests.

## 3. Functional requirements

| ID | Requirement | Priority |
|---|---|---|
| FR-001 | Register each instrument with provider, venue, quote currency, unit and contract metadata | Must |
| FR-002 | Ingest authorized historical market data | Must |
| FR-003 | Validate timestamps, gaps, duplicates and price integrity | Must |
| FR-004 | Store raw and normalized data separately | Must |
| FR-005 | Calculate causal returns, volatility and features | Must |
| FR-006 | Support 5m and 1h baseline research first | Must |
| FR-007 | Add 1m, 4h and 1d only through controlled ablation | Should |
| FR-008 | Train statistical and classical ML benchmarks | Must |
| FR-009 | Support deep-learning experiments behind a common model interface | Should |
| FR-010 | Support RL only after a validated simulator exists | Should |
| FR-011 | Generate forecasts with timestamp, horizon, model version and uncertainty | Must |
| FR-012 | Convert forecasts into candidate actions and WAIT/ABSTAIN decisions | Must |
| FR-013 | Simulate costs, orders, fills and portfolio state | Must |
| FR-014 | Enforce independent risk checks before every paper order | Must |
| FR-015 | Record every decision, rejection, order and fill | Must |
| FR-016 | Provide a live execution adapter behind a disabled feature gate | Later |
| FR-017 | Reconcile internal and broker positions before resuming after restart | Must for live gate |
| FR-018 | Monitor model drift, feed health and execution failures | Must for live gate |

## 4. Non-functional requirements

- **Reproducibility:** each experiment is rerunnable from versioned inputs and configuration.
- **Causality:** no feature or model state may use information unavailable at decision time.
- **Auditability:** signals, orders, risk decisions and model versions are traceable.
- **Reliability:** stale data, invalid prices and disconnected providers fail closed.
- **Security:** credentials are not committed to Git; trading keys have minimum permissions.
- **Portability:** market adapters and model interfaces do not depend on one broker.
- **Resource efficiency:** the first implementation runs on CPU and bounded memory.
- **Maintainability:** modules have typed contracts, tests and documented ownership.
- **Recoverability:** state is persisted and reconciled after restart.
- **Explainability:** each decision includes input timestamp, forecast, policy and risk outcome.

## 5. Compute feasibility

Known development machine: Mac M2 with 8 GB unified memory. Additional desktop: unknown.

Initial approach:
1. Use Python 3.12 and a small, isolated environment.
2. Store tabular history as Parquet and query with DuckDB.
3. Process one instrument and one experiment at a time.
4. Prefer NumPy, SciPy, Statsmodels, Scikit-learn and CPU LightGBM.
5. Keep PyTorch models small until memory and runtime are measured.
6. Do not run unrestricted hyperparameter searches.
7. Benchmark peak RAM, training time and artifact size for each experiment.
8. Use the desktop only after its CPU, RAM, OS and GPU are inventoried.

The first project milestones do not require a GPU. RL and larger neural models may require a desktop GPU or optional rented compute later; cloud spending is not assumed.

## 6. Software requirements

| Layer | Initial choice | Reason |
|---|---|---|
| Language | Python 3.12 | Existing environment and ecosystem |
| Scientific stack | NumPy, SciPy | Numerical research |
| Time series | Statsmodels | Econometrics and diagnostics |
| Classical ML | Scikit-learn, LightGBM | Baselines and tabular learning |
| Deep learning | PyTorch | Custom architectures |
| RL environment | Gymnasium; Stable-Baselines3 as candidate | Controlled simulation |
| Data | Parquet + DuckDB | Efficient local research |
| Production state | PostgreSQL, introduced when needed | Persistent operational records |
| Exchange API | Provider-specific adapter; CCXT candidate | BTC venue abstraction |
| Broker API | Broker-specific adapter; MT5 or REST candidate | XAU access |
| Backend | FastAPI, later | Service boundary |
| Tracking | MLflow or lightweight local registry | Experiment metadata |
| Tests | Pytest | Unit, integration and property tests |
| Charts | Plotly | Research and monitoring |

Do not add infrastructure before a requirement exists. Docker, message brokers, distributed training and Kubernetes are not Phase 0 requirements.

## 7. Hardware inventory task

Before any heavy training, record:
- desktop OS and version;
- CPU model and core count;
- installed RAM and free disk;
- GPU model, VRAM and driver/runtime;
- whether the machine can run the selected broker terminal;
- network stability and whether it can remain on during paper tests.

Until that inventory exists, mark GPU availability as unknown and do not select GPU-dependent model sizes.

## 8. External dependencies and gates

1. **BTC source rights:** the existing repository records a Coinbase ML-use permission restriction. Do not use Coinbase-derived data for further ML training or dissemination until the applicable permission is established in writing. A public endpoint is not a data license.
2. **BTC quote identity:** BTC/USD must be actual USD-quoted spot data. A BTC/USDT series is a different quote instrument and cannot silently substitute for BTC/USD.
3. **XAU broker eligibility:** account availability, regional restrictions, product type and instrument list must be verified for a Cambodia-based applicant before selecting a broker.
4. **Broker execution:** verify demo account, historical bid/ask, order API, rate limits, symbol specifications and account permissions.
5. **Legal review:** before real-money execution, review relevant Cambodian requirements and the broker's jurisdictional terms with qualified sources/advisers.
6. **Compute:** complete desktop inventory before expanding deep-learning/RL scale.

## 9. Feasibility conclusion

Proceed with Phase 0 and synthetic-only software work immediately. Proceed with real-market ingestion only after data rights and instrument identity are documented. Proceed with XAU broker integration only after account and API eligibility are verified. No live execution is authorized by this feasibility conclusion.
