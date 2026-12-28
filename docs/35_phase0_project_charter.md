# Chapter XXXV — Phase 0 Project Charter

**Version:** 1.0  
**Date:** 28 December 2026  
**Status:** Founder-approved direction; Phase 0 documentation in progress  
**Repository:** `unbu-man/ML-Predict-Market`

## 1. Project identity

**Project name:** Autonomous Quantitative AI Trading Research Platform (AQAT).

**Mission:** Research, engineer and evaluate a hybrid quantitative trading system that uses financial econometrics, statistical learning, deep learning and reinforcement learning to produce market forecasts and trading policies, then operates first in paper trading and only later in a separately approved live environment.

The platform is a research and engineering project. It is not a promise of profitable trading, a brokerage service, a custody service or investment advice.

## 2. Founder-approved configuration

| Dimension | Decision |
|---|---|
| Objective | Autonomous trading as the long-term product objective |
| AI approach | Hybrid: quantitative/statistical models + classical ML + deep learning + RL research |
| Operating sequence | Historical research → backtest → paper trading → separate live-readiness review |
| First crypto market | BTC spot |
| Gold market | XAU/USD through a broker, broker not yet selected |
| Initial research instruments | BTC/USD spot and broker-defined XAU/USD |
| Development availability | Approximately 5 hours/day |
| Planning cadence | 5 days/week = 25 hours/week |
| Planning horizon | 30 weeks = approximately 750 hours |
| Known local machine | Mac M2, 8 GB unified memory |
| Additional desktop | Specifications unknown; no GPU assumption |
| Primary language | Python |
| IDE / source control | VS Code / GitHub |

The 5-hour daily commitment is a planning assumption, not a requirement to work seven days a week. Coursework, employment and personal obligations take priority; the schedule may move without weakening acceptance gates.

## 3. Scope

### In scope

1. Quantitative finance foundations and reproducible research.
2. Market data ingestion, licensing review and validation.
3. BTC spot and broker-specific XAU/USD adapters.
4. Causal feature engineering and multi-timeframe alignment.
5. Statistical and econometric benchmarks.
6. Classical ML, deep-learning and RL experiments.
7. Forecast combination, uncertainty estimation and selective abstention.
8. Trading policy and portfolio construction research.
9. Cost-aware historical backtesting.
10. Independent risk controls and paper execution.
11. Monitoring, audit, recovery and deployment-readiness engineering.
12. A future live execution adapter, disabled until a separate authorization gate passes.

### Out of scope for the initial implementation

- High-frequency trading or colocated execution.
- Guaranteed returns or fixed win-rate targets.
- Unrestricted leverage or unrestricted short selling.
- Automatic deployment of an unvalidated model.
- Using unlicensed or contractually restricted data for ML training.
- Treating synthetic experiments as evidence of real-market skill.
- Customer funds, custody, copy trading or selling personalized signals.
- Real-money trading during the research and paper-trading phases.

## 4. Instrument scope and semantics

### BTC spot

The initial crypto product is spot, not futures or perpetual swaps. The system must store the exact exchange, symbol and quote currency. A BTC/USDT series is not silently labeled BTC/USD. USDT is a USD-linked stablecoin, not identical to USD.

For a spot-only account, a SELL action means reducing or closing an existing BTC position unless a separately approved product supports short exposure. The initial system must not assume that a spot account can open a short position.

### XAU/USD

XAU/USD must be identified by the broker's actual instrument contract. Record whether the product is OTC spot, a CFD reference or another derivative. Store contract size, quote units, tick size, minimum volume, trading sessions, financing/swap rules, spread and execution method. A broker CFD quote is not represented as physical-gold ownership or a universal global spot price.

## 5. Product stages

| Stage | Product capability | Execution permission |
|---|---|---|
| Research | Data, analysis, forecasts and experiments | None |
| Backtest | Historical simulated decisions and fills | Simulated only |
| Paper | Live or delayed data with virtual account | No real orders |
| Live pilot | Restricted strategy, instrument and capital under explicit approval | Disabled until gate approval |
| Mature operation | Monitored autonomous operation with kill switch and review | Only within approved policy |

The autonomous objective describes the long-term system. It does not remove the staged approval process.

## 6. Research principles

- Hypotheses precede model fitting.
- Simple baselines precede complex architectures.
- Features must be available at the decision timestamp.
- Train/validation/test boundaries are chronological.
- Overlapping labels are purged where required.
- Preprocessing and regime fitting use training data only.
- All costs and execution assumptions are explicit.
- Negative results are preserved.
- Forecast accuracy is not equated with profitability.
- Model selection is separated from final evaluation.
- Risk controls are independent of the predictive model.
- Every result records source, data version, code commit and configuration.

## 7. Existing project continuity

This charter extends the prior BTC/USD + XAU/USD research, adaptive hybrid forecast work and Chapters I–XXXIV. The prior work contains synthetic-only experiments and a data-rights gate. It must not be rewritten as if those experiments were real-market validation.

The existing near-term Signal Bot research remains useful as a staged foundation. The founder has now confirmed autonomous trading as the long-term objective and paper-first/live-later operation. This is a versioned scope extension, not evidence that execution has already been implemented.

## 8. Success definition

Success is not a predetermined profit number. It is a reproducible platform that:

1. passes data and leakage tests;
2. produces forecasts with measured out-of-sample quality;
3. demonstrates any incremental value against relevant baselines;
4. survives realistic cost and stress assumptions;
5. has independently enforced exposure and loss limits;
6. executes paper orders correctly and reconciles every position;
7. exposes uncertainty and abstains when evidence is insufficient;
8. can be safely stopped, restarted and audited.

Live deployment is a separate decision after all required evidence, broker checks, legal review and explicit founder approval.
