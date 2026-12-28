# Chapter XXXVII — Quantitative Research Methodology and Experimental Protocol

**Version:** 1.0  
**Date:** 28 December 2026  
**Status:** Research protocol; numerical hypotheses remain untested

## 1. Research objective

Test whether information available at time t contains stable, economically useful information about future returns, volatility or execution outcomes for BTC spot and broker-defined XAU/USD.

The central distinction is:

- **Forecasting question:** can the model estimate a future distribution or outcome better than a benchmark?
- **Trading question:** can a decision policy convert that information into positive net outcomes after realistic costs and risk constraints?

The second does not follow automatically from the first.

## 2. Research questions

| ID | Question | Evidence |
|---|---|---|
| RQ-01 | Do returns contain measurable serial dependence? | ACF/PACF, tests, benchmark forecast loss |
| RQ-02 | Is conditional volatility persistent? | ARCH tests, GARCH vs rolling/constant baselines |
| RQ-03 | Do market regimes exist and remain stable? | Train-only clustering/HMM, stability and future performance |
| RQ-04 | Do nonlinear models add predictive information? | Matched XGBoost/ML vs simple baselines |
| RQ-05 | Do neural architectures add value? | Controlled ablation vs classical ML |
| RQ-06 | Does model combination improve forecasts? | Matched ensemble vs component models |
| RQ-07 | Does RL learn a robust policy? | Simulator controls, held-out paths and policy ablations |
| RQ-08 | Does the policy retain positive net expectancy? | Cost-aware chronological backtest and prospective paper record |
| RQ-09 | Does BTC research generalize to XAU/USD? | Separate market-specific validation; no assumed transfer |
| RQ-10 | Can autonomous execution remain safe under faults? | Failure injection, reconciliation and kill-switch tests |

## 3. Core mathematical definitions

For positive price P_t:

```math
r_t=\log\left(\frac{P_t}{P_{t-1}}\right)
```

For a forward horizon h:

```math
r_{t,h}=\log\left(\frac{P_{t+h}}{P_t}\right)
```

A directional target may be defined as:

```math
y_{t,h}=\mathbf{1}[r_{t,h}>0]
```

This binary label is not itself a buy/sell instruction. For BTC spot, a bearish forecast may mean hold cash or exit BTC, not open a short.

Sample rolling volatility:

```math
\widehat\sigma_t=
\sqrt{\frac{1}{n-1}\sum_{i=0}^{n-1}(r_{t-i}-\bar r_t)^2}
```

A GARCH(1,1) benchmark:

```math
\sigma_t^2=\omega+\alpha\epsilon_{t-1}^2+\beta\sigma_{t-1}^2
```

For model combination:

```math
\widehat r_t=\sum_{j=1}^{m}w_{j,t}\widehat r_{j,t},
\qquad \sum_jw_{j,t}=1
```

Weights must be estimated from past-only validation or remain fixed. No model is assumed useful until tested.

## 4. Ordered model ladder

### M0 — No-skill and economic baselines
- zero-return forecast;
- historical/training mean;
- training-prevalence probability;
- buy-and-hold where appropriate;
- no-trade / cash benchmark.

### M1 — Econometric baselines
- random walk;
- AR(1), MA(1), ARMA/ARIMA where diagnostics justify;
- constant, rolling and GARCH volatility forecasts.

### M2 — Classical supervised ML
- Logistic Regression;
- Ridge regression;
- Random Forest;
- XGBoost or LightGBM.

### M3 — Deep learning
- MLP;
- 1D CNN;
- LSTM/GRU;
- Transformer only after smaller models are measured.

### M4 — Regime and state estimation
- K-Means / Gaussian Mixture;
- filtered HMM probabilities;
- change-point detection;
- stability tests and ablations.

### M5 — Hybrid forecasting
- matched combinations of statistical, ML and volatility forecasts;
- probability calibration;
- uncertainty estimates;
- selective abstention / WAIT policy.

### M6 — Reinforcement learning
- DQN for discrete actions;
- PPO for policy learning;
- SAC/TD3 for continuous allocation if justified;
- benchmark against fixed policies and simple optimizers.

The order is deliberate. RL is not a shortcut around data quality, forecasting validation or realistic transaction simulation.

## 5. Target and information-set contract

Every model experiment must specify:
- instrument and provider;
- decision timestamp;
- input candle completion timestamp;
- feature availability timestamp;
- forecast horizon;
- target price definition;
- target availability timestamp;
- label construction;
- gap/session handling;
- assumed or measured publication/execution delay.

For a feature vector X_t, only data available no later than the decision timestamp may be used. Incomplete higher-timeframe candles are excluded. For example, a 5m decision cannot use the final close or high/low of an unfinished 1h candle.

## 6. Validation protocol

1. Split data chronologically.
2. Keep a final untouched test period.
3. Use expanding or rolling walk-forward folds.
4. Purge training labels whose outcome windows overlap validation/test.
5. Fit scalers, imputers, feature selectors and clusters on training data only.
6. Tune thresholds and calibration on validation data only.
7. Evaluate final selected configuration once on the locked holdout.
8. After holdout, use a separate prospective paper period.
9. Do not repeatedly inspect and retune against the same holdout.

Synthetic fixtures are required for unit tests and known-positive/negative controls. Synthetic outcomes must never be described as evidence of market predictability.

## 7. Evaluation metrics

### Forecast metrics
- MAE and RMSE for return forecasts;
- log loss and Brier score for probabilities;
- AUC and balanced accuracy as supplementary classification metrics;
- calibration plots and reliability;
- QLIKE and variance forecast errors for volatility;
- interval coverage and width for predictive distributions.

### Trading metrics
- net P&L after costs;
- net expectancy;
- Sharpe and Sortino with clearly stated sampling assumptions;
- maximum drawdown and recovery;
- CVaR / expected shortfall;
- turnover and exposure;
- trade count, coverage and average holding period;
- profit factor and win rate as secondary metrics.

For selective policies:

```math
\text{Coverage}=\frac{N_{\text{accepted}}}{N_{\text{eligible}}}
```

```math
\text{Net expectancy}=\frac{1}{N}\sum_{i=1}^{N}\text{NetPnL}_i
```

Always include no-trade and simple strategy benchmarks. A high directional accuracy does not guarantee positive net P&L.

## 8. Transaction-cost protocol

At minimum model:
- commissions;
- bid/ask spread;
- slippage;
- market impact where material;
- funding or financing where applicable;
- swap/overnight charges for broker products where applicable;
- minimum order size, tick size and contract multiplier.

For historical simulation, use executable-side prices where available. A candle close or mid price is not automatically an executable fill. State conservative assumptions when tick-level data are unavailable and perform sensitivity analysis.

## 9. Experiment registry contract

Every experiment must record:
- experiment ID and research question;
- code commit;
- dataset hash and rights reference;
- instrument/provider and quote type;
- feature/label version;
- model architecture and hyperparameters;
- random seeds;
- train/validation/test dates;
- fold and purge settings;
- cost model;
- forecast and trading metrics;
- warnings, failures and deviations;
- promotion decision and reviewer note.

Negative and inconclusive results remain in the registry.

## 10. Promotion rules

A candidate may advance only if:
1. data rights and quality pass;
2. no known leakage is present;
3. it beats relevant baselines on predeclared metrics;
4. the gain persists across multiple chronological periods;
5. the gain survives transaction-cost stress;
6. risk and drawdown remain inside predeclared limits;
7. enough trades and observations exist for meaningful uncertainty estimates;
8. a separate paper period confirms prospective behavior.

No arbitrary accuracy target or profit target is approved in Phase 0.
