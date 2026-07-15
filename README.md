# CDS–Equity Predictive Modeling

**A two-stage rolling-regression framework investigating whether firm-specific CDS spread movements contain information about subsequent equity returns.**

---

## Project Overview

Credit and equity markets reflect information about the same firm, but they may incorporate that information at different speeds.

A deterioration in a company's credit condition may first appear as a widening CDS spread before being fully reflected in its stock price. This project examines that possibility by separating systematic market movements from firm-specific CDS and equity returns and then testing whether lagged CDS residuals help explain subsequent equity residuals.

The central research question is:

> After removing broad market, equity, and credit-index exposures, do idiosyncratic CDS spread changes contain information about future idiosyncratic equity returns?

The analysis uses a two-stage rolling-regression framework across 17 firms with weekly Wednesday-to-Wednesday observations.

---

## Research Design

The analysis contains two stages:

1. **Contemporaneous hedging regressions**
   - Remove broad equity-market exposure from stock returns
   - Remove equity and broad CDS-market exposure from CDS spread returns
   - Extract firm-specific residual components

2. **Predictive regressions**
   - Use the previous week's idiosyncratic CDS residual to model the current week's idiosyncratic equity return
   - Compare equal-weighted rolling OLS with exponentially weighted least squares

---

## Stage 1: Isolating Idiosyncratic Returns

### Equity Market Model

For firm $i$ at time $t$:

$$
r^{\text{equity}}_{i,t} = \alpha_{i,t} + \beta_{i,t}\, r^{\text{SPY}}_{t} + \rho_{i,t}
$$

where:

- $r^{\text{equity}}_{i,t}$ is the firm's weekly equity return
- $r^{\text{SPY}}_{t}$ is the weekly SPY return
- $\beta_{i,t}$ is the rolling market beta
- $\rho_{i,t}$ is the idiosyncratic equity return

The residual $\rho_{i,t}$ represents the portion of the stock return not explained by the broad equity market.

### CDS Hedge Model

$$
r^{\text{CDS}}_{i,t} = \alpha_{i,t} + \beta_{1,i,t}\, r^{\text{equity}}_{i,t} + \beta_{2,i,t}\, r^{\text{CDS index}}_{t} + c_{i,t}
$$

where:

- $r^{\text{CDS}}_{i,t}$ is the weekly percentage change in the firm's CDS spread
- $r^{\text{equity}}_{i,t}$ controls for contemporaneous equity information
- $r^{\text{CDS index}}_{t}$ is the equal-weighted cross-sectional CDS return
- $c_{i,t}$ is the idiosyncratic CDS return

The residual $c_{i,t}$ is intended to capture firm-specific credit information not explained by the stock return or broad CDS-market conditions.

Both Stage 1 regressions use a rolling window of:

$$
K = 16 \text{ weeks}
$$

---

## Stage 2: CDS-to-Equity Relationship

The predictive specification is:

$$
\rho_{i,t} = \alpha_{i,t} + \beta_{i,t}\, c_{i,t-1} + \varepsilon_{i,t}
$$

The model tests whether the previous week's firm-specific CDS movement helps explain the current week's firm-specific equity return.

### Economic Interpretation

A positive CDS spread return represents spread widening and deterioration in perceived credit quality.

If the CDS market leads the equity market, the economically expected relationship is:

$$
\beta_{i,t} < 0
$$

That means firm-specific CDS widening during week $t-1$ is associated with a negative idiosyncratic equity return during week $t$.

---

## Estimation Methods

### Rolling Boxcar OLS

The Boxcar model assigns equal weight to all observations in the trailing 16-week window.

$$
\widehat{\beta}_{t} = \left(X_t' X_t\right)^{-1} X_t' y_t
$$

This approach is relatively stable but may adjust slowly when the relationship changes.

### Exponentially Weighted Least Squares

The exponentially weighted model gives more importance to recent observations.

$$
w_s = \exp\!\left[-\lambda(t-s)\right]
$$

with:

$$
\lambda = \frac{\ln 2}{12}
$$

The half-life is 12 weeks, meaning an observation from 12 weeks earlier receives approximately half the weight of the newest observation.

This approach reacts faster to changing market conditions but may also respond more strongly to noise.

---

## Data

The study uses:

- 17 firms with CDS and equity data
- Weekly Wednesday-to-Wednesday observations
- CDS par spreads
- Adjusted equity prices
- SPY as the equity-market proxy
- An equal-weighted CDS index constructed from the available firms

The notebook currently reports:

| Item                      |                          Value |
| ------------------------- | -----------------------------: |
| Firms                     |                             17 |
| Frequency                 |                         Weekly |
| Rolling window            |                       16 weeks |
| Exponential half-life     |                       12 weeks |
| Total merged observations |            Approximately 7,000 |
| Valid model observations  | Approximately 6,470 per method |

### Data Sources

- CDS spreads: licensed academic course dataset
- Equity prices: downloaded through `yfinance`
- Equity-market proxy: SPY

The raw CDS data and downloaded price cache are intentionally excluded from this repository.

---

## Implementation Pipeline

### 1. Data Preparation

- Load and validate CDS spread observations
- Download or load cached equity prices
- Resample both markets to Wednesday frequency
- Calculate weekly equity and CDS spread returns
- Merge observations by firm and date

### 2. CDS Index Construction

An equal-weighted weekly CDS return index is constructed across the firms in the sample.

$$
r^{\text{CDS index}}_{t} = \frac{1}{N_t} \sum_{i=1}^{N_t} r^{\text{CDS}}_{i,t}
$$

### 3. Contemporaneous Regressions

For each firm:

- Estimate rolling equity market beta
- Extract idiosyncratic equity residual $\rho$
- Estimate rolling CDS hedge coefficients
- Extract idiosyncratic CDS residual $c$

### 4. Lag Construction

The CDS residual is shifted by one week:

$$
c_{i,t-1}
$$

This lagged residual becomes the explanatory variable in Stage 2.

### 5. Model Estimation

For every firm, estimate:

- Rolling Boxcar OLS
- Rolling exponentially weighted least squares

### 6. Diagnostics

The notebook evaluates:

- Coefficient stability
- Predicted-versus-actual relationships
- Directional agreement
- Root mean squared error
- Residual distributions
- Skewness and kurtosis
- Jarque–Bera normality tests
- Residual autocorrelation
- Behavior around major market events

---

## Selected Visualizations

### Cross-Market Correlations

![Correlation heatmaps](outputs/00_correlation_heatmaps.png)

Examines the relationship among equity returns, CDS spread returns, market returns, and the constructed CDS index.

### Rolling Hedge Coefficients

![Rolling betas](outputs/01_rolling_betas.png)

Shows how equity-market and CDS hedge relationships evolve through time.

### Model Comparison

![Model comparison](outputs/03_model_comparison_bars.png)

Compares the Boxcar and exponentially weighted specifications across firms.

### Predicted Versus Actual Residuals

![Prediction scatter](outputs/05_prediction_scatter.png)

Displays the relationship between model-fitted equity residuals and realized equity residuals.

### Event Analysis

![Event timeline](outputs/06_event_timeline.png)

Places cross-sectional CDS and equity behavior in the context of major market stress periods.

### Residual Autocorrelation

![Residual autocorrelation](outputs/07_residual_autocorrelation.png)

Tests whether serial dependence remains after model estimation.

---

## Main Observations

### 1. CDS and Equity Residuals Have an Economically Intuitive Relationship

After systematic exposures are removed, CDS widening is generally associated with weaker equity performance.

This is consistent with structural credit intuition: declining firm value raises default risk while reducing the value of equity.

### 2. The Relationship Changes Through Time

The rolling coefficients are not constant.

Their magnitude and, for some firms, their sign vary across market regimes. This suggests that a static full-sample coefficient would fail to capture important time variation.

### 3. Exponential Weighting Reacts More Quickly

The exponentially weighted model adjusts more rapidly to recent observations than the equal-weighted Boxcar specification.

This can be useful during abrupt market changes, although faster adaptation also creates greater sensitivity to noise.

### 4. Financial Residuals Are Non-Normal

Residual diagnostics show:

- fat tails
- departures from normality
- occasional negative skewness
- large observations around stress periods

Consequently, normal-theory inference should be interpreted cautiously. Robust standard errors, block bootstrap procedures, and tail-risk measures would provide stronger statistical validation.

### 5. The Apparent Signal Is Regime-Dependent

The CDS-equity relationship appears stronger during periods of market and credit stress than during calm environments.

Possible economic explanations include:

- faster information incorporation by institutional credit traders
- increased credit-risk sensitivity during crises
- greater information asymmetry
- stronger cross-market price discovery when default concerns rise

These observations are descriptive and require stricter out-of-sample testing before being treated as a tradable result.

---

## Important Validation Caveat

The present notebook calculates rolling coefficients at time $t$ using a window that includes the time-$t$ dependent variable and then evaluates the fitted value for time $t$.

Therefore, the current quantities labeled as predictions are more accurately described as:

> rolling in-sample fitted values

They are not yet strict one-step-ahead forecasts.

A fully out-of-sample implementation should:

1. Estimate the model using data available only through $t-1$
2. Store $\widehat{\alpha}_{t-1}$ and $\widehat{\beta}_{t-1}$
3. Generate the forecast

$$
\widehat{\rho}_{i,t} = \widehat{\alpha}_{i,t-1} + \widehat{\beta}_{i,t-1}\, c_{i,t-1}
$$

4. Evaluate that forecast against the realized $\rho_{i,t}$

Until this correction is implemented, the reported fit statistics should not be interpreted as genuine out-of-sample predictive performance.

---

## Additional Limitations

### Look-Ahead Risk in the CDS Index

The CDS index includes the target firm itself.

A stronger implementation would construct a leave-one-out index:

$$
r^{\text{CDS index},-i}_{t} = \frac{1}{N_t - 1} \sum_{j \neq i} r^{\text{CDS}}_{j,t}
$$

This prevents the dependent firm's own CDS return from entering one of its hedge regressors.

### Transaction Costs

The current framework does not model:

- CDS bid-ask spreads
- equity execution costs
- financing costs
- short-sale costs
- market impact
- position turnover

A statistically measurable relationship may not survive realistic implementation costs.

### CDS Liquidity and Staleness

CDS spreads may update infrequently for less-liquid names. Stale observations could create misleading lead-lag relationships.

### Survivorship and Sample Selection

The sample contains firms with sufficient CDS and equity histories. This may create survivorship or availability bias.

### Overlapping Model Estimation and Evaluation

Model specification, parameter selection, and performance evaluation are conducted on the same historical sample. A train-validation-test design is needed for stronger conclusions.

### Statistical Inference

The current analysis emphasizes descriptive performance statistics. Future versions should add:

- heteroskedasticity-robust standard errors
- Newey–West corrections
- block-bootstrap confidence intervals
- multiple-testing adjustments
- formal coefficient significance tests

---

## Project Structure

```text
CDS-Equity-Predictive-Model/
├── README.md
├── LICENSE
├── requirements.txt
├── cds_equity_analysis.ipynb
├── cds_equity_model.py
├── data/
│   └── README.md
└── outputs/
    ├── 00_correlation_heatmaps.png
    ├── 01_rolling_betas.png
    ├── 03_model_comparison_bars.png
    ├── 05_prediction_scatter.png
    ├── 06_event_timeline.png
    ├── 07_residual_autocorrelation.png
    └── ticker_performance.csv
```
