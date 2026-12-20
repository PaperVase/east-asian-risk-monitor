# Financial Market Responses to Taiwan Strait Geopolitical Escalation
## A pilot event study of East Asian equities and semiconductor exposure

**Alexander Sikora · Independent quantitative research · University of Wisconsin–Madison**  
**East Asian Geopolitical & Financial Risk Monitor | Module 01 | December 2026**

### Abstract

This exploratory study examines whether six publicly documented major Taiwan Strait military-exercise announcement episodes from August 2022 to December 2025 are associated with abnormal US-dollar equity returns. Daily adjusted closing prices for 14 US-listed instruments cover a 2015–2025 market study, with additional observations for estimation and persistence windows. Using an ordinary least squares market model and a three-session event window, the cumulative average abnormal return (CAAR) is +0.52% for Taiwanese equities (EWT) and −0.05% for semiconductor equities (SOXX). Neither result is statistically significant; alternative benchmarks, event windows, and 10,000 quarter-matched placebo draws yield consistent non-rejection. Post-event volatility and average regional correlation rise in point estimates, but the changes are statistically inconclusive. The analysis is descriptive and observational, restricted to a small pilot cohort. It cannot identify a causal effect or rule out meaningful geopolitical financial risk.

### 1. Research question and economic motivation

Taiwan Strait developments may change expectations about trade, production continuity, supply chains, risk premiums and cash flows. Such channels can affect both regional equity valuations and semiconductor businesses outside Taiwan. The study asks whether the selected public escalation episodes are associated with unusual equity performance relative to broad market movements, and whether historical volatility and cross-market correlations change around these episodes.

The directional hypotheses concern negative abnormal returns for Taiwan and semiconductor equities (H1–H2), higher post-event volatility (H3), and higher regional equity correlations (H4). Differences in geographic and industry exposures (H5) are explored descriptively; direct cross-asset hypothesis tests have not been conducted.

### 2. Data and event selection

The baseline data are provider-adjusted daily closing prices downloaded through yfinance. The market study runs from January 2015 through December 2025; the requested download range starts January 2014 and ends just before February 1, 2026. The base portfolio study contains 2,766 daily returns. The primary outcomes are EWT and SOXX; SPY is the primary market benchmark, and ACWI is an alternative. The ten secondary assets are MCHI, EWJ, EWY, EWH, TSM, NVDA, AMD, ASML, MU and INTC.

The [event registry](../data/reference/taiwan_strait_events.csv) lists nine documented episodes: six pilots and three candidates. The pilot is a bounded recent major-exercise cohort, not a systematic census for the full eleven-year market study. The preliminary protocol originally listed SMH as a planned secondary outcome; it is not in the analyzed universe. Candidate US trading-session alignment is based on public disclosure records and remains subject to further timestamp verification.

| Episode | Announcement date (local) | Candidate US day 0 |
|---|---|---|
| August 2022 exercises | 2022-08-02 | 2022-08-02 |
| Joint Sword-2023 | 2023-04-08 | 2023-04-10 |
| Joint Sword-2024A | 2024-05-23 | 2024-05-23 |
| Joint Sword-2024B | 2024-10-14 | 2024-10-14 |
| April 2025 exercises | 2025-04-01 | 2025-04-01 |
| Justice Mission 2025 | 2025-12-29 | 2025-12-29 |

US-listed instruments share broadly comparable trading sessions and USD denomination, but currency exposure, holding composition, overseas-market timing and survivorship/selection effects complicate interpretation. Official event statements are evidence of announcements, not neutral assessments of political intent; the registry links independent reporting where available.

### 3. Econometric methodology

Daily simple returns are R(t) = P(t)/P(t−1) − 1. For each event and asset, OLS estimates a market model over relative US trading sessions [−140, −21], or 120 observations:

```
R(i,t) = alpha(i) + beta(i) R(m,t) + epsilon(i,t)
AR(i,t) = R(i,t) − [alpha_hat(i) + beta_hat(i) R(m,t)]
CAR(i,j) = sum of AR(i,t) across event window j
CAAR(i) = mean of CAR(i,j) across the six episodes
```

The primary event window is [−1,+1]. The single-event forecast-error variance incorporates parameter estimation uncertainty, s²[L + z'(X'X)⁻¹z], where L is the event length, X is the estimation design matrix, and z is the sum of event-window design vectors. Aggregate inference uses a two-sided one-sample t-test across the six episode CARs (five residual degrees of freedom) and Holm adjustment for the two primary outcomes. The individual-event family of 12 tests, the ten secondary aggregate tests, and the three volatility/correlation tests are corrected separately. The displayed confidence intervals are ordinary pointwise 95% intervals, not simultaneous family-wise intervals.

Classical single-event inference assumes a correctly specified market model, conditional independent normal errors and stable variance. Cross-event inference additionally assumes sufficiently independent episodes and an approximately normal distribution of episode CARs. These assumptions are not established by six events; inference is preliminary.

### 4. Empirical return findings

| Episode | EWT CAR | SOXX CAR |
|---|---:|---:|
| August 2022 | −1.61% | +2.24% |
| April 2023 | −0.01% | −0.52% |
| May 2024 | +2.74% | +3.39% |
| October 2024 | −0.50% | −3.63% |
| April 2025 | −0.04% | −2.20% |
| December 2025 | +2.54% | +0.43% |

| Asset | CAAR | 95% CI | Raw p | Holm-adjusted p |
|---|---:|---|---:|---:|
| EWT | +0.52% | [−1.31%, +2.35%] | 0.4995 | 0.9991 |
| SOXX | −0.05% | [−2.82%, +2.73%] | 0.9667 | 0.9991 |

Joint Sword-2024A EWT CAR is significant at the unadjusted 5% threshold (p=0.0486), but not after the correction across 12 individual tests (p=0.5831). All other individual tests are non-significant after adjustment. The direction of EWT CAAR remains positive in leave-one-out checks (+0.07% to +0.94%); SOXX changes sign (−0.73% to +0.67%).

None of the ten secondary aggregate outcomes is significant after Holm adjustment. Selected estimates include MCHI −1.95%, EWH −1.44%, EWJ −1.05%, EWY +0.35%, TSM +0.12%, ASML −1.87%, and MU +2.16%. These estimates are not formal comparisons of exposure between companies or countries. H1 and H2 are not supported by the pilot tests.

### 5. Robustness and placebo comparison

| Specification | EWT CAAR | SOXX CAAR |
|---|---:|---:|
| SPY [−1,+1] | +0.52% | −0.05% |
| ACWI [−1,+1] | +0.67% | +0.30% |
| SPY [0,0] | +0.43% | +0.56% |
| SPY [−5,+5] | −0.82% | −1.19% |
| SPY [0,+20] | +2.01% | −0.10% |

All ten estimates fail to reject zero at 5%, even before within-specification adjustment. Longer windows are more exposed to unrelated developments, and benchmark choice may absorb part of the event-related response. Results are exploratory rather than confirmatory across all specifications.

A placebo exercise samples one comparison date from each of the six event calendar quarters, excluding dates within ten trading sessions of registry events, and repeats the same estimation/event procedure. With 10,000 draws (seed 42), the two-sided absolute-value comparison probabilities are 0.4353 for EWT and 0.9631 for SOXX (Holm-adjusted 0.8705 and 0.9631). Their observed CAARs lie within the respective central placebo ranges [−1.38%, +1.51%] and [−1.53%, +2.08%]. These are empirical reference comparisons, not causal randomization tests. Ten thousand draws do not increase the number of independent geopolitical episodes.

### 6. Volatility and financial interconnectedness

Annualized sample volatility is compared between sessions [−20,−1] and [0,+19]. The regional correlation outcome averages EWT's correlations with MCHI, EWH, EWJ and EWY within each event; paired two-sided tests operate at the episode level.

| Measure | Pre-event | Post-event | Average change | Adjusted p |
|---|---:|---:|---:|---:|
| EWT volatility | 19.97% | 23.52% | +3.55 pp | 0.93 |
| SOXX volatility | 30.20% | 40.98% | +10.78 pp | 0.93 |
| Regional correlation | 0.5890 | 0.6354 | +0.0464 | 0.93 |

The magnitudes motivate further research, but both volatility hypotheses and the correlation hypothesis remain statistically inconclusive. Correlation does not identify causal contagion. Short windows generate noisy estimates and concurrent economic shocks may influence both periods.

### 7. Illustrative financial risk engine

The hypothetical USD 1 million portfolio assigns EWT 20%, MCHI 15%, EWJ 15%, EWY 10%, EWH 10% and SOXX 30%. Returns assume daily constant-weight rebalancing without fees. Portfolio variance is w'Σw. Historical one-day VaR is the empirical loss quantile; expected shortfall is the average worst tail mass with fractional boundary weighting. EWMA forecasts next-session variance using a zero-mean return model and decay parameter 0.94.

| Measure | Result |
|---|---:|
| 95% historical one-day VaR | $20,132 (2.01%) |
| 95% expected shortfall | $30,392 (3.04%) |
| 99% historical one-day VaR | $37,519 (3.75%) |
| 99% expected shortfall | $48,802 (4.88%) |
| Full-sample annualized volatility | 21.13% |
| Historical maximum drawdown | −36.49% |
| End-of-study annualized EWMA volatility | 17.19% |

SOXX's 30% capital weight contributes 40.98% of modeled portfolio volatility. The portfolio and risk estimates are educational illustrations, not a recommendation or validated production risk forecast. VaR is not a maximum loss.

Deterministic hypothetical stress scenarios apply asset-specific assumed instantaneous price changes to the same fixed exposure.

| Scenario | Modeled portfolio return | Dollar change |
|---|---:|---:|
| Diplomatic escalation | −3.55% | −$35,500 |
| Semiconductor supply disruption | −10.75% | −$107,500 |
| Severe regional escalation | −19.55% | −$195,500 |

The assumptions reside in [settings.yaml](../config/settings.yaml); they are not estimated probabilities, forecasts, or empirical loss calibrations. Historical event replays use compounded actual three-session portfolio returns, not abnormal or attributable geopolitical losses.

### 8. Limitations and interpretation

The cohort is small, non-exhaustive and focused on major announcements. Timing uncertainty, anticipatory pricing, time-zone differences, correlated asset holdings, benchmark spillovers, simultaneous macroeconomic shocks and company news all limit identification. For example, NVIDIA released financial results on May 22, 2024 and the US announced reciprocal tariff measures on April 2, 2025. Their timing relative to the relevant US closing-price windows requires review. See [confounding events](../research/confounding_events.md). The full-period descriptive analysis preceded finalization of the pilot cohort, although event-window outcomes were not used to select the six pilot events. The study is not a preregistered confirmatory design.

The initial source archive contains code and event metadata but not the original licensed local price files; numerical estimates above are transcribed from the author's reported terminal outputs, not independently recomputed from historical source bytes during the archive review. Later downloads can yield revised adjusted data. There is no out-of-sample VaR coverage backtest, causal spillover model, exhaustive historical event screen, or licensed public market data feed. The risk dashboard is a local research tool.

### 9. Conclusion

The pilot finds no statistically detectable mean abnormal equity return for either primary asset across the selected exercise announcements. Alternative benchmarks, event windows and historical placebo comparisons do not overturn this result. Volatility and correlation changes have economically interesting point estimates but wide uncertainty. The findings support additional work on event coverage, news timing, pre-event expectations, volatility inference, alternative risk models, and historical portfolio backtesting, rather than a conclusion that geopolitical events have no financial effect.

### References and source documentation

- MacKinlay, A. C. (1997). Event Studies in Economics and Finance. *Journal of Economic Literature*, 35(1), 13–39. [Paper](https://www.bu.edu/econ/files/2011/01/MacKinlay-1996-Event-Studies-in-Economics-and-Finance.pdf)
- Campbell, J. Y., Lo, A. W., & MacKinlay, A. C. (1997). *The Econometrics of Financial Markets*. Princeton University Press, chapter 4.
- CSIS ChinaPower. [The Fourth Taiwan Strait Crisis research series](https://chinapower.csis.org/series-fourth-taiwan-strait-crisis/).
- Reuters, December 30, 2025. [Reporting on major Taiwan exercise episodes](https://www.reuters.com/world/china/china-launches-live-firing-drills-around-taiwan-its-biggest-war-games-date-2025-12-30/).
- NVIDIA, May 22, 2024. [First-quarter fiscal 2025 financial results](https://nvidianews.nvidia.com/news/nvidia-announces-financial-results-for-first-quarter-fiscal-2025).
- The White House, April 2, 2025. [Reciprocal tariff policy announcement](https://www.whitehouse.gov/fact-sheets/2025/04/fact-sheet-president-donald-j-trump-declares-national-emergency-to-increase-our-competitive-edge-protect-our-sovereignty-and-strengthen-our-national-and-economic-security/).
- [Event-level primary and secondary source registry](../data/reference/taiwan_strait_events.csv).
- [yfinance API documentation and data-use disclaimer](https://ranaroussi.github.io/yfinance/).
