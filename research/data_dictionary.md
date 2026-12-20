# Module 01 Data Dictionary

## Historical Market Data

Source: Yahoo Finance through yfinance.

Frequency: Daily US-listed equity trading sessions.

Research period: January 2015 through December 2025.

Additional observations are collected before and after
the research period to support estimation and event windows.

### Variables

| Variable | Description |
|---|---|
| Date | US trading session |
| Ticker | Financial instrument identifier |
| Adjusted Close | Provider-adjusted closing price |
| Simple Return | Percentage price change expressed as a decimal |
| Log Return | Natural logarithm of the price ratio |
| AR | Actual minus market-model expected return |
| CAR | Sum of abnormal returns over an event window |
| CAAR | Mean CAR across geopolitical episodes |

## Geopolitical Event Database

Events are documented using institutional statements
and independent secondary reporting.

The initial six-event sample is exploratory and does
not represent a comprehensive inventory of historical
Taiwan Strait geopolitical developments.

## Portfolio Risk

Portfolio returns assume constant daily weights and
exclude transaction costs.

VaR and Expected Shortfall are historical one-day
risk estimates.

Hypothetical stress shocks are illustrative assumptions,
not forecasts or estimated conflict probabilities.

## Data Distribution

Raw and processed financial datasets are excluded
from the public repository.

Users must retrieve market data themselves and comply
with applicable provider terms.