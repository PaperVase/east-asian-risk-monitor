# East Asian Geopolitical & Financial Risk Monitor

Independent quantitative research and a local financial-risk dashboard focused on East Asia. The first module examines Taiwan Strait geopolitical tensions and equity-market exposure. Built by Alexander Sikora, UW–Madison Mathematical Economics student.

**Status:** Module 01 pilot research and local application. Other modules are planned, not completed.

## Module 01: Taiwan Strait and semiconductor risk

The initial study uses daily adjusted prices for 14 US-listed equity instruments, an eleven-year market study (2015–2025), and six documented military-exercise announcement episodes (2022–2025). The broader event registry also contains three candidates.

| Finding | Estimate |
|---|---:|
| Taiwan (EWT), three-session CAAR | +0.52% |
| Semiconductors (SOXX), three-session CAAR | −0.05% |
| Hypothetical portfolio, historical one-day 99% VaR | 3.75% |
| Hypothetical portfolio, historical one-day 99% expected shortfall | 4.88% |

Neither primary CAAR is statistically significant after adjustment; the same conclusion holds across the tested alternative windows and benchmarks. A 10,000-draw quarter-matched placebo analysis also fails to identify an unusual average return. Volatility and regional correlations increased on average after the selected episodes, but those changes are statistically inconclusive.

These are exploratory estimates from a small, non-exhaustive pilot sample, not causal conclusions or evidence that geopolitical risk is absent.

**Read the [Module 01 pilot research report](reports/module_01_pilot_research_report.md) and [research protocol](research/research_protocol.md).**

## What the application does

- Historical market performance, correlations and source-linked event registry.
- OLS market-model event studies, cumulative abnormal returns, confidence intervals, Holm-adjusted tests, robustness checks and placebo simulations.
- Interactive econometric research lab and rolling volatility/correlation analysis.
- Adjustable hypothetical portfolio weights, historical VaR, expected shortfall, EWMA volatility and covariance-based risk attribution.
- Historical event replays and user-defined, explicitly hypothetical stress scenarios.
- SQLite data export with asset identifiers, daily prices/returns and geopolitical event records.

## Reproduce the research locally

The original development environment was Windows with Python 3.14.7 and pinned dependencies in `requirements.txt`. Other Python versions and platforms have not been fully verified.

From the repository root (Windows PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest tests -v
python run_research.py --download
python -m streamlit run dashboard/app.py
```

With existing local market data, run `python run_research.py` to repeat the research without refreshing the provider data. The pipeline checks trading-session coverage and return calculations, builds the SQLite database, and executes each analysis in sequence. The dashboard opens locally, normally on port 8501.

A fresh download may yield slightly different adjusted prices and numerical results. The report records the original pilot outputs, not guaranteed future data-provider values.

## Repository structure

```text
config/settings.yaml           Study parameters, assets, portfolio and scenarios
data/reference/                Publicly sourced event metadata
src/data/                      Market-data extraction and SQLite integration
src/econometrics/              Event studies, robustness and spillover models
src/risk/                      Portfolio risk and scenario stress testing
dashboard/app.py               Streamlit interface
tests/                         Automated mathematical checks
research/                      Protocol, data dictionary and source notes
reports/                       Pilot research report
run_research.py                Research pipeline entry point
```

## Data and use limitations

Market data are retrieved through the unofficial yfinance library. Raw and processed financial data and the database are intentionally excluded from Git. Users must obtain data for their own use and comply with the provider's terms. The local dashboard is not a licensed public financial data service. The original pilot snapshot is not distributed. No market forecast, investment recommendation, or conflict probability is implied by the research or hypothetical stress scenarios.

## Planned research

1. Taiwan Strait risk and semiconductor exposure — pilot module
2. China's structural economic challenges
3. Demographic decline in China, Japan, South Korea and Taiwan
4. International financial market spillovers
5. Economic security and trade
6. Integrated geopolitical risk analysis
