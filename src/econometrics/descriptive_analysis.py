from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yaml


ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = DATA_DIR / "exploratory"

TRADING_DAYS = 252


def load_data():
    """Load prices, returns and research settings."""

    with open(
        ROOT / "config" / "settings.yaml",
        encoding="utf-8",
    ) as file:
        config = yaml.safe_load(file)

    prices = pd.read_csv(
        DATA_DIR / "adjusted_prices.csv",
        index_col="Date",
        parse_dates=True,
    )

    returns = pd.read_csv(
        DATA_DIR / "simple_returns.csv",
        index_col="Date",
        parse_dates=True,
    )

    start = config["study"]["start_date"]
    end = config["study"]["end_date"]

    returns = returns.loc[start:end]

    # Include the closing price before the first study return.
    baseline = prices.loc[prices.index < returns.index[0]].tail(1)

    prices = pd.concat(
        [baseline, prices.loc[returns.index]]
    )

    return prices, returns


def calculate_performance(prices, returns):
    """Calculate asset performance and risk statistics."""

    elapsed_days = (prices.index[-1] - prices.index[0]).days
    years = elapsed_days / 365.25

    total_return = prices.iloc[-1] / prices.iloc[0] - 1

    annual_return = (1 + total_return) ** (1 / years) - 1

    annual_volatility = returns.std() * np.sqrt(TRADING_DAYS)

    annual_mean = returns.mean() * TRADING_DAYS

    # Preliminary Sharpe ratio assuming a zero risk-free rate.
    sharpe_zero_rf = annual_mean / annual_volatility

    cumulative_growth = prices / prices.iloc[0]

    drawdowns = (
        cumulative_growth / cumulative_growth.cummax()
    ) - 1

    max_drawdown = drawdowns.min()

    market_variance = returns["SPY"].var()

    beta = returns.cov()["SPY"] / market_variance

    statistics = pd.DataFrame({
        "Total Return": total_return,
        "CAGR": annual_return,
        "Annualized Volatility": annual_volatility,
        "Sharpe Ratio (Zero RF)": sharpe_zero_rf,
        "Maximum Drawdown": max_drawdown,
        "Market Beta": beta,
    })

    return statistics


def plot_cumulative_returns(prices):
    """Plot the growth of a hypothetical $100 investment."""

    growth = prices / prices.iloc[0] * 100

    plt.figure(figsize=(12, 6))

    for ticker in growth.columns:
        plt.plot(
            growth.index,
            growth[ticker],
            label=ticker,
            linewidth=1.5,
        )

    plt.title("Historical Growth of $100")
    plt.xlabel("Date")
    plt.ylabel("Investment Value ($)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "cumulative_returns.png",
        dpi=300,
    )

    plt.close()


def plot_correlations(returns):
    """Plot the daily return correlation matrix."""

    correlation_matrix = returns.corr()

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        correlation_matrix,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
    )

    plt.title("Daily Equity Return Correlations")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "correlation_matrix.png",
        dpi=300,
    )

    plt.close()

    return correlation_matrix


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    prices, returns = load_data()

    statistics = calculate_performance(prices, returns)

    correlation = plot_correlations(returns)

    plot_cumulative_returns(prices)

    statistics.to_csv(
        OUTPUT_DIR / "performance_statistics.csv"
    )

    correlation.to_csv(
        OUTPUT_DIR / "correlation_matrix.csv"
    )

    print("\nPERFORMANCE AND RISK STATISTICS\n")
    print(statistics.round(4).to_string())

    print("\nCORRELATION MATRIX\n")
    print(correlation.round(4))

    print("\nAnalysis complete.")
    print(f"Results saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()