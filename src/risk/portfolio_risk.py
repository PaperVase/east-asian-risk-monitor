from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed"

OUTPUT_DIR = DATA_DIR / "risk"

TRADING_DAYS = 252


def load_inputs():

    with open(
        ROOT / "config" / "settings.yaml",
        encoding="utf-8",
    ) as file:
        config = yaml.safe_load(file)

    returns = pd.read_csv(
        DATA_DIR / "simple_returns.csv",
        index_col="Date",
        parse_dates=True,
    )

    start = config["study"]["start_date"]

    end = config["study"]["end_date"]

    returns = returns.loc[start:end]

    weights = pd.Series(
        config["risk"]["portfolio_weights"],
        dtype=float,
    )

    return returns, weights, config


def calculate_portfolio_returns(returns, weights):

    """Calculate constant-weight daily portfolio returns."""

    if not np.isfinite(weights.to_numpy()).all():
        raise ValueError("Invalid portfolio weights.")

    if not np.isclose(weights.sum(), 1.0):
        raise ValueError("Portfolio weights must sum to 1.")

    if (weights < 0).any():
        raise ValueError("Negative weights are not supported.")

    selected_returns = returns[weights.index]

    if not np.isfinite(selected_returns.to_numpy()).all():
        raise ValueError("Invalid portfolio return observations.")

    portfolio_returns = selected_returns @ weights

    portfolio_returns.name = "Portfolio Return"

    return portfolio_returns


def historical_var(portfolio_returns, confidence):

    """Calculate historical one-day Value at Risk."""

    if not 0 < confidence < 1:
        raise ValueError("Invalid confidence level.")

    losses = -np.asarray(portfolio_returns)

    return np.quantile(
        losses,
        confidence,
        method="inverted_cdf",
    )


def expected_shortfall(portfolio_returns, confidence):

    """Calculate empirical Expected Shortfall."""

    if not 0 < confidence < 1:
        raise ValueError("Invalid confidence level.")

    losses = np.sort(-np.asarray(portfolio_returns))[::-1]

    tail_mass = len(losses) * (1 - confidence)

    whole = int(np.floor(tail_mass))

    fraction = tail_mass - whole

    tail_loss = losses[:whole].sum()

    if fraction > 0:
        tail_loss += fraction * losses[whole]

    return tail_loss / tail_mass


def portfolio_statistics(returns, weights):

    """Calculate covariance-based portfolio risk."""

    covariance = returns[weights.index].cov()

    w = weights.to_numpy()

    cov = covariance.to_numpy()

    daily_variance = w @ cov @ w

    annual_volatility = np.sqrt(
        daily_variance * TRADING_DAYS
    )

    if annual_volatility <= 0:
        raise ValueError("Invalid portfolio volatility.")

    # Euler contributions to annualized portfolio volatility.
    risk_contributions = (
        TRADING_DAYS
        * w
        * (cov @ w)
        / annual_volatility
    )

    contribution_table = pd.DataFrame({
        "Weight": weights,
        "Standalone Volatility": (
            returns[weights.index].std() * np.sqrt(TRADING_DAYS)
        ),
        "Volatility Contribution": risk_contributions,
        "Share of Portfolio Risk": (
            risk_contributions / annual_volatility
        ),
    })

    return annual_volatility, contribution_table


def maximum_drawdown(portfolio_returns):

    """Calculate historical maximum portfolio drawdown."""

    growth = (1 + portfolio_returns).cumprod()

    running_peak = growth.cummax().clip(lower=1.0)

    drawdown = growth / running_peak - 1

    return drawdown.min()


def calculate_ewma(portfolio_returns, decay=0.94):

    """Estimate next-session volatility using EWMA."""

    if not 0 < decay < 1:
        raise ValueError("Invalid EWMA decay factor.")

    if len(portfolio_returns) < 60:
        raise ValueError("Insufficient initialization data.")

    initial_returns = portfolio_returns.iloc[:60]

    variance = np.mean(initial_returns.to_numpy() ** 2)

    estimates = [variance]

    for daily_return in portfolio_returns.iloc[60:]:

        variance = (
            decay * variance
            + (1 - decay) * daily_return ** 2
        )

        estimates.append(variance)

    volatility = np.sqrt(
        np.array(estimates) * TRADING_DAYS
    )

    return pd.Series(
        volatility,
        index=portfolio_returns.index[59:],
        name="EWMA Volatility",
    )


def plot_risk(portfolio_returns, ewma):

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(12, 8),
    )

    axes[0].hist(
        portfolio_returns * 100,
        bins=80,
        color="#2563eb",
        alpha=0.8,
    )

    axes[0].set_title("Daily Portfolio Return Distribution")

    axes[0].set_xlabel("Daily Return (%)")

    axes[0].set_ylabel("Frequency")

    axes[1].plot(
        ewma.index,
        ewma * 100,
        color="#dc2626",
        linewidth=1,
    )

    axes[1].set_title("EWMA Annualized Portfolio Volatility")

    axes[1].set_ylabel("Volatility (%)")

    axes[1].grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "portfolio_risk.png",
        dpi=300,
    )

    plt.close(fig)


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    returns, weights, config = load_inputs()

    portfolio_value = config["risk"]["portfolio_value"]

    portfolio_returns = calculate_portfolio_returns(
        returns,
        weights,
    )

    annual_volatility, contributions = portfolio_statistics(
        returns,
        weights,
    )

    ewma = calculate_ewma(
        portfolio_returns,
        config["risk"]["ewma_lambda"],
    )

    risk_results = []

    for confidence in config["risk"]["confidence_levels"]:

        var = historical_var(portfolio_returns, confidence)

        es = expected_shortfall(portfolio_returns, confidence)

        risk_results.append({
            "Confidence Level": confidence,
            "Historical VaR": var,
            "Expected Shortfall": es,
            "VaR Dollars": var * portfolio_value,
            "ES Dollars": es * portfolio_value,
        })

    risk_table = pd.DataFrame(risk_results)

    performance = pd.DataFrame([{
        "Annualized Volatility": annual_volatility,
        "Maximum Drawdown": maximum_drawdown(portfolio_returns),
        "Annualized EWMA Volatility": ewma.iloc[-1],
        "Observations": len(portfolio_returns),
    }])

    risk_table.to_csv(
        OUTPUT_DIR / "risk_summary.csv",
        index=False,
    )

    performance.to_csv(
        OUTPUT_DIR / "portfolio_summary.csv",
        index=False,
    )

    contributions.to_csv(
        OUTPUT_DIR / "risk_contributions.csv"
    )

    portfolio_returns.to_csv(
        OUTPUT_DIR / "portfolio_returns.csv"
    )

    ewma.to_csv(
        OUTPUT_DIR / "ewma_volatility.csv"
    )

    plot_risk(portfolio_returns, ewma)

    print("\nPORTFOLIO RISK MEASURES\n")

    print(risk_table.round(4).to_string(index=False))

    print("\nPORTFOLIO SUMMARY\n")

    print(performance.round(4).to_string(index=False))

    print("\nRISK CONTRIBUTIONS\n")

    print(contributions.round(4).to_string())


if __name__ == "__main__":
    main()