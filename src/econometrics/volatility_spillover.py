from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from scipy.stats import t
from statsmodels.stats.multitest import multipletests


ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed"

OUTPUT_DIR = DATA_DIR / "spillovers"

WINDOW = 20

TRADING_DAYS = 252

VOLATILITY_ASSETS = ["EWT", "SOXX"]

REGIONAL_ASSETS = ["MCHI", "EWJ", "EWY", "EWH"]


def load_inputs():

    returns = pd.read_csv(
        DATA_DIR / "simple_returns.csv",
        index_col="Date",
        parse_dates=True,
    )

    events = pd.read_csv(
        ROOT / "data" / "reference" / "taiwan_strait_events.csv",
        parse_dates=["candidate_us_session"],
    )

    events = events.loc[events["status"] == "pilot"]

    with open(
        ROOT / "config" / "settings.yaml",
        encoding="utf-8",
    ) as file:
        config = yaml.safe_load(file)

    return returns, events, config


def analyze_events(returns, events):

    volatility_results = []

    correlation_results = []

    for _, event in events.iterrows():

        date = event["candidate_us_session"]

        position = returns.index.get_loc(date)

        if position < WINDOW or position + WINDOW > len(returns):
            raise ValueError("Insufficient event-window data.")

        pre = returns.iloc[position - WINDOW:position]

        post = returns.iloc[position:position + WINDOW]

        print(f"Analyzing risk: {event['event_name']}")

        # Calculate pre-event and post-event volatility.
        for asset in VOLATILITY_ASSETS:

            pre_vol = pre[asset].std() * np.sqrt(TRADING_DAYS)

            post_vol = post[asset].std() * np.sqrt(TRADING_DAYS)

            volatility_results.append({
                "Event ID": event["event_id"],
                "Event Name": event["event_name"],
                "Asset": asset,
                "Pre Volatility": pre_vol,
                "Post Volatility": post_vol,
                "Change": post_vol - pre_vol,
            })

        # Calculate regional correlation changes.
        for asset in REGIONAL_ASSETS:

            pre_corr = pre["EWT"].corr(pre[asset])

            post_corr = post["EWT"].corr(post[asset])

            correlation_results.append({
                "Event ID": event["event_id"],
                "Event Name": event["event_name"],
                "Pair": f"EWT-{asset}",
                "Pre Correlation": pre_corr,
                "Post Correlation": post_corr,
                "Change": post_corr - pre_corr,
            })

    return (
        pd.DataFrame(volatility_results),
        pd.DataFrame(correlation_results),
    )


def paired_test(pre, post, name):

    """Test average paired changes across geopolitical episodes."""

    changes = np.asarray(post) - np.asarray(pre)

    n = len(changes)

    mean_change = changes.mean()

    standard_error = changes.std(ddof=1) / np.sqrt(n)

    if standard_error <= 0 or not np.isfinite(standard_error):
        raise ValueError("Invalid standard error.")

    t_statistic = mean_change / standard_error

    p_value = 2 * t.sf(
        abs(t_statistic),
        df=n - 1,
    )

    critical_value = t.ppf(0.975, df=n - 1)

    return {
        "Metric": name,
        "Events": n,
        "Pre Average": np.mean(pre),
        "Post Average": np.mean(post),
        "Average Change": mean_change,
        "T Statistic": t_statistic,
        "P Value": p_value,
        "CI Lower": mean_change - critical_value * standard_error,
        "CI Upper": mean_change + critical_value * standard_error,
    }


def statistical_tests(volatility, correlation):

    results = []

    for asset, group in volatility.groupby("Asset"):

        results.append(
            paired_test(
                group["Pre Volatility"],
                group["Post Volatility"],
                f"{asset} Volatility",
            )
        )

    # Average the four regional correlations within each event.
    regional_average = correlation.groupby("Event ID")[
        ["Pre Correlation", "Post Correlation"]
    ].mean()

    results.append(
        paired_test(
            regional_average["Pre Correlation"],
            regional_average["Post Correlation"],
            "Regional Correlation",
        )
    )

    results = pd.DataFrame(results)

    rejected, adjusted_p, _, _ = multipletests(
        results["P Value"],
        alpha=0.05,
        method="holm",
    )

    results["Adjusted P Value"] = adjusted_p

    results["Significant"] = rejected

    return results


def plot_rolling_risk(returns, events, config):

    """Visualize time-varying volatility and correlations."""

    rolling_volatility = (
        returns[VOLATILITY_ASSETS]
        .rolling(WINDOW)
        .std()
        * np.sqrt(TRADING_DAYS)
    )

    rolling_correlations = pd.DataFrame({
        asset: returns["EWT"].rolling(WINDOW).corr(returns[asset])
        for asset in REGIONAL_ASSETS
    })

    regional_average = rolling_correlations.mean(axis=1)

    start = config["study"]["start_date"]
    end = config["study"]["end_date"]

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(13, 9),
        sharex=True,
    )

    for asset in VOLATILITY_ASSETS:

        series = rolling_volatility[asset].loc[start:end]

        axes[0].plot(
            series.index,
            series * 100,
            label=asset,
            linewidth=1,
        )

    axes[0].set_title("20-Day Rolling Annualized Volatility")

    axes[0].set_ylabel("Annualized Volatility (%)")

    axes[0].legend()

    correlation_series = regional_average.loc[start:end]

    axes[1].plot(
        correlation_series.index,
        correlation_series,
        color="#2563eb",
        linewidth=1,
    )

    axes[1].set_title("Average Taiwan-Regional Equity Correlation")

    axes[1].set_ylabel("Correlation")

    axes[1].set_ylim(-1, 1)

    for ax in axes:

        for date in events["candidate_us_session"]:

            ax.axvline(
                date,
                color="red",
                alpha=0.35,
                linestyle="--",
            )

        ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "rolling_risk.png",
        dpi=300,
    )

    plt.close(fig)


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    returns, events, config = load_inputs()

    volatility, correlation = analyze_events(
        returns,
        events,
    )

    results = statistical_tests(
        volatility,
        correlation,
    )

    plot_rolling_risk(
        returns,
        events,
        config,
    )

    volatility.to_csv(
        OUTPUT_DIR / "event_volatility.csv",
        index=False,
    )

    correlation.to_csv(
        OUTPUT_DIR / "event_correlations.csv",
        index=False,
    )

    results.to_csv(
        OUTPUT_DIR / "spillover_summary.csv",
        index=False,
    )

    print("\nVOLATILITY AND CORRELATION RESULTS\n")

    print(results.round(4).to_string(index=False))

    print("\nREGIONAL CORRELATION PAIRS\n")

    print(
        correlation.groupby("Pair")[
            ["Pre Correlation", "Post Correlation", "Change"]
        ].mean().round(4)
    )

    print("\nAnalysis complete.")


if __name__ == "__main__":
    main()