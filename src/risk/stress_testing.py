from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

if __package__:

    from .portfolio_risk import calculate_portfolio_returns

else:

    from portfolio_risk import calculate_portfolio_returns


ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed"

OUTPUT_DIR = DATA_DIR / "stress_tests"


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

    events = pd.read_csv(
        ROOT / "data" / "reference" / "taiwan_strait_events.csv",
        parse_dates=["candidate_us_session"],
    )

    events = events.loc[events["status"] == "pilot"]

    weights = pd.Series(
        config["risk"]["portfolio_weights"],
        dtype=float,
    )

    return returns, events, weights, config


def historical_stress_tests(
    returns,
    events,
    weights,
    portfolio_value,
):

    """Replay historical geopolitical event windows."""

    portfolio_returns = calculate_portfolio_returns(
        returns,
        weights,
    )

    results = []

    for _, event in events.iterrows():

        date = event["candidate_us_session"]

        position = portfolio_returns.index.get_loc(date)

        if position < 1 or position + 1 >= len(portfolio_returns):
            raise ValueError("Incomplete historical event window.")

        event_returns = portfolio_returns.iloc[
            position - 1:position + 2
        ]

        cumulative_return = (
            (1 + event_returns).prod() - 1
        )

        pnl = portfolio_value * cumulative_return

        results.append({
            "Event ID": event["event_id"],
            "Event Name": event["event_name"],
            "Event Date": date,
            "Portfolio Return": cumulative_return,
            "Profit or Loss": pnl,
            "Ending Portfolio Value": portfolio_value + pnl,
        })

    return pd.DataFrame(results)


def hypothetical_stress_tests(weights, config):

    """Calculate losses under hypothetical market shocks."""

    portfolio_value = config["risk"]["portfolio_value"]

    summaries = []

    contributions = []

    for scenario_id, scenario in config["scenarios"].items():

        shocks = pd.Series(
            scenario["shocks"],
            dtype=float,
        )

        if set(shocks.index) != set(weights.index):
            raise ValueError(
                f"Scenario {scenario_id} has missing or extra assets."
            )

        shocks = shocks.reindex(weights.index)

        if not np.isfinite(shocks.to_numpy()).all():
            raise ValueError("Invalid scenario shocks.")

        if (shocks < -1).any():
            raise ValueError("Price shocks cannot be below -100%.")

        weighted_returns = weights * shocks

        dollar_contributions = (
            weighted_returns * portfolio_value
        )

        portfolio_return = weighted_returns.sum()

        pnl = dollar_contributions.sum()

        summaries.append({
            "Scenario": scenario["name"],
            "Portfolio Return": portfolio_return,
            "Profit or Loss": pnl,
            "Ending Portfolio Value": portfolio_value + pnl,
        })

        for asset in weights.index:

            contributions.append({
                "Scenario": scenario["name"],
                "Asset": asset,
                "Weight": weights[asset],
                "Asset Shock": shocks[asset],
                "Portfolio Return Contribution": weighted_returns[asset],
                "Dollar Contribution": dollar_contributions[asset],
            })

    return (
        pd.DataFrame(summaries),
        pd.DataFrame(contributions),
    )


def plot_scenarios(historical, hypothetical):

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(12, 9),
    )

    historical = historical.sort_values("Portfolio Return")

    historical_colors = [
        "#dc2626" if value < 0 else "#16a34a"
        for value in historical["Portfolio Return"]
    ]

    axes[0].barh(
        historical["Event Name"],
        historical["Portfolio Return"] * 100,
        color=historical_colors,
    )

    axes[0].set_title("Historical Geopolitical Event Returns")

    axes[0].set_xlabel("Three-Session Portfolio Return (%)")

    axes[0].axvline(0, color="gray")

    axes[1].barh(
        hypothetical["Scenario"],
        hypothetical["Portfolio Return"] * 100,
        color="#dc2626",
    )

    axes[1].set_title("Hypothetical Geopolitical Stress Scenarios")

    axes[1].set_xlabel("Instantaneous Portfolio Return (%)")

    axes[1].axvline(0, color="gray")

    for ax in axes:

        ax.grid(axis="x", alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "stress_scenarios.png",
        dpi=300,
    )

    plt.close(fig)


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    returns, events, weights, config = load_inputs()

    historical = historical_stress_tests(
        returns,
        events,
        weights,
        config["risk"]["portfolio_value"],
    )

    hypothetical, contributions = hypothetical_stress_tests(
        weights,
        config,
    )

    historical.to_csv(
        OUTPUT_DIR / "historical_stress.csv",
        index=False,
    )

    hypothetical.to_csv(
        OUTPUT_DIR / "hypothetical_stress.csv",
        index=False,
    )

    contributions.to_csv(
        OUTPUT_DIR / "scenario_contributions.csv",
        index=False,
    )

    plot_scenarios(historical, hypothetical)

    print("\nHISTORICAL GEOPOLITICAL SCENARIOS\n")

    print(historical.round(4).to_string(index=False))

    print("\nHYPOTHETICAL STRESS SCENARIOS\n")

    print(hypothetical.round(4).to_string(index=False))

    print("\nStress testing complete.")


if __name__ == "__main__":
    main()