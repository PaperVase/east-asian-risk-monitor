from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import yaml

from event_study import run_event_study

from aggregate_event_study import calculate_caar


ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed"

OUTPUT_DIR = DATA_DIR / "exposure"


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

    snapshot_path = (
        DATA_DIR / "pilot_snapshot" / "simple_returns.csv"
    )

    if snapshot_path.exists():

        pilot_returns = pd.read_csv(
            snapshot_path,
            index_col="Date",
            parse_dates=True,
        )

        primary_columns = [
            "EWT", "SOXX", "SPY", "ACWI"
        ]

        pd.testing.assert_index_equal(
            returns.index,
            pilot_returns.index,
        )

        max_revision = (
            returns[primary_columns]
            - pilot_returns[primary_columns]
        ).abs().max()

        print("\nMaximum return revisions:")
        print(max_revision)

        if (max_revision > 0.0001).any():
            raise ValueError(
                "Historical data revisions require review."
            )

    else:

        print(
            "Original pilot snapshot unavailable. "
            "Historical revision comparison skipped."
        )

    events = pd.read_csv(
        ROOT / "data" / "reference" / "taiwan_strait_events.csv",
        parse_dates=["candidate_us_session"],
    )

    events = events.loc[events["status"] == "pilot"]

    return returns, events, config

def calculate_exposure(returns, events, config):

    groups = config["asset_groups"]

    primary = set(groups["primary"])

    research_assets = list(dict.fromkeys(
        groups["regional"] + groups["semiconductor"]
    ))

    # Secondary outcomes are analyzed separately.
    secondary_assets = [
        asset for asset in research_assets
        if asset not in primary
    ]

    settings = config["event_study"]

    summaries = []

    for asset in secondary_assets:

        print(f"Analyzing exposure: {asset}")

        for _, event in events.iterrows():

            _, summary = run_event_study(
                returns=returns,
                asset=asset,
                benchmark=settings["benchmark"],
                event_date=event["candidate_us_session"],
                estimation_start=settings["estimation_start"],
                estimation_end=settings["estimation_end"],
                event_start=settings["event_start"],
                event_end=settings["event_end"],
                significance_level=settings["significance_level"],
            )

            summary["Event ID"] = event["event_id"]

            summary["Event Name"] = event["event_name"]

            summaries.append(summary)

    individual = pd.DataFrame(summaries)

    aggregate = calculate_caar(individual)

    aggregate["Group"] = aggregate["Asset"].apply(
        lambda asset:
            "Regional"
            if asset in groups["regional"]
            else "Semiconductor"
    )

    return individual, aggregate


def plot_exposure(aggregate):

    data = aggregate.sort_values("CAAR")

    estimates = data["CAAR"] * 100

    lower_error = (
        data["CAAR"] - data["CI Lower"]
    ) * 100

    upper_error = (
        data["CI Upper"] - data["CAAR"]
    ) * 100

    fig, ax = plt.subplots(figsize=(10, 7))

    positions = np.arange(len(data))

    ax.errorbar(
        estimates,
        positions,
        xerr=np.array([lower_error, upper_error]),
        fmt="o",
        capsize=4,
        color="#2563eb",
    )

    ax.set_yticks(positions)

    ax.set_yticklabels(data["Asset"])

    ax.axvline(
        0,
        linestyle="--",
        color="gray",
    )

    ax.set_xlabel("Cumulative Average Abnormal Return (%)")

    ax.set_title("Secondary Geopolitical Equity Exposure")

    ax.grid(axis="x", alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "exposure_chart.png",
        dpi=300,
    )

    plt.close(fig)


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    returns, events, config = load_inputs()

    individual, aggregate = calculate_exposure(
        returns,
        events,
        config,
    )

    individual.to_csv(
        OUTPUT_DIR / "individual_exposure_results.csv",
        index=False,
    )

    aggregate.to_csv(
        OUTPUT_DIR / "aggregate_exposure_results.csv",
        index=False,
    )

    plot_exposure(aggregate)

    columns = [
        "Asset",
        "Group",
        "Events",
        "CAAR",
        "CI Lower",
        "CI Upper",
        "P Value",
        "Adjusted P Value",
        "Significant",
    ]

    print("\nSECONDARY EXPOSURE RESULTS\n")

    print(
        aggregate[columns]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()