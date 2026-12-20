from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from event_study import run_event_study

from aggregate_event_study import calculate_caar


ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed"

OUTPUT_DIR = DATA_DIR / "robustness"


SPECIFICATIONS = {
    "Baseline": {
        "benchmark": "SPY",
        "start": -1,
        "end": 1,
    },

    "Global Benchmark": {
        "benchmark": "ACWI",
        "start": -1,
        "end": 1,
    },

    "Immediate Reaction": {
        "benchmark": "SPY",
        "start": 0,
        "end": 0,
    },

    "Extended Window": {
        "benchmark": "SPY",
        "start": -5,
        "end": 5,
    },

    "Persistence": {
        "benchmark": "SPY",
        "start": 0,
        "end": 20,
    },
}


def load_inputs():

    """Load financial returns, events and configuration."""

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


def run_specifications(returns, events, config):

    """Evaluate alternative event-study specifications."""

    assets = ["EWT", "SOXX"]

    aggregate_results = []
    individual_results = []

    settings = config["event_study"]

    for name, spec in SPECIFICATIONS.items():

        print(f"\nRunning specification: {name}")

        summaries = []

        for _, event in events.iterrows():

            for asset in assets:

                _, summary = run_event_study(
                    returns=returns,
                    asset=asset,
                    benchmark=spec["benchmark"],
                    event_date=event["candidate_us_session"],
                    estimation_start=settings["estimation_start"],
                    estimation_end=settings["estimation_end"],
                    event_start=spec["start"],
                    event_end=spec["end"],
                    significance_level=settings["significance_level"],
                )

                summary["Event ID"] = event["event_id"]
                summary["Specification"] = name
                summary["Event Name"] = event["event_name"]

                summaries.append(summary)

        summary_df = pd.DataFrame(summaries)

        aggregate = calculate_caar(summary_df)

        aggregate["Specification"] = name

        aggregate["Benchmark"] = spec["benchmark"]

        aggregate["Window"] = (
            f"[{spec['start']}, {spec['end']}]"
        )

        individual_results.append(summary_df)

        aggregate_results.append(aggregate)

    return (
        pd.concat(aggregate_results, ignore_index=True),
        pd.concat(individual_results, ignore_index=True),
    )


def plot_robustness(results):

    """Visualize CAAR estimates and confidence intervals."""

    specifications = list(SPECIFICATIONS.keys())

    positions = np.arange(len(specifications))

    fig, ax = plt.subplots(figsize=(11, 6))

    colors = {
        "EWT": "#2563eb",
        "SOXX": "#e67e22",
    }

    offsets = {
        "EWT": -0.12,
        "SOXX": 0.12,
    }

    for asset in ["EWT", "SOXX"]:

        data = (
            results.loc[results["Asset"] == asset]
            .set_index("Specification")
            .loc[specifications]
        )

        estimates = data["CAAR"] * 100

        lower_error = (
            data["CAAR"] - data["CI Lower"]
        ) * 100

        upper_error = (
            data["CI Upper"] - data["CAAR"]
        ) * 100

        ax.errorbar(
            estimates,
            positions + offsets[asset],
            xerr=np.array([lower_error, upper_error]),
            fmt="o",
            capsize=5,
            color=colors[asset],
            label=asset,
        )

    ax.axvline(
        0,
        color="gray",
        linestyle="--",
    )

    ax.set_yticks(positions)

    ax.set_yticklabels(specifications)

    ax.invert_yaxis()

    ax.set_xlabel("Cumulative Average Abnormal Return (%)")

    ax.set_title("Event Study Robustness Across Specifications")

    ax.legend()

    ax.grid(axis="x", alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "robustness_chart.png",
        dpi=300,
    )

    plt.close(fig)


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    returns, events, config = load_inputs()

    aggregate, individual = run_specifications(
        returns,
        events,
        config,
    )

    aggregate.to_csv(
        OUTPUT_DIR / "robustness_summary.csv",
        index=False,
    )

    individual.to_csv(
        OUTPUT_DIR / "individual_robustness_results.csv",
        index=False,
    )

    plot_robustness(aggregate)

    columns = [
        "Specification",
        "Asset",
        "Benchmark",
        "Window",
        "CAAR",
        "CI Lower",
        "CI Upper",
        "P Value",
        "Adjusted P Value",
    ]

    print("\nROBUSTNESS RESULTS\n")

    print(
        aggregate[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nRobustness analysis complete.")


if __name__ == "__main__":
    main()