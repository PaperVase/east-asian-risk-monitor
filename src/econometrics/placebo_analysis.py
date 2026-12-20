from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from statsmodels.stats.multitest import multipletests

from event_study import run_event_study


ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed"

OUTPUT_DIR = DATA_DIR / "placebo"

N_SIMULATIONS = 10_000

RANDOM_SEED = 42

EXCLUSION_DAYS = 10

ASSETS = ["EWT", "SOXX"]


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

    with open(
        ROOT / "config" / "settings.yaml",
        encoding="utf-8",
    ) as file:
        config = yaml.safe_load(file)

    return returns, events, config


def get_car_vector(returns, event_date, settings):

    """Calculate event-window CARs for both assets."""

    values = []

    for asset in ASSETS:

        _, summary = run_event_study(
            returns=returns,
            asset=asset,
            benchmark=settings["benchmark"],
            event_date=event_date,
            estimation_start=settings["estimation_start"],
            estimation_end=settings["estimation_end"],
            event_start=settings["event_start"],
            event_end=settings["event_end"],
        )

        values.append(summary["CAR"])

    return np.array(values)


def build_placebo_pools(returns, events, config):

    """Build quarter-matched comparison date pools."""

    settings = config["event_study"]

    dates = returns.index

    positions = np.arange(len(dates))

    eligible = (
        (positions + settings["estimation_start"] >= 0)
        & (positions + settings["event_end"] < len(dates))
        & (dates >= pd.Timestamp(config["study"]["start_date"]))
        & (dates <= pd.Timestamp(config["study"]["end_date"]))
    )

    # Exclude trading dates near all documented events.
    for event_date in events["candidate_us_session"]:

        if event_date not in dates:
            raise ValueError(f"Invalid event session: {event_date}")

        event_position = dates.get_loc(event_date)

        eligible &= (
            np.abs(positions - event_position) > EXCLUSION_DAYS
        )

    pilot = events.loc[events["status"] == "pilot"]

    if pilot.empty:
        raise ValueError("No pilot events found.")

    # Our current six events occupy distinct quarters.
    if pilot["candidate_us_session"].dt.to_period("Q").duplicated().any():
        raise ValueError("Overlapping matching strata require review.")

    pools = []

    observed = []

    for _, event in pilot.iterrows():

        event_date = event["candidate_us_session"]

        quarter = event_date.to_period("Q")

        quarter_mask = dates.to_period("Q") == quarter

        candidate_dates = dates[eligible & quarter_mask]

        if len(candidate_dates) == 0:
            raise ValueError(f"No placebo dates for {quarter}")

        print(
            f"{event['Event Name'] if 'Event Name' in event else event['event_name']}: "
            f"{len(candidate_dates)} eligible placebo dates"
        )

        pool = np.array([
            get_car_vector(returns, date, settings)
            for date in candidate_dates
        ])

        pools.append(pool)

        observed.append(
            get_car_vector(returns, event_date, settings)
        )

    return pools, np.mean(observed, axis=0)


def simulate_placebo_caar(pools):

    """Simulate matched six-event CAAR distributions."""

    rng = np.random.default_rng(RANDOM_SEED)

    simulated = np.zeros(
        (N_SIMULATIONS, len(ASSETS))
    )

    for pool in pools:

        indices = rng.integers(
            low=0,
            high=len(pool),
            size=N_SIMULATIONS,
        )

        simulated += pool[indices]

    simulated /= len(pools)

    return simulated


def calculate_statistics(observed, simulated):

    """Compare observed CAARs with the placebo distribution."""

    results = []

    for i, asset in enumerate(ASSETS):

        distribution = simulated[:, i]

        extreme = np.sum(
            np.abs(distribution) >= abs(observed[i])
        )

        placebo_p = (
            (extreme + 1) / (N_SIMULATIONS + 1)
        )

        results.append({
            "Asset": asset,
            "Observed CAAR": observed[i],
            "Placebo Mean": distribution.mean(),
            "Placebo Standard Deviation": distribution.std(ddof=1),
            "Placebo 2.5 Percentile": np.quantile(distribution, 0.025),
            "Placebo 97.5 Percentile": np.quantile(distribution, 0.975),
            "Placebo P Value": placebo_p,
            "Simulations": N_SIMULATIONS,
        })

    results = pd.DataFrame(results)

    rejected, adjusted_p, _, _ = multipletests(
        results["Placebo P Value"],
        alpha=0.05,
        method="holm",
    )

    results["Adjusted P Value"] = adjusted_p

    results["Significant"] = rejected

    return results


def plot_distributions(observed, simulated):

    """Compare geopolitical CAAR with placebo distributions."""

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13, 5),
    )

    for i, asset in enumerate(ASSETS):

        ax = axes[i]

        ax.hist(
            simulated[:, i] * 100,
            bins=45,
            color="#64748b",
            alpha=0.8,
            edgecolor="white",
        )

        ax.axvline(
            observed[i] * 100,
            color="#dc2626",
            linewidth=2,
            label="Observed CAAR",
        )

        ax.axvline(
            0,
            color="black",
            linestyle="--",
            alpha=0.5,
        )

        ax.set_title(f"{asset}: Placebo CAAR Distribution")

        ax.set_xlabel("CAAR (%)")

        ax.set_ylabel("Simulation Frequency")

        ax.legend()

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "placebo_distributions.png",
        dpi=300,
    )

    plt.close(fig)


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    returns, events, config = load_inputs()

    pools, observed = build_placebo_pools(
        returns,
        events,
        config,
    )

    simulated = simulate_placebo_caar(pools)

    results = calculate_statistics(observed, simulated)

    plot_distributions(observed, simulated)

    results.to_csv(
        OUTPUT_DIR / "placebo_summary.csv",
        index=False,
    )

    pd.DataFrame(
        simulated,
        columns=ASSETS,
    ).to_csv(
        OUTPUT_DIR / "placebo_simulations.csv",
        index=False,
    )

    print("\nPLACEBO EVENT STUDY RESULTS\n")

    print(
        results.round(4).to_string(index=False)
    )

    print("\nPlacebo analysis complete.")


if __name__ == "__main__":
    main()