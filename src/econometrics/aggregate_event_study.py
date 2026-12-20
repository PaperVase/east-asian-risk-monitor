from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scipy.stats import t
from statsmodels.stats.multitest import multipletests


ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed" / "event_studies"


def calculate_caar(summary):

    """Calculate cross-event average CAR statistics."""

    if summary.duplicated(["Event ID", "Asset"]).any():
        raise ValueError("Duplicate event and asset observations.")

    output = []

    for asset, group in summary.groupby("Asset"):

        car_values = group["CAR"].to_numpy()

        if not np.isfinite(car_values).all():
            raise ValueError("Invalid CAR observations.")

        n = len(car_values)

        if n < 2:
            raise ValueError("Insufficient event observations.")

        caar = car_values.mean()

        standard_deviation = car_values.std(ddof=1)

        standard_error = standard_deviation / np.sqrt(n)

        if standard_error <= 0:
            raise ValueError("Invalid cross-event standard error.")

        t_statistic = caar / standard_error

        p_value = 2 * t.sf(
            abs(t_statistic),
            df=n - 1,
        )

        critical_value = t.ppf(
            0.975,
            df=n - 1,
        )

        ci_lower = caar - critical_value * standard_error
        ci_upper = caar + critical_value * standard_error

        # Measure sensitivity to removing any single episode.
        leave_one_out = [
            np.delete(car_values, i).mean()
            for i in range(n)
        ]

        output.append({
            "Asset": asset,
            "Events": n,
            "CAAR": caar,
            "Standard Deviation": standard_deviation,
            "Standard Error": standard_error,
            "T Statistic": t_statistic,
            "P Value": p_value,
            "CI Lower": ci_lower,
            "CI Upper": ci_upper,
            "Negative Events": (car_values < 0).sum(),
            "Positive Events": (car_values > 0).sum(),
            "Leave One Out Min": min(leave_one_out),
            "Leave One Out Max": max(leave_one_out),
        })

    results = pd.DataFrame(output)

    # Adjust the two primary aggregate hypothesis tests.
    rejected, adjusted_p, _, _ = multipletests(
        results["P Value"],
        alpha=0.05,
        method="holm",
    )

    results["Adjusted P Value"] = adjusted_p
    results["Significant"] = rejected

    return results


def adjust_individual_tests(summary):

    """Correct for multiple individual event tests."""

    summary = summary.copy()

    rejected, adjusted_p, _, _ = multipletests(
        summary["P Value"],
        alpha=0.05,
        method="holm",
    )

    summary["Adjusted P Value"] = adjusted_p
    summary["Adjusted Significant"] = rejected

    return summary


def plot_caar(daily, summary):

    """Plot cumulative average abnormal returns."""

    if daily.duplicated(
        ["Event ID", "Asset", "Relative Day"]
    ).any():
        raise ValueError("Duplicate daily abnormal returns.")

    expected_counts = summary.groupby("Asset")["Event ID"].nunique()

    counts = daily.groupby(
        ["Asset", "Relative Day"]
    )["Event ID"].nunique()

    for (asset, day), count in counts.items():
        if count != expected_counts.loc[asset]:
            raise ValueError("Incomplete daily event sample.")

    aar = (
        daily.groupby(["Relative Day", "Asset"])
        ["Abnormal Return"]
        .mean()
        .unstack("Asset")
        .sort_index()
    )

    caar_path = aar.cumsum()

    plt.figure(figsize=(10, 6))

    for asset in caar_path.columns:

        plt.plot(
            caar_path.index,
            caar_path[asset] * 100,
            marker="o",
            linewidth=2,
            label=asset,
        )

    plt.axhline(0, color="gray", linestyle="--")

    plt.axvline(
        0,
        color="red",
        linestyle="--",
        label="Event Day",
    )

    plt.title("Cumulative Average Abnormal Returns")
    plt.xlabel("Trading Days Relative to Event")
    plt.ylabel("CAAR (%)")

    plt.xticks(caar_path.index)
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        DATA_DIR / "caar_chart.png",
        dpi=300,
    )

    plt.close()

    return caar_path


def main():

    summary = pd.read_csv(
        DATA_DIR / "event_study_summary.csv"
    )

    daily = pd.read_csv(
        DATA_DIR / "daily_abnormal_returns.csv"
    )

    aggregate = calculate_caar(summary)

    adjusted = adjust_individual_tests(summary)

    caar_path = plot_caar(daily, summary)

    aggregate.to_csv(
        DATA_DIR / "aggregate_results.csv",
        index=False,
    )

    adjusted.to_csv(
        DATA_DIR / "adjusted_individual_results.csv",
        index=False,
    )

    caar_path.to_csv(
        DATA_DIR / "caar_path.csv"
    )

    print("\nAGGREGATE EVENT STUDY RESULTS\n")
    print(aggregate.round(4).to_string(index=False))

    print("\nMULTIPLE-TESTING ADJUSTED RESULTS\n")

    columns = [
        "Event Name",
        "Asset",
        "CAR",
        "P Value",
        "Adjusted P Value",
        "Adjusted Significant",
    ]

    print(
        adjusted[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nAverage cumulative abnormal return path:")
    print(caar_path.round(4))


if __name__ == "__main__":
    main()