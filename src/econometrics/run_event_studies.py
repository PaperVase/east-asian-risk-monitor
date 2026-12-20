from pathlib import Path

import pandas as pd
import yaml

from event_study import run_event_study


ROOT = Path(__file__).resolve().parents[2]

EVENT_PATH = ROOT / "data" / "reference" / "taiwan_strait_events.csv"

RETURN_PATH = ROOT / "data" / "processed" / "simple_returns.csv"

OUTPUT_DIR = ROOT / "data" / "processed" / "event_studies"


def main():

    # 1. Load research configuration
    with open(
        ROOT / "config" / "settings.yaml",
        encoding="utf-8",
    ) as file:
        config = yaml.safe_load(file)

    settings = config["event_study"]

    # 2. Load historical financial returns
    returns = pd.read_csv(
        RETURN_PATH,
        index_col="Date",
        parse_dates=True,
    )

    # 3. Load geopolitical event database
    events = pd.read_csv(
        EVENT_PATH,
        parse_dates=[
            "event_date",
            "candidate_us_session",
        ],
    )

    if events["event_id"].duplicated().any():
        raise ValueError("Duplicate event IDs detected.")

    # 4. Select the predefined pilot sample
    events = events.loc[
        events["status"] == "pilot"
    ].sort_values("event_date")

    if events.empty:
        raise ValueError("No pilot events found.")

    assets = ["EWT", "SOXX"]

    summaries = []
    daily_results = []

    # 5. Run event studies
    for _, event in events.iterrows():

        event_date = event["candidate_us_session"]

        print(f"\nAnalyzing: {event['event_name']}")

        for asset in assets:

            results, summary = run_event_study(
                returns=returns,
                asset=asset,
                benchmark=settings["benchmark"],
                event_date=event_date,
                estimation_start=settings["estimation_start"],
                estimation_end=settings["estimation_end"],
                event_start=settings["event_start"],
                event_end=settings["event_end"],
                significance_level=settings["significance_level"],
            )

            summary["Event ID"] = event["event_id"]
            summary["Event Name"] = event["event_name"]

            results["Event ID"] = event["event_id"]
            results["Event Name"] = event["event_name"]
            results["Asset"] = asset

            summaries.append(summary)
            daily_results.append(results)

            print(
                f"{asset}: "
                f"CAR = {summary['CAR']:.2%}, "
                f"p-value = {summary['P Value']:.4f}"
            )

    # 6. Combine the individual results
    summary_df = pd.DataFrame(summaries)

    daily_df = pd.concat(daily_results)

    # 7. Save results
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    summary_df.to_csv(
        OUTPUT_DIR / "event_study_summary.csv",
        index=False,
    )

    daily_df.to_csv(
        OUTPUT_DIR / "daily_abnormal_returns.csv",
        index_label="Date",
    )

    # 8. Display statistical results
    print("\nEVENT STUDY SUMMARY\n")

    columns = [
        "Event Name",
        "Asset",
        "Beta",
        "CAR",
        "T Statistic",
        "P Value",
        "Significant",
    ]

    print(
        summary_df[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nAnalysis complete.")


if __name__ == "__main__":
    main()