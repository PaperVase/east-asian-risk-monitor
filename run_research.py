import argparse
import subprocess
import sys

from pathlib import Path


ROOT = Path(__file__).resolve().parent


STAGES = [
    "src/data/build_database.py",

    "src/econometrics/descriptive_analysis.py",

    "src/econometrics/run_event_studies.py",

    "src/econometrics/aggregate_event_study.py",

    "src/econometrics/robustness_analysis.py",

    "src/econometrics/placebo_analysis.py",

    "src/econometrics/exposure_analysis.py",

    "src/econometrics/volatility_spillover.py",

    "src/risk/portfolio_risk.py",

    "src/risk/stress_testing.py",
]


def run_command(arguments):

    subprocess.run(
        [sys.executable, *arguments],
        cwd=ROOT,
        check=True,
    )


def main():

    parser = argparse.ArgumentParser(
        description="East Asian Risk Monitor Research Pipeline"
    )

    parser.add_argument(
        "--download",
        action="store_true",
        help="Download or refresh historical market data.",
    )

    args = parser.parse_args()

    print("RUNNING AUTOMATED TESTS", flush=True)

    run_command(["-m", "pytest", "tests", "-q"])

    if args.download:

        print("DOWNLOADING MARKET DATA", flush=True)

        run_command(["src/data/market_data.py"])

    elif not (
        ROOT / "data" / "processed" / "adjusted_prices.csv"
    ).exists():

        raise FileNotFoundError(
            "Market data unavailable. "
            "Run python run_research.py --download first."
        )

    for number, stage in enumerate(STAGES, start=1):

        print(
            f"\nSTAGE {number}/{len(STAGES)}: {stage}\n",
            flush=True,
        )

        run_command([stage])

    print("\nRESEARCH PIPELINE SUCCESSFULLY COMPLETED")


if __name__ == "__main__":
    main()