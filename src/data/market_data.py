from pathlib import Path
from datetime import datetime, timezone
import json

import numpy as np
import pandas as pd
import yaml
import yfinance as yf


# Project directories
ROOT = Path(__file__).resolve().parents[2]

CONFIG_PATH = ROOT / "config" / "settings.yaml"
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"


def load_config():
    """Load project configuration from YAML."""

    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def download_market_data(config):
    """Download historical daily market data."""

    tickers = list(config["assets"].keys())

    print(f"Downloading market data for: {tickers}")

    data = yf.download(
        tickers=tickers,
        start=config["data"]["start_date"],
        end=config["data"]["end_date"],
        interval=config["data"]["interval"],
        auto_adjust=False,
        group_by="column",
        multi_level_index=True,
        threads=False,
        progress=True,
    )

    if data is None or data.empty:
        raise ValueError("No market data was downloaded.")

    return data


def extract_adjusted_prices(data, config):
    """Extract adjusted daily closing prices."""

    tickers = list(config["assets"].keys())

    prices = data["Adj Close"].reindex(columns=tickers)

    prices = prices.sort_index()
    prices.index.name = "Date"

    return prices


def validate_prices(prices):
    """Validate the financial dataset."""

    if prices.empty:
        raise ValueError("Price dataset is empty.")

    if prices.index.duplicated().any():
        raise ValueError("Duplicate trading dates detected.")

    missing = prices.isna().sum()

    print("\nMissing observations:")
    print(missing)

    if missing.any():
        raise ValueError("Missing market prices detected.")

    if not np.isfinite(prices.to_numpy()).all():
        raise ValueError("Non-finite prices detected.")

    if (prices <= 0).any().any():
        raise ValueError("Non-positive prices detected.")

    print("\nData validation passed.")


def calculate_returns(prices):
    """Calculate daily simple and logarithmic returns."""

    simple_returns = prices.pct_change(fill_method=None).iloc[1:]

    log_returns = np.log(prices).diff().iloc[1:]

    return simple_returns, log_returns


def save_datasets(raw_data, prices, simple_returns, log_returns, config):
    """Save datasets and their source information."""

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    raw_data.to_csv(RAW_DIR / "market_data.csv")

    prices.to_csv(PROCESSED_DIR / "adjusted_prices.csv")

    simple_returns.to_csv(
        PROCESSED_DIR / "simple_returns.csv"
    )

    log_returns.to_csv(
        PROCESSED_DIR / "log_returns.csv"
    )

    metadata = {
        "source": "Yahoo Finance via yfinance",
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "yfinance_version": yf.__version__,
        "tickers": list(config["assets"].keys()),
        "requested_start": config["data"]["start_date"],
        "requested_end_exclusive": config["data"]["end_date"],
        "first_observation": str(prices.index.min().date()),
        "last_observation": str(prices.index.max().date()),
        "price_type": "Adjusted Close",
        "observations": len(prices),
    }

    with open(
        RAW_DIR / "market_data_metadata.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metadata, file, indent=4)

    print("\nDatasets successfully saved.")


def main():

    config = load_config()

    raw_data = download_market_data(config)

    prices = extract_adjusted_prices(raw_data, config)

    validate_prices(prices)

    simple_returns, log_returns = calculate_returns(prices)

    save_datasets(
        raw_data,
        prices,
        simple_returns,
        log_returns,
        config,
    )

    print("\nFirst five adjusted price observations:")
    print(prices.head())

    print("\nFirst five daily returns:")
    print(simple_returns.head())

    print("\nDataset dimensions:")
    print(prices.shape)

    print("\nDate range:")
    print(prices.index.min(), "to", prices.index.max())


if __name__ == "__main__":
    main()