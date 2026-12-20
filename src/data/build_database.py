import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
import yaml


ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed"

DB_PATH = DATA_DIR / "risk_monitor.sqlite"


def main():

    with open(
        ROOT / "config" / "settings.yaml",
        encoding="utf-8",
    ) as file:
        config = yaml.safe_load(file)

    prices = pd.read_csv(
        DATA_DIR / "adjusted_prices.csv",
        index_col="Date",
        parse_dates=True,
    )

    returns = pd.read_csv(
        DATA_DIR / "simple_returns.csv",
        index_col="Date",
        parse_dates=True,
    )

    log_returns = pd.read_csv(
        DATA_DIR / "log_returns.csv",
        index_col="Date",
        parse_dates=True,
    )

    events = pd.read_csv(
        ROOT / "data" / "reference" / "taiwan_strait_events.csv"
    )

    # Verify the trading calendar.
    calendar = mcal.get_calendar("NYSE")

    end_date = (
        pd.Timestamp(config["data"]["end_date"])
        - pd.Timedelta(days=1)
    )

    schedule = calendar.schedule(
        start_date=config["data"]["start_date"],
        end_date=end_date,
    )

    expected_dates = schedule.index

    missing_dates = expected_dates.difference(prices.index)

    extra_dates = prices.index.difference(expected_dates)

    if len(missing_dates) or len(extra_dates):

        print("Missing trading sessions:", missing_dates)
        print("Unexpected trading sessions:", extra_dates)

        raise ValueError("Trading calendar discrepancy.")

    # Independently verify return calculations.
    expected_returns = prices.pct_change(
        fill_method=None
    ).iloc[1:]

    expected_log_returns = np.log(prices).diff().iloc[1:]

    pd.testing.assert_frame_equal(
        returns,
        expected_returns,
        check_dtype=False,
        atol=1e-10,
        rtol=1e-8,
    )

    pd.testing.assert_frame_equal(
        log_returns,
        expected_log_returns,
        check_dtype=False,
        atol=1e-10,
        rtol=1e-8,
    )

    print("Trading calendar validation passed.")
    print("Return calculation validation passed.")

    # Create the local research database.
    connection = sqlite3.connect(DB_PATH)

    try:

        connection.execute(
            "PRAGMA foreign_keys = ON"
        )

        connection.executescript("""
            DROP TABLE IF EXISTS daily_market_data;
            DROP TABLE IF EXISTS geopolitical_events;
            DROP TABLE IF EXISTS assets;

            CREATE TABLE assets (
                ticker TEXT PRIMARY KEY,
                name TEXT NOT NULL
            );

            CREATE TABLE daily_market_data (
                ticker TEXT NOT NULL,
                trade_date TEXT NOT NULL,
                adjusted_close REAL NOT NULL,
                simple_return REAL,
                log_return REAL,
                PRIMARY KEY (ticker, trade_date),
                FOREIGN KEY (ticker)
                    REFERENCES assets(ticker)
            );

            CREATE TABLE geopolitical_events (
                event_id TEXT PRIMARY KEY,
                event_name TEXT NOT NULL,
                event_date TEXT NOT NULL,
                category TEXT NOT NULL,
                direction TEXT NOT NULL,
                candidate_us_session TEXT NOT NULL,
                primary_source_url TEXT NOT NULL,
                secondary_source_url TEXT NOT NULL,
                status TEXT NOT NULL
            );
        """)

        connection.executemany(
            "INSERT INTO assets VALUES (?, ?)",
            list(config["assets"].items()),
        )

        records = []

        for ticker in prices.columns:

            for date, price in prices[ticker].items():

                simple = (
                    float(returns.at[date, ticker])
                    if date in returns.index else None
                )

                logarithmic = (
                    float(log_returns.at[date, ticker])
                    if date in log_returns.index else None
                )

                records.append((
                    ticker,
                    str(date.date()),
                    float(price),
                    simple,
                    logarithmic,
                ))

        connection.executemany("""
            INSERT INTO daily_market_data
            VALUES (?, ?, ?, ?, ?)
        """, records)

        event_columns = [
            "event_id",
            "event_name",
            "event_date",
            "category",
            "direction",
            "candidate_us_session",
            "primary_source_url",
            "secondary_source_url",
            "status",
        ]

        connection.executemany("""
            INSERT INTO geopolitical_events
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, events[event_columns].itertuples(
            index=False,
            name=None,
        ))

        connection.commit()

        summary = pd.read_sql_query("""
            SELECT
                ticker,
                COUNT(*) AS observations,
                MIN(trade_date) AS first_date,
                MAX(trade_date) AS last_date
            FROM daily_market_data
            GROUP BY ticker
            ORDER BY ticker
        """, connection)

        print("\nDATABASE SUMMARY\n")

        print(summary.to_string(index=False))

        print("\nTotal market observations:", len(records))

        print("Geopolitical events:", len(events))

        print("Database:", DB_PATH)

    finally:

        connection.close()


if __name__ == "__main__":
    main()