import numpy as np
import pandas as pd
import pytest

from src.econometrics.event_study import run_event_study


def create_test_data():
    """Create synthetic data with known parameters."""

    rng = np.random.default_rng(42)

    dates = pd.bdate_range(
        start="2000-01-03",
        periods=200,
    )

    market = rng.normal(0, 0.01, 200)

    true_alpha = 0.0002
    true_beta = 1.2

    asset = true_alpha + true_beta * market

    event_position = 150

    # Create estimation-period residual noise.
    estimation_slice = slice(10, 130)

    X = np.column_stack([
        np.ones(120),
        market[estimation_slice],
    ])

    noise = rng.normal(0, 0.005, 120)

    # Make the noise orthogonal to the regressors.
    coefficients = np.linalg.lstsq(
        X,
        noise,
        rcond=None,
    )[0]

    residual_noise = noise - X @ coefficients

    asset[estimation_slice] += residual_noise

    # Introduce a known abnormal return of -6%
    # across the three-day event window.
    asset[149:152] += np.array([
        -0.01,
        -0.04,
        -0.01,
    ])

    returns = pd.DataFrame({
        "ASSET": asset,
        "MARKET": market,
    }, index=dates)

    return returns, dates[event_position]


def test_event_study():

    returns, event_date = create_test_data()

    results, summary = run_event_study(
        returns=returns,
        asset="ASSET",
        benchmark="MARKET",
        event_date=event_date,
    )

    assert summary["Alpha"] == pytest.approx(0.0002)

    assert summary["Beta"] == pytest.approx(1.2)

    assert summary["CAR"] == pytest.approx(-0.06)

    assert summary["Estimation Observations"] == 120

    assert len(results) == 3

    assert 0 <= summary["P Value"] <= 1

    assert summary["CI Lower"] < summary["CAR"]

    assert summary["CI Upper"] > summary["CAR"]


def test_invalid_event_date():

    returns, _ = create_test_data()

    with pytest.raises(ValueError):

        run_event_study(
            returns=returns,
            asset="ASSET",
            benchmark="MARKET",
            event_date="1990-01-01",
        )


def test_insufficient_observations():

    returns, _ = create_test_data()

    with pytest.raises(ValueError):

        run_event_study(
            returns=returns,
            asset="ASSET",
            benchmark="MARKET",
            event_date=returns.index[10],
        )