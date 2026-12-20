import pandas as pd
import pytest

from src.risk.portfolio_risk import (
    historical_var,
    expected_shortfall,
    calculate_portfolio_returns,
)


def test_historical_var():

    returns = pd.Series([
        -0.04,
        -0.03,
        -0.02,
        -0.01,
    ])

    assert historical_var(
        returns,
        0.625,
    ) == pytest.approx(0.03)


def test_expected_shortfall():

    returns = pd.Series([
        -0.04,
        -0.03,
        -0.02,
        -0.01,
    ])

    expected = (
        0.04 + 0.5 * 0.03
    ) / 1.5

    assert expected_shortfall(
        returns,
        0.625,
    ) == pytest.approx(expected)


def test_portfolio_returns():

    returns = pd.DataFrame({
        "A": [0.10],
        "B": [-0.04],
    })

    weights = pd.Series({
        "A": 0.60,
        "B": 0.40,
    })

    actual = calculate_portfolio_returns(
        returns,
        weights,
    )

    assert actual.iloc[0] == pytest.approx(0.044)