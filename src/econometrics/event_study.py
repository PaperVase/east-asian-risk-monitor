import numpy as np
import pandas as pd
import statsmodels.api as sm

from scipy.stats import t


def run_event_study(
    returns,
    asset,
    benchmark,
    event_date,
    estimation_start=-140,
    estimation_end=-21,
    event_start=-1,
    event_end=1,
    significance_level=0.05,
):
    """Estimate abnormal returns surrounding a financial event."""

    # 1. Validate inputs
    event_date = pd.Timestamp(event_date)

    if asset == benchmark:
        raise ValueError("Asset and benchmark must differ.")

    if not returns.index.is_monotonic_increasing:
        raise ValueError("Trading dates must be sorted.")

    if returns.index.has_duplicates:
        raise ValueError("Duplicate trading dates detected.")

    if event_date not in returns.index:
        raise ValueError("Event date is not a trading session.")

    if not estimation_start <= estimation_end < event_start <= 0 <= event_end:
        raise ValueError("Invalid estimation or event window.")

    if not 0 < significance_level < 1:
        raise ValueError("Invalid significance level.")

    event_position = returns.index.get_loc(event_date)

    if event_position + estimation_start < 0:
        raise ValueError("Insufficient pre-event observations.")

    if event_position + event_end >= len(returns):
        raise ValueError("Insufficient post-event observations.")

    # 2. Extract estimation window
    estimation_data = returns.iloc[
        event_position + estimation_start:
        event_position + estimation_end + 1
    ][[asset, benchmark]]

    # 3. Extract event window
    event_data = returns.iloc[
        event_position + event_start:
        event_position + event_end + 1
    ][[asset, benchmark]]

    if not np.isfinite(estimation_data.to_numpy()).all():
        raise ValueError("Invalid estimation returns.")

    if not np.isfinite(event_data.to_numpy()).all():
        raise ValueError("Invalid event returns.")

    # 4. Estimate the OLS market model
    y = estimation_data[asset].to_numpy()

    X = sm.add_constant(
        estimation_data[benchmark].to_numpy(),
        has_constant="add",
    )

    if len(y) <= 2 or np.linalg.matrix_rank(X) < 2:
        raise ValueError("Insufficient market-model variation.")

    model = sm.OLS(y, X, missing="raise").fit()

    alpha = model.params[0]
    beta = model.params[1]

    # 5. Predict expected event-period returns
    X_event = sm.add_constant(
        event_data[benchmark].to_numpy(),
        has_constant="add",
    )

    expected_returns = model.predict(X_event)

    actual_returns = event_data[asset].to_numpy()

    # 6. Calculate abnormal and cumulative abnormal returns
    abnormal_returns = actual_returns - expected_returns

    cumulative_abnormal_returns = np.cumsum(abnormal_returns)

    car = abnormal_returns.sum()

    # 7. Estimate CAR variance, including parameter uncertainty
    residual_variance = model.mse_resid

    event_length = len(event_data)

    x_sum = X_event.sum(axis=0)

    car_variance = residual_variance * (
        event_length
        + x_sum @ np.linalg.solve(X.T @ X, x_sum)
    )

    if car_variance <= 0 or not np.isfinite(car_variance):
        raise ValueError("Invalid CAR variance.")

    car_standard_error = np.sqrt(car_variance)

    # 8. Hypothesis testing
    t_statistic = car / car_standard_error

    degrees_of_freedom = int(model.df_resid)

    p_value = 2 * t.sf(
        abs(t_statistic),
        df=degrees_of_freedom,
    )

    # 9. Confidence interval
    critical_value = t.ppf(
        1 - significance_level / 2,
        df=degrees_of_freedom,
    )

    ci_lower = car - critical_value * car_standard_error
    ci_upper = car + critical_value * car_standard_error

    # 10. Organize daily results
    results = pd.DataFrame({
        "Relative Day": range(event_start, event_end + 1),
        "Actual Return": actual_returns,
        "Expected Return": expected_returns,
        "Abnormal Return": abnormal_returns,
        "Cumulative Abnormal Return": cumulative_abnormal_returns,
    }, index=event_data.index)

    # 11. Organize model statistics
    summary = {
        "Asset": asset,
        "Benchmark": benchmark,
        "Event Date": event_date,
        "Alpha": alpha,
        "Beta": beta,
        "R Squared": model.rsquared,
        "Estimation Observations": len(estimation_data),
        "CAR": car,
        "CAR Standard Error": car_standard_error,
        "T Statistic": t_statistic,
        "P Value": p_value,
        "CI Lower": ci_lower,
        "CI Upper": ci_upper,
        "Significant": p_value < significance_level,
    }

    return results, summary