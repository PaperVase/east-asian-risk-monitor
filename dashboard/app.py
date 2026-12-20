from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
import sys
import yaml


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from src.risk.portfolio_risk import (
    calculate_portfolio_returns,
    historical_var,
    expected_shortfall,
    portfolio_statistics,
    maximum_drawdown,
    calculate_ewma,
)

from src.risk.stress_testing import (
    hypothetical_stress_tests,
    historical_stress_tests,
)

DATA_DIR = ROOT / "data" / "processed"

REFERENCE_DIR = ROOT / "data" / "reference"

COLORS = [
    "#4EA5FF",
    "#22C9A8",
    "#F5B942",
    "#A78BFA",
    "#F87171",
    "#60A5FA",
]


st.set_page_config(
    page_title="East Asian Risk Monitor",
    page_icon="🌏",
    layout="wide",
)


def load_csv(path, **kwargs):

    if not path.exists():

        st.error(f"Required dataset not found: {path.name}")

        st.info(
            "Run the corresponding research script "
            "to generate this dataset."
        )

        st.stop()

    return pd.read_csv(path, **kwargs)


def percentage_table(data, columns):

    """Convert decimal returns to percentage units."""

    table = data.copy()

    for column in columns:

        table[column] = (table[column] * 100).round(2)

        table = table.rename(
            columns={column: f"{column} (%)"}
        )

    return table


# Navigation
st.sidebar.title("EAST ASIAN")
st.sidebar.caption("GEOPOLITICAL & FINANCIAL RISK MONITOR")

page = st.sidebar.radio(
    "Research Navigation",
    [
        "Overview",
        "Market Performance",
        "Geopolitical Events",
        "Event Studies",
        "Financial Spillovers",
        "Portfolio Risk",
        "Stress Testing",
    ],
)

with open(
    ROOT / "config" / "settings.yaml",
    encoding="utf-8",
) as file:
    app_config = yaml.safe_load(file)


if "active_weights" not in st.session_state:

    st.session_state["active_weights"] = (
        app_config["risk"]["portfolio_weights"].copy()
    )


if "active_portfolio_value" not in st.session_state:

    st.session_state["active_portfolio_value"] = (
        app_config["risk"]["portfolio_value"]
    )


# Restore the last valid allocation when revisiting Portfolio Risk.
if (
    page == "Portfolio Risk"
    and st.session_state.get("last_dashboard_page") != page
):

    st.session_state["editor_base_weights"] = (
        st.session_state["active_weights"].copy()
    )

    st.session_state["editor_base_value"] = (
        st.session_state["active_portfolio_value"]
    )


st.session_state["last_dashboard_page"] = page

st.sidebar.divider()

st.sidebar.caption(
    "Independent Quantitative Research | UW–Madison"
)


# =========================================================
# OVERVIEW
# =========================================================

if page == "Overview":

    st.title("East Asian Risk Monitor")

    st.caption(
        "Module 01 · Taiwan Strait and Semiconductor Risk"
    )

    aggregate = load_csv(
        DATA_DIR / "event_studies" / "aggregate_results.csv"
    )

    risk = load_csv(
        DATA_DIR / "risk" / "risk_summary.csv"
    )

    events = load_csv(
        REFERENCE_DIR / "taiwan_strait_events.csv"
    )

    pilot_count = (events["status"] == "pilot").sum()

    ewt = aggregate.loc[
        aggregate["Asset"] == "EWT", "CAAR"
    ].iloc[0]

    soxx = aggregate.loc[
        aggregate["Asset"] == "SOXX", "CAAR"
    ].iloc[0]

    var_99 = risk.loc[
        risk["Confidence Level"] == 0.99,
        "Historical VaR",
    ].iloc[0]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Taiwan CAAR", f"{ewt:.2%}")

    col2.metric("Semiconductor CAAR", f"{soxx:.2%}")

    col3.metric("Baseline VaR · 99%", f"{var_99:.2%}")

    col4.metric("Pilot Events", int(pilot_count))

    st.divider()

    st.subheader("Cumulative Average Abnormal Returns")

    caar = load_csv(
        DATA_DIR / "event_studies" / "caar_path.csv"
    )

    for asset in ["EWT", "SOXX"]:
        caar[asset] *= 100

    fig = px.line(
        caar,
        x="Relative Day",
        y=["EWT", "SOXX"],
        markers=True,
        color_discrete_sequence=COLORS,
        labels={
            "value": "CAAR (%)",
            "variable": "Asset",
        },
    )

    fig.add_vline(
        x=0,
        line_dash="dash",
        line_color="#94A3B8",
    )

    fig.add_hline(
        y=0,
        line_dash="dot",
        line_color="#64748B",
    )

    fig.update_xaxes(
        tickmode="array",
        tickvals=[-1, 0, 1],
        ticktext=["Day -1", "Event Day", "Day +1"],
    )

    fig.update_layout(
        height=350,
        margin=dict(l=10, r=10, t=20, b=10),
    )

    st.plotly_chart(fig)

    st.subheader("Preliminary Research Findings")

    st.markdown(
        """
        - No statistically significant average abnormal returns
          were identified across the six pilot episodes.
        - Estimated semiconductor volatility increased following
          the episodes, but the increase was statistically
          inconclusive.
        - Results remain preliminary due to the small event
          sample and potential confounding developments.
        """
    )

    st.caption(
        "Historical market study: 2015–2025. "
        "Pilot geopolitical episodes: 2022–2025."
    )


# =========================================================
# MARKET PERFORMANCE
# =========================================================

elif page == "Market Performance":

    st.title("Historical Market Performance")

    prices = load_csv(
        DATA_DIR / "adjusted_prices.csv",
        index_col="Date",
        parse_dates=True,
    )

    selected = st.multiselect(
        "Select financial assets",
        prices.columns.tolist(),
        default=["EWT", "SOXX", "SPY", "ACWI"],
    )

    if selected:

        selected_prices = prices.loc[
            "2015-01-01":"2025-12-31",
            selected,
        ]

        growth = (
            selected_prices / selected_prices.iloc[0]
        ) * 100

        fig = px.line(
            growth,
            color_discrete_sequence=COLORS,
            labels={
                "value": "Indexed Investment Value",
                "variable": "Asset",
            },
        )

        st.plotly_chart(fig)

        st.caption(
            "Each series is normalized to 100 at its "
            "first displayed adjusted closing price."
        )

        returns = selected_prices.pct_change(
            fill_method=None
        ).dropna()

        st.subheader("Return Correlations")

        fig_corr = px.imshow(
            returns.corr(),
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            aspect="auto",
        )

        st.plotly_chart(fig_corr)

    else:

        st.info("Select at least one asset.")


# =========================================================
# GEOPOLITICAL EVENTS
# =========================================================

elif page == "Geopolitical Events":

    st.title("Geopolitical Event Database")

    events = load_csv(
        REFERENCE_DIR / "taiwan_strait_events.csv"
    )

    status = st.multiselect(
        "Research status",
        events["status"].unique().tolist(),
        default=events["status"].unique().tolist(),
    )

    filtered = events.loc[
        events["status"].isin(status)
    ].sort_values("event_date")

    st.dataframe(
        filtered,
        hide_index=True,
        column_config={
            "primary_source_url":
                st.column_config.LinkColumn("Primary Source"),

            "secondary_source_url":
                st.column_config.LinkColumn("Independent Source"),
        },
    )

    st.caption(
        "Pilot events are included in the initial event studies. "
        "Candidate events require further research review."
    )


# =========================================================
# EVENT STUDIES
# =========================================================

elif page == "Event Studies":

    st.title("Econometric Event Studies")

    tabs = st.tabs([
        "Individual Events",
        "Aggregate Results",
        "Robustness",
    ])

    with tabs[0]:

        daily = load_csv(
            DATA_DIR / "event_studies" / "daily_abnormal_returns.csv"
        )

        event = st.selectbox(
            "Select geopolitical event",
            daily["Event Name"].unique(),
        )

        selected_event = daily.loc[
            daily["Event Name"] == event
        ].copy()

        selected_event["CAR (%)"] = (
            selected_event["Cumulative Abnormal Return"] * 100
        )

        fig = px.line(
            selected_event,
            x="Relative Day",
            y="CAR (%)",
            color="Asset",
            markers=True,
            color_discrete_sequence=COLORS,
        )

        fig.add_vline(x=0, line_dash="dash")

        fig.add_hline(y=0, line_dash="dot")

        st.plotly_chart(fig)

        st.dataframe(
            percentage_table(
                selected_event[[
                    "Asset",
                    "Relative Day",
                    "Actual Return",
                    "Expected Return",
                    "Abnormal Return",
                ]],
                [
                    "Actual Return",
                    "Expected Return",
                    "Abnormal Return",
                ],
            ),
            hide_index=True,
        )

    with tabs[1]:

        aggregate = load_csv(
            DATA_DIR / "event_studies" / "aggregate_results.csv"
        )

        st.dataframe(
            percentage_table(
                aggregate,
                ["CAAR", "CI Lower", "CI Upper"],
            ),
            hide_index=True,
        )

    with tabs[2]:

        robustness = load_csv(
            DATA_DIR / "robustness" / "robustness_summary.csv"
        )

        asset = st.selectbox(
            "Select asset",
            ["EWT", "SOXX"],
            key="robustness_asset",
        )

        filtered = robustness.loc[
            robustness["Asset"] == asset
        ]

        st.dataframe(
            percentage_table(
                filtered,
                ["CAAR", "CI Lower", "CI Upper"],
            ),
            hide_index=True,
        )

        st.image(
            DATA_DIR / "robustness" / "robustness_chart.png"
        )

# =========================================================
# FINANCIAL SPILLOVERS
# =========================================================

elif page == "Financial Spillovers":

    st.title("Financial Volatility and Regional Spillovers")

    st.caption(
        "Historical volatility dynamics and "
        "cross-market equity interconnectedness"
    )

    results = load_csv(
        DATA_DIR / "spillovers" / "spillover_summary.csv"
    )

    ewt = results.loc[
        results["Metric"] == "EWT Volatility"
    ].iloc[0]

    soxx = results.loc[
        results["Metric"] == "SOXX Volatility"
    ].iloc[0]

    correlation = results.loc[
        results["Metric"] == "Regional Correlation"
    ].iloc[0]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Taiwan Post-Event Volatility",
        f"{ewt['Post Average']:.2%}",
    )

    col2.metric(
        "Semiconductor Post-Event Volatility",
        f"{soxx['Post Average']:.2%}",
    )

    col3.metric(
        "Regional Post-Event Correlation",
        f"{correlation['Post Average']:.3f}",
    )

    returns = load_csv(
        DATA_DIR / "simple_returns.csv",
        index_col="Date",
        parse_dates=True,
    )

    events = load_csv(
        REFERENCE_DIR / "taiwan_strait_events.csv",
        parse_dates=["candidate_us_session"],
    )

    events = events.loc[events["status"] == "pilot"]

    window = st.slider(
        "Rolling Analysis Window (Trading Days)",
        min_value=10,
        max_value=120,
        value=20,
        step=5,
    )

    # Interactive rolling volatility.
    st.subheader("Rolling Annualized Volatility")

    volatility = (
        returns[["EWT", "SOXX"]]
        .rolling(window)
        .std()
        * (252 ** 0.5)
        * 100
    )

    volatility = volatility.loc[
        "2015-01-01":"2025-12-31"
    ]

    fig_vol = px.line(
        volatility,
        color_discrete_sequence=COLORS,
        labels={
            "value": "Annualized Volatility (%)",
            "variable": "Asset",
        },
    )

    for date in events["candidate_us_session"]:

        fig_vol.add_vline(
            x=date,
            line_color="#94A3B8",
            line_dash="dash",
            opacity=0.4,
        )

    fig_vol.update_layout(height=400)

    st.plotly_chart(fig_vol)

    # Interactive rolling correlations.
    st.subheader("Regional Equity Correlations")

    regional_asset = st.selectbox(
        "Compare Taiwan Against",
        ["MCHI", "EWJ", "EWY", "EWH", "SOXX"],
    )

    rolling_corr = (
        returns["EWT"]
        .rolling(window)
        .corr(returns[regional_asset])
    )

    rolling_corr = rolling_corr.loc[
        "2015-01-01":"2025-12-31"
    ]

    fig_corr = px.line(
        rolling_corr,
        color_discrete_sequence=["#22C9A8"],
    )

    fig_corr.update_yaxes(
        range=[-1, 1],
        title="Correlation",
    )

    for date in events["candidate_us_session"]:

        fig_corr.add_vline(
            x=date,
            line_color="#94A3B8",
            line_dash="dash",
            opacity=0.4,
        )

    fig_corr.update_layout(
        showlegend=False,
        height=400,
    )

    st.plotly_chart(fig_corr)

    st.subheader("Pre-Event vs. Post-Event Research Results")

    st.dataframe(
        results.round(4),
        hide_index=True,
    )

    st.caption(
        "The research statistics use fixed 20-session "
        "pre-event and post-event windows. "
        "The rolling-window slider changes the exploratory "
        "charts only."
    )

    st.info(
        "The estimated increases in volatility and average "
        "regional correlation were not statistically "
        "significant in the six-event pilot sample."
    )

# =========================================================
# PORTFOLIO RISK
# =========================================================

elif page == "Portfolio Risk":

    st.title("Portfolio Risk Analytics")

    st.caption(
        "Interactive historical portfolio risk modeling"
    )

    # Load financial data.
    returns = load_csv(
        DATA_DIR / "simple_returns.csv",
        index_col="Date",
        parse_dates=True,
    )

    with open(
        ROOT / "config" / "settings.yaml",
        encoding="utf-8",
    ) as file:
        config = yaml.safe_load(file)

    returns = returns.loc[
        config["study"]["start_date"]:
        config["study"]["end_date"]
    ]

    # Portfolio controls.
    col1, col2 = st.columns(2)

    portfolio_value = col1.number_input(
        "Portfolio Value ($)",
        min_value=1000,
        max_value=100_000_000,
        value=int(st.session_state["editor_base_value"]),
        step=10000,
    )

    confidence = col2.slider(
        "Confidence Level (%)",
        min_value=90.0,
        max_value=99.5,
        value=99.0,
        step=0.5,
    ) / 100

    st.subheader("Portfolio Allocation")

    default_weights = pd.DataFrame({
        "Asset": list(
            st.session_state["editor_base_weights"].keys()
        ),
        "Weight (%)": [
            weight * 100
            for weight in
            st.session_state["editor_base_weights"].values()
        ],
    })

    edited_weights = st.data_editor(
        default_weights,
        hide_index=True,
        disabled=["Asset"],
        num_rows="fixed",
        key="portfolio_weights_editor",
        column_config={
            "Weight (%)": st.column_config.NumberColumn(
                min_value=0.0,
                max_value=100.0,
                step=1.0,
                format="%.1f",
                required=True,
            )
        },
    )

    if edited_weights["Weight (%)"].isna().any():

        st.warning("Every asset requires a weight.")

        st.stop()

    total_weight = edited_weights["Weight (%)"].sum()

    st.metric(
        "Total Portfolio Allocation",
        f"{total_weight:.1f}%",
    )

    if abs(total_weight - 100) > 0.000001:

        st.warning(
            "Portfolio weights must total exactly 100%."
        )

        st.stop()

    weights = edited_weights.set_index("Asset")[
        "Weight (%)"
    ].astype(float) / 100

    st.session_state["active_weights"] = weights.to_dict()

    st.session_state["active_portfolio_value"] = portfolio_value

    # Run our financial risk engine.
    portfolio_returns = calculate_portfolio_returns(
        returns,
        weights,
    )

    var = historical_var(
        portfolio_returns,
        confidence,
    )

    es = expected_shortfall(
        portfolio_returns,
        confidence,
    )

    volatility, contributions = portfolio_statistics(
        returns,
        weights,
    )

    drawdown = maximum_drawdown(
        portfolio_returns
    )

    ewma = calculate_ewma(
        portfolio_returns,
        config["risk"]["ewma_lambda"],
    )

    st.divider()

    st.subheader("Portfolio Risk Summary")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Historical VaR",
        f"${var * portfolio_value:,.0f}",
    )

    col2.metric(
        "Expected Shortfall",
        f"${es * portfolio_value:,.0f}",
    )

    col3.metric(
        "Annualized Volatility",
        f"{volatility:.2%}",
    )

    col4, col5, col6 = st.columns(3)

    col4.metric(
        "VaR (% of Portfolio)",
        f"{var:.2%}",
    )

    col5.metric(
        "Maximum Drawdown",
        f"{drawdown:.2%}",
    )

    col6.metric(
        "EWMA Volatility",
        f"{ewma.iloc[-1]:.2%}",
    )

    # Risk contribution chart.
    st.subheader(
        "Capital Allocation vs. Risk Contribution"
    )

    contributions.index.name = "Asset"

    chart_data = percentage_table(
        contributions.reset_index(),
        ["Weight", "Share of Portfolio Risk"],
    )

    fig = px.bar(
        chart_data,
        x="Asset",
        y=[
            "Weight (%)",
            "Share of Portfolio Risk (%)",
        ],
        barmode="group",
        color_discrete_sequence=COLORS,
        labels={
            "value": "Percentage (%)",
            "variable": "Measure",
        },
    )

    fig.update_layout(height=400)

    st.plotly_chart(fig)

    # Portfolio loss distribution.
    st.subheader("Daily Portfolio Loss Distribution")

    loss_data = pd.DataFrame({
        "Loss (%)": -portfolio_returns * 100
    })

    fig_loss = px.histogram(
        loss_data,
        x="Loss (%)",
        nbins=80,
        color_discrete_sequence=["#4EA5FF"],
    )

    fig_loss.add_vline(
        x=var * 100,
        line_color="#F5B942",
        line_dash="dash",
        annotation_text="VaR",
    )

    fig_loss.add_vline(
        x=es * 100,
        line_color="#F87171",
        line_dash="dash",
        annotation_text="Expected Shortfall",
    )

    fig_loss.update_layout(height=380)

    st.plotly_chart(fig_loss)

    # Time-varying portfolio volatility.
    st.subheader("EWMA Portfolio Volatility")

    fig_ewma = px.line(
        ewma * 100,
        color_discrete_sequence=["#22C9A8"],
        labels={
            "value": "Annualized Volatility (%)",
            "index": "Date",
        },
    )

    fig_ewma.update_layout(
        showlegend=False,
        height=350,
    )

    st.plotly_chart(fig_ewma)

    st.caption(
        "Hypothetical constant-weight portfolio. "
        "Risk estimates use historical returns from "
        "2015–2025. VaR and Expected Shortfall are "
        "one-day measures."
    )


# =========================================================
# STRESS TESTING
# =========================================================

elif page == "Stress Testing":

    st.title("Geopolitical Scenario Stress Testing")

    st.caption(
        "Conditional portfolio losses under "
        "historical and hypothetical market shocks"
    )

    weights = pd.Series(
        st.session_state["active_weights"],
        dtype=float,
    )

    portfolio_value = st.session_state[
        "active_portfolio_value"
    ]

    col1, col2 = st.columns(2)

    col1.metric(
        "Active Portfolio Value",
        f"${portfolio_value:,.0f}",
    )

    col2.metric(
        "Portfolio Assets",
        len(weights),
    )

    with st.expander("View Active Portfolio Allocation"):

        st.dataframe(
            weights.mul(100).rename("Weight (%)")
        )

    # Select scenario.
    scenario_id = st.selectbox(
        "Geopolitical Scenario",
        list(app_config["scenarios"].keys()),
        format_func=lambda key:
            app_config["scenarios"][key]["name"],
    )

    scenario = app_config["scenarios"][scenario_id]

    default_shocks = pd.DataFrame({
        "Asset": list(weights.index),
        "Weight (%)": weights.values * 100,
        "Market Shock (%)": [
            scenario["shocks"][asset] * 100
            for asset in weights.index
        ],
    })

    st.subheader("Scenario Assumptions")

    edited = st.data_editor(
        default_shocks,
        hide_index=True,
        disabled=["Asset", "Weight (%)"],
        num_rows="fixed",
        key=f"scenario_editor_{scenario_id}",
        column_config={
            "Market Shock (%)":
                st.column_config.NumberColumn(
                    min_value=-100.0,
                    max_value=100.0,
                    step=1.0,
                    format="%.1f",
                    required=True,
                )
        },
    )

    if edited["Market Shock (%)"].isna().any():

        st.warning("Every asset requires a market shock.")

        st.stop()

    shocks = (
        edited.set_index("Asset")["Market Shock (%)"] / 100
    ).to_dict()

    # Construct a custom scenario configuration.
    custom_config = {
        "risk": {
            "portfolio_value": portfolio_value,
        },

        "scenarios": {
            "custom": {
                "name": scenario["name"],
                "shocks": shocks,
            }
        },
    }

    # Reuse the existing stress-testing engine.
    summary, contributions = hypothetical_stress_tests(
        weights,
        custom_config,
    )

    result = summary.iloc[0]

    st.divider()

    st.subheader("Scenario Results")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Portfolio Return",
        f"{result['Portfolio Return']:.2%}",
    )

    col2.metric(
        "Profit / Loss",
        f"${result['Profit or Loss']:,.0f}",
    )

    col3.metric(
        "Ending Portfolio Value",
        f"${result['Ending Portfolio Value']:,.0f}",
    )

    # Scenario loss attribution.
    fig = px.bar(
        contributions,
        x="Asset",
        y="Dollar Contribution",
        title="Scenario Profit and Loss Attribution",
        color_discrete_sequence=["#F87171"],
    )

    fig.update_layout(height=400)

    st.plotly_chart(fig)

    st.info(
        "Scenario shocks are adjustable hypothetical "
        "assumptions, not forecasts or estimated "
        "probabilities of geopolitical events."
    )

    # Recalculate historical stress events using active weights.
    st.subheader("Historical Event Scenarios")

    returns = load_csv(
        DATA_DIR / "simple_returns.csv",
        index_col="Date",
        parse_dates=True,
    )

    events = load_csv(
        REFERENCE_DIR / "taiwan_strait_events.csv",
        parse_dates=["candidate_us_session"],
    )

    events = events.loc[events["status"] == "pilot"]

    historical = historical_stress_tests(
        returns,
        events,
        weights,
        portfolio_value,
    )

    st.dataframe(
        percentage_table(
            historical,
            ["Portfolio Return"],
        ),
        hide_index=True,
    )

    st.caption(
        "Historical scenarios show actual three-session "
        "portfolio returns, not abnormal returns attributable "
        "exclusively to geopolitical events."
    )