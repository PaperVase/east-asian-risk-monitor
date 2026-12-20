from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]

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
        "Portfolio Risk",
        "Stress Testing",
    ],
)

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

    col3.metric("Portfolio VaR · 99%", f"{var_99:.2%}")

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

    fig.add_vline(x=0, line_dash="dash")

    fig.add_hline(y=0, line_dash="dot")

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
# PORTFOLIO RISK
# =========================================================

elif page == "Portfolio Risk":

    st.title("Portfolio Risk Analytics")

    risk = load_csv(
        DATA_DIR / "risk" / "risk_summary.csv"
    )

    summary = load_csv(
        DATA_DIR / "risk" / "portfolio_summary.csv"
    )

    contributions = load_csv(
        DATA_DIR / "risk" / "risk_contributions.csv",
        index_col=0,
    ).reset_index()

    contributions = contributions.rename(
        columns={"index": "Asset"}
    )

    selected = st.selectbox(
        "Confidence level",
        risk["Confidence Level"].tolist(),
        format_func=lambda x: f"{x:.0%}",
    )

    row = risk.loc[
        risk["Confidence Level"] == selected
    ].iloc[0]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Historical VaR",
        f"${row['VaR Dollars']:,.0f}",
    )

    col2.metric(
        "Expected Shortfall",
        f"${row['ES Dollars']:,.0f}",
    )

    col3.metric(
        "Annualized Volatility",
        f"{summary['Annualized Volatility'].iloc[0]:.2%}",
    )

    st.subheader("Capital Allocation vs. Risk Contribution")

    chart_data = percentage_table(
        contributions,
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

    st.plotly_chart(fig)

    st.caption(
        "Hypothetical $1 million portfolio. "
        "Historical one-day loss estimates."
    )


# =========================================================
# STRESS TESTING
# =========================================================

elif page == "Stress Testing":

    st.title("Geopolitical Scenario Stress Testing")

    hypothetical = load_csv(
        DATA_DIR / "stress_tests" / "hypothetical_stress.csv"
    )

    contributions = load_csv(
        DATA_DIR / "stress_tests" / "scenario_contributions.csv"
    )

    scenario = st.selectbox(
        "Select hypothetical scenario",
        hypothetical["Scenario"].tolist(),
    )

    result = hypothetical.loc[
        hypothetical["Scenario"] == scenario
    ].iloc[0]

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
        "Remaining Portfolio Value",
        f"${result['Ending Portfolio Value']:,.0f}",
    )

    selected = contributions.loc[
        contributions["Scenario"] == scenario
    ]

    fig = px.bar(
        selected,
        x="Asset",
        y="Dollar Contribution",
        color_discrete_sequence=["#F87171"],
        title="Scenario Loss Attribution",
    )

    st.plotly_chart(fig)

    st.info(
        "These are hypothetical market shocks, not "
        "empirical loss forecasts or conflict probabilities."
    )

    st.subheader("Historical Event Scenarios")

    historical = load_csv(
        DATA_DIR / "stress_tests" / "historical_stress.csv"
    )

    st.dataframe(
        percentage_table(
            historical,
            ["Portfolio Return"],
        ),
        hide_index=True,
    )