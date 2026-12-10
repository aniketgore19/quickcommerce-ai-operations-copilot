
import streamlit as st
import pandas as pd
from pathlib import Path

# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="QuickCommerce AI Copilot",
    page_icon="⚡",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"


# =========================================================
# 2. DATA LOADING FUNCTIONS
# =========================================================

@st.cache_data
def load_report(filename):

    path = DATA_DIR / filename

    if not path.exists():
        return None

    return pd.read_csv(path)


def show_report(filename, title=None):

    df = load_report(filename)

    if df is None:
        st.warning(f"Report not found: {filename}")
        return None

    if title:
        st.subheader(title)

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    return df


def show_metric_row(metrics):

    columns = st.columns(len(metrics))

    for column, (label, value) in zip(columns, metrics):
        column.metric(label, value)


# =========================================================
# 3. SIDEBAR NAVIGATION
# =========================================================

st.sidebar.title("⚡ QuickCommerce Copilot")

st.sidebar.caption(
    "Dark Store Operations Intelligence"
)

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Executive Dashboard",
        "AI Operations Assistant",
        "Bottleneck Analysis",
        "Picker & SKU Intelligence",
        "Improvement Simulator"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("**Powered by Gemini AI**")

st.sidebar.caption(
    "Operational Intelligence | C2P Optimisation"
)


# =========================================================
# 4. EXECUTIVE DASHBOARD
# =========================================================

if page == "Executive Dashboard":

    st.title("Executive Performance Dashboard")

    st.caption(
        "QuickCommerce AI Operations Copilot | "
        "Operational Performance Overview"
    )

    performance = load_report(
        "impact_simulation_summary.csv"
    )

    if performance is None:
        st.error("Impact simulation report not found.")
        st.stop()

    baseline_rows = performance[
        performance["scenario"] == "Baseline"
    ]

    combined_rows = performance[
        performance["scenario"] == "Combined Improvement"
    ]

    if baseline_rows.empty or combined_rows.empty:
        st.error("Required improvement scenarios are missing.")
        st.stop()

    baseline = baseline_rows.iloc[0]
    combined = combined_rows.iloc[0]

    # KPI CARDS

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Completed Orders",
        "14,566"
    )

    col2.metric(
        "Baseline C2P",
        f"{baseline['avg_c2p']:.2f} min"
    )

    col3.metric(
        "Projected C2P",
        f"{combined['avg_c2p']:.2f} min"
    )

    col4.metric(
        "Projected Reduction",
        f"{combined['reduction_percentage']:.2f}%"
    )

    st.divider()

    # SCENARIO COMPARISON

    st.subheader("Improvement Scenario Comparison")

    scenario_chart = performance[
        ["scenario", "avg_c2p"]
    ].copy()

    st.bar_chart(
        scenario_chart.set_index("scenario"),
        y="avg_c2p",
        x_label="Improvement Scenario",
        y_label="Average C2P (Minutes)"
    )

    st.divider()

    # PROCESS BOTTLENECKS

    st.subheader("C2P Process Bottleneck Analysis")

    bottlenecks = load_report(
        "component_bottlenecks.csv"
    )

    if bottlenecks is not None:

        bottlenecks = bottlenecks.rename(
            columns={
                "Unnamed: 0": "component"
            }
        )

        if {
            "component",
            "average_minutes"
        }.issubset(bottlenecks.columns):

            bottlenecks = bottlenecks.sort_values(
                "average_minutes",
                ascending=False
            )

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("**Average Time by Process Stage**")

                st.bar_chart(
                    bottlenecks.set_index("component")[
                        "average_minutes"
                    ]
                )

            with col2:
                st.markdown("**Contribution to Total C2P (%)**")

                if "share_of_c2p" in bottlenecks.columns:
                    st.bar_chart(
                        bottlenecks.set_index("component")[
                            "share_of_c2p"
                        ]
                    )

    st.info(
        "This project uses synthetic operational data. "
        "Improvement figures are scenario-based projections, "
        "not measured real-world outcomes."
    )


# =========================================================
# 5. AI OPERATIONS ASSISTANT
# =========================================================

elif page == "AI Operations Assistant":

    st.title("🤖 AI Operations Assistant")

    st.caption(
        "Ask operational questions in natural language. "
        "Gemini uses your Python analytics tools to retrieve results."
    )

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # DISPLAY CHAT HISTORY

    for message in st.session_state.chat_history:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # SUGGESTED QUESTIONS

    st.markdown("### Suggested Questions")

    suggestions = [
        "What is the biggest C2P bottleneck?",
        "Which PODs need operational attention?",
        "Which pickers should be investigated?",
        "What are our top-selling SKUs?"
    ]

    selected_question = st.selectbox(
        "Choose a sample question",
        ["Select a question"] + suggestions
    )

    user_question = st.chat_input(
        "Ask your operational question..."
    )

    if user_question is None and selected_question != "Select a question":
        if st.button("Ask Gemini"):
            user_question = selected_question

    if user_question:

        st.session_state.chat_history.append(
            {
                "role": "user",
                "content": user_question
            }
        )

        with st.chat_message("user"):
            st.markdown(user_question)

        with st.chat_message("assistant"):

            with st.spinner(
                "Analysing operational data..."
            ):

                try:

                    from agent.assistant import ask_copilot

                    answer = ask_copilot(user_question)

                    st.markdown(answer)

                    st.session_state.chat_history.append(
                        {
                            "role": "assistant",
                            "content": answer
                        }
                    )

                except Exception as e:

                    st.error(
                        f"Unable to generate response: {str(e)}"
                    )

    if st.button("Clear Conversation"):

        st.session_state.chat_history = []
        st.rerun()


# =========================================================
# 6. BOTTLENECK ANALYSIS
# =========================================================

elif page == "Bottleneck Analysis":

    st.title("C2P Bottleneck Analysis")

    st.caption(
        "Identify process stages, PODs and hours "
        "contributing to high C2P time."
    )

    # COMPONENT ANALYSIS

    components = load_report(
        "component_bottlenecks.csv"
    )

    if components is not None:

        components = components.rename(
            columns={
                "Unnamed: 0": "component"
            }
        )

        if "average_minutes" in components.columns:

            st.subheader("Process Component Analysis")

            components = components.sort_values(
                "average_minutes",
                ascending=False
            )

            st.bar_chart(
                components.set_index("component")[
                    "average_minutes"
                ]
            )

            st.dataframe(
                components,
                use_container_width=True,
                hide_index=True
            )

    st.divider()

    # POD ANALYSIS

    st.subheader("POD-Level Bottleneck Analysis")

    pod_data = load_report("pod_bottlenecks.csv")

    if pod_data is not None:

        pod_column = next(
            (
                col for col in ["pod_id", "pod", "Unnamed: 0"]
                if col in pod_data.columns
            ),
            None
        )

        if pod_column and "avg_c2p" in pod_data.columns:

            pod_data = pod_data.sort_values(
                "avg_c2p",
                ascending=False
            )

            st.bar_chart(
                pod_data.set_index(pod_column)["avg_c2p"]
            )

        st.dataframe(
            pod_data,
            use_container_width=True,
            hide_index=True
        )

    st.divider()

    # HOURLY ANALYSIS

    st.subheader("Hourly Bottleneck Analysis")

    hourly_data = load_report("hourly_bottlenecks.csv")

    if hourly_data is not None:

        hour_column = next(
            (
                col for col in ["hour", "order_hour", "Unnamed: 0"]
                if col in hourly_data.columns
            ),
            None
        )

        if hour_column and "avg_c2p" in hourly_data.columns:

            hourly_data = hourly_data.sort_values(
                "avg_c2p",
                ascending=False
            )

            st.bar_chart(
                hourly_data.set_index(hour_column)["avg_c2p"]
            )

        st.dataframe(
            hourly_data,
            use_container_width=True,
            hide_index=True
        )


# =========================================================
# 7. PICKER AND SKU INTELLIGENCE
# =========================================================

elif page == "Picker & SKU Intelligence":

    st.title("Picker & SKU Intelligence")

    st.caption(
        "Complexity-adjusted picker analysis "
        "and demand-based SKU optimisation."
    )

    # PICKER ANALYSIS

    st.subheader("Picker Productivity Analysis")

    picker_data = load_report(
        "picker_performance_analysis.csv"
    )

    if picker_data is not None:

        if "complexity_adjusted_status" in picker_data.columns:

            flagged = picker_data[
                picker_data["complexity_adjusted_status"]
                == "Needs Investigation"
            ]

            col1, col2 = st.columns(2)

            col1.metric(
                "Pickers Analysed",
                len(picker_data)
            )

            col2.metric(
                "Pickers Flagged for Investigation",
                len(flagged)
            )

        if "avg_picking_residual" in picker_data.columns:

            picker_data = picker_data.sort_values(
                "avg_picking_residual",
                ascending=False
            )

        st.dataframe(
            picker_data,
            use_container_width=True,
            hide_index=True
        )

    st.divider()

    # SKU ANALYSIS

    st.subheader("SKU Demand Intelligence")

    sku_data = load_report("sku_analysis.csv")

    if sku_data is not None:

        if "daily_avg_sales" in sku_data.columns:

            top_skus = sku_data.sort_values(
                "daily_avg_sales",
                ascending=False
            ).head(10)

            st.markdown("**Top 10 SKUs by Daily Average Sales**")

            st.bar_chart(
                top_skus.set_index("sku_id")[
                    "daily_avg_sales"
                ]
            )

        st.dataframe(
            sku_data.head(20),
            use_container_width=True,
            hide_index=True
        )

    st.divider()

    # SLOTTING RECOMMENDATIONS

    st.subheader("SKU Slotting Recommendations")

    slotting_data = load_report(
        "slotting_recommendations.csv"
    )

    if slotting_data is not None:

        st.dataframe(
            slotting_data.head(30),
            use_container_width=True,
            hide_index=True
        )


# =========================================================
# 8. IMPROVEMENT SIMULATOR
# =========================================================

elif page == "Improvement Simulator":

    st.title("Operational Improvement Simulator")

    st.caption(
        "Compare baseline performance with "
        "individual and combined improvement scenarios."
    )

    simulation = load_report(
        "impact_simulation_summary.csv"
    )

    if simulation is not None:

        st.subheader("Scenario Comparison")

        st.dataframe(
            simulation,
            use_container_width=True,
            hide_index=True
        )

        if "avg_c2p" in simulation.columns:

            st.markdown("**Average C2P by Scenario**")

            st.bar_chart(
                simulation.set_index("scenario")[
                    "avg_c2p"
                ]
            )

        st.divider()

        baseline_rows = simulation[
            simulation["scenario"] == "Baseline"
        ]

        combined_rows = simulation[
            simulation["scenario"] == "Combined Improvement"
        ]

        if not baseline_rows.empty and not combined_rows.empty:

            baseline = baseline_rows.iloc[0]
            combined = combined_rows.iloc[0]

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Baseline C2P",
                f"{baseline['avg_c2p']:.2f} min"
            )

            col2.metric(
                "Projected C2P",
                f"{combined['avg_c2p']:.2f} min"
            )

            col3.metric(
                "Projected Reduction",
                f"{combined['reduction_percentage']:.2f}%"
            )

    st.info(
        "All improvement values are simulated projections "
        "based on the synthetic project dataset."
    )


# =========================================================
# 9. FOOTER
# =========================================================

st.sidebar.divider()

st.sidebar.caption(
    "QuickCommerce AI Copilot | Portfolio Prototype"
)

st.sidebar.caption(
    "Synthetic dataset | Gemini-powered analytics"
)
