"""
DataCenter Sentinel
Predicting Data Center Server Temperature Using Machine Learning for Early Detection of Overheating Risks

Standalone Applied Machine Learning (AML) Streamlit Application.
"""

from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from alert_system import (
    build_alert_history,
    build_fleet_risk_table,
    classify_temperature,
)
from forecasting import (
    get_sample_server_predictions,
    interpret_prediction,
    predict_next_temperature,
    run_simulation,
    validate_forecast_inputs,
)
from generate_dataset import generate_synthetic_dataset
from train_model import train_and_evaluate


st.set_page_config(
    page_title="DataCenter Sentinel | Applied ML Thermal Forecasting",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset.csv"
MODEL_PATH = BASE_DIR / "model.pkl"

STATUS_COLORS = {
    "Normal": "#10B981",
    "Warning": "#F59E0B",
    "Critical": "#EF4444",
}

SERVER_COLORS = ["#38BDF8", "#818CF8", "#34D399", "#FBBF24", "#F472B6"]

SAMPLE_PRESETS = {
    "Normal Load": {"cpu": 35.0, "memory": 45.0, "fan": 3300, "room": 21.5, "hum": 46.0},
    "Warning Load": {"cpu": 76.0, "memory": 72.0, "fan": 2700, "room": 25.5, "hum": 50.0},
    "Critical Overheating": {"cpu": 97.0, "memory": 94.0, "fan": 1550, "room": 31.0, "hum": 60.0},
}


def inject_custom_css() -> None:
    """Apply clean dark navy & blue technology styling."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #0A1124;
            color: #F1F5F9;
        }
        section[data-testid="stSidebar"] {
            background-color: #070D1C;
            border-right: 1px solid #1E293B;
        }
        .sentinel-header {
            background: linear-gradient(135deg, #0F1D3A 0%, #132850 100%);
            border: 1px solid #1E3A5F;
            border-left: 5px solid #38BDF8;
            border-radius: 10px;
            padding: 1.05rem 1.35rem;
            margin-bottom: 1rem;
        }
        .sentinel-title {
            font-size: 1.65rem;
            font-weight: 700;
            color: #F8FAFC;
            margin: 0;
            letter-spacing: 0.2px;
        }
        .sentinel-subtitle {
            font-size: 0.94rem;
            color: #94A3B8;
            margin: 0.25rem 0 0 0;
        }
        .module-intro {
            background-color: #111C38;
            border: 1px solid #1E293B;
            border-radius: 8px;
            padding: 0.85rem 1.1rem;
            margin-bottom: 1rem;
            color: #CBD5E1;
            font-size: 0.92rem;
        }
        .badge {
            display: inline-block;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-weight: 600;
            font-size: 0.82rem;
        }
        .badge-normal { background-color: rgba(16, 185, 129, 0.16); color: #34D399; border: 1px solid #10B981; }
        .badge-warning { background-color: rgba(245, 158, 11, 0.16); color: #FBBF24; border: 1px solid #F59E0B; }
        .badge-critical { background-color: rgba(239, 68, 68, 0.16); color: #F87171; border: 1px solid #EF4444; }
        div[data-testid="stMetric"] {
            background-color: #111C38;
            border: 1px solid #1E293B;
            padding: 0.8rem 1rem;
            border-radius: 8px;
        }
        .workflow-box {
            background-color: #111C38;
            border: 1px solid #1E3A5F;
            border-radius: 8px;
            padding: 0.85rem 0.5rem;
            text-align: center;
            font-weight: 600;
            font-size: 0.85rem;
            color: #38BDF8;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def style_plotly(fig: go.Figure, title: str = "", height: int = 380) -> go.Figure:
    """Apply consistent dark-navy layout to Plotly figures."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#F1F5F9")),
        height=height,
        paper_bgcolor="#111C38",
        plot_bgcolor="#0B132B",
        font=dict(color="#CBD5E1", size=12),
        margin=dict(l=45, r=25, t=48, b=42),
        legend=dict(bgcolor="rgba(17, 28, 56, 0.75)", bordercolor="#1E293B", borderwidth=1),
        xaxis=dict(gridcolor="#1E293B", zerolinecolor="#334155"),
        yaxis=dict(gridcolor="#1E293B", zerolinecolor="#334155"),
    )
    return fig


def add_threshold_lines(fig: go.Figure, warn_t: float, crit_t: float, row: int | None = None) -> None:
    """Add prototype Warning and Critical threshold dashed lines."""
    kwargs = {"row": row, "col": 1} if row is not None else {}
    fig.add_hline(
        y=warn_t,
        line_dash="dash",
        line_color="#F59E0B",
        line_width=1.4,
        annotation_text=f"Warning ({warn_t:.0f}°C)",
        annotation_position="top left",
        annotation_font_color="#FBBF24",
        **kwargs,
    )
    fig.add_hline(
        y=crit_t,
        line_dash="dash",
        line_color="#EF4444",
        line_width=1.4,
        annotation_text=f"Critical ({crit_t:.0f}°C)",
        annotation_position="top left",
        annotation_font_color="#F87171",
        **kwargs,
    )


def status_badge_html(status: str) -> str:
    cls = f"badge-{status.lower()}"
    return f'<span class="badge {cls}">{status}</span>'


@st.cache_data
def load_dataset(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    return df.sort_values(["Timestamp", "Server ID"]).reset_index(drop=True)


@st.cache_resource
def load_model_bundle(path: Path) -> dict:
    try:
        return joblib.load(path)
    except Exception:
        # Rebuild model cleanly if pickled under a different Python/scikit-learn version
        return train_and_evaluate(str(DATASET_PATH), str(path))


def render_page_banner(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="sentinel-header">
            <p class="sentinel-title">{title}</p>
            <p class="sentinel-subtitle">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_module_intro(purpose: str, analyzed: str, meaning: str) -> None:
    st.markdown(
        f"""
        <div class="module-intro">
            <strong>Purpose:</strong> {purpose}<br/>
            <strong>What is analyzed:</strong> {analyzed}<br/>
            <strong>Why it matters:</strong> {meaning}
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# SECTION 1: OVERVIEW DASHBOARD
# ---------------------------------------------------------------------------
def render_overview_dashboard(df: pd.DataFrame, bundle: dict, warn_t: float, crit_t: float) -> None:
    render_page_banner(
        "🏠 Overview Dashboard",
        "Predicting Data Center Server Temperature Using Machine Learning for Early Detection of Overheating Risks.",
    )
    render_module_intro(
        "Provide a clear fleet-wide overview of monitored servers, thermal health, and historical temperature behavior.",
        "10,080 simulated 10-minute telemetry readings across 5 servers (SRV-01 to SRV-05).",
        "Gives administrators immediate situational awareness of fleet temperatures and emerging thermal risks.",
    )

    latest_df = (
        df.sort_values("Timestamp")
        .groupby("Server ID", as_index=False)
        .last()
    )
    latest_df["Status"] = latest_df["Server Outlet Temperature (°C)"].apply(
        lambda t: classify_temperature(float(t), warn_t, crit_t)
    )

    total_servers = int(df["Server ID"].nunique())
    normal_cnt = int((latest_df["Status"] == "Normal").sum())
    warning_cnt = int((latest_df["Status"] == "Warning").sum())
    critical_cnt = int((latest_df["Status"] == "Critical").sum())
    avg_temp = float(df["Server Outlet Temperature (°C)"].mean())
    max_temp = float(df["Server Outlet Temperature (°C)"].max())

    if critical_cnt > 0:
        overall_health = "Critical Risk"
    elif warning_cnt > 0:
        overall_health = "Elevated Warning"
    else:
        overall_health = "Healthy"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Monitored Servers", f"{total_servers}")
    c2.metric("Normal Servers", f"{normal_cnt}", help=f"Latest temp < {warn_t:.0f} °C")
    c3.metric("Warning Servers", f"{warning_cnt}", help=f"{warn_t:.0f} °C to < {crit_t:.0f} °C")
    c4.metric("Critical Servers", f"{critical_cnt}", help=f">= {crit_t:.0f} °C")

    c5, c6, c7 = st.columns(3)
    c5.metric("Average Fleet Temperature", f"{avg_temp:.2f} °C")
    c6.metric("Highest Recorded Temperature", f"{max_temp:.2f} °C")
    c7.metric("Server Health Overview", overall_health)

    fleet_risk = build_fleet_risk_table(df, bundle, warn_t, crit_t)
    flagged = fleet_risk[fleet_risk["Risk Category"].isin(["Warning", "Critical"])]
    if flagged.empty:
        st.success(
            f"**System Summary:** All {total_servers} servers are currently operating within the "
            f"Normal range (< {warn_t:.0f} °C), and none are projected by the Random Forest model "
            f"to cross warning thresholds in the next 10-minute interval."
        )
    else:
        flagged_names = ", ".join(
            f"**{r['Server ID']}** ({r['Risk Category']}: current {r['Current Temp (°C)']} °C, predicted {r['Predicted Temp (°C)']} °C)"
            for _, r in flagged.iterrows()
        )
        summary_msg = (
            f"**System Summary:** Based on the latest simulated telemetry snapshot "
            f"({latest_df['Timestamp'].max().strftime('%Y-%m-%d %H:%M')}), "
            f"{normal_cnt} server(s) are Normal, {warning_cnt} in Warning, and {critical_cnt} in Critical state. "
            f"Combined current + ML-predicted risk flags: {flagged_names}."
        )
        if critical_cnt > 0:
            st.error(summary_msg)
        else:
            st.warning(summary_msg)

    # Historical temperature visualization
    hourly_fleet = (
        df.set_index("Timestamp")
        .groupby("Server ID")["Server Outlet Temperature (°C)"]
        .resample("1h")
        .mean()
        .reset_index()
    )
    fig_hist = px.line(
        hourly_fleet,
        x="Timestamp",
        y="Server Outlet Temperature (°C)",
        color="Server ID",
        color_discrete_sequence=SERVER_COLORS,
    )
    add_threshold_lines(fig_hist, warn_t, crit_t)
    style_plotly(fig_hist, "Historical Server Temperature Trends (14-Day Hourly Average)", height=390)
    st.plotly_chart(fig_hist, width="stretch")

    col_left, col_right = st.columns(2)
    with col_left:
        comp_df = (
            df.groupby("Server ID", as_index=False)["Server Outlet Temperature (°C)"]
            .agg(Mean="mean", Max="max")
            .merge(latest_df[["Server ID", "Server Outlet Temperature (°C)"]], on="Server ID")
            .rename(columns={"Server Outlet Temperature (°C)": "Latest"})
        )
        comp_melted = comp_df.melt(
            id_vars="Server ID",
            value_vars=["Latest", "Mean", "Max"],
            var_name="Metric",
            value_name="Temperature (°C)",
        )
        fig_comp = px.bar(
            comp_melted,
            x="Server ID",
            y="Temperature (°C)",
            color="Metric",
            barmode="group",
            color_discrete_sequence=["#38BDF8", "#818CF8", "#F472B6"],
        )
        add_threshold_lines(fig_comp, warn_t, crit_t)
        style_plotly(fig_comp, "Server-Wise Temperature Comparison", height=360)
        st.plotly_chart(fig_comp, width="stretch")

    with col_right:
        dist_counts = (
            latest_df["Status"]
            .value_counts()
            .reindex(["Normal", "Warning", "Critical"], fill_value=0)
            .reset_index()
        )
        dist_counts.columns = ["Health Status", "Servers"]
        fig_dist = px.pie(
            dist_counts,
            names="Health Status",
            values="Servers",
            hole=0.52,
            color="Health Status",
            color_discrete_map=STATUS_COLORS,
        )
        style_plotly(fig_dist, "Current Server Health Distribution", height=360)
        st.plotly_chart(fig_dist, width="stretch")


# ---------------------------------------------------------------------------
# SECTION 2: SERVER MONITORING
# ---------------------------------------------------------------------------
def render_server_monitoring(df: pd.DataFrame, warn_t: float, crit_t: float) -> None:
    render_page_banner(
        "🖥️ Server Monitoring",
        "Inspect individual server utilization, cooling parameters, and recorded thermal health.",
    )
    render_module_intro(
        "Examine individual server telemetry and understand why a server is classified as Normal, Warning, or Critical.",
        "Latest snapshot and historical telemetry readings for the selected server.",
        "Connects observed server temperatures to CPU workload, memory load, fan speed, and room conditions.",
    )

    st.info(
        "**Synthetic Data Disclosure:** Telemetry shown here is read from the synthetic dataset "
        "(`dataset.csv`) generated for academic demonstration, not live physical hardware sensors."
    )

    servers = sorted(df["Server ID"].unique().tolist())
    selected_server = st.selectbox("Select Server ID", options=servers)

    srv_df = df[df["Server ID"] == selected_server].sort_values("Timestamp").reset_index(drop=True)
    latest = srv_df.iloc[-1]

    curr_temp = float(latest["Server Outlet Temperature (°C)"])
    cpu = float(latest["CPU Usage (%)"])
    mem = float(latest["Memory Usage (%)"])
    fan = int(latest["Fan Speed (RPM)"])
    room = float(latest["Room Temperature (°C)"])
    hum = float(latest["Humidity (%)"])
    inlet = float(latest["Server Inlet Temperature (°C)"])
    status = classify_temperature(curr_temp, warn_t, crit_t)

    st.markdown(
        f"**Server ID:** `{selected_server}` &nbsp;|&nbsp; **Latest Timestamp (Synthetic):** "
        f"`{latest['Timestamp'].strftime('%Y-%m-%d %H:%M')}` &nbsp;|&nbsp; **Server Health:** {status_badge_html(status)}",
        unsafe_allow_html=True,
    )
    st.write("")

    m1, m2, m3 = st.columns(3)
    m1.metric("Recorded Temperature", f"{curr_temp:.2f} °C")
    m2.metric("CPU Utilization", f"{cpu:.1f} %")
    m3.metric("Memory Utilization", f"{mem:.1f} %")

    m4, m5, m6 = st.columns(3)
    m4.metric("Fan Speed", f"{fan} RPM")
    m5.metric("Room Temperature", f"{room:.1f} °C")
    m6.metric("Humidity", f"{hum:.1f} %")

    if status == "Normal":
        st.success(
            f"**Health Classification ({status}):** Recorded outlet temperature ({curr_temp:.2f} °C) is below "
            f"the prototype warning threshold ({warn_t:.0f} °C). Inlet air is {inlet:.2f} °C, CPU utilization is {cpu:.1f}%, "
            f"and fan speed is {fan} RPM."
        )
    elif status == "Warning":
        st.warning(
            f"**Health Classification ({status}):** Recorded outlet temperature ({curr_temp:.2f} °C) is between "
            f"{warn_t:.0f} °C and {crit_t:.0f} °C. Observed readings show CPU utilization at {cpu:.1f}%, "
            f"room temperature at {room:.1f} °C, and fan speed at {fan} RPM."
        )
    else:
        st.error(
            f"**Health Classification ({status}):** Recorded outlet temperature ({curr_temp:.2f} °C) has reached or exceeded "
            f"the prototype critical threshold ({crit_t:.0f} °C). Observed readings show CPU utilization at {cpu:.1f}%, "
            f"fan speed at {fan} RPM, and room temperature at {room:.1f} °C."
        )

    window_days = st.slider("History Window (Last N Days)", min_value=1, max_value=14, value=7)
    cutoff = srv_df["Timestamp"].max() - pd.Timedelta(days=window_days)
    plot_df = srv_df[srv_df["Timestamp"] >= cutoff]

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        row_heights=[0.62, 0.38],
        subplot_titles=(
            f"{selected_server} Recorded Outlet & Inlet Temperature (°C)",
            f"{selected_server} CPU Utilization (%) & Fan Speed (RPM)",
        ),
    )
    fig.add_trace(
        go.Scatter(
            x=plot_df["Timestamp"],
            y=plot_df["Server Outlet Temperature (°C)"],
            name="Outlet Temp (°C)",
            line=dict(color="#38BDF8", width=2),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=plot_df["Timestamp"],
            y=plot_df["Server Inlet Temperature (°C)"],
            name="Inlet Temp (°C)",
            line=dict(color="#818CF8", width=1.4, dash="dot"),
        ),
        row=1,
        col=1,
    )
    add_threshold_lines(fig, warn_t, crit_t, row=1)

    fig.add_trace(
        go.Scatter(
            x=plot_df["Timestamp"],
            y=plot_df["CPU Usage (%)"],
            name="CPU Usage (%)",
            line=dict(color="#FBBF24", width=1.6),
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=plot_df["Timestamp"],
            y=plot_df["Fan Speed (RPM)"] / 60.0,
            name="Fan Speed (RPM / 60 scaled)",
            line=dict(color="#34D399", width=1.4),
        ),
        row=2,
        col=1,
    )
    style_plotly(fig, f"Telemetry History — {selected_server}", height=530)
    st.plotly_chart(fig, width="stretch")


# ---------------------------------------------------------------------------
# SECTION 3: MACHINE LEARNING PREDICTION
# ---------------------------------------------------------------------------
def render_ml_prediction(df: pd.DataFrame, bundle: dict, warn_t: float, crit_t: float) -> None:
    render_page_banner(
        "🤖 Machine Learning Prediction (Random Forest Regression)",
        "Predict next-interval server temperature using historical operating features and evaluate model accuracy.",
    )
    render_module_intro(
        "Use supervised Random Forest Regression to predict a server's next 10-minute outlet temperature.",
        "6 leak-free input features split 80:20 chronologically per server (8,060 training / 2,015 test records).",
        "Provides advance warning of temperature rises before overheating thresholds are breached.",
    )

    metrics = bundle["metrics"]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("MAE (Test Set)", f"{metrics['MAE']:.4f} °C")
    k2.metric("MSE (Test Set)", f"{metrics['MSE']:.4f}")
    k3.metric("RMSE (Test Set)", f"{metrics['RMSE']:.4f} °C")
    k4.metric("R² Score (Test Set)", f"{metrics['R2']:.4f}")

    with st.expander("Input Feature Selection & How Random Forest Prediction Works", expanded=True):
        st.markdown(
            f"""
            - **Selected Input Features (observable at prediction time $t$):** `Server ID`, `CPU Usage (%)`, `Memory Usage (%)`, `Fan Speed (RPM)`, `Room Temperature (°C)`, and `Humidity (%)`.
            - **Target Variable:** `Next Server Temperature (°C)` — each server's `Server Outlet Temperature (°C)` shifted forward by 1 interval (10 minutes ahead). Future temperatures are **never** used as input features.
            - **Leakage & Redundancy Prevention:** `Timestamp` is excluded after chronological ordering, and `Server Inlet Temperature (°C)` is dropped due to high multicollinearity with `Room Temperature (°C)` ($r = {metrics.get('inlet_room_corr', 0.951):.3f}$).
            - **Algorithm & Validation:** `RandomForestRegressor` (`200` decision trees) trained on the first 80% chronological split (`{metrics['train_samples']}` rows) and evaluated on the final 20% (`{metrics['test_samples']}` rows). Feature importance reflects statistical association in synthetic data, not confirmed physical causality.
            """
        )

    col_left, col_right = st.columns(2)
    with col_left:
        actual = np.array(bundle["test_results"]["actual"])
        predicted = np.array(bundle["test_results"]["predicted"])
        min_v = float(min(actual.min(), predicted.min()))
        max_v = float(max(actual.max(), predicted.max()))

        fig_avp = go.Figure()
        fig_avp.add_trace(
            go.Scatter(
                x=actual,
                y=predicted,
                mode="markers",
                name="Test Observations",
                marker=dict(color="#38BDF8", size=6, opacity=0.65),
            )
        )
        fig_avp.add_trace(
            go.Scatter(
                x=[min_v, max_v],
                y=[min_v, max_v],
                mode="lines",
                name="Ideal Fit (y = x)",
                line=dict(color="#EF4444", dash="dash", width=2),
            )
        )
        style_plotly(fig_avp, f"Actual vs Predicted Temperature (Test R² = {metrics['R2']:.4f})", height=390)
        fig_avp.update_xaxes(title_text="Actual Next-Interval Temp (°C)")
        fig_avp.update_yaxes(title_text="Predicted Next-Interval Temp (°C)")
        st.plotly_chart(fig_avp, width="stretch")

    with col_right:
        imp_df = pd.DataFrame(bundle["feature_importances"]).sort_values("Importance", ascending=True)
        fig_imp = px.bar(
            imp_df,
            x="Importance",
            y="Feature",
            orientation="h",
            color="Importance",
            color_continuous_scale="Blues",
        )
        style_plotly(fig_imp, "Random Forest Feature Importance", height=390)
        fig_imp.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig_imp, width="stretch")

    st.subheader("Predict Next-Interval Server Temperature")
    selected_server = st.selectbox("Select Server ID", options=bundle["server_ids"], key="ml_srv")
    latest_row = df[df["Server ID"] == selected_server].sort_values("Timestamp").iloc[-1]
    latest_temp = float(latest_row["Server Outlet Temperature (°C)"])

    if "ml_active_srv" not in st.session_state or st.session_state["ml_active_srv"] != selected_server:
        st.session_state["ml_active_srv"] = selected_server
        st.session_state["ml_cpu"] = float(latest_row["CPU Usage (%)"])
        st.session_state["ml_mem"] = float(latest_row["Memory Usage (%)"])
        st.session_state["ml_fan"] = int(latest_row["Fan Speed (RPM)"])
        st.session_state["ml_room"] = float(latest_row["Room Temperature (°C)"])
        st.session_state["ml_hum"] = float(latest_row["Humidity (%)"])

    b_cols = st.columns(4)
    if b_cols[0].button("Latest Server Reading", width="stretch"):
        st.session_state["ml_cpu"] = float(latest_row["CPU Usage (%)"])
        st.session_state["ml_mem"] = float(latest_row["Memory Usage (%)"])
        st.session_state["ml_fan"] = int(latest_row["Fan Speed (RPM)"])
        st.session_state["ml_room"] = float(latest_row["Room Temperature (°C)"])
        st.session_state["ml_hum"] = float(latest_row["Humidity (%)"])
    for idx, (label, vals) in enumerate(SAMPLE_PRESETS.items(), start=1):
        if b_cols[idx].button(f"Sample: {label}", width="stretch"):
            st.session_state["ml_cpu"] = vals["cpu"]
            st.session_state["ml_mem"] = vals["memory"]
            st.session_state["ml_fan"] = vals["fan"]
            st.session_state["ml_room"] = vals["room"]
            st.session_state["ml_hum"] = vals["hum"]

    with st.form("ml_predict_form"):
        f1, f2, f3, f4, f5 = st.columns(5)
        cpu = f1.number_input("CPU Usage (%)", 0.0, 100.0, step=1.0, key="ml_cpu")
        mem = f2.number_input("Memory Usage (%)", 0.0, 100.0, step=1.0, key="ml_mem")
        fan = f3.number_input("Fan Speed (RPM)", 500, 8000, step=100, key="ml_fan")
        room = f4.number_input("Room Temp (°C)", 10.0, 45.0, step=0.5, key="ml_room")
        hum = f5.number_input("Humidity (%)", 10.0, 95.0, step=1.0, key="ml_hum")
        submitted = st.form_submit_button("Predict Next-Interval Temperature", type="primary")

    if submitted:
        errors = validate_forecast_inputs(selected_server, cpu, mem, fan, room, hum)
        if errors:
            for err in errors:
                st.error(err)
        else:
            pred_temp = predict_next_temperature(bundle, selected_server, cpu, mem, fan, room, hum)
            pred_status = classify_temperature(pred_temp, warn_t, crit_t)
            interp = interpret_prediction(selected_server, latest_temp, pred_temp, cpu, mem, fan, room, hum)

            r1, r2 = st.columns([1, 2])
            r1.metric(
                f"Predicted Next Temp ({selected_server})",
                f"{pred_temp:.2f} °C",
                delta=f"{pred_temp - latest_temp:+.2f} °C vs latest ({latest_temp:.1f}°C)",
                delta_color="inverse",
            )
            with r2:
                st.markdown(f"**Predicted Risk Category:** {status_badge_html(pred_status)}", unsafe_allow_html=True)
                st.info(interp)

    st.subheader("Sample Held-Out Test Predictions Across Individual Servers")
    st.dataframe(get_sample_server_predictions(bundle, n_per_server=2), width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# SECTION 4: EARLY WARNING SYSTEM
# ---------------------------------------------------------------------------
def render_early_warning_system(df: pd.DataFrame, bundle: dict, warn_t: float, crit_t: float) -> None:
    render_page_banner(
        "🚨 Early Warning System",
        "Combine current recorded temperature with Random Forest predictions to detect overheating risks early.",
    )
    render_module_intro(
        "Flag servers with elevated current or predicted temperatures and provide grounded preventive recommendations.",
        "Latest telemetry readings and next-interval Random Forest predictions for all 5 servers.",
        "Allows operators to respond before temperatures escalate into critical thermal stress.",
    )

    st.warning(
        f"**Prototype Threshold Notice:** Classification uses configurable demonstration thresholds "
        f"(Normal < {warn_t:.0f} °C, Warning {warn_t:.0f} to < {crit_t:.0f} °C, Critical ≥ {crit_t:.0f} °C). "
        "These are prototype limits, not universal hardware safety specifications."
    )

    fleet_risk = build_fleet_risk_table(df, bundle, warn_t, crit_t)

    risk_filter = st.multiselect(
        "Filter Servers by Risk Category",
        options=["Critical", "Warning", "Normal"],
        default=["Critical", "Warning", "Normal"],
    )
    filtered_fleet = fleet_risk[fleet_risk["Risk Category"].isin(risk_filter)]

    if filtered_fleet.empty:
        st.info("No servers match the selected risk category filter.")
    else:
        display_cols = [
            "Server ID",
            "Current Temp (°C)",
            "Predicted Temp (°C)",
            "Risk Category",
            "CPU Usage (%)",
            "Fan Speed (RPM)",
            "Room Temp (°C)",
            "Reason for Alert",
            "Recommended Preventive Action",
        ]
        st.dataframe(filtered_fleet[display_cols], width="stretch", hide_index=True)

        flagged = filtered_fleet[filtered_fleet["Risk Category"].isin(["Critical", "Warning"])]
        if not flagged.empty:
            st.subheader("Alert Explanations & Preventive Recommendations")
            for _, row in flagged.iterrows():
                msg = (
                    f"**{row['Server ID']}** — Current: `{row['Current Temp (°C)']} °C` | "
                    f"Predicted Next: `{row['Predicted Temp (°C)']} °C` | "
                    f"Risk: **{row['Risk Category']}**\n\n"
                    f"- **Why Alert Was Generated:** {row['Reason for Alert']}\n"
                    f"- **Suggested Preventive Actions:** {row['Recommended Preventive Action']}"
                )
                if row["Risk Category"] == "Critical":
                    st.error(msg)
                else:
                    st.warning(msg)

    st.subheader("Historical Alert Log (Simulated Dataset)")
    h1, h2 = st.columns(2)
    hist_risk = h1.multiselect("Filter History by Risk", ["Critical", "Warning"], default=["Critical", "Warning"])
    hist_srv = h2.multiselect("Filter History by Server", bundle["server_ids"], default=bundle["server_ids"])

    alert_hist = build_alert_history(df, warn_t, crit_t, max_rows=300)
    if not alert_hist.empty:
        alert_hist = alert_hist[
            alert_hist["Risk Category"].isin(hist_risk)
            & alert_hist["Server ID"].isin(hist_srv)
        ]
    if alert_hist.empty:
        st.info("No historical alerts match the selected filters.")
    else:
        st.dataframe(alert_hist, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# SECTION 5: INTERACTIVE SIMULATION
# ---------------------------------------------------------------------------
def render_interactive_simulation(df: pd.DataFrame, bundle: dict, warn_t: float, crit_t: float) -> None:
    render_page_banner(
        "🧪 Interactive Simulation Lab",
        "Test how changes in workload, fan cooling, and room environment affect predicted server temperature.",
    )
    render_module_intro(
        "Perform What-If experiments by adjusting operating parameters and passing them live into model.pkl.",
        "Simulated user-controlled inputs (CPU, Memory, Fan Speed, Room Temp, Humidity) compared against original telemetry.",
        "Demonstrates how the trained Random Forest model responds dynamically to cooling or workload interventions.",
    )

    st.info(
        "**Simulated Scenario Notice:** Values adjusted below represent hypothetical test inputs, "
        "not actual hardware measurements. Predictions are computed live by the trained Random Forest model."
    )

    selected_server = st.selectbox("Select Server for Simulation", options=bundle["server_ids"], key="sim_srv")
    baseline_row = df[df["Server ID"] == selected_server].sort_values("Timestamp").iloc[-1]

    def reset_sliders_to_baseline() -> None:
        st.session_state["sim_cpu"] = float(baseline_row["CPU Usage (%)"])
        st.session_state["sim_mem"] = float(baseline_row["Memory Usage (%)"])
        st.session_state["sim_fan"] = int(baseline_row["Fan Speed (RPM)"])
        st.session_state["sim_room"] = float(baseline_row["Room Temperature (°C)"])
        st.session_state["sim_hum"] = float(baseline_row["Humidity (%)"])

    if "sim_active_server" not in st.session_state or st.session_state["sim_active_server"] != selected_server:
        st.session_state["sim_active_server"] = selected_server
        reset_sliders_to_baseline()

    col_reset, _ = st.columns([1, 3])
    if col_reset.button("↺ Reset to Original Values", width="stretch"):
        reset_sliders_to_baseline()

    c1, c2, c3 = st.columns(3)
    sim_cpu = c1.slider("Simulated CPU Utilization (%)", 10.0, 98.0, step=1.0, key="sim_cpu")
    sim_mem = c2.slider("Simulated Memory Utilization (%)", 20.0, 96.0, step=1.0, key="sim_mem")
    sim_fan = c3.slider("Simulated Fan Speed (RPM)", 1500, 5800, step=50, key="sim_fan")

    c4, c5 = st.columns(2)
    sim_room = c4.slider("Simulated Room Temperature (°C)", 18.0, 32.0, step=0.5, key="sim_room")
    sim_hum = c5.slider("Simulated Humidity (%)", 30.0, 72.0, step=1.0, key="sim_hum")

    errors = validate_forecast_inputs(selected_server, sim_cpu, sim_mem, sim_fan, sim_room, sim_hum)
    if errors:
        for err in errors:
            st.error(err)
        return

    sim_res = run_simulation(
        bundle=bundle,
        server_id=selected_server,
        baseline_row=baseline_row,
        sim_cpu=sim_cpu,
        sim_memory=sim_mem,
        sim_fan=sim_fan,
        sim_room_temp=sim_room,
        sim_humidity=sim_hum,
        warning_threshold=warn_t,
        critical_threshold=crit_t,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Original ML Prediction", f"{sim_res['original_pred_temp']:.2f} °C")
    m2.metric(
        "Simulated ML Prediction",
        f"{sim_res['simulated_pred_temp']:.2f} °C",
        delta=f"{sim_res['temp_delta']:+.2f} °C vs original",
        delta_color="inverse",
    )
    m3.metric("Original Risk", sim_res["original_risk"])
    m4.metric("Simulated Risk", sim_res["simulated_risk"])

    st.subheader("Original vs Simulated Conditions")
    st.dataframe(sim_res["comparison_table"], width="stretch", hide_index=True)

    fig_sim = go.Figure(
        data=[
            go.Bar(
                x=["Original Latest Actual", "Original ML Prediction", "Simulated ML Prediction"],
                y=[
                    sim_res["original_actual_temp"],
                    sim_res["original_pred_temp"],
                    sim_res["simulated_pred_temp"],
                ],
                marker_color=[
                    "#64748B",
                    STATUS_COLORS[sim_res["original_risk"]],
                    STATUS_COLORS[sim_res["simulated_risk"]],
                ],
                text=[
                    f"{sim_res['original_actual_temp']:.2f} °C",
                    f"{sim_res['original_pred_temp']:.2f} °C",
                    f"{sim_res['simulated_pred_temp']:.2f} °C",
                ],
                textposition="outside",
            )
        ]
    )
    add_threshold_lines(fig_sim, warn_t, crit_t)
    style_plotly(fig_sim, f"Simulated Thermal Impact — {selected_server}", height=360)
    fig_sim.update_yaxes(title_text="Temperature (°C)", range=[40, 92])
    st.plotly_chart(fig_sim, width="stretch")

    recs_md = "\n".join(f"- {r}" for r in sim_res["recommendations"])
    alert_text = f"**Simulated Risk ({sim_res['simulated_risk']}):** {sim_res['reason']}\n\n**Preventive Recommendations:**\n{recs_md}"
    if sim_res["simulated_risk"] == "Critical":
        st.error(alert_text)
    elif sim_res["simulated_risk"] == "Warning":
        st.warning(alert_text)
    else:
        st.success(alert_text)


# ---------------------------------------------------------------------------
# SECTION 6: ABOUT THE PROJECT
# ---------------------------------------------------------------------------
def render_about_project() -> None:
    render_page_banner(
        "📘 About the Project",
        "Applied Machine Learning methodology, workflow, synthetic dataset details, limitations, and future scope.",
    )

    st.subheader("System Workflow")
    w_cols = st.columns(7)
    steps = [
        "1. Server Data",
        "2. Data Preprocessing",
        "3. Feature Selection",
        "4. Random Forest Regression",
        "5. Temperature Prediction",
        "6. Risk Classification",
        "7. Preventive Recommendations",
    ]
    for col, label in zip(w_cols, steps):
        col.markdown(f'<div class="workflow-box">{label}</div>', unsafe_allow_html=True)

    st.write("")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            ### Problem Statement & Objectives
            - **Problem Statement:** Data center servers operate continuously and generate substantial heat under workload or cooling stress. Reactive monitoring of current temperature alone may not give administrators enough lead time to prevent thermal throttling or reliability degradation.
            - **Objectives:**
              - Monitor server operating and ambient conditions.
              - Analyze historical server telemetry data.
              - Predict next-interval server temperatures using supervised Machine Learning.
              - Identify elevated overheating risks early and suggest preventive actions.
            - **Proposed Solution:** **DataCenter Sentinel** processes historical telemetry, trains a Random Forest Regressor (`model.pkl`), forecasts next 10-minute server temperatures, and classifies risk levels with actionable guidance.

            ### Dataset Information
            - **Type:** **Synthetic** telemetry dataset (`dataset.csv`) generated via `generate_dataset.py` (disclosed as simulated data; not live hardware readings).
            - **Size:** 14 days at consistent 10-minute intervals across 5 servers (`SRV-01`–`SRV-05`) = **10,080 records**.
            - **Attributes:** `Timestamp`, `Server ID`, `CPU Usage (%)`, `Memory Usage (%)`, `Server Inlet Temperature (°C)`, `Server Outlet Temperature (°C)`, `Fan Speed (RPM)`, `Room Temperature (°C)`, `Humidity (%)`.
            """
        )
    with c2:
        st.markdown(
            """
            ### Applied ML Methodology & Technologies
            - **Technologies Used:** Python, Pandas, NumPy, Scikit-learn, Plotly, Matplotlib/Seaborn, Streamlit, Joblib.
            - **Leak-Free Target Construction:** Readings are sorted chronologically per server; `Next Server Temperature (°C)` is created by shifting `Server Outlet Temperature (°C)` forward by 1 interval (`shift(-1)`). Future temperatures are never used as inputs.
            - **Feature Selection & Preprocessing:** `Timestamp` is excluded after ordering; `Server Inlet Temperature (°C)` is dropped due to high correlation with `Room Temperature (°C)` ($r = 0.951$). `ColumnTransformer` imputes missing values and one-hot encodes `Server ID`.
            - **Validation & Model:** Chronological 80:20 split per server (`8,060` train / `2,015` test) feeding `RandomForestRegressor(n_estimators=200, max_depth=14)`.

            ### Limitations & Future Scope
            - **Limitations:** Trained on synthetic data rather than physical server sensors; tree ensembles cannot extrapolate above historical peak training temperatures; prototype thresholds (`65 °C` / `75 °C`) are illustrative.
            - **Future Scope:** Live IPMI/SNMP/BMC sensor integration, real-time streaming alerts, multi-month production datasets, and integration with Data Center Infrastructure Management (DCIM) tools.
            """
        )


# ---------------------------------------------------------------------------
# MAIN APP ROUTER
# ---------------------------------------------------------------------------
def main() -> None:
    inject_custom_css()

    if not DATASET_PATH.exists():
        with st.spinner("Generating synthetic telemetry dataset (first-time cloud setup)..."):
            generate_synthetic_dataset(output_path=str(DATASET_PATH))
    if not MODEL_PATH.exists():
        with st.spinner("Training Random Forest model (first-time cloud setup)..."):
            train_and_evaluate(str(DATASET_PATH), str(MODEL_PATH))

    df = load_dataset(DATASET_PATH)
    bundle = load_model_bundle(MODEL_PATH)

    with st.sidebar:
        st.markdown("## 🛡️ DataCenter Sentinel")
        st.caption("Applied Machine Learning Edition")
        st.divider()

        page = st.radio(
            "Navigation",
            options=[
                "🏠 Overview Dashboard",
                "🖥️ Server Monitoring",
                "🤖 Machine Learning Prediction",
                "🚨 Early Warning System",
                "🧪 Interactive Simulation",
                "📘 About the Project",
            ],
        )

        st.divider()
        st.markdown("### ⚙️ Prototype Alert Thresholds")
        warn_t = st.number_input("Warning Threshold (°C)", min_value=45.0, max_value=85.0, value=65.0, step=1.0)
        crit_t = st.number_input("Critical Threshold (°C)", min_value=55.0, max_value=95.0, value=75.0, step=1.0)
        if crit_t <= warn_t:
            st.error("Critical threshold must exceed Warning threshold. Using defaults (65°C / 75°C).")
            warn_t, crit_t = 65.0, 75.0
        st.caption("Prototype demonstration limits, not universal hardware safety limits.")

        st.divider()
        st.info("**Synthetic Data Notice:** Dataset (`dataset.csv`) is simulated for academic demonstration.")

    if page == "🏠 Overview Dashboard":
        render_overview_dashboard(df, bundle, warn_t, crit_t)
    elif page == "🖥️ Server Monitoring":
        render_server_monitoring(df, warn_t, crit_t)
    elif page == "🤖 Machine Learning Prediction":
        render_ml_prediction(df, bundle, warn_t, crit_t)
    elif page == "🚨 Early Warning System":
        render_early_warning_system(df, bundle, warn_t, crit_t)
    elif page == "🧪 Interactive Simulation":
        render_interactive_simulation(df, bundle, warn_t, crit_t)
    else:
        render_about_project()


if __name__ == "__main__":
    main()
