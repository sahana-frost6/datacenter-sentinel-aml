"""
Early Warning & Alert System for DataCenter Sentinel (Module 5).

Classifies server health using configurable prototype demonstration thresholds:
- Below warning_threshold (default 65.0°C): Normal
- warning_threshold to below critical_threshold (default 65.0°C to < 75.0°C): Warning
- critical_threshold and above (default >= 75.0°C): Critical

Uses both current recorded temperature and ML-predicted temperature to identify
risk, explain the observed reason, and suggest non-prescriptive preventive actions.
"""

from __future__ import annotations

import pandas as pd


RISK_ORDER = {"Critical": 2, "Warning": 1, "Normal": 0}


def classify_temperature(
    temp_c: float,
    warning_threshold: float = 65.0,
    critical_threshold: float = 75.0,
) -> str:
    """Classify a single temperature value into Normal, Warning, or Critical."""
    if temp_c >= critical_threshold:
        return "Critical"
    if temp_c >= warning_threshold:
        return "Warning"
    return "Normal"


def build_reason_and_recommendations(
    current_temp: float,
    predicted_temp: float | None,
    cpu: float,
    memory: float,
    fan_rpm: float,
    room_temp: float,
    humidity: float,
    risk_category: str,
    warning_threshold: float = 65.0,
    critical_threshold: float = 75.0,
) -> tuple[str, list[str]]:
    """
    Generate an evidence-based reason and preventive recommendations from readings.

    Never claims a hardware fault is confirmed; frames suspected factors clearly.
    """
    reasons: list[str] = []
    recommendations: list[str] = []

    if current_temp >= critical_threshold:
        reasons.append(f"Current temperature ({current_temp:.1f} °C) is at or above the {critical_threshold:.0f} °C prototype threshold")
    elif current_temp >= warning_threshold:
        reasons.append(f"Current temperature ({current_temp:.1f} °C) is in the {warning_threshold:.0f}–{critical_threshold:.0f} °C warning band")

    if predicted_temp is not None:
        if predicted_temp >= critical_threshold and current_temp < critical_threshold:
            reasons.append(f"Predicted temperature ({predicted_temp:.1f} °C) is projected to cross the {critical_threshold:.0f} °C threshold")
        elif predicted_temp >= warning_threshold and current_temp < warning_threshold:
            reasons.append(f"Predicted temperature ({predicted_temp:.1f} °C) is projected to enter the warning band")
        elif predicted_temp >= warning_threshold:
            reasons.append(f"Predicted temperature ({predicted_temp:.1f} °C) remains elevated")

    if cpu >= 75.0:
        reasons.append(f"High CPU utilization ({cpu:.1f}%)")
        recommendations.append("Review server workload and consider balancing or throttling non-critical CPU tasks.")
    if fan_rpm <= 2300 and (current_temp >= warning_threshold or (predicted_temp is not None and predicted_temp >= warning_threshold) or cpu >= 65.0):
        reasons.append(f"Relatively low fan speed ({int(round(fan_rpm))} RPM) for current thermal/CPU load")
        recommendations.append("Inspect cooling fan operation (suspected insufficient airflow or fan throttling; do not assume confirmed hardware failure without physical check).")
    if room_temp >= 25.5:
        reasons.append(f"Elevated room temperature ({room_temp:.1f} °C)")
        recommendations.append("Check the data center ambient cooling environment and CRAC/HVAC setpoint.")
    if memory >= 85.0:
        reasons.append(f"High memory utilization ({memory:.1f}%)")
        recommendations.append("Inspect memory-intensive processes that may contribute to sustained system load.")
    if humidity < 35.0 or humidity > 60.0:
        reasons.append(f"Ambient humidity ({humidity:.1f}%) outside typical 35–60% operating band")
        recommendations.append("Verify data center humidity control to maintain stable cooling efficiency.")

    if risk_category in {"Warning", "Critical"} and not any("cooling and ventilation" in r.lower() for r in recommendations):
        recommendations.insert(0, "Inspect server rack cooling, intake airflow, and ventilation pathways.")

    if not reasons:
        if risk_category == "Normal":
            reasons.append("Current and predicted temperatures are below the prototype warning threshold.")
        else:
            reasons.append("Combined thermal and environmental readings place this server in an elevated risk band.")

    if not recommendations:
        recommendations.append("Operating within prototype normal limits; continue routine automated monitoring.")

    return "; ".join(reasons) + ".", recommendations


def evaluate_server_risk(
    row: pd.Series | dict,
    predicted_temp: float,
    warning_threshold: float = 65.0,
    critical_threshold: float = 75.0,
) -> dict:
    """Evaluate combined risk using both current and predicted server temperature."""
    current_temp = float(row["Server Outlet Temperature (°C)"])
    cpu = float(row["CPU Usage (%)"])
    memory = float(row["Memory Usage (%)"])
    fan_rpm = float(row["Fan Speed (RPM)"])
    room_temp = float(row["Room Temperature (°C)"])
    humidity = float(row["Humidity (%)"])

    current_risk = classify_temperature(current_temp, warning_threshold, critical_threshold)
    predicted_risk = classify_temperature(predicted_temp, warning_threshold, critical_threshold)
    combined_risk = current_risk if RISK_ORDER[current_risk] >= RISK_ORDER[predicted_risk] else predicted_risk

    reason, recommendations = build_reason_and_recommendations(
        current_temp=current_temp,
        predicted_temp=predicted_temp,
        cpu=cpu,
        memory=memory,
        fan_rpm=fan_rpm,
        room_temp=room_temp,
        humidity=humidity,
        risk_category=combined_risk,
        warning_threshold=warning_threshold,
        critical_threshold=critical_threshold,
    )

    return {
        "Server ID": str(row["Server ID"]),
        "Current Temp (°C)": round(current_temp, 2),
        "Predicted Temp (°C)": round(float(predicted_temp), 2),
        "Current Status": current_risk,
        "Predicted Status": predicted_risk,
        "Risk Category": combined_risk,
        "CPU Usage (%)": round(cpu, 1),
        "Fan Speed (RPM)": int(round(fan_rpm)),
        "Room Temp (°C)": round(room_temp, 1),
        "Reason for Alert": reason,
        "Recommended Preventive Action": " | ".join(recommendations),
        "Recommendations List": recommendations,
    }


def build_fleet_risk_table(
    df: pd.DataFrame,
    bundle: dict,
    warning_threshold: float = 65.0,
    critical_threshold: float = 75.0,
) -> pd.DataFrame:
    """Assess current + predicted risk for the latest reading of every server."""
    latest_df = (
        df.sort_values("Timestamp")
        .groupby("Server ID", as_index=False)
        .last()
        .sort_values("Server ID")
        .reset_index(drop=True)
    )
    features_df = latest_df[bundle["feature_columns"]]
    preds = bundle["pipeline"].predict(features_df)

    assessments = [
        evaluate_server_risk(
            row=latest_df.iloc[i],
            predicted_temp=float(preds[i]),
            warning_threshold=warning_threshold,
            critical_threshold=critical_threshold,
        )
        for i in range(len(latest_df))
    ]
    result_df = pd.DataFrame(assessments)
    result_df["_sort_order"] = result_df["Risk Category"].map(RISK_ORDER)
    result_df = result_df.sort_values(["_sort_order", "Predicted Temp (°C)"], ascending=[False, False])
    return result_df.drop(columns=["_sort_order"]).reset_index(drop=True)


def build_alert_history(
    df: pd.DataFrame,
    warning_threshold: float = 65.0,
    critical_threshold: float = 75.0,
    max_rows: int = 250,
) -> pd.DataFrame:
    """Build chronological historical Warning/Critical alert log from telemetry data."""
    hist = df.copy()
    hist["Risk Category"] = hist["Server Outlet Temperature (°C)"].apply(
        lambda t: classify_temperature(float(t), warning_threshold, critical_threshold)
    )
    alerts = hist[hist["Risk Category"].isin(["Warning", "Critical"])].sort_values(
        "Timestamp", ascending=False
    )
    alerts = alerts.head(max_rows).copy()

    if alerts.empty:
        return pd.DataFrame(
            columns=[
                "Timestamp",
                "Server ID",
                "Recorded Temp (°C)",
                "Risk Category",
                "CPU Usage (%)",
                "Fan Speed (RPM)",
                "Room Temp (°C)",
                "Reason for Alert",
                "Recommended Preventive Action",
            ]
        )

    reasons = []
    actions = []
    for _, row in alerts.iterrows():
        reason, recs = build_reason_and_recommendations(
            current_temp=float(row["Server Outlet Temperature (°C)"]),
            predicted_temp=None,
            cpu=float(row["CPU Usage (%)"]),
            memory=float(row["Memory Usage (%)"]),
            fan_rpm=float(row["Fan Speed (RPM)"]),
            room_temp=float(row["Room Temperature (°C)"]),
            humidity=float(row["Humidity (%)"]),
            risk_category=str(row["Risk Category"]),
            warning_threshold=warning_threshold,
            critical_threshold=critical_threshold,
        )
        reasons.append(reason)
        actions.append(" | ".join(recs))

    return pd.DataFrame(
        {
            "Timestamp": alerts["Timestamp"].dt.strftime("%Y-%m-%d %H:%M"),
            "Server ID": alerts["Server ID"].values,
            "Recorded Temp (°C)": alerts["Server Outlet Temperature (°C)"].round(2).values,
            "Risk Category": alerts["Risk Category"].values,
            "CPU Usage (%)": alerts["CPU Usage (%)"].round(1).values,
            "Fan Speed (RPM)": alerts["Fan Speed (RPM)"].astype(int).values,
            "Room Temp (°C)": alerts["Room Temperature (°C)"].round(1).values,
            "Reason for Alert": reasons,
            "Recommended Preventive Action": actions,
        }
    )
