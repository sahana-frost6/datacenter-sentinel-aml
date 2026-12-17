"""
Applied Machine Learning Forecasting & Simulation Helper for DataCenter Sentinel.

Provides input validation, next-interval temperature prediction via the saved
Random Forest pipeline (`model.pkl`), non-causal prediction interpretation,
and interactive What-If simulation comparisons.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from alert_system import (
    RISK_ORDER,
    build_reason_and_recommendations,
    classify_temperature,
)


def validate_forecast_inputs(
    server_id: str | None,
    cpu: float | None,
    memory: float | None,
    fan: float | None,
    room_temp: float | None,
    humidity: float | None,
) -> list[str]:
    """Validate prediction/simulation inputs and return clear error messages."""
    errors: list[str] = []

    if not server_id or not str(server_id).strip():
        errors.append("Please select a valid Server ID.")

    checks = [
        ("CPU Usage (%)", cpu, 0.0, 100.0),
        ("Memory Usage (%)", memory, 0.0, 100.0),
        ("Fan Speed (RPM)", fan, 500.0, 8000.0),
        ("Room Temperature (°C)", room_temp, 10.0, 45.0),
        ("Humidity (%)", humidity, 10.0, 95.0),
    ]

    for label, value, low, high in checks:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            errors.append(f"{label} is missing. Please enter a numeric value.")
        elif not (low <= float(value) <= high):
            errors.append(f"{label} must be between {low} and {high}.")

    return errors


def predict_next_temperature(
    bundle: dict,
    server_id: str,
    cpu: float,
    memory: float,
    fan: float,
    room_temp: float,
    humidity: float,
) -> float:
    """Predict the next 10-minute server outlet temperature using the saved RF model."""
    input_df = pd.DataFrame(
        [
            {
                "Server ID": server_id,
                "CPU Usage (%)": float(cpu),
                "Memory Usage (%)": float(memory),
                "Fan Speed (RPM)": float(fan),
                "Room Temperature (°C)": float(room_temp),
                "Humidity (%)": float(humidity),
            }
        ]
    )[bundle["feature_columns"]]

    return float(bundle["pipeline"].predict(input_df)[0])


def interpret_prediction(
    server_id: str,
    current_temp: float,
    predicted_temp: float,
    cpu: float,
    memory: float,
    fan: float,
    room_temp: float,
    humidity: float,
) -> str:
    """
    Generate a beginner-friendly, non-causal interpretation of the ML prediction.
    """
    diff = predicted_temp - current_temp
    if diff > 0.75:
        direction = f"an increase in server temperature (**+{diff:.2f} °C** relative to the latest recorded reading of {current_temp:.2f} °C)"
    elif diff < -0.75:
        direction = f"a decrease in server temperature (**{diff:.2f} °C** relative to the latest recorded reading of {current_temp:.2f} °C)"
    else:
        direction = f"a relatively stable temperature (**{diff:+.2f} °C** relative to the latest recorded reading of {current_temp:.2f} °C)"

    factors: list[str] = []
    if cpu >= 70.0:
        factors.append(f"higher CPU utilization ({cpu:.1f}%)")
    elif cpu <= 35.0:
        factors.append(f"low CPU utilization ({cpu:.1f}%)")

    if room_temp >= 25.0:
        factors.append(f"elevated room temperature ({room_temp:.1f} °C)")
    elif room_temp <= 21.0:
        factors.append(f"cool room temperature ({room_temp:.1f} °C)")

    if fan <= 2300:
        factors.append(f"lower fan speed ({int(round(fan))} RPM)")
    elif fan >= 4200:
        factors.append(f"strong cooling fan speed ({int(round(fan))} RPM)")

    if memory >= 80.0:
        factors.append(f"high memory utilization ({memory:.1f}%)")

    if factors:
        if len(factors) == 1:
            factor_text = factors[0].capitalize()
        else:
            factor_text = ", ".join(factors[:-1]).capitalize() + f" and {factors[-1]}"
        return (
            f"For **{server_id}**, the model predicts {direction}. "
            f"{factor_text} may be contributing factors based on patterns learned from historical data "
            f"(note: feature associations reflect observed correlations, not confirmed physical causality)."
        )

    return (
        f"For **{server_id}**, the model predicts {direction} under moderate operating conditions "
        f"(CPU {cpu:.1f}%, Fan {int(round(fan))} RPM, Room {room_temp:.1f} °C, Humidity {humidity:.1f}%)."
    )


def get_sample_server_predictions(bundle: dict, n_per_server: int = 2) -> pd.DataFrame:
    """Extract representative held-out test set predictions for each individual server."""
    test_res = bundle["test_results"]
    test_df = pd.DataFrame(
        {
            "Timestamp": test_res["timestamps"],
            "Server ID": test_res["server_ids"],
            "Actual Next Temp (°C)": test_res["actual"],
            "Predicted Next Temp (°C)": test_res["predicted"],
        }
    )
    test_df["Absolute Error (°C)"] = (
        test_df["Actual Next Temp (°C)"] - test_df["Predicted Next Temp (°C)"]
    ).abs().round(2)

    samples = []
    for _, grp in test_df.groupby("Server ID", sort=True):
        if len(grp) >= 2:
            samples.append(grp.iloc[[0, len(grp) // 2]].head(n_per_server))
        else:
            samples.append(grp.head(n_per_server))

    return pd.concat(samples, ignore_index=True)


def run_simulation(
    bundle: dict,
    server_id: str,
    baseline_row: pd.Series,
    sim_cpu: float,
    sim_memory: float,
    sim_fan: float,
    sim_room_temp: float,
    sim_humidity: float,
    warning_threshold: float = 65.0,
    critical_threshold: float = 75.0,
) -> dict:
    """Compare original server conditions against simulated conditions using the trained RF model."""
    orig_cpu = float(baseline_row["CPU Usage (%)"])
    orig_mem = float(baseline_row["Memory Usage (%)"])
    orig_fan = float(baseline_row["Fan Speed (RPM)"])
    orig_room = float(baseline_row["Room Temperature (°C)"])
    orig_hum = float(baseline_row["Humidity (%)"])
    orig_actual_temp = float(baseline_row["Server Outlet Temperature (°C)"])

    orig_pred_temp = predict_next_temperature(
        bundle, server_id, orig_cpu, orig_mem, orig_fan, orig_room, orig_hum
    )
    sim_pred_temp = predict_next_temperature(
        bundle, server_id, sim_cpu, sim_memory, sim_fan, sim_room_temp, sim_humidity
    )

    orig_risk = classify_temperature(
        max(orig_actual_temp, orig_pred_temp), warning_threshold, critical_threshold
    )
    sim_risk = classify_temperature(sim_pred_temp, warning_threshold, critical_threshold)

    reason, recommendations = build_reason_and_recommendations(
        current_temp=sim_pred_temp,
        predicted_temp=sim_pred_temp,
        cpu=sim_cpu,
        memory=sim_memory,
        fan_rpm=sim_fan,
        room_temp=sim_room_temp,
        humidity=sim_humidity,
        risk_category=sim_risk,
        warning_threshold=warning_threshold,
        critical_threshold=critical_threshold,
    )

    return {
        "server_id": server_id,
        "original_actual_temp": round(orig_actual_temp, 2),
        "original_pred_temp": round(orig_pred_temp, 2),
        "simulated_pred_temp": round(sim_pred_temp, 2),
        "temp_delta": round(sim_pred_temp - orig_pred_temp, 2),
        "original_risk": orig_risk,
        "simulated_risk": sim_risk,
        "risk_changed": RISK_ORDER[sim_risk] != RISK_ORDER[orig_risk],
        "reason": reason,
        "recommendations": recommendations,
        "comparison_table": pd.DataFrame(
            [
                {
                    "Condition": "Original (Latest Telemetry)",
                    "CPU Usage (%)": round(orig_cpu, 1),
                    "Memory Usage (%)": round(orig_mem, 1),
                    "Fan Speed (RPM)": int(round(orig_fan)),
                    "Room Temp (°C)": round(orig_room, 1),
                    "Humidity (%)": round(orig_hum, 1),
                    "ML Predicted Temp (°C)": round(orig_pred_temp, 2),
                    "Risk Category": orig_risk,
                },
                {
                    "Condition": "Simulated Scenario",
                    "CPU Usage (%)": round(sim_cpu, 1),
                    "Memory Usage (%)": round(sim_memory, 1),
                    "Fan Speed (RPM)": int(round(sim_fan)),
                    "Room Temp (°C)": round(sim_room_temp, 1),
                    "Humidity (%)": round(sim_humidity, 1),
                    "ML Predicted Temp (°C)": round(sim_pred_temp, 2),
                    "Risk Category": sim_risk,
                },
            ]
        ),
    }
