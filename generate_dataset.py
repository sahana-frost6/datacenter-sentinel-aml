"""
Synthetic Dataset Generator for DataCenter Sentinel.

Generates a realistic **synthetic** data center telemetry dataset spanning
14 days at consistent 10-minute intervals across 5 servers (10,080 records).
Disclosed clearly as synthetic data for educational and prototype use.
"""

from pathlib import Path
import numpy as np
import pandas as pd


def generate_synthetic_dataset(
    days: int = 14,
    interval_minutes: int = 10,
    random_seed: int = 42,
    output_path: str = "dataset.csv",
) -> pd.DataFrame:
    """
    Generate a synthetic data center server temperature dataset.

    Produces `days` of telemetry at consistent `interval_minutes` resolution
    across 5 servers (`SRV-01` to `SRV-05`) with realistic diurnal cycles,
    workload-driven heat output, cooling response, noise, and elevated-temperature
    incidents.
    """
    rng = np.random.default_rng(random_seed)
    steps_per_hour = 60 // interval_minutes
    num_intervals = days * 24 * steps_per_hour

    servers = {
        "SRV-01": {"rack_offset": 0.4, "base_cpu": 40.0, "fan_bias": 120.0, "phase": 0.0},
        "SRV-02": {"rack_offset": 1.3, "base_cpu": 53.0, "fan_bias": -160.0, "phase": 1.2},
        "SRV-03": {"rack_offset": 0.0, "base_cpu": 36.0, "fan_bias": 260.0, "phase": 2.1},
        "SRV-04": {"rack_offset": 2.0, "base_cpu": 58.0, "fan_bias": -260.0, "phase": 0.7},
        "SRV-05": {"rack_offset": 0.8, "base_cpu": 46.0, "fan_bias": 40.0, "phase": 1.7},
    }

    timestamps = pd.date_range(
        start="2026-01-01 00:00:00",
        periods=num_intervals,
        freq=f"{interval_minutes}min",
    )

    time_hours = np.arange(num_intervals) / steps_per_hour
    # Daily ambient room temperature cycle (peaking mid-afternoon, cooling overnight)
    diurnal_room = 2.6 * np.sin(2 * np.pi * (time_hours - 9.0) / 24.0)

    room_temp = np.zeros(num_intervals)
    room_temp[0] = 22.0
    for t in range(1, num_intervals):
        target_room = 22.8 + diurnal_room[t]
        # Scheduled warm-room / HVAC maintenance episodes across the 14 days
        if (
            (320 <= t <= 390)
            or (940 <= t <= 1020)
            or (1520 <= t <= 1600)
            or (num_intervals - 24 <= t < num_intervals)
        ):
            target_room += 3.8
        room_temp[t] = 0.90 * room_temp[t - 1] + 0.10 * target_room + rng.normal(0, 0.25)
    room_temp = np.clip(room_temp, 18.0, 32.0)

    humidity = 48.0 - 0.85 * (room_temp - 22.5) + rng.normal(0, 1.8, size=num_intervals)
    humidity = np.clip(humidity, 30.0, 72.0)

    records = []

    for server_id, cfg in servers.items():
        cpu = np.zeros(num_intervals)
        mem = np.zeros(num_intervals)
        fan = np.zeros(num_intervals)
        inlet = np.zeros(num_intervals)
        outlet = np.zeros(num_intervals)

        cpu[0] = cfg["base_cpu"]
        mem[0] = np.clip(42.0 + 0.25 * cpu[0], 20.0, 95.0)
        inlet[0] = room_temp[0] + cfg["rack_offset"]
        fan[0] = np.clip(2050 + 26 * cpu[0] + cfg["fan_bias"], 1500, 5800)
        outlet[0] = (
            inlet[0]
            + 16.0
            + 0.35 * cpu[0]
            + 0.11 * mem[0]
            - 0.0055 * (fan[0] - 3000.0)
            + 0.03 * (humidity[0] - 45.0)
        )

        # Three elevated workload windows + two cooling degradation windows per server
        burst_1 = int(rng.integers(160, 550))
        burst_2 = int(rng.integers(750, 1200))
        burst_3 = int(rng.integers(1350, 1750))
        fault_1 = int(rng.integers(450, 950))
        fault_2 = int(rng.integers(1250, 1700))

        for t in range(1, num_intervals):
            daily_load = 14.0 * np.sin(2 * np.pi * (time_hours[t] - 7.0) / 24.0 + cfg["phase"] * 0.4)
            weekly_mod = 4.0 * np.sin(2 * np.pi * time_hours[t] / (24.0 * 7.0))
            target_cpu = cfg["base_cpu"] + daily_load + weekly_mod

            if (
                (burst_1 <= t <= burst_1 + 42)
                or (burst_2 <= t <= burst_2 + 48)
                or (burst_3 <= t <= burst_3 + 42)
            ):
                target_cpu += 36.0
            # Realistic late-day workload surge on SRV-04 and moderate load on SRV-02
            if server_id == "SRV-04" and t >= num_intervals - 20:
                target_cpu += 34.0
            if server_id == "SRV-02" and t >= num_intervals - 18:
                target_cpu += 18.0

            cpu[t] = 0.86 * cpu[t - 1] + 0.14 * target_cpu + rng.normal(0, 2.8)
            cpu[t] = float(np.clip(cpu[t], 10.0, 98.0))

            target_mem = 42.0 + 0.22 * cpu[t] + 10.0 * np.cos(2 * np.pi * time_hours[t] / 18.0 + cfg["phase"])
            mem[t] = 0.88 * mem[t - 1] + 0.12 * target_mem + rng.normal(0, 2.2)
            mem[t] = float(np.clip(mem[t], 20.0, 96.0))

            target_fan = (
                2050.0
                + 26.0 * cpu[t]
                + 55.0 * (room_temp[t] - 21.0)
                + cfg["fan_bias"]
            )
            if (
                (fault_1 <= t <= fault_1 + 36)
                or (fault_2 <= t <= fault_2 + 36)
                or (server_id == "SRV-04" and t >= num_intervals - 18)
            ):
                target_fan -= 1750.0

            fan[t] = 0.84 * fan[t - 1] + 0.16 * target_fan + rng.normal(0, 65.0)
            fan[t] = float(np.clip(fan[t], 1500.0, 5800.0))

            inlet[t] = room_temp[t] + cfg["rack_offset"] + rng.normal(0, 0.22)

            steady_outlet = (
                inlet[t]
                + 16.0
                + 0.35 * cpu[t]
                + 0.11 * mem[t]
                - 0.0055 * (fan[t] - 3000.0)
                + 0.03 * (humidity[t] - 45.0)
            )
            outlet[t] = 0.28 * outlet[t - 1] + 0.72 * steady_outlet + rng.normal(0, 0.55)
            outlet[t] = float(np.clip(outlet[t], 35.0, 95.0))

        for t in range(num_intervals):
            records.append(
                {
                    "Timestamp": timestamps[t].strftime("%Y-%m-%d %H:%M:%S"),
                    "Server ID": server_id,
                    "CPU Usage (%)": round(float(cpu[t]), 2),
                    "Memory Usage (%)": round(float(mem[t]), 2),
                    "Server Inlet Temperature (°C)": round(float(inlet[t]), 2),
                    "Server Outlet Temperature (°C)": round(float(outlet[t]), 2),
                    "Fan Speed (RPM)": int(round(fan[t])),
                    "Room Temperature (°C)": round(float(room_temp[t]), 2),
                    "Humidity (%)": round(float(humidity[t]), 2),
                }
            )

    df = pd.DataFrame(records)
    df = df.sort_values(["Timestamp", "Server ID"]).reset_index(drop=True)

    output_file = Path(output_path)
    df.to_csv(output_file, index=False)
    print(f"Generated synthetic dataset with {len(df)} records ({days} days @ {interval_minutes}min) -> {output_file.resolve()}")
    print(
        f"Temperature summary (°C): min={df['Server Outlet Temperature (°C)'].min():.2f}, "
        f"mean={df['Server Outlet Temperature (°C)'].mean():.2f}, "
        f"max={df['Server Outlet Temperature (°C)'].max():.2f}"
    )
    normal_cnt = (df["Server Outlet Temperature (°C)"] < 65).sum()
    warn_cnt = ((df["Server Outlet Temperature (°C)"] >= 65) & (df["Server Outlet Temperature (°C)"] < 75)).sum()
    crit_cnt = (df["Server Outlet Temperature (°C)"] >= 75).sum()
    print(f"Distribution -> Normal (<65°C): {normal_cnt}, Warning (65-<75°C): {warn_cnt}, Critical (>=75°C): {crit_cnt}")
    return df


if __name__ == "__main__":
    generate_synthetic_dataset()
