"""
Model Training & Evaluation Script for DataCenter Sentinel (Applied ML Module).

Steps performed:
1. Load the synthetic telemetry dataset (`dataset.csv`).
2. Create the forecasting target (`Next Server Temperature (°C)`) by shifting each
   server's outlet temperature forward by one 10-minute interval (no future leakage).
3. Perform feature selection and preprocessing (imputation + one-hot encoding).
4. Split chronologically per server into 80% training and 20% testing sets.
5. Train a Random Forest Regressor inside a scikit-learn Pipeline.
6. Evaluate using MAE, MSE, RMSE, and R² score.
7. Save the trained model bundle to `model.pkl` using Joblib.
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


TARGET_COL = "Next Server Temperature (°C)"

# Selected input features (strictly observable at prediction time t; no future leakage).
# - `Timestamp` is excluded after chronological ordering and target shifting.
# - `Server Inlet Temperature (°C)` is excluded due to high multicollinearity
#   with `Room Temperature (°C)`.
CATEGORICAL_FEATURES = ["Server ID"]
NUMERIC_FEATURES = [
    "CPU Usage (%)",
    "Memory Usage (%)",
    "Fan Speed (RPM)",
    "Room Temperature (°C)",
    "Humidity (%)",
]
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def prepare_forecasting_data(df: pd.DataFrame) -> pd.DataFrame:
    """Sort readings per server and create the next-interval temperature target."""
    data = df.copy()
    data["Timestamp"] = pd.to_datetime(data["Timestamp"])
    data = data.sort_values(["Server ID", "Timestamp"]).reset_index(drop=True)

    # Shift each server's temperature by -1 so row t predicts temperature at t+1 (10 min ahead)
    data[TARGET_COL] = data.groupby("Server ID")["Server Outlet Temperature (°C)"].shift(-1)
    data = data.dropna(subset=[TARGET_COL]).reset_index(drop=True)
    return data


def chronological_train_test_split(data: pd.DataFrame, train_ratio: float = 0.8):
    """Split each server's sequence chronologically (80% train, 20% test)."""
    train_parts = []
    test_parts = []

    for _, server_df in data.groupby("Server ID", sort=True):
        server_df = server_df.sort_values("Timestamp")
        split_idx = int(len(server_df) * train_ratio)
        train_parts.append(server_df.iloc[:split_idx])
        test_parts.append(server_df.iloc[split_idx:])

    train_df = pd.concat(train_parts, ignore_index=True)
    test_df = pd.concat(test_parts, ignore_index=True)
    return train_df, test_df


def build_pipeline() -> Pipeline:
    """Create preprocessing + Random Forest Regressor pipeline."""
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
            ("num", numeric_transformer, NUMERIC_FEATURES),
        ]
    )

    regressor = RandomForestRegressor(
        n_estimators=200,
        max_depth=14,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", regressor),
        ]
    )


def extract_feature_importances(pipeline: Pipeline) -> pd.DataFrame:
    """Map encoded feature importances back to readable feature names."""
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]

    cat_encoder = preprocessor.named_transformers_["cat"].named_steps["encoder"]
    cat_names = list(cat_encoder.get_feature_names_out(CATEGORICAL_FEATURES))
    all_names = cat_names + NUMERIC_FEATURES

    importance_df = pd.DataFrame(
        {
            "Feature": all_names,
            "Importance": model.feature_importances_,
        }
    ).sort_values("Importance", ascending=False).reset_index(drop=True)
    return importance_df


def train_and_evaluate(
    dataset_path: str = "dataset.csv",
    model_output_path: str = "model.pkl",
) -> dict:
    """Train the Random Forest model, evaluate on the 20% test split, and save bundle."""
    raw_df = pd.read_csv(dataset_path)

    corr_inlet_room = raw_df["Server Inlet Temperature (°C)"].corr(raw_df["Room Temperature (°C)"])
    print(
        f"Feature Selection: Dropping 'Server Inlet Temperature (°C)' "
        f"(high correlation with Room Temperature: r = {corr_inlet_room:.3f})."
    )

    df = prepare_forecasting_data(raw_df)
    train_df, test_df = chronological_train_test_split(df, train_ratio=0.8)

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df[TARGET_COL]
    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df[TARGET_COL]

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    mae = float(mean_absolute_error(y_test, y_pred))
    mse = float(mean_squared_error(y_test, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_test, y_pred))

    metrics = {
        "MAE": round(mae, 4),
        "MSE": round(mse, 4),
        "RMSE": round(rmse, 4),
        "R2": round(r2, 4),
        "train_samples": int(len(train_df)),
        "test_samples": int(len(test_df)),
        "horizon_description": "Next 10-minute interval (1-step ahead)",
        "inlet_room_corr": round(float(corr_inlet_room), 4),
    }

    importance_df = extract_feature_importances(pipeline)

    bundle = {
        "pipeline": pipeline,
        "feature_columns": FEATURE_COLUMNS,
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "target_column": TARGET_COL,
        "server_ids": sorted(raw_df["Server ID"].unique().tolist()),
        "metrics": metrics,
        "test_results": {
            "timestamps": test_df["Timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S").tolist(),
            "server_ids": test_df["Server ID"].tolist(),
            "actual": y_test.to_numpy().round(3).tolist(),
            "predicted": np.round(y_pred, 3).tolist(),
        },
        "feature_importances": importance_df.to_dict(orient="records"),
    }

    output_file = Path(model_output_path)
    joblib.dump(bundle, output_file)

    print("\n=== Applied ML Evaluation Results (80:20 Chronological Split) ===")
    print(f"Training Samples : {metrics['train_samples']}")
    print(f"Testing Samples  : {metrics['test_samples']}")
    print(f"MAE              : {metrics['MAE']:.4f} °C")
    print(f"MSE              : {metrics['MSE']:.4f}")
    print(f"RMSE             : {metrics['RMSE']:.4f} °C")
    print(f"R² Score         : {metrics['R2']:.4f}")
    print("\nTop Feature Importances:")
    print(importance_df.head(6).to_string(index=False))
    print(f"\nSaved trained model bundle -> {output_file.resolve()}")
    return bundle


if __name__ == "__main__":
    train_and_evaluate()
