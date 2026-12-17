# DataCenter Sentinel — Applied Machine Learning Project

### Predicting Data Center Server Temperature Using Machine Learning for Early Detection of Overheating Risks

**DataCenter Sentinel** is a standalone **Applied Machine Learning (AML)** prototype built using Python, Pandas, NumPy, Scikit-learn, Plotly, Joblib, and Streamlit. It monitors simulated server telemetry, predicts next-interval server temperatures using **Random Forest Regression**, identifies overheating risks early, and suggests preventive actions.

> **Synthetic Data Disclosure:** The dataset (`../dataset.csv`) is **synthetically generated** by `../generate_dataset.py` for academic demonstration purposes. It does not represent live hardware telemetry, and results on synthetic data do not prove real-world deployment performance.

---

## 1. Presentation Deliverables in This Folder (`presentation/`)
- `DataCenter_Sentinel_AML.pptx` — Editable 12-slide academic PowerPoint presentation with architecture/ML diagrams, actual application screenshots, observed evaluation results, and detailed speaker notes on every slide.
- `AML_Project_Presentation_Script.docx` — Editable Microsoft Word document containing the opening speech, slide-by-slide speaking script, beginner-friendly technical glossary, 16 faculty viva questions with suggested answers, and concluding speech.
- `AML_Project_README.md` — Project overview, ML pipeline summary, evaluation metrics, and exact commands to run the standalone AML application.

---

## 2. Dataset & Applied ML Pipeline
- **Dataset (`dataset.csv`):** 14 days at consistent 10-minute intervals across 5 servers (`SRV-01` to `SRV-05`) = **10,080 records**.
- **Columns:** `Timestamp`, `Server ID`, `CPU Usage (%)`, `Memory Usage (%)`, `Server Inlet Temperature (°C)`, `Server Outlet Temperature (°C)`, `Fan Speed (RPM)`, `Room Temperature (°C)`, `Humidity (%)`.
- **Target Variable:** `Next Server Temperature (°C)` (`Server Outlet Temperature (°C)` shifted by `-1` per server, i.e., next 10-minute interval). No future temperature values are used as inputs.
- **Feature Selection:** `Timestamp` is excluded after chronological ordering; `Server Inlet Temperature (°C)` is dropped due to high multicollinearity with `Room Temperature (°C)` ($r = 0.951$). Selected predictors: `Server ID`, `CPU Usage (%)`, `Memory Usage (%)`, `Fan Speed (RPM)`, `Room Temperature (°C)`, and `Humidity (%)`.
- **Validation & Model:** Chronological **80:20 split** per server (`8,060` training rows / `2,015` test rows) feeding a `RandomForestRegressor(n_estimators=200, max_depth=14, min_samples_leaf=2, random_state=42)` wrapped in a Scikit-learn `ColumnTransformer` + `Pipeline` (`model.pkl`).

### Observed Evaluation Metrics (2,015 Test Samples)
- **MAE:** `0.9935 °C`
- **MSE:** `1.6216`
- **RMSE:** `1.2734 °C`
- **R² Score:** `0.9497`
- **Top Feature Importances:** `CPU Usage (%)` (`78.6%`), `Fan Speed (RPM)` (`8.4%`), `Room Temperature (°C)` (`5.0%`), `Memory Usage (%)` (`2.6%`).

---

## 3. Standalone AML Application Sections (`../app.py`)
1. **Overview Dashboard** — Fleet KPIs, server health summary, historical temperature trends, server-wise comparison, and health distribution.
2. **Server Monitoring** — Per-server selection, CPU/memory/fan/room/humidity readings, recorded temperature, and classification explanation.
3. **Machine Learning Prediction** — Random Forest Regression metrics, feature selection explanation, Actual vs Predicted scatter plot, Feature Importance chart, live prediction form, and held-out per-server sample predictions.
4. **Early Warning System** — Prototype risk thresholds (`< 65°C` Normal, `65°C to < 75°C` Warning, `>= 75°C` Critical), combined current + predicted risk flags, alert explanations, preventive recommendations, and filterable alert log.
5. **Interactive Simulation** — What-If sliders wired live to `model.pkl` with original vs simulated comparison and reset button.
6. **About the Project** — Problem statement, objectives, workflow, dataset info, technologies, ML methodology, limitations, and future scope.

---

## 4. Exact Commands to Run the AML Application
From the project root (`d:\Downloads\AML`):

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Optional: regenerate synthetic dataset & retrain model
python generate_dataset.py
python train_model.py

# Launch the standalone AML Streamlit application
streamlit run app.py
```

Open `http://localhost:8501` in your browser.
