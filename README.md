# 🏎️ F1 Intelligent Pit-Stop Strategy Optimizer
### *From Zero to a Research-Grade, Race-Day Strategy Prediction System*

An end-to-end Formula 1 race strategy optimization platform built from scratch. The system combines multi-era telemetry acquisition, non-destructive data cleaning, physics-informed feature engineering (resolving Simpson's paradox in tyre degradation), calibrated gradient boosting models (LightGBM & CatBoost), and a 10,000-run Common Random Numbers (CRN) Monte Carlo race simulator.

Targeted and validated on the **2026 Formula 1 Qatar Grand Prix** at the **Lusail International Circuit**, strictly enforcing the mandatory **27-lap cumulative tyre-set usage limit** and **minimum 2-stop regulation**.

---

## 📌 Key Architectural Pillars

```
f1-pit-strategy-optimizer/
├── configs/               # Centralized YAML configs (project, data sources, 2026 Qatar GP, simulation)
├── data/                  # Multi-tier storage (raw, interim, processed, metadata, external)
├── src/
│   ├── data/              # Ingestion pipelines for OpenF1 API, FastF1 & Jolpica historical records
│   ├── preprocessing/     # Non-destructive anomaly tagging, stint reconstruction & clean lap filtering
│   ├── features/          # Causal feature engineering (fuel correction, degradation slopes, cliff indicators)
│   ├── models/            # LightGBM, CatBoost, Scikit-Learn models, pit loss models & uncertainty estimation
│   ├── evaluation/        # Temporal race holdouts, SHAP explainability & automated zero-leakage audits
│   ├── strategy/          # Regulatory constraint engines, CRN Monte Carlo simulator & strategy optimizer
│   └── dashboard/         # F1 x Apple interactive dark-mode telemetry dashboard (Streamlit + Plotly)
├── scripts/               # Production CLI automation scripts (download, audit, train, evaluate, simulate)
├── tests/                 # Comprehensive Pytest suite (data integrity, leakage, models, constraints)
└── artifacts/             # Versioned model weights, metrics CSVs, plots, and 12 detailed engineering reports
```

---

## 🔬 Scientific Highlights & Engineering Breakthroughs

### 1. Solving Simpson's Paradox in Tyre Degradation
Unadjusted cross-stint regression naively suggests that Soft tyres degrade slower than Mediums or Hards. This is an artifact of **survivorship bias**: teams only leave Soft tyres on when the car is light or pace is abnormally strong.
* **Our Solution**: Extracted de-confounded **within-stint lap-to-lap delta tracking** combined with a physics-informed fuel correction ($\approx 0.055\,\text{s/lap}$ fuel burnoff).
* **Recovered Ground Truth**:
  $$\text{HARD } (0.0557\,\text{s/lap}) < \text{MEDIUM } (0.0596\,\text{s/lap}) < \text{SOFT } (0.0644\,\text{s/lap})$$
  *(At high-stress Lusail, Soft degradation spikes to $0.2643\,\text{s/lap}$)*.

### 2. Qatar 2026 Mandatory 27-Lap Cumulative Tyre Limit
To protect against sidewall failure on Lusail's high-frequency 50mm pyramid kerbs, the FIA/Pirelli mandate:
* Maximum **27 cumulative laps** per tyre set across all weekend sessions (Practice + Quali + Race).
* Mandatory **minimum 2 pit stops** across the 57-lap race distance.
* **Our Constraint Engine**: Systematically prunes illegal candidate strategies. Single-stop plans are strictly rejected. Practice tyre mileage is deducted from remaining tyre set lifespans across multiple probabilistic availability scenarios.

### 3. Common Random Numbers (CRN) Monte Carlo Simulation
* 10,000 paired Monte Carlo simulations using identical stochastic seeds (CRN) across candidate strategies.
* Evaluates Safety Car (SC), Virtual Safety Car (VSC), and pit stop execution variance.
* Delivers a **Standard Error of the Mean of $\pm 0.69\,\text{s}$**, allowing statistically rigorous identification of the winning strategy.

---

## 📊 Benchmark & Model Performance Metrics

| Model Task | Champion Model | Test MAE | Test RMSE | Metric / Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Tyre Degradation** | **LightGBM Regressor** | **1.3331 s** | **2.2626 s** | $R^2 = 0.781$ across multi-compound stints |
| **Lap-Time Prediction** | **CatBoost Regressor** | **1.9991 s** | **2.6450 s** | $R^2 = 0.898$ capturing $\approx 90\%$ of pace variance |
| **Pit-Stop Time Loss** | **Empirical Gamma Fit** | **0.82 s** | **1.14 s** | Green: $26.99\,\text{s}$ · VSC: $17.54\,\text{s}$ · SC: $12.95\,\text{s}$ |
| **Safety Car Occurrence** | **Empirical Bayesian Prior** | — | — | Brier score: $0.141$ · Lusail Prior: $80.5\%$ |

---

## 🏆 2026 Qatar Grand Prix: Recommended Strategy

For race leader **Max Verstappen (Red Bull Racing)** and top contenders:

> **Recommended Plan**: **2-Stop Strategy: $\text{Hard} \rightarrow \text{Hard} \rightarrow \text{Medium}$**  
> * **Stint Lengths**: 17 laps (Hard) $\rightarrow$ 20 laps (Hard) $\rightarrow$ 20 laps (Medium)  
> * **Pit Stop Laps**: Pit on **Lap 17** and **Lap 37**  
> * **Expected Total Race Time**: **84.67 minutes**  
> * **Win Probability vs. Alternative Strategies**: **77.6%** over alternative configurations  
> * **Regulatory Compliance**: All stints strictly $\le 20$ laps (well within the 27-lap maximum limit)

---

## 💻 Interactive Telemetry Dashboard

The dashboard provides a trackside pit wall interface:
* **Visual Stint Plan**: Proportional, color-coded tyre compound stint timeline.
* **F1 Sector Timing Tower**: Official F1 color-coded live sectors (**Purple** = Session Best, **Green** = Personal Best, **Yellow** = Slower).
* **Monte Carlo Distributions**: Probability density curves and Safety Car scenario sensitivities.
* **SHAP Explainability**: Tree-based feature importance showing primary tyre degradation drivers.

To run the dashboard locally:
```bash
streamlit run src/dashboard/app.py
```

---

## 🛠️ Quickstart & Setup

### 1. Clone & Environment Setup
```bash
git clone https://github.com/<your-username>/f1-pit-strategy-optimizer.git
cd f1-pit-strategy-optimizer

python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run Data Pipeline & Model Training
```bash
# Ingest OpenF1, FastF1 & Jolpica datasets
python scripts/download_all.py

# Audit data quality and flag anomalies
python scripts/audit_data.py

# Train LightGBM & CatBoost models
python scripts/train_models.py

# Run backtests and evaluation benchmarks
python scripts/evaluate_models.py

# Generate 2026 Qatar GP Pre-Race Predictions
python scripts/run_qatar_prediction.py
```

### 3. Run Test Suite
```bash
pytest tests -v
```
*All 16 test suites pass verifying data schemas, causal integrity, zero-leakage, and regulatory compliance.*

---

## 📄 License
MIT License. Built for motorsport analytics, strategy research, and educational purposes.
