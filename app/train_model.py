import os
import re
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

try:
  from gplearn.genetic import SymbolicRegressor

  HAS_GPLEARN = True
except ImportError:
  SymbolicRegressor = None
  HAS_GPLEARN = False

# Load dataset
df = pd.read_csv("data/dataset.csv")

# Rename columns to match the application
column_map = {
    "No.": "publication_id",
    "Material": "material_name",
    "Density Measurement Method": "density_method",
    "Printed Geom.": "printed_geometry",
    "Laser Power (W)": "laser_power_w",
    "Scan Speed (mm/s)": "scan_speed_mm_s",
    "Hatch space (mm)": "hatch_distance_mm",
    "Layer thickness (mm)": "layer_thickness_mm",
    "Spot size (mm)": "spot_size_mm",
    "Geometric Factor": "geometric_factor",
    "D50 μm": "d50_um",
    "Porosity(%)": "porosity_pct",
    "RD (%)": "relative_density_pct",
    "Printer Model": "printer_model",
    "DOI": "doi",
    "Energy density (J/mm³)": "ved_j_mm3",
    "Microhadness (HV)": "microhardness_hv",
}

df = df.rename(columns=column_map)

# Independent process parameters as features
features = [
    "laser_power_w",
    "scan_speed_mm_s",
    "hatch_distance_mm",
    "layer_thickness_mm",
    "spot_size_mm",
]

target = "porosity_pct"

# Extract leading numeric porosity value without parsing std
porosity_values = df["porosity_pct"].astype(str)
df["porosity_pct"] = pd.to_numeric(
    porosity_values.str.extract(r"^\s*([+-]?\d+(?:\.\d+)?)")[0],
    errors="coerce",
)

# Convert features to numeric
for column in features:
  df[column] = pd.to_numeric(df[column], errors="coerce")


def sanitize_material_name(material: str) -> str:
  # Convert material name into a safe filename token (e.g., "316L", "18Ni300")
  return re.sub(r"[^A-Za-z0-9_-]+", "_", str(material).strip())


def evaluate_predictions(y_true, y_pred, model_name):
  # Print regression metrics consistently for model comparison
  mae = mean_absolute_error(y_true, y_pred)
  rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
  r2 = float(r2_score(y_true, y_pred)) if len(y_true) >= 2 else float("nan")
  print(f"[{model_name}] Test MAE:  {mae:.4f}")
  print(f"[{model_name}] Test RMSE: {rmse:.4f}")
  if len(y_true) >= 2:
    print(f"[{model_name}] Test R2:   {r2:.4f}")
  return {"mae": float(mae), "rmse": rmse, "r2": r2}


def train_and_save_xgb_subset(subset_df: pd.DataFrame, label: str, save_path: str):
  # Train a dedicated XGBoost model on the given subset and export artifact
  clean_df = subset_df[features + [target]].dropna(subset=[target]).copy()

  feature_medians = {}
  for col in features:
    median_val = clean_df[col].median()
    feature_medians[col] = float(median_val) if pd.notna(median_val) else 0.0
    clean_df[col] = clean_df[col].fillna(feature_medians[col])

  print(f"\n--- Training XGBoost for [{label}] | Valid rows: {len(clean_df)} ---")
  if len(clean_df) < 5:
    print(f"[{label}] Skipped: fewer than 5 valid porosity records.")
    return None

  X = clean_df[features]
  y = clean_df[target]
  metrics = {}

  if len(clean_df) >= 10:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    xgb_model = XGBRegressor(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.05,
        random_state=42,
    )
    xgb_model.fit(X_train, y_train)
    preds = xgb_model.predict(X_test)
    metrics = evaluate_predictions(y_test, preds, f"XGBoost-{label}")
  else:
    xgb_model = XGBRegressor(
        n_estimators=50,
        max_depth=2,
        learning_rate=0.05,
        random_state=42,
    )
    xgb_model.fit(X, y)
    print(f"[{label}] Small sample (<10): fitted directly on all valid rows.")

  artifact = {
      "model": xgb_model,
      "model_type": "XGBRegressor",
      "material": label,
      "features": features,
      "target": target,
      "feature_medians": feature_medians,
      "metrics": metrics,
  }
  joblib.dump(artifact, save_path)
  print(f"[{label}] Saved model artifact to: {save_path}")
  return artifact


os.makedirs("models", exist_ok=True)

# 1. Train separate XGBoost models for each alloy material
for material in sorted(df["material_name"].dropna().astype(str).unique()):
  mat_df = df[df["material_name"].astype(str) == material]
  safe_name = sanitize_material_name(material)
  mat_model_path = os.path.join("models", f"porosity_xgb_{safe_name}.pkl")
  train_and_save_xgb_subset(mat_df, material, mat_model_path)


# 3. Optional: Symbolic Regression comparison on combined dataset
if HAS_GPLEARN:
  sr_df = df[features + [target]].dropna(subset=[target]).copy()
  for col in features:
    med = sr_df[col].median()
    sr_df[col] = sr_df[col].fillna(float(med) if pd.notna(med) else 0.0)
  if len(sr_df) >= 10:
    try:
      X_sr = sr_df[features]
      y_sr = sr_df[target]
      X_tr, X_te, y_tr, y_te = train_test_split(
          X_sr, y_sr, test_size=0.2, random_state=42
      )
      sr_model = SymbolicRegressor(
          population_size=500,
          generations=20,
          tournament_size=20,
          stopping_criteria=0.01,
          p_crossover=0.7,
          p_subtree_mutation=0.1,
          p_hoist_mutation=0.05,
          p_point_mutation=0.1,
          max_samples=0.9,
          parsimony_coefficient=0.01,
          random_state=42,
          feature_names=features,
      )
      sr_model.fit(X_tr, y_tr)
      evaluate_predictions(y_te, sr_model.predict(X_te), "SymbolicRegressor-All")
      print(f"[SymbolicRegressor] Discovered formula: {sr_model._program}")
    except Exception as e:
      print(f"[SymbolicRegressor] Skipped due to runtime error: {e}")