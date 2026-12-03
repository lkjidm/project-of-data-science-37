import os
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

print("\nOriginal porosity values:")
print(df["porosity_pct"].dropna().head(30).to_list())

print("\nUnique porosity formats:")
print(df["porosity_pct"].dropna().astype(str).unique()[:30])

# Features we want to investigate (independent process parameters)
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

# Analyse data completeness by material
analysis_columns = [
    "laser_power_w",
    "scan_speed_mm_s",
    "hatch_distance_mm",
    "layer_thickness_mm",
    "spot_size_mm",
    "porosity_pct",
]

print("\n===== DATA COMPLETENESS BY MATERIAL =====")

for material in sorted(df["material_name"].dropna().unique()):
  material_df = df[df["material_name"] == material]

  print(f"\nMaterial: {material}")
  print(f"Total records: {len(material_df)}")

  for column in analysis_columns:
    available = material_df[column].notna().sum()
    percentage = available / len(material_df) * 100

    print(
        f"{column}: {available}/{len(material_df)} "
        f"({percentage:.1f}% available)"
    )


def evaluate_predictions(y_true, y_pred, model_name):
  # Print regression metrics consistently for model comparison
  mae = mean_absolute_error(y_true, y_pred)
  rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
  print(f"[{model_name}] Test MAE:  {mae:.4f}")
  print(f"[{model_name}] Test RMSE: {rmse:.4f}")
  if len(y_true) >= 2:
    print(f"[{model_name}] Test R2:   {r2_score(y_true, y_pred):.4f}")


# ===== MODEL TRAINING & EXPORT =====
train_df = df[features + [target]].dropna(subset=[target]).copy()

# Fill missing feature values using training medians so sparse columns do not drop rows
feature_medians = {}
for col in features:
  median_val = train_df[col].median()
  feature_medians[col] = float(median_val) if pd.notna(median_val) else 0.0
  train_df[col] = train_df[col].fillna(feature_medians[col])

print(f"\nRows available for training: {len(train_df)}")

if len(train_df) >= 5:
  X = train_df[features]
  y = train_df[target]

  os.makedirs("models", exist_ok=True)

  if len(train_df) >= 10:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 1. Train XGBoost Regressor
    xgb_model = XGBRegressor(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.05,
        random_state=42,
    )
    xgb_model.fit(X_train, y_train)
    xgb_preds = xgb_model.predict(X_test)
    evaluate_predictions(y_test, xgb_preds, "XGBoost")

    # 2. Train Symbolic Regressor if gplearn is available
    sr_model = None
    if HAS_GPLEARN:
      try:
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
        sr_model.fit(X_train, y_train)
        sr_preds = sr_model.predict(X_test)
        evaluate_predictions(y_test, sr_preds, "SymbolicRegressor")
        print(f"[SymbolicRegressor] Discovered formula: {sr_model._program}")
      except Exception as e:
        print(f"[SymbolicRegressor] Skipped due to runtime/version error: {e}")
        sr_model = None
    else:
      print(
          "[SymbolicRegressor] 'gplearn' is not installed; skipping symbolic"
          " regression."
      )
  else:
    # Fit on all labeled rows when sample count is very small
    xgb_model = XGBRegressor(
        n_estimators=50,
        max_depth=2,
        learning_rate=0.05,
        random_state=42,
    )
    xgb_model.fit(X, y)
    print(
        "Small sample size (<10): fitted XGBoost directly on all labeled rows."
    )

    sr_model = None
    if HAS_GPLEARN:
      try:
        sr_model = SymbolicRegressor(
            population_size=300,
            generations=15,
            parsimony_coefficient=0.01,
            random_state=42,
            feature_names=features,
        )
        sr_model.fit(X, y)
        print(
            "Small sample size (<10): fitted SymbolicRegressor directly on all"
            " labeled rows."
        )
        print(f"[SymbolicRegressor] Discovered formula: {sr_model._program}")
      except Exception as e:
        print(f"[SymbolicRegressor] Skipped due to runtime/version error: {e}")
        sr_model = None

  # Save XGBoost artifact
  xgb_path = os.path.join("models", "porosity_xgb_model.pkl")
  joblib.dump(
      {
          "model": xgb_model,
          "model_type": "XGBRegressor",
          "features": features,
          "target": target,
          "feature_medians": feature_medians,
      },
      xgb_path,
  )
  print(f"Saved XGBoost model artifact to: {xgb_path}")

  # Save Symbolic Regression artifact if trained successfully
  if sr_model is not None:
    sr_path = os.path.join("models", "porosity_sr_model.pkl")
    joblib.dump(
        {
            "model": sr_model,
            "model_type": "SymbolicRegressor",
            "formula": str(sr_model._program),
            "features": features,
            "target": target,
            "feature_medians": feature_medians,
        },
        sr_path,
    )
    print(f"Saved Symbolic Regression model artifact to: {sr_path}")
else:
  print(
      "Not enough valid porosity rows (<5) to train a regression model yet."
  )