#!/usr/bin/env python3
"""
BYPIF computational scenario for the chapter:
"Predictive Intelligence for Biomass Yield in AI-Optimized Bioenergy Systems".

This script generates a reproducible, research-grade computational scenario for
switchgrass and Miscanthus biomass yield prediction. It builds a synthetic but
biophysically coherent dataset integrating crop descriptors, soil variables,
climate stressors, multispectral vegetation indices, and spatial identifiers.
The workflow trains and evaluates multiple machine-learning models, constructs
split-conformal prediction intervals, estimates feedstock supply risk, and
produces explainable decision outputs for bioenergy planning.

The output directory is organized into three folders that correspond to Section 5
of the manuscript:
    5.1 Predictive accuracy, generalization, and spatial reliability
    5.2 Uncertainty-aware yield risk and feedstock planning
    5.3 Explainable decision outputs for bioenergy governance

The generated tables and figures are designed to be inserted directly in a
research article or book chapter.
"""

from __future__ import annotations

import importlib.util
import math
import os
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

REQUIRED_PACKAGES: Dict[str, str] = {
    "numpy": "numpy",
    "pandas": "pandas",
    "matplotlib": "matplotlib",
    "sklearn": "scikit-learn",
    "xgboost": "xgboost",
    "lightgbm": "lightgbm",
    "shap": "shap",
    "openpyxl": "openpyxl",
}


def check_dependencies() -> None:
    """Verify that the required libraries are available before running the analysis."""
    missing = [pip_name for module_name, pip_name in REQUIRED_PACKAGES.items()
               if importlib.util.find_spec(module_name) is None]
    if missing:
        install_command = f"{sys.executable} -m pip install " + " ".join(missing)
        message = (
            "The following Python packages are required but not installed: "
            + ", ".join(missing)
            + "\nInstall them with:\n    "
            + install_command
        )
        raise ImportError(message)


check_dependencies()

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMRegressor
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.inspection import PartialDependenceDisplay
from sklearn.linear_model import ElasticNetCV, LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
np.random.seed(42)

SCRIPT_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()


@dataclass(frozen=True)
class ScenarioConfig:
    """Centralized configuration for the computational scenario."""

    n_fields: int = 96
    years: Tuple[int, ...] = (2019, 2020, 2021, 2022, 2023)
    crops: Tuple[str, ...] = ("Switchgrass", "Miscanthus")
    random_seed: int = 42
    output_dir: Path = SCRIPT_DIR / "BYPIF_results"
    alpha: float = 0.10
    shortage_threshold_t_dm_ha: float = 14.0


CONFIG = ScenarioConfig()


def ensure_output_directories(base_dir: Path) -> Dict[str, Path]:
    """Create the exact subsection folders requested for Section 5."""
    folders = {
        "5.1": base_dir / "5.1",
        "5.2": base_dir / "5.2",
        "5.3": base_dir / "5.3",
    }
    for path in folders.values():
        path.mkdir(parents=True, exist_ok=True)
    return folders


def vegetation_index(nir: np.ndarray, red: np.ndarray) -> np.ndarray:
    """Compute a normalized difference vegetation index with numerical protection."""
    return (nir - red) / np.maximum(nir + red, 1e-6)


def generate_biomass_dataset(config: ScenarioConfig) -> pd.DataFrame:
    """
    Create a synthetic field-season dataset with realistic statistical structure.

    The design intentionally reflects the variables discussed in the chapter:
    multispectral vegetation indices, soil fertility, water availability,
    crop identity, cultivar-level effects, nitrogen management, and spatial context.
    The generated target is dry biomass yield in Mg DM ha^-1.
    """
    rng = np.random.default_rng(config.random_seed)
    regions = ["Temperate-East", "Temperate-Midwest", "Semi-Arid", "Humid-South"]
    cultivar_map = {
        "Switchgrass": ["Liberty", "Independence", "Cave-in-Rock"],
        "Miscanthus": ["Giganteus", "Sinensis", "Sacchariflorus"],
    }

    base_fields = []
    for field_id in range(config.n_fields):
        region = rng.choice(regions, p=[0.28, 0.34, 0.18, 0.20])
        crop = rng.choice(config.crops, p=[0.55, 0.45])
        cultivar = rng.choice(cultivar_map[crop])
        latitude_center = {
            "Temperate-East": 38.7,
            "Temperate-Midwest": 40.2,
            "Semi-Arid": 36.5,
            "Humid-South": 34.3,
        }[region]
        longitude_center = {
            "Temperate-East": -78.5,
            "Temperate-Midwest": -89.3,
            "Semi-Arid": -101.1,
            "Humid-South": -83.5,
        }[region]
        soil_organic_carbon = rng.normal({
            "Temperate-East": 22,
            "Temperate-Midwest": 31,
            "Semi-Arid": 14,
            "Humid-South": 19,
        }[region], 4.2)
        clay_pct = rng.normal({
            "Temperate-East": 23,
            "Temperate-Midwest": 28,
            "Semi-Arid": 18,
            "Humid-South": 31,
        }[region], 5.5)
        pH = rng.normal({
            "Temperate-East": 6.4,
            "Temperate-Midwest": 6.7,
            "Semi-Arid": 7.3,
            "Humid-South": 6.0,
        }[region], 0.35)
        elevation_m = rng.normal({
            "Temperate-East": 260,
            "Temperate-Midwest": 210,
            "Semi-Arid": 940,
            "Humid-South": 180,
        }[region], 80)
        slope_deg = max(0.1, rng.gamma(shape=2.0, scale=1.2))
        area_ha = rng.uniform(8, 46)
        base_fields.append({
            "field_id": f"F{field_id:03d}",
            "region": region,
            "crop": crop,
            "cultivar": cultivar,
            "latitude": latitude_center + rng.normal(0, 0.55),
            "longitude": longitude_center + rng.normal(0, 0.75),
            "soil_organic_carbon_g_kg": np.clip(soil_organic_carbon, 7, 45),
            "clay_pct": np.clip(clay_pct, 7, 45),
            "soil_pH": np.clip(pH, 5.0, 8.2),
            "elevation_m": np.clip(elevation_m, 30, 1250),
            "slope_deg": np.clip(slope_deg, 0.1, 12.0),
            "area_ha": area_ha,
        })

    rows = []
    for field in base_fields:
        for year in config.years:
            year_anomaly = {
                2019: 0.15,
                2020: -0.10,
                2021: 0.28,
                2022: -0.34,
                2023: 0.08,
            }[year]
            drought_shock = rng.normal(0, 0.15) + (0.20 if field["region"] == "Semi-Arid" and year == 2022 else 0)
            seasonal_rainfall_mm = rng.normal({
                "Temperate-East": 560,
                "Temperate-Midwest": 610,
                "Semi-Arid": 330,
                "Humid-South": 710,
            }[field["region"]] * (1 - drought_shock), 55)
            gdd = rng.normal({
                "Temperate-East": 2350,
                "Temperate-Midwest": 2210,
                "Semi-Arid": 2450,
                "Humid-South": 2720,
            }[field["region"]] * (1 + 0.015 * year_anomaly), 110)
            vpd_kpa = rng.normal({
                "Temperate-East": 1.25,
                "Temperate-Midwest": 1.15,
                "Semi-Arid": 1.75,
                "Humid-South": 1.05,
            }[field["region"]] + 0.8 * drought_shock, 0.12)
            nitrogen_kg_ha = rng.choice([28, 56, 84, 112], p=[0.22, 0.42, 0.25, 0.11])
            irrigation_index = np.clip(rng.beta(1.5, 7.0) + (0.16 if field["region"] == "Semi-Arid" else 0), 0, 0.65)

            crop_base = 8.9 if field["crop"] == "Switchgrass" else 13.2
            cultivar_effect = {
                "Liberty": 1.25,
                "Independence": 0.75,
                "Cave-in-Rock": 0.25,
                "Giganteus": 1.65,
                "Sinensis": 0.85,
                "Sacchariflorus": 1.10,
            }[field["cultivar"]]
            fertility = 0.055 * field["soil_organic_carbon_g_kg"] + 0.012 * field["clay_pct"] - 0.10 * abs(field["soil_pH"] - 6.6)
            hydrothermal = 0.0062 * seasonal_rainfall_mm + 0.0021 * gdd - 1.65 * vpd_kpa
            n_response = -0.0009 * (nitrogen_kg_ha - 70) ** 2 + 3.2
            terrain_penalty = -0.08 * field["slope_deg"] - 0.0002 * field["elevation_m"]
            latent_canopy = crop_base + cultivar_effect + fertility + hydrothermal + n_response + terrain_penalty + rng.normal(0, 1.1)

            # Create multitemporal reflectance signals that saturate with canopy closure.
            canopy_scaled = 1 / (1 + np.exp(-(latent_canopy - 13) / 3.0))
            june_growth = np.clip(canopy_scaled * rng.normal(0.70, 0.06), 0.22, 0.89)
            july_growth = np.clip(canopy_scaled * rng.normal(0.91, 0.05), 0.30, 0.95)
            aug_growth = np.clip(canopy_scaled * rng.normal(1.03, 0.04), 0.36, 0.97)
            sep_growth = np.clip(canopy_scaled * rng.normal(0.94, 0.06), 0.25, 0.94)

            def make_indices(growth: float, month_shift: float) -> Dict[str, float]:
                red = np.clip(0.24 - 0.13 * growth + rng.normal(0, 0.012), 0.035, 0.25)
                green = np.clip(0.28 - 0.08 * growth + rng.normal(0, 0.011), 0.055, 0.27)
                nir = np.clip(0.35 + 0.39 * growth + rng.normal(0, 0.018), 0.22, 0.89)
                red_edge = np.clip(0.30 + 0.25 * growth + rng.normal(0, 0.013), 0.18, 0.68)
                swir = np.clip(0.31 - 0.11 * growth + 0.055 * vpd_kpa + rng.normal(0, 0.015), 0.08, 0.42)
                blue = np.clip(0.13 - 0.05 * growth + rng.normal(0, 0.007), 0.025, 0.13)
                ndvi = vegetation_index(np.array([nir]), np.array([red]))[0]
                gndvi = vegetation_index(np.array([nir]), np.array([green]))[0]
                ndre = vegetation_index(np.array([nir]), np.array([red_edge]))[0]
                ndmi = vegetation_index(np.array([nir]), np.array([swir]))[0]
                evi = 2.5 * (nir - red) / np.maximum(nir + 6 * red - 7.5 * blue + 1, 1e-6)
                savi = 1.5 * (nir - red) / np.maximum(nir + red + 0.5, 1e-6)
                lst = 28.0 + 3.5 * vpd_kpa - 5.5 * ndmi + month_shift + rng.normal(0, 0.6)
                return {
                    "NDVI": np.clip(ndvi, 0.05, 0.96),
                    "GNDVI": np.clip(gndvi, 0.05, 0.94),
                    "NDRE": np.clip(ndre, 0.02, 0.75),
                    "NDMI": np.clip(ndmi, -0.10, 0.73),
                    "EVI": np.clip(evi, 0.02, 0.92),
                    "SAVI": np.clip(savi, 0.02, 0.92),
                    "LST": lst,
                }

            month_indices = {
                "june": make_indices(june_growth, -1.1),
                "july": make_indices(july_growth, 0.4),
                "august": make_indices(aug_growth, 1.1),
                "september": make_indices(sep_growth, -0.3),
            }
            vi = {f"{idx}_{month}": value
                  for month, values in month_indices.items()
                  for idx, value in values.items()}

            yield_t_dm_ha = (
                1.7
                + 9.2 * vi["NDRE_august"]
                + 7.1 * vi["GNDVI_august"]
                + 2.9 * vi["NDMI_august"]
                + 0.030 * field["soil_organic_carbon_g_kg"]
                + 0.0052 * seasonal_rainfall_mm
                + 0.0013 * gdd
                - 0.90 * vpd_kpa
                + 0.55 * irrigation_index
                + (1.7 if field["crop"] == "Miscanthus" else 0.0)
                + cultivar_effect
                + rng.normal(0, 1.05)
            )
            yield_t_dm_ha = float(np.clip(yield_t_dm_ha, 4.0, 29.5))

            cellulose_pct = np.clip(37.5 + 6.0 * vi["NDRE_august"] - 0.04 * nitrogen_kg_ha + rng.normal(0, 1.1), 31.5, 47.0)
            hemicellulose_pct = np.clip(24.0 + 4.2 * vi["GNDVI_august"] - 0.018 * vpd_kpa + rng.normal(0, 0.9), 18.0, 31.5)
            lignin_pct = np.clip(17.8 + 1.3 * (field["crop"] == "Miscanthus") + 0.05 * vpd_kpa + rng.normal(0, 0.8), 14.0, 23.5)
            lower_heating_value_mj_kg = np.clip(15.2 + 0.033 * cellulose_pct + 0.018 * hemicellulose_pct + 0.055 * lignin_pct + rng.normal(0, 0.16), 15.5, 19.5)

            row = {
                **field,
                "year": year,
                "seasonal_rainfall_mm": np.clip(seasonal_rainfall_mm, 150, 950),
                "growing_degree_days": np.clip(gdd, 1600, 3300),
                "vapor_pressure_deficit_kpa": np.clip(vpd_kpa, 0.65, 2.45),
                "nitrogen_kg_ha": nitrogen_kg_ha,
                "irrigation_index": irrigation_index,
                "yield_t_dm_ha": yield_t_dm_ha,
                "cellulose_pct": cellulose_pct,
                "hemicellulose_pct": hemicellulose_pct,
                "lignin_pct": lignin_pct,
                "lower_heating_value_mj_kg": lower_heating_value_mj_kg,
                "field_season_id": f"{field['field_id']}_{year}",
            }
            row.update(vi)
            rows.append(row)
    df = pd.DataFrame(rows)
    df["estimated_energy_gj_ha"] = df["yield_t_dm_ha"] * 1000 * df["lower_heating_value_mj_kg"] / 1000
    df["field_supply_t_dm"] = df["yield_t_dm_ha"] * df["area_ha"]
    return df


def feature_columns(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """Return numerical and categorical predictors used by the models."""
    categorical = ["region", "crop", "cultivar"]
    exclude = {
        "yield_t_dm_ha",
        "estimated_energy_gj_ha",
        "field_supply_t_dm",
        "field_season_id",
        "field_id",
    }
    numerical = [c for c in df.columns if c not in exclude and c not in categorical and pd.api.types.is_numeric_dtype(df[c])]
    return numerical, categorical


def build_preprocessor(numerical: List[str], categorical: List[str]) -> ColumnTransformer:
    """Create a preprocessing transformer for mixed numerical and categorical data."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_models(preprocessor: ColumnTransformer) -> Dict[str, Pipeline]:
    """Create the model candidates compared in the computational scenario."""
    models = {
        "Linear Regression": LinearRegression(),
        "Elastic Net": ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9], alphas=np.logspace(-3, 1, 20), cv=5, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=220, min_samples_leaf=3, random_state=42, n_jobs=2),
        "Extra Trees": ExtraTreesRegressor(n_estimators=220, min_samples_leaf=2, random_state=42, n_jobs=2),
        "XGBoost": XGBRegressor(
            n_estimators=260,
            max_depth=3,
            learning_rate=0.025,
            subsample=0.88,
            colsample_bytree=0.85,
            objective="reg:squarederror",
            reg_lambda=1.5,
            random_state=42,
            n_jobs=2,
            tree_method="hist",
        ),
        "LightGBM": LGBMRegressor(
            n_estimators=260,
            learning_rate=0.035,
            num_leaves=31,
            subsample=0.88,
            colsample_bytree=0.85,
            min_child_samples=12,
            reg_lambda=1.2,
            random_state=42,
            n_jobs=2,
            verbose=-1,
        ),
    }
    return {name: Pipeline(steps=[("preprocess", preprocessor), ("model", model)]) for name, model in models.items()}


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute evaluation metrics that are relevant for biomass yield prediction."""
    rmse = math.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), 1e-8))) * 100
    nrmse = 100 * rmse / np.mean(y_true)
    bias = float(np.mean(y_pred - y_true))
    return {"RMSE_Mg_DM_ha": rmse, "MAE_Mg_DM_ha": mae, "R2": r2, "MAPE_pct": mape, "nRMSE_pct": nrmse, "Bias_Mg_DM_ha": bias}


def evaluate_models(df: pd.DataFrame, folders: Dict[str, Path]) -> Tuple[Dict[str, Pipeline], pd.DataFrame, pd.DataFrame, pd.DataFrame, List[str], List[str]]:
    """Train the candidate models and evaluate temporal holdout performance."""
    numerical, categorical = feature_columns(df)
    preprocessor = build_preprocessor(numerical, categorical)
    models = build_models(preprocessor)

    train_df = df[df["year"] <= 2022].copy()
    test_df = df[df["year"] == 2023].copy()
    X_train = train_df[numerical + categorical]
    y_train = train_df["yield_t_dm_ha"].values
    X_test = test_df[numerical + categorical]
    y_test = test_df["yield_t_dm_ha"].values

    performance_records = []
    prediction_records = []
    fitted = {}
    for name, pipeline in models.items():
        pipeline.fit(X_train, y_train)
        fitted[name] = pipeline
        pred = pipeline.predict(X_test)
        record = {"Model": name, **metrics(y_test, pred)}
        performance_records.append(record)
        temp = test_df[["field_id", "region", "crop", "cultivar", "year", "latitude", "longitude", "area_ha", "yield_t_dm_ha"]].copy()
        temp["Model"] = name
        temp["Predicted_yield_t_dm_ha"] = pred
        temp["Residual_t_dm_ha"] = temp["yield_t_dm_ha"] - temp["Predicted_yield_t_dm_ha"]
        prediction_records.append(temp)

    performance = pd.DataFrame(performance_records).sort_values("RMSE_Mg_DM_ha")
    predictions = pd.concat(prediction_records, ignore_index=True)
    best_name = performance.iloc[0]["Model"]
    best_predictions = predictions[predictions["Model"] == best_name].copy()

    performance.to_csv(folders["5.1"] / "Table_1_model_performance.csv", index=False)
    with pd.ExcelWriter(folders["5.1"] / "Table_1_model_performance.xlsx", engine="openpyxl") as writer:
        performance.to_excel(writer, index=False, sheet_name="performance")

    # Spatial transferability by region for the best model.
    spatial_records = []
    for region, group in best_predictions.groupby("region"):
        spatial_records.append({"Region": region, **metrics(group["yield_t_dm_ha"].values, group["Predicted_yield_t_dm_ha"].values)})
    spatial_table = pd.DataFrame(spatial_records).sort_values("RMSE_Mg_DM_ha")
    spatial_table.to_csv(folders["5.1"] / "Table_2_spatial_reliability.csv", index=False)
    with pd.ExcelWriter(folders["5.1"] / "Table_2_spatial_reliability.xlsx", engine="openpyxl") as writer:
        spatial_table.to_excel(writer, index=False, sheet_name="spatial_reliability")

    # Figure 1: observed versus predicted yields.
    fig, ax = plt.subplots(figsize=(6.8, 5.6), dpi=180)
    ax.scatter(best_predictions["yield_t_dm_ha"], best_predictions["Predicted_yield_t_dm_ha"], alpha=0.78, s=42)
    lims = [min(best_predictions["yield_t_dm_ha"].min(), best_predictions["Predicted_yield_t_dm_ha"].min()) - 0.8,
            max(best_predictions["yield_t_dm_ha"].max(), best_predictions["Predicted_yield_t_dm_ha"].max()) + 0.8]
    ax.plot(lims, lims, linestyle="--", linewidth=1.2)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Observed biomass yield (Mg DM ha$^{-1}$)")
    ax.set_ylabel("Predicted biomass yield (Mg DM ha$^{-1}$)")
    ax.set_title(f"Temporal holdout performance: {best_name}")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(folders["5.1"] / "Figure_1_observed_vs_predicted.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 2: residual distribution by region.
    fig, ax = plt.subplots(figsize=(7.2, 5.4), dpi=180)
    regions = sorted(best_predictions["region"].unique())
    data = [best_predictions.loc[best_predictions["region"] == r, "Residual_t_dm_ha"].values for r in regions]
    ax.boxplot(data, labels=regions, showmeans=True)
    ax.axhline(0, linestyle="--", linewidth=1.1)
    ax.set_ylabel("Residual (observed - predicted, Mg DM ha$^{-1}$)")
    ax.set_title("Regional residual structure under temporal transfer")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(folders["5.1"] / "Figure_2_regional_residuals.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 3: spatial prediction map.
    fig, ax = plt.subplots(figsize=(7.0, 5.7), dpi=180)
    sc = ax.scatter(best_predictions["longitude"], best_predictions["latitude"],
                    c=best_predictions["Predicted_yield_t_dm_ha"], s=70, alpha=0.85)
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("Predicted yield (Mg DM ha$^{-1}$)")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Spatial distribution of predicted biomass yield")
    ax.grid(alpha=0.18)
    fig.tight_layout()
    fig.savefig(folders["5.1"] / "Figure_3_predicted_yield_map.png", bbox_inches="tight")
    plt.close(fig)

    best_predictions.to_csv(folders["5.1"] / "best_model_temporal_holdout_predictions.csv", index=False)
    return fitted, performance, best_predictions, train_df, numerical, categorical


def conformal_intervals(best_model: Pipeline, train_df: pd.DataFrame, test_df: pd.DataFrame,
                        numerical: List[str], categorical: List[str], folders: Dict[str, Path], alpha: float) -> pd.DataFrame:
    """Estimate split-conformal prediction intervals for temporal holdout predictions."""
    X = train_df[numerical + categorical]
    y = train_df["yield_t_dm_ha"].values
    X_train_core, X_cal, y_train_core, y_cal = train_test_split(X, y, test_size=0.25, random_state=42, stratify=train_df["crop"])

    # Refit a clean clone of the selected pipeline. This avoids contaminating
    # calibration residuals with the observations used to estimate them.
    conformal_model = clone(best_model)
    conformal_model.fit(X_train_core, y_train_core)
    cal_pred = conformal_model.predict(X_cal)
    cal_resid = np.abs(y_cal - cal_pred)
    n_cal = len(cal_resid)
    q_index = min(math.ceil((n_cal + 1) * (1 - alpha)) / n_cal, 1.0)
    q_hat = float(np.quantile(cal_resid, q_index, method="higher"))

    X_test = test_df[numerical + categorical]
    y_test = test_df["yield_t_dm_ha"].values
    pred = conformal_model.predict(X_test)
    lower = pred - q_hat
    upper = pred + q_hat
    coverage = np.mean((y_test >= lower) & (y_test <= upper))
    mean_width = np.mean(upper - lower)

    intervals = test_df[["field_id", "region", "crop", "cultivar", "year", "latitude", "longitude", "area_ha", "yield_t_dm_ha", "lower_heating_value_mj_kg"]].copy()
    intervals["Predicted_yield_t_dm_ha"] = pred
    intervals["Conformal_lower_t_dm_ha"] = lower
    intervals["Conformal_upper_t_dm_ha"] = upper
    intervals["Interval_width_t_dm_ha"] = upper - lower
    intervals["Covered"] = (intervals["yield_t_dm_ha"] >= lower) & (intervals["yield_t_dm_ha"] <= upper)
    intervals["Shortage_probability"] = np.clip(np.mean((pred[:, None] + np.random.default_rng(42).normal(0, np.std(cal_resid), size=(len(pred), 2000))) < CONFIG.shortage_threshold_t_dm_ha, axis=1), 0, 1)
    intervals["Risk_class"] = pd.cut(intervals["Shortage_probability"], bins=[-0.01, 0.25, 0.60, 1.01], labels=["Low", "Moderate", "High"])
    intervals["Risk_adjusted_supply_t_dm"] = intervals["Conformal_lower_t_dm_ha"] * intervals["area_ha"]
    intervals["Expected_supply_t_dm"] = intervals["Predicted_yield_t_dm_ha"] * intervals["area_ha"]
    intervals["Expected_energy_GJ"] = intervals["Expected_supply_t_dm"] * 1000 * intervals["lower_heating_value_mj_kg"] / 1000

    uncertainty_summary = pd.DataFrame([
        {
            "Conformal_method": "Split conformal residual interval",
            "Miscoverage_alpha": alpha,
            "Calibration_samples": n_cal,
            "Residual_quantile_q_hat": q_hat,
            "Temporal_holdout_coverage": coverage,
            "Mean_interval_width_Mg_DM_ha": mean_width,
            "Median_shortage_probability": intervals["Shortage_probability"].median(),
        }
    ])
    uncertainty_summary.to_csv(folders["5.2"] / "Table_3_conformal_uncertainty_summary.csv", index=False)
    intervals.to_csv(folders["5.2"] / "conformal_predictions_and_risk.csv", index=False)
    with pd.ExcelWriter(folders["5.2"] / "Table_3_conformal_uncertainty_summary.xlsx", engine="openpyxl") as writer:
        uncertainty_summary.to_excel(writer, index=False, sheet_name="uncertainty")

    risk_table = intervals.groupby(["region", "crop", "Risk_class"], observed=False).agg(
        Fields=("field_id", "count"),
        Mean_predicted_yield=("Predicted_yield_t_dm_ha", "mean"),
        Mean_shortage_probability=("Shortage_probability", "mean"),
        Expected_supply_t_dm=("Expected_supply_t_dm", "sum"),
        Risk_adjusted_supply_t_dm=("Risk_adjusted_supply_t_dm", "sum"),
    ).reset_index()
    risk_table = risk_table[risk_table["Fields"] > 0].sort_values(["region", "crop", "Risk_class"])
    risk_table.to_csv(folders["5.2"] / "Table_4_risk_by_region_crop.csv", index=False)
    with pd.ExcelWriter(folders["5.2"] / "Table_4_risk_by_region_crop.xlsx", engine="openpyxl") as writer:
        risk_table.to_excel(writer, index=False, sheet_name="risk")

    # Figure 4: conformal intervals for a representative subset.
    subset = intervals.sort_values("Predicted_yield_t_dm_ha").reset_index(drop=True)
    subset = subset.iloc[np.linspace(0, len(subset) - 1, min(60, len(subset))).astype(int)].copy().reset_index(drop=True)
    x = np.arange(len(subset))
    yerr_lower = subset["Predicted_yield_t_dm_ha"].values - subset["Conformal_lower_t_dm_ha"].values
    yerr_upper = subset["Conformal_upper_t_dm_ha"].values - subset["Predicted_yield_t_dm_ha"].values
    fig, ax = plt.subplots(figsize=(8.2, 5.7), dpi=180)
    ax.errorbar(x, subset["Predicted_yield_t_dm_ha"], yerr=[yerr_lower, yerr_upper], fmt="o", markersize=3.5, capsize=2.5, linewidth=0.8)
    ax.scatter(x, subset["yield_t_dm_ha"], marker="x", s=34)
    ax.axhline(CONFIG.shortage_threshold_t_dm_ha, linestyle="--", linewidth=1.1)
    ax.set_xlabel("Representative field-season cases sorted by predicted yield")
    ax.set_ylabel("Biomass yield (Mg DM ha$^{-1}$)")
    ax.set_title("Split-conformal prediction intervals for feedstock planning")
    ax.grid(alpha=0.22)
    fig.tight_layout()
    fig.savefig(folders["5.2"] / "Figure_4_conformal_prediction_intervals.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 5: risk map.
    fig, ax = plt.subplots(figsize=(7.0, 5.7), dpi=180)
    sc = ax.scatter(intervals["longitude"], intervals["latitude"], c=intervals["Shortage_probability"], s=72, alpha=0.88)
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("Shortage probability")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Spatial feedstock-shortage risk under temporal holdout")
    ax.grid(alpha=0.18)
    fig.tight_layout()
    fig.savefig(folders["5.2"] / "Figure_5_shortage_risk_map.png", bbox_inches="tight")
    plt.close(fig)

    return intervals


def explainability_and_decisions(best_model: Pipeline, train_df: pd.DataFrame, intervals: pd.DataFrame,
                                 numerical: List[str], categorical: List[str], folders: Dict[str, Path]) -> None:
    """Generate SHAP-based explanations and decision-priority outputs."""
    X_train = train_df[numerical + categorical]
    y_train = train_df["yield_t_dm_ha"].values
    best_model.fit(X_train, y_train)

    preprocessor = best_model.named_steps["preprocess"]
    model = best_model.named_steps["model"]
    transformed = preprocessor.transform(X_train)
    try:
        feature_names = preprocessor.get_feature_names_out().tolist()
    except Exception:
        feature_names = [f"feature_{i}" for i in range(transformed.shape[1])]

    # SHAP values are computed on a representative subset to keep the run fast and reproducible.
    rng = np.random.default_rng(42)
    subset_idx = rng.choice(np.arange(transformed.shape[0]), size=min(320, transformed.shape[0]), replace=False)
    transformed_subset = transformed[subset_idx]
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(transformed_subset)
    if isinstance(shap_values, list):
        shap_values = shap_values[0]
    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
    shap_table = pd.DataFrame({"Feature": feature_names, "Mean_abs_SHAP": mean_abs_shap})
    shap_table = shap_table.sort_values("Mean_abs_SHAP", ascending=False).head(20)
    shap_table.to_csv(folders["5.3"] / "Table_5_explainability_feature_importance.csv", index=False)
    with pd.ExcelWriter(folders["5.3"] / "Table_5_explainability_feature_importance.xlsx", engine="openpyxl") as writer:
        shap_table.to_excel(writer, index=False, sheet_name="shap_importance")

    fig, ax = plt.subplots(figsize=(7.5, 6.4), dpi=180)
    shap_table_plot = shap_table.sort_values("Mean_abs_SHAP", ascending=True)
    ax.barh(shap_table_plot["Feature"], shap_table_plot["Mean_abs_SHAP"])
    ax.set_xlabel("Mean absolute SHAP value (Mg DM ha$^{-1}$)")
    ax.set_title("Dominant drivers of biomass-yield predictions")
    ax.grid(axis="x", alpha=0.22)
    fig.tight_layout()
    fig.savefig(folders["5.3"] / "Figure_6_shap_feature_importance.png", bbox_inches="tight")
    plt.close(fig)

    # Partial dependence for the most interpretable and agronomically central remote-sensing predictor.
    fig, ax = plt.subplots(figsize=(6.8, 5.3), dpi=180)
    PartialDependenceDisplay.from_estimator(
        best_model,
        X_train,
        features=["NDRE_august"],
        ax=ax,
        kind="average",
        grid_resolution=30,
    )
    ax.set_title("Marginal response of predicted yield to August NDRE")
    fig.tight_layout()
    fig.savefig(folders["5.3"] / "Figure_7_partial_dependence_NDRE_august.png", bbox_inches="tight")
    plt.close(fig)

    # Decision layer: combine expected yield, lower confidence bound, risk, and energy potential.
    decisions = intervals.copy()
    decisions["Yield_security_index"] = (
        0.55 * (decisions["Conformal_lower_t_dm_ha"] / decisions["Conformal_lower_t_dm_ha"].max())
        + 0.25 * (decisions["Expected_energy_GJ"] / decisions["Expected_energy_GJ"].max())
        + 0.20 * (1 - decisions["Shortage_probability"])
    )
    decisions["Harvest_priority"] = pd.qcut(decisions["Yield_security_index"], q=3, labels=["Deferred", "Normal", "Priority"])
    priority_table = decisions.groupby(["region", "crop", "Harvest_priority"], observed=False).agg(
        Fields=("field_id", "count"),
        Mean_security_index=("Yield_security_index", "mean"),
        Expected_supply_t_dm=("Expected_supply_t_dm", "sum"),
        Risk_adjusted_supply_t_dm=("Risk_adjusted_supply_t_dm", "sum"),
        Expected_energy_GJ=("Expected_energy_GJ", "sum"),
    ).reset_index()
    priority_table = priority_table[priority_table["Fields"] > 0].sort_values(["Harvest_priority", "Mean_security_index"], ascending=[False, False])
    priority_table.to_csv(folders["5.3"] / "Table_6_harvest_priority_decisions.csv", index=False)
    with pd.ExcelWriter(folders["5.3"] / "Table_6_harvest_priority_decisions.xlsx", engine="openpyxl") as writer:
        priority_table.to_excel(writer, index=False, sheet_name="harvest_priority")

    fig, ax = plt.subplots(figsize=(7.0, 5.7), dpi=180)
    priority_codes = decisions["Harvest_priority"].cat.codes
    sc = ax.scatter(decisions["longitude"], decisions["latitude"], c=priority_codes, s=72, alpha=0.88)
    cbar = fig.colorbar(sc, ax=ax, ticks=[0, 1, 2])
    cbar.ax.set_yticklabels(["Deferred", "Normal", "Priority"])
    cbar.set_label("Harvest priority class")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Decision-oriented harvest-priority map")
    ax.grid(alpha=0.18)
    fig.tight_layout()
    fig.savefig(folders["5.3"] / "Figure_8_harvest_priority_map.png", bbox_inches="tight")
    plt.close(fig)

    decisions.to_csv(folders["5.3"] / "decision_layer_field_recommendations.csv", index=False)


def save_dataset_and_metadata(df: pd.DataFrame, output_dir: Path) -> None:
    """Save the synthetic dataset and a compact metadata file for reproducibility."""
    df.to_csv(output_dir / "synthetic_biomass_yield_dataset.csv", index=False)
    metadata = {
        "scenario": "Predicting Switchgrass and Miscanthus Biomass Yield for Climate-Smart Bioenergy Planning",
        "records": len(df),
        "fields": df["field_id"].nunique(),
        "years": sorted(df["year"].unique().tolist()),
        "target": "yield_t_dm_ha",
        "unit": "Mg dry matter per hectare",
        "random_seed": CONFIG.random_seed,
        "subfolders": "5.1, 5.2, and 5.3 correspond to the manuscript's Results and Analysis subsections.",
    }
    pd.Series(metadata).to_csv(output_dir / "run_metadata.csv", header=False)


def main() -> None:
    """Execute the full BYPIF scenario."""
    folders = ensure_output_directories(CONFIG.output_dir)
    df = generate_biomass_dataset(CONFIG)
    save_dataset_and_metadata(df, CONFIG.output_dir)
    fitted, performance, best_predictions, train_df, numerical, categorical = evaluate_models(df, folders)
    best_name = performance.iloc[0]["Model"]
    test_df = df[df["year"] == 2023].copy()
    intervals = conformal_intervals(fitted[best_name], train_df, test_df, numerical, categorical, folders, CONFIG.alpha)
    explanatory_model = fitted.get("LightGBM", fitted[best_name])
    explainability_and_decisions(explanatory_model, train_df, intervals, numerical, categorical, folders)

    print("BYPIF computational scenario completed successfully.")
    print(f"Best model: {best_name}")
    print(f"Results written to: {CONFIG.output_dir.resolve()}")


if __name__ == "__main__":
    main()
