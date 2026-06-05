"""ABO3 crystal-system classifier from Materials Project and Shannon radii.

Inputs:
- /environment/data/shannon-radii.json
-/environment/data/ABO3_materials_project.csv

Output:
- /environment/output/result.json
"""
from __future__ import annotations

import ast
import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.preprocessing import LabelEncoder

SEED = 42
BASE_DIR = Path.cwd()
DATA_DIR = BASE_DIR / "environment" / "data"
MATERIALS_CSV_PATH = DATA_DIR / "ABO3_materials_project.csv"
SHANNON_RADII_PATH = DATA_DIR / "shannon-radii.json"
OUTPUT_PATH = BASE_DIR / "environment" / "output" / "result.json"

FEATURES = [
    "formation_energy_per_atom_eV",
    "energy_above_hull_eV",
    "band_gap_eV",
    "density_g_cm3",
    "volume_A3",
    "A_r_crystal",
    "A_r_ionic",
    "B_r_crystal",
    "B_r_ionic",
    "A_coordination_selected",
    "A_charge",
    "B_charge",
    "B_coordination",
    "A_B_crystal_ratio",
    "A_B_ionic_ratio",
    "A_plus_B_ionic_sum",
    "tolerance",
    "octahedral_factor",
]

TARGET_CLASSES = ["Cubic", "Distorted", "Hexagonal"]


def _safe_literal_list(value: Any) -> list[Any]:
    """Convert possible_species from CSV/string/list form into a Python list."""
    if isinstance(value, list):
        return value
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return []
        try:
            parsed = ast.literal_eval(value)
            return parsed if isinstance(parsed, list) else [parsed]
        except (ValueError, SyntaxError):
            return [value]
    return []


def parse_species_string(species: Any) -> tuple[str | None, int | None]:
    """Parse species strings such as 'Al3+', 'O2-', and 'Fe+'."""
    if not isinstance(species, str):
        return None, None
    match = re.match(r"^([A-Z][a-z]?)([0-9]*)([+-]?)$", species.strip())
    if not match:
        return None, None

    element, number_part, sign_part = match.groups()
    if number_part:
        charge = int(number_part)
    elif sign_part in {"+", "-"}:
        charge = 1
    else:
        return element, None

    if sign_part == "-":
        charge *= -1
    return element, charge

def load_abo3_materials() -> pd.DataFrame:
    """Load a cached Materials Project CSV if available; otherwise fetch it."""
    if MATERIALS_CSV_PATH.exists():
        df = pd.read_csv(MATERIALS_CSV_PATH)
        if "possible_species" in df.columns:
            df["possible_species"] = df["possible_species"].apply(_safe_literal_list)
        return df
    else:
        print(os.getcwd())
        raise FileNotFoundError(
            f"Expected CSV file not found at {MATERIALS_CSV_PATH}. "
            "Please provide the CSV file"
        )

def load_shannon_radii() -> pd.DataFrame:
    """Load Shannon radii JSON and normalize it into a table."""
    if not SHANNON_RADII_PATH.exists():
        raise FileNotFoundError(f"Missing required file: {SHANNON_RADII_PATH}")

    radii = json.loads(SHANNON_RADII_PATH.read_text())
    rows: list[dict[str, Any]] = []
    for element, charges in radii.items():
        for charge, coordinations in charges.items():
            for coordination, properties in coordinations.items():
                rows.append(
                    {
                        "Element": element,
                        "Charge": charge,
                        "Coordination": coordination,
                        "r_crystal": properties.get("r_crystal"),
                        "r_ionic": properties.get("r_ionic"),
                        "spin": properties.get("spin"),
                        "remark": properties.get("remark"),
                    }
                )

    radii_df = pd.DataFrame(rows)
    roman_to_int = {
        "I": 1,
        "II": 2,
        "III": 3,
        "IV": 4,
        "V": 5,
        "VI": 6,
        "VII": 7,
        "VIII": 8,
        "IX": 9,
        "X": 10,
        "XI": 11,
        "XII": 12,
    }
    radii_df["Coordination"] = radii_df["Coordination"].apply(
        lambda x: roman_to_int.get(str(x).upper(), x)
    )
    radii_df["Coordination"] = pd.to_numeric(radii_df["Coordination"], errors="coerce")
    radii_df["Charge"] = pd.to_numeric(radii_df["Charge"], errors="coerce")
    radii_df["r_crystal"] = pd.to_numeric(radii_df["r_crystal"], errors="coerce")
    radii_df["r_ionic"] = pd.to_numeric(radii_df["r_ionic"], errors="coerce")
    radii_df = radii_df[radii_df["Coordination"].isin([6, 8, 12])].copy()
    radii_df = radii_df.dropna(subset=["Charge", "Coordination", "r_crystal", "r_ionic"])
    return radii_df


def add_oxidation_states(df: pd.DataFrame) -> pd.DataFrame:
    """Extract A-site and B-site oxidation states from possible_species."""
    df = df.copy()
    df["possible_species"] = df["possible_species"].apply(_safe_literal_list)
    df = df[df["possible_species"].apply(len) > 0].copy()
    df["A_charge"] = np.nan
    df["B_charge"] = np.nan
    df["B_coordination"] = 6

    for idx, row in df.iterrows():
        for species in row["possible_species"]:
            element, charge = parse_species_string(species)
            if element == row["A"]:
                df.at[idx, "A_charge"] = charge
            elif element == row["B"]:
                df.at[idx, "B_charge"] = charge

    return df


def merge_radii(df: pd.DataFrame, radii_df: pd.DataFrame) -> pd.DataFrame:
    """Merge Shannon radii onto ABO3 entries."""
    df = df.copy()

    # B-site: use octahedral coordination VI/6.
    b_radii = radii_df[radii_df["Coordination"] == 6].copy()
    b_radii = b_radii.rename(
        columns={
            "Element": "B",
            "Charge": "B_charge",
            "r_crystal": "B_r_crystal",
            "r_ionic": "B_r_ionic",
        }
    )
    df = df.merge(
        b_radii[["B", "B_charge", "B_r_crystal", "B_r_ionic"]],
        on=["B", "B_charge"],
        how="left",
    )

    # A-site: prefer XII, then VIII, then VI coordination.
    priority = {12: 1, 8: 2, 6: 3}
    a_radii = radii_df.copy()
    a_radii["priority_rank"] = a_radii["Coordination"].map(priority).fillna(999)
    a_radii = a_radii.sort_values(["Element", "Charge", "priority_rank"])
    a_radii = a_radii.drop_duplicates(["Element", "Charge"], keep="first")
    a_radii = a_radii.rename(
        columns={
            "Element": "A",
            "Charge": "A_charge",
            "Coordination": "A_coordination_selected",
            "r_crystal": "A_r_crystal",
            "r_ionic": "A_r_ionic",
        }
    )
    df = df.merge(
        a_radii[
            [
                "A",
                "A_charge",
                "A_coordination_selected",
                "A_r_crystal",
                "A_r_ionic",
            ]
        ],
        on=["A", "A_charge"],
        how="left",
    )

    return df.dropna().copy()


def crystal_system_to_string(value: Any) -> str | None:
    """Normalize Materials Project string crystal-system values."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if hasattr(value, "value"):
        return str(value.value)
    value_str = str(value)
    # Handle enum-like strings such as "CrystalSystem.cubic".
    if "." in value_str:
        value_str = value_str.split(".")[-1]
    return value_str.strip().capitalize()


def build_modeling_table(df: pd.DataFrame, radii_df: pd.DataFrame) -> pd.DataFrame:
    """Engineer tolerance,radius features and map crystal systems."""
    oxygen = radii_df[
        (radii_df["Element"] == "O")
        & (radii_df["Charge"] == -2)
        & (radii_df["Coordination"] == 6)
    ]["r_ionic"]
    r_o = float(oxygen.mean()) if not oxygen.empty else 1.40

    df = df.copy()
    df["tolerance"] = (df["A_r_ionic"] + r_o) / (
        np.sqrt(2) * (df["B_r_ionic"] + r_o)
    )
    df["A_B_crystal_ratio"] = df["A_r_crystal"] / df["B_r_crystal"]
    df["A_B_ionic_ratio"] = df["A_r_ionic"] / df["B_r_ionic"]
    df["A_plus_B_ionic_sum"] = df["A_r_ionic"] + df["B_r_ionic"]
    df["octahedral_factor"] = df["B_r_ionic"] / r_o

    df["crystal_system_str"] = df["crystal_system"].apply(crystal_system_to_string)
    allowed = {"Cubic", "Hexagonal", "Tetragonal", "Orthorhombic", "Rhombohedral"}
    df = df[df["crystal_system_str"].isin(allowed)].copy()
    df["crystal_system_mapped"] = df["crystal_system_str"].replace(
        {
            "Tetragonal": "Distorted",
            "Orthorhombic": "Distorted",
            "Rhombohedral": "Distorted",
        }
    )
    df = df[df["crystal_system_mapped"].isin(TARGET_CLASSES)].copy()
    df = df.dropna(subset=FEATURES + ["crystal_system_mapped"])
    return df


def adaptive_smote(y_train: np.ndarray) -> SMOTE:
    """Create a SMOTE object with k_neighbors small enough for minority classes."""
    counts = pd.Series(y_train).value_counts()
    min_count = int(counts.min())
    if min_count < 2:
        raise RuntimeError(
            "SMOTE requires at least two training samples in every class. "
            f"Observed class counts: {counts.to_dict()}"
        )
    return SMOTE(random_state=SEED, k_neighbors=min(5, min_count - 1))


def train_and_evaluate(df: pd.DataFrame) -> tuple[dict[str, Any], str]:
    """Train LightGBM with SMOTE and return evaluation metrics and report text."""
    X = df[FEATURES].copy()
    y = df["crystal_system_mapped"].copy()

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=0.20,
        random_state=SEED,
        stratify=y_encoded,
    )

    smote = adaptive_smote(y_train)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

    base_model = LGBMClassifier(
        objective="multiclass",
        num_class=len(label_encoder.classes_),
        random_state=SEED,
        n_estimators=500,
        learning_rate=0.05,
        max_depth=-1,
        verbose=-1,
    )

    # Tune on the original training set then fit the selected estimator on the SMOTE-resampled training set.
    parameter_space = {
        "n_estimators": [300, 500, 800, 1000],
        "learning_rate": [0.01, 0.02, 0.03, 0.05],
        "num_leaves": [15, 31, 63],
        "max_depth": [4, 6, 8, -1],
        "min_child_samples": [20, 30, 40, 60],
        "subsample": [0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
        "reg_alpha": [0, 0.1, 0.5, 1.0],
        "reg_lambda": [0, 0.1, 0.5, 1.0],
        "class_weight": [None, "balanced"],
    }
    model = base_model
    search = RandomizedSearchCV(
        estimator=LGBMClassifier(
            objective="multiclass",
            num_class=len(label_encoder.classes_),
            random_state=SEED,
            verbose=-1,
        ),
        param_distributions=parameter_space,
        n_iter=5,
        scoring="accuracy",
        cv=5,
        n_jobs=-1,
        random_state=7,
        refit=True,
        return_train_score=True,
    )
    search.fit(X_train, y_train)
    model = search.best_estimator_
    model.fit(X_train_resampled, y_train_resampled)
    y_pred = model.predict(X_test)

    feature_importances = pd.Series(
        model.feature_importances_, index=FEATURES
    ).sort_values(ascending=False)

    classification_report_text = classification_report(
        y_test,
        y_pred,
        target_names=label_encoder.classes_,
        output_dict=False,
        zero_division=0,
        digits=2,
    )

    result = {
        "top_feature_importances": [
            {"feature": str(feature), "importance": float(importance)}
            for feature, importance in feature_importances.head(3).items()
        ],
        "tuned_model": {
            "classification_report": classification_report(
                y_test,
                y_pred,
                target_names=label_encoder.classes_,
                output_dict=True,
                zero_division=0,
            ),
        },
    }
    return result, classification_report_text


def main() -> None:
    materials_df = load_abo3_materials()
    radii_df = load_shannon_radii()

    charged_df = add_oxidation_states(materials_df)
    merged_df = merge_radii(charged_df, radii_df)
    modeling_df = build_modeling_table(merged_df, radii_df)

    if modeling_df.empty:
        raise RuntimeError("No rows remained after filtering and Shannon-radii merge.")

    result, classification_report_text = train_and_evaluate(modeling_df)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(result, indent=2))

    print("Top 3 most important features:")
    for entry in result["top_feature_importances"]:
        print(f"{entry['feature']}: {entry['importance']:.0f}")
    print()
    print(classification_report_text.strip())


if __name__ == "__main__":
    main()
