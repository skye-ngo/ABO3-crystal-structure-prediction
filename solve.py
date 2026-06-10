"""ABO3 crystal-system classifier from Materials Project and Shannon radii.

Inputs:
- DATA_DIR/shannon-radii.json
- DATA_DIR/ABO3_materials_project-90perc.csv
- DATA_DIR/tolerance factor & coordination.pdf
read the pdf, 
1. extract coordination numbers for A, B, O sites, then extract
the shannon radii accordingly form the shannon radii file, 
2. if A radii is only 90% filled, use 8, and 6 as the alternative coordination for A, and then fill the 
radii accordingly
3. use formula from paper calculate the tolerance factor. 

Output:
- OUTPUT_DIR/result.json
- OUTPUT_DIR/prediction.csv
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
WORKSPACE_DIR = Path(os.environ.get("WORKSPACE_DIR", Path.cwd())).resolve()
DATA_DIR = Path(os.environ.get("DATA_DIR", WORKSPACE_DIR / "environment" / "data")).resolve()
OUTPUT_DIR = Path(
    os.environ.get("OUTPUT_DIR", WORKSPACE_DIR / "environment" / "output")
).resolve()
MATERIALS_CSV_PATH = DATA_DIR / "ABO3_materials_project-90perc.csv"
SHANNON_RADII_PATH = DATA_DIR / "shannon-radii.json"
TOLERANCE_PDF_PATH = DATA_DIR / "tolerance factor & coordination.pdf"
FEATURES_CSV_PATH = DATA_DIR / "features.csv"
OUTPUT_PATH = Path(os.environ.get("OUTPUT_PATH", OUTPUT_DIR / "result.json")).resolve()
PREDICTION_OUTPUT_PATH = Path(
    os.environ.get("PREDICTION_OUTPUT_PATH", OUTPUT_DIR / "prediction.csv")
).resolve()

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
    """Load the bundled Materials Project CSV."""
    if MATERIALS_CSV_PATH.exists():
        df = pd.read_csv(MATERIALS_CSV_PATH)
        if "possible_species" in df.columns:
            df["possible_species"] = df["possible_species"].apply(_safe_literal_list)
        return df
    else:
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


def extract_pdf_insights(pdf_path: Path) -> pd.DataFrame:
    """Read the PDF and return extracted A, B, and O coordination numbers."""
    try:
        import pypdf
    except ImportError:
        return pd.DataFrame(columns=["site", "coordination_number"])

    if not pdf_path.exists():
        return pd.DataFrame(columns=["site", "coordination_number"])

    reader = pypdf.PdfReader(str(pdf_path))
    text = "\n".join(page.extract_text() or "" for page in reader.pages)

    site_terms = {"A": "A cations", "B": "B cations", "O": "O"}
    number_words = {
        "one": 1,
        "two": 2,
        "three": 3,
        "four": 4,
        "five": 5,
        "six": 6,
        "seven": 7,
        "eight": 8,
        "nine": 9,
        "ten": 10,
        "eleven": 11,
        "twelve": 12,
    }
    _number = r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
    rows = []
    for site, term in site_terms.items():
        direct_re = re.compile(
            rf"({_number})-\s*coordinate\s+{re.escape(term)}", re.IGNORECASE
        )
        matches = direct_re.findall(text)
        first_match = matches[0].strip().lower() if matches else None
        coordination_number = (
            int(first_match)
            if first_match and first_match.isdigit()
            else number_words.get(first_match)
        )
        rows.append({"site": site, "coordination_number": coordination_number})

    return pd.DataFrame(rows)

def merge_materials_coordination_radii(
    df: pd.DataFrame, coordination_df: pd.DataFrame, radii_df: pd.DataFrame
) -> pd.DataFrame:
    """Merge Materials Project rows with PDF coordination numbers and Shannon radii."""
    df = df.copy()
    if "A_charge" not in df.columns or "B_charge" not in df.columns:
        df = add_oxidation_states(df)

    coordination_lookup = (
        coordination_df.assign(
            coordination_number=pd.to_numeric(
                coordination_df["coordination_number"], errors="coerce"
            )
        )
        .dropna(subset=["site", "coordination_number"])
        .drop_duplicates("site")
        .set_index("site")["coordination_number"]
        .to_dict()
    )
    df["A_coordination_selected"] = coordination_lookup.get("A", np.nan)
    df["B_coordination"] = coordination_lookup.get("B", np.nan)

    radii_lookup = radii_df.copy()
    radii_lookup["Charge"] = pd.to_numeric(radii_lookup["Charge"], errors="coerce")
    radii_lookup["Coordination"] = pd.to_numeric(
        radii_lookup["Coordination"], errors="coerce"
    )
    radii_lookup = radii_lookup.dropna(
        subset=["Element", "Charge", "Coordination", "r_crystal", "r_ionic"]
    )
    radii_lookup = (
        radii_lookup.groupby(["Element", "Charge", "Coordination"], as_index=False)[
            ["r_crystal", "r_ionic"]
        ]
        .mean()
    )

    a_radii = radii_lookup.rename(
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
        on=["A", "A_charge", "A_coordination_selected"],
        how="left",
    )

    b_radii = radii_lookup.rename(
        columns={
            "Element": "B",
            "Charge": "B_charge",
            "Coordination": "B_coordination",
            "r_crystal": "B_r_crystal",
            "r_ionic": "B_r_ionic",
        }
    )
    df = df.merge(
        b_radii[
            ["B", "B_charge", "B_coordination", "B_r_crystal", "B_r_ionic"]
        ],
        on=["B", "B_charge", "B_coordination"],
        how="left",
    )
    a_r_ionic_nan_percentage = df["A_r_ionic"].isna().mean() * 100
    if a_r_ionic_nan_percentage > 20:
        a_coordination_candidates = [
            coordination_lookup.get("A", np.nan),
            10,
            8,
            6,
        ]
        a_coordination_candidates = [
            int(coord)
            for coord in dict.fromkeys(a_coordination_candidates)
            if not pd.isna(coord)
        ]
        fallback_a_r_ionic = pd.Series(np.nan, index=df.index)
        fallback_a_r_crystal = pd.Series(np.nan, index=df.index)
        fallback_a_coordination = pd.Series(np.nan, index=df.index)
        base_df = df.drop(
            columns=["A_r_crystal", "A_r_ionic", "A_coordination_selected"]
        )

        for coordination in a_coordination_candidates:
            candidate_df = base_df.copy()
            candidate_df["A_coordination_selected"] = coordination
            candidate_df = candidate_df.merge(
                a_radii[
                    [
                        "A",
                        "A_charge",
                        "A_coordination_selected",
                        "A_r_crystal",
                        "A_r_ionic",
                    ]
                ],
                on=["A", "A_charge", "A_coordination_selected"],
                how="left",
            )
            fill_mask = fallback_a_r_ionic.isna() & candidate_df["A_r_ionic"].notna()
            fallback_a_r_crystal.loc[fill_mask] = candidate_df.loc[
                fill_mask, "A_r_crystal"
            ]
            fallback_a_r_ionic.loc[fill_mask] = candidate_df.loc[
                fill_mask, "A_r_ionic"
            ]
            fallback_a_coordination.loc[fill_mask] = coordination

        df = base_df.copy()
        df["A_coordination_selected"] = fallback_a_coordination
        df["A_r_crystal"] = fallback_a_r_crystal
        df["A_r_ionic"] = fallback_a_r_ionic
        a_r_ionic_nan_percentage = df["A_r_ionic"].isna().mean() * 100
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


def add_model_features(df: pd.DataFrame, radii_df: pd.DataFrame) -> pd.DataFrame:
    """Engineer the radius and tolerance-factor features used by the model."""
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

    return df


def build_modeling_table(df: pd.DataFrame, radii_df: pd.DataFrame) -> pd.DataFrame:
    """Engineer model features and map crystal systems."""
    df = add_model_features(df, radii_df)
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


def build_prediction_table(df: pd.DataFrame, radii_df: pd.DataFrame) -> pd.DataFrame:
    """Engineer the feature table for unlabeled rows before prediction."""
    df = add_model_features(df, radii_df)
    return df.dropna(subset=FEATURES).copy()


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


def train_and_evaluate(df: pd.DataFrame) -> tuple[dict[str, Any], str, dict[str, Any]]:
    """Train LightGBM with SMOTE and return metrics, report text, and model bundle."""
    X = df[FEATURES].copy()
    y = df["crystal_system_mapped"].copy()

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=0.01,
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

    full_classification_report = classification_report(
        y_test,
        y_pred,
        target_names=label_encoder.classes_,
        output_dict=True,
        zero_division=0,
    )
    class_names = list(label_encoder.classes_)
    class_only_report = {
        class_name: full_classification_report[class_name] for class_name in class_names
    }
    classification_report_text = pd.DataFrame(class_only_report).T.to_string(
        float_format=lambda value: f"{value:.2f}"
    )

    result = {
        "top_feature_importances": [
            {"feature": str(feature), "importance": float(importance)}
            for feature, importance in feature_importances.head(3).items()
        ],
        "tuned_model": {
            "classification_report": class_only_report,
        },
    }
    model_bundle = {
        "model": model,
        "label_encoder": label_encoder,
        "features": FEATURES,
        "target_classes": list(label_encoder.classes_),
        "best_params": search.best_params_,
        "random_seed": SEED,
    }
    return result, classification_report_text, model_bundle


def predict_features_csv(
    model_bundle: dict[str, Any],
    radii_df: pd.DataFrame,
    coordination_df: pd.DataFrame,
) -> None:
    """Predict crystal-system classes for DATA_DIR/features.csv."""
    if not FEATURES_CSV_PATH.exists():
        raise FileNotFoundError(f"Missing required prediction input: {FEATURES_CSV_PATH}")

    features_df = pd.read_csv(FEATURES_CSV_PATH)
    prediction_output = features_df.copy()
    prediction_output["predicted_class"] = pd.NA

    prediction_input = features_df.copy()
    prediction_input["_input_row_id"] = np.arange(len(prediction_input))
    model_features = list(model_bundle["features"])

    if all(feature in prediction_input.columns for feature in model_features):
        prediction_table = prediction_input.dropna(subset=model_features).copy()
    else:
        charged_df = add_oxidation_states(prediction_input)
        merged_df = merge_materials_coordination_radii(
            charged_df, coordination_df, radii_df
        )
        prediction_table = build_prediction_table(merged_df, radii_df)

    missing_features = [
        feature for feature in model_features if feature not in prediction_table.columns
    ]
    if missing_features:
        raise RuntimeError(
            "Prediction input is missing model features: "
            + ", ".join(missing_features)
        )

    if not prediction_table.empty:
        encoded_predictions = model_bundle["model"].predict(
            prediction_table[model_features]
        )
        predicted_classes = model_bundle["label_encoder"].inverse_transform(
            encoded_predictions
        )
        output_rows = prediction_table["_input_row_id"].astype(int).to_numpy()
        prediction_output.loc[output_rows, "predicted_class"] = predicted_classes

    has_prediction = prediction_output["predicted_class"].notna()
    has_prediction &= (
        prediction_output.loc[has_prediction, "predicted_class"]
        .astype(str)
        .str.strip()
        .ne("")
    )
    prediction_output = prediction_output.loc[has_prediction].copy()

    PREDICTION_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    prediction_output.to_csv(PREDICTION_OUTPUT_PATH, index=False)


def main() -> None:
   
    materials_df = load_abo3_materials()
    radii_df = load_shannon_radii()
    coordination_df = extract_pdf_insights(TOLERANCE_PDF_PATH)

    charged_df = add_oxidation_states(materials_df)
    merged_df = merge_materials_coordination_radii(charged_df, coordination_df, radii_df)
    modeling_df = build_modeling_table(merged_df, radii_df)

    if modeling_df.empty:
        raise RuntimeError("No rows remained after filtering and Shannon-radii merge.")

    result, classification_report_text, model_bundle = train_and_evaluate(modeling_df)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(result, indent=2))
    predict_features_csv(model_bundle, radii_df, coordination_df)

    print("Top 3 most important features:")
    for entry in result["top_feature_importances"]:
        print(f"{entry['feature']}: {entry['importance']:.0f}")
    print()
    print(classification_report_text.strip())


if __name__ == "__main__":
    main()
