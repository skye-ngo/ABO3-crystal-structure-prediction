# Summary Statistics for a Sampled Signal

Build a multiclass classifier that predicts the crystal-system class of ternary "ABO3" oxide compounds using Materials Project summary data and Shannon ionic-radius data. The target classes are:
   - "Cubic"
   - "Hexagonal" 
   - "Distorted", defined as the grouped class for "Trteagonal", "Orthorhombic" and "Rhombohedral"

Compounds with "Monoclinic", "Triclinic", missing or otherwise unsupported crystal systems must be excluded. The model must use "LightGBM" with "SMOTE" oversampling. 

## Inputs

- no network call because it requires API and authentication. Load it directly from disk:

- "ABO3_materials_project.csv" - data from from Materials Projects for all ABO3 compounds. This data is obtained with Materials Project API key for query of all ternary oxygen-containing compounds, then filter locally to exact "ABO3" stoichiometry.

- "shannon-radii.json"  - Shannon radii data organized by element, oxidation state, and coordination number.


## Task
1. Install and import the required packages:
   - "panda"
   - "numpy"
   - "scikit-learn"
   - "lightgbm"
   - "imbalanced-learn"
   - "mp-api"
   - "matplotlib"
   - "seaborn"

2. Pull candidate compounds' information from Materials Project from "ABO3_materials_project.csv".
   - In this data file, A and B are defined for each compound. 
   
3. Extract oxidation-state features from "possible_species" and set coordination:
   - Parse species strings such as "Al3+", "O2-".
   - Add "A_charge" and "B_charge" columns.
   - Use the feed data’s existing A and B element-symbol columns to assign A_charge and B_charge from possible_species.
   - Drop compounds where "possible_species" is empty
   - Set "B_coordination = 6".

4. Read and flatten "shannon-radii.json":
   - Convert the nested JSON into a table with columns:
      - "Element"
      - "Charge"
      - "Coordination"
      - "r_crystal"
      - "r_ionic"
      - "spin"
      - "remark"
   - Convert Roman coordination labels to integers using:
      -'I': 1, 'II': 2, 'III': 3, 'IV': 4, 'V': 5, 'VI': 6, 'VII': 7, 'VIII': 8,
       'IX': 9, 'X': 10, 'XI': 11, 'XII': 12
   - Convert "Coordination" and "Charge" to numeric values.
   - Keep only Shannon radii entries with coordination number "6", "8" or "12".
   
5. Merge Shannon radii into the "ABO3" compound table:
   - For "B", merge by "B" element and "B_charge", using only coordination "6".
   - Add
      - "B_r_crystal"
      - "B_r_ionic"
   - For "A", merge by "A" element and "A_charge" using this coordination priority:
      1. coordination "12"
      2. coordination "8"
      3. coordination "6"
   - Add
      - "A_r_crystal"
      - "A_r_ionic"
      - "A_coordination_selected"
   - Drop rows with missing values after the merge.

6. Compute the radius-derived features
   - Find the oxygen ionic radius "R_O" from the Shannon radii table using: 
      - "Element == "O""
      - "Charge == -2"
      - "Coordination == 6"
   - If multiple matching oxygen radii are present, use their arithmetic mean.
   - If no matching oxygen radius is found, use "R_O =1.40" Angstrom.
   - Compute:
      - tolerance = (A_r_ionic + R_O) / (np.sqrt(2) * (B_r_ionic + R_O))
      - A_B_crystal_ratio = A_r_crystal / B_r_crystal
      - A_B_ionic_ratio = A_r_ionic / B_r_ionic
      - A_plus_B_ionic_sum = A_r_ionic + B_r_ionic
      - octahedral_factor = B_r_ionic / R_O

7. Build the target variables:
   - Convert "crystal_system" values to strings
   - Keep only:
      - "Cubic"
      - "Hexagonal"
      - "Tetragonal"
      - "Orthorhombic"
      - "Rhombohedral"
   - Map:
      - "Tetragonal" to "Distorted"
      - "Orthorhombic" to "Distorted"
      - "Rhombohedral" to "Distorted"
   - Keep only final classes "Cubic", "Hexagonal", "Distorted"
   - Dropping all other crystal systems, including "Monoclinic", and "Triclinic".

8. Train a multiclass classifier using exactly these feature columns:
features = [
    'formation_energy_per_atom_eV',
    'energy_above_hull_eV',
    'band_gap_eV',
    'density_g_cm3',
    'volume_A3',
    'A_r_crystal',
    'A_r_ionic',
    'B_r_crystal',
    'B_r_ionic',
    'A_coordination_selected',
    'A_charge',
    'B_charge',
    'B_coordination',   
    'A_B_crystal_ratio',
    'A_B_ionic_ratio',
    'A_plus_B_ionic_sum',
    'tolerance',
    'octahedral_factor']
   
   Before modeling, drop rows with missing values in these feature column.
9. Encode the three classes'labels  with "sklearn.preprocessing.LabelEncoder" for target variable.
10. Split dataset with:
      - the label encoded target variable
      - 80% train data, 20% test data
      - random_state = 42
      - stratify = the label encoded target variable

11. Apply SMOTE only to the training split with random_state = 42

12. Fit a baseline LightGBM model with objective='multiclass', num_class= 3, random_state=42,n_estimators=500, learning_rate=0.05, max_depth=-1

13. Tune the model using "RandomizedSearchCV" with 
   - the following input
    estimator=lgb_estimator_tuned,
    param_distributions=parameters,
    n_iter=5,
    scoring="accuracy",
    cv=5,
    n_jobs=-1,
    random_state=7,
    refit=True,
    return_train_score=True

   - with parameters = [
    "n_estimators": [300, 500, 800, 1000],
    "learning_rate": [0.01, 0.02, 0.03, 0.05],
    "num_leaves": [15, 31, 63],
    "max_depth": [4, 6, 8, -1],
    "min_child_samples": [20, 30, 40, 60],
    "subsample": [0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
    "reg_alpha": [0, 0.1, 0.5, 1.0],
    "reg_lambda": [0, 0.1, 0.5, 1.0],
    "class_weight": [None, "balanced"]]

14. Evaluate the tuned model on untouched test set.

Use a seed of `42` for every non-deterministic step.

## Output

Only output the results of tuned model. 
Write the final result to "/environment/output/result.json" as a single JSON object with exactly these fields from the tuned model:

```json
{
  "top_feature_importances": [
    {
      "feature": "<feature_name>",
      "importance": 0.0
    }
  ],

  "tuned_model": {
    "classification_report": {
      "Cubic": {
        "precision": 0.0,
        "recall": 0.0,
        "f1-score": 0.0,
        "support": 0.0
      },
      "Distorted": {
        "precision": 0.0,
        "recall": 0.0,
        "f1-score": 0.0,
        "support": 0.0
      },
      "Hexagonal": {
        "precision": 0.0,
        "recall": 0.0,
        "f1-score": 0.0,
        "support": 0.0
      },
      "accuracy": 0.0,
      "macro avg": {
        "precision": 0.0,
        "recall": 0.0,
        "f1-score": 0.0,
        "support": 0.0
      },
      "weighted avg": {
        "precision": 0.0,
        "recall": 0.0,
        "f1-score": 0.0,
        "support": 0.0
      }
    }
  }
}
```
- with "precision" measures the accuracy positive predictions, "recall" measures percentage of positives found, "f1-score" measures harmonic mean of "precision" and "recall" and works well with imbalanced data.
- The "top_feature_importances" list must contain only the top 3 most important features, ordered from highest to lowest importance.

Also print only:
- The top 3 most important features.
- The classification report of tuned model.
## Constraints

- Python 3 only.
- Use "LightGBM"; do not substitute Random forest, Logistic Regression, XGBoost, CatBoost, or another model.
- Use "SMOTE" on the training data set only. Do not apply SMOTE before the train/test split.
- Use 'random_state=42" for train/test split, SMOTE, and the baseline LightGBM model.
- Use "random_state =7" for "RandomizeSearchCV".
- Use "cv=5" and "scoring=accuracy" for hyperparameter tuning.
- Do not include "Monoclinic" or "Triclinic" compounds in the modeling dataset. 
- Do not train on rows without Shannon radii after the radii merge.
- Do not hard-code class labels by integer index. Use "LabelEncoder.classes_" to recover the class names. 
- The final JSON must be valid and must contain exactly the fields listed in the output section.

## Notes on common failure modes

- "possible_species" can be empty; those rows must be removed before extracting oxidation states
- Shannon coordination values maybe Roman numberal; they must be converted before filtering by coordination number.
- "Charge" values from the Shannon radii JSON may load as strings, convert them to numeric before merging.
- For the "A" site, coordination "12" should be preferred when available, then "8", then "6".
- For the "B" site, use only coordination "6".
- SMOTE must not see the test set.
- Materials Project may return multiple structures for the same formula. Treat each "material_id" as a separate entry unless explicitly instructed otherwise. 
