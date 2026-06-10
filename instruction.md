# ABO3 Crystal-System Classifier

Build a multiclass classifier that predicts the crystal-system class of ternary `ABO3` oxide compounds from the cached Materials Project data `ABO3_materials_project-90perc.csv`, Shannon Radii data for elements `shannon-radii.json`, and paper on ABO3 crystal structure characterization `tolerance factor & coordination.pdf` in `/workspace/environment/data/`, defaulting to `/workspace/environment/data`. Do not make network calls. 

Exclude compounds with `Monoclinic`, `Triclinic`, missing, or otherwise unsupported crystal systems; group `Tetragonal`, `Orthorhombic`, and `Rhombohedral` as `Distorted`, alongside final classes `Cubic` and `Hexagonal`.

# Output
Write the required tested output to `OUTPUT_DIR`, defaulting to `/workspace/environment/output`.

The artifact used to check the result is `prediction.csv`. Use the fitted model to predict crystal-system classes for rows in `features.csv` from `/workspace/environment/data/`, then write those predictions to `prediction.csv` in `/workspace/environment/output/`.

`prediction.csv` must be a valid CSV file readable by pandas and must:

- Include a `material_id` column.
- Include a `predicted_class` column.
- Use predicted class labels `Cubic`, `Distorted`, or `Hexagonal`.
- Avoid duplicate `material_id` values.

# Success Criteria
The verifier scores `/workspace/environment/output/prediction.csv` against hidden target labels. To pass, the output must satisfy these criteria:
- `prediction.csv` must include non-empty predictions for at least 75% of supported target rows before precision, recall, and f1-score are computed.
- `Cubic` precision must be greater than `0.98`, recall greater than `0.96`, and `f1-score` greater than `0.97`.
- `Distorted` precision must be greater than `0.92`, recall greater than `0.95`, and `f1-score` greater than `0.94`.
- `Hexagonal` precision must be greater than `0.84`, recall greater than `0.78`, and `f1-score` greater than `0.81`.
These criteria are chosen based on the amount of data for each class (e.g. `Cubic` has more data compared to the rest), quality of the input data, and results from similar research articles. 
