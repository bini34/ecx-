"""Check runtime/artifact compatibility without training or changing project data.

Run with the project's virtual environment from any working directory:
    python scripts/check_environment.py
Only load the repository's trusted joblib artifacts; pickle is executable data.
"""

import importlib
import importlib.metadata
import json
import platform
from pathlib import Path
import sys
import warnings


if __name__ == '__main__' and __package__ in (None, ''):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.paths import PROJECT_ROOT
DEPENDENCIES = {
    "streamlit": "streamlit",
    "plotly": "plotly",
    "pandas": "pandas",
    "numpy": "numpy",
    "scikit-learn": "sklearn",
    "scipy": "scipy",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "openpyxl": "openpyxl",
    "xgboost": "xgboost",
    "joblib": "joblib",
    "pytest": "pytest",
}


def main():
    # Import every direct dependency to catch missing native libraries as well
    # as installed-but-unimportable packages. Never invoke model.fit().
    versions = {}
    for distribution, module in DEPENDENCIES.items():
        importlib.import_module(module)
        versions[distribution] = importlib.metadata.version(distribution)

    import joblib
    import numpy as np
    import pandas as pd
    from sklearn.exceptions import InconsistentVersionWarning

    artifact_dir = PROJECT_ROOT / "models" / "saved"
    # Version mismatches must fail this check, not be silently accepted.
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        metadata = joblib.load(artifact_dir / "model_metadata.joblib")
        rows = pd.read_csv(
            PROJECT_ROOT / "data" / "processed" / "ecx_coffee_features.csv"
        ).tail(5)
        categories = pd.DataFrame(
            metadata["encoder"].transform(rows[metadata["categorical_cols"]]),
            columns=metadata["cat_feature_names"],
            index=rows.index,
        )
        features = pd.concat(
            [rows[metadata["numeric_features"]].fillna(0), categories], axis=1
        )[metadata["feature_cols"]]
        checks = {}
        for name in ("ridge_regression", "random_forest", "xgboost_model"):
            model = joblib.load(artifact_dir / f"{name}.joblib")
            predictions = np.asarray(model.predict(features))
            if predictions.shape != (len(rows),):
                raise ValueError(f"{name}: unexpected prediction shape")
            if not np.isfinite(predictions).all():
                raise ValueError(f"{name}: nonfinite prediction")
            checks[name] = "loaded and predicted 5 rows with finite outputs"

    print(json.dumps({
        "python": platform.python_version(),
        "platform": platform.platform(),
        "executable": sys.executable,
        "isolated_environment": sys.prefix != sys.base_prefix,
        "dependencies": versions,
        "feature_count": len(features.columns),
        "artifacts": checks,
        "scope": "Compatibility smoke check only; no accuracy or causality claim.",
    }, indent=2))


if __name__ == "__main__":
    main()
