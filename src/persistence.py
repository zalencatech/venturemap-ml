"""Saving the trained Pipeline with joblib and proving that it can be loaded again."""

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import sklearn


def save_model(model, path, info_path=None):
    """Write the whole fitted Pipeline (preprocessing + model) to one .joblib file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)

    if info_path is not None:
        info = {
            "saved_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "scikit_learn_version": sklearn.__version__,
            "numpy_version": np.__version__,
            "pipeline_steps": [name for name, _ in model.steps],
            "final_model": type(model.named_steps["model"]).__name__,
            "file": path.name,
        }
        Path(info_path).write_text(json.dumps(info, indent=2), encoding="utf-8")
    return path


def load_model(path):
    return joblib.load(path)


def check_reload(model, path, X):
    """
    Load the file we just saved and compare its predictions with the original model.
    If everything was saved correctly, the two sets of predictions are identical.
    """
    reloaded = load_model(path)
    original = np.asarray(model.predict(X))
    again = np.asarray(reloaded.predict(X))
    return {
        "identical_predictions": bool(np.array_equal(original, again)),
        "max_abs_difference": float(np.max(np.abs(original - again))),
        "rows_checked": int(len(X)),
        "file_size_kb": round(Path(path).stat().st_size / 1024, 1),
    }
