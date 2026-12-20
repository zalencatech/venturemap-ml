"""Collects every result into one JSON file that the website reads."""

import json
from datetime import datetime, timezone
from pathlib import Path

import sklearn

from src import config


def _round(value, digits=3):
    return None if value is None else round(float(value), digits)


def build_results(*, dataset_info, split_info, model, search_rows, total_fits, folds,
                  test_metrics, baseline, table, country_errors, importance,
                  loco_table, loco_metrics, reload_check, whatif):
    """Assemble the dictionary that is written to JSON. Only values computed by the pipeline go in."""
    best = search_rows[0]
    preprocess = model.named_steps["preprocess"]

    return {
        "metadata": {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "scikit_learn_version": sklearn.__version__,
            "target": config.TARGET,
            "features": config.FEATURES,
            "feature_labels": config.FEATURE_LABELS,
            "data_source": "World Bank WDI via our VentureMap ETL pipeline (project 1)",
        },
        "dataset": dataset_info,
        "split": split_info,
        "checklist": {
            "one_pipeline": {
                "steps": [name for name, _ in model.steps],
                "preprocessing_branches": [name for name, _, _ in preprocess.transformers_],
                "final_model": type(model.named_steps["model"]).__name__,
            },
            "cv_search": {
                "cv": "GroupKFold by country",
                "folds": folds,
                "candidates": len(search_rows),
                "total_fits": total_fits,
                "scoring": "MAE (selection), R2 (recorded)",
                "best_params": best["params"],
                "best_cv_mae": _round(best["cv_mae"]),
            },
            "held_out_test": {
                "n_rows": split_info["n_test_rows"],
                "countries": split_info["test_countries"],
                "mae": _round(test_metrics["mae"]),
            },
            "joblib_reload": reload_check,
        },
        "final_model": {
            "name": type(model.named_steps["model"]).__name__,
            "params": best["params"],
            "test": {key: _round(value) for key, value in test_metrics.items()},
            "baseline_test": {key: _round(value) for key, value in baseline.items()},
        },
        "search_results": [
            {**row, "cv_mae": _round(row["cv_mae"]), "cv_mae_std": _round(row["cv_mae_std"]), "cv_r2": _round(row["cv_r2"])}
            for row in search_rows
        ],
        "test_predictions": [
            {
                "country_code": row.country_code,
                "country_name": row.country_name,
                "year": int(row.year),
                "actual": _round(row.actual, 2),
                "predicted": _round(row.predicted, 2),
            }
            for row in table.itertuples()
        ],
        "test_errors_by_country": [
            {"country": row.country_name, "mae": _round(row.mae, 2), "rows": int(row.rows)}
            for row in country_errors.itertuples()
        ],
        "feature_importance": [
            {**row, "mae_increase": _round(row["mae_increase"]), "std": _round(row["std"])}
            for row in importance
        ],
        "leave_one_country_out": {
            "metrics": {key: _round(value) for key, value in loco_metrics.items()},
            "predictions": [
                {
                    "country_code": row.country_code,
                    "country_name": row.country_name,
                    "year": int(row.year),
                    "actual": _round(row.actual, 2),
                    "predicted": _round(row.predicted, 2),
                }
                for row in loco_table.itertuples()
            ],
        },
        "whatif": whatif,
    }


def write_json(data, path):
    """allow_nan=False raises an error instead of writing invalid JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=1, allow_nan=False)
    return path
