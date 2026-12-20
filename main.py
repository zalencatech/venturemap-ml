"""
Runs the whole project:  python main.py

load data -> split by country -> grid search (cross-validation) -> score on the test
countries -> save with joblib -> reload and compare -> write the results for the website
"""

import json
from pathlib import Path

from src import config
from src.data import (describe_split, drop_missing_target, features_and_target,
                      load_dataset, split_by_country)
from src.evaluate import (baseline_metrics, errors_by_country, importance_table,
                          leave_one_country_out, prediction_table, regression_metrics,
                          whatif_grid)
from src.export_results import build_results, write_json
from src.model import build_param_grid, build_pipeline
from src.persistence import check_reload, save_model
from src.train import count_fits, run_search, search_table


def run_project(data_path=None, model_path=None, model_info_path=None,
                metrics_path=None, results_path=None, param_grid=None, folds=None):
    folds = folds or config.CV_FOLDS

    # 1. data
    raw = load_dataset(data_path)
    df, dropped = drop_missing_target(raw)
    train_df, test_df = split_by_country(df)
    X_train, y_train = features_and_target(train_df)
    X_test, y_test = features_and_target(test_df)
    X_all, y_all = features_and_target(df)
    print(f"Rows: {len(raw)} loaded, {dropped} without a target dropped, "
          f"{len(train_df)} train / {len(test_df)} test")

    # 2. one Pipeline + cross-validated search on the training countries only
    pipeline = build_pipeline()
    grid = param_grid if param_grid is not None else build_param_grid()
    search = run_search(pipeline, grid, X_train, y_train, train_df[config.GROUP_COLUMN], folds)
    rows = search_table(search)
    model = search.best_estimator_
    print(f"Best: {rows[0]['model']} {rows[0]['params']}  (CV MAE {rows[0]['cv_mae']:.2f})")

    # 3. one score on the held-out test countries, next to the baseline
    test_predictions = model.predict(X_test)
    test_metrics = regression_metrics(y_test, test_predictions)
    baseline = baseline_metrics(X_train, y_train, X_test, y_test)
    table = prediction_table(test_df, test_predictions)
    print(f"Test MAE {test_metrics['mae']:.2f}  R2 {test_metrics['r2']:.2f}   "
          f"(baseline MAE {baseline['mae']:.2f})")

    # 4. save with joblib and check that the reloaded model predicts the same numbers
    model_path = model_path or config.MODEL_PATH
    model_info_path = model_info_path or config.MODEL_INFO_PATH
    save_model(model, model_path, model_info_path)
    reload_check = check_reload(model, model_path, X_test)
    print(f"Reload check: identical predictions = {reload_check['identical_predictions']}")

    # extra analysis for the website
    importance = importance_table(model, X_test, y_test)
    loco_predictions = leave_one_country_out(model, X_all, y_all, df[config.GROUP_COLUMN])
    loco_table = prediction_table(df, loco_predictions)
    loco_metrics = regression_metrics(y_all, loco_predictions)
    whatif = whatif_grid(model, train_df)

    results = build_results(
        dataset_info={
            "rows_loaded": int(len(raw)),
            "rows_used": int(len(df)),
            "rows_dropped_no_target": int(dropped),
            "countries": int(df[config.GROUP_COLUMN].nunique()),
            "years": [int(df["year"].min()), int(df["year"].max())],
            "missing_feature_values": {
                feature: int(df[feature].isna().sum()) for feature in config.FEATURES
            },
        },
        split_info=describe_split(train_df, test_df),
        model=model,
        search_rows=rows,
        total_fits=count_fits(search, folds),
        folds=folds,
        test_metrics=test_metrics,
        baseline=baseline,
        table=table,
        country_errors=errors_by_country(table),
        importance=importance,
        loco_table=loco_table,
        loco_metrics=loco_metrics,
        reload_check=reload_check,
        whatif=whatif,
    )

    metrics_path = Path(metrics_path or config.METRICS_PATH)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps({
        "final_model": results["final_model"],
        "cv_search": results["checklist"]["cv_search"],
        "leave_one_country_out": results["leave_one_country_out"]["metrics"],
    }, indent=2), encoding="utf-8")
    write_json(results, results_path or config.WEB_RESULTS_PATH)
    print("Results written.")
    return results


if __name__ == "__main__":
    run_project()
