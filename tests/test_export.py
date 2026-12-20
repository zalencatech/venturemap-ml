"""End-to-end run on a small synthetic dataset, then checks of the files it writes."""

import json

import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

from main import run_project
from src import config
from src.export_results import write_json
from tests.helpers import make_synthetic_dataset

SMALL_GRID = [
    {"model": [Ridge()], "model__alpha": [0.1, 1.0]},
    {"model": [RandomForestRegressor(n_estimators=15, random_state=0)], "model__max_depth": [2, 3]},
]


@pytest.fixture(scope="module")
def outputs(tmp_path_factory):
    folder = tmp_path_factory.mktemp("run")
    data_path = folder / "data.csv"
    make_synthetic_dataset(n_countries=15).to_csv(data_path, index=False)
    results = run_project(
        data_path=data_path,
        model_path=folder / "model.joblib",
        model_info_path=folder / "info.json",
        metrics_path=folder / "metrics.json",
        results_path=folder / "results.json",
        param_grid=SMALL_GRID,
        folds=3,
    )
    return folder, results


def test_all_output_files_exist(outputs):
    folder, _ = outputs
    for name in ["model.joblib", "info.json", "metrics.json", "results.json"]:
        assert (folder / name).exists()


def test_results_json_is_valid_and_has_the_sections_the_website_reads(outputs):
    folder, _ = outputs
    data = json.loads((folder / "results.json").read_text())      # fails on NaN or bad JSON
    expected = {"metadata", "dataset", "split", "checklist", "final_model", "search_results",
                "test_predictions", "test_errors_by_country", "feature_importance",
                "leave_one_country_out", "whatif"}
    assert expected <= set(data)
    assert set(data["checklist"]) == {"one_pipeline", "cv_search", "held_out_test", "joblib_reload"}


def test_test_countries_never_appear_in_training(outputs):
    _, results = outputs
    assert set(results["split"]["train_countries"]).isdisjoint(results["split"]["test_countries"])


def test_reload_check_passed(outputs):
    _, results = outputs
    assert results["checklist"]["joblib_reload"]["identical_predictions"] is True


def test_cv_search_counts_are_consistent(outputs):
    _, results = outputs
    search = results["checklist"]["cv_search"]
    assert search["total_fits"] == search["candidates"] * search["folds"]


def test_one_prediction_per_test_row(outputs):
    _, results = outputs
    assert len(results["test_predictions"]) == results["split"]["n_test_rows"]


def test_write_json_refuses_nan(tmp_path):
    with pytest.raises(ValueError):
        write_json({"value": float("nan")}, tmp_path / "bad.json")


def test_website_field_names_match_the_python_config(outputs):
    _, results = outputs
    assert results["metadata"]["features"] == config.FEATURES
