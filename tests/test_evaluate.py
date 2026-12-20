import numpy as np
import pandas as pd
import pytest

from src import config
from src.data import drop_missing_target, features_and_target, split_by_country
from src.evaluate import (baseline_metrics, errors_by_country, importance_table,
                          leave_one_country_out, prediction_table, regression_metrics,
                          whatif_grid)
from src.model import build_pipeline
from tests.helpers import make_synthetic_dataset


def fitted_model():
    df, _ = drop_missing_target(make_synthetic_dataset())
    train, test = split_by_country(df)
    X_train, y_train = features_and_target(train)
    return build_pipeline().fit(X_train, y_train), train, test


def test_regression_metrics_known_values():
    metrics = regression_metrics([10, 20, 30], [12, 18, 30])
    assert metrics["mae"] == pytest.approx(4 / 3)
    assert metrics["rmse"] == pytest.approx(np.sqrt(8 / 3))
    assert metrics["r2"] == pytest.approx(1 - 8 / 200)


def test_baseline_predicts_the_training_mean():
    df, _ = drop_missing_target(make_synthetic_dataset())
    train, test = split_by_country(df)
    X_train, y_train = features_and_target(train)
    X_test, y_test = features_and_target(test)
    expected = regression_metrics(y_test, np.full(len(y_test), y_train.mean()))
    assert baseline_metrics(X_train, y_train, X_test, y_test)["mae"] == pytest.approx(expected["mae"])


def test_prediction_table_error_is_predicted_minus_actual():
    model, _, test = fitted_model()
    table = prediction_table(test, model.predict(test[config.FEATURES]))
    assert np.allclose(table["error"], table["predicted"] - table["actual"])
    assert len(table) == len(test)


def test_errors_by_country_sorted_worst_first():
    table = pd.DataFrame({
        "country_code": ["A", "A", "B", "B"], "country_name": ["A", "A", "B", "B"],
        "error": [1.0, -1.0, 5.0, 5.0],
    })
    result = errors_by_country(table)
    assert list(result["country_name"]) == ["B", "A"]
    assert list(result["mae"]) == [5.0, 1.0]


def test_importance_table_lists_every_feature_sorted():
    model, _, test = fitted_model()
    rows = importance_table(model, test[config.FEATURES], test[config.TARGET], repeats=5)
    assert {row["feature"] for row in rows} == set(config.FEATURES)
    values = [row["mae_increase"] for row in rows]
    assert values == sorted(values, reverse=True)


def test_leave_one_country_out_gives_a_prediction_per_row():
    df, _ = drop_missing_target(make_synthetic_dataset(n_countries=6))
    X, y = features_and_target(df)
    predictions = leave_one_country_out(build_pipeline(), X, y, df[config.GROUP_COLUMN])
    assert len(predictions) == len(df)


def test_whatif_grid_size_and_order_match():
    model, train, _ = fitted_model()
    grid = whatif_grid(model, train)
    sizes = [len(grid["grids"][name]) for name in grid["order"]]
    assert len(grid["predictions"]) == int(np.prod(sizes))
    # the first prediction belongs to the first value of every grid
    first_inputs = pd.DataFrame([{name: grid["grids"][name][0] for name in grid["order"]}])[config.FEATURES]
    assert grid["predictions"][0] == pytest.approx(float(model.predict(first_inputs)[0]), abs=0.01)
