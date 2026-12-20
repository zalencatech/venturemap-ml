"""Scoring the final model: test metrics, baseline, importance and what-if predictions."""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict

from src import config


def regression_metrics(y_true, y_pred):
    """MAE and RMSE are in percentage points of internet use; R squared is unit-free."""
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def baseline_metrics(X_train, y_train, X_test, y_test):
    """
    The simplest possible model: always predict the average internet use of the training
    countries. A real model is only useful if it beats this.
    """
    baseline = DummyRegressor(strategy="mean").fit(X_train, y_train)
    return regression_metrics(y_test, baseline.predict(X_test))


def prediction_table(df, y_pred):
    """Actual vs predicted value for every row of df."""
    table = df[config.ID_COLUMNS].copy()
    table["actual"] = df[config.TARGET].to_numpy()
    table["predicted"] = np.asarray(y_pred)
    table["error"] = table["predicted"] - table["actual"]
    return table.reset_index(drop=True)


def errors_by_country(table):
    """Mean absolute error per country, worst first."""
    grouped = table.assign(abs_error=table["error"].abs()).groupby(["country_code", "country_name"])
    result = grouped.agg(mae=("abs_error", "mean"), rows=("abs_error", "size")).reset_index()
    return result.sort_values("mae", ascending=False).reset_index(drop=True)


def importance_table(model, X_test, y_test, repeats=30):
    """
    Permutation importance on the test set: shuffle one feature at a time and see how much
    the error grows. A bigger increase means the model relies more on that feature.
    """
    result = permutation_importance(
        model, X_test, y_test,
        scoring="neg_mean_absolute_error",
        n_repeats=repeats,
        random_state=config.RANDOM_STATE,
    )
    rows = []
    for i, feature in enumerate(X_test.columns):
        rows.append({
            "feature": feature,
            "label": config.FEATURE_LABELS.get(feature, feature),
            "mae_increase": float(result.importances_mean[i]),
            "std": float(result.importances_std[i]),
        })
    return sorted(rows, key=lambda row: row["mae_increase"], reverse=True)


def leave_one_country_out(model, X, y, groups):
    """
    Robustness check: predict every country with a model trained on the other 24.
    The settings (hyperparameters) were already chosen using the training countries only.
    """
    predictions = cross_val_predict(clone(model), X, y, groups=groups, cv=LeaveOneGroupOut())
    return predictions


def whatif_grid(model, reference_df):
    """
    Predictions of the final model on a grid of inputs, for the website's what-if explorer.
    GDP per capita and year take many values; growth and inflation take five typical values
    (10th to 90th percentile of the data). Nothing is estimated here: every number is the
    model's own output.
    """
    gdp_low, gdp_high = reference_df["gdp_per_capita_usd"].quantile([0.05, 0.95])
    grids = {
        "gdp_per_capita_usd": [float(round(v, -2)) for v in np.geomspace(gdp_low, gdp_high, 24)],
        "year": sorted(int(y) for y in reference_df["year"].unique()),
        "gdp_growth_pct": [float(round(v, 1)) for v in reference_df["gdp_growth_pct"].quantile([0.1, 0.25, 0.5, 0.75, 0.9])],
        "inflation_pct": [float(round(v, 1)) for v in reference_df["inflation_pct"].quantile([0.1, 0.25, 0.5, 0.75, 0.9])],
    }

    # the order of the nested loops must match how the website reads the flat list
    rows = [
        {"gdp_per_capita_usd": g, "year": y, "gdp_growth_pct": gr, "inflation_pct": inf}
        for g in grids["gdp_per_capita_usd"]
        for y in grids["year"]
        for gr in grids["gdp_growth_pct"]
        for inf in grids["inflation_pct"]
    ]
    frame = pd.DataFrame(rows)[config.FEATURES]
    predictions = model.predict(frame)
    return {
        "order": ["gdp_per_capita_usd", "year", "gdp_growth_pct", "inflation_pct"],
        "grids": grids,
        "predictions": [round(float(p), 2) for p in predictions],
    }
