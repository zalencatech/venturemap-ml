import json

import numpy as np

from src import config
from src.data import drop_missing_target, features_and_target
from src.model import build_pipeline
from src.persistence import check_reload, load_model, save_model
from tests.helpers import make_synthetic_dataset


def trained_model(seed=0):
    df, _ = drop_missing_target(make_synthetic_dataset(seed=seed))
    X, y = features_and_target(df)
    return build_pipeline().fit(X, y), X


def test_saved_model_reloads_with_identical_predictions(tmp_path):
    model, X = trained_model()
    path = save_model(model, tmp_path / "model.joblib")
    reloaded = load_model(path)
    assert np.array_equal(model.predict(X), reloaded.predict(X))


def test_check_reload_reports_success(tmp_path):
    model, X = trained_model()
    path = save_model(model, tmp_path / "model.joblib")
    result = check_reload(model, path, X)
    assert result["identical_predictions"] is True
    assert result["max_abs_difference"] == 0.0


def test_check_reload_detects_a_different_model(tmp_path):
    model, X = trained_model(seed=0)
    other_model, _ = trained_model(seed=5)
    path = save_model(other_model, tmp_path / "model.joblib")
    assert check_reload(model, path, X)["identical_predictions"] is False


def test_info_file_describes_the_model(tmp_path):
    model, _ = trained_model()
    info_path = tmp_path / "info.json"
    save_model(model, tmp_path / "model.joblib", info_path)
    info = json.loads(info_path.read_text())
    assert info["pipeline_steps"] == ["preprocess", "model"]
    assert info["final_model"] == "Ridge"
