"""Checks the cleaning and split behave the way the rest of the repo assumes."""

import numpy as np
import pandas as pd
import pytest

from src.preprocessing import FEATURES, clean_and_engineer_features, prepare_data_splits

COLUMNS = [
    "obj_ID", "alpha", "delta", "u", "g", "r", "i", "z",
    "run_ID", "rerun_ID", "cam_col", "field_ID", "spec_obj_ID",
    "class", "redshift", "plate", "MJD", "fiber_ID",
]


def make_frame(rows=300, seed=0):
    rng = np.random.default_rng(seed)
    data = pd.DataFrame(rng.uniform(10, 25, size=(rows, len(COLUMNS))), columns=COLUMNS)
    data["class"] = np.tile(["GALAXY", "QSO", "STAR"], rows // 3 + 1)[:rows]
    data["redshift"] = rng.uniform(0, 2, size=rows)
    return data


def test_fault_rows_are_dropped():
    data = make_frame(rows=6)
    data.loc[2, "u"] = -9999
    data.loc[4, "z"] = -9999
    assert len(clean_and_engineer_features(data)) == 4


def test_colour_indices_are_differences_of_bands():
    data = make_frame(rows=3)
    clean = clean_and_engineer_features(data)
    for left, right in [("u", "g"), ("g", "r"), ("r", "i"), ("i", "z")]:
        expected = data[f"{left}"] - data[f"{right}"]
        assert np.allclose(clean[f"{left}_{right}"], expected)


def test_only_model_columns_survive():
    clean = clean_and_engineer_features(make_frame(rows=9))
    assert set(clean.columns) == set(FEATURES) | {"class"}
    # Selecting by label puts the columns back in the order the model expects.
    assert list(clean[FEATURES].columns) == FEATURES


def test_split_is_stratified_and_train_only_scaling():
    X_train, X_test, y_train, y_test, scaler, encoder = prepare_data_splits(
        clean_and_engineer_features(make_frame(rows=300))
    )
    assert X_train.shape == (240, len(FEATURES))
    assert X_test.shape == (60, len(FEATURES))
    assert len(y_train) == 240 and len(y_test) == 60
    assert list(encoder.classes_) == ["GALAXY", "QSO", "STAR"]
    # The scaler is fitted on the training rows, so they come out centred.
    assert np.allclose(X_train.mean(axis=0), 0, atol=1e-9)
    assert not np.allclose(X_test.mean(axis=0), 0, atol=1e-9)


def test_split_keeps_class_proportions():
    _, _, y_train, y_test, _, _ = prepare_data_splits(clean_and_engineer_features(make_frame(rows=300)))
    for label in (0, 1, 2):
        in_train = (y_train == label).sum()
        in_test = (y_test == label).sum()
        assert pytest.approx(0.8, abs=0.03) == in_train / (in_train + in_test)
