"""Checks the committed model artifacts match the feature list the code builds.

Skipped when models/*.joblib is absent, which is the case on a fresh clone if
you choose not to commit the binaries.
"""

from pathlib import Path

import joblib
import pandas as pd
import pytest

from src.preprocessing import FEATURES

MODELS = Path(__file__).resolve().parents[1] / "models"
ARTIFACTS = ["rf_model.joblib", "scaler.joblib", "label_encoder.joblib", "feature_names.joblib"]

pytestmark = pytest.mark.skipif(
    not all((MODELS / name).exists() for name in ARTIFACTS),
    reason="model artifacts are not present",
)


def test_saved_feature_order_matches_the_pipeline():
    saved = list(joblib.load(MODELS / "feature_names.joblib"))
    assert saved == FEATURES


def test_model_and_scaler_expect_the_same_width():
    model = joblib.load(MODELS / "rf_model.joblib")
    scaler = joblib.load(MODELS / "scaler.joblib")
    assert model.n_features_in_ == len(FEATURES)
    assert scaler.n_features_in_ == len(FEATURES)


def test_one_prediction_runs_end_to_end():
    model = joblib.load(MODELS / "rf_model.joblib")
    scaler = joblib.load(MODELS / "scaler.joblib")
    encoder = joblib.load(MODELS / "label_encoder.joblib")

    row = dict(zip(["u", "g", "r", "i", "z"], [22.1, 20.4, 19.3, 18.9, 18.7], strict=True))
    row["redshift"] = 0.05
    row["u_g"] = row["u"] - row["g"]
    row["g_r"] = row["g"] - row["r"]
    row["r_i"] = row["r"] - row["i"]
    row["i_z"] = row["i"] - row["z"]

    vector = scaler.transform(pd.DataFrame([[row[f] for f in FEATURES]], columns=FEATURES))
    label = encoder.inverse_transform(model.predict(vector))[0]
    assert label in {"GALAXY", "QSO", "STAR"}
