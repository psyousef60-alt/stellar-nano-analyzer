"""Cleaning and feature engineering for the SDSS DR17 catalogue.

The pipeline is deliberately small: drop the fault rows, replace the survey
bookkeeping with colour indices, then split and scale. Everything downstream
(notebooks, scripts/train.py, the app) uses the same ten columns in the same
order, and that order is written to models/feature_names.joblib at training
time.
"""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

DATA_PATH = "data/stellar_data.csv"

#: Sentinel SDSS writes into a magnitude column when the measurement failed.
SENTINEL = -9999

#: The five optical magnitudes.
BANDS = ["u", "g", "r", "i", "z"]

#: Colour indices built from those bands, in the order they are created.
COLOUR_INDICES = ["u_g", "g_r", "r_i", "i_z"]

#: The model's inputs, in the order the saved artifacts expect them.
FEATURES = BANDS + ["redshift"] + COLOUR_INDICES

#: Columns that carry identity or survey bookkeeping rather than physics.
BOOKKEEPING = [
    "obj_ID",
    "run_ID",
    "rerun_ID",
    "cam_col",
    "field_ID",
    "spec_obj_ID",
    "plate",
    "MJD",
    "fiber_ID",
    "alpha",
    "delta",
]


def load_raw(path: str = DATA_PATH) -> pd.DataFrame:
    """Read the catalogue CSV. See data/README.md for where it comes from."""
    return pd.read_csv(path)


def clean_and_engineer_features(data: pd.DataFrame) -> pd.DataFrame:
    """Drop fault rows, add the four colour indices, drop the bookkeeping.

    Returns a frame with the ten model features plus the ``class`` label.
    """
    data = data.copy()

    # -9999 is a failed measurement, not a magnitude, so the row is unusable.
    data = data[(data[BANDS] > SENTINEL).all(axis=1)]

    for left, right in zip(BANDS, BANDS[1:], strict=False):
        data[f"{left}_{right}"] = data[left] - data[right]

    return data.drop(columns=BOOKKEEPING)


def prepare_data_splits(
    data: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple:
    """Stratified split, then scale on the training half only.

    Returns ``X_train, X_test, y_train, y_test, scaler, label_encoder``.
    The scaler is fitted on the training rows, never on the test rows.
    """
    X = data[FEATURES]
    y = data["class"]

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=test_size,
        random_state=random_state,
        stratify=y_encoded,
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, label_encoder


if __name__ == "__main__":
    raw = load_raw()
    clean = clean_and_engineer_features(raw)
    X_train, X_test, y_train, y_test, _, _ = prepare_data_splits(clean)
    print(f"raw {raw.shape} -> clean {clean.shape}")
    print(f"train {X_train.shape}, test {X_test.shape}")
