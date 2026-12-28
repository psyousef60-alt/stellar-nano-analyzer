"""Train the shipped model and rewrite models/.

    python scripts/train.py

Reads data/stellar_data.csv (see data/README.md), fits the pre-pruned random
forest that the app loads, prints the held-out score, and writes the four
artifacts the app needs.
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.preprocessing import (  # noqa: E402
    FEATURES,
    clean_and_engineer_features,
    load_raw,
    prepare_data_splits,
)

MODELS = ROOT / "models"


def main() -> None:
    raw = load_raw(str(ROOT / "data" / "stellar_data.csv"))
    clean = clean_and_engineer_features(raw)
    X_train, X_test, y_train, y_test, scaler, label_encoder = prepare_data_splits(clean)

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=20,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    print(f"train rows {X_train.shape[0]:,}  test rows {X_test.shape[0]:,}")
    print(f"test macro F1 {f1_score(y_test, predictions, average='macro'):.4f}")
    print(f"test accuracy {accuracy_score(y_test, predictions):.4f}")
    print(classification_report(y_test, predictions, target_names=label_encoder.classes_))

    MODELS.mkdir(exist_ok=True)
    joblib.dump(model, MODELS / "rf_model.joblib")
    joblib.dump(scaler, MODELS / "scaler.joblib")
    joblib.dump(label_encoder, MODELS / "label_encoder.joblib")
    joblib.dump(list(FEATURES), MODELS / "feature_names.joblib")
    print(f"wrote 4 artifacts to {MODELS.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
