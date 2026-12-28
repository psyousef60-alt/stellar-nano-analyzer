# models/

Four artifacts, written by `scripts/train.py` and read by `app/app.py`:

| File | What it is |
| :--- | :--- |
| `rf_model.joblib` | pre-pruned `RandomForestClassifier`, 100 trees, `max_depth=20`, `min_samples_leaf=5`, `random_state=42` |
| `scaler.joblib` | `StandardScaler` fitted on the training half |
| `label_encoder.joblib` | `LabelEncoder` over GALAXY, QSO, STAR |
| `feature_names.joblib` | the ten input columns, in the order the model expects them |

They are committed on purpose, about 4.6 MB together, so the app runs for
anyone who clones the repo without first downloading the 16 MB catalogue from
Kaggle. To rebuild them:

```bash
python scripts/train.py
```

If you would rather not keep binaries in git, run `git rm --cached models/*.joblib`,
add `models/*.joblib` to `.gitignore`, and note in the README that the app needs
one training run first.
