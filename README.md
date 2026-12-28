# SDSS Stellar Classification

Given five optical magnitudes and a redshift, predict whether an object in the Sloan Digital Sky Survey is a star, a galaxy or a quasar. This repo has the cleaning code, the two training notebooks, a small training script, and a Streamlit app that scores a single object or a whole CSV.

I built it in December 2026 to work through the whole path once: raw catalogue, cleaning, model comparison, and something another person can actually run.

## Results

Stratified 80/20 split of the cleaned catalogue: 79,999 training rows, 20,000 held-out rows. The metric is macro F1, because galaxies are 59% of the data and plain accuracy would flatter a model that ignores the small classes.

| Model | Train macro F1 | Test macro F1 | 5-fold CV on the training half |
| :--- | :---: | :---: | :---: |
| Logistic regression, `max_iter=1000` | 0.9485 | 0.9515 | 0.9479 +/- 0.0015 |
| Random forest, unconstrained | 1.0000 | 0.9763 | not run |
| Random forest, `max_depth=20`, `min_samples_leaf=5` | 0.9836 | 0.9763 | 0.9749 +/- 0.0011 |
| Histogram gradient boosting | 0.9805 | 0.9746 | 0.9734 +/- 0.0009 |

The pre-pruned forest is the model in `models/`. On the 20,000 held-out objects:

| true down, predicted across | GALAXY | QSO | STAR |
| :--- | :---: | :---: | :---: |
| **GALAXY** (11,889) | 11,744 | 120 | 25 |
| **QSO** (3,792) | 260 | 3,532 | 0 |
| **STAR** (4,319) | 2 | 0 | 4,317 |

That is 19,593 correct, 97.97% accuracy, 0.9763 macro F1. Quasars are the hard class: 260 of them get called galaxies, which is why QSO recall is 0.93 while the other two sit at 0.99 and 1.00. Against the logistic baseline the forest cuts quasar-as-galaxy errors from 435 to 260.

Pre-pruning took the train-test gap from 2.37 points down to 0.73 without moving the test score, so the unconstrained forest was memorising rows rather than learning anything extra.

## What the model is actually using

Impurity-based importance, read straight off `models/rf_model.joblib` in the order stored in `models/feature_names.joblib`:

| Feature | Kind | Importance |
| :--- | :--- | :---: |
| `redshift` | spectroscopic | 0.556 |
| `g_r` | colour index | 0.116 |
| `r_i` | colour index | 0.110 |
| `u_g` | colour index | 0.056 |
| `i_z` | colour index | 0.045 |
| `z` | magnitude | 0.033 |
| `g` | magnitude | 0.028 |
| `i` | magnitude | 0.021 |
| `r` | magnitude | 0.020 |
| `u` | magnitude | 0.014 |

Three groups: redshift 55.6%, the four colour indices 32.7%, the five raw magnitudes 11.6%.

The indices beating the raw magnitudes makes sense. A magnitude mixes brightness with distance, while a difference between two bands isolates the slope of the spectrum, which is closer to what separates the classes. It also means the 32.7% is a second view of the same five measurements and not new information, so the ten bars are not independent.

A correction worth writing down: an earlier version of this README, and the importance chart in the app, labelled those four colour-index bars as `MJD`, `alpha`, `plate` and `delta`, and told a story about survey-targeting bias. That was a labelling error in the notebook. The model has never used those columns. The numbers above come from the saved artifacts, not from the hand-typed list that was in the plotting cell.

## Limitations

1. **Redshift does most of the work.** SDSS measures redshift from the spectrum, so this is not a photometric classifier. On objects where only images exist, the 97.63% will not transfer. The experiment worth running next is the same pipeline with redshift removed.
2. **One split, one seed.** The test score is a single 20,000 object sample. No repeated splits, no second catalogue.
3. **The test set was used to choose.** The pruning settings, and the decision to ship the forest rather than the gradient booster, were judged on the same 20,000 objects the final score is reported on. That makes the number slightly optimistic. A validation split between train and test would fix it.
4. **Impurity importance is biased.** It favours continuous features and correlated ones. Permutation importance on held-out data would be the fairer measure. Not done yet.
5. **No calibration.** The app shows raw forest probabilities. They rank fine and are not calibrated frequencies.
6. **Nothing external.** Everything here is one catalogue at one epoch. None of it has been checked against objects from another survey or another sky region.

## Data

The 100,000 row SDSS DR17 sample published on Kaggle as [Stellar Classification Dataset - SDSS17](https://www.kaggle.com/datasets/fedesoriano/stellar-classification-dataset-sdss17), by fedesoriano. I do not commit it: it is 16 MB and the download sits behind Kaggle's terms.

Download `star_classification.csv`, save it as `data/stellar_data.csv`, and the code below finds it. The columns are the 18 in the catalogue: object identifiers, `alpha` and `delta`, the five magnitudes `u g r i z`, the survey bookkeeping (`plate`, `MJD`, `fiber_ID` and the rest), `redshift`, and `class`.

Cleaning drops rows where any of `u g r i z` equals -9999, the SDSS fault value. That removes one row and leaves 99,999.

## Running it

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Retrain and rewrite the four artifacts in `models/` (needs the CSV in place):

```bash
python scripts/train.py
```

The artifacts are committed so the app runs without the dataset. If you would rather keep binaries out of git, `git rm --cached models/*.joblib` and add `models/*.joblib` to `.gitignore`; everything else still works after one `scripts/train.py` run.

Run the app:

```bash
streamlit run app/app.py
```

Four tabs: a live classifier with SDSS presets, a batch CSV scorer, the benchmark and importance charts, and a reference tab on the three classes and the five filter bands. `app/app.py` reads `models/feature_names.joblib` at startup and builds its inputs from that list, so it stays honest if the model changes.

Tests (they do not need the dataset):

```bash
pip install -r requirements-dev.txt
pytest -q
```

## Layout

```text
.
├── app/app.py                  Streamlit app (4 tabs)
├── data/                       put stellar_data.csv here, see data/README.md
├── models/                     fitted artifacts + how to regenerate them
├── notebooks/
│   ├── 01_eda_cleaning.ipynb   first look at the catalogue, cleaning, plots
│   └── 02_modeling_experiments.ipynb  three model families, CV, importances
├── scripts/train.py            one command to rebuild models/
├── src/preprocessing.py        cleaning, colour indices, split
├── tests/                      pytest suite, runs in CI
└── requirements.txt
```

## What I would do next

1. Rerun the whole comparison without `redshift` and report that number next to this one. That is the honest photometric result.
2. Permutation importance on the held-out set, to check the impurity ranking.
3. Platt or isotonic calibration, and a per-class threshold for QSO recall.
4. A second catalogue, or at least a different SDSS sky region, as an outside check.

## References

1. York, D. G., et al. (2000). The Sloan Digital Sky Survey: Technical Summary. *The Astronomical Journal*, 120(3), 1579-1587.
2. Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5-32.
3. Friedman, J. H. (2001). Greedy Function Approximation: A Gradient Boosting Machine. *Annals of Statistics*, 29(5), 1189-1232.
4. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825-2830.

## Author

Yousef Mohamed Magdy
Faculty of Artificial Intelligence, Delta University for Science and Technology

[LinkedIn](https://www.linkedin.com/in/yousef-mohamed-162419382)
