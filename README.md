<div align="center">

# 🌌 Stellar Intelligence — SDSS Celestial Object Classification

**An End-to-End Machine Learning Pipeline & Interactive Observatory App for Classifying 100,000 Stars, Galaxies, and Quasars**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML%20Pipeline-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Observatory%20App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Plotly](https://img.shields.io/badge/Plotly-Interactive%20Visuals-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)](https://plotly.com/)
[![Test Macro F1](https://img.shields.io/badge/Test%20Macro%20F1-97.63%25-06B6D4?style=for-the-badge)](#model-benchmark--5-fold-cross-validation)
[![5-Fold CV](https://img.shields.io/badge/5--Fold%20CV-97.49%25%20%C2%B1%200.11%25-A855F7?style=for-the-badge)](#model-benchmark--5-fold-cross-validation)

[Overview](#-project-overview) •
[Dataset](#-dataset--astrophysical-features) •
[Benchmarks](#-model-benchmark--5-fold-cross-validation) •
[Explainability](#-feature-importance--scientific-insights) •
[Observatory App](#-interactive-web-application) •
[Quick Start](#-quick-start)

</div>

---

## 🔭 Project Overview

Modern astronomical sky surveys generate millions of photometric and spectroscopic records nightly, making manual spectral classification infeasible. This project implements a complete, reproducible **Data Mining & Machine Learning pipeline** trained on **100,000 observations** from the **Sloan Digital Sky Survey (SDSS)** to accurately classify celestial objects into three distinct classes:

* 🟡 **`STAR`** — Luminous galactic bodies characterized by near-zero redshift.
* 🔵 **`GALAXY`** — Gravitationally bound systems of stars, gas, and dark matter exhibiting moderate redshift.
* 🟣 **`QSO` (Quasar)** — Distant, hyper-luminous Active Galactic Nuclei (AGN) exhibiting high cosmological redshift.

### Key Achievements
* **97.63% Test Macro F1-Score** (`97.97%` overall accuracy — **`19,593 / 20,000`** unseen celestial objects classified correctly) using a **Tuned Random Forest** ensemble.
* **Rigorous 3-Family Comparison:** Evaluated Linear (**Logistic Regression**), Bagging (**Random Forest**), and Boosting (**HistGradientBoosting**) architectures under unified **5-Fold Stratified Cross-Validation**.
* **Engineered Overfitting Mitigation:** Reduced the Random Forest train-test generalization gap from **`2.37%` down to `0.73%`** via pre-pruning (`max_depth=20`, `min_samples_leaf=5`) without sacrificing test performance.
* **40% Reduction in Hardest Boundary Errors:** Cut Quasar-vs-Galaxy misclassifications from `435` (linear baseline) down to `260` (`QSO Recall` jumped from `0.88` to `0.93`).
* **Production Observatory UI:** Deployed the winning model into an interactive **Streamlit + Plotly** web application supporting single-object telemetry inference and batch CSV sky-survey predictions.

---

## 🛰️ Dataset & Astrophysical Features

The dataset comprises **100,000 SDSS observations** partitioned via a stratified **80% / 20% split** (`80,000` training samples, `20,000` unseen test samples).

| Class | Distribution | Test Set Support | Physical Signature |
| :--- | :---: | :---: | :--- |
| **`GALAXY`** | ~59.4% | `11,889` | Extended optical profile, moderate cosmological redshift |
| **`STAR`** | ~21.6% | `4,319` | Point-like source inside the Milky Way, near-zero redshift |
| **`QSO`** | ~19.0% | `3,792` | Ultra-distant point source, strong UV/optical flux & high redshift |

### Input Feature Space (`10` Features)
| Feature(s) | Category | Description |
| :--- | :--- | :--- |
| **`redshift`** | Spectroscopic | Fractional shift in spectral lines due to cosmic expansion (primary distance proxy) |
| **`u, g, r, i, z`** | Photometric | Optical filter magnitudes spanning Ultraviolet (`355 nm`) to Near-Infrared (`893 nm`) |
| **`alpha, delta`** | Equatorial Coordinates | Right Ascension (`alpha`) and Declination (`delta`) sky position angles |
| **`plate, MJD`** | Survey Metadata | Spectroscopic plate ID and Modified Julian Date of observation |

> **Why `Macro F1-Score`?** Because Galaxies account for nearly `60%` of observations while Quasars represent `19%`, raw accuracy can hide poor minority-class performance. **Macro F1** weights `GALAXY`, `QSO`, and `STAR` equally, ensuring high sensitivity on spectrally overlapping Quasars.

---

## 📊 Model Benchmark & 5-Fold Cross-Validation

Three distinct algorithm families were evaluated using identical preprocessing, stratified splits, learning curves, confusion matrices, and **5-Fold Cross-Validation** (`scoring='f1_macro'`):

| Model | Family | Train Macro F1 | Test Macro F1 | Generalization Gap | 5-Fold CV Mean ± Std | QSO Recall | Test Accuracy |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | Linear Baseline | `0.9485` | `0.9515` | `-0.30%` | `0.9479 ± 0.0015` | `0.88` | `95.78%` |
| **Random Forest (Default)** | Bagging (Unconstrained) | `1.0000` | `0.9763` | `2.37%` ⚠️ | — | `0.93` | `97.97%` |
| **🏆 Random Forest (Tuned)** | **Bagging (Pre-Pruned)** | **`0.9836`** | **`0.9763`** | **`0.73%`** ✅ | **`0.9749 ± 0.0011`** | **`0.93`** | **`97.97%`** |
| **HistGradientBoosting** | Boosting Ensemble | `0.9805` | `0.9746` | **`0.59%`** ✅ | `0.9730 ± 0.0009` | **`0.93`** | `97.81%` |

### Key Analytical Findings
1. **Linear Capacity Limit:** Logistic Regression converged cleanly with zero overfitting, confirming **high bias**—linear hyperplanes cannot separate the non-linear photometric boundary between Galaxies and Quasars.
2. **Pre-Pruning Impact:** Constraining `RandomForestClassifier` with `max_depth=20` and `min_samples_leaf=5` eliminated tree memorization (`Train F1: 1.0000 → 0.9836`) while preserving identical unseen test performance (`0.9763`).
3. **Bagging vs. Boosting Trade-off:** **Tuned Random Forest** achieved the highest overall Macro F1 (`0.9763`) and 5-Fold CV score (`0.9749`), misclassifying only **`2` out of `4,319` stars**. **HistGradientBoosting** achieved the tightest train-test gap (`0.59%`) and detected the highest raw count of Quasars (`3,541 / 3,792`).

### Confusion Matrix — Tuned Random Forest (`20,000` Test Objects)

| True \ Predicted | `GALAXY` | `QSO` | `STAR` | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`GALAXY`** (`11,889`) | **`11,744`** | `120` | `25` | `0.98` | `0.99` | `0.98` |
| **`QSO`** (`3,792`) | `260` | **`3,532`** | `0` | `0.97` | `0.93` | `0.95` |
| **`STAR`** (`4,319`) | `2` | `0` | **`4,317`** | `0.99` | `1.00` | `1.00` |

---

## 🧠 Feature Importance & Scientific Insights

Extracting impurity-based feature importances from the winning **Tuned Random Forest** model reveals the physical and observational signals driving classification:

```text
redshift  ███████████████████████████████████████████████████████  55.6%
MJD       ████████████                                             11.6%
alpha     ███████████                                              11.0%
plate     ██████                                                    5.6%
delta     █████                                                     4.5%
z         ███                                                       3.3%
g         ███                                                       2.8%
i         ██                                                        2.1%
r         ██                                                        2.0%
u         █                                                         1.4%
```

* **Astrophysical Dominance (`redshift = 55.6%`):** Spectroscopic redshift alone accounts for more than half of the predictive power, directly reflecting cosmic scale—stars lie within our galaxy ($z \approx 0$), galaxies occupy intermediate redshifts, and quasars reside at deep cosmological distances.
* **Survey-Targeting Insight (`MJD`, `alpha`, `plate`, `delta`):** Observation metadata ranked above individual optical bands (`u, g, r, i, z`) because SDSS allocates specific telescope plates, nights (`MJD`), and sky regions to targeted sub-surveys (e.g., dedicated quasar vs. stellar programs). Recognizing this distinction is crucial for scientific validity and guides our **Future Work**.

---

## 🖥️ Interactive Web Application

The project ships with a custom **Deep-Space Observatory** web app (`app.py`) built with **Streamlit** and **Plotly**:

* **Live Celestial Classifier:** Real-time inference with one-click SDSS presets (`STAR`, `GALAXY`, `QSO`), dynamic class-themed verdict cards, probability breakdowns, and an interactive photometric spectral curve (`u → g → r → i → z`) with automatic color indices (`u-g`, `g-r`, `r-i`, `i-z`).
* **Batch Sky Survey:** Drag-and-drop CSV upload for bulk classification with summary KPIs, interactive Redshift vs. Magnitude scatter plots, and downloadable prediction exports.
* **Model Benchmark & Explainability Dashboard:** Interactive Plotly visualizations of the 3-model comparison, overfitting reduction, confusion matrix heatmap, and feature importances.

<!-- Uncomment after adding screenshots to an assets/ folder:
<div align="center">
  <img src="assets/app_preview.png" alt="Observatory Web App Preview" width="88%">
</div>
-->

---

## 📁 Project Structure

```text
stellar-classification-ml/
├── notebooks/
│   ├── 01_eda_preprocessing.ipynb   # Exploratory data analysis, distributions & preprocessing
│   └── 02_modeling.ipynb            # 3-family training, tuning, learning curves, CV & explainability
├── models/
│   ├── rf_model.joblib              # Serialized Tuned Random Forest classifier
│   ├── scaler.joblib                # Fitted feature scaler
│   ├── label_encoder.joblib         # Fitted target encoder (GALAXY / QSO / STAR)
│   └── feature_names.joblib         # Ordered 10-feature schema
├── assets/                          # Exported plots & app screenshots for documentation
├── app.py                           # Interactive Streamlit Observatory Web Application
├── requirements.txt                 # Reproducible Python dependencies
├── .gitignore                       # Excludes raw large datasets & environment caches
└── README.md                        # Project documentation
```

---

## 🚀 Quick Start

### 1. Clone the Repository
```bash
git clone [https://github.com/USERNAME/REPO_NAME.git](https://github.com/USERNAME/REPO_NAME.git)
cd REPO_NAME
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Export Model Artifacts *(if not already in `models/`)*
Run all cells in `notebooks/02_modeling.ipynb` to generate the serialized `.joblib` pipeline artifacts inside `models/`.

### 4. Launch the Observatory Web App
```bash
streamlit run app.py
```

---

## 🔬 Limitations & Future Work

* **Purely Physical Model Benchmark:** Train and evaluate a strictly physics-driven model excluding SDSS survey metadata (`plate`, `MJD`, `alpha`, `delta`) to measure pure photometric-spectroscopic generalization across external telescopes.
* **Domain Feature Engineering:** Engineer astronomical color indices (`u-g`, `g-r`, `r-i`, `i-z`) that encode blackbody temperature and spectral slope directly into the feature space.
* **Probability Calibration & Threshold Tuning:** Optimize class decision thresholds for `QSO` to further boost quasar recall in high-priority deep-sky surveys.

---

## 👤 Author

**Yousef Mohamed Magdy**  
Faculty of Artificial Intelligence — Delta University for Science and Technology 

[![GitHub](https://img.shields.io/badge/GitHub-Profile-181717?style=flat-square&logo=github)](https://github.com/psyousef60-alt)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0A66C2?style=flat-square&logo=linkedin)](www.linkedin.com/in/yousef-mohamed-162419382)

---

<div align="center">
  <sub>Built with Python, Scikit-Learn, Plotly, and Streamlit • Data Source: Sloan Digital Sky Survey (SDSS)</sub>
</div>
