&lt;div align=&quot;center&quot;&gt;

# 🌌 Stellar Intelligence — SDSS Spectral Classifier

**An End-to-End Machine Learning Pipeline, Interactive Deep-Space Observatory App & Academic Research Report for Classifying 100,000 Stars, Galaxies, and Quasars**

[Python](https://www.google.com/search?q=https%3A%2F%2Fwww.python.org%2F)
[Scikit-Learn](https://www.google.com/search?q=https%3A%2F%2Fscikit-learn.org%2F)
[Streamlit](https://www.google.com/search?q=https%3A%2F%2Fstreamlit.io%2F)
[Plotly](https://www.google.com/search?q=https%3A%2F%2Fplotly.com%2F)




&lt;/div&gt;

---

## 🔭 Project Overview

Modern astronomical sky surveys generate hundreds of millions of photometric and spectroscopic records, rendering manual taxonomic classification infeasible. **Stellar Intelligence** is a complete, reproducible **Computational Astrophysics & Machine Learning** project trained on **100,000 observations** from the **Sloan Digital Sky Survey (SDSS DR17)** to classify celestial objects into three canonical spectral classes:

* 🟡 **`STAR`** — Luminous, point-like stellar bodies residing within the Milky Way, characterized by thermal blackbody continua and near-zero spectroscopic redshift ($z \approx 0$).
* 🔵 **`GALAXY`** — Gravitationally bound extragalactic systems of billions of stars, interstellar gas, and dark matter exhibiting extended optical profiles and moderate cosmological redshift.
* 🟣 **`QSO` (Quasar)** — Hyper-luminous Active Galactic Nuclei (AGN) powered by accreting supermassive black holes at deep cosmological distances, exhibiting intense UV/optical continua and high redshift.

### Key Highlights & Achievements

* **97.63% Test Macro F1-Score (`97.97%` Overall Accuracy):** Correctly classified **`19,593 / 20,000`** unseen celestial objects using a pre-pruned **Tuned Random Forest** ensemble, misclassifying only **`2` out of `4,319` stars**.
* **Rigorous 3-Family Benchmark:** Evaluated **Linear** (`LogisticRegression`), **Bagging** (`RandomForestClassifier`), and **Boosting** (`HistGradientBoostingClassifier`) architectures under a unified stratified 80/20 holdout split, learning-curve diagnostics, and **5-Fold Stratified Cross-Validation**.
* **69% Generalization Gap Reduction:** Pre-pruning regularization (`max_depth=20`, `min_samples_leaf=5`) eliminated sample-level tree memorization—shrinking the Random Forest train–test gap from **`2.37%` down to `0.73%`** with zero loss in unseen Test Macro F1.
* **40% Reduction in Hardest Boundary Errors:** Cut Quasar-classified-as-Galaxy misclassifications from **`435`** (linear baseline) down to **`260`**, raising `QSO` Recall from **`0.88`** to **`0.93`**.
* **Scientific Interpretability Audit:** Quantified impurity-based feature importances, validating spectroscopic `redshift` as the primary physical driver (**`55.6%`**) while transparently documenting a **`32.7%`** contribution from SDSS survey-targeting metadata (`MJD`, `alpha`, `plate`, `delta`).
* **Production 4-Tab Observatory Web App (`app/app.py`):** Built a custom dark-themed **Streamlit + Plotly** observatory featuring real-time single-object inference, Flat $\Lambda$CDM cosmological telemetry, plain-English astrophysical dossiers, batch CSV sky-survey scoring, and an interactive benchmark dashboard.
* **Publication-Grade Interactive Research Paper (`sdss_stellar_classification_report.html`):** Packaged the complete methodology and results into a standalone HTML academic report with Chart.js visualizations, Observatory Dark / Journal Light mode, and Print / Save PDF support.

---

## 🏗️ End-to-End System Architecture

```mermaid
flowchart LR
    A["SDSS DR17 Raw Catalog<br/>(100,000 rows × 18 cols)"] --> B["Physical Cleaning<br/>(Remove -9999 sensor fault → 99,999)"]
    B --> C["Stratified 80/20 Split<br/>(79,999 Train / 20,000 Test)"]
    C --> D["Feature Scaling &<br/>Label Encoding"]
    D --> E["3-Family Model Benchmark<br/>(LR • Tuned RF • HGB + 5-Fold CV)"]
    E --> F["Serialized Pipeline Artifacts<br/>(models/*.joblib)"]
    F --> G["Dynamic Feature Adapter<br/>(Core + Metadata + Colour Indices)"]
    G --> H["Streamlit Observatory App<br/>(Live Classifier • Batch CSV • Benchmarks • Guide)"]
    E --> I["Interactive HTML Paper<br/>(Chart.js • Dark/Light • Print PDF)"]
```

---

## 🛰️ Dataset, EDA & Physical Cleaning

The exploratory audit in `notebooks/01_eda_cleaning.ipynb` inspects **`data/stellar_data.csv`** (`100,000` observations across `18` columns, `0` null values, `0` duplicate rows) and applies domain-specific astrophysical cleaning:

1. **Sensor-Fault Filtering (`-9999`):** In SDSS photometry, `-9999` denotes a hardware telemetry fault rather than a physical magnitude. Filtering invalid filter magnitudes across `u, g, r, i, z` removes `1` corrupted record, yielding **`99,999` physically valid observations** (`79,999` train / `20,000` test).
2. **Multicollinearity Discovery:** Correlation analysis reveals strong collinearity ($r$ up to **`0.97`**) among adjacent optical magnitudes (`u, g, r, i, z`), motivating astronomical **Color Indices** (`u−g`, `g−r`, `r−i`, `i−z`) to capture spectral slope and blackbody temperature.
3. **Spatial Drift-Scan Patterns:** Equatorial coordinate plots (`alpha` vs. `delta`) expose SDSS drift-scan strips and calibration regions near the Galactic plane, informing the survey-targeting bias audit in modeling.

### Class Distribution & Imbalance

| Spectral Class | Cleaned Count | Dataset Share | Test Set Support | Astrophysical Signature |
| :--- | :---: | :---: | :---: | :--- |
| **`GALAXY`** | `59,445` | `59.45%` | `11,889` | Extended optical profile, pooled starlight, moderate cosmological redshift |
| **`STAR`** | `21,593` | `21.59%` | `4,319` | Milky Way point source, thermal atmosphere, near-zero redshift ($z \approx 0$) |
| **`QSO`** | `18,961` | `18.96%` | `3,792` | Distant Active Galactic Nucleus (AGN), accretion-disk UV excess, high redshift |
| **Total** | **`99,999`** | **`100.00%`** | **`20,000`** | Stratified 80% / 20% split preserving exact class proportions |

> **Why `Macro F1-Score` Instead of Accuracy?** Because `GALAXY` accounts for nearly `60%` of the catalog while `QSO` represents `19%`, a naive majority-class classifier achieves `59.45%` accuracy yet only `0.25` Macro F1. **Macro F1** weights `GALAXY`, `QSO`, and `STAR` equally, ensuring high sensitivity on spectrally overlapping Quasars.

### Modeling Feature Space (`10` Input Features)

| Feature(s) | Category | Wavelength / Unit | Description |
| :--- | :--- | :---: | :--- |
| **`redshift`** | Spectroscopic | Dimensionless ($z$) | Fractional spectral-line shift from cosmic expansion; primary distance proxy |
| **`u`** | Photometric | `355 nm` (mag) | Ultraviolet filter — captures hot stars and quasar UV excess |
| **`g`** | Photometric | `469 nm` (mag) | Green filter — primary anchor for optical colour indices |
| **`r`** | Photometric | `617 nm` (mag) | Red filter — standard SDSS reference brightness band |
| **`i`** | Photometric | `748 nm` (mag) | Near-infrared filter — traces older, cooler stellar populations |
| **`z`** | Photometric | `893 nm` (mag) | Infrared filter — penetrates interstellar dust at long wavelengths |
| **`alpha`, `delta`** | Equatorial Coords | Degrees (`°`) | Right Ascension (`0°–360°`) and Declination (`-90° to +90°`) sky position |
| **`plate`, `MJD`** | Survey Metadata | Plate ID / Days | SDSS spectroscopic plate identifier and Modified Julian Date of observation |

---

## 📊 Model Benchmark & 5-Fold Cross-Validation

All models in `notebooks/02_modeling_experiments.ipynb` were trained and evaluated on the identical stratified split (`79,999` train / `20,000` test) with **5-Fold Stratified Cross-Validation** (`scoring='f1_macro'`):

### Master Benchmark Comparison

| Model | Algorithm Family | Key Hyperparameters | Train Macro F1 | Test Macro F1 | Train–Test Gap | 5-Fold CV Mean ± Std | QSO Recall | Test Accuracy |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | Linear Baseline | `max_iter=1000` | `0.9485` | `0.9515` | `-0.30%` | `0.9479 ± 0.0015` | `0.88` | `95.78%` |
| **Random Forest (Default)** | Bagging (Unconstrained) | `n_estimators=100` | `1.0000` | `0.9763` | `2.37%` ⚠️ | — | `0.93` | `97.97%` |
| **🏆 Random Forest (Tuned)** | **Bagging (Pre-Pruned)** | `n_estimators=100`, `max_depth=20`, `min_samples_leaf=5` | **`0.9836`** | **`0.9763`** | **`0.73%`** ✅ | **`0.9749 ± 0.0011`** | **`0.93`** | **`97.97%`** |
| **HistGradientBoosting** | Boosting Ensemble | `max_iter=200`, `learning_rate=0.1`, `max_depth=10` | `0.9805` | `0.9746` | **`0.59%`** ✅ | `0.9730 ± 0.0009` | **`0.93`** | `97.81%` |

### Fold-by-Fold 5-Fold CV Consistency

| Model | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean ± Std |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **🏆 Random Forest (Tuned)** | `0.9749` | `0.9759` | `0.9758` | `0.9727` | `0.9752` | **`0.9749 ± 0.0011`** |
| **HistGradientBoosting** | `0.9732` | `0.9737` | `0.9736` | `0.9714` | `0.9733` | `0.9730 ± 0.0009` |
| **Logistic Regression** | `0.9495` | `0.9472` | `0.9495` | `0.9457` | `0.9476` | `0.9479 ± 0.0015` |

### Key Analytical Findings

1. **Linear Capacity Ceiling (High Bias):** Logistic Regression converged cleanly with zero overfitting, proving that linear hyperplanes cannot separate the non-linear photometric boundary between faint high-redshift galaxies and low-redshift quasars (`435` QSOs misclassified as galaxies).
2. **Pre-Pruning Regularization:** Default unconstrained trees memorized training instances (`Train F1 = 1.0000`, `2.37%` gap). Adding `max_depth=20` and `min_samples_leaf=5` reduced overfitting by **69%** (`0.73%` gap) while retaining identical test performance (`0.9763`).
3. **Bagging vs. Boosting Trade-off:** **Tuned Random Forest** won every single CV fold and delivered the highest total correct predictions (`19,593 / 20,000`), while **HistGradientBoosting** achieved the tightest generalization gap (`0.59%`) and detected **`+9` additional quasars** (`3,541` vs. `3,532`).

### Confusion Matrix — Tuned Random Forest (`20,000` Unseen Test Objects)

| True \ Predicted | `GALAXY` | `QSO` | `STAR` | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`GALAXY`** | **`11,744`** | `120` | `25` | `0.98` | `0.99` | `0.98` | `11,889` |
| **`QSO`** | `260` | **`3,532`** | `0` | `0.97` | `0.93` | `0.95` | `3,792` |
| **`STAR`** | `2` | `0` | **`4,317`** | `0.99` | `1.00` | `1.00` | `4,319` |

### Per-Class Correct Predictions Across All 3 Families

| True Class (Support) | Logistic Regression | 🏆 Random Forest (Tuned) | HistGradientBoosting |
| :--- | :---: | :---: | :---: |
| **`GALAXY`** (`11,889`) | `11,483` | **`11,744`** | `11,722` |
| **`QSO`** (`3,792`) | `3,354` (`435` as GALAXY) | `3,532` (`-40%` errors) | **`3,541`** (`+9` QSOs) |
| **`STAR`** (`4,319`) | **`4,318`** | `4,317` (`2` errors) | `4,298` (`21` errors) |
| **Total Correct (`20,000`)** | `19,155` (`95.78%`) | **`19,593` (`97.97%`)** | `19,561` (`97.81%`) |

---

## 🧠 Feature Importance & Scientific Insights

Impurity-based (Mean Decrease in Impurity) feature importances extracted from the winning **Tuned Random Forest** reveal how physical measurements and survey context contribute to classification:

| Rank | Feature | Feature Group | Importance | Visual Share |
| :---: | :--- | :--- | :---: | :--- |
| 1 | **`redshift`** | Spectroscopic (`55.6%`) | **`55.6%`** | `████████████████████████████` |
| 2 | **`MJD`** | Survey Metadata (`32.7%`) | `11.6%` | `██████` |
| 3 | **`alpha`** | Survey Metadata (`32.7%`) | `11.0%` | `██████` |
| 4 | **`plate`** | Survey Metadata (`32.7%`) | `5.6%` | `███` |
| 5 | **`delta`** | Survey Metadata (`32.7%`) | `4.5%` | `██` |
| 6 | **`z`** | Photometric Band (`11.6%`) | `3.3%` | `██` |
| 7 | **`g`** | Photometric Band (`11.6%`) | `2.8%` | `█` |
| 8 | **`i`** | Photometric Band (`11.6%`) | `2.1%` | `█` |
| 9 | **`r`** | Photometric Band (`11.6%`) | `2.0%` | `█` |
| 10 | **`u`** | Photometric Band (`11.6%`) | `1.4%` | `█` |

* **Astrophysical Validation (`redshift = 55.6%`):** More than half of the model's split gain comes from spectroscopic redshift, directly reflecting cosmic expansion—Milky Way stars sit near $z \approx 0$, galaxies span intermediate redshifts, and quasars reach deep cosmological distances.
* **Methodological Caveat — SDSS Targeting Bias (`32.7%`):** Survey metadata (`MJD`, `alpha`, `plate`, `delta`) outranked the five optical bands combined (`11.6%`) because SDSS allocates dedicated spectroscopic plates, observing nights, and sky sectors to targeted stellar and quasar programs. Documenting this distinction prevents overstating cross-telescope generalization and directly shapes the future work roadmap.

---

## 🖥️ Interactive Observatory Web Application

The project ships with a custom-styled **Deep-Space Observatory** application (`app/app.py` + `.streamlit/config.toml`) built with **Streamlit** and **Plotly**, organized into four specialized workspaces:

### 1. Live Celestial Classifier
* **One-Click SDSS Presets:** Instantly load `Sample STAR`, `Sample GALAXY`, `Sample QUASAR (QSO)`, or `Borderline Galaxy/QSO` to test real-time inference and ambiguity handling.
* **Synchronized Telemetry Controls:** Coupled redshift slider and precision numeric input paired with a 3-zone cosmic regime strip (`Galactic z < 0.005`, `Galaxy-dominated 0.005–0.8`, `Quasar-dominated z > 0.8`).
* **Live Physical Validation:** Automatically withholds predictions on SDSS `-9999` sensor-fault values and flags saturation (`< 10 mag`), faintness (`> 25 mag`), extreme colours (`|Δ| > 3.5`), and blueshifts (`z < 0`).
* **Verdict & Ensemble Telemetry:** Semantic class SVG emblems, confidence ring, interactive probability bar chart, and an explicit **100-tree hard-vote tally** across the Random Forest estimators.
* **Plain-English Astrophysical Object Dossier:**
  * *Estimated Sub-Type:* Spectral star class (`O/B/A/F/G/K/M`), galaxy population (`Evolved Red`, `Star-Forming Blue`, `Green Valley`), or quasar continuum type (`UV-excess`, `Lyman-alpha suppressed`, `Dust-reddened`).
  * *Flat $\Lambda$CDM Cosmological Telemetry:* Integrates lookback time (`Myr`/`Gyr`), comoving distance (`Mpc`/`Gpc`), and Universe age at emission using $H_0 = 70\text{ km/s/Mpc}$, $\Omega_m = 0.3$, $\Omega_\Lambda = 0.7$ (or radial velocity in `km/s` for Galactic sources).
  * *Photometric Colour Diagnosis & Decision Drivers:* Computes `u−g`, `g−r`, `r−i`, `i−z`, brightness tier, top supporting/conflicting evidence, and automated **Ambiguity Alerts** (confidence `< 75%`, top-two margin `< 25` points, or overlap-zone redshift).
* **Interactive Spectral Profile (`u → z`):** Magnitude-vs-wavelength curve with a toggleable overlay of typical SDSS class templates and RMS offset ranking.

### 2. Batch Sky Survey
* **Drag-and-Drop CSV Scoring:** Case-insensitive header matching (automatically accepting `ra`, `dec`, and `mjd` aliases for `alpha`, `delta`, and `MJD`) with automatic `-9999` and non-numeric row filtering.
* **Built-In Sample Template:** Download a 60-row synthetic template CSV or click **Classify the sample template now** to preview the full batch workflow immediately.
* **Visual Survey Analytics & Export:** Six KPI cards, interactive class share donut chart, Redshift vs. `r`-band magnitude scatter plot (auto-sampled to `15,000` points for browser responsiveness while exporting every row), colour-coded prediction table, and one-click `sdss_predictions.csv` download.

### 3. Model Benchmark & Explainability
* Interactive Plotly visualizations of the 3-model comparison (with 5-fold CV error bars), pre-pruning gap reduction (`2.37% → 0.73%`), 20,000-object confusion matrix heatmap with precision/recall bars, and grouped feature importance analysis.

### 4. Astrophysics & System Architecture
* Interactive reference guide explaining the three celestial classes, the five SDSS photometric filter passbands (`355–893 nm`), class imbalance & Macro F1 math, end-to-end training/inference pipelines, and dossier assumptions.

### Dynamic Runtime Feature Pipeline & Resilient Diagnostics
* At startup, `app/app.py` inspects `models/feature_names.joblib` and **dynamically adapts** its UI and batch validator—collecting core inputs (`redshift, u, g, r, i, z`), activating survey metadata (`alpha, delta, plate, MJD`) only if the saved model expects them, and automatically computing colour indices (`u-g`, `g-r`, `r-i`, `i-z` or underscore variants) if listed.
* If any `.joblib` artifact is missing or incompatible with the installed `scikit-learn` version, the app renders a clean diagnostic panel listing searched paths and exact remediation steps while keeping the Benchmark and Guide tabs fully functional.

&lt;!-- Add screenshots inside an assets/ folder and uncomment to showcase the UI:
&lt;div align=&quot;center&quot;&gt;
  &lt;img src=&quot;assets/live_classifier.png&quot; alt=&quot;Live Celestial Classifier Preview&quot; width=&quot;90%&quot;&gt;
&lt;/div&gt;
--&gt;

---

## 📄 Interactive Academic Research Report

The repository includes a standalone, publication-styled HTML research paper (**`sdss_stellar_classification_report.html`**) requiring zero build steps—just open it in any browser:

* **Interactive Chart.js Figures:** Toggle between grouped model benchmarks and fold-by-fold 5-fold CV trajectories; switch learning curves between zoomed (`0.965–1.00`) and full-context (`0.90–1.00`) axes; explore Tuned Random Forest vs. HistGradientBoosting confusion matrices in raw counts or row-recall percentages.
* **Dual Reading Modes:** Switch seamlessly between **Journal Light** and **Observatory Dark** themes with synchronized chart re-rendering, reading progress bar, and scroll-spy Table of Contents.
* **Print / Save as PDF:** Dedicated `@media print` stylesheet for clean A4 academic PDF export.

---

## 📁 Project Structure

```text
stellar-intelligence-sdss/
├── .streamlit/
│   └── config.toml                          # Observatory Dark theme (deep-midnight canvas & sky accent)
├── app/
│   └── app.py                               # 4-tab Streamlit + Plotly Observatory web application
├── data/
│   └── stellar_data.csv                     # Raw SDSS DR17 dataset (100,000 rows × 18 columns)
├── models/
│   ├── rf_model.joblib                      # Serialized Tuned Random Forest classifier
│   ├── scaler.joblib                        # Fitted feature scaler
│   ├── label_encoder.joblib                 # Fitted LabelEncoder (GALAXY, QSO, STAR)
│   └── feature_names.joblib                 # Ordered input feature schema read dynamically by app.py
├── notebooks/
│   ├── 01_eda_cleaning.ipynb                # Structural audit, -9999 filtering, EDA & visual diagnostics
│   └── 02_modeling_experiments.ipynb        # 3-family benchmark, pre-pruning, learning curves & 5-fold CV
├── src/
│   └── preprocessing.py                     # Reusable cleaning, feature engineering & stratified split module
├── sdss_stellar_classification_report.html  # Standalone interactive academic research paper (Chart.js)
├── requirements.txt                         # Reproducible Python dependencies
└── README.md                                # Project documentation
```

---

## 🚀 Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/psyousef60-alt/<repo-name>.git
cd <repo-name>
```

### 2. Create a Virtual Environment & Install Dependencies
```bash
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Generate Model Artifacts *(if `models/` is empty)*
Run all cells in `notebooks/02_modeling_experiments.ipynb` to train the pipeline and export the four required `.joblib` files into `models/`:

| Artifact File | Purpose |
| :--- | :--- |
| `models/rf_model.joblib` | Tuned `RandomForestClassifier` (`n_estimators=100`, `max_depth=20`, `min_samples_leaf=5`, `random_state=42`) |
| `models/scaler.joblib` | Fitted feature scaler applied prior to inference |
| `models/label_encoder.joblib` | Fitted `LabelEncoder` mapping integer predictions back to `GALAXY`, `QSO`, `STAR` |
| `models/feature_names.joblib` | Ordered feature list driving both live and batch inference pipelines |

### 4. Launch the Observatory Web Application
Run Streamlit **from the project root** so that `.streamlit/config.toml` and `./models/` are detected automatically:

```bash
streamlit run app/app.py
```

The application will open at `http://localhost:8501`.

### 5. View the Interactive Research Paper
Open `sdss_stellar_classification_report.html` directly in any modern web browser, or use the built-in **Print / Save PDF** button in the top bar to export an A4 PDF copy.

---

## 🔬 Limitations & Future Roadmap

1. **Purely Physical Model Benchmark:** Train and evaluate a strictly physics-driven classifier excluding SDSS survey metadata (`plate`, `MJD`, `alpha`, `delta`) to measure true photometric-spectroscopic generalization across external telescopes and unseen sky regions.
2. **Domain Feature Engineering:** Incorporate explicit astronomical colour indices (`u−g`, `g−r`, `r−i`, `i−z`) during training—already supported dynamically by `app/app.py`—to expose blackbody temperature and spectral energy distribution slopes directly to tree splits.
3. **Probability Calibration & QSO Threshold Tuning:** Apply Platt scaling or isotonic calibration with class-specific decision thresholds to maximize quasar recall for deep-sky spectroscopic follow-up campaigns.

---

## 📚 References

1. York, D. G., et al. (2000). *The Sloan Digital Sky Survey: Technical Summary*. The Astronomical Journal, 120(3), 1579–1587.
2. Breiman, L. (2001). *Random Forests*. Machine Learning, 45(1), 5–32.
3. Friedman, J. H. (2001). *Greedy Function Approximation: A Gradient Boosting Machine*. Annals of Statistics, 29(5), 1189–1232.
4. Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research, 12, 2825–2830.

---

## 👤 Author

**Yousef Mohamed Magdy**  
ID: `42511126` • Section: `A4`  
Faculty of Artificial Intelligence — Delta University for Science and Technology

[GitHub](https://www.google.com/search?q=https%3A%2F%2Fgithub.com%2Fpsyousef60-alt)
[LinkedIn](https://www.google.com/search?q=https%3A%2F%2Fwww.linkedin.com%2Fin%2Fyousef-mohamed-162419382)

---

&lt;div align=&quot;center&quot;&gt;
  &lt;sub&gt;Built with Python, Scikit-Learn, Plotly, Chart.js, and Streamlit • Data Source: Sloan Digital Sky Survey (SDSS DR17)&lt;/sub&gt;
&lt;/div&gt;
