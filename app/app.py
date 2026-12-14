#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
STELLAR INTELLIGENCE // SDSS SPECTRAL CLASSIFIER
================================================
Interactive Streamlit front-end for the SDSS stellar-classification project
(STAR / GALAXY / QSO) built around a tuned Random Forest.

Run
---
    pip install streamlit scikit-learn joblib pandas numpy plotly
    streamlit run app.py

Artifacts (searched in ./models/ first, then ../models/):
    rf_model.joblib       tuned RandomForestClassifier
    scaler.joblib         fitted feature scaler
    label_encoder.joblib  fitted LabelEncoder -> ['GALAXY', 'QSO', 'STAR']
    feature_names.joblib  ['u','g','r','i','z','redshift','plate','MJD','alpha','delta']

Optional (recommended): copy the theme block from the README into
.streamlit/config.toml so native widgets (slider track, dataframe header)
match the deep-space palette.
"""
from __future__ import annotations

import inspect
import io
import math
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# =============================================================================
#  CONSTANTS
# =============================================================================
APP_TITLE = "Stellar Intelligence // SDSS Spectral Classifier"
MINUS = "\u2212"

FEATURES = ["u", "g", "r", "i", "z", "redshift", "plate", "MJD", "alpha", "delta"]
CLASS_ORDER = ["GALAXY", "QSO", "STAR"]

ARTIFACT_FILES = {
    "rf_model.joblib": "Tuned Random Forest classifier",
    "scaler.joblib": "Fitted feature scaler",
    "label_encoder.joblib": "Fitted LabelEncoder (GALAXY, QSO, STAR)",
    "feature_names.joblib": "Ordered list of the 10 model features",
}
EXPECTED_RF_PARAMS = {"n_estimators": 100, "max_depth": 20, "min_samples_leaf": 5, "random_state": 42}

FONT_BODY = "Inter, system-ui, -apple-system, Segoe UI, sans-serif"
FONT_DISPLAY = "Space Grotesk, Inter, system-ui, sans-serif"
FONT_MONO = "JetBrains Mono, ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"
GRID = "rgba(255,255,255,0.06)"

CLASS_INFO = {
    "STAR": {
        "title": "Star", "tag": "Stellar source inside the Milky Way",
        "c1": "#F59E0B", "c2": "#FDE047", "hi": "#FDE047", "rgb": "245,158,11",
    },
    "GALAXY": {
        "title": "Galaxy", "tag": "Extragalactic system of billions of stars",
        "c1": "#06B6D4", "c2": "#38BDF8", "hi": "#7DD3FC", "rgb": "6,182,212",
    },
    "QSO": {
        "title": "Quasar", "tag": "Active galactic nucleus around a supermassive black hole",
        "c1": "#A855F7", "c2": "#EC4899", "hi": "#E879F9", "rgb": "168,85,247",
    },
}

# SDSS photometric system: band, effective wavelength (nm), region
BANDS = [
    ("u", 355, "near-ultraviolet"),
    ("g", 469, "green"),
    ("r", 617, "red"),
    ("i", 748, "near-infrared"),
    ("z", 893, "infrared"),
]

# One-click demo objects (values from the project brief)
PRESETS = {
    "STAR": dict(redshift=0.0001, u=18.2, g=17.1, r=16.6, i=16.4, z=16.3,
                 alpha=185.2, delta=32.4, plate=2845, MJD=54520),
    "GALAXY": dict(redshift=0.285, u=21.8, g=20.1, r=18.9, i=18.3, z=17.9,
                   alpha=192.6, delta=24.1, plate=4612, MJD=55630),
    "QSO": dict(redshift=2.14, u=19.6, g=19.3, r=19.1, i=19.0, z=18.8,
                alpha=210.4, delta=15.8, plate=6420, MJD=56340),
}

# Verified experimental results (notebook 02_modeling_experiments)
BENCHMARK = [
    {"key": "lr", "model": "Logistic Regression", "family": "Linear baseline",
     "train": 0.9485, "test": 0.9515, "cv": 0.9479, "cv_std": 0.0015, "qso_recall": 0.88},
    {"key": "rf", "model": "Tuned Random Forest", "family": "Bagging ensemble",
     "train": 0.9836, "test": 0.9763, "cv": 0.9749, "cv_std": 0.0011, "qso_recall": 0.93},
    {"key": "hgb", "model": "HistGradientBoosting", "family": "Boosting ensemble",
     "train": 0.9805, "test": 0.9746, "cv": 0.9730, "cv_std": 0.0009, "qso_recall": 0.93},
]
WINNER = BENCHMARK[1]
LR_QSO_AS_GALAXY = 435  # quasars misclassified as galaxies by the linear baseline

# Confusion matrix, tuned Random Forest, 20,000 held-out objects (rows = true, cols = predicted)
CONFUSION = np.array([[11744, 120, 25],
                      [260, 3532, 0],
                      [2, 0, 4317]])

FEATURE_IMPORTANCE = {
    "redshift": 0.556, "MJD": 0.116, "alpha": 0.110, "plate": 0.056, "delta": 0.045,
    "z": 0.033, "g": 0.028, "i": 0.021, "r": 0.020, "u": 0.014,
}
FEATURE_GROUP = {
    "redshift": "Spectroscopic redshift",
    "u": "Photometric bands", "g": "Photometric bands", "r": "Photometric bands",
    "i": "Photometric bands", "z": "Photometric bands",
    "MJD": "Survey metadata", "alpha": "Survey metadata",
    "plate": "Survey metadata", "delta": "Survey metadata",
}
GROUP_COLOR = {
    "Spectroscopic redshift": "#34D399",
    "Photometric bands": "#94A3B8",
    "Survey metadata": "#FB7185",
}

# Class shares of the cleaned dataset (notebook 01)
CLASS_SHARE = {"GALAXY": 0.594456, "STAR": 0.215932, "QSO": 0.189612}


# =============================================================================
#  SMALL HELPERS (Streamlit version compatibility, HTML plumbing)
# =============================================================================
def stretch_kwargs(fn) -> dict:
    """Full-width kwargs that work on old (use_container_width) and new (width) Streamlit."""
    params = inspect.signature(fn).parameters
    legacy = params.get("use_container_width")
    if "width" in params and (legacy is None or legacy.default is None):
        return {"width": "stretch"}
    return {"use_container_width": True}


PLOT_CONFIG = {"displayModeBar": False, "scrollZoom": False, "responsive": True}


def show_plot(fig: go.Figure) -> None:
    st.plotly_chart(fig, theme=None, config=PLOT_CONFIG, **stretch_kwargs(st.plotly_chart))


def glass(name: str):
    """A container that the CSS turns into a frosted glass panel (falls back to a plain one)."""
    try:
        return st.container(key=f"glass-{name}")
    except TypeError:
        return st.container()


def html_block(markup: str) -> None:
    """Render raw HTML. Blank lines and indentation are removed so Markdown never
    mistakes the snippet for a code block or splits the HTML block."""
    lines = [ln.strip() for ln in markup.strip().splitlines()]
    st.markdown("\n".join(ln for ln in lines if ln), unsafe_allow_html=True)


def section_header(title: str, subtitle: str = "") -> None:
    sub = f'<div class="sec-sub">{subtitle}</div>' if subtitle else ""
    html_block(f'<div class="sec"><div class="sec-title">{title}</div>{sub}</div>')


def fmt_signed(value: float, digits: int = 2) -> str:
    return f"{value:+.{digits}f}".replace("-", MINUS)


# =============================================================================
#  INLINE SVG ART (no external assets)
# =============================================================================
def emblem_svg(uid: str) -> str:
    return f"""<svg class="emblem" viewBox="0 0 120 120" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Observatory emblem">
<defs>
<radialGradient id="{uid}-core" cx="50%" cy="50%" r="50%"><stop offset="0" stop-color="#FFFFFF"/><stop offset=".38" stop-color="#7DD3FC"/><stop offset="1" stop-color="#0EA5E9" stop-opacity="0"/></radialGradient>
<linearGradient id="{uid}-ring" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#38BDF8"/><stop offset=".55" stop-color="#A855F7"/><stop offset="1" stop-color="#F59E0B"/></linearGradient>
<filter id="{uid}-glow" x="-60%" y="-60%" width="220%" height="220%"><feGaussianBlur stdDeviation="2.2" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>
</defs>
<circle cx="60" cy="60" r="55" fill="none" stroke="url(#{uid}-ring)" stroke-width="1.6" filter="url(#{uid}-glow)"/>
<circle cx="60" cy="60" r="47" fill="none" stroke="#38BDF8" stroke-opacity=".25" stroke-width="1" stroke-dasharray="2 5"/>
<g class="spin" style="transform-origin:60px 60px">
<ellipse cx="60" cy="60" rx="44" ry="15" fill="none" stroke="#38BDF8" stroke-opacity=".6" stroke-width="1.1" transform="rotate(-28 60 60)"/>
<circle cx="98.8" cy="39.3" r="3.4" fill="#FDE047" filter="url(#{uid}-glow)"/>
</g>
<g class="spin rev" style="transform-origin:60px 60px">
<ellipse cx="60" cy="60" rx="44" ry="15" fill="none" stroke="#A855F7" stroke-opacity=".6" stroke-width="1.1" transform="rotate(32 60 60)"/>
<circle cx="22.7" cy="36.7" r="2.8" fill="#EC4899" filter="url(#{uid}-glow)"/>
</g>
<path d="M60 20 L64.5 55.5 L100 60 L64.5 64.5 L60 100 L55.5 64.5 L20 60 L55.5 55.5 Z" fill="url(#{uid}-core)"/>
<circle cx="60" cy="60" r="6.5" fill="#FFFFFF" filter="url(#{uid}-glow)"/>
</svg>"""


def class_icon(cls: str, uid: str) -> str:
    """Hand-drawn glowing icon for each class. `uid` keeps gradient ids unique per instance."""
    if cls == "STAR":
        return f"""<svg class="cls-icon" viewBox="0 0 96 96" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Star">
<defs><radialGradient id="{uid}-halo" cx="50%" cy="50%" r="50%"><stop offset="0" stop-color="#FDE047" stop-opacity=".85"/><stop offset="1" stop-color="#F59E0B" stop-opacity="0"/></radialGradient></defs>
<circle cx="48" cy="48" r="44" fill="url(#{uid}-halo)" opacity=".55"/>
<path d="M48 3 L54.5 41.5 L93 48 L54.5 54.5 L48 93 L41.5 54.5 L3 48 L41.5 41.5 Z" fill="#FDE047"/>
<path d="M48 20 L52 44 L76 48 L52 52 L48 76 L44 52 L20 48 L44 44 Z" fill="#F59E0B" transform="rotate(45 48 48)"/>
<circle cx="48" cy="48" r="9" fill="#FFFFFF"/>
</svg>"""
    if cls == "GALAXY":
        return f"""<svg class="cls-icon" viewBox="0 0 96 96" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Spiral galaxy">
<defs><radialGradient id="{uid}-core" cx="50%" cy="50%" r="50%"><stop offset="0" stop-color="#FFFFFF"/><stop offset=".5" stop-color="#7DD3FC"/><stop offset="1" stop-color="#06B6D4" stop-opacity="0"/></radialGradient></defs>
<circle cx="48" cy="48" r="42" fill="none" stroke="#38BDF8" stroke-opacity=".18" stroke-width="1"/>
<g transform="rotate(-18 48 48)">
<path d="M48 48 C48 35 60 26 73 30 C86 34 91 48 85 59 C80 68 70 72 62 70" fill="none" stroke="#38BDF8" stroke-width="3.4" stroke-linecap="round"/>
<path d="M48 48 C48 61 36 70 23 66 C10 62 5 48 11 37 C16 28 26 24 34 26" fill="none" stroke="#38BDF8" stroke-width="3.4" stroke-linecap="round"/>
<path d="M48 48 C52 41 60 38 67 41" fill="none" stroke="#06B6D4" stroke-width="2.4" stroke-linecap="round" opacity=".8"/>
<path d="M48 48 C44 55 36 58 29 55" fill="none" stroke="#06B6D4" stroke-width="2.4" stroke-linecap="round" opacity=".8"/>
</g>
<circle cx="76" cy="20" r="1.6" fill="#E0F2FE"/><circle cx="18" cy="76" r="1.4" fill="#E0F2FE"/><circle cx="84" cy="74" r="1.2" fill="#BAE6FD"/><circle cx="14" cy="22" r="1.2" fill="#BAE6FD"/>
<circle cx="48" cy="48" r="17" fill="url(#{uid}-core)"/>
</svg>"""
    return f"""<svg class="cls-icon" viewBox="0 0 96 96" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Quasar">
<defs>
<linearGradient id="{uid}-jup" x1="0" y1="1" x2="0" y2="0"><stop offset="0" stop-color="#F0ABFC"/><stop offset="1" stop-color="#EC4899" stop-opacity="0"/></linearGradient>
<linearGradient id="{uid}-jdn" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#F0ABFC"/><stop offset="1" stop-color="#EC4899" stop-opacity="0"/></linearGradient>
<radialGradient id="{uid}-core" cx="50%" cy="50%" r="50%"><stop offset="0" stop-color="#FFFFFF"/><stop offset=".5" stop-color="#F0ABFC"/><stop offset="1" stop-color="#A855F7" stop-opacity="0"/></radialGradient>
</defs>
<g transform="rotate(14 48 48)">
<path d="M45 43 L36 3 L60 3 L51 43 Z" fill="url(#{uid}-jup)"/>
<path d="M45 53 L36 93 L60 93 L51 53 Z" fill="url(#{uid}-jdn)"/>
<ellipse cx="48" cy="48" rx="40" ry="10" fill="none" stroke="#A855F7" stroke-width="5" opacity=".5"/>
<ellipse cx="48" cy="48" rx="27" ry="6.5" fill="none" stroke="#F0ABFC" stroke-width="3" opacity=".95"/>
</g>
<circle cx="48" cy="48" r="14" fill="url(#{uid}-core)"/>
<circle cx="48" cy="48" r="5" fill="#FFFFFF"/>
</svg>"""


# =============================================================================
#  MODEL ARTIFACTS
# =============================================================================
class ArtifactError(RuntimeError):
    """Raised when the .joblib artifacts cannot be found or loaded."""

    def __init__(self, directory, searched, missing=None, broken=None):
        super().__init__("Model artifacts unavailable")
        self.directory = Path(directory)
        self.searched = list(searched)
        self.missing = list(missing or [])
        self.broken = dict(broken or {})


@dataclass
class Artifacts:
    model: object
    scaler: object
    encoder: object
    features: list
    directory: Path
    proba_labels: list
    signature: str
    notes: list = field(default_factory=list)
    params: dict = field(default_factory=dict)


def _candidate_dirs() -> list:
    """./models and ../models first (as specified), then the same two relative to this file."""
    here = Path(__file__).resolve().parent
    out, seen = [], set()
    for cand in (Path("models"), Path("../models"), here / "models", here.parent / "models"):
        key = str(cand.resolve())
        if key not in seen:
            seen.add(key)
            out.append(cand)
    return out


@st.cache_resource(show_spinner="Aligning the instruments...")
def load_artifacts() -> Artifacts:
    """Load the four joblib artifacts. Raises ArtifactError (never cached) when something is wrong,
    so adding the missing file and refreshing the page is enough to recover."""
    searched = _candidate_dirs()
    best, best_count = searched[0], -1
    for directory in searched:
        count = sum((directory / name).is_file() for name in ARTIFACT_FILES)
        if count > best_count:
            best, best_count = directory, count
        if count == len(ARTIFACT_FILES):
            break

    missing = [name for name in ARTIFACT_FILES if not (best / name).is_file()]
    if missing:
        raise ArtifactError(best, searched, missing=missing)

    raw, broken = {}, {}
    for name in ARTIFACT_FILES:
        try:
            raw[name] = joblib.load(best / name)
        except Exception as exc:  # noqa: BLE001 - surfaced in the diagnostic card
            broken[name] = f"{type(exc).__name__}: {exc}"
    if broken:
        raise ArtifactError(best, searched, broken=broken)

    model, scaler, encoder = raw["rf_model.joblib"], raw["scaler.joblib"], raw["label_encoder.joblib"]
    try:
        features = [str(f) for f in list(raw["feature_names.joblib"])]
    except Exception as exc:  # noqa: BLE001
        raise ArtifactError(best, searched, broken={"feature_names.joblib": f"{type(exc).__name__}: {exc}"})
    if sorted(features) != sorted(FEATURES):
        raise ArtifactError(best, searched, broken={
            "feature_names.joblib": f"Found {features}, but the app builds inputs for {FEATURES}."})

    try:
        classes = np.asarray(model.classes_)
        if np.issubdtype(classes.dtype, np.number):
            proba_labels = [str(c) for c in encoder.inverse_transform(classes.astype(int))]
        else:
            proba_labels = [str(c) for c in classes]
    except Exception as exc:  # noqa: BLE001
        raise ArtifactError(best, searched, broken={"rf_model.joblib": f"{type(exc).__name__}: {exc}"})
    if sorted(proba_labels) != sorted(CLASS_ORDER):
        raise ArtifactError(best, searched, broken={
            "label_encoder.joblib": f"Model classes decode to {proba_labels}, expected {CLASS_ORDER}."})

    notes, params = [], {}
    try:
        all_params = model.get_params()
        params = {k: all_params.get(k) for k in EXPECTED_RF_PARAMS}
        for key, expected in EXPECTED_RF_PARAMS.items():
            if all_params.get(key) != expected:
                notes.append(f"{key} is {all_params.get(key)!r} in the saved model; the benchmark was run with {expected!r}.")
    except Exception:  # noqa: BLE001 - not a sklearn estimator, skip the check
        pass
    n_in = getattr(scaler, "n_features_in_", len(features))
    if n_in != len(features):
        notes.append(f"The scaler was fitted on {n_in} features but feature_names lists {len(features)}.")

    signature = "|".join(
        f"{name}:{(best / name).stat().st_mtime_ns}:{(best / name).stat().st_size}" for name in ARTIFACT_FILES)
    return Artifacts(model, scaler, encoder, features, best, proba_labels, signature, notes, params)


# =============================================================================
#  PREDICTION PIPELINE  (feature_names order -> scaler.transform -> RF -> inverse_transform)
# =============================================================================
def _prepare(df: pd.DataFrame, art: Artifacts):
    ordered = df[art.features].astype(float)  # strictly follow feature_names order
    scaler = art.scaler
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scaled = scaler.transform(ordered if hasattr(scaler, "feature_names_in_") else ordered.to_numpy())
    scaled = np.asarray(scaled, dtype=float)
    if hasattr(art.model, "feature_names_in_"):
        names = [str(n) for n in art.model.feature_names_in_]
        if set(names) == set(art.features):
            return pd.DataFrame(scaled, columns=art.features)[names]
    return scaled


def predict_frame(df: pd.DataFrame, art: Artifacts):
    """Returns (labels[str], probabilities[n, 3]) with probability columns in CLASS_ORDER."""
    matrix = _prepare(df, art)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = np.asarray(art.model.predict(matrix))
        proba = np.asarray(art.model.predict_proba(matrix), dtype=float)
    if np.issubdtype(raw.dtype, np.number):
        labels = np.asarray(art.encoder.inverse_transform(raw.astype(int)))
    else:
        labels = raw
    order = [art.proba_labels.index(c) for c in CLASS_ORDER]
    return labels.astype(str), proba[:, order]


# =============================================================================
#  BATCH SURVEY HELPERS
# =============================================================================
class BatchInputError(ValueError):
    def __init__(self, message, missing=None, found=None):
        super().__init__(message)
        self.missing = list(missing or [])
        self.found = list(found or [])


_ALIASES = {"ra": "alpha", "dec": "delta", "mjd": "MJD"}


def _canonical_columns(columns) -> dict:
    lookup = {f.lower(): f for f in FEATURES}
    lookup.update({k.lower(): v for k, v in _ALIASES.items()})
    mapping = {}
    for col in columns:
        key = str(col).strip().lower()
        if key in lookup and lookup[key] not in mapping.values():
            mapping[col] = lookup[key]
    return mapping


@st.cache_data(show_spinner=False)
def sample_template_csv() -> bytes:
    """60 illustrative rows scattered around the three demo presets (not real SDSS objects)."""
    rng = np.random.default_rng(7)
    rows = []
    for cls, preset in PRESETS.items():
        for _ in range(20):
            shift = rng.normal(0, 0.9)
            if cls == "STAR":
                z = float(np.clip(rng.normal(0.0, 0.0003), -0.004, 0.004))
            elif cls == "GALAXY":
                z = float(np.clip(rng.lognormal(math.log(0.25), 0.5), 0.02, 0.9))
            else:
                z = float(np.clip(rng.normal(1.8, 0.8), 0.3, 5.0))
            row = {b: round(float(np.clip(preset[b] + shift + rng.normal(0, 0.25), 11, 29)), 3) for b, _, _ in BANDS}
            row.update(
                redshift=round(z, 4),
                plate=int(preset["plate"] + rng.integers(-400, 401)),
                MJD=int(preset["MJD"] + rng.integers(-300, 301)),
                alpha=round(float(np.clip(preset["alpha"] + rng.normal(0, 25), 0, 360)), 4),
                delta=round(float(np.clip(preset["delta"] + rng.normal(0, 8), -15, 80)), 4),
            )
            rows.append(row)
    frame = pd.DataFrame(rows)[FEATURES].sample(frac=1.0, random_state=11).reset_index(drop=True)
    return frame.to_csv(index=False).encode("utf-8")


@st.cache_data(show_spinner="Scanning the sky...", max_entries=4)
def run_batch(file_bytes: bytes, _art: Artifacts, signature: str) -> dict:
    """Parse, validate, scale and classify an uploaded CSV. `signature` keys the cache on the artifacts."""
    try:
        raw = pd.read_csv(io.BytesIO(file_bytes))
    except Exception as exc:  # noqa: BLE001
        raise BatchInputError(f"The file could not be read as CSV ({type(exc).__name__}: {exc}).") from exc
    if raw.empty:
        raise BatchInputError("The file has a header but no rows.")

    mapping = _canonical_columns(raw.columns)
    missing = [f for f in FEATURES if f not in mapping.values()]
    if missing:
        raise BatchInputError("Required columns are missing.", missing=missing, found=list(raw.columns))

    renamed = raw.rename(columns=mapping)
    extras = [c for c in renamed.columns if c not in FEATURES]
    numeric = renamed[FEATURES].apply(pd.to_numeric, errors="coerce")
    bad = numeric.isna().any(axis=1)
    bad |= (numeric[[b for b, _, _ in BANDS]] <= -9999).any(axis=1)  # SDSS sensor-fault sentinel
    n_invalid = int(bad.sum())
    if bad.all():
        raise BatchInputError("Every row has a missing value or a -9999 sensor-fault magnitude.")

    good = numeric.loc[~bad].reset_index(drop=True)
    labels, proba = predict_frame(good, _art)
    out = pd.concat([renamed.loc[~bad, extras].reset_index(drop=True), good], axis=1)
    out["predicted_class"] = labels
    out["confidence"] = proba.max(axis=1)
    for j, cls in enumerate(CLASS_ORDER):
        out[f"P_{cls}"] = proba[:, j]
    return {
        "results": out,
        "n_input": int(len(raw)),
        "n_invalid": n_invalid,
        "csv": out.to_csv(index=False).encode("utf-8"),
    }


# =============================================================================
#  ASTROPHYSICS HELPERS
# =============================================================================
def cosmic_readout(z: float):
    """Lookback time (Gyr) and comoving distance (Gpc) for flat LCDM, H0 = 70, Omega_m = 0.3."""
    if z <= 0:
        return 0.0, 0.0
    zs = np.linspace(0.0, z, 800)
    e = np.sqrt(0.3 * (1 + zs) ** 3 + 0.7)

    def trapezoid(y):
        return float(np.sum((y[1:] + y[:-1]) * np.diff(zs)) / 2.0)

    comoving_gpc = 4282.749 * trapezoid(1.0 / e) / 1000.0  # (c / H0) in Mpc -> Gpc
    lookback_gyr = 13.9685 * trapezoid(1.0 / ((1 + zs) * e))  # Hubble time in Gyr
    return lookback_gyr, comoving_gpc


def fmt_gyr(t: float) -> str:
    return f"{t * 1000:.0f} million years" if t < 1 else f"{t:.1f} billion years"


def regime_name(z: float) -> str:
    if z < 0.005:
        return "Galactic"
    return "Galaxy-dominated" if z <= 0.8 else "Quasar-dominated"


def regime_position(z: float) -> float:
    """Marker position (0-100 %) on the three-zone redshift strip."""
    if z <= 0.005:
        return 18.0 * max(0.0, z + 0.01) / 0.015
    if z <= 0.8:
        return 18.0 + 34.0 * (z - 0.005) / 0.795
    return min(100.0, 52.0 + 48.0 * (z - 0.8) / 6.4)


def interpret(pred: str, vals: dict, proba: dict):
    """Two-sentence astrophysical reading of the verdict, plus an optional caution line."""
    z = float(vals["redshift"])
    ug, gr = vals["u"] - vals["g"], vals["g"] - vals["r"]
    ri = vals["r"] - vals["i"]
    lookback, _ = cosmic_readout(z)
    ug_s, gr_s, ri_s = (f"{v:.2f}".replace("-", MINUS) for v in (ug, gr, ri))

    if pred == "STAR":
        if z < 0.005:
            s1 = (f"Its redshift (z = {z:.4f}) is essentially zero, the mark of a source inside our own Galaxy "
                  f"where only slight motion along the line of sight, not cosmic expansion, shifts the light.")
        else:
            s1 = (f"Its redshift (z = {z:.4f}) is larger than a Milky Way star normally shows, so the model is "
                  f"leaning on the photometric and survey-metadata pattern more than on a clean stellar signature.")
        s2 = (f"Its optical colours (u {MINUS} g = {ug_s}, g {MINUS} r = {gr_s}) follow a smooth thermal continuum "
              f"like that of a stellar atmosphere.")
    elif pred == "GALAXY":
        if z < 0.005:
            s1 = (f"At z = {z:.4f} it would be extremely close for an extragalactic object, so the call rests "
                  f"mainly on its extended-source colours.")
        elif z <= 1.0:
            s1 = (f"At z = {z:.3f} its light left roughly {fmt_gyr(lookback)} ago, squarely in the redshift range "
                  f"where galaxies dominate the SDSS spectroscopic sample.")
        else:
            s1 = (f"At z = {z:.2f} it would be unusually distant for an ordinary galaxy, which makes this "
                  f"classification less certain.")
        if gr >= 0.7:
            s2 = (f"Its red-leaning colours (g {MINUS} r = {gr_s}, r {MINUS} i = {ri_s}) match the combined light of an "
                  f"old, evolved stellar population rather than a point-like thermal or accretion-disk source.")
        else:
            s2 = (f"Its bluer colours (g {MINUS} r = {gr_s}) point to ongoing star formation, the pooled glow of many "
                  f"young stars rather than a single compact source.")
    else:
        if z >= 0.8:
            s1 = (f"At z = {z:.2f} its light left about {fmt_gyr(lookback)} ago, a distance where luminous quasars, "
                  f"not ordinary galaxies, dominate the SDSS spectroscopic targets.")
        elif z >= 0.3:
            s1 = (f"At z = {z:.2f} it sits at intermediate cosmic distance, where quasars and galaxies overlap, "
                  f"so the decision leans on its colours.")
        else:
            s1 = (f"At z = {z:.3f} the redshift is low for a quasar, which makes this a borderline call that "
                  f"depends heavily on colour.")
        if ug < 0.8 and gr < 0.7:
            s2 = (f"Its blue-leaning, nearly flat colours (u {MINUS} g = {ug_s}, g {MINUS} r = {gr_s}) resemble the power-law "
                  f"glow of an accretion disk around a supermassive black hole rather than starlight.")
        elif ug < 0.8:
            s2 = (f"Its ultraviolet excess (u {MINUS} g = {ug_s}) fits the hot accretion-disk light of a quasar, even though "
                  f"its g {MINUS} r colour of {gr_s} is redder than usual.")
        else:
            s2 = (f"Its colours (u {MINUS} g = {ug_s}) are redder than a typical quasar's ultraviolet excess, so redshift "
                  f"carries most of the weight in this decision.")

    ranked = sorted(proba.items(), key=lambda kv: kv[1], reverse=True)
    (c_a, p_a), (c_b, p_b) = ranked[0], ranked[1]
    caution = None
    if p_a < 0.70 or (p_a - p_b) < 0.25:
        caution = (f"Close call: {c_a} {p_a * 100:.0f}% against {c_b} {p_b * 100:.0f}%. "
                   f"The object sits near the boundary between these two classes.")
    return s1, s2, caution


# =============================================================================
#  PLOTLY BUILDERS (transparent canvas, faint grid, neon traces)
# =============================================================================
def style_fig(fig: go.Figure, height=None, margin=None, legend=False) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT_BODY, color="#CBD5E1", size=12),
        margin=margin or dict(l=8, r=8, t=8, b=8),
        showlegend=legend,
        hoverlabel=dict(bgcolor="rgba(8,13,30,0.96)", bordercolor="rgba(56,189,248,0.55)",
                        font=dict(family=FONT_MONO, size=12, color="#F1F5F9")),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
                    bgcolor="rgba(0,0,0,0)", font=dict(size=12, color="#CBD5E1")),
    )
    if height:
        fig.update_layout(height=height)
    axis = dict(gridcolor=GRID, zerolinecolor="rgba(255,255,255,0.10)", linecolor="rgba(148,163,184,0.25)",
                tickfont=dict(family=FONT_MONO, size=11, color="#94A3B8"),
                title_font=dict(family=FONT_BODY, size=12, color="#94A3B8"))
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


def fig_probabilities(proba: dict, pred: str) -> go.Figure:
    pct = [proba[c] * 100 for c in CLASS_ORDER]
    fig = go.Figure()
    fig.add_bar(y=CLASS_ORDER, x=[100] * 3, orientation="h", hoverinfo="skip", showlegend=False,
                marker=dict(color="rgba(148,163,184,0.08)"))
    fig.add_bar(
        y=CLASS_ORDER, x=pct, orientation="h", showlegend=False,
        marker=dict(color=[CLASS_INFO[c]["c1"] for c in CLASS_ORDER],
                    opacity=[1.0 if c == pred else 0.5 for c in CLASS_ORDER],
                    line=dict(color=[CLASS_INFO[c]["c2"] for c in CLASS_ORDER], width=1.6)),
        text=[f"{v:.1f}%" for v in pct], textposition="outside", cliponaxis=False,
        textfont=dict(family=FONT_MONO, size=13, color="#F1F5F9"),
        hovertemplate="%{y}: %{x:.2f}%<extra></extra>",
    )
    fig.update_layout(barmode="overlay", bargap=0.36)
    style_fig(fig, height=205, margin=dict(l=8, r=60, t=6, b=6))
    fig.update_xaxes(range=[0, 100], ticksuffix="%", dtick=25)
    fig.update_yaxes(autorange="reversed", showgrid=False,
                     tickfont=dict(family=FONT_DISPLAY, size=13, color="#E2E8F0"))
    return fig


def fig_spectrum(vals: dict, pred: str) -> go.Figure:
    ci = CLASS_INFO[pred]
    xs = [w for _, w, _ in BANDS]
    ys = [float(vals[b]) for b, _, _ in BANDS]
    low, high = min(ys), max(ys)
    base = high + 1.0
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs, y=[base] * 5, mode="lines", line=dict(width=0),
                             hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", hoverinfo="skip", showlegend=False,
                             line=dict(width=13, color=f"rgba({ci['rgb']},0.14)", shape="spline", smoothing=0.7),
                             fill="tonexty", fillcolor=f"rgba({ci['rgb']},0.09)"))
    fig.add_trace(go.Scatter(
        x=xs, y=ys, mode="lines+markers+text", showlegend=False,
        line=dict(width=3, color=ci["c2"], shape="spline", smoothing=0.7),
        marker=dict(size=12, color="#050814", line=dict(width=2.6, color=ci["c2"])),
        text=[b for b, _, _ in BANDS], textposition="top center",
        textfont=dict(family=FONT_MONO, size=13, color="#F1F5F9"),
        customdata=[[b, d] for b, _, d in BANDS],
        hovertemplate="<b>%{customdata[0]}-band</b> (%{customdata[1]})<br>%{x} nm<br>magnitude %{y:.2f}<extra></extra>",
    ))
    style_fig(fig, height=300, margin=dict(l=8, r=12, t=14, b=8))
    fig.update_xaxes(range=[320, 930], tickvals=xs, showgrid=False,
                     ticktext=[f"{b}<br>{w} nm" for b, w, _ in BANDS])
    fig.update_yaxes(range=[base + 0.4, low - 0.9], title_text="Magnitude (brighter is up)")
    return fig


def fig_donut(counts: dict) -> go.Figure:
    values = [counts.get(c, 0) for c in CLASS_ORDER]
    fig = go.Figure(go.Pie(
        labels=CLASS_ORDER, values=values, hole=0.66, sort=False, direction="clockwise",
        marker=dict(colors=[CLASS_INFO[c]["c1"] for c in CLASS_ORDER], line=dict(color="#050814", width=4)),
        textinfo="percent", textfont=dict(family=FONT_MONO, size=13, color="#F8FAFC"),
        hovertemplate="%{label}: %{value:,} objects (%{percent})<extra></extra>",
    ))
    fig.add_annotation(text=f"<b>{sum(values):,}</b><br><span style='font-size:12px;color:#94A3B8'>objects</span>",
                       x=0.5, y=0.5, showarrow=False, font=dict(family=FONT_MONO, size=22, color="#F8FAFC"))
    style_fig(fig, height=330, margin=dict(l=8, r=8, t=8, b=8), legend=True)
    fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.02, xanchor="center", x=0.5))
    return fig


def fig_scatter(results: pd.DataFrame) -> go.Figure:
    sample = results if len(results) <= 15000 else results.sample(15000, random_state=7)
    trace = go.Scattergl if len(sample) > 1500 else go.Scatter
    fig = go.Figure()
    for cls in CLASS_ORDER:
        d = sample[sample["predicted_class"] == cls]
        if d.empty:
            continue
        ci = CLASS_INFO[cls]
        if len(sample) <= 3000:  # soft neon halo under the points
            fig.add_trace(go.Scatter(x=d["redshift"], y=d["r"], mode="markers", hoverinfo="skip", showlegend=False,
                                     marker=dict(size=16, color=ci["c1"], opacity=0.10)))
        fig.add_trace(trace(
            x=d["redshift"], y=d["r"], mode="markers", name=cls, customdata=d["confidence"],
            marker=dict(size=7, color=ci["c1"], opacity=0.8, line=dict(width=0.7, color=ci["c2"])),
            hovertemplate=f"<b>{cls}</b><br>z = %{{x:.4f}}<br>r = %{{y:.2f}} mag<br>confidence %{{customdata:.1%}}<extra></extra>",
        ))
    style_fig(fig, height=330, margin=dict(l=8, r=8, t=8, b=8), legend=True)
    fig.update_xaxes(title_text="Spectroscopic redshift (z)")
    fig.update_yaxes(title_text="r-band magnitude (brighter is up)", autorange="reversed")
    return fig


def fig_benchmark() -> go.Figure:
    names = [b["model"] for b in BENCHMARK]
    series = [
        ("Train macro F1", "train", "#64748B"),
        ("Test macro F1", "test", "#E2E8F0"),
        ("5-fold CV mean", "cv", "#34D399"),
    ]
    fig = go.Figure()
    for label, key, color in series:
        kwargs = {}
        label_pos, label_color = "outside", "#CBD5E1"
        if key == "cv":  # labels sit inside the bar so the error-bar caps never collide with them
            kwargs["error_y"] = dict(type="data", array=[b["cv_std"] for b in BENCHMARK], visible=True,
                                     color="#F8FAFC", thickness=1.8, width=7)
            label_pos, label_color = "inside", "#04261B"
            kwargs["insidetextanchor"] = "middle"
        fig.add_trace(go.Bar(
            name=label, x=names, y=[b[key] for b in BENCHMARK],
            marker=dict(color=color, line=dict(color="rgba(255,255,255,0.35)", width=1)),
            text=[f"{b[key]:.4f}" for b in BENCHMARK], textposition=label_pos, cliponaxis=False,
            textfont=dict(family=FONT_MONO, size=11, color=label_color),
            hovertemplate=f"<b>%{{x}}</b><br>{label}: %{{y:.4f}}<extra></extra>", **kwargs))
    fig.update_layout(barmode="group", bargap=0.28, bargroupgap=0.08)
    style_fig(fig, height=420, margin=dict(l=8, r=8, t=36, b=8), legend=True)
    fig.update_yaxes(range=[0.93, 1.0], tickformat=".2f", title_text="Macro F1 (axis starts at 0.93)")
    fig.update_xaxes(showgrid=False, tickfont=dict(family=FONT_DISPLAY, size=13, color="#E2E8F0"))
    fig.add_annotation(x=WINNER["model"], y=0.9915, yref="y", text="Best test F1 and CV score", showarrow=False,
                       font=dict(size=12, color="#6EE7B7", family=FONT_BODY))
    return fig


def fig_pruning() -> go.Figure:
    rows = [("Default Random Forest", 1.0000, 0.9763), ("Tuned (max_depth=20, min_samples_leaf=5)", 0.9836, 0.9763)]
    fig = go.Figure()
    for label, train, test in rows:
        gap = (train - test) * 100
        fig.add_trace(go.Scatter(x=[test, train], y=[label, label], mode="lines", showlegend=False, hoverinfo="skip",
                                 line=dict(color="rgba(251,113,133,0.35)", width=14)))
        fig.add_trace(go.Scatter(x=[test, train], y=[label, label], mode="lines", showlegend=False, hoverinfo="skip",
                                 line=dict(color="#FB7185", width=3)))
        fig.add_annotation(x=(train + test) / 2, y=label, text=f"gap {gap:.2f}%", showarrow=False, yshift=24,
                           font=dict(family=FONT_MONO, size=13, color="#FDA4AF"))
    fig.add_trace(go.Scatter(x=[r[1] for r in rows], y=[r[0] for r in rows], mode="markers", name="Train F1",
                             marker=dict(size=15, color="#64748B", line=dict(width=2, color="#CBD5E1")),
                             hovertemplate="Train F1 %{x:.4f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[r[2] for r in rows], y=[r[0] for r in rows], mode="markers", name="Test F1",
                             marker=dict(size=15, color="#F8FAFC", line=dict(width=2, color="#34D399")),
                             hovertemplate="Test F1 %{x:.4f}<extra></extra>"))
    style_fig(fig, height=240, margin=dict(l=8, r=18, t=30, b=8), legend=True)
    fig.update_xaxes(range=[0.9745, 1.0025], tickformat=".3f", title_text="Macro F1")
    fig.update_yaxes(autorange="reversed", showgrid=False, tickfont=dict(family=FONT_BODY, size=12, color="#E2E8F0"))
    return fig


def fig_confusion() -> go.Figure:
    cm = CONFUSION
    row = cm / cm.sum(axis=1, keepdims=True)
    hover = [[f"True {CLASS_ORDER[i]}, predicted {CLASS_ORDER[j]}<br>{cm[i, j]:,} objects<br>"
              f"{row[i, j]:.2%} of all true {CLASS_ORDER[i]}" for j in range(3)] for i in range(3)]
    fig = go.Figure(go.Heatmap(
        z=row ** 0.4, x=CLASS_ORDER, y=CLASS_ORDER, showscale=False, xgap=5, ygap=5,
        text=[[f"{cm[i, j]:,}" for j in range(3)] for i in range(3)], texttemplate="%{text}",
        textfont=dict(family=FONT_MONO, size=17, color="#F8FAFC"),
        customdata=hover, hovertemplate="%{customdata}<extra></extra>",
        colorscale=[[0, "#0A1226"], [0.2, "#0F2A4D"], [0.5, "#0B6E8F"], [1, "#0AA5C8"]]))
    style_fig(fig, height=400, margin=dict(l=8, r=8, t=8, b=8))
    fig.update_xaxes(title_text="Predicted class", showgrid=False, side="bottom",
                     tickfont=dict(family=FONT_DISPLAY, size=13, color="#E2E8F0"))
    fig.update_yaxes(title_text="True class", showgrid=False, autorange="reversed",
                     tickfont=dict(family=FONT_DISPLAY, size=13, color="#E2E8F0"))
    return fig


def fig_importance() -> go.Figure:
    ordered = sorted(FEATURE_IMPORTANCE.items(), key=lambda kv: kv[1])
    fig = go.Figure()
    for group, color in GROUP_COLOR.items():
        items = [(f, v) for f, v in ordered if FEATURE_GROUP[f] == group]
        fig.add_trace(go.Bar(
            y=[f for f, _ in items], x=[v for _, v in items], orientation="h", name=group,
            marker=dict(color=color, line=dict(color="rgba(255,255,255,0.35)", width=1)),
            text=[f"{v * 100:.1f}%" for _, v in items], textposition="outside", cliponaxis=False,
            textfont=dict(family=FONT_MONO, size=12, color="#F1F5F9"),
            hovertemplate="<b>%{y}</b><br>importance %{x:.3f}<extra>" + group + "</extra>"))
    fig.update_layout(barmode="overlay", bargap=0.3)
    style_fig(fig, height=420, margin=dict(l=8, r=56, t=36, b=8), legend=True)
    fig.update_yaxes(categoryorder="array", categoryarray=[f for f, _ in ordered], showgrid=False,
                     tickfont=dict(family=FONT_MONO, size=13, color="#E2E8F0"))
    fig.update_xaxes(range=[0, 0.64], title_text="Impurity-based importance")
    return fig


# =============================================================================
#  THEME (custom CSS)
# =============================================================================
CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600&family=Space+Grotesk:wght@400;500;600;700&display=swap');

:root{
  --txt:#E2E8F0; --dim:#94A3B8; --faint:#64748B;
  --glass:rgba(15,23,42,.65); --edge:rgba(56,189,248,.20); --edge2:rgba(56,189,248,.42);
  --star:#F59E0B; --star2:#FDE047; --galaxy:#06B6D4; --galaxy2:#38BDF8; --qso:#A855F7; --qso2:#EC4899;
  --fd:'Space Grotesk','Segoe UI',system-ui,sans-serif;
  --fb:'Inter',system-ui,-apple-system,'Segoe UI',sans-serif;
  --fm:'JetBrains Mono',ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
}

/* ---------- page shell ---------- */
.stApp,[data-testid="stApp"]{
  background:radial-gradient(120% 90% at 18% 0%,#0B1124 0%,#070C1D 48%,#050814 100%) fixed !important;
  color:var(--txt); font-family:var(--fb); color-scheme:dark;
}
[data-testid="stAppViewContainer"],[data-testid="stMain"],section.main{background:transparent !important}
[data-testid="stHeader"]{background:transparent !important}
#MainMenu,footer,[data-testid="stToolbar"],[data-testid="stDecoration"],[data-testid="stStatusWidget"]{
  display:none !important; visibility:hidden !important}
.block-container,[data-testid="stMainBlockContainer"]{padding:1.1rem 2rem 4rem !important; max-width:1480px !important}
::-webkit-scrollbar{width:10px;height:10px}
::-webkit-scrollbar-thumb{background:rgba(56,189,248,.25);border-radius:8px}
::-webkit-scrollbar-track{background:transparent}

/* ---------- typography ---------- */
.stApp h1,.stApp h2,.stApp h3,.stApp h4{font-family:var(--fd) !important;color:#F1F5F9 !important;letter-spacing:.01em}
.stApp p,.stApp li{font-family:var(--fb)}
.stApp [data-testid="stMarkdownContainer"] p,.stApp [data-testid="stMarkdownContainer"] li{color:var(--txt)}
.stApp [data-testid="stCaptionContainer"],.stApp [data-testid="stCaptionContainer"] p{color:var(--dim) !important}
.stApp [data-testid="stWidgetLabel"] p,.stApp label p{font:500 .8rem var(--fb) !important;color:var(--dim) !important;letter-spacing:.02em}
.sec{margin:2px 0 10px}
.sec-title{font:600 1.08rem var(--fd);color:#F1F5F9}
.sec-sub{font:400 .84rem/1.5 var(--fb);color:var(--dim);margin-top:2px;max-width:74ch}
.fine{font:400 .78rem/1.55 var(--fb);color:var(--faint);margin-top:8px;max-width:90ch}
.mono{font-family:var(--fm)}

/* ---------- glass panels ---------- */
div[class*="st-key-glass-"]{
  background:var(--glass); backdrop-filter:blur(14px); -webkit-backdrop-filter:blur(14px);
  border:1px solid var(--edge); border-radius:18px; padding:1.05rem 1.2rem 1.8rem;
  box-shadow:0 8px 40px rgba(2,6,23,.55),inset 0 1px 0 rgba(255,255,255,.04);
  transition:border-color .25s,box-shadow .25s;
}
div[class*="st-key-glass-"]:hover{border-color:var(--edge2);box-shadow:0 10px 44px rgba(2,6,23,.6),0 0 30px rgba(56,189,248,.10),inset 0 1px 0 rgba(255,255,255,.06)}

/* ---------- hero ---------- */
.hero{position:relative;overflow:hidden;border-radius:24px;padding:28px 34px 24px;margin:0 0 16px;
  background:radial-gradient(760px 300px at 88% -25%,rgba(168,85,247,.22),transparent 62%),
             radial-gradient(640px 280px at 8% 125%,rgba(6,182,212,.20),transparent 62%),var(--glass);
  border:1px solid var(--edge);backdrop-filter:blur(14px);-webkit-backdrop-filter:blur(14px);
  box-shadow:0 20px 60px rgba(2,6,23,.6),0 0 44px rgba(56,189,248,.08)}
.hero .stars{position:absolute;inset:0;pointer-events:none}
.hero .stars.s1{background-repeat:repeat;background-size:380px 260px;opacity:.9;animation:drift 160s linear infinite,twinkle 6s ease-in-out infinite alternate;
  background-image:
  radial-gradient(1.3px 1.3px at 8% 22%,#fff,transparent 70%),radial-gradient(1px 1px at 21% 64%,rgba(186,230,253,.95),transparent 70%),
  radial-gradient(1.6px 1.6px at 34% 12%,#fff,transparent 70%),radial-gradient(1px 1px at 47% 80%,rgba(255,255,255,.8),transparent 70%),
  radial-gradient(1.2px 1.2px at 58% 38%,rgba(253,224,71,.95),transparent 70%),radial-gradient(1px 1px at 69% 70%,#fff,transparent 70%),
  radial-gradient(1.5px 1.5px at 78% 18%,rgba(233,213,255,.95),transparent 70%),radial-gradient(1px 1px at 88% 52%,#fff,transparent 70%),
  radial-gradient(1.2px 1.2px at 94% 86%,rgba(186,230,253,.9),transparent 70%),radial-gradient(1px 1px at 14% 90%,rgba(255,255,255,.8),transparent 70%)}
.hero .stars.s2{background-repeat:repeat;background-size:560px 340px;opacity:.65;animation:drift 260s linear infinite reverse,twinkle 9s ease-in-out 2s infinite alternate;
  background-image:
  radial-gradient(1px 1px at 12% 40%,#fff,transparent 70%),radial-gradient(1.4px 1.4px at 29% 18%,rgba(186,230,253,.95),transparent 70%),
  radial-gradient(1px 1px at 41% 74%,#fff,transparent 70%),radial-gradient(1.2px 1.2px at 63% 10%,rgba(255,255,255,.9),transparent 70%),
  radial-gradient(1px 1px at 72% 58%,rgba(253,224,71,.85),transparent 70%),radial-gradient(1.3px 1.3px at 90% 30%,#fff,transparent 70%),
  radial-gradient(1px 1px at 97% 78%,rgba(233,213,255,.9),transparent 70%)}
.hero .neb{position:absolute;border-radius:50%;filter:blur(48px);pointer-events:none;animation:float 22s ease-in-out infinite alternate}
.hero .neb.n1{width:340px;height:240px;right:-70px;top:-100px;background:radial-gradient(circle,rgba(168,85,247,.55),transparent 68%)}
.hero .neb.n2{width:300px;height:220px;left:30%;bottom:-130px;background:radial-gradient(circle,rgba(6,182,212,.45),transparent 68%);animation-delay:-8s}
.hero .neb.n3{width:220px;height:160px;left:-60px;top:-40px;background:radial-gradient(circle,rgba(245,158,11,.30),transparent 68%);animation-delay:-14s}
.hero-inner{position:relative;display:flex;gap:22px;align-items:center}
.emblem-wrap{flex:0 0 104px;height:104px;filter:drop-shadow(0 0 16px rgba(56,189,248,.55))}
.emblem{width:100%;height:100%;display:block}
.emblem .spin{animation:spin 38s linear infinite}
.emblem .spin.rev{animation-duration:52s;animation-direction:reverse}
.hero-text{min-width:0}
.hero-title{font:700 clamp(1.45rem,2.7vw,2.45rem)/1.12 var(--fd);letter-spacing:.05em;color:#F8FAFC;text-shadow:0 0 30px rgba(56,189,248,.35)}
.hero-title .alt{display:block;margin-top:8px;font-size:.56em;font-weight:500;letter-spacing:.16em;color:#93C5FD;text-shadow:0 0 22px rgba(147,197,253,.35)}
.hero-sub{margin:10px 0 0;max-width:78ch;font:400 .95rem/1.6 var(--fb);color:#B6C2D6}
.pills{position:relative;display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin-top:20px}
.pill{display:flex;flex-direction:column;gap:3px;padding:11px 16px;border-radius:14px;background:rgba(2,6,23,.46);
  border:1px solid rgba(56,189,248,.26);box-shadow:0 0 18px rgba(56,189,248,.10),inset 0 0 18px rgba(56,189,248,.04);
  transition:box-shadow .25s,border-color .25s,transform .25s}
.pill:hover{border-color:rgba(56,189,248,.65);box-shadow:0 0 28px rgba(56,189,248,.34),inset 0 0 18px rgba(56,189,248,.08);transform:translateY(-1px)}
.pill .k{font:500 .74rem var(--fb);color:var(--dim)}
.pill .v{font:600 1.12rem var(--fm);color:#F8FAFC;text-shadow:0 0 14px rgba(125,211,252,.45)}

/* ---------- tabs ---------- */
.stTabs [role="tablist"],.stTabs [data-baseweb="tab-list"]{gap:6px;background:rgba(15,23,42,.55) !important;border:1px solid var(--edge);border-radius:14px;padding:6px;
  backdrop-filter:blur(14px);-webkit-backdrop-filter:blur(14px);flex-wrap:wrap;box-shadow:0 6px 28px rgba(2,6,23,.4)}
[data-testid="stTabs"]>[data-orientation]{border-bottom:none !important;box-shadow:none !important}
.stTabs [role="tablist"]::after{content:none !important;display:none !important}
.stTabs [role="tab"]{height:auto;padding:10px 18px;border-radius:10px;background:transparent !important;color:var(--dim) !important;
  font:600 .92rem var(--fd);transition:color .2s,background .2s,box-shadow .2s;border:none}
.stTabs [role="tab"] [data-testid="stMarkdownContainer"] p{color:inherit !important;font:inherit !important;margin:0}
.stTabs [role="tab"]:hover{color:#F1F5F9 !important;background:rgba(56,189,248,.08) !important}
.stTabs [role="tab"][aria-selected="true"]{color:#F8FAFC !important;
  background:linear-gradient(135deg,rgba(56,189,248,.20),rgba(168,85,247,.20)) !important;
  box-shadow:inset 0 0 0 1px rgba(56,189,248,.40),0 0 22px rgba(56,189,248,.18)}
.stTabs [role="tab"]:focus-visible{outline:2px solid #7DD3FC;outline-offset:1px}
.stTabs .react-aria-SelectionIndicator,.stTabs [data-baseweb="tab-highlight"],.stTabs [data-baseweb="tab-border"]{display:none !important}
.stTabs [role="tabpanel"],.stTabs [data-baseweb="tab-panel"]{padding-top:1.1rem}

/* ---------- buttons ---------- */
.stButton>button,.stDownloadButton>button{font:600 .92rem var(--fd);border-radius:12px;padding:.62rem 1rem;color:#E2E8F0;
  background:rgba(15,23,42,.72);border:1px solid var(--edge2);transition:box-shadow .22s,border-color .22s,transform .22s,background .22s}
.stButton>button:hover,.stDownloadButton>button:hover{color:#F8FAFC;border-color:rgba(56,189,248,.85);background:rgba(56,189,248,.10);
  box-shadow:0 0 24px rgba(56,189,248,.35);transform:translateY(-1px)}
.stButton>button:active,.stDownloadButton>button:active{transform:translateY(0)}
.stButton>button:focus-visible,.stDownloadButton>button:focus-visible{outline:2px solid #7DD3FC;outline-offset:2px}
.st-key-preset_star button{border-color:rgba(245,158,11,.55) !important;color:#FDE047 !important;background:rgba(245,158,11,.08) !important}
.st-key-preset_star button:hover{border-color:#F59E0B !important;box-shadow:0 0 26px rgba(245,158,11,.45) !important;background:rgba(245,158,11,.16) !important}
.st-key-preset_galaxy button{border-color:rgba(6,182,212,.55) !important;color:#7DD3FC !important;background:rgba(6,182,212,.08) !important}
.st-key-preset_galaxy button:hover{border-color:#06B6D4 !important;box-shadow:0 0 26px rgba(6,182,212,.45) !important;background:rgba(6,182,212,.16) !important}
.st-key-preset_qso button{border-color:rgba(168,85,247,.55) !important;color:#E879F9 !important;background:rgba(168,85,247,.08) !important}
.st-key-preset_qso button:hover{border-color:#A855F7 !important;box-shadow:0 0 26px rgba(168,85,247,.5) !important;background:rgba(168,85,247,.16) !important}
.st-key-dl_predictions button{border-color:rgba(52,211,153,.6) !important;color:#6EE7B7 !important;background:rgba(52,211,153,.08) !important}
.st-key-dl_predictions button:hover{box-shadow:0 0 26px rgba(52,211,153,.4) !important;background:rgba(52,211,153,.16) !important}

/* ---------- inputs ---------- */
[data-testid="stNumberInputContainer"],[data-testid="stNumberInput"] [data-baseweb="input"]{background:rgba(2,6,23,.66) !important;
  border:1px solid rgba(148,163,184,.26) !important;border-radius:10px !important;overflow:hidden;transition:border-color .2s,box-shadow .2s}
[data-testid="stNumberInput"] [data-baseweb="base-input"]{background:transparent !important}
[data-testid="stNumberInputContainer"]:focus-within,[data-testid="stNumberInput"] [data-baseweb="input"]:focus-within{
  border-color:#38BDF8 !important;box-shadow:0 0 0 1px #38BDF8,0 0 18px rgba(56,189,248,.35) !important}
[data-testid="stNumberInputField"],[data-testid="stNumberInput"] input{color:#F1F5F9 !important;-webkit-text-fill-color:#F1F5F9 !important;
  font-family:var(--fm) !important;font-size:.95rem !important;background:transparent !important;caret-color:#7DD3FC}
[data-testid="stNumberInputStepUp"],[data-testid="stNumberInputStepDown"]{background:rgba(56,189,248,.08) !important;color:#94A3B8 !important}
[data-testid="stNumberInputStepUp"]:hover,[data-testid="stNumberInputStepDown"]:hover{background:rgba(56,189,248,.24) !important;color:#F1F5F9 !important}
[data-testid="stSlider"] [data-testid="stSliderThumbValue"] p,[data-testid="stSlider"] [data-testid="stSliderTickBar"] p{font-family:var(--fm) !important}
[data-testid="stSlider"]{padding:0 .35rem}

/* ---------- expanders / uploader / alerts / dataframe ---------- */
[data-testid="stExpander"]{background:transparent !important;border:none !important}
[data-testid="stExpander"] details{background:var(--glass) !important;border:1px solid var(--edge) !important;border-radius:16px !important;
  backdrop-filter:blur(14px);-webkit-backdrop-filter:blur(14px);box-shadow:0 8px 32px rgba(2,6,23,.45);transition:border-color .25s,box-shadow .25s}
[data-testid="stExpander"] details:hover{border-color:var(--edge2) !important;box-shadow:0 8px 32px rgba(2,6,23,.5),0 0 26px rgba(56,189,248,.10)}
[data-testid="stExpanderDetails"]{border-top:1px solid rgba(56,189,248,.16) !important}
[data-testid="stExpander"] summary{padding:.7rem 1rem !important;background:transparent !important;border-radius:16px}
[data-testid="stExpander"] summary:hover{background:rgba(56,189,248,.06) !important}
[data-testid="stExpander"] summary [data-testid="stIconMaterial"]{color:#7DD3FC !important}
[data-testid="stExpander"] summary p{font:600 .98rem var(--fd) !important;color:#F1F5F9 !important}
[data-testid="stFileUploaderDropzone"]{background:rgba(15,23,42,.55) !important;border:1.5px dashed rgba(56,189,248,.5) !important;border-radius:16px !important;transition:box-shadow .25s,border-color .25s}
[data-testid="stFileUploaderDropzone"]:hover{border-color:#38BDF8 !important;box-shadow:0 0 28px rgba(56,189,248,.25)}
[data-testid="stFileUploaderDropzone"] *{color:#CBD5E1}
[data-testid="stFileUploaderDropzone"] button{border:1px solid var(--edge2) !important;background:rgba(56,189,248,.10) !important;color:#E0F2FE !important;border-radius:10px !important}
[data-testid="stAlert"]{background:rgba(15,23,42,.7) !important;border:1px solid var(--edge) !important;border-radius:14px !important}
[data-testid="stDataFrame"]{border:1px solid var(--edge);border-radius:14px;overflow:hidden;box-shadow:0 6px 28px rgba(2,6,23,.5)}

/* ---------- sidebar ---------- */
[data-testid="stSidebar"]{background:linear-gradient(180deg,rgba(11,17,36,.97),rgba(5,8,20,.99)) !important;border-right:1px solid var(--edge)}
[data-testid="stSidebar"] [data-testid="stSidebarContent"]{padding-top:.4rem}
.side-brand{display:flex;gap:12px;align-items:center;padding:6px 2px 14px;border-bottom:1px solid var(--edge);margin-bottom:14px}
.side-brand .emblem{width:46px;height:46px;flex:0 0 46px;filter:drop-shadow(0 0 8px rgba(56,189,248,.5))}
.side-brand .name{font:700 1.02rem var(--fd);color:#F8FAFC;letter-spacing:.03em}
.side-brand .tag{font:400 .76rem var(--fb);color:var(--dim)}
.side-h{font:600 .86rem var(--fd);color:#F1F5F9;margin:16px 0 8px}
.side-row{display:flex;gap:10px;align-items:flex-start;padding:7px 10px;border-radius:10px;background:rgba(15,23,42,.6);border:1px solid rgba(148,163,184,.12);margin-bottom:6px}
.side-row .dot{flex:0 0 9px;height:9px;border-radius:50%;margin-top:6px}
.dot.ok{background:#34D399;box-shadow:0 0 10px #34D399}
.dot.bad{background:#FB7185;box-shadow:0 0 10px #FB7185}
.dot.warn{background:#FBBF24;box-shadow:0 0 10px #FBBF24}
.side-row .f{font:500 .8rem var(--fm);color:#E2E8F0;word-break:break-all}
.side-row .d{font:400 .74rem var(--fb);color:var(--faint)}
.side-kv{display:flex;justify-content:space-between;gap:10px;padding:6px 2px;border-bottom:1px solid rgba(148,163,184,.10);font:400 .82rem var(--fb);color:var(--dim)}
.side-kv .v{font:500 .82rem var(--fm);color:#E2E8F0;text-align:right}
.feat-grid{display:flex;flex-wrap:wrap;gap:6px}
.feat{font:500 .76rem var(--fm);color:#BAE6FD;background:rgba(56,189,248,.08);border:1px solid rgba(56,189,248,.25);border-radius:8px;padding:3px 8px}
.side-warn{margin-top:10px;padding:10px 12px;border-radius:12px;background:rgba(251,191,36,.08);border:1px solid rgba(251,191,36,.4);font:400 .78rem/1.5 var(--fb);color:#FDE68A}
.side-note{margin-top:14px;font:400 .78rem/1.55 var(--fb);color:var(--faint)}

/* ---------- diagnostic / empty / notices ---------- */
.diag{position:relative;border-radius:20px;padding:22px 26px;margin:6px 0 10px;
  background:radial-gradient(520px 220px at 100% 0%,rgba(251,113,133,.16),transparent 70%),var(--glass);
  border:1px solid rgba(251,113,133,.5);box-shadow:0 0 36px rgba(251,113,133,.14)}
.diag.info{border-color:var(--edge2);background:radial-gradient(520px 220px at 100% 0%,rgba(56,189,248,.14),transparent 70%),var(--glass);box-shadow:0 0 36px rgba(56,189,248,.10)}
.diag-h{font:600 1.2rem var(--fd);color:#F8FAFC;margin-bottom:6px}
.diag-p{font:400 .92rem/1.6 var(--fb);color:#CBD5E1;margin:0 0 12px;max-width:80ch}
.diag-list{display:grid;gap:8px;margin:10px 0}
.diag-item{display:flex;gap:12px;align-items:flex-start;padding:9px 12px;border-radius:12px;background:rgba(2,6,23,.5);border:1px solid rgba(148,163,184,.14)}
.diag-item .dot{flex:0 0 9px;height:9px;border-radius:50%;margin-top:6px}
.diag-item .f{font:600 .88rem var(--fm);color:#F1F5F9}
.diag-item .d{font:400 .82rem/1.5 var(--fb);color:var(--dim);word-break:break-word}
.diag code{font:500 .82rem var(--fm);color:#FDA4AF;background:rgba(2,6,23,.6);padding:1px 6px;border-radius:6px}
.chipset{display:flex;flex-wrap:wrap;gap:6px;margin-top:10px}
.chipset span{font:500 .8rem var(--fm);color:#BAE6FD;background:rgba(56,189,248,.08);border:1px solid rgba(56,189,248,.26);border-radius:8px;padding:3px 9px}
.status-chip{display:inline-flex;gap:8px;align-items:center;font:500 .82rem var(--fb);color:var(--dim);padding:6px 12px;border-radius:999px;
  background:rgba(15,23,42,.6);border:1px solid rgba(148,163,184,.18)}
.status-chip b{font:600 .82rem var(--fm);color:#F1F5F9}
.status-chip .dot{width:8px;height:8px;border-radius:50%;background:#64748B}
.notice{margin-top:12px;padding:11px 14px;border-radius:14px;background:rgba(251,191,36,.07);border:1px solid rgba(251,191,36,.38);font:400 .86rem/1.5 var(--fb);color:#FDE68A}

/* ---------- redshift regime strip ---------- */
.regime{margin:2px 0 6px}
.regime-bar{position:relative;display:flex;height:10px;border-radius:999px;overflow:visible;background:rgba(148,163,184,.12)}
.regime-bar .seg{display:block;height:100%}
.regime-bar .s1{width:18%;background:linear-gradient(90deg,rgba(245,158,11,.75),rgba(253,224,71,.75));border-radius:999px 0 0 999px}
.regime-bar .s2{width:34%;background:linear-gradient(90deg,rgba(6,182,212,.75),rgba(56,189,248,.75))}
.regime-bar .s3{width:48%;background:linear-gradient(90deg,rgba(168,85,247,.75),rgba(236,72,153,.75));border-radius:0 999px 999px 0}
.regime-bar .mark{position:absolute;top:-5px;width:4px;height:20px;margin-left:-2px;border-radius:3px;background:#F8FAFC;box-shadow:0 0 12px #fff,0 0 22px rgba(125,211,252,.9);transition:left .25s ease}
.regime-legend{display:flex;margin-top:8px;font:400 .74rem/1.35 var(--fb);color:var(--dim)}
.regime-legend span{display:block}
.regime-legend .l1{width:18%}.regime-legend .l2{width:34%}.regime-legend .l3{width:48%;text-align:right}

/* ---------- verdict card ---------- */
.verdict{position:relative;overflow:hidden;border-radius:22px;padding:22px 24px 20px;
  background:radial-gradient(540px 260px at 100% 0%,rgba(var(--rgb),.30),transparent 66%),linear-gradient(160deg,rgba(var(--rgb),.15),rgba(15,23,42,.78) 58%);
  border:1px solid rgba(var(--rgb),.6);backdrop-filter:blur(14px);-webkit-backdrop-filter:blur(14px);
  box-shadow:0 0 0 1px rgba(var(--rgb),.10),0 0 48px rgba(var(--rgb),.30),inset 0 0 44px rgba(var(--rgb),.08)}
.verdict{margin-bottom:1.15rem}
.notice{margin-bottom:1.15rem}
.v-top{display:flex;gap:20px;align-items:center}
.v-icon{flex:0 0 92px;height:92px;filter:drop-shadow(0 0 14px rgba(var(--rgb),.85))}
.cls-icon{width:100%;height:100%;display:block}
.v-main{flex:1;min-width:0}
.v-kicker{font:500 .8rem var(--fb);color:rgba(226,232,240,.72)}
.v-class{font:700 clamp(1.9rem,3.2vw,2.6rem)/1.05 var(--fd);letter-spacing:.07em;color:var(--hi);text-shadow:0 0 26px rgba(var(--rgb),.8);margin:2px 0 4px}
.v-desc{font:400 .86rem/1.4 var(--fb);color:#CBD5E1}
.v-ring{flex:0 0 108px;width:108px;height:108px;border-radius:50%;display:grid;place-items:center;
  background:conic-gradient(var(--c1) calc(var(--p) * 1%),rgba(148,163,184,.16) 0);box-shadow:0 0 28px rgba(var(--rgb),.4)}
.v-ring::before{content:"";grid-area:1/1;width:86px;height:86px;border-radius:50%;background:#0A1022}
.v-ring .in{grid-area:1/1;text-align:center;line-height:1.1}
.v-ring .n{display:block;font:600 1.25rem var(--fm);color:#F8FAFC}
.v-ring .l{display:block;font:400 .68rem var(--fb);color:var(--dim);margin-top:2px}
.v-why{margin-top:16px;padding-top:14px;border-top:1px solid rgba(var(--rgb),.28);font:400 .93rem/1.62 var(--fb);color:#D5DEEC}
.v-tele{display:flex;flex-wrap:wrap;gap:8px;margin-top:14px}
.tele{display:flex;flex-direction:column;gap:1px;padding:7px 12px;border-radius:12px;background:rgba(2,6,23,.5);border:1px solid rgba(var(--rgb),.3)}
.tele .k{font:400 .7rem var(--fb);color:var(--dim)}
.tele .v{font:600 .9rem var(--fm);color:#F8FAFC}

/* ---------- color-index telemetry ---------- */
.idx-row{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;margin-top:6px}
.idx{padding:9px 12px;border-radius:12px;background:rgba(2,6,23,.5);border:1px solid rgba(56,189,248,.24);
  transition:box-shadow .25s,border-color .25s}
.idx:hover{border-color:rgba(56,189,248,.6);box-shadow:0 0 20px rgba(56,189,248,.25)}
.idx .k{display:block;font:500 .78rem var(--fm);color:var(--dim)}
.idx .v{display:block;font:600 1.2rem var(--fm);color:#F8FAFC;text-shadow:0 0 12px rgba(125,211,252,.4)}

/* ---------- batch KPIs ---------- */
.kpi-row{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:12px;margin:6px 0 14px}
.kpi{--a:56,189,248;padding:14px 16px;border-radius:16px;background:linear-gradient(160deg,rgba(var(--a),.12),rgba(15,23,42,.7) 60%);
  border:1px solid rgba(var(--a),.4);box-shadow:0 0 26px rgba(var(--a),.12);transition:box-shadow .25s,border-color .25s}
.kpi:hover{border-color:rgba(var(--a),.85);box-shadow:0 0 34px rgba(var(--a),.35)}
.kpi .k{font:500 .8rem var(--fb);color:var(--dim)}
.kpi .v{font:600 1.7rem var(--fm);color:#F8FAFC;margin-top:2px;text-shadow:0 0 18px rgba(var(--a),.55)}
.kpi .h{font:400 .74rem var(--fb);color:var(--faint);margin-top:2px}
.kpi.galaxy{--a:6,182,212}.kpi.qso{--a:168,85,247}.kpi.star{--a:245,158,11}.kpi.ok{--a:52,211,153}

/* ---------- benchmark ---------- */
.score-row{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px;margin:6px 0 4px}
.score{padding:16px 18px;border-radius:18px;background:rgba(15,23,42,.6);border:1px solid rgba(148,163,184,.2);transition:box-shadow .25s,border-color .25s}
.score:hover{border-color:var(--edge2);box-shadow:0 0 28px rgba(56,189,248,.14)}
.score.win{background:linear-gradient(160deg,rgba(52,211,153,.13),rgba(15,23,42,.7) 60%);border-color:rgba(52,211,153,.55);box-shadow:0 0 34px rgba(52,211,153,.14)}
.s-head{display:flex;justify-content:space-between;align-items:flex-start;gap:8px;margin-bottom:12px}
.s-model{font:600 1.02rem var(--fd);color:#F8FAFC}
.s-fam{font:400 .8rem var(--fb);color:var(--dim)}
.badge{font:600 .72rem var(--fb);color:#022C22;background:#34D399;border-radius:999px;padding:3px 10px;box-shadow:0 0 14px rgba(52,211,153,.6)}
.s-grid{display:grid;grid-template-columns:1fr 1fr;gap:10px 14px}
.s-grid .k{display:block;font:400 .74rem var(--fb);color:var(--faint)}
.s-grid .v{display:block;font:600 1.02rem var(--fm);color:#E2E8F0}
.s-grid .v.hi{color:#F8FAFC;text-shadow:0 0 12px rgba(125,211,252,.5)}
.s-foot{margin-top:12px;padding-top:10px;border-top:1px solid rgba(148,163,184,.14);font:400 .78rem var(--fb);color:var(--dim)}
.bigstat-row{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px;margin-bottom:12px}
.bigstat{padding:12px 14px;border-radius:14px;background:rgba(2,6,23,.5);border:1px solid rgba(56,189,248,.26)}
.bigstat .n{display:block;font:600 1.45rem var(--fm);color:#F8FAFC;text-shadow:0 0 16px rgba(125,211,252,.45)}
.bigstat .l{display:block;font:400 .76rem/1.35 var(--fb);color:var(--dim);margin-top:2px}
.rowstats{display:grid;gap:8px;margin-top:6px}
.rowstat{display:grid;grid-template-columns:70px 1fr 58px;gap:10px;align-items:center;font:500 .8rem var(--fm);color:#CBD5E1}
.rowstat .bar{height:8px;border-radius:999px;background:rgba(148,163,184,.14);overflow:hidden}
.rowstat .bar i{display:block;height:100%;border-radius:999px}
.rowstat .p{text-align:right;color:#F1F5F9}
.callout{padding:14px 16px;border-radius:14px;background:rgba(2,6,23,.5);border:1px solid rgba(52,211,153,.4);margin-top:10px}
.callout.warn{border-color:rgba(251,113,133,.5);background:linear-gradient(160deg,rgba(251,113,133,.09),rgba(2,6,23,.5) 70%)}
.callout .h{font:600 .94rem var(--fd);color:#F1F5F9;margin-bottom:4px}
.callout p{margin:0;font:400 .88rem/1.6 var(--fb);color:#CBD5E1}
.stack{display:flex;height:16px;border-radius:999px;overflow:hidden;margin:10px 0 6px;box-shadow:0 0 18px rgba(2,6,23,.6)}
.stack i{display:block;height:100%}
.stack-legend{display:flex;flex-wrap:wrap;gap:6px 16px;font:400 .78rem var(--fb);color:var(--dim)}
.stack-legend b{font:600 .78rem var(--fm);color:#F1F5F9}
.sw{display:inline-block;width:9px;height:9px;border-radius:3px;margin-right:6px}

/* ---------- guide ---------- */
.obj-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}
.obj{--rgb:6,182,212;position:relative;padding:18px 20px;border-radius:20px;overflow:hidden;
  background:radial-gradient(360px 200px at 100% 0%,rgba(var(--rgb),.22),transparent 70%),linear-gradient(160deg,rgba(var(--rgb),.10),rgba(15,23,42,.72) 60%);
  border:1px solid rgba(var(--rgb),.45);transition:box-shadow .25s,border-color .25s}
.obj:hover{border-color:rgba(var(--rgb),.9);box-shadow:0 0 36px rgba(var(--rgb),.28)}
.obj{display:flex;flex-direction:column}
.obj .ic{width:64px;height:64px;filter:drop-shadow(0 0 10px rgba(var(--rgb),.8));margin-bottom:8px}
.obj .t{font:700 1.3rem var(--fd);letter-spacing:.05em;color:var(--hi)}
.obj .s{font:400 .8rem var(--fb);color:var(--dim);margin-bottom:8px}
.obj p{margin:0 0 10px;font:400 .88rem/1.6 var(--fb);color:#CBD5E1}
.facts{display:grid;gap:6px;margin-top:auto;padding-top:8px}
.fact{display:flex;justify-content:space-between;gap:10px;padding:6px 0;border-top:1px solid rgba(var(--rgb),.22);font:400 .8rem var(--fb);color:var(--dim)}
.fact b{font:600 .8rem var(--fm);color:#F1F5F9;text-align:right}
.ruler{position:relative;height:96px;margin:6px 0 4px}
.ruler-bar{position:absolute;left:0;right:0;top:34px;height:16px;border-radius:999px;
  background:linear-gradient(90deg,#1B1038 0%,#2D1B69 8%,#6D28D9 14%,#2563EB 21.5%,#06B6D4 26%,#22C55E 33%,#EAB308 39%,#F97316 43%,#EF4444 48%,#B91C1C 62%,#5B1212 80%,#2A0A0A 100%);
  box-shadow:0 0 24px rgba(56,189,248,.18)}
.pass{position:absolute;top:22px;height:40px;border-radius:10px;border:1.5px solid rgba(248,250,252,.9);background:rgba(248,250,252,.10);
  box-shadow:0 0 16px rgba(248,250,252,.25);display:grid;place-items:center;font:600 .95rem var(--fm);color:#F8FAFC}
.ticks{position:absolute;left:0;right:0;top:68px;height:22px;font:400 .72rem var(--fm);color:var(--faint)}
.ticks span{position:absolute;transform:translateX(-50%)}
.band-grid{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:10px;margin-top:10px}
.band{padding:12px 14px;border-radius:14px;background:rgba(2,6,23,.5);border:1px solid rgba(56,189,248,.24)}
.band .b{font:700 1.5rem var(--fm);color:#F8FAFC}
.band .w{font:500 .8rem var(--fm);color:#7DD3FC}
.band .d{margin-top:6px;font:400 .78rem/1.5 var(--fb);color:var(--dim)}
.imb{display:flex;height:44px;border-radius:14px;overflow:hidden;margin:8px 0 8px;box-shadow:0 0 22px rgba(2,6,23,.6)}
.imb i{display:grid;place-items:center;font:600 .88rem var(--fm);color:#0B1124;font-style:normal}
.flow{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:20px;margin-top:8px}
.flow.four{grid-template-columns:repeat(4,minmax(0,1fr))}
.step{position:relative;padding:14px 14px 14px;border-radius:16px;background:rgba(15,23,42,.7);border:1px solid var(--edge);transition:box-shadow .25s,border-color .25s}
.step:hover{border-color:var(--edge2);box-shadow:0 0 26px rgba(56,189,248,.2)}
.step:not(:last-child)::after{content:"";position:absolute;right:-13px;top:50%;width:9px;height:9px;margin-top:-5px;
  border-top:2px solid rgba(56,189,248,.75);border-right:2px solid rgba(56,189,248,.75);transform:rotate(45deg)}
.step .n{display:inline-grid;place-items:center;width:26px;height:26px;border-radius:50%;font:600 .78rem var(--fm);color:#E0F2FE;
  background:rgba(56,189,248,.14);border:1px solid rgba(56,189,248,.5);margin-bottom:8px}
.step .h{font:600 .92rem var(--fd);color:#F1F5F9;margin-bottom:4px}
.step .p{font:400 .8rem/1.5 var(--fb);color:var(--dim)}
.step code{font:500 .76rem var(--fm);color:#7DD3FC;background:none;padding:0}

/* ---------- motion ---------- */
@keyframes spin{to{transform:rotate(360deg)}}
@keyframes drift{from{background-position:0 0}to{background-position:-760px 260px}}
@keyframes twinkle{from{opacity:.45}to{opacity:1}}
@keyframes float{from{transform:translate3d(0,0,0) scale(1)}to{transform:translate3d(-40px,22px,0) scale(1.15)}}
@media (prefers-reduced-motion:reduce){*,*::before,*::after{animation:none !important;transition:none !important}}

/* ---------- responsive ---------- */
@media (max-width:1100px){
  .flow{grid-template-columns:repeat(3,minmax(0,1fr))}
  .flow .step::after{display:none}
  .band-grid{grid-template-columns:repeat(3,minmax(0,1fr))}
}
@media (max-width:900px){
  .block-container,[data-testid="stMainBlockContainer"]{padding:.8rem 1rem 3rem !important}
  .hero{padding:20px 18px}.hero-inner{flex-direction:column;align-items:flex-start}
  .pills,.kpi-row,.idx-row,.score-row,.obj-grid,.bigstat-row{grid-template-columns:repeat(2,minmax(0,1fr))}
  .v-top{flex-wrap:wrap}.v-ring{margin-left:auto}
  .flow,.flow.four{grid-template-columns:repeat(2,minmax(0,1fr))}
  .band-grid{grid-template-columns:repeat(2,minmax(0,1fr))}
}
@media (max-width:560px){.pills,.kpi-row,.score-row,.obj-grid,.bigstat-row{grid-template-columns:1fr}}
"""


# Streamlit paints slider tracks with the theme's primary colour. Without a configured primaryColor this hue
# shift turns the default red into the observatory cyan; with the recommended config.toml it is skipped.
SLIDER_HUE_FIX = '[data-testid="stSlider"]{filter:hue-rotate(200deg) saturate(1.3)}'


def inject_custom_css() -> None:
    extra = "" if st.get_option("theme.primaryColor") else SLIDER_HUE_FIX
    st.markdown(f"<style>{CUSTOM_CSS}{extra}</style>", unsafe_allow_html=True)


# =============================================================================
#  SESSION STATE  (presets reliably drive every input widget)
# =============================================================================
def apply_preset(name: str) -> None:
    """Button callback: runs before the rerun, so every widget picks up the new values."""
    values = PRESETS[name]
    for feat in FEATURES:
        st.session_state[f"in_{feat}"] = values[feat]
    st.session_state["in_redshift_sl"] = values["redshift"]
    st.session_state["active_preset"] = name


def _touch_inputs() -> None:
    st.session_state["active_preset"] = None


def _sync_redshift(source: str) -> None:
    value = float(st.session_state[source])
    st.session_state["in_redshift"] = value
    st.session_state["in_redshift_sl"] = value
    st.session_state["active_preset"] = None


def init_state() -> None:
    if "state_ready" not in st.session_state:
        apply_preset("GALAXY")
        st.session_state["state_ready"] = True
        st.session_state["use_sample"] = False


def _use_sample() -> None:
    st.session_state["use_sample"] = True


# =============================================================================
#  HERO + SIDEBAR + DIAGNOSTICS
# =============================================================================
def render_hero() -> None:
    cv_text = f"{WINNER['cv'] * 100:.2f}% \u00b1 {WINNER['cv_std'] * 100:.2f}%"
    html_block(f"""
    <div class="hero">
      <div class="stars s1"></div><div class="stars s2"></div>
      <div class="neb n1"></div><div class="neb n2"></div><div class="neb n3"></div>
      <div class="hero-inner">
        <div class="emblem-wrap">{emblem_svg("hero")}</div>
        <div class="hero-text">
          <div class="hero-title">STELLAR INTELLIGENCE <span class="alt">// SDSS SPECTRAL CLASSIFIER</span></div>
          <p class="hero-sub">A machine-learning pipeline over 100,000 Sloan Digital Sky Survey observations. Five-band
          photometry, spectroscopic redshift and survey metadata go in; a tuned Random Forest tells stars, galaxies and
          quasars apart.</p>
        </div>
      </div>
      <div class="pills">
        <div class="pill" title="99,999 objects remain after removing the -9999 sensor-fault row"><span class="k">Dataset</span><span class="v">100,000 Objects</span></div>
        <div class="pill"><span class="k">Winning model</span><span class="v">Tuned Random Forest</span></div>
        <div class="pill"><span class="k">Test macro F1</span><span class="v">{WINNER['test'] * 100:.2f}%</span></div>
        <div class="pill"><span class="k">5-fold CV</span><span class="v">{cv_text}</span></div>
      </div>
    </div>""")


def render_sidebar(art, err) -> None:
    with st.sidebar:
        html_block(f"""
        <div class="side-brand">{emblem_svg("side")}
          <div><div class="name">Stellar Intelligence</div><div class="tag">SDSS spectral classifier</div></div>
        </div>""")

        rows = []
        for name, desc in ARTIFACT_FILES.items():
            if err is not None and name in err.missing:
                state, note = "bad", "Not found"
            elif err is not None and name in err.broken:
                state, note = "warn", "Could not be loaded"
            elif err is not None:
                state, note = "ok", desc
            else:
                state, note = "ok", desc
            rows.append(f'<div class="side-row"><span class="dot {state}"></span>'
                        f'<div><div class="f">{name}</div><div class="d">{note}</div></div></div>')
        st.markdown('<div class="side-h">Model artifacts</div>', unsafe_allow_html=True)
        html_block("<div>" + "".join(rows) + "</div>")

        if art is not None:
            shown = str(art.directory)
            if len(shown) > 34:
                shown = "..." + shown[-31:]
            try:
                import sklearn
                skl = sklearn.__version__
            except Exception:  # noqa: BLE001
                skl = "n/a"
            kv = [
                ("Folder", shown),
                ("Estimators", art.params.get("n_estimators", "n/a")),
                ("Max depth", art.params.get("max_depth", "n/a")),
                ("Min samples per leaf", art.params.get("min_samples_leaf", "n/a")),
                ("Random state", art.params.get("random_state", "n/a")),
                ("Classes", ", ".join(art.proba_labels)),
                ("scikit-learn", skl),
            ]
            st.markdown('<div class="side-h">Loaded model</div>', unsafe_allow_html=True)
            html_block("<div>" + "".join(
                f'<div class="side-kv"><span>{k}</span><span class="v">{v}</span></div>' for k, v in kv) + "</div>")
            st.markdown('<div class="side-h">Feature order fed to the scaler</div>', unsafe_allow_html=True)
            html_block('<div class="feat-grid">' + "".join(
                f'<span class="feat">{i + 1} {f}</span>' for i, f in enumerate(art.features)) + "</div>")
            if art.notes:
                html_block('<div class="side-warn"><b>Check the saved model</b><br>' + "<br>".join(art.notes) + "</div>")
        else:
            html_block('<div class="side-note">Model files are not available yet. The benchmark and guide tabs '
                       'still work; the classifier tabs need the four .joblib files.</div>')

        html_block('<div class="side-note">Magnitudes run backwards: a smaller number is a brighter object. '
                   'Every value you change updates the verdict immediately.</div>')


def render_diagnostic(err: ArtifactError) -> None:
    """Styled replacement for a raw traceback when artifacts are missing or unreadable."""
    items = []
    for name, desc in ARTIFACT_FILES.items():
        if name in err.missing:
            items.append(f'<div class="diag-item"><span class="dot bad"></span><div><div class="f">{name}</div>'
                         f'<div class="d">Missing. Expected: {desc}.</div></div></div>')
        elif name in err.broken:
            items.append(f'<div class="diag-item"><span class="dot warn"></span><div><div class="f">{name}</div>'
                         f'<div class="d">{err.broken[name]}</div></div></div>')
        else:
            items.append(f'<div class="diag-item"><span class="dot ok"></span><div><div class="f">{name}</div>'
                         f'<div class="d">Found and readable.</div></div></div>')
    for name, message in err.broken.items():
        if name not in ARTIFACT_FILES:
            items.append(f'<div class="diag-item"><span class="dot warn"></span><div><div class="f">{name}</div>'
                         f'<div class="d">{message}</div></div></div>')
    searched = "".join(f"<span>{p}</span>" for p in err.searched)
    if err.missing:
        headline = "Model files not found"
        lead = ("The classifier needs four artifacts exported from the modeling notebook. Copy the missing files into "
                "a <code>models/</code> folder next to <code>app.py</code> (or one level above it), then refresh the page.")
    else:
        headline = "Model files could not be loaded"
        lead = ("The files exist but loading or validating them failed. A scikit-learn version that differs from the one "
                "used for training is the most common cause: install the training version, or re-export the artifacts.")
    html_block(f"""
    <div class="diag">
      <div class="diag-h">{headline}</div>
      <p class="diag-p">{lead}</p>
      <div class="diag-list">{''.join(items)}</div>
      <p class="diag-p" style="margin:12px 0 0">Folders searched, in order:</p>
      <div class="chipset">{searched}</div>
    </div>""")


def render_error_card(title: str, message: str, details: str = "", info: bool = False) -> None:
    extra = f'<div class="chipset">{details}</div>' if details else ""
    css = "diag info" if info else "diag"
    html_block(f'<div class="{css}"><div class="diag-h">{title}</div><p class="diag-p">{message}</p>{extra}</div>')


# =============================================================================
#  TAB 1 - LIVE CELESTIAL CLASSIFIER
# =============================================================================
def regime_strip_html(z: float) -> str:
    return f"""
    <div class="regime">
      <div class="regime-bar"><span class="seg s1"></span><span class="seg s2"></span><span class="seg s3"></span>
        <span class="mark" style="left:{regime_position(z):.2f}%"></span></div>
      <div class="regime-legend"><span class="l1">Galactic<br>z &lt; 0.005</span>
        <span class="l2">Galaxy-dominated<br>0.005 to 0.8</span><span class="l3">Quasar-dominated<br>z &gt; 0.8</span></div>
    </div>"""


def verdict_html(pred: str, conf: float, vals: dict, s1: str, s2: str) -> str:
    ci = CLASS_INFO[pred]
    z = float(vals["redshift"])
    lookback, comoving = cosmic_readout(z)
    chips = [("Redshift", f"z = {z:.4f}"), ("Regime", regime_name(z))]
    if z >= 0.005:
        chips += [("Lookback time", f"{lookback:.2f} Gyr" if lookback >= 0.1 else f"{lookback * 1000:.0f} Myr"),
                  ("Comoving distance", f"{comoving:.2f} Gpc" if comoving >= 0.1 else f"{comoving * 1000:.0f} Mpc")]
    else:
        chips += [("Distance scale", "Inside the Milky Way")]
    chip_html = "".join(f'<div class="tele"><span class="k">{k}</span><span class="v">{v}</span></div>' for k, v in chips)
    return f"""
    <div class="verdict" style="--c1:{ci['c1']};--c2:{ci['c2']};--hi:{ci['hi']};--rgb:{ci['rgb']};--p:{conf * 100:.1f}">
      <div class="v-top">
        <div class="v-icon">{class_icon(pred, "verdict")}</div>
        <div class="v-main">
          <div class="v-kicker">Classification verdict</div>
          <div class="v-class">{pred}</div>
          <div class="v-desc">{ci['title']}: {ci['tag']}</div>
        </div>
        <div class="v-ring"><div class="in"><span class="n">{conf * 100:.1f}%</span><span class="l">confidence</span></div></div>
      </div>
      <div class="v-why">{s1} {s2}</div>
      <div class="v-tele">{chip_html}</div>
    </div>"""


def index_badges_html(vals: dict) -> str:
    pairs = [("u", "g"), ("g", "r"), ("r", "i"), ("i", "z")]
    cells = "".join(
        f'<div class="idx"><span class="k">{a} {MINUS} {b}</span><span class="v">{fmt_signed(vals[a] - vals[b])}</span></div>'
        for a, b in pairs)
    return f'<div class="idx-row">{cells}</div>'


def render_classifier_tab(art, err) -> None:
    if art is None:
        render_diagnostic(err)
        return

    section_header("Load a demo object",
                   "One click fills every input below with a typical SDSS object, then the verdict updates live.")
    b1, b2, b3 = st.columns(3)
    btn = stretch_kwargs(st.button)
    with b1:
        st.button("Load Sample STAR", key="preset_star", on_click=apply_preset, args=("STAR",), **btn)
    with b2:
        st.button("Load Sample GALAXY", key="preset_galaxy", on_click=apply_preset, args=("GALAXY",), **btn)
    with b3:
        st.button("Load Sample QUASAR (QSO)", key="preset_qso", on_click=apply_preset, args=("QSO",), **btn)

    active = st.session_state.get("active_preset")
    status = (f'<span class="status-chip"><span class="dot" style="background:{CLASS_INFO[active]["c1"]};'
              f'box-shadow:0 0 10px {CLASS_INFO[active]["c1"]}"></span>Sample loaded <b>{active}</b></span>'
              if active else '<span class="status-chip"><span class="dot"></span>Custom telemetry</span>')
    html_block(f'<div style="margin:10px 0 14px">{status}</div>')

    left, right = st.columns([5, 6], gap="large")

    # ------------------------------------------------------------------ inputs
    with left:
        vals = {}
        with st.expander("Spectroscopic redshift", expanded=True):
            html_block(regime_strip_html(float(st.session_state["in_redshift"])))
            c_slider, c_num = st.columns([2, 1])
            with c_slider:
                st.slider("Redshift (z)", min_value=-0.01, max_value=7.2, step=0.0001, format="%.4f",
                          key="in_redshift_sl", on_change=_sync_redshift, args=("in_redshift_sl",),
                          label_visibility="collapsed")
            with c_num:
                vals["redshift"] = st.number_input(
                    "Redshift value", min_value=-0.01, max_value=7.2, step=0.0001, format="%.4f",
                    key="in_redshift", on_change=_sync_redshift, args=("in_redshift",),
                    label_visibility="collapsed",
                    help="Spectroscopic redshift z. The single most important feature (55.6% importance).")

        with st.expander("Photometric bands (u, g, r, i, z)", expanded=True):
            cols_a = st.columns(3)
            cols_b = st.columns(3)
            slots = [cols_a[0], cols_a[1], cols_a[2], cols_b[0], cols_b[1]]
            for (band, nm, region), col in zip(BANDS, slots):
                with col:
                    vals[band] = st.number_input(
                        f"{band}  ({nm} nm)", min_value=5.0, max_value=35.0, step=0.01, format="%.3f",
                        key=f"in_{band}", on_change=_touch_inputs,
                        help=f"{band}-band magnitude, {region}. A smaller magnitude means a brighter object.")
            with cols_b[2]:
                html_block('<div class="fine" style="margin-top:28px">Smaller magnitude means brighter.</div>')

        with st.expander("Telescope coordinates and survey metadata", expanded=True):
            c1, c2 = st.columns(2)
            with c1:
                vals["alpha"] = st.number_input("alpha (right ascension, deg)", min_value=0.0, max_value=360.0, step=0.01,
                                                format="%.4f", key="in_alpha", on_change=_touch_inputs)
            with c2:
                vals["delta"] = st.number_input("delta (declination, deg)", min_value=-90.0, max_value=90.0, step=0.01,
                                                format="%.4f", key="in_delta", on_change=_touch_inputs)
            c3, c4 = st.columns(2)
            with c3:
                vals["plate"] = st.number_input("plate (spectroscopic plate id)", min_value=0, max_value=20000, step=1,
                                                key="in_plate", on_change=_touch_inputs)
            with c4:
                vals["MJD"] = st.number_input("MJD (observation date)", min_value=40000, max_value=70000, step=1,
                                              key="in_MJD", on_change=_touch_inputs)

    # ------------------------------------------------------------------ outputs
    with right:
        try:
            labels, proba = predict_frame(pd.DataFrame([vals]), art)
        except Exception as exc:  # noqa: BLE001
            render_error_card("The model could not score this object",
                              f"{type(exc).__name__}: {exc}. Check that the scaler and model were exported from the same "
                              f"training run and that the scikit-learn versions match.")
            return
        pred = str(labels[0])
        probs = dict(zip(CLASS_ORDER, (float(p) for p in proba[0])))
        s1, s2, caution = interpret(pred, vals, probs)
        html_block(verdict_html(pred, probs[pred], vals, s1, s2))
        if caution:
            html_block(f'<div class="notice">{caution}</div>')

        with glass("probabilities"):
            section_header("Class probability distribution",
                           "Share of the 100 Random Forest trees' vote mass that goes to each class.")
            show_plot(fig_probabilities(probs, pred))

        with glass("spectrum"):
            section_header("Photometric spectral profile (u to z)",
                           "The object's five optical magnitudes across wavelength, with the four colour indices below.")
            show_plot(fig_spectrum(vals, pred))
            html_block(index_badges_html(vals))


# =============================================================================
#  TAB 2 - BATCH SKY SURVEY
# =============================================================================
def kpi_html(label: str, value: str, accent: str = "", hint: str = "") -> str:
    extra = f'<div class="h">{hint}</div>' if hint else ""
    return f'<div class="kpi {accent}"><div class="k">{label}</div><div class="v">{value}</div>{extra}</div>'


def _tint(rgb: str, strength: float = 0.26, base=(10, 18, 38)) -> str:
    mixed = [round(int(c) * strength + b * (1 - strength)) for c, b in zip(rgb.split(","), base)]
    return "#{:02X}{:02X}{:02X}".format(*mixed)


def style_results(df: pd.DataFrame):
    formats = {"confidence": "{:.1%}", "redshift": "{:.4f}", "alpha": "{:.4f}", "delta": "{:.4f}"}
    formats.update({b: "{:.3f}" for b, _, _ in BANDS})
    formats.update({f"P_{c}": "{:.1%}" for c in CLASS_ORDER})
    styler = df.style.format({k: v for k, v in formats.items() if k in df.columns})
    styler = styler.set_properties(**{"background-color": "#0A1226", "color": "#E2E8F0"})

    def paint(value):
        info = CLASS_INFO.get(value)
        if not info:
            return ""
        return f"color:{info['hi']};font-weight:600;background-color:{_tint(info['rgb'])}"

    mapper = getattr(styler, "map", None) or styler.applymap
    return mapper(paint, subset=["predicted_class"])


def render_batch_tab(art, err) -> None:
    if art is None:
        render_diagnostic(err)
        return

    section_header("Batch sky survey",
                   "Classify a whole catalogue at once. Upload a CSV with the ten model features, or try the built-in sample.")
    c_up, c_side = st.columns([3, 2], gap="large")
    with c_up:
        uploaded = st.file_uploader("Drag and drop a CSV file here", type=["csv"], key="batch_csv",
                                    help="Columns: " + ", ".join(FEATURES) + ". Header names are matched without regard to case.")
    with c_side:
        html_block('<div class="fine" style="margin:0 0 6px">Required columns</div><div class="chipset" style="margin:0 0 12px">'
                   + "".join(f"<span>{f}</span>" for f in FEATURES) + "</div>")
        st.download_button("Download Sample Template CSV", data=sample_template_csv(), file_name="sdss_sample_template.csv",
                           mime="text/csv", key="dl_template", **stretch_kwargs(st.download_button))
        st.button("Classify the sample template now", key="run_sample", on_click=_use_sample, **stretch_kwargs(st.button))
        html_block('<div class="fine">The template holds 60 illustrative rows around the three demo presets. '
                   'They are synthetic, not real SDSS objects.</div>')

    if uploaded is not None:
        payload, source = uploaded.getvalue(), uploaded.name
    elif st.session_state.get("use_sample"):
        payload, source = sample_template_csv(), "built-in sample template"
    else:
        render_error_card("Waiting for a sky survey file",
                          "Drop a CSV above to see class counts, a redshift versus r-band map and per-object probabilities. "
                          "The sample template is a quick way to see the full report.", info=True)
        return

    try:
        batch = run_batch(payload, art, art.signature)
    except BatchInputError as exc:
        details = ""
        if exc.missing:
            details = "".join(f"<span>missing: {m}</span>" for m in exc.missing)
            found = ", ".join(str(c) for c in exc.found[:14]) or "none"
            render_error_card("This file is missing required columns",
                              f"The CSV needs all ten features. Columns found: {found}.", details)
        else:
            render_error_card("This file could not be scored", str(exc))
        return
    except Exception as exc:  # noqa: BLE001
        render_error_card("The batch could not be scored", f"{type(exc).__name__}: {exc}")
        return

    res = batch["results"]
    counts = res["predicted_class"].value_counts().to_dict()
    total = len(res)
    html_block(f'<div style="margin:6px 0 10px"><span class="status-chip">Results for <b>{source}</b></span></div>')
    if batch["n_invalid"]:
        html_block(f'<div class="notice">{batch["n_invalid"]:,} of {batch["n_input"]:,} rows were skipped because a feature '
                   f'was empty or not numeric, or a magnitude held the -9999 sensor-fault value.</div>')

    html_block('<div class="kpi-row">'
               + kpi_html("Total objects", f"{total:,}", "")
               + kpi_html("Galaxies", f"{counts.get('GALAXY', 0):,}", "galaxy", f"{counts.get('GALAXY', 0) / total:.1%} of the batch")
               + kpi_html("Quasars", f"{counts.get('QSO', 0):,}", "qso", f"{counts.get('QSO', 0) / total:.1%} of the batch")
               + kpi_html("Stars", f"{counts.get('STAR', 0):,}", "star", f"{counts.get('STAR', 0) / total:.1%} of the batch")
               + kpi_html("Mean confidence", f"{res['confidence'].mean():.1%}", "ok", f"lowest {res['confidence'].min():.1%}")
               + "</div>")

    col_a, col_b = st.columns([4, 6], gap="large")
    with col_a:
        with glass("donut"):
            section_header("Predicted classes", "Share of the batch assigned to each class.")
            show_plot(fig_donut(counts))
    with col_b:
        with glass("scatter"):
            section_header("Redshift against r-band magnitude",
                           "Each point is one object, coloured by predicted class. Zoom with the mouse wheel or a drag.")
            show_plot(fig_scatter(res))
            if total > 15000:
                html_block('<div class="fine">Showing a random 15,000-object sample for speed. Counts and the CSV use all rows.</div>')

    section_header("Per-object predictions", "The ten input features, the predicted class, its confidence and all three probabilities.")
    shown = res.head(1000)
    st.dataframe(style_results(shown), hide_index=True, height=420, **stretch_kwargs(st.dataframe))
    if total > 1000:
        html_block(f'<div class="fine">Showing the first 1,000 of {total:,} rows. The download contains every row.</div>')
    st.download_button("Download Predictions CSV", data=batch["csv"], file_name="sdss_predictions.csv",
                       mime="text/csv", key="dl_predictions", **stretch_kwargs(st.download_button))


# =============================================================================
#  TAB 3 - MODEL BENCHMARK & EXPLAINABILITY
# =============================================================================
def scorecards_html() -> str:
    cards = []
    for b in BENCHMARK:
        win = b["key"] == "rf"
        badge = '<span class="badge">Winner</span>' if win else ""
        gap = (b["train"] - b["test"]) * 100
        cards.append(
            f'<div class="score{" win" if win else ""}">'
            f'<div class="s-head"><div><div class="s-model">{b["model"]}</div><div class="s-fam">{b["family"]}</div></div>{badge}</div>'
            f'<div class="s-grid">'
            f'<div><span class="k">Train macro F1</span><span class="v">{b["train"]:.4f}</span></div>'
            f'<div><span class="k">Test macro F1</span><span class="v hi">{b["test"]:.4f}</span></div>'
            f'<div><span class="k">5-fold CV</span><span class="v">{b["cv"]:.4f} \u00b1 {b["cv_std"]:.4f}</span></div>'
            f'<div><span class="k">QSO recall</span><span class="v">{b["qso_recall"]:.2f}</span></div>'
            f'</div>'
            f'<div class="s-foot">Train minus test: {fmt_signed(gap)} points</div></div>')
    return '<div class="score-row">' + "".join(cards) + "</div>"


def confusion_side_html() -> str:
    cm = CONFUSION
    correct, total = int(np.trace(cm)), int(cm.sum())
    recall = np.diag(cm) / cm.sum(axis=1)
    precision = np.diag(cm) / cm.sum(axis=0)
    cut = round((LR_QSO_AS_GALAXY - cm[1, 0]) / LR_QSO_AS_GALAXY * 100)

    def bars(values) -> str:
        return "".join(
            f'<div class="rowstat"><span style="color:{CLASS_INFO[c]["hi"]}">{c}</span>'
            f'<div class="bar"><i style="width:{v * 100:.2f}%;background:{CLASS_INFO[c]["c1"]}"></i></div>'
            f'<span class="p">{v * 100:.2f}%</span></div>' for c, v in zip(CLASS_ORDER, values))

    return f"""
    <div class="bigstat-row">
      <div class="bigstat"><span class="n">{correct:,}</span><span class="l">of {total:,} unseen objects classified correctly</span></div>
      <div class="bigstat"><span class="n">97.97%</span><span class="l">overall accuracy</span></div>
      <div class="bigstat"><span class="n">{MINUS}{cut}%</span><span class="l">QSO called GALAXY, against logistic regression ({LR_QSO_AS_GALAXY} to {cm[1, 0]})</span></div>
    </div>
    <div class="sec-sub" style="margin-top:4px">Recall: how many true objects of each class were found</div>
    <div class="rowstats">{bars(recall)}</div>
    <div class="sec-sub" style="margin-top:14px">Precision: how often a predicted class was right</div>
    <div class="rowstats">{bars(precision)}</div>
    <div class="callout"><div class="h">Where the remaining errors are</div>
      <p>Almost all mistakes are quasars called galaxies ({cm[1, 0]} objects) or galaxies called quasars ({cm[0, 1]}). Stars are
      almost never confused with anything else, because their redshift is close to zero.</p></div>"""


def render_benchmark_tab() -> None:
    with glass("bench-compare"):
        section_header("3-model performance comparison",
                       "Macro F1 for three algorithm families. Error bars on the CV bars show one standard deviation across five folds.")
        show_plot(fig_benchmark())
        html_block(scorecards_html())
        html_block('<div class="fine">Train and test scores use the stratified 80/20 split (79,999 training and 20,000 test objects). '
                   'Cross-validation runs on the training set with the macro F1 score.</div>')

    st.write("")
    with glass("pruning"):
        section_header("Pre-pruning reduced overfitting",
                       "Limiting tree depth and leaf size trades a little training fit for a much smaller train-to-test gap.")
        show_plot(fig_pruning())
        html_block("""
        <div class="bigstat-row">
          <div class="bigstat"><span class="n">1.0000 to 0.9836</span><span class="l">training macro F1, default against max_depth=20, min_samples_leaf=5</span></div>
          <div class="bigstat"><span class="n">0.9763 held</span><span class="l">test macro F1 is unchanged by the pruning</span></div>
          <div class="bigstat"><span class="n">2.37% to 0.73%</span><span class="l">generalisation gap, a 69% reduction</span></div>
        </div>""")

    st.write("")
    c_cm, c_side = st.columns([5, 5], gap="large")
    with c_cm:
        with glass("confusion"):
            section_header("Confusion matrix: tuned Random Forest",
                           "20,000 held-out objects. Rows are the true class, columns the prediction; cell shade shows the share of each true class.")
            show_plot(fig_confusion())
    with c_side:
        with glass("confusion-side"):
            section_header("What the matrix says")
            html_block(confusion_side_html())

    st.write("")
    c_fi, c_txt = st.columns([6, 4], gap="large")
    imp_total = sum(FEATURE_IMPORTANCE.values())
    by_group = {g: sum(v for f, v in FEATURE_IMPORTANCE.items() if FEATURE_GROUP[f] == g) for g in GROUP_COLOR}
    with c_fi:
        with glass("importance"):
            section_header("Feature importance: tuned Random Forest",
                           "Impurity-based importance of all ten inputs, coloured by what kind of measurement they are.")
            show_plot(fig_importance())
    with c_txt:
        with glass("importance-text"):
            section_header("Reading the importances")
            segs = "".join(f'<i style="width:{by_group[g] / imp_total * 100:.2f}%;background:{GROUP_COLOR[g]}"></i>' for g in GROUP_COLOR)
            legend = "".join(f'<span><span class="sw" style="background:{GROUP_COLOR[g]}"></span>{g} <b>{by_group[g] * 100:.1f}%</b></span>'
                             for g in GROUP_COLOR)
            html_block(f'<div class="stack">{segs}</div><div class="stack-legend">{legend}</div>')
            html_block(f"""
            <div class="callout"><div class="h">Why redshift dominates ({FEATURE_IMPORTANCE['redshift'] * 100:.1f}%)</div>
              <p>Redshift measures how far a spectrum is stretched. Milky Way stars sit near z = 0, galaxies spread across low to
              moderate z, and distant quasars reach high z, so one number already separates most of the classes. This is physics,
              not a quirk of the data.</p></div>
            <div class="callout warn"><div class="h">Survey-targeting effect: limitation and future work</div>
              <p>MJD, alpha, plate and delta together carry {by_group['Survey metadata'] * 100:.1f}% of the importance, nearly three
              times the {by_group['Photometric bands'] * 100:.1f}% of all five optical bands combined. SDSS assigns plates and
              observing nights to targeted sky regions, so these columns can encode where and when the survey looked instead of
              what an object is, and the test score may be optimistic for new sky regions. Next step: benchmark a purely physical
              model on u, g, r, i, z, redshift and the colour indices u{MINUS}g, g{MINUS}r, r{MINUS}i, i{MINUS}z.</p></div>""")


# =============================================================================
#  TAB 4 - ASTROPHYSICS & SYSTEM ARCHITECTURE
# =============================================================================
def objects_html() -> str:
    cards = [
        ("STAR", "Hot, self-luminous balls of gas inside the Milky Way. They appear as unresolved points of light with a smooth, "
                 "thermal spectrum. Their redshift is essentially zero: only motion along the line of sight shifts the light.",
         [("Typical redshift", "z close to 0"), ("Light source", "Stellar atmosphere"), ("Share of dataset", f"{CLASS_SHARE['STAR'] * 100:.1f}%")]),
        ("GALAXY", "Gravitationally bound systems of billions of stars, gas and dust. Their redshift grows with distance through "
                   "cosmic expansion, and their colour is the pooled light of many stars: redder for old populations, bluer when "
                   "stars are forming.",
         [("Typical redshift", "low to moderate, mostly below 1"), ("Light source", "Combined starlight"), ("Share of dataset", f"{CLASS_SHARE['GALAXY'] * 100:.1f}%")]),
        ("QSO", "Quasars are the blazing cores of distant galaxies, where a supermassive black hole swallows gas. They look like "
                "stars in images but sit at cosmological distances, and their ultraviolet-rich continuum comes from an accretion disk.",
         [("Typical redshift", "high, beyond 5 for the farthest"), ("Light source", "Accretion disk"), ("Share of dataset", f"{CLASS_SHARE['QSO'] * 100:.1f}%")]),
    ]
    out = []
    for cls, text, facts in cards:
        ci = CLASS_INFO[cls]
        fact_html = "".join(f'<div class="fact"><span>{k}</span><b>{v}</b></div>' for k, v in facts)
        out.append(f'<div class="obj" style="--rgb:{ci["rgb"]};--hi:{ci["hi"]}"><div class="ic">{class_icon(cls, "guide-" + cls.lower())}</div>'
                   f'<div class="t">{cls}</div><div class="s">{ci["title"]}: {ci["tag"]}</div><p>{text}</p><div class="facts">{fact_html}</div></div>')
    return '<div class="obj-grid">' + "".join(out) + "</div>"


def filters_html() -> str:
    widths = {"u": 56, "g": 128, "r": 116, "i": 124, "z": 100}  # approximate passband widths in nm
    lo, hi = 300, 1000
    passes = "".join(
        f'<div class="pass" style="left:{(nm - widths[b] / 2 - lo) / (hi - lo) * 100:.2f}%;width:{widths[b] / (hi - lo) * 100:.2f}%">{b}</div>'
        for b, nm, _ in BANDS)
    ticks = "".join(f'<span style="left:{(t - lo) / (hi - lo) * 100:.1f}%">{t}</span>' for t in range(300, 1001, 100))
    notes = {
        "u": "Catches hot young stars and the ultraviolet excess of quasars.",
        "g": "Blue-green light, the second anchor for every colour index.",
        "r": "The standard brightness band, used for the scatter plot in the batch tab.",
        "i": "Traces older, cooler stellar populations.",
        "z": "Reaches furthest into the infrared and cuts through dust.",
    }
    cards = "".join(
        f'<div class="band"><div class="b">{b}</div><div class="w">{nm} nm, {region}</div><div class="d">{notes[b]}</div></div>'
        for b, nm, region in BANDS)
    return (f'<div class="ruler"><div class="ruler-bar"></div>{passes}<div class="ticks">{ticks}</div></div>'
            f'<div class="fine" style="margin:0 0 4px">Wavelength in nanometres. Boxes show the approximate passband of each filter.</div>'
            f'<div class="band-grid">{cards}</div>')


def imbalance_html() -> str:
    order = ["GALAXY", "STAR", "QSO"]
    segs = "".join(f'<i style="width:{CLASS_SHARE[c] * 100:.2f}%;background:{CLASS_INFO[c]["c1"]}">{c} {CLASS_SHARE[c] * 100:.1f}%</i>'
                   for c in order)
    share = CLASS_SHARE["GALAXY"]
    macro_if_always_galaxy = (2 * share / (1 + share)) / 3
    return f"""
    <div class="imb">{segs}</div>
    <div class="callout"><div class="h">Why accuracy alone would mislead</div>
      <p>A model that always answers GALAXY is right {share * 100:.1f}% of the time, yet its macro F1 is only
      {macro_if_always_galaxy:.2f}, because it finds none of the stars or quasars. Macro F1 averages the F1 of the three classes
      with equal weight, so the harder quasar class counts as much as the common galaxies. The split is stratified so train and
      test keep the same class mix.</p></div>"""


def pipeline_html() -> str:
    steps = [
        ("SDSS DR17 sample", "100,000 observations with 18 columns."),
        ("Sensor-fault filter", "Rows holding the -9999 magnitude are removed, leaving 99,999."),
        ("Ten input features", "u, g, r, i, z, redshift, plate, MJD, alpha, delta."),
        ("Stratified split", "80% training and 20% held-out test (20,000 objects)."),
        ("Model comparison", "Logistic regression, Random Forest, HistGradientBoosting; macro F1 plus 5-fold CV."),
        ("Deployment", "Tuned forest, scaler and encoder saved as .joblib and loaded by this app."),
    ]
    live = [
        ("Order the inputs", "Values are arranged exactly as listed in feature_names."),
        ("Scale", "<code>scaler.transform</code> applies the fitted scaling."),
        ("Predict", "<code>rf_model.predict</code> and <code>predict_proba</code> run on the scaled row."),
        ("Decode", "<code>label_encoder.inverse_transform</code> turns the class index back into GALAXY, QSO or STAR."),
    ]

    def flow(items, css="flow") -> str:
        cells = "".join(f'<div class="step"><span class="n">{i + 1}</span><div class="h">{h}</div><div class="p">{p}</div></div>'
                        for i, (h, p) in enumerate(items))
        return f'<div class="{css}">{cells}</div>'

    return (f'<div class="sec-sub" style="margin-bottom:4px">Training pipeline</div>{flow(steps)}'
            f'<div class="sec-sub" style="margin:18px 0 4px">What happens when you press a preset or upload a file</div>{flow(live, "flow four")}')


def render_guide_tab() -> None:
    with glass("guide-objects"):
        section_header("The three celestial classes", "What each class physically is, and how it shows up in the data.")
        html_block(objects_html())
    st.write("")
    with glass("guide-filters"):
        section_header("The five SDSS photometric filters",
                       "Each object is imaged through five filters. Differences between neighbouring magnitudes are colour indices, such as u minus g.")
        html_block(filters_html())
    st.write("")
    with glass("guide-f1"):
        section_header("Why macro F1 instead of accuracy", "The classes are imbalanced, so the metric has to be fair to the rare ones.")
        html_block(imbalance_html())
    st.write("")
    with glass("guide-pipeline"):
        section_header("End-to-end machine-learning pipeline", "From the raw survey table to the verdict on the first tab.")
        html_block(pipeline_html())


# =============================================================================
#  ENTRY POINT
# =============================================================================
def main() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon="\U0001F52D", layout="wide", initial_sidebar_state="expanded")
    init_state()
    inject_custom_css()

    art, err = None, None
    try:
        art = load_artifacts()
    except ArtifactError as exc:
        err = exc
    except Exception as exc:  # noqa: BLE001 - never show a raw traceback
        err = ArtifactError(Path("models"), _candidate_dirs(), broken={"artifacts": f"{type(exc).__name__}: {exc}"})

    render_sidebar(art, err)
    render_hero()

    tab_live, tab_batch, tab_bench, tab_guide = st.tabs([
        "Live Celestial Classifier",
        "Batch Sky Survey",
        "Model Benchmark & Explainability",
        "Astrophysics & System Architecture",
    ])
    with tab_live:
        render_classifier_tab(art, err)
    with tab_batch:
        render_batch_tab(art, err)
    with tab_bench:
        render_benchmark_tab()
    with tab_guide:
        render_guide_tab()


if __name__ == "__main__":
    main()
