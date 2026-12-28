#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
STELLAR INTELLIGENCE // SDSS SPECTRAL CLASSIFIER
================================================
Interactive Streamlit front-end for the SDSS stellar-classification project
(STAR / GALAXY / QSO) built around a tuned Random Forest.

Project layout
--------------
    <project-root>/
        .streamlit/config.toml      theme (primaryColor drives sliders, focus rings, tab accents)
        app/app.py                  this file
        models/                     rf_model.joblib, scaler.joblib, label_encoder.joblib, feature_names.joblib

Run (from <project-root>, so that Streamlit finds .streamlit/config.toml)
-----------------------------------------------------------------------
    pip install streamlit scikit-learn joblib pandas numpy plotly
    streamlit run app/app.py

Artifacts are searched in ./models/ and ../models/ first (then the same two folders next to this file).

Dynamic feature pipeline
------------------------
The app reads the ordered list in feature_names.joblib at runtime and builds exactly those columns:
    core inputs        redshift, u, g, r, i, z          (always collected)
    survey metadata    alpha, delta, plate, MJD         (active only when the model lists them)
    colour indices     u-g, g-r, r-i, i-z (or u_g ...)  (computed from the five bands when listed)
The same list drives the live classifier and the batch CSV upload.
"""
from __future__ import annotations

import inspect
import io
import math
import re
import warnings
from dataclasses import dataclass, field
from html import escape as esc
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
NB_MINUS = "\u00a0\u2212\u00a0"   # minus sign with non-breaking spaces, keeps "g - r" on one line
DOT = "\u00b7"
CREDIT = f"Yousef Mohamed Magdy {DOT} Faculty of Artificial Intelligence, Delta University"

CORE_FEATURES = ["redshift", "u", "g", "r", "i", "z"]
META_FEATURES = ["alpha", "delta", "plate", "MJD"]
RAW_FEATURES = CORE_FEATURES + META_FEATURES
BAND_NAMES = ["u", "g", "r", "i", "z"]
BENCHMARK_FEATURES = ["u", "g", "r", "i", "z", "redshift", "u_g", "g_r", "r_i", "i_z"]  # matches feature_names.joblib
CLASS_ORDER = ["GALAXY", "QSO", "STAR"]
DISPLAY_ORDER = ["STAR", "GALAXY", "QSO"]
COLOR_PAIRS = [("u", "g"), ("g", "r"), ("r", "i"), ("i", "z")]

ARTIFACT_FILES = {
    "rf_model.joblib": "Tuned Random Forest classifier",
    "scaler.joblib": "Fitted feature scaler",
    "label_encoder.joblib": "Fitted LabelEncoder (GALAXY, QSO, STAR)",
    "feature_names.joblib": "Ordered list of the model's input features",
}
EXPECTED_RF_PARAMS = {"n_estimators": 100, "max_depth": 20, "min_samples_leaf": 5, "random_state": 42}

FONT_BODY = "Inter, system-ui, -apple-system, Segoe UI, sans-serif"
FONT_DISPLAY = "Space Grotesk, Inter, system-ui, sans-serif"
FONT_MONO = "JetBrains Mono, ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"
GRID = "rgba(148,163,184,0.10)"

# Semantic class palette (badges, charts, tables, icons all read from here)
CLASS_INFO = {
    "STAR": {"title": "Star", "tag": "Stellar source inside the Milky Way",
             "c1": "#F59E0B", "hi": "#FCD34D", "rgb": "245,158,11"},
    "GALAXY": {"title": "Galaxy", "tag": "Extragalactic system of billions of stars",
               "c1": "#0EA5E9", "hi": "#7DD3FC", "rgb": "14,165,233"},
    "QSO": {"title": "Quasar", "tag": "Active galactic nucleus around a supermassive black hole",
            "c1": "#A855F7", "hi": "#E879F9", "rgb": "168,85,247"},
}
OK_COLOR, OK_HI = "#10B981", "#34D399"
WARN_COLOR, BAD_COLOR = "#FBBF24", "#FB7185"

# SDSS photometric system: band, effective wavelength (nm), region
BANDS = [
    ("u", 355, "near-ultraviolet"),
    ("g", 469, "green"),
    ("r", 617, "red"),
    ("i", 748, "near-infrared"),
    ("z", 893, "infrared"),
]
WAVELENGTH = {b: w for b, w, _ in BANDS}

# One-click demo objects
PRESETS = {
    "STAR": dict(redshift=0.0001, u=18.2, g=17.1, r=16.6, i=16.4, z=16.3,
                 alpha=185.2, delta=32.4, plate=2845, MJD=54520),
    "GALAXY": dict(redshift=0.285, u=21.8, g=20.1, r=18.9, i=18.3, z=17.9,
                   alpha=192.6, delta=24.1, plate=4612, MJD=55630),
    "QSO": dict(redshift=2.14, u=19.6, g=19.3, r=19.1, i=19.0, z=18.8,
                alpha=210.4, delta=15.8, plate=6420, MJD=56340),
    "BORDERLINE": dict(redshift=0.55, u=21.0, g=20.3, r=19.8, i=19.5, z=19.3,
                       alpha=164.8, delta=11.3, plate=3350, MJD=54950),
}
PRESET_BUTTONS = [  # key suffix, label, preset name
    ("star", "Sample STAR", "STAR"),
    ("galaxy", "Sample GALAXY", "GALAXY"),
    ("qso", "Sample QUASAR (QSO)", "QSO"),
    ("border", "Borderline Galaxy/QSO", "BORDERLINE"),
]

# Typical SDSS class profiles: magnitude offset of each band relative to r (illustrative median observed colours)
TEMPLATES = {
    "STAR": {"u": 2.00, "g": 0.50, "r": 0.00, "i": -0.15, "z": -0.23},
    "GALAXY": {"u": 2.35, "g": 0.75, "r": 0.00, "i": -0.38, "z": -0.66},
    "QSO": {"u": 0.37, "g": 0.12, "r": 0.00, "i": -0.08, "z": -0.15},
}

# Flat LCDM used by the object dossier
H0, OMEGA_M = 70.0, 0.3
OMEGA_L = 1.0 - OMEGA_M
C_OVER_H0_MPC = 299792.458 / H0          # Hubble distance in Mpc
HUBBLE_TIME_GYR = 977.792 / H0           # 1 / H0 in Gyr
UNIVERSE_AGE_GYR = 13.8                  # reference age of the Universe used for "age at emission"
C_KM_S = 299792.458

# Verified experimental results (notebook 02_modeling_experiments). Do not edit.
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
ACCURACY_TEXT = "97.97%"

# Confusion matrix, tuned Random Forest, 20,000 held-out objects (rows = true, cols = predicted)
CONFUSION = np.array([[11744, 120, 25],
                      [260, 3532, 0],
                      [2, 0, 4317]])

FEATURE_IMPORTANCE = {
    "redshift": 0.556, "g_r": 0.116, "r_i": 0.110, "u_g": 0.056, "i_z": 0.045,
    "z": 0.033, "g": 0.028, "i": 0.021, "r": 0.020, "u": 0.014,
}
FEATURE_GROUP = {
    "redshift": "Spectroscopic redshift",
    "u_g": "Colour indices", "g_r": "Colour indices",
    "r_i": "Colour indices", "i_z": "Colour indices",
    "u": "Photometric bands", "g": "Photometric bands", "r": "Photometric bands",
    "i": "Photometric bands", "z": "Photometric bands",
}
GROUP_COLOR = {
    "Spectroscopic redshift": OK_COLOR,
    "Colour indices": WARN_COLOR,
    "Photometric bands": "#94A3B8",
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


def card(name: str):
    """A container the CSS turns into an elevated surface card (falls back gracefully on old Streamlit)."""
    try:
        return st.container(key=f"card-{name}")
    except TypeError:
        pass
    try:
        return st.container(border=True)
    except TypeError:
        return st.container()


def toggle_widget(label: str, **kwargs):
    """st.toggle where available, st.checkbox on older Streamlit."""
    fn = getattr(st, "toggle", None) or st.checkbox
    return fn(label, **kwargs)


def html_block(markup: str) -> None:
    """Render raw HTML. Blank lines and indentation are removed so Markdown never
    mistakes the snippet for a code block or splits the HTML block. Always start the markup with a <div>."""
    lines = [ln.strip() for ln in markup.strip().splitlines()]
    st.markdown("\n".join(ln for ln in lines if ln), unsafe_allow_html=True)


def section_header(title: str, subtitle: str = "", tag: str = "", tag_kind: str = "") -> None:
    sub = f'<div class="sec-sub">{subtitle}</div>' if subtitle else ""
    pill = f'<span class="pill {tag_kind}">{tag}</span>' if tag else ""
    html_block(f'<div class="sec"><div class="sec-row"><div class="sec-title">{title}</div>{pill}</div>{sub}</div>')


def fmt_signed(value: float, digits: int = 2) -> str:
    return f"{value:+.{digits}f}".replace("-", MINUS)


def fmt_num(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}".replace("-", MINUS)


# =============================================================================
#  INLINE SVG ART (flat, minimalist, no external assets)
# =============================================================================
def emblem_svg() -> str:
    return ('<svg class="emblem" viewBox="0 0 64 64" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Observatory emblem">'
            '<circle cx="32" cy="32" r="29" fill="none" stroke="#38BDF8" stroke-opacity=".55" stroke-width="1.4"/>'
            '<ellipse cx="32" cy="32" rx="25" ry="9" fill="none" stroke="#A855F7" stroke-opacity=".75" stroke-width="1.2" transform="rotate(-24 32 32)"/>'
            '<circle cx="54.84" cy="21.83" r="2.6" fill="#F59E0B"/>'
            '<path d="M32 15 L35.2 28.8 L49 32 L35.2 35.2 L32 49 L28.8 35.2 L15 32 L28.8 28.8 Z" fill="#F1F5F9"/>'
            '</svg>')


def class_icon(cls: str) -> str:
    """Minimalist flat emblem for each class."""
    if cls == "STAR":
        return ('<svg class="cls-icon" viewBox="0 0 96 96" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Star">'
                '<circle cx="48" cy="48" r="44" fill="rgba(245,158,11,.08)" stroke="rgba(245,158,11,.40)" stroke-width="1.2"/>'
                '<path d="M48 14 L54.4 41.6 L82 48 L54.4 54.4 L48 82 L41.6 54.4 L14 48 L41.6 41.6 Z" fill="#F59E0B"/>'
                '<circle cx="48" cy="48" r="7" fill="#FCD34D"/></svg>')
    if cls == "GALAXY":
        return ('<svg class="cls-icon" viewBox="0 0 96 96" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Spiral galaxy">'
                '<circle cx="48" cy="48" r="44" fill="rgba(14,165,233,.08)" stroke="rgba(14,165,233,.40)" stroke-width="1.2"/>'
                '<g transform="rotate(-18 48 48)" fill="none" stroke="#0EA5E9" stroke-width="3.4" stroke-linecap="round">'
                '<path d="M48 48 C48 36 58 28 70 31 C82 34 86 46 80 56"/>'
                '<path d="M48 48 C48 60 38 68 26 65 C14 62 10 50 16 40"/></g>'
                '<circle cx="48" cy="48" r="7" fill="#7DD3FC"/></svg>')
    return ('<svg class="cls-icon" viewBox="0 0 96 96" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Quasar">'
            '<circle cx="48" cy="48" r="44" fill="rgba(168,85,247,.08)" stroke="rgba(168,85,247,.40)" stroke-width="1.2"/>'
            '<g transform="rotate(14 48 48)">'
            '<path d="M48 12 L43.5 41 L52.5 41 Z" fill="#A855F7" fill-opacity=".8"/>'
            '<path d="M48 84 L43.5 55 L52.5 55 Z" fill="#A855F7" fill-opacity=".8"/>'
            '<ellipse cx="48" cy="48" rx="30" ry="8" fill="none" stroke="#A855F7" stroke-width="3"/></g>'
            '<circle cx="48" cy="48" r="6.5" fill="#E879F9"/></svg>')


def ring_svg(pct: float, color: str) -> str:
    radius = 44
    circ = 2 * math.pi * radius
    dash = circ * max(0.0, min(pct, 100.0)) / 100.0
    return ('<svg class="ring" viewBox="0 0 108 108" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Confidence">'
            '<circle cx="54" cy="54" r="44" fill="none" stroke="rgba(148,163,184,.18)" stroke-width="7"/>'
            f'<circle cx="54" cy="54" r="44" fill="none" stroke="{color}" stroke-width="7" stroke-linecap="round" '
            f'stroke-dasharray="{dash:.2f} {circ:.2f}" transform="rotate(-90 54 54)"/>'
            f'<text x="54" y="52" text-anchor="middle" dy=".35em" class="ring-n">{pct:.1f}%</text>'
            '<text x="54" y="73" text-anchor="middle" class="ring-l">confidence</text></svg>')


# =============================================================================
#  FEATURE SPECIFICATION (what the saved model actually needs)
# =============================================================================
@dataclass
class FeatureSpec:
    name: str            # exactly as stored in feature_names.joblib
    kind: str            # "core" | "meta" | "index"
    base: tuple          # raw input columns this feature needs
    pair: tuple = ()     # (a, b) for a colour index defined as a - b


_RAW_LOOKUP = {f.lower(): f for f in RAW_FEATURES}
_RAW_ALIASES = {"ra": "alpha", "dec": "delta", "mjd": "MJD"}
_SEP = r"[\s_\-\u2212\u2013\u2014]*"
_INDEX_RE = re.compile(rf"^(?:colou?r{_SEP})?([ugriz]){_SEP}(?:minus)?{_SEP}([ugriz])$", re.IGNORECASE)


def resolve_feature(name) -> "FeatureSpec | None":
    key = str(name).strip()
    low = key.lower()
    raw = _RAW_LOOKUP.get(low) or _RAW_ALIASES.get(low)
    if raw:
        return FeatureSpec(key, "core" if raw in CORE_FEATURES else "meta", (raw,))
    match = _INDEX_RE.match(key)
    if match and match.group(1).lower() != match.group(2).lower():
        a, b = match.group(1).lower(), match.group(2).lower()
        return FeatureSpec(key, "index", (a, b), (a, b))
    return None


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
    specs: list
    directory: Path
    proba_labels: list
    signature: str
    notes: list = field(default_factory=list)
    params: dict = field(default_factory=dict)
    n_trees: int = 0

    @property
    def needed_raw(self) -> list:
        needed = set()
        for spec in self.specs:
            needed.update(spec.base)
        return [f for f in RAW_FEATURES if f in needed]

    @property
    def active_meta(self) -> list:
        needed = set(self.needed_raw)
        return [m for m in META_FEATURES if m in needed]

    @property
    def inactive_meta(self) -> list:
        return [m for m in META_FEATURES if m not in self.active_meta]

    @property
    def index_names(self) -> list:
        return [s.name for s in self.specs if s.kind == "index"]

    @property
    def benchmark_layout(self) -> bool:
        """True when the saved model uses exactly the ten raw features of the verified benchmark run."""
        if self.index_names:
            return False
        return sorted(s.base[0] for s in self.specs) == sorted(BENCHMARK_FEATURES)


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
    if not features:
        raise ArtifactError(best, searched, broken={"feature_names.joblib": "The feature list is empty."})

    # Dynamic feature adaptation: every listed feature must be one the app can build from its inputs.
    specs, unknown = [], []
    for name in features:
        spec = resolve_feature(name)
        (specs if spec else unknown).append(spec if spec else name)
    if unknown:
        raise ArtifactError(best, searched, broken={
            "feature_names.joblib": (f"Cannot build: {', '.join(unknown)}. Supported inputs are redshift, u, g, r, i, z, "
                                     f"alpha, delta, plate, MJD and the colour indices u-g, g-r, r-i, i-z (or u_g, g_r, r_i, i_z).")})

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
    n_scaler = getattr(scaler, "n_features_in_", len(features))
    if n_scaler != len(features):
        notes.append(f"The scaler was fitted on {n_scaler} features but feature_names lists {len(features)}.")
    n_model = getattr(model, "n_features_in_", len(features))
    if n_model != len(features):
        notes.append(f"The model was fitted on {n_model} features but feature_names lists {len(features)}.")
    try:
        n_trees = len(getattr(model, "estimators_", []) or [])
    except Exception:  # noqa: BLE001
        n_trees = 0

    signature = "|".join(
        f"{name}:{(best / name).stat().st_mtime_ns}:{(best / name).stat().st_size}" for name in ARTIFACT_FILES)
    return Artifacts(model, scaler, encoder, features, specs, best, proba_labels, signature, notes, params, n_trees)


# =============================================================================
#  PREDICTION PIPELINE
#  raw inputs -> feature_names order (+ colour indices) -> scaler.transform -> RF -> inverse_transform
# =============================================================================
def build_feature_matrix(df: pd.DataFrame, art: Artifacts) -> pd.DataFrame:
    """Columns in the exact order of feature_names.joblib; colour indices are computed from the bands."""
    columns = []
    for spec in art.specs:
        if spec.kind == "index":
            a, b = spec.pair
            columns.append(df[a].to_numpy(dtype=float) - df[b].to_numpy(dtype=float))
        else:
            columns.append(df[spec.base[0]].to_numpy(dtype=float))
    return pd.DataFrame(np.column_stack(columns), columns=art.features, index=df.index)


def _align_to(estimator, frame: pd.DataFrame):
    """Hand sklearn a DataFrame only when its column names match what the estimator was fitted with."""
    names = getattr(estimator, "feature_names_in_", None)
    if names is None:
        return frame.to_numpy()
    names = [str(n) for n in names]
    cols = [str(c) for c in frame.columns]
    if cols == names:
        return frame
    if sorted(cols) == sorted(names) and len(set(cols)) == len(cols):
        return frame[names]
    return frame.to_numpy()


def _prepare(df: pd.DataFrame, art: Artifacts):
    ordered = build_feature_matrix(df, art)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scaled = np.asarray(art.scaler.transform(_align_to(art.scaler, ordered)), dtype=float)
    names = getattr(art.model, "feature_names_in_", None)
    if names is not None:
        names = [str(n) for n in names]
        if sorted(names) == sorted(art.features) and len(set(names)) == len(names):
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


def tree_votes(vals: dict, art: Artifacts):
    """Hard vote of every tree in the forest for one object, as {class: n_trees}; None if unavailable."""
    estimators = getattr(art.model, "estimators_", None)
    if not estimators:
        return None
    try:
        matrix = _prepare(pd.DataFrame([vals]), art)
        arr = np.asarray(matrix.to_numpy() if hasattr(matrix, "to_numpy") else matrix, dtype=np.float32)
        votes = {c: 0 for c in CLASS_ORDER}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for tree in estimators:
                votes[art.proba_labels[int(tree.predict(arr)[0])]] += 1
        return votes if sum(votes.values()) == len(estimators) else None
    except Exception:  # noqa: BLE001 - the vote tally is a bonus, never a failure
        return None


# =============================================================================
#  BATCH SURVEY HELPERS
# =============================================================================
class BatchInputError(ValueError):
    def __init__(self, message, missing=None, found=None):
        super().__init__(message)
        self.missing = list(missing or [])
        self.found = list(found or [])


def _canonical_columns(columns) -> dict:
    lookup = dict(_RAW_LOOKUP)
    lookup.update(_RAW_ALIASES)
    mapping, taken = {}, set()
    for col in columns:
        key = str(col).strip().lower()
        target = lookup.get(key)
        if target and target not in taken:
            mapping[col] = target
            taken.add(target)
    return mapping


@st.cache_data(show_spinner=False)
def sample_template_csv(columns: tuple) -> bytes:
    """60 illustrative rows scattered around the demo presets, limited to the columns the model needs."""
    rng = np.random.default_rng(7)
    rows = []
    for cls in ("STAR", "GALAXY", "QSO"):
        preset = PRESETS[cls]
        for _ in range(20):
            shift = rng.normal(0, 0.9)
            if cls == "STAR":
                z = float(np.clip(rng.normal(0.0, 0.0003), -0.004, 0.004))
            elif cls == "GALAXY":
                z = float(np.clip(rng.lognormal(math.log(0.25), 0.5), 0.02, 0.9))
            else:
                z = float(np.clip(rng.normal(1.8, 0.8), 0.3, 5.0))
            row = {b: round(float(np.clip(preset[b] + shift + rng.normal(0, 0.25), 11, 29)), 3) for b in BAND_NAMES}
            row.update(
                redshift=round(z, 4),
                plate=int(preset["plate"] + rng.integers(-400, 401)),
                MJD=int(preset["MJD"] + rng.integers(-300, 301)),
                alpha=round(float(np.clip(preset["alpha"] + rng.normal(0, 25), 0, 360)), 4),
                delta=round(float(np.clip(preset["delta"] + rng.normal(0, 8), -15, 80)), 4),
            )
            rows.append(row)
    frame = pd.DataFrame(rows)[list(columns)].sample(frac=1.0, random_state=11).reset_index(drop=True)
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

    needed = _art.needed_raw
    mapping = _canonical_columns(raw.columns)
    missing = [f for f in needed if f not in mapping.values()]
    if missing:
        raise BatchInputError("Required columns are missing.", missing=missing, found=list(raw.columns))

    renamed = raw.rename(columns=mapping)
    renamed = renamed.loc[:, ~renamed.columns.duplicated()]
    engineered = _art.index_names
    extras = [c for c in renamed.columns if c not in needed and c not in engineered]
    numeric = renamed[needed].apply(pd.to_numeric, errors="coerce")
    bad = pd.Series(~np.isfinite(numeric.to_numpy(dtype=float)).all(axis=1), index=numeric.index)  # empty, text, inf
    used_bands = [b for b in BAND_NAMES if b in needed]
    if used_bands:
        bad |= (numeric[used_bands] <= -9999).any(axis=1)  # SDSS sensor-fault sentinel
    n_invalid = int(bad.sum())
    if bad.all():
        raise BatchInputError("Every row has a missing value or a -9999 sensor-fault magnitude.")

    good = numeric.loc[~bad].reset_index(drop=True)
    labels, proba = predict_frame(good, _art)
    parts = [renamed.loc[~bad, extras].reset_index(drop=True), good]
    if engineered:
        parts.append(build_feature_matrix(good, _art)[engineered])
    out = pd.concat(parts, axis=1)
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
def _model_age_gyr(z: float) -> float:
    """Age of a flat LCDM universe at redshift z (analytic), in Gyr, for H0 = 70 and Omega_m = 0.3."""
    return ((2.0 / (3.0 * math.sqrt(OMEGA_L))) * HUBBLE_TIME_GYR
            * math.asinh(math.sqrt(OMEGA_L / OMEGA_M) * (1.0 + z) ** -1.5))


@st.cache_data(show_spinner=False, max_entries=512)
def cosmic_readout(z: float) -> dict:
    """Lookback time (Gyr), comoving distance (Gpc) and Universe age at emission (Gyr)."""
    z = max(float(z), 0.0)
    if z == 0.0:
        return {"lookback": 0.0, "comoving": 0.0, "age_emit": UNIVERSE_AGE_GYR}
    zs = np.linspace(0.0, z, 2001)
    inv_e = 1.0 / np.sqrt(OMEGA_M * (1.0 + zs) ** 3 + OMEGA_L)
    integral = float(np.sum((inv_e[1:] + inv_e[:-1]) * np.diff(zs)) / 2.0)
    lookback = _model_age_gyr(0.0) - _model_age_gyr(z)
    return {
        "lookback": lookback,
        "comoving": C_OVER_H0_MPC * integral / 1000.0,
        "age_emit": max(UNIVERSE_AGE_GYR - lookback, 0.05),
    }


def fmt_time(gyr: float) -> str:
    return f"{gyr * 1000:,.0f} Myr" if gyr < 1.0 else f"{gyr:.2f} Gyr"


def fmt_time_long(gyr: float) -> str:
    return f"{gyr * 1000:,.0f} million years" if gyr < 1.0 else f"{gyr:.1f} billion years"


def fmt_dist(gpc: float) -> str:
    return f"{gpc * 1000:,.0f} Mpc" if gpc < 1.0 else f"{gpc:.2f} Gpc"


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


def radial_velocity(z: float) -> float:
    return C_KM_S * z


def fmt_coords(alpha: float, delta: float) -> str:
    hours = (float(alpha) % 360.0) / 15.0
    h = int(hours)
    m = int(round((hours - h) * 60.0))
    if m == 60:
        h, m = (h + 1) % 24, 0
    return f"RA {alpha:.3f}\u00b0 ({h:02d}h {m:02d}m), Dec {fmt_signed(delta, 3)}\u00b0"


# =============================================================================
#  LIVE INPUT VALIDATION
# =============================================================================
def validate_inputs(vals: dict) -> list:
    """Returns [(level, message)] with level 'error' (verdict withheld) or 'warn' (verdict shown)."""
    issues = []
    for band in BAND_NAMES:
        v = float(vals[band])
        if v <= -9999:
            issues.append(("error", f"{band}-band magnitude is {v:g}, the SDSS sensor-fault sentinel. "
                                    f"Enter a real measurement to classify this object."))
        elif v < 10:
            issues.append(("warn", f"{band} = {v:.2f} is brighter than SDSS can measure without saturating (about 14 mag)."))
        elif v > 25:
            issues.append(("warn", f"{band} = {v:.2f} is fainter than SDSS detects (roughly 22 to 23 mag)."))
    if not any(level == "error" for level, _ in issues):
        for a, b in COLOR_PAIRS:
            if abs(float(vals[a]) - float(vals[b])) > 3.5:
                issues.append(("warn", f"{a}{NB_MINUS}{b} = {fmt_num(float(vals[a]) - float(vals[b]))} is an extreme colour. "
                                       f"Check the band order and the digits."))
    if float(vals["redshift"]) < 0:
        issues.append(("warn", "Negative redshift is a blueshift: the source moves toward us, plausible only for a nearby star."))
    return issues


# =============================================================================
#  OBJECT DOSSIER (plain-English astrophysical reading of the measurements)
# =============================================================================
def brightness_tier(r: float):
    if r < 15.0:
        return "Very bright", "close to the SDSS saturation limit, so the magnitudes may be less reliable"
    if r < 17.8:
        return "Bright", "inside the limit of the SDSS main galaxy sample (r below 17.77)"
    if r < 19.5:
        return "Moderate", "typical of SDSS spectroscopic targets"
    if r < 21.0:
        return "Faint", "near the limit of SDSS spectroscopy"
    return "Very faint", "beyond the usual depth of SDSS spectroscopy, so treat the photometry with care"


def star_profile(v: dict, z: float):
    ug, gr, ri = v["u"] - v["g"], v["g"] - v["r"], v["r"] - v["i"]
    if gr < 0.15:
        label, temp = "Hot blue-white star (O, B or A type)", "roughly 8,000 K and hotter"
    elif gr < 0.35:
        label, temp = "White to yellow-white star (late A or F type)", "about 6,000 to 8,000 K"
    elif gr < 0.55:
        label, temp = "Solar-type yellow star (G type)", "about 5,200 to 6,000 K"
    elif gr < 1.0 or ri < 0.45:
        label, temp = "Orange star (K type)", "about 3,900 to 5,200 K"
    else:
        label, temp = "Cool red star (M type)", "below roughly 3,900 K"
    if ug < 0.7:
        read = "is unusually blue for a normal star, so a hot star or an ultraviolet-excess source is possible"
    elif ug < 1.9:
        read = "falls in the range of ordinary main-sequence stars"
    else:
        read = "is high, the strong absorption of a cool stellar atmosphere"
    p1 = (f"A star is a self-luminous ball of gas. These colours place its surface at {temp}: "
          f"g{NB_MINUS}r = {fmt_num(gr)} sets the class, while u{NB_MINUS}g = {fmt_num(ug)} {read}.")
    if z < 0.005:
        vel = radial_velocity(z)
        p2 = (f"The redshift z = {z:.4f} is a Doppler shift of about {fmt_signed(vel, 0)} km/s along the line of sight, "
              f"so the object belongs to the Milky Way. Colour alone cannot separate dwarfs from giants, "
              f"so its luminosity class stays open.")
    else:
        p2 = (f"A redshift of z = {z:.4f} is larger than any Milky Way star shows, so this call leans on "
              f"colour and survey context. Treat it with caution.")
    return label, [p1, p2]


def galaxy_profile(v: dict, z: float):
    ug, gr = v["u"] - v["g"], v["g"] - v["r"]
    ur = ug + gr
    if ur >= 2.22 and gr >= 0.70:
        label = "Evolved red galaxy (elliptical or lenticular population)"
        read = "the signature of an old stellar population that stopped forming stars long ago"
    elif ur < 2.22 and gr < 0.60:
        label = "Young star-forming blue galaxy (spiral or irregular population)"
        read = "the signature of hot young stars born in recent star formation"
    else:
        label = "Transitional galaxy (green valley, or dust-reddened star formation)"
        read = "between the two extremes, as in galaxies that are shutting down star formation or are reddened by dust"
    p1 = (f"A galaxy is a gravitationally bound system of billions of stars with gas and dust. Its light is their pooled glow: "
          f"u{NB_MINUS}r = {fmt_num(ur)} and g{NB_MINUS}r = {fmt_num(gr)} are {read}.")
    if z < 0.005:
        p2 = (f"At z = {z:.4f} it would be a very nearby galaxy, close to the boundary with Milky Way sources, "
              f"so the redshift alone does not settle the call.")
    elif z > 0.15:
        p2 = (f"The colours are observed-frame. At z = {z:.3f} the spectrum is shifted toward the red and no k-correction "
              f"or dust correction is applied, so the sub-type is indicative rather than exact.")
    else:
        p2 = (f"At z = {z:.3f} the redshift shifts the colours only slightly, so the sub-type reading is fairly direct.")
    return label, [p1, p2]


def qso_profile(v: dict, z: float):
    ug, gr = v["u"] - v["g"], v["g"] - v["r"]
    if z >= 2.5 and ug >= 0.8:
        label = "Luminous quasar with a Lyman-alpha-suppressed u band"
    elif ug < 0.6 and gr < 0.5:
        label = "Luminous unobscured blue quasar (strong UV excess)"
    elif ug < 0.6:
        label = "UV-excess quasar with a redder optical continuum"
    elif gr >= 0.6 or ug >= 0.9:
        label = "Dust-reddened or host-dominated active nucleus"
    else:
        label = "Quasar with a weak UV excess"
    if ug < 0.6:
        read = "is below 0.6, the classic ultraviolet excess that separates quasars from ordinary stars"
    elif ug < 0.9:
        read = "shows only a mild ultraviolet excess"
    elif z >= 2.5:
        read = ("is redder because intergalactic hydrogen absorbs light blueward of Lyman-alpha at this redshift, "
                "which is not necessarily dust")
    else:
        read = "is redder than a typical quasar, pointing to dust along the line of sight or a host-galaxy contribution"
    p1 = (f"A quasar is the glowing nucleus of a distant galaxy: a supermassive black hole, millions to billions of times the "
          f"mass of the Sun, drags in gas through a hot accretion disk that can outshine the whole host galaxy. The disk emits a "
          f"blue power-law continuum. Here u{NB_MINUS}g = {fmt_num(ug)}, which {read}.")
    if z >= 0.3:
        p2 = (f"Quasars look like stars in images, but z = {z:.3f} places this one at a cosmological distance, "
              f"which is what separates it from a Milky Way star.")
    else:
        p2 = (f"A redshift of z = {z:.3f} is low for a quasar. A nearby active galaxy (Seyfert type) with visible host "
              f"starlight is the more likely picture.")
    return label, [p1, p2]


def photometric_reading(v: dict) -> list:
    ug, gr, ri, iz = (v[a] - v[b] for a, b in COLOR_PAIRS)
    uz = ug + gr + ri + iz
    if uz < 1.2:
        slope = f"flat and blue (u{NB_MINUS}z = {fmt_num(uz)}): the light is spread almost evenly from the ultraviolet to the infrared"
    elif uz < 2.6:
        slope = f"moderately red (u{NB_MINUS}z = {fmt_num(uz)}): the flux rises toward the infrared"
    else:
        slope = f"steeply red (u{NB_MINUS}z = {fmt_num(uz)}): most of the light emerges in the red and infrared"
    if ug < 0.6:
        uv = f"u{NB_MINUS}g = {fmt_num(ug)} signals an ultraviolet excess, the mark of hot gas or hot stars."
    elif ug > 1.8:
        uv = f"u{NB_MINUS}g = {fmt_num(ug)} shows a strong ultraviolet deficit, typical of cool atmospheres and old stellar populations."
    else:
        uv = f"u{NB_MINUS}g = {fmt_num(ug)} shows no ultraviolet excess."
    if gr >= 0.8:
        opt = f"The optical colours are red (g{NB_MINUS}r = {fmt_num(gr)})."
    elif gr <= 0.3:
        opt = f"The optical colours are blue (g{NB_MINUS}r = {fmt_num(gr)})."
    else:
        opt = f"The optical colours are intermediate (g{NB_MINUS}r = {fmt_num(gr)})."
    return [f"The colour slope from u to z is {slope}.", f"{uv} {opt}"]


def template_ranking(v: dict) -> list:
    """RMS distance (mag) between the object's band offsets relative to r and each typical class profile."""
    offsets = {b: float(v[b]) - float(v["r"]) for b in BAND_NAMES}
    ranking = []
    for cls in DISPLAY_ORDER:
        diffs = [offsets[b] - TEMPLATES[cls][b] for b in BAND_NAMES]
        ranking.append((cls, math.sqrt(sum(d * d for d in diffs) / len(diffs))))
    return sorted(ranking, key=lambda item: item[1])


def decision_drivers(pred: str, v: dict, probs: dict, votes) -> list:
    """Top physical reasons behind the verdict: [{'kind': for|mixed|against, 'title', 'text'}]."""
    z = float(v["redshift"])
    ug, gr, ri = v["u"] - v["g"], v["g"] - v["r"], v["r"] - v["i"]
    drivers = []

    # 1. redshift
    if pred == "STAR":
        if z < 0.005:
            drivers.append(("for", "Redshift is Galactic",
                            f"z = {z:.4f} is about {fmt_signed(radial_velocity(z), 0)} km/s, far too small for cosmic expansion. "
                            f"Only sources inside the Milky Way sit here."))
        else:
            drivers.append(("against", "Redshift is too high for a Galactic star",
                            f"z = {z:.4f} exceeds the 0.005 Galactic limit, which argues against a star."))
    elif pred == "GALAXY":
        if 0.005 <= z <= 0.8:
            drivers.append(("for", "Redshift is in the galaxy-dominated range",
                            f"z = {z:.3f} lies between 0.005 and 0.8, where galaxies dominate the SDSS sample."))
        elif z > 0.8:
            drivers.append(("mixed", "Redshift is beyond the galaxy-dominated range",
                            f"z = {z:.2f} is above 0.8, where quasars take over the sample, so redshift weakens this call."))
        else:
            drivers.append(("mixed", "Redshift is very low for a galaxy",
                            f"z = {z:.4f} would be a very nearby galaxy, which redshift alone cannot separate from a Galactic source."))
    else:
        if z > 0.8:
            drivers.append(("for", "Redshift is in the quasar-dominated range",
                            f"z = {z:.2f} is above 0.8, where luminous quasars outnumber galaxies among SDSS targets."))
        elif z >= 0.3:
            drivers.append(("mixed", "Redshift sits in the Galaxy/QSO overlap",
                            f"z = {z:.2f} is an intermediate distance where both classes are common, so redshift is not decisive."))
        else:
            drivers.append(("against", "Redshift is low for a quasar",
                            f"z = {z:.3f} is below the range where quasars are usual, which argues against this class."))

    # 2. colour
    if pred == "STAR":
        if ug >= 0.7:
            drivers.append(("for", "Smooth thermal colours",
                            f"u{NB_MINUS}g = {fmt_num(ug)} and g{NB_MINUS}r = {fmt_num(gr)} lie in the range of ordinary stellar atmospheres."))
        else:
            drivers.append(("mixed", "Unusual ultraviolet excess for a star",
                            f"u{NB_MINUS}g = {fmt_num(ug)} is bluer than most stars and resembles a hot star or a quasar."))
    elif pred == "GALAXY":
        if gr >= 0.7:
            drivers.append(("for", "Red colours of an evolved stellar population",
                            f"g{NB_MINUS}r = {fmt_num(gr)} and r{NB_MINUS}i = {fmt_num(ri)} match the pooled light of old stars."))
        elif ug < 0.6 and gr < 0.5:
            drivers.append(("mixed", "Blue, ultraviolet-rich colours",
                            f"u{NB_MINUS}g = {fmt_num(ug)} overlaps with quasar colours, so the galaxy call leans on other evidence."))
        else:
            drivers.append(("for", "Colours of pooled starlight",
                            f"u{NB_MINUS}g = {fmt_num(ug)} and g{NB_MINUS}r = {fmt_num(gr)} fit a mix of young and old stars rather than a single compact source."))
    else:
        if ug < 0.6:
            drivers.append(("for", "Ultraviolet excess",
                            f"u{NB_MINUS}g = {fmt_num(ug)} fits the hot accretion-disk light of a quasar rather than starlight."))
        elif z >= 2.5 and ug >= 0.8:
            drivers.append(("mixed", "Lyman-alpha forest reddens the u band",
                            f"u{NB_MINUS}g = {fmt_num(ug)} is expected at z = {z:.2f}, because intergalactic hydrogen absorbs the blue light."))
        elif ug >= 0.9:
            drivers.append(("against", "No ultraviolet excess",
                            f"u{NB_MINUS}g = {fmt_num(ug)} is redder than a typical quasar, so colour does not support this class."))
        else:
            drivers.append(("mixed", "Weak ultraviolet excess",
                            f"u{NB_MINUS}g = {fmt_num(ug)} is only mildly blue, so colour gives limited support."))

    # 3. ensemble agreement
    ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    (c_a, p_a), (c_b, p_b) = ranked[0], ranked[1]
    kind = "for" if p_a >= 0.85 else "mixed" if p_a >= 0.60 else "against"
    word = {"for": "Strong", "mixed": "Moderate", "against": "Weak"}[kind]
    text = (f"The forest gives {c_a} {p_a * 100:.1f}%, with {c_b} next at {p_b * 100:.1f}% "
            f"(a margin of {(p_a - p_b) * 100:.0f} points).")
    if votes:
        text += f" {votes[c_a]} of {sum(votes.values())} trees vote {c_a}."
    drivers.append((kind, f"{word} ensemble agreement", text))
    return [{"kind": k, "title": t, "text": x} for k, t, x in drivers[:3]]


def ambiguity_alerts(pred: str, z: float, probs: dict) -> list:
    ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    (c_a, p_a), (c_b, p_b) = ranked[0], ranked[1]
    alerts = []
    if p_a < 0.75:
        alerts.append(f"Confidence is {p_a * 100:.0f}%, below the 75% comfort level.")
    if (p_a - p_b) < 0.25:
        alerts.append(f"{c_a} leads {c_b} by only {(p_a - p_b) * 100:.0f} points; a margin of at least 25 is reassuring.")
    if 0.3 <= z <= 1.0:
        alerts.append(f"z = {z:.2f} sits in the Galaxy/QSO overlap zone (about 0.3 to 1.0), where both classes are common "
                      f"and their colours look alike.")
    if 0.002 <= z <= 0.02:
        alerts.append(f"z = {z:.4f} is on the boundary between Milky Way sources and the local universe, where a "
                      f"high-velocity star and a nearby dwarf galaxy can look alike.")
    if pred == "STAR" and z >= 0.02:
        alerts.append(f"The redshift z = {z:.3f} is far above the Galactic range expected for a star.")
    if pred == "GALAXY" and z > 1.5:
        alerts.append(f"The redshift z = {z:.2f} is unusually high for an ordinary galaxy.")
    if pred == "QSO" and z < 0.3:
        alerts.append(f"The redshift z = {z:.3f} is low for a quasar.")
    return alerts


def build_dossier(pred: str, v: dict, probs: dict, votes, art: Artifacts) -> dict:
    z = float(v["redshift"])
    if pred == "STAR":
        subtype, identity = star_profile(v, z)
    elif pred == "GALAXY":
        subtype, identity = galaxy_profile(v, z)
    else:
        subtype, identity = qso_profile(v, z)
    tier, tier_note = brightness_tier(float(v["r"]))
    reading = photometric_reading(v)
    reading.append(f"At r = {float(v['r']):.2f} this is a {tier.lower()} SDSS target, {tier_note}.")
    note = ""
    if art.active_meta:
        note = (f"This saved model also reads {', '.join(art.active_meta)}. Those columns describe where and when SDSS "
                f"observed, not what the object is (see the benchmark tab).")
    return {
        "subtype": subtype,
        "identity": identity,
        "tier": tier,
        "reading": reading,
        "drivers": decision_drivers(pred, v, probs, votes),
        "alerts": ambiguity_alerts(pred, z, probs),
        "ranking": template_ranking(v),
        "coords": fmt_coords(float(v["alpha"]), float(v["delta"])),
        "model_note": note,
    }


# =============================================================================
#  PLOTLY BUILDERS (transparent canvas, hairline grid, semantic class colours)
# =============================================================================
def style_fig(fig: go.Figure, height=None, margin=None, legend=False) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT_BODY, color="#CBD5E1", size=12),
        margin=margin or dict(l=8, r=8, t=8, b=8),
        showlegend=legend,
        hoverlabel=dict(bgcolor="#0B1220", bordercolor="rgba(148,163,184,0.40)",
                        font=dict(family=FONT_MONO, size=12, color="#F1F5F9")),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
                    bgcolor="rgba(0,0,0,0)", font=dict(size=12, color="#CBD5E1")),
    )
    if height:
        fig.update_layout(height=height)
    axis = dict(gridcolor=GRID, zerolinecolor="rgba(148,163,184,0.18)", linecolor="rgba(148,163,184,0.22)",
                tickfont=dict(family=FONT_MONO, size=11, color="#94A3B8"),
                title_font=dict(family=FONT_BODY, size=12, color="#94A3B8"))
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


def fig_probabilities(proba: dict, pred: str) -> go.Figure:
    pct = [proba[c] * 100 for c in CLASS_ORDER]
    fig = go.Figure()
    fig.add_bar(y=CLASS_ORDER, x=[100] * 3, orientation="h", hoverinfo="skip", showlegend=False,
                marker=dict(color="rgba(148,163,184,0.09)"))
    fig.add_bar(
        y=CLASS_ORDER, x=pct, orientation="h", showlegend=False,
        marker=dict(color=[CLASS_INFO[c]["c1"] for c in CLASS_ORDER],
                    opacity=[1.0 if c == pred else 0.45 for c in CLASS_ORDER]),
        text=[f"{v:.1f}%" for v in pct], textposition="outside", cliponaxis=False,
        textfont=dict(family=FONT_MONO, size=13, color="#F1F5F9"),
        hovertemplate="%{y}: %{x:.2f}%<extra></extra>",
    )
    fig.update_layout(barmode="overlay", bargap=0.42)
    style_fig(fig, height=180, margin=dict(l=8, r=62, t=4, b=4))
    fig.update_xaxes(range=[0, 100], ticksuffix="%", dtick=25)
    fig.update_yaxes(autorange="reversed", showgrid=False,
                     tickfont=dict(family=FONT_DISPLAY, size=13, color="#E2E8F0"))
    return fig


def fig_spectrum(vals: dict, pred: str, compare: bool) -> go.Figure:
    ci = CLASS_INFO[pred]
    xs = [WAVELENGTH[b] for b in BAND_NAMES]
    ys = [float(vals[b]) for b in BAND_NAMES]
    all_y = list(ys)
    fig = go.Figure()
    if compare:
        r0 = float(vals["r"])
        for cls in DISPLAY_ORDER:
            tys = [r0 + TEMPLATES[cls][b] for b in BAND_NAMES]
            all_y += tys
            title = CLASS_INFO[cls]["title"].lower()
            fig.add_trace(go.Scatter(
                x=xs, y=tys, mode="lines", name=f"Typical {title}", opacity=0.9,
                line=dict(color=CLASS_INFO[cls]["c1"], width=1.7, dash="dash", shape="spline", smoothing=0.5),
                hovertemplate=f"<b>Typical {title}</b><br>%{{x}} nm<br>magnitude %{{y:.2f}}<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=xs, y=ys, mode="lines+markers", name="Your object",
        line=dict(width=3, color=ci["hi"], shape="spline", smoothing=0.5),
        marker=dict(size=10, color="#070B14", line=dict(width=2.4, color=ci["hi"])),
        customdata=[[b, d] for b, _, d in BANDS],
        hovertemplate="<b>%{customdata[0]}-band</b> (%{customdata[1]})<br>%{x} nm<br>magnitude %{y:.2f}<extra></extra>",
    ))
    lo, hi = min(all_y), max(all_y)
    pad = max(0.35, (hi - lo) * 0.12)
    style_fig(fig, height=310, margin=dict(l=8, r=12, t=30 if compare else 10, b=8), legend=compare)
    fig.update_xaxes(range=[325, 925], tickvals=xs, showgrid=False,
                     ticktext=[f"{b}<br>{w} nm" for b, w, _ in BANDS])
    fig.update_yaxes(range=[hi + pad, lo - pad], title_text="Magnitude (brighter is up)")
    return fig


def fig_donut(counts: dict) -> go.Figure:
    values = [counts.get(c, 0) for c in CLASS_ORDER]
    fig = go.Figure(go.Pie(
        labels=CLASS_ORDER, values=values, hole=0.68, sort=False, direction="clockwise",
        marker=dict(colors=[CLASS_INFO[c]["c1"] for c in CLASS_ORDER], line=dict(color="#0F172A", width=3)),
        textinfo="percent", textfont=dict(family=FONT_MONO, size=12, color="#F8FAFC"),
        hovertemplate="%{label}: %{value:,} objects (%{percent})<extra></extra>",
    ))
    fig.add_annotation(text=f"<b>{sum(values):,}</b><br><span style='font-size:12px;color:#94A3B8'>objects</span>",
                       x=0.5, y=0.5, showarrow=False, font=dict(family=FONT_MONO, size=22, color="#F1F5F9"))
    style_fig(fig, height=330, margin=dict(l=8, r=8, t=8, b=8), legend=True)
    fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.02, xanchor="center", x=0.5))
    return fig


def fig_scatter(results: pd.DataFrame):
    if "redshift" not in results.columns or "r" not in results.columns:
        return None
    sample = results if len(results) <= 15000 else results.sample(15000, random_state=7)
    trace = go.Scattergl if len(sample) > 1500 else go.Scatter
    fig = go.Figure()
    for cls in CLASS_ORDER:
        d = sample[sample["predicted_class"] == cls]
        if d.empty:
            continue
        ci = CLASS_INFO[cls]
        fig.add_trace(trace(
            x=d["redshift"], y=d["r"], mode="markers", name=cls, customdata=d["confidence"],
            marker=dict(size=6, color=ci["c1"], opacity=0.75, line=dict(width=0)),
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
        ("Test macro F1", "test", "#CBD5E1"),
        ("5-fold CV mean", "cv", OK_COLOR),
    ]
    fig = go.Figure()
    for label, key, color in series:
        kwargs = {}
        label_pos, label_color = "outside", "#CBD5E1"
        if key == "cv":  # labels sit inside the bar so the error-bar caps never collide with them
            kwargs["error_y"] = dict(type="data", array=[b["cv_std"] for b in BENCHMARK], visible=True,
                                     color="#F8FAFC", thickness=1.6, width=6)
            label_pos, label_color = "inside", "#022C22"
            kwargs["insidetextanchor"] = "middle"
        fig.add_trace(go.Bar(
            name=label, x=names, y=[b[key] for b in BENCHMARK],
            marker=dict(color=color, line=dict(width=0)),
            text=[f"{b[key]:.4f}" for b in BENCHMARK], textposition=label_pos, cliponaxis=False,
            textfont=dict(family=FONT_MONO, size=11, color=label_color),
            hovertemplate=f"<b>%{{x}}</b><br>{label}: %{{y:.4f}}<extra></extra>", **kwargs))
    fig.update_layout(barmode="group", bargap=0.28, bargroupgap=0.08)
    style_fig(fig, height=420, margin=dict(l=8, r=8, t=36, b=8), legend=True)
    fig.update_yaxes(range=[0.93, 1.0], tickformat=".2f", title_text="Macro F1 (axis starts at 0.93)")
    fig.update_xaxes(showgrid=False, tickfont=dict(family=FONT_DISPLAY, size=13, color="#E2E8F0"))
    fig.add_annotation(x=WINNER["model"], y=0.9915, yref="y", text="Best test F1 and CV score", showarrow=False,
                       font=dict(size=12, color=OK_HI, family=FONT_BODY))
    return fig


def fig_pruning() -> go.Figure:
    rows = [("Default Random Forest", 1.0000, 0.9763), ("Tuned (max_depth=20, min_samples_leaf=5)", 0.9836, 0.9763)]
    fig = go.Figure()
    for label, train, test in rows:
        gap = (train - test) * 100
        fig.add_trace(go.Scatter(x=[test, train], y=[label, label], mode="lines", showlegend=False, hoverinfo="skip",
                                 line=dict(color=BAD_COLOR, width=3)))
        fig.add_annotation(x=(train + test) / 2, y=label, text=f"gap {gap:.2f}%", showarrow=False, yshift=22,
                           font=dict(family=FONT_MONO, size=13, color="#FDA4AF"))
    fig.add_trace(go.Scatter(x=[r[1] for r in rows], y=[r[0] for r in rows], mode="markers", name="Train F1",
                             marker=dict(size=14, color="#64748B", line=dict(width=2, color="#CBD5E1")),
                             hovertemplate="Train F1 %{x:.4f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[r[2] for r in rows], y=[r[0] for r in rows], mode="markers", name="Test F1",
                             marker=dict(size=14, color="#F8FAFC", line=dict(width=2, color=OK_HI)),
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
        z=row ** 0.4, x=CLASS_ORDER, y=CLASS_ORDER, showscale=False, xgap=4, ygap=4,
        text=[[f"{cm[i, j]:,}" for j in range(3)] for i in range(3)], texttemplate="%{text}",
        textfont=dict(family=FONT_MONO, size=17, color="#F8FAFC"),
        customdata=hover, hovertemplate="%{customdata}<extra></extra>",
        colorscale=[[0, "#0B1220"], [0.2, "#0C2540"], [0.5, "#0A5E86"], [1, "#0EA5E9"]]))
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
            marker=dict(color=color, line=dict(width=0)),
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
#  THEME (custom CSS). Colours that Streamlit itself paints (slider track, focus accents)
#  come from .streamlit/config.toml, so no filter hacks are needed here.
# =============================================================================
CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600&family=Space+Grotesk:wght@500;600;700&display=swap');

:root{
  --bg:#070B14; --surface:rgba(15,23,42,.78); --sunk:rgba(7,11,20,.55);
  --edge:rgba(148,163,184,.16); --edge2:rgba(148,163,184,.30);
  --txt:#F1F5F9; --txt2:#94A3B8; --txt3:#64748B; --accent:#38BDF8;
  --ok:#10B981; --ok2:#34D399; --warn:#FBBF24; --bad:#FB7185;
  --fd:'Space Grotesk','Segoe UI',system-ui,sans-serif;
  --fb:'Inter',system-ui,-apple-system,'Segoe UI',sans-serif;
  --fm:'JetBrains Mono',ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
}

/* ---------- page shell ---------- */
.stApp,[data-testid="stApp"]{
  background-color:#070B14 !important;
  background-image:radial-gradient(1200px 620px at 14% -10%,rgba(56,189,248,.075),transparent 62%),
                   radial-gradient(900px 520px at 100% 0%,rgba(168,85,247,.05),transparent 60%) !important;
  background-attachment:fixed !important;
  color:var(--txt); font-family:var(--fb); color-scheme:dark;
}
[data-testid="stAppViewContainer"],[data-testid="stMain"],section.main{background:transparent !important}
[data-testid="stHeader"]{background:transparent !important}
#MainMenu,footer,[data-testid="stDecoration"],[data-testid="stStatusWidget"],[data-testid="stToolbarActions"],.stDeployButton{
  display:none !important; visibility:hidden !important}
.block-container,[data-testid="stMainBlockContainer"]{padding:1.25rem 2rem 3rem !important; max-width:1440px !important}
::-webkit-scrollbar{width:10px;height:10px}
::-webkit-scrollbar-thumb{background:rgba(148,163,184,.24);border-radius:8px}
::-webkit-scrollbar-track{background:transparent}

/* ---------- typography ---------- */
.stApp h1,.stApp h2,.stApp h3,.stApp h4{font-family:var(--fd) !important;color:var(--txt) !important}
.stApp p,.stApp li{font-family:var(--fb)}
.stApp [data-testid="stMarkdownContainer"] p,.stApp [data-testid="stMarkdownContainer"] li{color:#CBD5E1}
.stApp [data-testid="stCaptionContainer"],.stApp [data-testid="stCaptionContainer"] p{color:var(--txt2) !important}
.stApp [data-testid="stWidgetLabel"] p,.stApp label p{font:500 .78rem/1.3 var(--fb) !important;color:var(--txt2) !important}
.sec{margin:0 0 .15rem}
.sec-row{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
.sec-title{font:600 1.04rem/1.25 var(--fd);color:var(--txt)}
.sec-sub{font:400 .82rem/1.5 var(--fb);color:var(--txt2);margin-top:3px;max-width:76ch}
.fine{font:400 .76rem/1.55 var(--fb);color:var(--txt3);margin-top:6px;max-width:90ch}
.pill{display:inline-flex;align-items:center;gap:6px;font:500 .72rem var(--fb);color:var(--txt2);padding:3px 10px;border-radius:999px;
  border:1px solid var(--edge2);background:rgba(148,163,184,.06);white-space:nowrap}
.pill.ok{color:var(--ok2);border-color:rgba(16,185,129,.40);background:rgba(16,185,129,.08)}
.pill.warn{color:#FDE68A;border-color:rgba(251,191,36,.40);background:rgba(251,191,36,.07)}
.pill.mono{font-family:var(--fm)}

/* Streamlit pulls markdown up by 1rem to offset paragraph margins; our HTML blocks are <div>s and must not lose that space */
[data-testid="stMarkdownContainer"]:has(> div){margin-bottom:0 !important}

/* ---------- cards ---------- */
div[class*="st-key-card-"]{
  background:var(--surface); border:1px solid var(--edge); border-radius:14px; padding:1.1rem 1.3rem 1.3rem;
  box-shadow:inset 0 1px 0 rgba(255,255,255,.03); transition:border-color .2s,box-shadow .2s,transform .2s;
}
div[class*="st-key-card-"]:hover{border-color:var(--edge2);box-shadow:inset 0 1px 0 rgba(255,255,255,.04),0 10px 26px -14px rgba(0,0,0,.65);transform:translateY(-1px)}
div[class*="st-key-card-"] [data-testid="stVerticalBlock"],div[class*="st-key-card-"][data-testid="stVerticalBlock"]{gap:.8rem}

/* ---------- hero ---------- */
.hero{display:flex;flex-direction:column;gap:18px;padding:22px 26px 20px;margin:0 0 .5rem;border-radius:16px;
  background:linear-gradient(180deg,rgba(15,23,42,.82),rgba(15,23,42,.5));border:1px solid var(--edge)}
.hero-top{display:flex;gap:18px;align-items:center;flex-wrap:wrap}
.hero-emblem{flex:0 0 58px;width:58px;height:58px}
.emblem{width:100%;height:100%;display:block}
.hero-text{flex:1 1 360px;min-width:0}
.hero-chip{margin-left:auto}
.hero-title{font:600 clamp(1.5rem,2.4vw,1.95rem)/1.15 var(--fd);letter-spacing:-.01em;color:var(--txt)}
.hero-title .alt{color:var(--txt2);font-weight:500;font-size:.62em;margin-left:8px;white-space:nowrap}
.hero-sub{margin:8px 0 0;max-width:78ch;font:400 .92rem/1.6 var(--fb);color:var(--txt2)}
.hero-stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:1px;border-radius:12px;overflow:hidden;
  border:1px solid var(--edge);background:var(--edge)}
.hero-stat{padding:11px 16px;background:#0B1220}
.hero-stat .k{display:block;font:400 .72rem var(--fb);color:var(--txt2)}
.hero-stat .v{display:block;margin-top:2px;font:600 1.08rem var(--fm);color:var(--txt)}

/* ---------- tabs ---------- */
.stTabs [role="tablist"],.stTabs [data-baseweb="tab-list"]{gap:4px;background:transparent !important;border-bottom:1px solid var(--edge) !important;
  padding:0 2px;flex-wrap:wrap;box-shadow:none !important}
[data-testid="stTabs"]>[data-orientation]{box-shadow:none !important}
.stTabs [role="tablist"]::after{content:none !important;display:none !important}
.stTabs [role="tab"]{height:auto;padding:11px 16px;border-radius:8px 8px 0 0;background:transparent !important;color:var(--txt2) !important;
  font:500 .9rem var(--fd);border:none;transition:color .2s,background .2s}
.stTabs [role="tab"] [data-testid="stMarkdownContainer"] p{color:inherit !important;font:inherit !important;margin:0}
.stTabs [role="tab"]:hover{color:var(--txt) !important;background:rgba(148,163,184,.07) !important}
.stTabs [role="tab"][aria-selected="true"]{color:var(--txt) !important;font-weight:600;box-shadow:inset 0 -2px 0 var(--accent)}
.stTabs [role="tab"]:focus-visible{outline:2px solid var(--accent);outline-offset:-2px}
.stTabs .react-aria-SelectionIndicator,.stTabs [data-baseweb="tab-highlight"],.stTabs [data-baseweb="tab-border"]{display:none !important}
.stTabs [role="tabpanel"],.stTabs [data-baseweb="tab-panel"]{padding-top:1.1rem}

/* ---------- buttons ---------- */
.stButton>button,.stDownloadButton>button{font:600 .86rem/1.2 var(--fd);border-radius:10px;padding:.5rem .75rem;min-height:2.7rem;color:#E2E8F0;
  background:rgba(15,23,42,.8);border:1px solid var(--edge2);transition:border-color .2s,background .2s,color .2s}
.stButton>button p,.stDownloadButton>button p{font:inherit !important;color:inherit !important;margin:0}
.stButton>button:hover,.stDownloadButton>button:hover{color:#F8FAFC;border-color:var(--accent);background:rgba(56,189,248,.09)}
.stButton>button:focus-visible,.stDownloadButton>button:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.st-key-preset_star button{border-color:rgba(245,158,11,.45) !important;color:#FCD34D !important}
.st-key-preset_star button:hover{border-color:#F59E0B !important;background:rgba(245,158,11,.10) !important}
.st-key-preset_galaxy button{border-color:rgba(14,165,233,.45) !important;color:#7DD3FC !important}
.st-key-preset_galaxy button:hover{border-color:#0EA5E9 !important;background:rgba(14,165,233,.10) !important}
.st-key-preset_qso button{border-color:rgba(168,85,247,.45) !important;color:#E879F9 !important}
.st-key-preset_qso button:hover{border-color:#A855F7 !important;background:rgba(168,85,247,.10) !important}
.st-key-preset_border button{border-style:dashed !important;border-color:rgba(203,213,225,.45) !important;color:#E2E8F0 !important}
.st-key-preset_border button:hover{border-color:#CBD5E1 !important;background:rgba(203,213,225,.08) !important}
.st-key-preset_reset button{background:transparent !important;color:var(--txt2) !important;border-color:var(--edge) !important}
.st-key-preset_reset button:hover{color:var(--txt) !important;border-color:var(--edge2) !important;background:rgba(148,163,184,.08) !important}
.st-key-dl_predictions button,.st-key-dl_template button{border-color:rgba(16,185,129,.50) !important;color:#6EE7B7 !important}
.st-key-dl_predictions button:hover,.st-key-dl_template button:hover{background:rgba(16,185,129,.10) !important;border-color:#10B981 !important}

/* ---------- inputs ---------- */
[data-testid="stNumberInputContainer"],[data-testid="stNumberInput"] [data-baseweb="input"]{background:var(--sunk) !important;
  border:1px solid var(--edge2) !important;border-radius:9px !important;overflow:hidden;transition:border-color .2s,box-shadow .2s}
[data-testid="stNumberInput"] [data-baseweb="base-input"]{background:transparent !important}
[data-testid="stNumberInputContainer"]:focus-within,[data-testid="stNumberInput"] [data-baseweb="input"]:focus-within{
  border-color:var(--accent) !important;box-shadow:0 0 0 1px var(--accent) !important}
[data-testid="stNumberInputField"],[data-testid="stNumberInput"] input{color:var(--txt) !important;-webkit-text-fill-color:var(--txt) !important;
  font-family:var(--fm) !important;font-size:.92rem !important;background:transparent !important;caret-color:var(--accent);min-width:0}
[data-testid="stNumberInputStepUp"],[data-testid="stNumberInputStepDown"]{background:rgba(148,163,184,.08) !important;color:var(--txt2) !important}
[data-testid="stNumberInputStepUp"]:hover,[data-testid="stNumberInputStepDown"]:hover{background:rgba(56,189,248,.18) !important;color:var(--txt) !important}
.st-key-in_redshift [data-testid="stNumberInputStepUp"],.st-key-in_redshift [data-testid="stNumberInputStepDown"]{display:none !important}
[data-testid="stSlider"] [data-testid="stSliderThumbValue"] p,[data-testid="stSlider"] [data-testid="stSliderTickBar"] p{font-family:var(--fm) !important}
[data-testid="stSlider"]{padding:1.15rem .5rem 0}
[data-testid="stToggle"] label p,[data-testid="stCheckbox"] label p{font:500 .8rem var(--fb) !important;color:#CBD5E1 !important}

/* ---------- expanders / uploader / alerts / dataframe ---------- */
[data-testid="stExpander"]{background:transparent !important;border:none !important}
[data-testid="stExpander"] details{background:rgba(7,11,20,.4) !important;border:1px solid var(--edge) !important;border-radius:12px !important}
[data-testid="stExpander"] details:hover{border-color:var(--edge2) !important}
[data-testid="stExpanderDetails"]{border-top:1px solid var(--edge) !important}
[data-testid="stExpander"] summary{padding:.6rem .9rem !important;background:transparent !important;border-radius:12px}
[data-testid="stExpander"] summary:hover{background:rgba(148,163,184,.06) !important}
[data-testid="stExpander"] summary [data-testid="stIconMaterial"]{color:var(--txt2) !important}
[data-testid="stExpander"] summary p{font:500 .88rem var(--fd) !important;color:var(--txt) !important}
[data-testid="stFileUploaderDropzone"]{background:rgba(7,11,20,.5) !important;border:1.5px dashed var(--edge2) !important;border-radius:12px !important;transition:border-color .2s}
[data-testid="stFileUploaderDropzone"]:hover{border-color:var(--accent) !important}
[data-testid="stFileUploaderDropzone"] *{color:#CBD5E1}
[data-testid="stFileUploaderDropzone"] button{border:1px solid var(--edge2) !important;background:rgba(56,189,248,.08) !important;color:#E0F2FE !important;border-radius:9px !important}
[data-testid="stAlert"]{background:var(--surface) !important;border:1px solid var(--edge) !important;border-radius:12px !important}
[data-testid="stDataFrame"]{border:1px solid var(--edge);border-radius:12px;overflow:hidden}

/* ---------- sidebar ---------- */
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0B1220,#070B14) !important;border-right:1px solid var(--edge)}
[data-testid="stSidebar"][aria-expanded="true"]{min-width:18rem !important;max-width:18rem !important}
[data-testid="stSidebar"] [data-testid="stSidebarContent"]{padding-top:.4rem}
.side-brand{display:flex;gap:12px;align-items:center;padding:6px 2px 14px;border-bottom:1px solid var(--edge);margin-bottom:14px}
.side-brand .emblem{width:42px;height:42px;flex:0 0 42px}
.side-brand .name{font:600 1rem var(--fd);color:var(--txt)}
.side-brand .tag{font:400 .76rem var(--fb);color:var(--txt2)}
.side-h{font:600 .84rem var(--fd);color:var(--txt);margin:16px 0 8px}
.side-row{display:flex;gap:10px;align-items:flex-start;padding:7px 10px;border-radius:9px;background:rgba(15,23,42,.6);border:1px solid var(--edge);margin-bottom:6px}
.dot{flex:0 0 8px;width:8px;height:8px;border-radius:50%;display:inline-block;background:var(--txt3)}
.side-row .dot{margin-top:6px}
.dot.ok{background:var(--ok2)} .dot.bad{background:var(--bad)} .dot.warn{background:var(--warn)}
.side-row .f{font:500 .78rem var(--fm);color:#E2E8F0;word-break:break-all}
.side-row .d{font:400 .72rem var(--fb);color:var(--txt3)}
.side-kv{display:flex;justify-content:space-between;gap:10px;padding:6px 2px;border-bottom:1px solid var(--edge);font:400 .8rem var(--fb);color:var(--txt2)}
.side-kv .v{font:500 .8rem var(--fm);color:#E2E8F0;text-align:right}
.feat-grid{display:flex;flex-wrap:wrap;gap:6px}
.feat{font:500 .74rem var(--fm);color:#BAE6FD;background:rgba(56,189,248,.07);border:1px solid rgba(56,189,248,.24);border-radius:7px;padding:3px 8px}
.feat.idx{color:#E9D5FF;background:rgba(168,85,247,.08);border-color:rgba(168,85,247,.30)}
.side-warn{margin-top:10px;padding:10px 12px;border-radius:10px;background:rgba(251,191,36,.07);border:1px solid rgba(251,191,36,.38);font:400 .78rem/1.5 var(--fb);color:#FDE68A}
.side-note{margin-top:14px;font:400 .78rem/1.55 var(--fb);color:var(--txt3)}
.credit{font:400 .74rem/1.5 var(--fb);color:var(--txt3)}
.app-footer{margin:2.2rem 0 0;padding-top:14px;border-top:1px solid var(--edge);text-align:center;font:400 .76rem var(--fb);color:var(--txt3)}

/* ---------- diagnostic / empty / notices ---------- */
.diag{border-radius:14px;padding:20px 24px;margin:6px 0 10px;background:var(--surface);border:1px solid rgba(251,113,133,.45);border-left:3px solid var(--bad)}
.diag.info{border-color:var(--edge2);border-left:3px solid var(--accent)}
.diag-h{font:600 1.12rem var(--fd);color:var(--txt);margin-bottom:6px}
.diag-p{font:400 .9rem/1.6 var(--fb);color:#CBD5E1;margin:0 0 12px;max-width:80ch}
.diag-list{display:grid;gap:8px;margin:10px 0}
.diag-item{display:flex;gap:12px;align-items:flex-start;padding:9px 12px;border-radius:10px;background:var(--sunk);border:1px solid var(--edge)}
.diag-item .dot{margin-top:6px}
.diag-item .f{font:600 .86rem var(--fm);color:var(--txt)}
.diag-item .d{font:400 .8rem/1.5 var(--fb);color:var(--txt2);word-break:break-word}
.diag code{font:500 .8rem var(--fm);color:#FDA4AF;background:rgba(7,11,20,.7);padding:1px 6px;border-radius:6px}
.chipset{display:flex;flex-wrap:wrap;gap:6px;margin-top:10px}
.chipset span{font:500 .78rem var(--fm);color:#BAE6FD;background:rgba(56,189,248,.07);border:1px solid rgba(56,189,248,.24);border-radius:7px;padding:3px 9px}
.status-chip{display:inline-flex;gap:8px;align-items:center;font:500 .8rem var(--fb);color:var(--txt2);padding:5px 12px;border-radius:999px;
  background:rgba(15,23,42,.7);border:1px solid var(--edge)}
.status-chip b{font:600 .8rem var(--fm);color:var(--txt)}
.notice{margin:0;padding:11px 14px;border-radius:10px;background:rgba(251,191,36,.06);border:1px solid rgba(251,191,36,.36);font:400 .84rem/1.5 var(--fb);color:#FDE68A}
.issues{display:grid;gap:8px}
.issue{display:flex;gap:10px;align-items:flex-start;padding:9px 12px;border-radius:10px;font:400 .8rem/1.5 var(--fb)}
.issue .dot{margin-top:6px}
.issue.warn{background:rgba(251,191,36,.06);border:1px solid rgba(251,191,36,.34);color:#FDE68A}
.issue.warn .dot{background:var(--warn)}
.issue.error{background:rgba(251,113,133,.07);border:1px solid rgba(251,113,133,.45);color:#FECDD3}
.issue.error .dot{background:var(--bad)}
.valid{display:flex;gap:8px;align-items:center;font:400 .78rem var(--fb);color:var(--txt3)}

/* ---------- redshift regime strip ---------- */
.regime{margin:2px 0 4px}
.regime-bar{position:relative;display:flex;height:8px;border-radius:999px;background:rgba(148,163,184,.12)}
.regime-bar .seg{display:block;height:100%}
.regime-bar .s1{width:18%;background:rgba(245,158,11,.70);border-radius:999px 0 0 999px}
.regime-bar .s2{width:34%;background:rgba(14,165,233,.70)}
.regime-bar .s3{width:48%;background:rgba(168,85,247,.70);border-radius:0 999px 999px 0}
.regime-bar .mark{position:absolute;top:-5px;width:3px;height:18px;margin-left:-1.5px;border-radius:2px;background:#F8FAFC;
  box-shadow:0 0 0 2px rgba(7,11,20,.9);transition:left .25s ease}
.regime-legend{display:flex;margin-top:9px;font:400 .72rem/1.35 var(--fb);color:var(--txt2)}
.regime-legend span{display:block}
.regime-legend .l1{width:18%}.regime-legend .l2{width:34%}.regime-legend .l3{width:48%;text-align:right}

/* ---------- verdict ---------- */
.verdict{display:flex;flex-direction:column;gap:12px}
.v-top{display:flex;gap:18px;align-items:center;padding-left:16px;border-left:3px solid var(--c1)}
.v-icon{flex:0 0 74px;width:74px;height:74px}
.cls-icon{width:100%;height:100%;display:block}
.v-main{flex:1;min-width:0}
.v-kicker{font:500 .78rem var(--fb);color:var(--txt2)}
.v-class{font:700 clamp(1.7rem,2.6vw,2.2rem)/1.05 var(--fd);letter-spacing:.04em;color:var(--hi);margin:2px 0 4px}
.v-desc{font:400 .84rem/1.4 var(--fb);color:#CBD5E1}
.v-ring{flex:0 0 100px;width:100px;height:100px}
.ring{width:100%;height:100%;display:block}
.ring-n{font:600 18px var(--fm);fill:#F1F5F9}
.ring-l{font:400 9.5px var(--fb);fill:#94A3B8}
.v-line{font:400 .88rem/1.55 var(--fb);color:#CBD5E1}
.v-line b{color:var(--txt);font-weight:600}
.v-votes{font:400 .78rem/1.5 var(--fb);color:var(--txt2);margin-top:2px}

/* ---------- dossier ---------- */
.dsec{padding-top:14px;border-top:1px solid var(--edge)}
.dsec-h{font:600 .92rem var(--fd);color:var(--txt);margin-bottom:8px}
.dsec.first{border-top:none;padding-top:0}
.subtype{display:flex;gap:10px;align-items:center;margin-bottom:8px;font:600 1rem/1.35 var(--fd);color:var(--hi)}
.subtype .dot{background:var(--c1);width:10px;height:10px;flex:0 0 10px}
.prose{margin:0 0 8px;font:400 .88rem/1.65 var(--fb);color:#CBD5E1;max-width:82ch}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px}
.tile{padding:11px 13px;border-radius:10px;background:var(--sunk);border:1px solid var(--edge)}
.tile .k{display:block;font:400 .72rem var(--fb);color:var(--txt2)}
.tile .v{display:block;margin-top:3px;font:600 1.04rem var(--fm);color:var(--txt);overflow-wrap:anywhere}
.tile .v.txt{font-family:var(--fd);font-size:.98rem}
.tile .h{display:block;margin-top:2px;font:400 .7rem var(--fb);color:var(--txt3)}
.banner{padding:12px 14px;border-radius:10px;border:1px solid var(--edge2);background:rgba(148,163,184,.06);font:400 .86rem/1.55 var(--fb);color:#CBD5E1}
.banner b{color:var(--txt)}
.idx-row{display:grid;grid-template-columns:repeat(auto-fit,minmax(104px,1fr));gap:10px;margin-bottom:10px}
.idx{padding:9px 12px;border-radius:10px;background:var(--sunk);border:1px solid var(--edge)}
.idx .k{display:block;font:500 .76rem var(--fm);color:var(--txt2);white-space:nowrap}
.idx .v{display:block;font:600 1.15rem var(--fm);color:var(--txt)}
.idx.tier{border-color:rgba(var(--rgb),.45)}
.idx.tier .v{font:600 1rem var(--fd)}
.drivers{display:grid;gap:8px}
.driver{display:flex;gap:12px;align-items:flex-start;padding:10px 12px;border-radius:10px;background:var(--sunk);border:1px solid var(--edge)}
.driver .dot{margin-top:6px}
.driver.for .dot{background:var(--ok2)} .driver.mixed .dot{background:var(--warn)} .driver.against .dot{background:var(--bad)}
.driver .t{font:600 .86rem var(--fd);color:var(--txt)}
.driver .t small{font:500 .68rem var(--fb);color:var(--txt3);margin-left:8px}
.driver .x{font:400 .82rem/1.55 var(--fb);color:var(--txt2);margin-top:2px}
.callout{padding:13px 15px;border-radius:10px;background:var(--sunk);border:1px solid rgba(16,185,129,.38);margin-top:10px}
.callout.warn{border-color:rgba(251,113,133,.45);background:rgba(251,113,133,.05)}
.callout.caution{border-color:rgba(251,191,36,.45);background:rgba(251,191,36,.06);margin-top:10px}
.callout.caution .h{color:#FDE68A}
.callout .h{font:600 .9rem var(--fd);color:var(--txt);margin-bottom:4px}
.callout p{margin:0;font:400 .86rem/1.6 var(--fb);color:#CBD5E1}
.callout ul{margin:6px 0 0;padding-left:18px;font:400 .84rem/1.6 var(--fb);color:#E2E8F0}
.callout li{margin:2px 0}
.clear{display:flex;gap:10px;align-items:center;margin-top:10px;font:400 .82rem var(--fb);color:var(--txt2)}
.clear .dot{background:var(--ok2)}
.match{font:400 .82rem/1.55 var(--fb);color:var(--txt2);margin-top:6px}
.match b{color:var(--txt);font-weight:600}

/* ---------- batch KPIs ---------- */
.kpi-row{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:6px 0 14px}
.kpi{--a:56,189,248;padding:13px 15px;border-radius:12px;background:var(--surface);border:1px solid var(--edge);box-shadow:inset 0 2px 0 rgba(var(--a),.85)}
.kpi .k{font:500 .78rem var(--fb);color:var(--txt2)}
.kpi .v{font:600 1.55rem var(--fm);color:var(--txt);margin-top:2px}
.kpi .h{font:400 .72rem var(--fb);color:var(--txt3);margin-top:2px}
.kpi.galaxy{--a:14,165,233}.kpi.qso{--a:168,85,247}.kpi.star{--a:245,158,11}.kpi.ok{--a:16,185,129}.kpi.warn{--a:251,191,36}

/* ---------- benchmark ---------- */
.score-row{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:14px;margin:8px 0 4px}
.score{padding:16px 18px;border-radius:12px;background:var(--sunk);border:1px solid var(--edge)}
.score.win{border-color:rgba(16,185,129,.55);background:rgba(16,185,129,.06)}
.s-head{display:flex;justify-content:space-between;align-items:flex-start;gap:8px;margin-bottom:12px}
.s-model{font:600 1rem var(--fd);color:var(--txt)}
.s-fam{font:400 .78rem var(--fb);color:var(--txt2)}
.badge{font:600 .7rem var(--fb);color:#022C22;background:var(--ok2);border-radius:999px;padding:3px 10px}
.s-grid{display:grid;grid-template-columns:1fr 1fr;gap:10px 14px}
.s-grid .k{display:block;font:400 .72rem var(--fb);color:var(--txt3)}
.s-grid .v{display:block;font:600 1rem var(--fm);color:#E2E8F0}
.s-grid .v.hi{color:var(--txt)}
.s-foot{margin-top:12px;padding-top:10px;border-top:1px solid var(--edge);font:400 .76rem var(--fb);color:var(--txt2)}
.bigstat-row{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:10px;margin-bottom:12px}
.bigstat{padding:12px 14px;border-radius:10px;background:var(--sunk);border:1px solid var(--edge)}
.bigstat .n{display:block;font:600 1.4rem var(--fm);color:var(--txt)}
.bigstat .l{display:block;font:400 .76rem/1.4 var(--fb);color:var(--txt2);margin-top:2px}
.rowstats{display:grid;gap:8px;margin-top:6px}
.rowstat{display:grid;grid-template-columns:70px 1fr 62px;gap:10px;align-items:center;font:500 .8rem var(--fm);color:#CBD5E1}
.rowstat .bar{height:7px;border-radius:999px;background:rgba(148,163,184,.14);overflow:hidden}
.rowstat .bar i{display:block;height:100%;border-radius:999px}
.rowstat .p{text-align:right;color:var(--txt)}
.stack{display:flex;height:14px;border-radius:999px;overflow:hidden;margin:10px 0 6px}
.stack i{display:block;height:100%}
.stack-legend{display:flex;flex-wrap:wrap;gap:6px 16px;font:400 .78rem var(--fb);color:var(--txt2)}
.stack-legend b{font:600 .78rem var(--fm);color:var(--txt)}
.sw{display:inline-block;width:9px;height:9px;border-radius:3px;margin-right:6px}

/* ---------- guide ---------- */
.obj-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:14px}
.obj{--rgb:14,165,233;display:flex;flex-direction:column;padding:18px 20px;border-radius:12px;background:var(--sunk);
  border:1px solid var(--edge);box-shadow:inset 0 2px 0 rgba(var(--rgb),.85)}
.obj .ic{width:56px;height:56px;margin-bottom:8px}
.obj .t{font:700 1.2rem var(--fd);letter-spacing:.04em;color:var(--hi)}
.obj .s{font:400 .8rem var(--fb);color:var(--txt2);margin-bottom:8px}
.obj p{margin:0 0 10px;font:400 .86rem/1.6 var(--fb);color:#CBD5E1}
.facts{display:grid;gap:6px;margin-top:auto;padding-top:8px}
.fact{display:flex;justify-content:space-between;gap:10px;padding:6px 0;border-top:1px solid var(--edge);font:400 .8rem var(--fb);color:var(--txt2)}
.fact b{font:600 .8rem var(--fm);color:var(--txt);text-align:right}
.ruler{position:relative;height:96px;margin:6px 0 4px}
.ruler-bar{position:absolute;left:0;right:0;top:34px;height:14px;border-radius:999px;
  background:linear-gradient(90deg,#1B1038 0%,#2D1B69 8%,#6D28D9 14%,#2563EB 21.5%,#06B6D4 26%,#22C55E 33%,#EAB308 39%,#F97316 43%,#EF4444 48%,#B91C1C 62%,#5B1212 80%,#2A0A0A 100%)}
.pass{position:absolute;top:22px;height:38px;border-radius:8px;border:1.5px solid rgba(248,250,252,.85);background:rgba(248,250,252,.08);
  display:grid;place-items:center;font:600 .92rem var(--fm);color:#F8FAFC}
.ticks{position:absolute;left:0;right:0;top:68px;height:22px;font:400 .72rem var(--fm);color:var(--txt3)}
.ticks span{position:absolute;transform:translateX(-50%)}
.band-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin-top:10px}
.band{padding:12px 14px;border-radius:10px;background:var(--sunk);border:1px solid var(--edge)}
.band .b{font:700 1.4rem var(--fm);color:var(--txt)}
.band .w{font:500 .78rem var(--fm);color:#7DD3FC}
.band .d{margin-top:6px;font:400 .78rem/1.5 var(--fb);color:var(--txt2)}
.imb{display:flex;height:42px;border-radius:10px;overflow:hidden;margin:8px 0}
.imb i{display:grid;place-items:center;font:600 .86rem var(--fm);color:#0B1220;font-style:normal}
.flow{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:18px;margin-top:8px}
.step{position:relative;padding:14px;border-radius:10px;background:var(--sunk);border:1px solid var(--edge)}
.step .n{display:inline-grid;place-items:center;width:24px;height:24px;border-radius:50%;font:600 .74rem var(--fm);color:#E0F2FE;
  background:rgba(56,189,248,.12);border:1px solid rgba(56,189,248,.45);margin-bottom:8px}
.step .h{font:600 .9rem var(--fd);color:var(--txt);margin-bottom:4px}
.step .p{font:400 .8rem/1.5 var(--fb);color:var(--txt2)}
.step code,.fine code,.prose code{font:500 .76rem var(--fm);color:#7DD3FC;background:none;padding:0}
.assump{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:10px;margin-top:6px}
.assump .step .p b{color:var(--txt);font-weight:600}

/* ---------- motion / responsive ---------- */
@media (prefers-reduced-motion:reduce){*,*::before,*::after{animation:none !important;transition:none !important}}
@media (max-width:900px){
  .block-container,[data-testid="stMainBlockContainer"]{padding:.9rem 1rem 3rem !important}
  .hero{padding:18px 16px}
  .v-top{flex-wrap:wrap}.v-ring{margin-left:auto}
  .hero-title .alt{display:block;margin:4px 0 0}
}
"""


def inject_custom_css() -> None:
    st.markdown(f"<style>{CUSTOM_CSS}</style>", unsafe_allow_html=True)


# =============================================================================
#  SESSION STATE  (presets reliably drive every input widget)
# =============================================================================
def apply_preset(name: str) -> None:
    """Button callback: runs before the rerun, so every widget picks up the new values."""
    values = PRESETS[name]
    for feat in RAW_FEATURES:
        st.session_state[f"in_{feat}"] = values[feat]
    st.session_state["in_redshift_sl"] = values["redshift"]
    st.session_state["active_preset"] = name


def reset_inputs() -> None:
    apply_preset("GALAXY")
    st.session_state["active_preset"] = "DEFAULT"


def _touch_inputs() -> None:
    st.session_state["active_preset"] = None


def _sync_redshift(source: str) -> None:
    value = float(st.session_state[source])
    st.session_state["in_redshift"] = value
    st.session_state["in_redshift_sl"] = value
    st.session_state["active_preset"] = None


def init_state() -> None:
    if "state_ready" not in st.session_state:
        reset_inputs()
        st.session_state["state_ready"] = True
        st.session_state["use_sample"] = False
        st.session_state["cmp_templates"] = False


def _use_sample() -> None:
    st.session_state["use_sample"] = True


# =============================================================================
#  HERO + SIDEBAR + DIAGNOSTICS
# =============================================================================
def render_hero(art, err) -> None:
    cv_text = f"{WINNER['cv'] * 100:.2f}% \u00b1 {WINNER['cv_std'] * 100:.2f}%"
    if art is not None:
        trees = f"{art.n_trees} trees {DOT} " if art.n_trees else ""
        chip = f'<span class="pill ok mono">Model ready {DOT} {trees}{len(art.features)} features</span>'
    else:
        chip = '<span class="pill warn">Model files needed</span>'
    html_block(f"""
    <div class="hero">
      <div class="hero-top">
        <div class="hero-emblem">{emblem_svg()}</div>
        <div class="hero-text">
          <div class="hero-title">Stellar Intelligence <span class="alt">// SDSS Spectral Classifier</span></div>
          <p class="hero-sub">A machine-learning pipeline over 100,000 Sloan Digital Sky Survey observations. Five-band
          photometry and spectroscopic redshift go in; a tuned Random Forest tells stars, galaxies and quasars apart.</p>
        </div>
        <div class="hero-chip">{chip}</div>
      </div>
      <div class="hero-stats">
        <div class="hero-stat" title="99,999 objects remain after removing the -9999 sensor-fault row"><span class="k">Dataset</span><span class="v">100,000 objects</span></div>
        <div class="hero-stat"><span class="k">Winning model</span><span class="v">Tuned Random Forest</span></div>
        <div class="hero-stat"><span class="k">Test macro F1</span><span class="v">{WINNER['test'] * 100:.2f}%</span></div>
        <div class="hero-stat"><span class="k">5-fold CV</span><span class="v">{cv_text}</span></div>
      </div>
    </div>""")


def render_sidebar(art, err) -> None:
    with st.sidebar:
        html_block(f"""
        <div class="side-brand">{emblem_svg()}
          <div><div class="name">Stellar Intelligence</div><div class="tag">SDSS spectral classifier</div></div>
        </div>""")

        rows = []
        for name, desc in ARTIFACT_FILES.items():
            if err is not None and name in err.missing:
                state, note = "bad", "Not found"
            elif err is not None and name in err.broken:
                state, note = "warn", "Could not be loaded"
            else:
                state, note = "ok", desc
            rows.append(f'<div class="side-row"><span class="dot {state}"></span>'
                        f'<div><div class="f">{name}</div><div class="d">{esc(note)}</div></div></div>')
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
                f'<div class="side-kv"><span>{k}</span><span class="v">{esc(str(v))}</span></div>' for k, v in kv) + "</div>")

            st.markdown('<div class="side-h">Feature order fed to the scaler</div>', unsafe_allow_html=True)
            html_block('<div class="feat-grid">' + "".join(
                f'<span class="feat{" idx" if s.kind == "index" else ""}">{i + 1} {esc(s.name)}</span>'
                for i, s in enumerate(art.specs)) + "</div>")
            meta_txt = ", ".join(art.active_meta) if art.active_meta else "none"
            idx_txt = ", ".join(art.index_names) if art.index_names else "none"
            html_block(f'<div style="margin-top:10px"><div class="side-kv"><span>Survey metadata</span><span class="v">{esc(meta_txt)}</span></div>'
                       f'<div class="side-kv"><span>Colour indices</span><span class="v">{esc(idx_txt)}</span></div></div>')
            if art.notes:
                html_block('<div class="side-warn"><b>Check the saved model</b><br>' + "<br>".join(esc(n) for n in art.notes) + "</div>")
        else:
            html_block('<div class="side-note">Model files are not available yet. The benchmark and guide tabs '
                       'still work; the classifier tabs need the four .joblib files.</div>')

        if not st.get_option("theme.primaryColor"):
            html_block('<div class="side-warn"><b>Theme not loaded</b><br>Copy .streamlit/config.toml to the folder you '
                       'launch Streamlit from so sliders and focus rings use the observatory accent.</div>')

        html_block('<div class="side-note">Magnitudes run backwards: a smaller number is a brighter object. '
                   'Every value you change updates the verdict immediately.</div>')
        html_block(f'<div class="credit" style="margin-top:18px;padding-top:12px;border-top:1px solid rgba(148,163,184,.16)">{esc(CREDIT)}</div>')


def render_diagnostic(err: ArtifactError) -> None:
    """Styled replacement for a raw traceback when artifacts are missing or unreadable."""
    items = []
    for name, desc in ARTIFACT_FILES.items():
        if name in err.missing:
            items.append(f'<div class="diag-item"><span class="dot bad"></span><div><div class="f">{name}</div>'
                         f'<div class="d">Missing. Expected: {esc(desc)}.</div></div></div>')
        elif name in err.broken:
            items.append(f'<div class="diag-item"><span class="dot warn"></span><div><div class="f">{name}</div>'
                         f'<div class="d">{esc(err.broken[name])}</div></div></div>')
        else:
            items.append(f'<div class="diag-item"><span class="dot ok"></span><div><div class="f">{name}</div>'
                         f'<div class="d">Found and readable.</div></div></div>')
    for name, message in err.broken.items():
        if name not in ARTIFACT_FILES:
            items.append(f'<div class="diag-item"><span class="dot warn"></span><div><div class="f">{esc(name)}</div>'
                         f'<div class="d">{esc(message)}</div></div></div>')
    searched = "".join(f"<span>{esc(str(p))}</span>" for p in err.searched)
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
    html_block(f'<div class="{css}"><div class="diag-h">{esc(title)}</div><p class="diag-p">{esc(message)}</p>{extra}</div>')


# =============================================================================
#  TAB 1 - LIVE CELESTIAL CLASSIFIER
# =============================================================================
META_FIELDS = {
    "alpha": ("alpha \u00b7 right ascension (deg)", dict(min_value=0.0, max_value=360.0, step=0.01, format="%.4f")),
    "delta": ("delta \u00b7 declination (deg)", dict(min_value=-90.0, max_value=90.0, step=0.01, format="%.4f")),
    "plate": ("plate \u00b7 spectroscopic plate", dict(min_value=0, max_value=20000, step=1)),
    "MJD": ("MJD \u00b7 observation date", dict(min_value=40000, max_value=70000, step=1)),
}


def regime_strip_html(z: float) -> str:
    return f"""
    <div class="regime">
      <div class="regime-bar"><span class="seg s1"></span><span class="seg s2"></span><span class="seg s3"></span>
        <span class="mark" style="left:{regime_position(z):.2f}%"></span></div>
      <div class="regime-legend"><span class="l1">Galactic<br>z &lt; 0.005</span>
        <span class="l2">Galaxy-dominated<br>0.005 to 0.8</span><span class="l3">Quasar-dominated<br>z &gt; 0.8</span></div>
    </div>"""


def issues_html(issues: list) -> str:
    if not issues:
        return '<div class="valid"><span class="dot ok"></span>All magnitudes look physically plausible.</div>'
    items = "".join(f'<div class="issue {lvl}"><span class="dot"></span><div>{esc(msg)}</div></div>' for lvl, msg in issues)
    return f'<div class="issues">{items}</div>'


def meta_inputs(names: list, vals: dict, active: bool) -> None:
    for start in range(0, len(names), 2):
        cols = st.columns(2, gap="small")
        for name, col in zip(names[start:start + 2], cols):
            label, kw = META_FIELDS[name]
            with col:
                vals[name] = st.number_input(
                    label, key=f"in_{name}", on_change=_touch_inputs,
                    help="Used by the saved model." if active else "Not used by the saved model; shown for context only.", **kw)


def verdict_html(pred: str, probs: dict, votes) -> str:
    ci = CLASS_INFO[pred]
    conf = probs[pred]
    ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    runner, p_b = ranked[1]
    line = (f"The model assigns <b>{pred}</b> with {conf * 100:.1f}% confidence. "
            f"The runner-up is <b>{runner}</b> at {p_b * 100:.1f}%.")
    return f"""
    <div class="verdict" style="--c1:{ci['c1']};--hi:{ci['hi']};--rgb:{ci['rgb']}">
      <div class="v-top">
        <div class="v-icon">{class_icon(pred)}</div>
        <div class="v-main">
          <div class="v-kicker">Classification verdict</div>
          <div class="v-class">{pred}</div>
          <div class="v-desc">{ci['title']}: {ci['tag']}</div>
        </div>
        <div class="v-ring">{ring_svg(conf * 100, ci['c1'])}</div>
      </div>
      <div class="v-line">{line}</div>
    </div>"""


def identity_html(pred: str, dossier: dict) -> str:
    ci = CLASS_INFO[pred]
    paras = "".join(f'<p class="prose">{esc(p)}</p>' for p in dossier["identity"])
    return (f'<div class="dsec first" style="--c1:{ci["c1"]};--hi:{ci["hi"]}">'
            f'<div class="dsec-h">Physical identity and estimated sub-type</div>'
            f'<div class="subtype"><span class="dot"></span>{esc(dossier["subtype"])}</div>{paras}'
            f'<div class="fine" style="margin-top:2px">Sky position: {esc(dossier["coords"])}</div></div>')


def cosmic_html(z: float) -> str:
    def tile(k, v, h="", txt=False):
        sub = f'<span class="h">{h}</span>' if h else ""
        return f'<div class="tile"><span class="k">{k}</span><span class="v{" txt" if txt else ""}">{v}</span>{sub}</div>'

    tiles = [tile("Redshift (z)", f"{z:.4f}", "spectroscopic"), tile("Cosmic regime", regime_name(z), "", True)]
    extra = ""
    if z >= 0.005:
        c = cosmic_readout(round(z, 5))
        age = c["age_emit"]
        tiles += [
            tile("Lookback time", fmt_time(c["lookback"]), "how long the light travelled"),
            tile("Comoving distance", fmt_dist(c["comoving"]), "distance today"),
            tile("Universe age at emission", fmt_time(age), f"{age / UNIVERSE_AGE_GYR * 100:.0f}% of today's {UNIVERSE_AGE_GYR} Gyr"),
        ]
    else:
        tiles += [tile("Radial velocity", f"{fmt_signed(radial_velocity(z), 0)} km/s", "line-of-sight motion"),
                  tile("Distance scale", "Milky Way", "", True)]
        extra = ('<div class="banner" style="margin-top:10px"><b>Inside the Milky Way</b> \u2014 shift reflects local radial motion, '
                 'not cosmic expansion.</div>')
    return (f'<div class="dsec"><div class="dsec-h">Cosmological distance and time telemetry</div>'
            f'<div class="tiles">{"".join(tiles)}</div>{extra}'
            f'<div class="fine">Flat \u039bCDM with H0 = {H0:.0f} km/s/Mpc and \u03a9m = {OMEGA_M}; the Universe is taken to be {UNIVERSE_AGE_GYR} Gyr old.</div></div>')


def photometry_html(pred: str, vals: dict, dossier: dict) -> str:
    ci = CLASS_INFO[pred]
    cells = "".join(
        f'<div class="idx"><span class="k">{a}{NB_MINUS}{b}</span><span class="v">{fmt_signed(vals[a] - vals[b])}</span></div>'
        for a, b in COLOR_PAIRS)
    cells += (f'<div class="idx tier" style="--rgb:{ci["rgb"]}"><span class="k">r = {float(vals["r"]):.2f}</span>'
              f'<span class="v">{esc(dossier["tier"])}</span></div>')
    paras = "".join(f'<p class="prose">{esc(p)}</p>' for p in dossier["reading"])
    return (f'<div class="dsec"><div class="dsec-h">Photometric colour-index diagnosis and brightness tier</div>'
            f'<div class="idx-row">{cells}</div>{paras}</div>')


def drivers_html(dossier: dict) -> str:
    label = {"for": "supports", "mixed": "mixed", "against": "cuts against"}
    items = "".join(
        f'<div class="driver {d["kind"]}"><span class="dot"></span><div><div class="t">{esc(d["title"])}'
        f'<small>{label[d["kind"]]}</small></div><div class="x">{esc(d["text"])}</div></div></div>'
        for d in dossier["drivers"])
    if dossier["alerts"]:
        lis = "".join(f"<li>{esc(a)}</li>" for a in dossier["alerts"])
        alert = (f'<div class="callout caution"><div class="h">Ambiguity alert: treat this verdict as provisional</div>'
                 f'<ul>{lis}</ul></div>')
    else:
        alert = '<div class="clear"><span class="dot"></span>No ambiguity flags: confidence, margin and redshift regime all agree.</div>'
    note = f'<div class="fine">{esc(dossier["model_note"])}</div>' if dossier["model_note"] else ""
    return (f'<div class="dsec"><div class="dsec-h">Decision drivers and ambiguity check</div>'
            f'<div class="drivers">{items}</div>{alert}{note}</div>')


def render_classifier_tab(art, err) -> None:
    if art is None:
        render_diagnostic(err)
        return

    # ------------------------------------------------------------------ preset bar
    active = st.session_state.get("active_preset")
    if active in PRESETS:
        ci = CLASS_INFO.get(active)
        dot = f'<span class="dot" style="background:{ci["c1"]}"></span>' if ci else '<span class="dot"></span>'
        label = dict((p, l) for _, l, p in PRESET_BUTTONS)[active]
        status = f"{dot}{esc(label)} loaded"
        # fill the active preset button so the current object is obvious
        suffix = dict((p, s) for s, _, p in PRESET_BUTTONS)[active]
        rgb = ci["rgb"] if ci else "203,213,225"
        st.markdown(f"<style>.st-key-preset_{suffix} button{{background:rgba({rgb},.16) !important}}</style>",
                    unsafe_allow_html=True)
    elif active == "DEFAULT":
        status = '<span class="dot"></span>Default object'
    else:
        status = '<span class="dot"></span>Custom telemetry'
    with card("presets"):
        section_header("Quick presets", "One click fills every input with a typical SDSS object, then the verdict updates live.",
                       tag=status)
        btn = stretch_kwargs(st.button)
        columns = st.columns([1, 1, 1.3, 1.4, 0.8], gap="small")
        for col, (suffix, label, preset) in zip(columns[:4], PRESET_BUTTONS):
            with col:
                st.button(label, key=f"preset_{suffix}", on_click=apply_preset, args=(preset,), **btn)
        with columns[4]:
            st.button("Reset", key="preset_reset", on_click=reset_inputs, **btn)

    left, right = st.columns([5, 6], gap="medium")

    # ------------------------------------------------------------------ inputs
    vals = {}
    with left:
        with card("redshift"):
            section_header("Spectroscopic redshift (z)", "Stretch of the spectrum; the strongest single clue.",
                           tag=f"z = {float(st.session_state['in_redshift']):.4f}", tag_kind="mono")
            html_block(regime_strip_html(float(st.session_state["in_redshift"])))
            c_slider, c_num = st.columns([3, 2], gap="small")
            with c_slider:
                st.slider("Redshift (z)", min_value=-0.01, max_value=7.2, step=0.0001, format="%.4f",
                          key="in_redshift_sl", on_change=_sync_redshift, args=("in_redshift_sl",),
                          label_visibility="collapsed")
            with c_num:
                vals["redshift"] = st.number_input(
                    "Redshift value", min_value=-0.01, max_value=7.2, step=0.0001, format="%.4f",
                    key="in_redshift", on_change=_sync_redshift, args=("in_redshift",),
                    label_visibility="collapsed",
                    help="Spectroscopic redshift z. The single most important feature (55.6% importance in the benchmark run).")

        with card("bands"):
            section_header("Photometric bands (u, g, r, i, z)",
                           "SDSS magnitudes. A smaller magnitude means a brighter object.")
            for start in range(0, len(BANDS), 2):
                cols = st.columns(2, gap="small")
                for (band, nm, region), col in zip(BANDS[start:start + 2], cols):
                    with col:
                        vals[band] = st.number_input(
                            f"{band} \u00b7 {nm} nm", min_value=-10000.0, max_value=100.0, step=0.01, format="%.3f",
                            key=f"in_{band}", on_change=_touch_inputs,
                            help=f"{band}-band magnitude, {region}. A smaller magnitude means a brighter object.")
                if len(BANDS[start:start + 2]) == 1:
                    with cols[1]:
                        html_block('<div class="fine" style="margin-top:26px">Smaller magnitude = brighter object.</div>')
            issues = validate_inputs(vals)
            html_block(issues_html(issues))

        if art.active_meta:
            with card("meta"):
                section_header("Survey coordinates and metadata", "Active: the saved model reads these columns.",
                               tag="used by the model", tag_kind="ok")
                meta_inputs(art.active_meta, vals, True)
        if art.inactive_meta:
            with card("meta-optional"):
                if not art.active_meta:
                    section_header("Survey coordinates and metadata", "The saved model does not read these columns.",
                                   tag="optional", tag_kind="")
                with st.expander("Optional survey context" + ("" if art.active_meta else " (not used by the saved model)"),
                                 expanded=False):
                    meta_inputs(art.inactive_meta, vals, False)

    # ------------------------------------------------------------------ outputs
    with right:
        if any(level == "error" for level, _ in issues):
            with card("withheld"):
                render_error_card("Classification withheld",
                                  "A magnitude holds the SDSS sensor-fault value (-9999). The model was trained without such rows, "
                                  "so any verdict would be meaningless. Replace it with a real measurement to continue.")
            return
        try:
            labels, proba = predict_frame(pd.DataFrame([vals]), art)
        except Exception as exc:  # noqa: BLE001
            render_error_card("The model could not score this object",
                              f"{type(exc).__name__}: {exc}. Check that the scaler and model were exported from the same "
                              f"training run and that the scikit-learn versions match.")
            return
        pred = str(labels[0])
        probs = dict(zip(CLASS_ORDER, (float(p) for p in proba[0])))
        votes = tree_votes(vals, art)
        dossier = build_dossier(pred, vals, probs, votes, art)
        z = float(vals["redshift"])

        with card("verdict"):
            html_block(verdict_html(pred, probs, votes))
            section_header("Class probability distribution",
                           f"Average class probability across the {art.n_trees or 100} Random Forest trees.")
            show_plot(fig_probabilities(probs, pred))
            if votes:
                tally = f" {DOT} ".join(f"{c} {votes[c]}" for c in CLASS_ORDER)
                html_block(f'<div class="v-votes">Hard votes of the {sum(votes.values())} trees: {tally}</div>')

        with card("dossier"):
            section_header("What is this object?",
                           "A plain-English reading of your measurements and the model's verdict. It updates live.")
            html_block(identity_html(pred, dossier))
            html_block(cosmic_html(z))
            html_block(photometry_html(pred, vals, dossier))
            html_block(drivers_html(dossier))

        with card("spectrum"):
            section_header("Photometric spectral profile (u to z)",
                           "Observed magnitudes across wavelength; brighter is up.")
            compare = toggle_widget("Compare against typical SDSS class profiles", key="cmp_templates")
            show_plot(fig_spectrum(vals, pred, bool(compare)))
            if compare:
                best, rms = dossier["ranking"][0]
                others = f" {DOT} ".join(f"{CLASS_INFO[c]['title']} {v:.2f}" for c, v in dossier["ranking"])
                html_block(
                    f'<div class="match">Closest typical profile: <b>{CLASS_INFO[best]["title"]}</b> '
                    f'(RMS offset {rms:.2f} mag). All three: {others} mag.</div>'
                    '<div class="fine">Dashed curves are illustrative median SDSS colours placed on your r-band magnitude. '
                    'Galaxy and quasar colours drift with redshift, so use the match as a visual guide, not a measurement.</div>')


# =============================================================================
#  TAB 2 - BATCH SKY SURVEY
# =============================================================================
def kpi_html(label: str, value: str, accent: str = "", hint: str = "") -> str:
    extra = f'<div class="h">{hint}</div>' if hint else ""
    return f'<div class="kpi {accent}"><div class="k">{label}</div><div class="v">{value}</div>{extra}</div>'


def _tint(rgb: str, strength: float = 0.26, base=(11, 18, 32)) -> str:
    mixed = [round(int(c) * strength + b * (1 - strength)) for c, b in zip(rgb.split(","), base)]
    return "#{:02X}{:02X}{:02X}".format(*mixed)


def style_results(df: pd.DataFrame):
    formats = {"confidence": "{:.1%}", "redshift": "{:.4f}", "alpha": "{:.4f}", "delta": "{:.4f}"}
    formats.update({b: "{:.3f}" for b in BAND_NAMES})
    formats.update({f"P_{c}": "{:.1%}" for c in CLASS_ORDER})
    styler = df.style.format({k: v for k, v in formats.items() if k in df.columns})
    styler = styler.set_properties(**{"background-color": "#0B1220", "color": "#E2E8F0"})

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

    needed = art.needed_raw
    with card("batch-input"):
        section_header("Batch sky survey",
                       "Classify a whole catalogue at once. Upload a CSV with the columns this model needs, or try the built-in sample.")
        c_up, c_side = st.columns([3, 2], gap="medium")
        with c_up:
            uploaded = st.file_uploader(
                "Drag and drop a CSV file here", type=["csv"], key="batch_csv",
                help="Columns: " + ", ".join(needed) + ". Header names are matched without regard to case; "
                     "ra, dec and mjd are accepted for alpha, delta and MJD.")
        with c_side:
            html_block('<div class="fine" style="margin:0 0 6px">Required columns for the saved model</div><div class="chipset" style="margin:0 0 8px">'
                       + "".join(f"<span>{f}</span>" for f in needed) + "</div>")
            if art.index_names:
                html_block('<div class="fine" style="margin:0 0 10px">Computed automatically from u, g, r, i, z: '
                           + esc(", ".join(art.index_names)) + ".</div>")
            st.download_button("Download Sample Template CSV", data=sample_template_csv(tuple(needed)),
                               file_name="sdss_sample_template.csv", mime="text/csv", key="dl_template",
                               **stretch_kwargs(st.download_button))
            st.button("Classify the sample template now", key="run_sample", on_click=_use_sample, **stretch_kwargs(st.button))
            html_block('<div class="fine">The template holds 60 illustrative rows around the three demo presets. '
                       'They are synthetic, not real SDSS objects.</div>')

    if uploaded is not None:
        payload, source = uploaded.getvalue(), uploaded.name
    elif st.session_state.get("use_sample"):
        payload, source = sample_template_csv(tuple(needed)), "built-in sample template"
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
            details = "".join(f"<span>missing: {esc(m)}</span>" for m in exc.missing)
            found = ", ".join(str(c) for c in exc.found[:14]) or "none"
            render_error_card("This file is missing required columns",
                              f"The saved model needs {', '.join(needed)}. Columns found: {found}.", details)
        else:
            render_error_card("This file could not be scored", str(exc))
        return
    except Exception as exc:  # noqa: BLE001
        render_error_card("The batch could not be scored", f"{type(exc).__name__}: {exc}")
        return

    res = batch["results"]
    counts = res["predicted_class"].value_counts().to_dict()
    total = len(res)
    low = int((res["confidence"] < 0.75).sum())
    html_block(f'<div style="margin:6px 0 10px"><span class="status-chip">Results for <b>{esc(source)}</b></span></div>')
    if batch["n_invalid"]:
        html_block(f'<div class="notice">{batch["n_invalid"]:,} of {batch["n_input"]:,} rows were skipped because a feature '
                   f'was empty or not numeric, or a magnitude held the -9999 sensor-fault value.</div>')

    html_block('<div class="kpi-row">'
               + kpi_html("Total objects", f"{total:,}", "")
               + kpi_html("Galaxies", f"{counts.get('GALAXY', 0):,}", "galaxy", f"{counts.get('GALAXY', 0) / total:.1%} of the batch")
               + kpi_html("Quasars", f"{counts.get('QSO', 0):,}", "qso", f"{counts.get('QSO', 0) / total:.1%} of the batch")
               + kpi_html("Stars", f"{counts.get('STAR', 0):,}", "star", f"{counts.get('STAR', 0) / total:.1%} of the batch")
               + kpi_html("Mean confidence", f"{res['confidence'].mean():.1%}", "ok", f"lowest {res['confidence'].min():.1%}")
               + kpi_html("Low confidence", f"{low:,}", "warn", f"{low / total:.1%} below 75%")
               + "</div>")

    col_a, col_b = st.columns([4, 6], gap="medium")
    with col_a:
        with card("donut"):
            section_header("Predicted classes", "Share of the batch assigned to each class.")
            show_plot(fig_donut(counts))
    with col_b:
        with card("scatter"):
            section_header("Redshift against r-band magnitude",
                           "Each point is one object, coloured by predicted class. Zoom with the mouse wheel or a drag.")
            scatter = fig_scatter(res)
            if scatter is not None:
                show_plot(scatter)
                if total > 15000:
                    html_block('<div class="fine">Showing a random 15,000-object sample for speed. Counts and the CSV use all rows.</div>')

    with card("table"):
        section_header("Per-object predictions",
                       "The model inputs, the predicted class, its confidence and all three probabilities.")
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
      <div class="bigstat"><span class="n">{ACCURACY_TEXT}</span><span class="l">overall accuracy</span></div>
      <div class="bigstat"><span class="n">{MINUS}{cut}%</span><span class="l">QSO called GALAXY, against logistic regression ({LR_QSO_AS_GALAXY} to {cm[1, 0]})</span></div>
    </div>
    <div class="sec-sub" style="margin-top:4px">Recall: how many true objects of each class were found</div>
    <div class="rowstats">{bars(recall)}</div>
    <div class="sec-sub" style="margin-top:14px">Precision: how often a predicted class was right</div>
    <div class="rowstats">{bars(precision)}</div>
    <div class="callout"><div class="h">Where the remaining errors are</div>
      <p>Almost all mistakes are quasars called galaxies ({cm[1, 0]} objects) or galaxies called quasars ({cm[0, 1]}). Stars are
      almost never confused with anything else, because their redshift is close to zero.</p></div>"""


def render_benchmark_tab(art=None) -> None:
    if art is not None and not art.benchmark_layout:
        listed = ", ".join(art.features)
        with card("bench-note"):
            html_block(f'<div class="notice">The figures on this tab are the verified results of the notebook run on the ten raw '
                       f'features (u, g, r, i, z, redshift, plate, MJD, alpha, delta). The loaded model lists: {esc(listed)}. '
                       f'Re-run the benchmark if the feature set changed.</div>')

    with card("bench-compare"):
        section_header("3-model performance comparison",
                       "Macro F1 for three algorithm families. Error bars on the CV bars show one standard deviation across five folds.")
        show_plot(fig_benchmark())
        html_block(scorecards_html())
        html_block('<div class="fine">Train and test scores use the stratified 80/20 split (79,999 training and 20,000 test objects). '
                   'Cross-validation runs on the training set with the macro F1 score.</div>')

    with card("pruning"):
        section_header("Pre-pruning reduced overfitting",
                       "Limiting tree depth and leaf size trades a little training fit for a much smaller train-to-test gap.")
        show_plot(fig_pruning())
        html_block("""
        <div class="bigstat-row">
          <div class="bigstat"><span class="n">1.0000 to 0.9836</span><span class="l">training macro F1, default against max_depth=20, min_samples_leaf=5</span></div>
          <div class="bigstat"><span class="n">0.9763 held</span><span class="l">test macro F1 is unchanged by the pruning</span></div>
          <div class="bigstat"><span class="n">2.37% to 0.73%</span><span class="l">generalisation gap, a 69% reduction</span></div>
        </div>""")

    c_cm, c_side = st.columns([5, 5], gap="medium")
    with c_cm:
        with card("confusion"):
            section_header("Confusion matrix: tuned Random Forest",
                           "20,000 held-out objects. Rows are the true class, columns the prediction; cell shade shows the share of each true class.")
            show_plot(fig_confusion())
    with c_side:
        with card("confusion-side"):
            section_header("What the matrix says")
            html_block(confusion_side_html())

    c_fi, c_txt = st.columns([6, 4], gap="medium")
    imp_total = sum(FEATURE_IMPORTANCE.values())
    by_group = {g: sum(v for f, v in FEATURE_IMPORTANCE.items() if FEATURE_GROUP[f] == g) for g in GROUP_COLOR}
    with c_fi:
        with card("importance"):
            section_header("Feature importance: tuned Random Forest",
                           "Impurity-based importance of all ten inputs, coloured by what kind of measurement they are.")
            show_plot(fig_importance())
    with c_txt:
        with card("importance-text"):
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
            <div class="callout warn"><div class="h">Colour indices carry the other {by_group['Colour indices'] * 100:.1f}%</div>
              <p>The four colour indices (g{MINUS}r 11.6%, r{MINUS}i 11.0%, u{MINUS}g 5.6%, i{MINUS}z 4.5%) add up to
              {by_group['Colour indices'] * 100:.1f}%, nearly three times the {by_group['Photometric bands'] * 100:.1f}% of the five raw
              bands. A magnitude mixes brightness with distance, while a difference between two bands isolates the slope of the
              spectrum, so the indices are the more useful form of the same five measurements. That is also the catch: the ten bars
              are not independent evidence. And because redshift alone carries {FEATURE_IMPORTANCE['redshift'] * 100:.1f}%, this model
              leans on a spectroscopic measurement, so the score would not hold for objects with photometry only.</p></div>""")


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
         [("Typical redshift", "mostly below 1"), ("Light source", "Combined starlight"), ("Share of dataset", f"{CLASS_SHARE['GALAXY'] * 100:.1f}%")]),
        ("QSO", "Quasars are the blazing cores of distant galaxies, where a supermassive black hole swallows gas. They look like "
                "stars in images but sit at cosmological distances, and their ultraviolet-rich continuum comes from an accretion disk.",
         [("Typical redshift", "high; farthest beyond 5"), ("Light source", "Accretion disk"), ("Share of dataset", f"{CLASS_SHARE['QSO'] * 100:.1f}%")]),
    ]
    out = []
    for cls, text, facts in cards:
        ci = CLASS_INFO[cls]
        fact_html = "".join(f'<div class="fact"><span>{k}</span><b>{v}</b></div>' for k, v in facts)
        out.append(f'<div class="obj" style="--rgb:{ci["rgb"]};--hi:{ci["hi"]}"><div class="ic">{class_icon(cls)}</div>'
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


def flow_html(items) -> str:
    cells = "".join(f'<div class="step"><span class="n">{i + 1}</span><div class="h">{h}</div><div class="p">{p}</div></div>'
                    for i, (h, p) in enumerate(items))
    return f'<div class="flow">{cells}</div>'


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
        ("Build the features", "Core inputs, plus any survey metadata and colour indices that <code>feature_names</code> lists."),
        ("Order the columns", "Values are arranged exactly as listed in <code>feature_names</code>."),
        ("Scale", "<code>scaler.transform</code> applies the fitted scaling."),
        ("Predict", "<code>rf_model.predict</code> and <code>predict_proba</code> run on the scaled row."),
        ("Decode", "<code>label_encoder</code> turns the class index back into GALAXY, QSO or STAR."),
    ]
    return (f'<div class="sec-sub" style="margin-bottom:4px">Training pipeline</div>{flow_html(steps)}'
            f'<div class="sec-sub" style="margin:18px 0 4px">What happens when you press a preset or upload a file</div>{flow_html(live)}')


def methodology_html() -> str:
    items = [
        ("Cosmology", f"Flat \u039bCDM with H0 = {H0:.0f} km/s/Mpc and \u03a9m = {OMEGA_M}. Lookback time and comoving distance are "
                      f"integrated from the redshift. The Universe is taken as {UNIVERSE_AGE_GYR} Gyr old, so age at emission is "
                      f"{UNIVERSE_AGE_GYR} Gyr minus the lookback time."),
        ("Sub-types", f"Star temperature comes from g{NB_MINUS}r. Galaxy type uses u{NB_MINUS}r (red sequence above 2.22) with g{NB_MINUS}r. "
                      f"A quasar's ultraviolet excess is u{NB_MINUS}g below 0.6. Colours are observed-frame, with no k-correction or dust correction."),
        ("Typical class profiles", "The dashed curves on the spectral chart are illustrative median SDSS colours placed on the object's "
                                   "r-band magnitude. They are a visual guide, not a fit."),
        ("Ambiguity alert", "It appears when confidence is under 75%, the top-two margin is under 25 points, or the redshift sits in an "
                            "overlap zone: 0.3 to 1.0 for galaxy against quasar, 0.002 to 0.02 for star against nearby galaxy."),
    ]
    cells = "".join(f'<div class="step"><div class="h">{h}</div><div class="p">{p}</div></div>' for h, p in items)
    return f'<div class="assump">{cells}</div>'


def render_guide_tab() -> None:
    with card("guide-objects"):
        section_header("The three celestial classes", "What each class physically is, and how it shows up in the data.")
        html_block(objects_html())
    with card("guide-filters"):
        section_header("The five SDSS photometric filters",
                       "Each object is imaged through five filters. Differences between neighbouring magnitudes are colour indices, such as u minus g.")
        html_block(filters_html())
    with card("guide-f1"):
        section_header("Why macro F1 instead of accuracy", "The classes are imbalanced, so the metric has to be fair to the rare ones.")
        html_block(imbalance_html())
    with card("guide-pipeline"):
        section_header("End-to-end machine-learning pipeline", "From the raw survey table to the verdict on the first tab.")
        html_block(pipeline_html())
    with card("guide-method"):
        section_header("How the object dossier is computed", "The assumptions behind the plain-English reading on the first tab.")
        html_block(methodology_html())


# =============================================================================
#  ENTRY POINT
# =============================================================================
def render_footer() -> None:
    html_block(f'<div class="app-footer">{esc(CREDIT)}</div>')


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon="\U0001F52D", layout="wide", initial_sidebar_state="collapsed")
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
    render_hero(art, err)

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
        render_benchmark_tab(art)
    with tab_guide:
        render_guide_tab()
    render_footer()


if __name__ == "__main__":
    main()