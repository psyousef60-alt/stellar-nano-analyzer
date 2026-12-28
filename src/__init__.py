"""Reusable pieces of the SDSS stellar classification pipeline.

Only preprocessing lives here for now: cleaning, colour indices, and the
stratified split. The app and the training script both import it.
"""

from .preprocessing import FEATURES, clean_and_engineer_features, load_raw, prepare_data_splits

__all__ = ["FEATURES", "load_raw", "clean_and_engineer_features", "prepare_data_splits"]
__version__ = "1.0.0"
