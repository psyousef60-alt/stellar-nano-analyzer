# data/

`stellar_data.csv` goes here. It is not committed.

Download the 100,000 row SDSS DR17 sample from Kaggle:
<https://www.kaggle.com/datasets/fedesoriano/stellar-classification-dataset-sdss17>
(the file there is called `star_classification.csv`; rename it or pass the path
to `load_raw`).

18 columns: `obj_ID`, `alpha`, `delta`, `u`, `g`, `r`, `i`, `z`, `run_ID`,
`rerun_ID`, `cam_col`, `field_ID`, `spec_obj_ID`, `class`, `redshift`, `plate`,
`MJD`, `fiber_ID`.

One row carries the SDSS fault value -9999 in a magnitude column, so the
cleaning step drops it and 99,999 rows remain.
