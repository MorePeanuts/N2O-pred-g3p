# Repository guidance

Use `uv` to manage dependencies and `uv run` to execute Python. Entry point: `n2o-pred = n2o_pred.cli:main`.

This repository now uses schema v2: fallow RF plus a shared growing-season LSTM with `rotation crop` as a second static categorical feature. The current data schema and runnable commands live in README.md; do not rely on the historical research plan or old shell scripts for current model settings.

- Feature definitions and aliases belong in `schema.py`.
- Preprocessing keeps raw data and reports rejected/inconsistent observations; never edit source CSVs in place.
- Fit vocabularies/scalers only on the training partition and persist them with the model.
- Keep related crop phases together when splitting. Default split unit is Publication.
- Do not infer a unique previous crop from an ambiguous rotation-system description.
- Preserve every measured target, including repeated same-day observations; mask unmeasured days and padding.
- Select epochs using validation loss, not test metrics.
- Every new model must have self-contained metadata; reject incompatible legacy checkpoints explicitly.
- Tests: `uv run python -m unittest discover -s tests -v`.
- Smoke run: see README.md; reduced-size two-epoch runs are code verification, not scientific performance results.
