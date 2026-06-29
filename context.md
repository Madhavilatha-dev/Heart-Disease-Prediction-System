# Project context & recent changes

This file captures the current project state and the important changes we've made so future work is fast and predictable.

## Quick checklist
- Repo root: contains `manage.py` at `Heart-Disease-Prediction-System/manage.py` ✔
- Doctor model removed from `health/models.py`; migration created: `health/migrations/0009_delete_doctor.py` ✔
- Doctor admin/templates/forms/urls references removed or guarded ✔
- ML: train once + load at runtime implemented (`health/ml.py` + management command) ✔

---

## Where to look (important paths)
- Project root: /Users/murali/Work/Python_Madhavi/Heart-disease/Heart-Disease-Prediction-System
- App: `health/` — models, views, templates, migrations
- ML helper: `health/ml.py` (train/save/load/predict)
- Management command: `health/management/commands/train_heart_model.py`
- Saved model artifact: `health/model_artifacts/heart_model.joblib` (created by training)
- Migration removing Doctor: `health/migrations/0009_delete_doctor.py`

## Summary of recent, relevant changes
- Removed Doctor model class from `health/models.py`. Admin registration of Doctor removed from `health/admin.py`.
- Removed/updated doctor-related templates and views; templates that referenced doctor fields were made robust.
- Added `health/ml.py`: trains a pipeline (StandardScaler + GradientBoostingClassifier), computes metrics, saves artifact with `joblib`, exposes `train_and_save_model`, `load_model`, and `predict`.
- Added management command `python manage.py train_heart_model` (uses Admin_Helath_CSV id=1 by default, or `--csv <path>`).
- Updated `health/views.py` so `prdict_heart_disease` uses the saved artifact (no per-request retrain).

## ML artifact details & metrics
- Artifact contains:
  - `pipeline`: trained sklearn Pipeline
  - `features`: feature list used: `['age','sex','cp','trestbps','chol','fbs','restecg','thalach','exang','oldpeak','slope','ca','thal']`
  - `metrics`: `{accuracy, precision, recall, f1, confusion_matrix}` (computed on test split)

## How to train locally (exact steps)
1. Activate venv (example):
```bash
source .venv/bin/activate
```
2. Change to project root (contains `manage.py`):
```bash
cd /Users/murali/Work/Python_Madhavi/Heart-disease/Heart-Disease-Prediction-System
```
3. Train using the CSV (explicit path recommended):
```bash
python manage.py train_heart_model --csv Machine_Learning/heart.csv
```
Or use the DB-linked CSV record (id=1):
```bash
python manage.py train_heart_model
```

4. Confirm artifact was saved:
```bash
ls -l health/model_artifacts/heart_model.joblib
```

## How prediction works at runtime
- `add_heartdetail` in `health/views.py` builds `list_data` in the same feature order and calls `prdict_heart_disease(list_data)`.
- `prdict_heart_disease` now calls `health.ml.predict(list_data)` which lazy-loads the artifact and returns (accuracy_percent, prediction).
- No retraining occurs during HTTP requests.

## Important caveats & assumptions
- The CSV must contain the expected feature columns and a `target` column.
- `list_data` produced by the form must match the exact feature order above.
- The development environment must have required packages installed: `pandas`, `numpy`, `scikit-learn`, `joblib`.
- I could not run migrations here; apply them locally with `python manage.py migrate` after backing up `db.sqlite3`.

## Useful commands & verification
- Backup DB:
```bash
cp db.sqlite3 db.sqlite3.bak
```
- Run migrations (after review):
```bash
python manage.py makemigrations
python manage.py migrate
```
- Quick shell check of artifact:
```bash
python manage.py shell
>>> from health.ml import load_model
>>> load_model()['metrics']
```

## Next steps / suggestions
- Optional: add StratifiedKFold CV and save averaged metrics (I can add).
- Optional: add a small admin UI or async task to trigger training from web UI.
- Optional: add tests that assert `prdict_heart_disease` returns quickly and the artifact loads properly.

## Contact & context for future messages
- When you ask about changes, please mention whether to modify code, run migrations, or run training locally. Include `python` errors or traceback text if something fails.

---
Generated on: 2026-06-18
