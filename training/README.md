# Learned Recommender Training

This directory contains utilities for the AI-trainer model that learns from real recorded sessions.

## Workflow

1. **Log sessions** – Run your push-up (and later other exercises) videos through `GymLytics.py`. Each run appends a row to `exercise_dataset.csv` with the aggregated metrics, goal/body-part tags, and the recommendations produced by the (rule-based) coach.
2. **Inspect the dataset** – Optional, but you can export a compact version with `training.dataset_builder.export_dataset` if you need to review the raw feature dictionaries.
3. **Train the model** –
   ```bash
   .\venv\Scripts\python.exe training\train_recommender.py \
       --dataset exercise_dataset.csv \
       --output training\models\recommender.joblib \
       --report training\models\recommender_report.txt
   ```
   The script performs an 80/20 train-test split, fits a one-vs-rest logistic regression classifier, and writes a classification report plus a `joblib` bundle containing the vectoriser, multi-label binariser, and weights.
4. **Use the learned recommender** – When running live sessions or querying recommendations, pass:
   ```bash
   --recommender learned --learned-model training\models\recommender.joblib
   ```
   If the model file is missing or fails to load, the system automatically falls back to the original rule-based engine.

## Files

- `dataset_builder.py` – Converts the logged CSV data into feature dictionaries and multi-label targets.
- `train_recommender.py` – Command line entry point for fitting/evaluating the learned model.
- `models/` – Created automatically on first training run; stores the `.joblib` model and the evaluation report.

## Tips

- Aim for at least 40–100 diverse sessions (different users, tempos, fatigue levels) before training so the classifier generalises.
- You can relabel or curate the `recommended_next` column with coach-approved suggestions before training to give the model better supervision.
- Re-run the training script whenever you add a new batch of logged sessions.
