# ML Personalized Diet Recommendation & Meal Tracking System

## Setup

```bash
python3 -m pip install -r requirements.txt
```

`xgboost`/`lightgbm` are optional — Step 1 uses them automatically if importable,
and falls back to Logistic Regression / Random Forest / Gradient Boosting otherwise.
On macOS they additionally need `brew install libomp`.

## Run the app

```bash
streamlit run app.py
```

Or the CLI:

```bash
python3 main.py
```

Both walk through all six steps: predicts your diet class, plans a safe weight
goal with daily calorie/macro targets, lets you search & log meals — tagged
**Breakfast / Lunch / Dinner / Snacks** — scored 0/1/2 with alternative
suggestions when a meal isn't recommended, and prints/shows a daily + goal-
progress dashboard backed by `data/meal_tracker.db` (SQLite).

## Model evaluation report

```bash
python3 evaluate_models.py
```

A standalone diagnostic script (does not touch the production models or
config). Diagnoses the `Disease_Type` label-leakage in the raw encoded
dataset, saves a noise-injected copy for a realistic model comparison, runs a
multi-model tournament, and clusters the food nutrition database. Figures are
saved to `reports/`.

## Module layout

| File | Step | Purpose |
|---|---|---|
| `src/step1_user_classifier.py` | 1 | Trains/evaluates classifiers on `diet_recommendations_encoded.csv`, saves `models/best_user_model.pkl` |
| `src/step2_goal_planner.py` | 2 | Safe weight-change validation, BMR/TDEE, daily calorie + macro targets |
| `src/step3_food_search.py` | 3 | Keyword search over `data/food_nutrition.csv` (English/Bengali names) |
| `src/step4_meal_evaluator.py` | 4 | Trains a classifier on rule-derived meal-suitability labels, saves `models/meal_evaluator_model.pkl` |
| `src/step5_alternatives.py` | 5 | Diet-appropriate, allergy-safe replacement suggestions with portion sizing |
| `src/step6_tracker.py` | 6 | SQLite-backed meal log (with Breakfast/Lunch/Dinner/Snacks tagging) & weight-goal progress tracking |
| `src/config.py` | — | Shared paths, category encodings, constants |
| `app.py` | — | Streamlit UI (4 tabs) |
| `main.py` | — | Interactive CLI, same flow as the app |
| `evaluate_models.py` | — | Standalone leakage diagnosis / model tournament / clustering report |

Each `src/step*.py` module can also be run standalone
(e.g. `python3 -m src.step1_user_classifier`) to see its metrics/output in isolation.

## Notes on the ML

- **Step 1** scores are ~1.0 because in this dataset `Diet_Recommendation` is a
  deterministic function of `Disease_Type` (Diabetes→Low_Carb, Hypertension→Low_Sodium,
  Obesity/None→Balanced) — a property of the source data, confirmed dynamically
  by `evaluate_models.py`'s leakage diagnosis, not leakage in the train/test split.
- **Step 4** has no ground-truth "is this meal suitable" labels in the source data, so
  training labels are derived from nutrition rules (sodium/carb/nutrition-density
  tertiles across the 2,775-item food database, per diet class) plus a hard override
  to "Not Recommended" on allergy conflicts. A classifier is trained on top of these
  weak labels so the logic is model-based and reusable rather than hard-coded.
