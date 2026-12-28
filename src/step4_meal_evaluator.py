"""
Step 4 — Meal Evaluator Engine.

The provided datasets contain no ground-truth "is this meal suitable" labels,
so we derive weak/synthetic labels from nutrition rules (sodium content for
Low_Sodium, carbohydrate content for Low_Carb, overall Nutrition Density for
Balanced — each bucketed into thirds across the food database) plus a hard
override to "Not Recommended" whenever the food conflicts with a user
allergy. A supervised classifier is then trained on those labels so it can
generalize the rule (and be reused/extended) rather than hard-coding it.

Labels: 0 = Not Recommended, 1 = Recommended, 2 = Good Choice
"""

import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split

from src import config
from src.step3_food_search import load_food_db

warnings.filterwarnings("ignore")

NUTRIENT_FEATURES = [
    "Caloric_Value", "Protein", "Fat", "Carbohydrates", "Dietary_Fiber",
    "Sugars", "Sodium", "Saturated Fats", "Nutrition Density",
]
DIET_DUMMY_COLUMNS = ["diet_Balanced", "diet_Low_Carb", "diet_Low_Sodium"]
MODEL_FEATURE_COLUMNS = NUTRIENT_FEATURES + DIET_DUMMY_COLUMNS + ["allergy_conflict"]

ALLERGEN_KEYWORDS = {
    "Peanuts": ["peanut"],
    "Gluten": ["wheat", "barley", "rye", "bread", "biscuit", "pasta", "noodle",
               "flour", "cracker", "bun", "cake", "malt", "bulgur"],
    "None": [],
}


def has_allergy_conflict(food_name: str, allergy: str) -> int:
    if not allergy or allergy == "None":
        return 0
    keywords = ALLERGEN_KEYWORDS.get(allergy, [])
    name = str(food_name).lower()
    return int(any(kw in name for kw in keywords))


def _tertile_thresholds(series: pd.Series):
    """Returns (low_cut, high_cut) splitting series into thirds."""
    return float(series.quantile(1 / 3)), float(series.quantile(2 / 3))


def compute_rule_thresholds(food_df: pd.DataFrame) -> dict:
    sodium_low, sodium_high = _tertile_thresholds(food_df["Sodium"])
    carb_low, carb_high = _tertile_thresholds(food_df["Carbohydrates"])
    density_low, density_high = _tertile_thresholds(food_df["Nutrition Density"])
    return {
        "sodium": (sodium_low, sodium_high),
        "carb": (carb_low, carb_high),
        "density": (density_low, density_high),
    }


def rule_based_label(row, diet_class_name: str, thresholds: dict) -> int:
    """Lower-third of the 'bad' nutrient (or upper-third of density) = Good Choice."""
    if diet_class_name == "Low_Sodium":
        low, high = thresholds["sodium"]
        value = row["Sodium"]
        return 2 if value <= low else (1 if value <= high else 0)
    if diet_class_name == "Low_Carb":
        low, high = thresholds["carb"]
        value = row["Carbohydrates"]
        return 2 if value <= low else (1 if value <= high else 0)
    # Balanced: reward high overall Nutrition Density
    low, high = thresholds["density"]
    value = row["Nutrition Density"]
    return 0 if value <= low else (1 if value <= high else 2)


def build_training_set(food_df: pd.DataFrame) -> pd.DataFrame:
    thresholds = compute_rule_thresholds(food_df)
    rows = []
    for _, food in food_df.iterrows():
        for diet_name in config.DIET_CLASS_MAP:
            base_label = rule_based_label(food, diet_name, thresholds)
            for allergy_conflict in (0, 1):
                label = 0 if allergy_conflict else base_label
                record = {feat: food[feat] for feat in NUTRIENT_FEATURES}
                for dummy in DIET_DUMMY_COLUMNS:
                    record[dummy] = 0
                record[f"diet_{diet_name}"] = 1
                record["allergy_conflict"] = allergy_conflict
                record["label"] = label
                rows.append(record)
    return pd.DataFrame(rows), thresholds


def run_step4(save=True, verbose=True):
    food_df = load_food_db()
    train_df, thresholds = build_training_set(food_df)

    X = train_df[MODEL_FEATURE_COLUMNS]
    y = train_df["label"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    clf = RandomForestClassifier(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)

    train_pred = clf.predict(X_train)
    test_pred = clf.predict(X_test)

    metrics = {
        "train_accuracy": accuracy_score(y_train, train_pred),
        "test_accuracy": accuracy_score(y_test, test_pred),
        "test_precision": precision_score(y_test, test_pred, average="macro", zero_division=0),
        "test_recall": recall_score(y_test, test_pred, average="macro", zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, test_pred, labels=[0, 1, 2]),
    }

    if verbose:
        print("\n" + "=" * 70)
        print("STEP 4: MEAL EVALUATOR CLASSIFIER")
        print("=" * 70)
        print(f"Synthetic training rows: {len(train_df)} (train={len(X_train)}, test={len(X_test)})")
        print(f"Train Accuracy: {metrics['train_accuracy']:.4f}")
        print(f"Test Accuracy : {metrics['test_accuracy']:.4f}")
        print(f"Test Precision: {metrics['test_precision']:.4f}")
        print(f"Test Recall   : {metrics['test_recall']:.4f}")
        print("Confusion Matrix (rows=actual, cols=predicted) [Not Rec., Recommended, Good Choice]:")
        print(metrics["confusion_matrix"])

    if save:
        joblib.dump(
            {"model": clf, "thresholds": thresholds, "features": MODEL_FEATURE_COLUMNS},
            config.MEAL_MODEL_PATH,
        )
        if verbose:
            print(f"Saved meal evaluator model to {config.MEAL_MODEL_PATH}")

    return clf, thresholds, metrics


def load_meal_model():
    import os
    if not os.path.exists(config.MEAL_MODEL_PATH):
        run_step4()
    bundle = joblib.load(config.MEAL_MODEL_PATH)
    return bundle["model"], bundle["thresholds"], bundle["features"]


def evaluate_meal(food_row: pd.Series, diet_class_name: str, allergy: str,
                   model=None, feature_columns=None):
    """Returns (label:int, label_name:str, allergy_conflict:bool)."""
    if model is None:
        model, _, feature_columns = load_meal_model()

    conflict = has_allergy_conflict(food_row["food_name"], allergy)

    record = {feat: food_row[feat] for feat in NUTRIENT_FEATURES}
    for dummy in DIET_DUMMY_COLUMNS:
        record[dummy] = 0
    record[f"diet_{diet_class_name}"] = 1
    record["allergy_conflict"] = conflict

    X = pd.DataFrame([record])[feature_columns]
    label = int(model.predict(X)[0])
    return label, config.MEAL_LABEL_NAMES[label], bool(conflict)


if __name__ == "__main__":
    run_step4()
