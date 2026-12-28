"""
Step 1 — User Profile Classification.

Trains several classifiers on `diet_recommendations_encoded.csv` to predict a
patient's recommended diet class (0=Balanced, 1=Low_Carb, 2=Low_Sodium),
evaluates them on a held-out test split, and persists the best one.
"""

import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import config

warnings.filterwarnings("ignore")

try:
    from xgboost import XGBClassifier
    _HAS_XGB = True
except Exception:
    _HAS_XGB = False

try:
    from lightgbm import LGBMClassifier
    _HAS_LGBM = True
except Exception:
    _HAS_LGBM = False


def load_dataset():
    df = pd.read_csv(config.USER_ENCODED_CSV)
    X = df[config.FEATURE_COLUMNS].copy()
    y = df[config.TARGET_COLUMN].copy()
    return X, y


def build_models():
    """Returns {name: sklearn-compatible estimator/pipeline}."""
    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, multi_class="auto")),
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=None, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }
    if _HAS_XGB:
        models["XGBoost"] = XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.1,
            objective="multi:softmax", num_class=3,
            eval_metric="mlogloss", random_state=42, n_jobs=-1,
        )
    if _HAS_LGBM:
        models["LightGBM"] = LGBMClassifier(
            n_estimators=300, max_depth=-1, learning_rate=0.1,
            random_state=42, n_jobs=-1, verbose=-1,
        )
    return models


def evaluate_model(name, model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "recall": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "f1": f1_score(y_test, y_pred, average="macro", zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=[0, 1, 2]),
    }

    print(f"\n--- {name} ---")
    print(f"Accuracy : {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall   : {metrics['recall']:.4f}")
    print(f"F1-score : {metrics['f1']:.4f}")
    print("Confusion Matrix (rows=actual, cols=predicted) [Balanced, Low_Carb, Low_Sodium]:")
    print(metrics["confusion_matrix"])

    return model, metrics


def run_step1(save=True, verbose=True):
    """Trains/evaluates all candidate models and returns the best fitted model."""
    X, y = load_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    if verbose:
        print("=" * 70)
        print("STEP 1: USER PROFILE CLASSIFICATION")
        print("=" * 70)
        print(f"Train size: {len(X_train)}  |  Test size: {len(X_test)}")

    results = {}
    fitted_models = {}
    for name, model in build_models().items():
        fitted, metrics = evaluate_model(name, model, X_train, X_test, y_train, y_test)
        results[name] = metrics
        fitted_models[name] = fitted

    best_name = max(results, key=lambda n: results[n]["f1"])
    best_model = fitted_models[best_name]

    if verbose:
        print("\n" + "=" * 70)
        print("MODEL COMPARISON SUMMARY")
        print("=" * 70)
        summary = pd.DataFrame({
            name: {k: v for k, v in m.items() if k != "confusion_matrix"}
            for name, m in results.items()
        }).T.sort_values("f1", ascending=False)
        print(summary.round(4))
        print(f"\nBest model: {best_name} (F1={results[best_name]['f1']:.4f})")
        print(
            "Note: scores are at/near 1.0 because Diet_Recommendation is a "
            "deterministic function of Disease_Type in this dataset "
            "(Diabetes->Low_Carb, Hypertension->Low_Sodium, Obesity/None->Balanced) "
            "— this is a property of the source data, not data leakage in the split. "
            "See evaluate_models.py for a full leakage diagnosis and a realistic, "
            "leakage-fixed model comparison."
        )

    if save:
        joblib.dump(
            {"model": best_model, "name": best_name, "features": config.FEATURE_COLUMNS},
            config.USER_MODEL_PATH,
        )
        if verbose:
            print(f"Saved best model to {config.USER_MODEL_PATH}")

    return best_model, best_name, results


def load_user_model():
    import os
    if not os.path.exists(config.USER_MODEL_PATH):
        run_step1()
    bundle = joblib.load(config.USER_MODEL_PATH)
    return bundle["model"], bundle["name"], bundle["features"]


def predict_diet_class(model, feature_row: dict):
    """feature_row: dict with keys matching config.FEATURE_COLUMNS (already encoded)."""
    X = pd.DataFrame([feature_row])[config.FEATURE_COLUMNS]
    pred = int(model.predict(X)[0])
    return pred, config.DIET_CLASS_NAMES[pred]


if __name__ == "__main__":
    run_step1()
