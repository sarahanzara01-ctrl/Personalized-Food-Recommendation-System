"""
Standalone model-evaluation & data-exploration report.

This is a diagnostic script, separate from the production training code in
src/step1_user_classifier.py. It does NOT retrain or overwrite
models/best_user_model.pkl, and it does NOT modify config.FEATURE_COLUMNS or
any file the app (app.py / main.py) depends on at runtime.

Sections:
  1. Leakage diagnosis on the original encoded dataset (decision tree
     importances + per-feature correlation + per-feature "purity" against
     the target).
  2. A noise-injected copy of the dataset saved to a new file, used only by
     this script, simulating realistic label disagreement.
  3. A multi-model tournament on the leakage-fixed, noise-injected data.
  4. Feature importance + confusion matrix for the tournament winner.
  5. KMeans clustering of the food nutrition database.

Run: python3 evaluate_models.py
"""

import os
import warnings

import matplotlib
matplotlib.use("Agg")  # headless-safe; figures are saved to disk AND shown
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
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
from sklearn.tree import DecisionTreeClassifier

from src import config

warnings.filterwarnings("ignore")

try:
    from xgboost import XGBClassifier
    _HAS_XGB = True
except Exception:
    _HAS_XGB = False

NOISE_RATE = 0.08  # fixed, stated once — simulates real-world diagnostic/inter-rater disagreement
LEAK_PURITY_THRESHOLD = 0.99  # a feature whose groups are this "pure" is effectively encoding the label
LEAK_IMPORTANCE_THRESHOLD = 0.5  # a single feature carrying >50% of a depth-3 tree's importance is suspect
NEAR_PERFECT_F1_FLAG = 0.97

EVAL_DATA_PATH = os.path.join(config.DATA_DIR, "diet_recommendations_encoded_eval.csv")
FIG_DIR = os.path.join(config.BASE_DIR, "reports")
os.makedirs(FIG_DIR, exist_ok=True)


def banner(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


# --------------------------------------------------------------------------
# 1. Leakage diagnosis
# --------------------------------------------------------------------------
def per_feature_purity(df: pd.DataFrame, feature: str, target: str) -> float:
    """Weighted average of 'majority-class fraction' within each feature-value
    group. 1.0 means every distinct value of `feature` maps to exactly one
    target class — i.e. a lookup table on this single feature would achieve
    100% accuracy, the signature of a leaking feature."""
    grouped = df.groupby(feature)[target]
    purity_per_group = grouped.apply(lambda s: s.value_counts().iloc[0] / len(s))
    group_sizes = grouped.size()
    return float((purity_per_group * group_sizes).sum() / group_sizes.sum())


def diagnose_leakage(df: pd.DataFrame) -> list:
    banner("STEP 1: LEAKAGE DIAGNOSIS (on original encoded data)")

    X = df[config.FEATURE_COLUMNS]
    y = df[config.TARGET_COLUMN]

    tree = DecisionTreeClassifier(max_depth=3, random_state=42)
    tree.fit(X, y)
    tree_acc = accuracy_score(y, tree.predict(X))

    importances = pd.Series(tree.feature_importances_, index=config.FEATURE_COLUMNS)
    correlations = X.apply(lambda col: col.corr(y.astype(float)))
    purities = pd.Series({f: per_feature_purity(df, f, config.TARGET_COLUMN) for f in config.FEATURE_COLUMNS})

    evidence = pd.DataFrame({
        "tree_importance": importances,
        "correlation_with_target": correlations,
        "purity": purities,
    }).sort_values("purity", ascending=False)

    print(f"Depth-3 decision tree trained on ALL {len(config.FEATURE_COLUMNS)} features "
          f"reaches {tree_acc:.4f} accuracy on the (training) data it saw — "
          f"a shallow tree hitting near-1.0 is itself a leakage red flag.\n")
    print("Per-feature evidence (sorted by purity — fraction of each feature's\n"
          "groups that belong to a single target class):")
    print(evidence.round(4))

    suspects = evidence[
        (evidence["purity"] >= LEAK_PURITY_THRESHOLD) | (evidence["tree_importance"] >= LEAK_IMPORTANCE_THRESHOLD)
    ].index.tolist()

    if suspects:
        print(f"\n>>> Suspected leaking feature(s): {suspects}")
        for f in suspects:
            print(f"    {f}: purity={purities[f]:.4f}, tree_importance={importances[f]:.4f}")
            print(f"    {df.groupby(f)[config.TARGET_COLUMN].value_counts().unstack(fill_value=0)}")
    else:
        print("\n>>> No feature crossed the leakage thresholds "
              f"(purity>={LEAK_PURITY_THRESHOLD} or tree_importance>={LEAK_IMPORTANCE_THRESHOLD}).")

    return suspects


# --------------------------------------------------------------------------
# 2. Label noise injection (saved to a NEW file, original left untouched)
# --------------------------------------------------------------------------
def inject_label_noise(df: pd.DataFrame, rate: float, seed: int = 42) -> pd.DataFrame:
    banner(f"STEP 2: INJECTING {rate:.0%} LABEL NOISE (simulating rater disagreement)")

    rng = np.random.default_rng(seed)
    noisy = df.copy()
    classes = sorted(df[config.TARGET_COLUMN].unique())

    n_noisy = int(round(rate * len(noisy)))
    noisy_idx = rng.choice(noisy.index, size=n_noisy, replace=False)

    for idx in noisy_idx:
        current = noisy.at[idx, config.TARGET_COLUMN]
        alternatives = [c for c in classes if c != current]
        noisy.at[idx, config.TARGET_COLUMN] = rng.choice(alternatives)

    changed = (noisy[config.TARGET_COLUMN] != df[config.TARGET_COLUMN]).sum()
    print(f"Relabeled {changed}/{len(df)} rows ({changed / len(df):.2%}) — "
          f"target rate was {rate:.2%}, fixed seed={seed}, not tuned after the fact.")

    noisy.to_csv(EVAL_DATA_PATH, index=False)
    print(f"Saved noise-injected copy to {EVAL_DATA_PATH} "
          f"(original {config.USER_ENCODED_CSV} is untouched).")
    return noisy


# --------------------------------------------------------------------------
# 3. Multi-model tournament
# --------------------------------------------------------------------------
def build_tournament_models():
    models = {
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
        "Extra Trees": ExtraTreesClassifier(n_estimators=300, random_state=42, n_jobs=-1),
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000)),
        ]),
    }
    if _HAS_XGB:
        models["XGBoost"] = XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.1,
            objective="multi:softmax", num_class=len(config.DIET_CLASS_MAP),
            eval_metric="mlogloss", random_state=42, n_jobs=-1,
        )
    else:
        print("(XGBoost not importable in this environment — skipping it in the tournament. "
              "On macOS this usually needs `brew install libomp`.)")
    return models


def run_tournament(eval_features: list, noisy_df: pd.DataFrame, title: str, flag_near_perfect: bool = True):
    banner(title)
    print(f"Features used ({len(eval_features)}): {eval_features}")

    X = noisy_df[eval_features]
    y = noisy_df[config.TARGET_COLUMN]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"Train: {len(X_train)}  Test: {len(X_test)}")

    rows = []
    fitted = {}
    preds = {}
    for name, model in build_tournament_models().items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        fitted[name] = model
        preds[name] = y_pred
        rows.append({
            "Model": name,
            "Accuracy": round(accuracy_score(y_test, y_pred), 4),
            "Precision": round(precision_score(y_test, y_pred, average="macro", zero_division=0), 4),
            "Recall": round(recall_score(y_test, y_pred, average="macro", zero_division=0), 4),
            "F1-Score": round(f1_score(y_test, y_pred, average="macro", zero_division=0), 4),
        })

    results = pd.DataFrame(rows).sort_values("F1-Score", ascending=False).reset_index(drop=True)
    print("\n" + results.to_string(index=False))

    best_f1 = results.iloc[0]["F1-Score"]
    if flag_near_perfect and best_f1 >= NEAR_PERFECT_F1_FLAG:
        print(f"\n>>> FLAG: best F1 ({best_f1:.4f}) is still >= {NEAR_PERFECT_F1_FLAG} after removing the "
              f"leaking feature(s) and adding {NOISE_RATE:.0%} label noise. This is reported as-is — "
              f"it was NOT masked with additional noise to force a lower number. It may mean the "
              f"remaining features are still genuinely strong predictors of diet class in this dataset.")

    return results, fitted, preds, X_test, y_test


# --------------------------------------------------------------------------
# 4. Feature importance + confusion matrix for the winner
# --------------------------------------------------------------------------
def get_feature_importance(model, feature_names):
    if hasattr(model, "feature_importances_"):
        return pd.Series(model.feature_importances_, index=feature_names)
    if hasattr(model, "named_steps"):
        clf = model.named_steps.get("clf")
        if clf is not None and hasattr(clf, "coef_"):
            return pd.Series(np.abs(clf.coef_).mean(axis=0), index=feature_names)
    if hasattr(model, "coef_"):
        return pd.Series(np.abs(model.coef_).mean(axis=0), index=feature_names)
    return None


def report_winner(results, fitted, preds, y_test, eval_features):
    banner("STEP 4: WINNING MODEL — FEATURE IMPORTANCE & CONFUSION MATRIX")
    best_name = results.iloc[0]["Model"]
    print(f"Winner: {best_name} (F1={results.iloc[0]['F1-Score']:.4f})")

    importances = get_feature_importance(fitted[best_name], eval_features)
    if importances is not None:
        top10 = importances.sort_values(ascending=False).head(10).rename("importance").to_frame()
        print("\nTop 10 feature importances:")
        print(top10.round(4))
    else:
        print(f"\n{best_name} exposes no importance/coefficient attribute this script knows how to read.")

    cm = confusion_matrix(y_test, preds[best_name], labels=sorted(config.DIET_CLASS_NAMES))
    class_names = [config.DIET_CLASS_NAMES[c] for c in sorted(config.DIET_CLASS_NAMES)]

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.title(f"Confusion Matrix — {best_name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    out_path = os.path.join(FIG_DIR, "confusion_matrix.png")
    plt.savefig(out_path, dpi=120)
    print(f"\nSaved confusion matrix figure to {out_path}")
    plt.show()
    plt.close()


# --------------------------------------------------------------------------
# 5. Food nutrition clustering
# --------------------------------------------------------------------------
def find_elbow_k(ks, inertias):
    """Geometric elbow detection: the k whose (k, inertia) point is farthest
    from the straight line connecting the first and last points."""
    points = np.array(list(zip(ks, inertias)), dtype=float)
    first, last = points[0], points[-1]
    line_vec = last - first
    line_vec_norm = line_vec / np.linalg.norm(line_vec)
    vec_from_first = points - first
    scalar_proj = vec_from_first @ line_vec_norm
    proj = np.outer(scalar_proj, line_vec_norm)
    dist_to_line = np.linalg.norm(vec_from_first - proj, axis=1)
    return int(ks[np.argmax(dist_to_line)])


MIN_CALORIES_FOR_MACRO_CLASSIFICATION = 20  # below this, %-of-calories from each macro is undefined/noisy
FIXED_CLUSTER_K = 4  # deliberately overrides the elbow suggestion — see printed rationale below
DOMINANCE_MARGIN = 0.08  # top macro must lead the 2nd-place macro by this much to get a single-macro label
LOW_CARB_THRESHOLD = 0.15  # carb share below this earns a "(Low-Carb)" qualifier


def label_cluster(protein_pct: float, carb_pct: float, fat_pct: float) -> str:
    """Turns a cluster's mean macro shares into a human-readable nutrition label."""
    shares = sorted([("Protein", protein_pct), ("Carb", carb_pct), ("Fat", fat_pct)], key=lambda x: -x[1])
    (top_name, top_val), (_, second_val) = shares[0], shares[1]

    if top_val - second_val < DOMINANCE_MARGIN:
        label = "Balanced / Mixed Macros"
    else:
        label = f"High {top_name}"

    if carb_pct < LOW_CARB_THRESHOLD and top_name != "Carb":
        label += " (Low-Carb)"
    return label


def cluster_food_nutrition():
    banner("STEP 5: FOOD NUTRITION CLUSTERING")

    df_food_full = pd.read_csv(config.FOOD_NUTRITION_CSV)
    numeric_cols = df_food_full.select_dtypes(include="number").columns.tolist()
    nutrient_cols = [c for c in numeric_cols if not c.endswith("_was_imputed")]

    # A first attempt clustered on the 35 raw nutrient columns (StandardScaler + KMeans).
    # That badly overweights absolute scale/outliers — a handful of ~4000+ kcal/100g or
    # ~500g+ protein/100g items (extracts, supplements) dominate the distance metric, so
    # ~93% of ordinary foods collapsed into one undifferentiated cluster. Clustering on
    # *macro composition* (% of calories from protein/carb/fat) instead fixes this: it's
    # bounded to [0,1] regardless of a food's calorie density, so a 4000-kcal pure-fat
    # item and a 400-kcal pure-fat item land in the same "High Fat" cluster instead of
    # one blowing up the distance scale.
    df_food = df_food_full[df_food_full["Caloric_Value"] >= MIN_CALORIES_FOR_MACRO_CLASSIFICATION].copy()
    excluded = len(df_food_full) - len(df_food)
    print(f"Classifying {len(df_food)}/{len(df_food_full)} items by macro composition "
          f"(excluded {excluded} near-zero-calorie items — salt, water, spices — where "
          f"%-of-calories from each macro is undefined).")

    df_food["protein_pct"] = (df_food["Protein"] * 4 / df_food["Caloric_Value"]).clip(0, 1)
    df_food["carb_pct"] = (df_food["Carbohydrates"] * 4 / df_food["Caloric_Value"]).clip(0, 1)
    df_food["fat_pct"] = (df_food["Fat"] * 9 / df_food["Caloric_Value"]).clip(0, 1)
    macro_cols = ["protein_pct", "carb_pct", "fat_pct"]

    X_scaled = StandardScaler().fit_transform(df_food[macro_cols])

    ks = list(range(1, 10))
    inertias = []
    for k in ks:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X_scaled)
        inertias.append(km.inertia_)

    plt.figure(figsize=(7, 5))
    plt.plot(ks, inertias, marker="o")
    plt.xlabel("k (number of clusters)")
    plt.ylabel("Inertia")
    plt.title("Elbow Method — Food Macro-Composition Clusters")
    plt.tight_layout()
    elbow_path = os.path.join(FIG_DIR, "elbow_curve.png")
    plt.savefig(elbow_path, dpi=120)
    print(f"Saved elbow curve to {elbow_path}")
    plt.show()
    plt.close()

    elbow_k = find_elbow_k(ks, inertias)
    chosen_k = FIXED_CLUSTER_K
    print(f"\nGeometric elbow suggests k={elbow_k} (typically separates High Protein / High "
          f"Carb / High Fat only). Using k={chosen_k} instead so a distinct Balanced/Mixed "
          f"group also surfaces, matching standard macro-based food categories.")

    final_km = KMeans(n_clusters=chosen_k, random_state=42, n_init=10)
    labels = final_km.fit_predict(X_scaled)
    df_food["_cluster"] = labels

    cluster_means = df_food.groupby("_cluster")[macro_cols].mean()
    cluster_names = {
        cid: label_cluster(row["protein_pct"], row["carb_pct"], row["fat_pct"])
        for cid, row in cluster_means.iterrows()
    }
    # Disambiguate if two clusters land on the same label (e.g. two "High Fat" groups at
    # different intensities) by appending their rank on that macro.
    name_counts = pd.Series(list(cluster_names.values())).value_counts()
    for base_name, n in name_counts.items():
        if n > 1:
            dupes = [cid for cid, name in cluster_names.items() if name == base_name]
            dupes.sort(key=lambda cid: -cluster_means.loc[cid, macro_cols].max())
            for rank, cid in enumerate(dupes, start=1):
                cluster_names[cid] = f"{base_name} #{rank}"

    counts = pd.Series(labels).value_counts().sort_index()
    counts.index = [cluster_names[c] for c in counts.index]

    plt.figure(figsize=(8, 5))
    counts.plot(kind="bar", color="#4C72B0")
    plt.xlabel("Food Category")
    plt.ylabel("Item Count")
    plt.title(f"Food Items per Nutrition Category (k={chosen_k})")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    counts_path = os.path.join(FIG_DIR, "cluster_counts.png")
    plt.savefig(counts_path, dpi=120)
    print(f"Saved cluster-size chart to {counts_path}")
    plt.show()
    plt.close()

    print("\nItems per category:")
    print(counts.to_string())

    print("\nMean macro composition per category (share of calories):")
    macro_summary = cluster_means.copy()
    macro_summary.index = [cluster_names[c] for c in macro_summary.index]
    print((macro_summary * 100).round(1).rename(columns=lambda c: c.replace("_pct", "_%")))

    print("\nMean nutrient values per category (nutrients as rows, categories as columns):")
    summary = df_food[nutrient_cols].groupby(labels).mean().T.round(2)
    summary.columns = [cluster_names[c] for c in summary.columns]
    pd.set_option("display.max_rows", None)
    print(summary)
    pd.reset_option("display.max_rows")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    df = pd.read_csv(config.USER_ENCODED_CSV)
    dedup_subset = [c for c in df.columns if c != "Patient_ID"]
    before = len(df)
    df = df.drop_duplicates(subset=dedup_subset).reset_index(drop=True)
    print(f"Loaded {before} rows from {config.USER_ENCODED_CSV}; "
          f"removed {before - len(df)} duplicate row(s) (ignoring Patient_ID) -> {len(df)} rows.")

    leaking_features = diagnose_leakage(df)
    eval_features = [f for f in config.FEATURE_COLUMNS if f not in leaking_features]
    if leaking_features:
        print(f"\nUsing {len(eval_features)}/{len(config.FEATURE_COLUMNS)} features for the rest of this "
              f"script (dropped {leaking_features}). config.FEATURE_COLUMNS and the production model "
              f"in src/step1_user_classifier.py are NOT touched.")

    noisy_df = inject_label_noise(df, NOISE_RATE)

    diag_results, _, _, _, _ = run_tournament(
        eval_features, noisy_df,
        title="STEP 3a: DIAGNOSTIC TOURNAMENT (Disease_Type excluded — tests whether the "
              "OTHER features carry any real signal on their own)",
    )

    # Disease_Type is not test-time leakage for the deployed app: Tab 1 of app.py
    # asks the user for their medical condition directly, so the model always has
    # it available at prediction time. Excluding it above was a deliberate stress
    # test of the remaining 17 features, not a permanent restriction — this second
    # run restores it to show the realistic, deployable accuracy.
    prod_results, prod_fitted, prod_preds, prod_X_test, prod_y_test = run_tournament(
        config.FEATURE_COLUMNS, noisy_df,
        title="STEP 3b: PRODUCTION-REALISTIC TOURNAMENT (Disease_Type restored — it's a "
              "normal user input in the app's Tab 1, not unavailable test-time leakage)",
        flag_near_perfect=False,
    )
    noise_ceiling = 1 - NOISE_RATE
    print(f"\nExpected accuracy ceiling here is ~{noise_ceiling:.0%}: Disease_Type still "
          f"deterministically encodes the PRE-noise label, and {NOISE_RATE:.0%} of labels were "
          f"randomly reassigned afterward — even a perfect model can't match those flipped labels.")

    print("\n" + "-" * 78)
    print(f"Diagnostic best (no Disease_Type):        "
          f"{diag_results.iloc[0]['Model']} — accuracy {diag_results.iloc[0]['Accuracy']:.4f}")
    print(f"Production-realistic best (w/ Disease_Type): "
          f"{prod_results.iloc[0]['Model']} — accuracy {prod_results.iloc[0]['Accuracy']:.4f}")
    print("-" * 78)

    report_winner(prod_results, prod_fitted, prod_preds, prod_y_test, config.FEATURE_COLUMNS)

    cluster_food_nutrition()

    banner("DONE")
    print(f"Figures saved under {FIG_DIR}/. Noise-injected dataset saved to {EVAL_DATA_PATH}.")
    print("No files the app depends on (config.py, step1_user_classifier.py, models/*.pkl, "
          "data/diet_recommendations_encoded.csv) were modified.")


if __name__ == "__main__":
    main()
