"""
Step 5 — Smart Alternative & Portion Recommendation.

When a meal is evaluated as "Not Recommended" (0), this module finds
diet-appropriate, allergy-safe replacement foods and suggests a specific
portion size (in grams) sized to roughly fit a single meal's calorie budget.
"""

import numpy as np
import pandas as pd

from src.step3_food_search import load_food_db
from src.step4_meal_evaluator import (
    compute_rule_thresholds,
    has_allergy_conflict,
    rule_based_label,
)

DEFAULT_MEAL_CALORIE_BUDGET = 500  # used if no daily caloric target is available
MIN_PORTION_G, MAX_PORTION_G = 50, 400

# Alternatives should be actual meal foods, not beverages/condiments that
# technically score well on a single nutrient (e.g. 0-sodium wine or juice).
NON_MEAL_KEYWORDS = [
    "wine", "beer", "alcohol", "liquor", "vodka", "whiskey", "rum", "gin",
    "juice", "soda", "cola", "tea", "coffee", "drink", "beverage", "cocktail",
    "syrup", "sauce", "vinegar", "extract", "spice", "seasoning",
]

REASON_METRIC = {
    "Low_Sodium": ("Sodium", "mg sodium/100g", True),
    "Low_Carb": ("Carbohydrates", "g carbs/100g", True),
    "Balanced": ("Nutrition Density", "nutrition density score", False),
}


def compute_portion_grams(caloric_value_per_100g: float, meal_calorie_budget: float) -> int:
    if not caloric_value_per_100g or caloric_value_per_100g <= 0:
        return 100
    grams = 100 * meal_calorie_budget / caloric_value_per_100g
    grams = max(MIN_PORTION_G, min(MAX_PORTION_G, grams))
    return int(round(grams / 10) * 10)


def recommend_alternatives(diet_class_name: str, allergy: str, daily_calorie_target: float = None,
                            meals_per_day: int = 3, top_n: int = 3, exclude_food_name: str = None,
                            random_state: int = None) -> list:
    food_df = load_food_db()
    thresholds = compute_rule_thresholds(food_df)

    candidates = food_df.copy()
    if exclude_food_name:
        candidates = candidates[candidates["food_name"] != exclude_food_name]

    name_lower = candidates["food_name"].str.lower()
    is_non_meal = name_lower.str.contains("|".join(NON_MEAL_KEYWORDS), na=False, regex=True)
    candidates = candidates[~is_non_meal]
    # Drop near-zero-calorie entries (salt, water, pure minerals) that aren't real meal items.
    candidates = candidates[candidates["Caloric_Value"] >= 20]

    candidates["allergy_conflict"] = candidates["food_name"].apply(
        lambda n: has_allergy_conflict(n, allergy)
    )
    candidates = candidates[candidates["allergy_conflict"] == 0]

    candidates["rule_label"] = candidates.apply(
        lambda r: rule_based_label(r, diet_class_name, thresholds), axis=1
    )

    good = candidates[candidates["rule_label"] == 2]
    if len(good) < top_n:
        good = candidates[candidates["rule_label"] >= 1]
    if good.empty:
        good = candidates

    metric_col, metric_label, lower_is_better = REASON_METRIC.get(
        diet_class_name, ("Nutrition Density", "nutrition density score", False)
    )
    good = good.sort_values(metric_col, ascending=lower_is_better)

    pool = good.head(max(20, top_n))
    n_pick = min(top_n, len(pool))
    picks = pool.sample(n=n_pick, random_state=random_state) if n_pick else pool

    meal_calorie_budget = (
        daily_calorie_target / meals_per_day if daily_calorie_target else DEFAULT_MEAL_CALORIE_BUDGET
    )

    suggestions = []
    for _, row in picks.iterrows():
        portion_g = compute_portion_grams(row["Caloric_Value"], meal_calorie_budget)
        calories = round(row["Caloric_Value"] * portion_g / 100, 0)
        suggestions.append({
            "food_name": row["food_name"],
            "food_name_bengali": row["food_name_bengali"],
            "portion_g": portion_g,
            "calories": calories,
            "reason": f"{row[metric_col]:.1f} {metric_label}",
            "display": f"{portion_g}g {row['food_name']} (~{calories:.0f} kcal)",
        })
    return suggestions


if __name__ == "__main__":
    for s in recommend_alternatives("Low_Sodium", allergy="Peanuts", daily_calorie_target=1800):
        print(s["display"], "-", s["reason"])
