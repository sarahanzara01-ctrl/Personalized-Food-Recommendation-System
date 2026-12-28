"""
Step 2 — Goal Duration & Realistic Target Weight Module.

Validates that a user's desired weight change is achievable at a safe pace
(0.5-1.0 kg/week), proposes a realistic target when it isn't, and computes a
daily caloric + macro target based on the predicted diet class from Step 1.
"""

from src import config


def compute_bmr(weight_kg: float, height_cm: float, age: int, gender: str) -> float:
    """Mifflin-St Jeor equation."""
    base = 10 * weight_kg + 6.25 * height_cm - 5 * age
    return base + 5 if gender.lower().startswith("m") else base - 161


def compute_tdee(bmr: float, activity_level: str) -> float:
    multiplier = config.ACTIVITY_MULTIPLIERS.get(
        activity_level.strip().title(), config.ACTIVITY_MULTIPLIERS["Moderate"]
    )
    return bmr * multiplier


def validate_duration_months(duration_months: float) -> float:
    if not (config.MIN_DURATION_MONTHS <= duration_months <= config.MAX_DURATION_MONTHS):
        raise ValueError(
            f"Goal duration must be between {config.MIN_DURATION_MONTHS} and "
            f"{config.MAX_DURATION_MONTHS} months (got {duration_months})."
        )
    return duration_months


def evaluate_weight_goal(current_weight_kg: float, target_weight_kg: float, duration_months: float) -> dict:
    """
    Checks whether the requested weight change is safe for the given duration.
    If unsafe, computes the closest realistic target weight achievable at the
    maximum safe rate (1.0 kg/week) instead.
    """
    validate_duration_months(duration_months)
    weeks = duration_months * config.WEEKS_PER_MONTH

    total_change = target_weight_kg - current_weight_kg
    direction = 1 if total_change > 0 else (-1 if total_change < 0 else 0)
    implied_rate = abs(total_change) / weeks

    is_safe = implied_rate <= config.MAX_SAFE_RATE_KG_PER_WEEK

    if is_safe:
        safe_target_weight = target_weight_kg
        achievable_rate = implied_rate
    else:
        max_change = config.MAX_SAFE_RATE_KG_PER_WEEK * weeks
        safe_target_weight = round(current_weight_kg + direction * max_change, 1)
        achievable_rate = config.MAX_SAFE_RATE_KG_PER_WEEK

    return {
        "is_safe": is_safe,
        "direction": "gain" if direction > 0 else ("lose" if direction < 0 else "maintain"),
        "requested_target_weight": target_weight_kg,
        "implied_rate_kg_per_week": round(implied_rate, 3),
        "recommended_target_weight": safe_target_weight,
        "achievable_rate_kg_per_week": round(achievable_rate, 3),
        "duration_weeks": round(weeks, 1),
    }


def compute_daily_caloric_target(tdee: float, weekly_rate_kg: float, direction: str) -> float:
    daily_adjustment = (weekly_rate_kg * config.KCAL_PER_KG_BODY_FAT) / 7
    if direction == "lose":
        return tdee - daily_adjustment
    if direction == "gain":
        return tdee + daily_adjustment
    return tdee


def compute_macro_targets(daily_calories: float, diet_class_name: str, goal: str = None) -> dict:
    split = dict(config.MACRO_SPLITS.get(diet_class_name, config.MACRO_SPLITS["Balanced"]))

    if goal == "Gain Muscle":
        # Shift some calories from fat to protein to support muscle growth,
        # without touching the diet class's own carb/sodium logic. Never drop
        # fat below 15% of daily calories.
        shift = min(0.10, max(0.0, split["fat"] - 0.15))
        split["protein"] += shift
        split["fat"] -= shift

    grams = {
        macro: round((daily_calories * pct) / config.KCAL_PER_G[macro], 1)
        for macro, pct in split.items()
    }
    result = {
        "daily_calories": round(daily_calories, 0),
        "carb_g": grams["carb"],
        "protein_g": grams["protein"],
        "fat_g": grams["fat"],
    }
    if diet_class_name == "Low_Sodium":
        result["sodium_limit_mg"] = config.SODIUM_LIMIT_MG_PER_DAY
    return result


def plan_goal(current_weight_kg, target_weight_kg, height_cm, age, gender,
              activity_level, duration_months, diet_class_name, goal=None, verbose=True) -> dict:
    """Full Step 2 pipeline: safety check -> BMR/TDEE -> calorie target -> macros.

    `goal` is an optional user-selected intent — "Lose Weight", "Gain Muscle",
    or "Maintain Weight". It never overrides the safety-checked rate/direction
    computed from current vs. target weight (that math is unchanged); it only
    shifts the macro split toward more protein when goal is "Gain Muscle".
    Callers that don't pass `goal` (e.g. the CLI) get identical behavior to
    before this parameter was added.
    """
    goal_eval = evaluate_weight_goal(current_weight_kg, target_weight_kg, duration_months)

    bmr = compute_bmr(current_weight_kg, height_cm, age, gender)
    tdee = compute_tdee(bmr, activity_level)

    daily_calories = compute_daily_caloric_target(
        tdee, goal_eval["achievable_rate_kg_per_week"], goal_eval["direction"]
    )
    macros = compute_macro_targets(daily_calories, diet_class_name, goal=goal)

    plan = {**goal_eval, "bmr": round(bmr, 0), "tdee": round(tdee, 0), "goal": goal, **macros}

    if verbose:
        print("\n" + "=" * 70)
        print("STEP 2: GOAL DURATION & TARGET WEIGHT PLAN")
        print("=" * 70)
        if goal:
            print(f"Stated goal: {goal}")
        if not goal_eval["is_safe"]:
            print(
                f"Requested change to {target_weight_kg} kg in "
                f"{duration_months} month(s) implies "
                f"{goal_eval['implied_rate_kg_per_week']} kg/week — UNSAFE "
                f"(max is {config.MAX_SAFE_RATE_KG_PER_WEEK} kg/week)."
            )
            print(f"Suggested realistic target weight: {goal_eval['recommended_target_weight']} kg")
        else:
            print(
                f"Goal is SAFE: {goal_eval['implied_rate_kg_per_week']} kg/week "
                f"to reach {target_weight_kg} kg in {duration_months} month(s)."
            )
        print(f"BMR: {plan['bmr']} kcal/day | TDEE: {plan['tdee']} kcal/day")
        print(f"Daily Caloric Target: {plan['daily_calories']} kcal")
        print(
            f"Macro Targets ({diet_class_name}): "
            f"Carbs {plan['carb_g']}g | Protein {plan['protein_g']}g | Fat {plan['fat_g']}g"
        )
        if "sodium_limit_mg" in plan:
            print(f"Sodium Limit: {plan['sodium_limit_mg']} mg/day")

    return plan


if __name__ == "__main__":
    demo = plan_goal(
        current_weight_kg=90, target_weight_kg=80, height_cm=170, age=30,
        gender="Male", activity_level="Moderate", duration_months=2,
        diet_class_name="Low_Carb",
    )
