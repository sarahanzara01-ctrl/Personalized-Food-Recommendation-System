"""
ML Personalized Diet Recommendation & Meal Tracking System — Interactive CLI.

Wires together all six modules:
  1. src.step1_user_classifier — predicts the user's diet class
  2. src.step2_goal_planner    — safe weight goal + calorie/macro targets
  3. src.step3_food_search     — food lookup & selection
  4. src.step4_meal_evaluator  — meal suitability scoring (0/1/2)
  5. src.step5_alternatives    — replacement suggestions for bad meals
  6. src.step6_tracker         — SQLite meal log & progress tracking
"""

import os
import sys
from datetime import date

from src import config
from src.step1_user_classifier import load_user_model, predict_diet_class, run_step1
from src.step2_goal_planner import plan_goal
from src.step3_food_search import interactive_food_selection
from src.step4_meal_evaluator import evaluate_meal, load_meal_model, run_step4
from src.step6_tracker import (
    log_meal,
    log_weight_checkin,
    print_daily_summary,
    print_progress_summary,
    save_user_profile,
)
from src.step5_alternatives import recommend_alternatives


# --------------------------------------------------------------------------
# Small input helpers
# --------------------------------------------------------------------------
def ask(msg, default=None, cast=str):
    suffix = f" [{default}]" if default is not None else ""
    while True:
        raw = input(f"{msg}{suffix}: ").strip()
        if not raw and default is not None:
            return default
        if not raw:
            print("This field is required.")
            continue
        try:
            return cast(raw)
        except ValueError:
            print(f"Please enter a valid {cast.__name__}.")


def ask_choice(msg, options_map: dict, default=None):
    options = list(options_map.keys())
    suffix = f" [{default}]" if default else ""
    while True:
        print(f"{msg} Options: {', '.join(options)}")
        raw = input(f"> {suffix}: ").strip()
        if not raw and default:
            raw = default
        for opt in options:
            if raw.lower() == opt.lower():
                return opt, options_map[opt]
        print("Invalid option, please pick exactly one of the listed values.")


def ask_yes_no(msg, default="n"):
    raw = input(f"{msg} (y/n) [{default}]: ").strip().lower()
    return (raw or default).startswith("y")


# --------------------------------------------------------------------------
# Startup: ensure both ML models are trained
# --------------------------------------------------------------------------
def ensure_models():
    print("Preparing models (training if this is the first run)...")
    if not os.path.exists(config.USER_MODEL_PATH):
        run_step1()
    if not os.path.exists(config.MEAL_MODEL_PATH):
        run_step4()
    user_model, user_model_name, user_features = load_user_model()
    meal_model, meal_thresholds, meal_features = load_meal_model()
    print(f"User classifier ready ({user_model_name}). Meal evaluator ready.")
    return user_model, meal_model, meal_features


# --------------------------------------------------------------------------
# Step 1 + profile collection
# --------------------------------------------------------------------------
def collect_user_profile_and_predict(user_model):
    print("\n" + "=" * 70)
    print("USER PROFILE")
    print("=" * 70)

    age = ask("Age", default=30, cast=int)
    gender_name, gender_val = ask_choice("Gender:", config.GENDER_MAP, default="Male")
    weight_kg = ask("Current Weight (kg)", default=70.0, cast=float)
    height_cm = ask("Height (cm)", default=170.0, cast=float)
    bmi = round(weight_kg / ((height_cm / 100) ** 2), 1)
    print(f"Computed BMI: {bmi}")

    disease_name, disease_val = ask_choice("Medical Condition:", config.DISEASE_TYPE_MAP, default="None")
    severity_name, severity_val = ask_choice("Severity:", config.SEVERITY_MAP, default="Mild")
    activity_name, activity_val = ask_choice(
        "Physical Activity Level:", config.ACTIVITY_LEVEL_MAP, default="Moderate"
    )
    restriction_name, restriction_val = ask_choice(
        "Existing Dietary Restrictions:", config.DIETARY_RESTRICTIONS_MAP, default="None"
    )
    allergy_name, allergy_val = ask_choice("Allergies:", config.ALLERGIES_MAP, default="None")
    cuisine_name, cuisine_val = ask_choice("Preferred Cuisine:", config.CUISINE_MAP, default="Indian")

    daily_caloric_intake = ask("Current Typical Daily Caloric Intake (kcal)", default=2200.0, cast=float)
    cholesterol = ask("Cholesterol (mg/dL)", default=180.0, cast=float)
    blood_pressure = ask("Blood Pressure (mmHg, systolic)", default=120.0, cast=float)
    glucose = ask("Glucose (mg/dL)", default=100.0, cast=float)
    weekly_exercise_hours = ask("Weekly Exercise Hours", default=3.0, cast=float)
    adherence = ask("Adherence to Diet Plan (0-100)", default=70.0, cast=float)
    imbalance_score = ask("Dietary Nutrient Imbalance Score (0-10, 0=none)", default=2.0, cast=float)

    feature_row = {
        "Age": age, "Gender": gender_val, "Weight_kg": weight_kg, "Height_cm": height_cm,
        "BMI": bmi, "Disease_Type": disease_val, "Severity": severity_val,
        "Physical_Activity_Level": activity_val, "Daily_Caloric_Intake": daily_caloric_intake,
        "Cholesterol_mg/dL": cholesterol, "Blood_Pressure_mmHg": blood_pressure,
        "Glucose_mg/dL": glucose, "Dietary_Restrictions": restriction_val,
        "Allergies": allergy_val, "Preferred_Cuisine": cuisine_val,
        "Weekly_Exercise_Hours": weekly_exercise_hours, "Adherence_to_Diet_Plan": adherence,
        "Dietary_Nutrient_Imbalance_Score": imbalance_score,
    }

    diet_class_id, diet_class_name = predict_diet_class(user_model, feature_row)
    print(f"\n>>> Predicted Diet Class: {diet_class_name} <<<")

    profile_meta = {
        "age": age, "gender": gender_name, "height_cm": height_cm,
        "weight_kg": weight_kg, "allergy": allergy_name, "activity_level": activity_name,
    }
    return diet_class_name, profile_meta


# --------------------------------------------------------------------------
# Step 2
# --------------------------------------------------------------------------
def collect_goal_and_plan(diet_class_name, profile_meta):
    print("\n" + "=" * 70)
    print("WEIGHT GOAL")
    print("=" * 70)
    target_weight = ask("Desired Target Weight (kg)", cast=float)
    while True:
        duration_months = ask(
            f"Goal Duration in months ({config.MIN_DURATION_MONTHS}-{config.MAX_DURATION_MONTHS})",
            default=2, cast=float,
        )
        if config.MIN_DURATION_MONTHS <= duration_months <= config.MAX_DURATION_MONTHS:
            break
        print(f"Duration must be between {config.MIN_DURATION_MONTHS} and {config.MAX_DURATION_MONTHS} months.")

    plan = plan_goal(
        current_weight_kg=profile_meta["weight_kg"],
        target_weight_kg=target_weight,
        height_cm=profile_meta["height_cm"],
        age=profile_meta["age"],
        gender=profile_meta["gender"],
        activity_level=profile_meta["activity_level"],
        duration_months=duration_months,
        diet_class_name=diet_class_name,
    )
    plan["requested_target_weight_kg"] = target_weight
    plan["duration_months"] = duration_months
    return plan


# --------------------------------------------------------------------------
# Steps 3-5 combined: one meal at a time
# --------------------------------------------------------------------------
def handle_one_meal(user_id, diet_class_name, allergy_name, daily_calorie_target, meal_model, meal_features):
    meal_type, _ = ask_choice(
        "Which meal is this:", {m: m for m in config.MEAL_TYPES}, default="Snacks"
    )

    status, food_row = interactive_food_selection()
    if status == "quit":
        return False  # user chose to stop searching

    if status == "not_found":
        # No match at all -> auto-classify as Not Recommended per spec.
        print("Meal automatically classified as: Not Recommended (0)")
        portion_g = ask("Portion size logged (g)", default=100.0, cast=float)
        log_meal(user_id, "Unknown / unmatched item", portion_g, None, 0, diet_class_name, meal_type)
        print("\nSince this item isn't in our database, here are diet-appropriate picks instead:")
        for s in recommend_alternatives(diet_class_name, allergy_name, daily_calorie_target):
            print(f"  - {s['display']}")
        return True

    portion_g = ask("Portion size eaten (g)", default=100.0, cast=float)
    calories = round(food_row["Caloric_Value"] * portion_g / 100, 0)

    label, label_name, conflict = evaluate_meal(
        food_row, diet_class_name, allergy_name, model=meal_model, feature_columns=meal_features
    )

    print(f"\n{portion_g}g {food_row['food_name']}  (~{calories:.0f} kcal)")
    print(f"Evaluation: {label} - {label_name}")
    if conflict:
        print(f"WARNING: this item conflicts with your {allergy_name} allergy.")

    if label == 0:
        print("Suggested alternatives:")
        for s in recommend_alternatives(
            diet_class_name, allergy_name, daily_calorie_target, exclude_food_name=food_row["food_name"]
        ):
            print(f"  - {s['display']} ({s['reason']})")

    log_meal(user_id, food_row["food_name"], portion_g, calories, label, diet_class_name, meal_type)
    return True


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    print("=" * 70)
    print("ML PERSONALIZED DIET RECOMMENDATION & MEAL TRACKING SYSTEM")
    print("=" * 70)

    user_model, meal_model, meal_features = ensure_models()

    user_id = ask("Enter a user ID / name to track your profile", default="demo_user")

    diet_class_name, profile_meta = collect_user_profile_and_predict(user_model)
    plan = collect_goal_and_plan(diet_class_name, profile_meta)

    save_user_profile(user_id, {
        "age": profile_meta["age"], "gender": profile_meta["gender"],
        "height_cm": profile_meta["height_cm"], "current_weight_kg": profile_meta["weight_kg"],
        "requested_target_weight_kg": plan["requested_target_weight_kg"],
        "recommended_target_weight_kg": plan["recommended_target_weight"],
        "activity_level": profile_meta["activity_level"], "duration_months": plan["duration_months"],
        "start_date": date.today().isoformat(), "diet_class": diet_class_name,
        "daily_calorie_target": plan["daily_calories"], "carb_g": plan["carb_g"],
        "protein_g": plan["protein_g"], "fat_g": plan["fat_g"],
        "sodium_limit_mg": plan.get("sodium_limit_mg"),
    })

    print("\n" + "=" * 70)
    print("MEAL LOGGING (type 'q' at any food search prompt to stop)")
    print("=" * 70)
    while True:
        kept_going = handle_one_meal(
            user_id, diet_class_name, profile_meta["allergy"], plan["daily_calories"],
            meal_model, meal_features,
        )
        if not kept_going:
            break
        if not ask_yes_no("Log another meal?", default="y"):
            break

    if ask_yes_no("\nLog today's weight check-in?", default="n"):
        w = ask("Current weight (kg)", cast=float)
        log_weight_checkin(user_id, w)

    print_daily_summary(user_id)
    print_progress_summary(user_id)
    print("\nDone. Run again anytime — your profile and logs are saved in data/meal_tracker.db")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nExiting.")
        sys.exit(0)
