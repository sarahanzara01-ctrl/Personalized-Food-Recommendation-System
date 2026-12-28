"""
Streamlit front-end for the ML Personalized Diet Recommendation & Meal Tracking
System. Pure UI layer — all logic lives in src/step1..step6, reused as-is.
"""

from datetime import date

import pandas as pd
import streamlit as st

from src import config
from src.step1_user_classifier import load_user_model, predict_diet_class, run_step1
from src.step2_goal_planner import plan_goal
from src.step3_food_search import search_food
from src.step4_meal_evaluator import evaluate_meal, load_meal_model, run_step4
from src.step5_alternatives import recommend_alternatives
from src.step6_tracker import (
    get_daily_summary,
    get_progress_summary,
    get_user_profile,
    log_meal,
    log_weight_checkin,
    save_user_profile,
)

st.set_page_config(page_title="Diet Recommendation & Tracker", page_icon="🥗", layout="wide")


# --------------------------------------------------------------------------
# Cached model loading (retrains on first run only, then reuses the .pkl)
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading / training models...")
def get_models():
    import os
    if not os.path.exists(config.USER_MODEL_PATH):
        run_step1(verbose=False)
    if not os.path.exists(config.MEAL_MODEL_PATH):
        run_step4(verbose=False)
    user_model, user_model_name, _ = load_user_model()
    meal_model, _, meal_features = load_meal_model()
    return user_model, user_model_name, meal_model, meal_features


user_model, user_model_name, meal_model, meal_features = get_models()

# --------------------------------------------------------------------------
# Sidebar — user identity + quick status
# --------------------------------------------------------------------------
st.sidebar.title("🥗 Diet Tracker")
user_id = st.sidebar.text_input("User ID", value=st.session_state.get("user_id", "demo_user"))
st.session_state["user_id"] = user_id

if st.sidebar.button("Load saved profile"):
    saved = get_user_profile(user_id)
    if saved:
        st.session_state["profile_meta"] = {
            "age": saved["age"], "gender": saved["gender"], "height_cm": saved["height_cm"],
            "weight_kg": saved["current_weight_kg"], "allergy": None,
            "activity_level": saved["activity_level"],
        }
        st.session_state["diet_class_name"] = saved["diet_class"]
        st.session_state["plan"] = {
            "daily_calories": saved["daily_calorie_target"], "carb_g": saved["carb_g"],
            "protein_g": saved["protein_g"], "fat_g": saved["fat_g"],
            "sodium_limit_mg": saved["sodium_limit_mg"],
            "recommended_target_weight": saved["recommended_target_weight_kg"],
            "requested_target_weight_kg": saved["requested_target_weight_kg"],
            "duration_months": saved["duration_months"],
        }
        st.session_state["loaded_goal"] = saved.get("goal") or "Maintain Weight"
        st.sidebar.success(f"Loaded profile for {user_id}.")
    else:
        st.sidebar.warning("No saved profile found for this user ID yet.")

st.sidebar.markdown("---")
if "diet_class_name" in st.session_state:
    st.sidebar.metric("Predicted Diet Class", st.session_state["diet_class_name"])
if "plan" in st.session_state:
    st.sidebar.metric("Daily Calorie Target", f"{st.session_state['plan']['daily_calories']:.0f} kcal")

with st.sidebar.expander("⚙️ Model info"):
    st.write(f"User classifier: **{user_model_name}**")
    if st.button("Retrain models"):
        import os
        # get_models() only retrains if the .pkl files are MISSING — clearing
        # the Streamlit cache alone just reloads the same old file from disk.
        # Delete them here so this button actually forces a fresh retrain.
        for model_path in (config.USER_MODEL_PATH, config.MEAL_MODEL_PATH):
            if os.path.exists(model_path):
                os.remove(model_path)
        get_models.clear()
        st.rerun()

tab1, tab2, tab3, tab4 = st.tabs([
    "1️⃣ Profile & Prediction", "2️⃣ Goal & Targets", "3️⃣ Log a Meal", "4️⃣ Progress Dashboard"
])

# --------------------------------------------------------------------------
# TAB 1 — Profile & Diet-Class Prediction (Step 1)
# --------------------------------------------------------------------------
with tab1:
    st.header("User Profile")
    st.caption(
        "Only a few of these actually change your result: **Medical Condition** drives your "
        "predicted diet class, and **Allergies** drives which foods get hard-blocked later. "
        "Everything under “Additional details” is extra context the model was trained with "
        "but won't change your outcome much — sensible defaults are pre-filled."
    )
    with st.form("profile_form"):
        c1, c2 = st.columns(2)
        with c1:
            age = st.number_input("Age", 1, 120, 30)
            gender_name = st.selectbox("Gender", list(config.GENDER_MAP))
            weight_kg = st.number_input("Current Weight (kg)", 20.0, 300.0, 70.0)
            height_cm = st.number_input("Height (cm)", 100.0, 250.0, 170.0)
        with c2:
            disease_options = list(config.DISEASE_TYPE_MAP)
            disease_name = st.selectbox(
                "Medical Condition", disease_options, index=disease_options.index("None"),
                help="This is what mainly determines your predicted diet class.",
            )
            activity_name = st.selectbox("Physical Activity Level", list(config.ACTIVITY_LEVEL_MAP))
            allergy_options = list(config.ALLERGIES_MAP)
            allergy_name = st.selectbox(
                "Allergies", allergy_options, index=allergy_options.index("None"),
                help="Foods matching this allergy are always logged as Not Recommended.",
            )

        with st.expander("Additional details (optional — used by the ML model, doesn't change your diet class)"):
            e1, e2, e3 = st.columns(3)
            with e1:
                severity_name = st.selectbox("Severity", list(config.SEVERITY_MAP))
                restriction_options = list(config.DIETARY_RESTRICTIONS_MAP)
                restriction_name = st.selectbox(
                    "Existing Dietary Restrictions", restriction_options,
                    index=restriction_options.index("None"),
                )
                cuisine_name = st.selectbox("Preferred Cuisine", list(config.CUISINE_MAP))
            with e2:
                daily_caloric_intake = st.number_input("Current Daily Caloric Intake (kcal)", 500.0, 8000.0, 2200.0)
                cholesterol = st.number_input("Cholesterol (mg/dL)", 50.0, 500.0, 180.0)
                blood_pressure = st.number_input("Blood Pressure (systolic, mmHg)", 70.0, 250.0, 120.0)
            with e3:
                glucose = st.number_input("Glucose (mg/dL)", 40.0, 400.0, 100.0)
                weekly_exercise_hours = st.number_input("Weekly Exercise Hours", 0.0, 40.0, 3.0)
                adherence = st.number_input("Adherence to Diet Plan (0-100)", 0.0, 100.0, 70.0)
                imbalance_score = st.number_input("Dietary Nutrient Imbalance Score (0-10)", 0.0, 10.0, 2.0)

        submitted = st.form_submit_button("Predict My Diet Class", type="primary")

    if submitted:
        bmi = round(weight_kg / ((height_cm / 100) ** 2), 1)
        feature_row = {
            "Age": age, "Gender": config.GENDER_MAP[gender_name], "Weight_kg": weight_kg,
            "Height_cm": height_cm, "BMI": bmi, "Disease_Type": config.DISEASE_TYPE_MAP[disease_name],
            "Severity": config.SEVERITY_MAP[severity_name],
            "Physical_Activity_Level": config.ACTIVITY_LEVEL_MAP[activity_name],
            "Daily_Caloric_Intake": daily_caloric_intake, "Cholesterol_mg/dL": cholesterol,
            "Blood_Pressure_mmHg": blood_pressure, "Glucose_mg/dL": glucose,
            "Dietary_Restrictions": config.DIETARY_RESTRICTIONS_MAP[restriction_name],
            "Allergies": config.ALLERGIES_MAP[allergy_name], "Preferred_Cuisine": config.CUISINE_MAP[cuisine_name],
            "Weekly_Exercise_Hours": weekly_exercise_hours, "Adherence_to_Diet_Plan": adherence,
            "Dietary_Nutrient_Imbalance_Score": imbalance_score,
        }
        _, diet_class_name = predict_diet_class(user_model, feature_row)

        st.session_state["diet_class_name"] = diet_class_name
        st.session_state["profile_meta"] = {
            "age": age, "gender": gender_name, "height_cm": height_cm, "weight_kg": weight_kg,
            "allergy": allergy_name, "activity_level": activity_name,
        }
        st.session_state.pop("plan", None)  # goal plan is now stale
        st.success(f"Predicted Diet Class: **{diet_class_name}**  (BMI: {bmi})")

    if "diet_class_name" in st.session_state and not submitted:
        st.info(f"Current prediction: **{st.session_state['diet_class_name']}**. Resubmit the form to update it.")

# --------------------------------------------------------------------------
# TAB 2 — Goal Duration & Target Weight (Step 2)
# --------------------------------------------------------------------------
with tab2:
    st.header("Weight Goal & Daily Targets")
    if "profile_meta" not in st.session_state:
        st.warning("Complete Tab 1 (Profile & Prediction) first.")
    else:
        pm = st.session_state["profile_meta"]
        diet_class_name = st.session_state["diet_class_name"]

        GOAL_OPTIONS = ["Maintain Weight", "Lose Weight", "Gain Muscle"]
        default_goal = st.session_state.get("loaded_goal", "Maintain Weight")
        goal_index = GOAL_OPTIONS.index(default_goal) if default_goal in GOAL_OPTIONS else 0
        goal_choice = st.selectbox(
            "Your Goal", GOAL_OPTIONS, index=goal_index,
            help="Sets a sensible target-weight suggestion below, and boosts protein for Gain Muscle.",
        )

        goal_suggested_target = {
            "Maintain Weight": pm["weight_kg"],
            "Lose Weight": round(max(20.0, pm["weight_kg"] - 5), 1),
            "Gain Muscle": round(min(300.0, pm["weight_kg"] + 3), 1),
        }[goal_choice]

        c1, c2 = st.columns(2)
        target_weight = c1.number_input(
            "Desired Target Weight (kg)", 20.0, 300.0, goal_suggested_target,
            key=f"target_weight_{goal_choice}",
        )
        duration_months = c2.slider(
            "Goal Duration (months)", config.MIN_DURATION_MONTHS, config.MAX_DURATION_MONTHS, 2
        )

        if goal_choice == "Lose Weight" and target_weight >= pm["weight_kg"]:
            st.info("Goal is **Lose Weight**, but the target is at or above your current weight — adjust it if that's not intended.")
        elif goal_choice == "Gain Muscle" and target_weight <= pm["weight_kg"]:
            st.info("Goal is **Gain Muscle**, but the target is at or below your current weight — adjust it if that's not intended.")
        elif goal_choice == "Maintain Weight" and abs(target_weight - pm["weight_kg"]) > 0.5:
            st.info("Goal is **Maintain Weight** — target weight is usually set to your current weight.")

        if st.button("Compute Plan", type="primary"):
            plan = plan_goal(
                current_weight_kg=pm["weight_kg"], target_weight_kg=target_weight,
                height_cm=pm["height_cm"], age=pm["age"], gender=pm["gender"],
                activity_level=pm["activity_level"], duration_months=duration_months,
                diet_class_name=diet_class_name, goal=goal_choice, verbose=False,
            )
            plan["requested_target_weight_kg"] = target_weight
            plan["duration_months"] = duration_months
            st.session_state["plan"] = plan
            st.session_state["loaded_goal"] = goal_choice

            save_user_profile(user_id, {
                "age": pm["age"], "gender": pm["gender"], "height_cm": pm["height_cm"],
                "current_weight_kg": pm["weight_kg"], "requested_target_weight_kg": target_weight,
                "recommended_target_weight_kg": plan["recommended_target_weight"],
                "activity_level": pm["activity_level"], "duration_months": duration_months,
                "start_date": date.today().isoformat(), "diet_class": diet_class_name,
                "daily_calorie_target": plan["daily_calories"], "carb_g": plan["carb_g"],
                "protein_g": plan["protein_g"], "fat_g": plan["fat_g"],
                "sodium_limit_mg": plan.get("sodium_limit_mg"),
                "goal": goal_choice,
            })

        if "plan" in st.session_state:
            plan = st.session_state["plan"]
            if plan.get("goal"):
                st.caption(f"Goal: **{plan['goal']}**")
            if not plan["is_safe"]:
                st.warning(
                    f"Requested rate was {plan['implied_rate_kg_per_week']} kg/week — unsafe. "
                    f"Realistic target: **{plan['recommended_target_weight']} kg** "
                    f"at {plan['achievable_rate_kg_per_week']} kg/week."
                )
            else:
                st.success(f"Goal is safe: {plan['implied_rate_kg_per_week']} kg/week.")

            m1, m2, m3 = st.columns(3)
            m1.metric("BMR", f"{plan['bmr']:.0f} kcal")
            m2.metric("TDEE", f"{plan['tdee']:.0f} kcal")
            m3.metric("Daily Calorie Target", f"{plan['daily_calories']:.0f} kcal")

            m4, m5, m6 = st.columns(3)
            m4.metric("Carbs", f"{plan['carb_g']} g")
            m5.metric("Protein", f"{plan['protein_g']} g")
            m6.metric("Fat", f"{plan['fat_g']} g")
            if "sodium_limit_mg" in plan:
                st.metric("Sodium Limit", f"{plan['sodium_limit_mg']} mg/day")

# --------------------------------------------------------------------------
# TAB 3 — Food Search, Meal Evaluation & Alternatives (Steps 3-5)
# --------------------------------------------------------------------------
with tab3:
    st.header("Log a Meal")
    if "plan" not in st.session_state:
        st.warning("Complete Tab 1 and Tab 2 first.")
    else:
        diet_class_name = st.session_state["diet_class_name"]
        allergy_name = st.session_state["profile_meta"]["allergy"]
        daily_calorie_target = st.session_state["plan"]["daily_calories"]

        meal_type = st.segmented_control(
            "Which meal is this?", config.MEAL_TYPES, default=config.MEAL_TYPES[0], key="meal_type_picker"
        ) or config.MEAL_TYPES[0]

        keyword = st.text_input("Search for a food item", key="food_keyword")
        if st.button("Search"):
            st.session_state["search_results"] = search_food(keyword)
            st.session_state.pop("eval_result", None)

        results = st.session_state.get("search_results")

        if results is not None and results.empty and keyword:
            st.error("Food item not found in dataset.")
            st.write("Meal will be logged as **Not Recommended (0)**. Here are diet-appropriate picks instead:")
            for i, s in enumerate(recommend_alternatives(diet_class_name, allergy_name, daily_calorie_target)):
                cA, cB = st.columns([4, 1])
                cA.write(f"**{s['display']}** — {s['reason']}")
                if cB.button("Log this instead", key=f"nf_alt_{i}"):
                    log_meal(user_id, s["food_name"], s["portion_g"], s["calories"], 2, diet_class_name, meal_type)
                    st.success(f"Logged {s['display']}.")

            portion_unmatched = st.number_input("Portion size of unmatched item (g)", 1.0, 2000.0, 100.0)
            if st.button("Log unmatched item as Not Recommended"):
                log_meal(user_id, f"Unknown item: {keyword}", portion_unmatched, None, 0, diet_class_name, meal_type)
                st.success("Logged.")

        elif results is not None and not results.empty:
            options = {
                f"{row['food_name']} ({row['Caloric_Value']} kcal/100g)"
                + (f" — {row['food_name_bengali']}" if row["food_name_bengali"] else ""): idx
                for idx, row in results.iterrows()
            }
            choice_label = st.selectbox(f"{len(results)} match(es) found — pick the exact item", list(options))
            selected_idx = options[choice_label]
            food_row = results.loc[selected_idx]

            portion_g = st.number_input("Portion size eaten (g)", 1.0, 2000.0, 100.0, key="portion_input")

            if st.button("Evaluate Meal", type="primary"):
                calories = round(food_row["Caloric_Value"] * portion_g / 100, 0)
                label, label_name, conflict = evaluate_meal(
                    food_row, diet_class_name, allergy_name, model=meal_model, feature_columns=meal_features
                )
                st.session_state["eval_result"] = {
                    "food_row": food_row, "portion_g": portion_g, "calories": calories,
                    "label": label, "label_name": label_name, "conflict": conflict,
                }

            ev = st.session_state.get("eval_result")
            if ev is not None:
                color = {0: "red", 1: "orange", 2: "green"}[ev["label"]]
                st.markdown(
                    f"### {ev['portion_g']:.0f}g {ev['food_row']['food_name']} "
                    f"(~{ev['calories']:.0f} kcal) — :{color}[{ev['label_name']}]"
                )
                if ev["conflict"]:
                    st.warning(f"⚠️ Conflicts with your **{allergy_name}** allergy.")

                if st.button("Log This Meal"):
                    log_meal(user_id, ev["food_row"]["food_name"], ev["portion_g"], ev["calories"],
                              ev["label"], diet_class_name, meal_type)
                    st.success("Meal logged.")

                if ev["label"] == 0:
                    st.write("**Suggested alternatives:**")
                    alts = recommend_alternatives(
                        diet_class_name, allergy_name, daily_calorie_target,
                        exclude_food_name=ev["food_row"]["food_name"],
                    )
                    for i, s in enumerate(alts):
                        cA, cB = st.columns([4, 1])
                        cA.write(f"{s['display']} — {s['reason']}")
                        if cB.button("Log this instead", key=f"alt_{i}"):
                            log_meal(user_id, s["food_name"], s["portion_g"], s["calories"], 2, diet_class_name, meal_type)
                            st.success(f"Logged {s['display']}.")

# --------------------------------------------------------------------------
# TAB 4 — Daily Summary & Progress (Step 6)
# --------------------------------------------------------------------------
with tab4:
    st.header("Progress Dashboard")

    dcol, mcol = st.columns([2, 3])
    log_date = dcol.date_input("Date", value=date.today())
    meal_filter = mcol.segmented_control(
        "Filter by meal", ["All"] + config.MEAL_TYPES, default="All", key="tracker_meal_filter"
    ) or "All"

    summary = get_daily_summary(user_id, log_date.isoformat())
    meals = summary["meals"]
    if meal_filter != "All":
        meals = [m for m in meals if (m.get("meal_type") or "Snacks") == meal_filter]

    if meals:
        df = pd.DataFrame(meals)[
            ["log_time", "meal_type", "food_name", "portion_g", "calories", "evaluation_label"]
        ]
        df.columns = ["Time", "Meal", "Food", "Portion (g)", "Calories", "Evaluation"]
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.info(f"No {meal_filter.lower() if meal_filter != 'All' else ''} meals logged for this date yet.".replace("  ", " "))

    filtered_total_calories = sum(m["calories"] or 0 for m in meals)
    filtered_score_counts = {0: 0, 1: 0, 2: 0}
    for m in meals:
        filtered_score_counts[m["evaluation_score"]] += 1

    c1, c2, c3 = st.columns(3)
    c1.metric(f"Total Calories{'' if meal_filter == 'All' else f' ({meal_filter})'}", f"{filtered_total_calories:.0f}")
    if meal_filter == "All" and summary["daily_calorie_target"]:
        c2.metric("Target", f"{summary['daily_calorie_target']:.0f}")
        c3.metric("Remaining", f"{summary['calories_remaining']:.0f}")

    cc1, cc2 = st.columns(2)
    with cc1:
        sc = filtered_score_counts
        st.caption("Meals by evaluation" + ("" if meal_filter == "All" else f" ({meal_filter})"))
        st.bar_chart(pd.DataFrame({
            "Meals": [sc[0], sc[1], sc[2]]
        }, index=["Not Recommended", "Recommended", "Good Choice"]))
    with cc2:
        st.caption("Calories by meal (Breakfast/Lunch/Dinner/Snacks)")
        cbmt = summary["calories_by_meal_type"]
        st.bar_chart(pd.DataFrame({"Calories": [cbmt[m] for m in config.MEAL_TYPES]}, index=config.MEAL_TYPES))

    st.markdown("---")
    st.subheader("Weight Goal Progress")

    with st.form("checkin_form"):
        checkin_weight = st.number_input("Log today's weight (kg)", 20.0, 300.0, step=0.1)
        if st.form_submit_button("Log Weight Check-in"):
            log_weight_checkin(user_id, checkin_weight)
            st.success("Weight logged.")

    progress = get_progress_summary(user_id)
    if "error" in progress:
        st.info(progress["error"])
    else:
        p1, p2, p3 = st.columns(3)
        p1.metric("Latest Weight", f"{progress['latest_weight_kg']} kg",
                   delta=round(progress["latest_weight_kg"] - progress["start_weight_kg"], 1))
        p2.metric("Target Weight", f"{progress['target_weight_kg']} kg")
        p3.metric("Expected at This Point", f"{progress['expected_weight_kg']} kg")

        st.progress(min(1.0, progress["percent_time_elapsed"] / 100))
        st.write(
            f"Day {progress['days_elapsed']} of {progress['duration_days']} "
            f"({progress['percent_time_elapsed']}% elapsed) — goal ends {progress['end_date']}"
        )
        st.write(f"Goal progress: **{progress['percent_goal_achieved']}%**")
        if progress["on_track"]:
            st.success("On track ✅")
        else:
            st.warning("Off track — consider adjusting intake/activity ⚠️")
