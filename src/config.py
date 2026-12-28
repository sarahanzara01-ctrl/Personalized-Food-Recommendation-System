"""
Shared paths, category encodings, and constants for the diet recommendation system.
Centralizing these keeps every module in sync with how the source CSVs were encoded.
"""

import os

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")

USER_ENCODED_CSV = os.path.join(DATA_DIR, "diet_recommendations_encoded.csv")
USER_RAW_CSV = os.path.join(DATA_DIR, "diet_recommendations_dataset(USER).csv")
FOOD_NUTRITION_CSV = os.path.join(DATA_DIR, "food_nutrition.csv")

USER_MODEL_PATH = os.path.join(MODELS_DIR, "best_user_model.pkl")
MEAL_MODEL_PATH = os.path.join(MODELS_DIR, "meal_evaluator_model.pkl")

MEAL_LOG_DB = os.path.join(DATA_DIR, "meal_tracker.db")

os.makedirs(MODELS_DIR, exist_ok=True)

# --------------------------------------------------------------------------
# Category encodings
# These mirror the exact mapping already baked into diet_recommendations_encoded.csv
# (derived by cross-referencing it against the raw/USER CSV row by row).
# --------------------------------------------------------------------------
GENDER_MAP = {"Female": 0, "Male": 1}
DISEASE_TYPE_MAP = {"Diabetes": 0, "Hypertension": 1, "None": 2, "Obesity": 3}
SEVERITY_MAP = {"Mild": 0, "Moderate": 1, "Severe": 2}
ACTIVITY_LEVEL_MAP = {"Active": 0, "Moderate": 1, "Sedentary": 2}
DIETARY_RESTRICTIONS_MAP = {"Low_Sodium": 0, "Low_Sugar": 1, "None": 2}
ALLERGIES_MAP = {"Gluten": 0, "None": 1, "Peanuts": 2}
CUISINE_MAP = {"Chinese": 0, "Indian": 1, "Italian": 2, "Mexican": 3}

DIET_CLASS_MAP = {"Balanced": 0, "Low_Carb": 1, "Low_Sodium": 2}
DIET_CLASS_NAMES = {v: k for k, v in DIET_CLASS_MAP.items()}

MEAL_LABEL_NAMES = {0: "Not Recommended", 1: "Recommended", 2: "Good Choice"}

MEAL_TYPES = ["Breakfast", "Lunch", "Dinner", "Snacks"]

FEATURE_COLUMNS = [
    "Age", "Gender", "Weight_kg", "Height_cm", "BMI", "Disease_Type",
    "Severity", "Physical_Activity_Level", "Daily_Caloric_Intake",
    "Cholesterol_mg/dL", "Blood_Pressure_mmHg", "Glucose_mg/dL",
    "Dietary_Restrictions", "Allergies", "Preferred_Cuisine",
    "Weekly_Exercise_Hours", "Adherence_to_Diet_Plan",
    "Dietary_Nutrient_Imbalance_Score",
]
TARGET_COLUMN = "Diet_Recommendation"

# --------------------------------------------------------------------------
# Weight-goal / calorie constants
# --------------------------------------------------------------------------
KCAL_PER_KG_BODY_FAT = 7700.0   # approx. kcal energy equivalent of 1 kg of body mass
MIN_SAFE_RATE_KG_PER_WEEK = 0.5
MAX_SAFE_RATE_KG_PER_WEEK = 1.0
MIN_DURATION_MONTHS = 1
MAX_DURATION_MONTHS = 4
WEEKS_PER_MONTH = 4.345

ACTIVITY_MULTIPLIERS = {
    "Sedentary": 1.2,
    "Light": 1.375,
    "Moderate": 1.55,
    "Active": 1.725,
    "Very Active": 1.9,
}

# Macro split (carb %, protein %, fat %) per predicted diet class
MACRO_SPLITS = {
    "Balanced": {"carb": 0.50, "protein": 0.20, "fat": 0.30},
    "Low_Carb": {"carb": 0.25, "protein": 0.35, "fat": 0.40},
    "Low_Sodium": {"carb": 0.50, "protein": 0.25, "fat": 0.25},
}
SODIUM_LIMIT_MG_PER_DAY = 2000  # applies specifically to the Low_Sodium class

KCAL_PER_G = {"carb": 4, "protein": 4, "fat": 9}
