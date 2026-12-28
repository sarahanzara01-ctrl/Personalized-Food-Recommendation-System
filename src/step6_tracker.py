"""
Step 6 — Meal Logger & Daily Progress Tracker.

Persists user goal profiles, individual meal log entries (with numeric
evaluation scores 0/1/2 and portion sizes), and weight check-ins to a local
SQLite database so progress toward the weight goal can be tracked over the
selected 1-4 month duration.
"""

import sqlite3
from datetime import date, datetime, timedelta

from src import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    user_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    age INTEGER, gender TEXT, height_cm REAL,
    current_weight_kg REAL, requested_target_weight_kg REAL,
    recommended_target_weight_kg REAL, activity_level TEXT,
    duration_months REAL, start_date TEXT,
    diet_class TEXT, daily_calorie_target REAL,
    carb_g REAL, protein_g REAL, fat_g REAL, sodium_limit_mg REAL,
    goal TEXT
);

CREATE TABLE IF NOT EXISTS meal_logs (
    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    log_date TEXT NOT NULL,
    log_time TEXT NOT NULL,
    meal_type TEXT NOT NULL DEFAULT 'Snacks',
    food_name TEXT NOT NULL,
    portion_g REAL NOT NULL,
    calories REAL,
    evaluation_score INTEGER NOT NULL,
    evaluation_label TEXT NOT NULL,
    diet_class TEXT,
    FOREIGN KEY(user_id) REFERENCES users(user_id)
);

CREATE TABLE IF NOT EXISTS weight_checkins (
    checkin_id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    checkin_date TEXT NOT NULL,
    weight_kg REAL NOT NULL,
    FOREIGN KEY(user_id) REFERENCES users(user_id)
);
"""


def get_connection():
    conn = sqlite3.connect(config.MEAL_LOG_DB)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_connection()
    conn.executescript(SCHEMA)
    # Lightweight migration for DBs created before a column existed —
    # CREATE TABLE IF NOT EXISTS alone won't add columns to an existing table.
    existing_cols = {row[1] for row in conn.execute("PRAGMA table_info(users)").fetchall()}
    if "goal" not in existing_cols:
        conn.execute("ALTER TABLE users ADD COLUMN goal TEXT")
    conn.commit()
    conn.close()


def save_user_profile(user_id: str, profile: dict):
    init_db()
    conn = get_connection()
    conn.execute(
        """
        INSERT INTO users (
            user_id, created_at, age, gender, height_cm, current_weight_kg,
            requested_target_weight_kg, recommended_target_weight_kg,
            activity_level, duration_months, start_date, diet_class,
            daily_calorie_target, carb_g, protein_g, fat_g, sodium_limit_mg, goal
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(user_id) DO UPDATE SET
            age=excluded.age, gender=excluded.gender, height_cm=excluded.height_cm,
            current_weight_kg=excluded.current_weight_kg,
            requested_target_weight_kg=excluded.requested_target_weight_kg,
            recommended_target_weight_kg=excluded.recommended_target_weight_kg,
            activity_level=excluded.activity_level, duration_months=excluded.duration_months,
            start_date=excluded.start_date, diet_class=excluded.diet_class,
            daily_calorie_target=excluded.daily_calorie_target,
            carb_g=excluded.carb_g, protein_g=excluded.protein_g, fat_g=excluded.fat_g,
            sodium_limit_mg=excluded.sodium_limit_mg, goal=excluded.goal
        """,
        (
            user_id, datetime.now().isoformat(timespec="seconds"),
            profile.get("age"), profile.get("gender"), profile.get("height_cm"),
            profile.get("current_weight_kg"), profile.get("requested_target_weight_kg"),
            profile.get("recommended_target_weight_kg"), profile.get("activity_level"),
            profile.get("duration_months"), profile.get("start_date", date.today().isoformat()),
            profile.get("diet_class"), profile.get("daily_calorie_target"),
            profile.get("carb_g"), profile.get("protein_g"), profile.get("fat_g"),
            profile.get("sodium_limit_mg"), profile.get("goal"),
        ),
    )
    conn.commit()
    conn.close()


def get_user_profile(user_id: str):
    init_db()
    conn = get_connection()
    row = conn.execute("SELECT * FROM users WHERE user_id = ?", (user_id,)).fetchone()
    conn.close()
    return dict(row) if row else None


def log_meal(user_id: str, food_name: str, portion_g: float, calories: float,
             evaluation_score: int, diet_class: str, meal_type: str = "Snacks", log_date: str = None):
    init_db()
    conn = get_connection()
    now = datetime.now()
    conn.execute(
        """
        INSERT INTO meal_logs (user_id, log_date, log_time, meal_type, food_name, portion_g,
                                calories, evaluation_score, evaluation_label, diet_class)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            user_id, log_date or now.date().isoformat(), now.time().isoformat(timespec="seconds"),
            meal_type, food_name, portion_g, calories, evaluation_score,
            config.MEAL_LABEL_NAMES[evaluation_score], diet_class,
        ),
    )
    conn.commit()
    conn.close()


def log_weight_checkin(user_id: str, weight_kg: float, checkin_date: str = None):
    init_db()
    conn = get_connection()
    conn.execute(
        "INSERT INTO weight_checkins (user_id, checkin_date, weight_kg) VALUES (?, ?, ?)",
        (user_id, checkin_date or date.today().isoformat(), weight_kg),
    )
    conn.commit()
    conn.close()


def get_daily_summary(user_id: str, log_date: str = None) -> dict:
    init_db()
    log_date = log_date or date.today().isoformat()
    conn = get_connection()
    rows = conn.execute(
        "SELECT * FROM meal_logs WHERE user_id = ? AND log_date = ? ORDER BY log_time",
        (user_id, log_date),
    ).fetchall()
    conn.close()

    meals = [dict(r) for r in rows]
    total_calories = sum(m["calories"] or 0 for m in meals)
    score_counts = {0: 0, 1: 0, 2: 0}
    for m in meals:
        score_counts[m["evaluation_score"]] += 1

    calories_by_meal_type = {mt: 0.0 for mt in config.MEAL_TYPES}
    for m in meals:
        mt = m.get("meal_type") or "Snacks"
        calories_by_meal_type[mt] = calories_by_meal_type.get(mt, 0.0) + (m["calories"] or 0)

    profile = get_user_profile(user_id)
    target = profile["daily_calorie_target"] if profile else None

    return {
        "date": log_date,
        "meals": meals,
        "meal_count": len(meals),
        "total_calories": total_calories,
        "score_counts": score_counts,
        "calories_by_meal_type": calories_by_meal_type,
        "daily_calorie_target": target,
        "calories_remaining": (target - total_calories) if target is not None else None,
    }


def get_progress_summary(user_id: str) -> dict:
    profile = get_user_profile(user_id)
    if not profile:
        return {"error": "No profile found for this user."}

    conn = get_connection()
    checkins = conn.execute(
        "SELECT * FROM weight_checkins WHERE user_id = ? ORDER BY checkin_date",
        (user_id,),
    ).fetchall()
    conn.close()
    checkins = [dict(r) for r in checkins]

    start_weight = profile["current_weight_kg"]
    target_weight = profile["recommended_target_weight_kg"] or profile["requested_target_weight_kg"]
    start_date = datetime.fromisoformat(profile["start_date"]).date()
    duration_days = round(profile["duration_months"] * config.WEEKS_PER_MONTH * 7)
    end_date = start_date + timedelta(days=duration_days)

    days_elapsed = (date.today() - start_date).days
    days_elapsed = max(0, min(days_elapsed, duration_days))
    fraction_elapsed = days_elapsed / duration_days if duration_days else 0

    expected_weight = start_weight + (target_weight - start_weight) * fraction_elapsed
    latest_weight = checkins[-1]["weight_kg"] if checkins else start_weight

    total_planned_change = target_weight - start_weight
    actual_change = latest_weight - start_weight

    return {
        "start_weight_kg": start_weight,
        "target_weight_kg": target_weight,
        "latest_weight_kg": latest_weight,
        "expected_weight_kg": round(expected_weight, 1),
        "days_elapsed": days_elapsed,
        "duration_days": duration_days,
        "percent_time_elapsed": round(fraction_elapsed * 100, 1),
        "percent_goal_achieved": round(
            (actual_change / total_planned_change * 100) if total_planned_change else 0, 1
        ),
        "on_track": abs(latest_weight - expected_weight) <= 1.0,
        "end_date": end_date.isoformat(),
        "checkins_logged": len(checkins),
    }


def print_daily_summary(user_id: str, log_date: str = None):
    s = get_daily_summary(user_id, log_date)
    print(f"\n--- Daily Summary ({s['date']}) ---")
    print(f"Meals logged: {s['meal_count']}")
    for m in s["meals"]:
        mt = f"{m.get('meal_type', 'Snacks')}: "
        print(f"  {mt}[{m['evaluation_label']}] {m['portion_g']}g {m['food_name']} "
              f"(~{m['calories']:.0f} kcal)" if m["calories"] is not None else
              f"  {mt}[{m['evaluation_label']}] {m['portion_g']}g {m['food_name']}")
    print(f"Total calories: {s['total_calories']:.0f}"
          + (f" / target {s['daily_calorie_target']:.0f} "
             f"(remaining {s['calories_remaining']:.0f})" if s["daily_calorie_target"] else ""))
    print(f"Evaluation breakdown: Not Recommended={s['score_counts'][0]}, "
          f"Recommended={s['score_counts'][1]}, Good Choice={s['score_counts'][2]}")


def print_progress_summary(user_id: str):
    p = get_progress_summary(user_id)
    if "error" in p:
        print(p["error"])
        return
    print("\n--- Weight Goal Progress ---")
    print(f"Start: {p['start_weight_kg']} kg  ->  Target: {p['target_weight_kg']} kg "
          f"by {p['end_date']}")
    print(f"Latest logged weight: {p['latest_weight_kg']} kg "
          f"(expected ~{p['expected_weight_kg']} kg at this point)")
    print(f"Time elapsed: {p['days_elapsed']}/{p['duration_days']} days "
          f"({p['percent_time_elapsed']}%)")
    print(f"Goal progress: {p['percent_goal_achieved']}%")
    print(f"On track: {'Yes' if p['on_track'] else 'No — consider adjusting intake/activity'}")
