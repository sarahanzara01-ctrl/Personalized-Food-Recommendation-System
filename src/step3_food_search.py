"""
Step 3 — Interactive Food Search & Selection Engine.

Searches the food nutrition database for items whose English or Bengali name
contains a user-supplied keyword, and lets the user pick the exact item.
"""

import pandas as pd

from src import config

_FOOD_DB = None


def load_food_db() -> pd.DataFrame:
    global _FOOD_DB
    if _FOOD_DB is None:
        df = pd.read_csv(config.FOOD_NUTRITION_CSV)
        df["food_name"] = df["food_name"].fillna("")
        df["food_name_bengali"] = df["food_name_bengali"].fillna("")
        _FOOD_DB = df
    return _FOOD_DB


def search_food(keyword: str) -> pd.DataFrame:
    """Case-insensitive substring match against English or Bengali food name."""
    df = load_food_db()
    keyword = keyword.strip().lower()
    if not keyword:
        return df.iloc[0:0]
    mask = (
        df["food_name"].str.lower().str.contains(keyword, na=False, regex=False)
        | df["food_name_bengali"].str.lower().str.contains(keyword, na=False, regex=False)
    )
    return df[mask].reset_index(drop=True)


def interactive_food_selection(prompt_text: str = "\nSearch for a food item (or 'q' to stop): "):
    """
    Drives the terminal search/select loop described in Step 3.

    Returns (status, food_row):
      ("found", row)      — user picked an exact item.
      ("not_found", None) — keyword had no matches and user declined to retry
                             (caller should treat the meal as class 0 / Not Recommended).
      ("quit", None)      — user explicitly asked to stop searching altogether.
    """
    while True:
        keyword = input(prompt_text).strip()
        if keyword.lower() in ("q", "quit", "exit"):
            return "quit", None

        matches = search_food(keyword)
        if matches.empty:
            print("Food item not found in dataset.")
            retry = input("Search again? (y/n): ").strip().lower()
            if retry == "y":
                continue
            return "not_found", None

        print(f"\nFound {len(matches)} matching item(s):")
        for i, row in matches.iterrows():
            bn = f" ({row['food_name_bengali']})" if row["food_name_bengali"] else ""
            print(f"  [{i + 1}] {row['food_name']}{bn} — {row['Caloric_Value']} kcal/100g")

        choice = input("Pick the exact item number (or 'r' to search again, 'q' to stop): ").strip().lower()
        if choice == "r":
            continue
        if choice in ("q", "quit", "exit"):
            return "quit", None
        if choice.isdigit() and 1 <= int(choice) <= len(matches):
            return "found", matches.iloc[int(choice) - 1]

        print("Invalid selection, please try again.")


if __name__ == "__main__":
    results = search_food("chicken")
    print(results[["food_name", "food_name_bengali", "Caloric_Value"]].head(10))
    print("\nTip: run main.py for the full interactive search/select flow.")
