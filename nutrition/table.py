"""Nutrients per 100 g of each cooked dish (roadmap Day 2).

    from nutrition.table import nutrients_for
    nutrients_for("dal_tadka", 180)   # {"nutrients": {...}, "source": "..."}

Rebuild after editing recipes.csv, cooked_weights.csv or ingredients.csv:
    python -m nutrition.table

Method (FAO recipe calculation): add up the nutrients of the raw ingredients, then divide by
the weight of the finished dish. Vitamin losses are ignored; energy and macros are kept in full.
"""
import csv
from collections import defaultdict

from nutrition.dishes import HERE, load_dishes, load_ingredients
from nutrition.schema import Nutrients

FIELDS = ("kcal", "protein_g", "carbs_g", "fat_g", "fibre_g", "sodium_mg")
TABLE = HERE / "nutrients_per_100g.csv"
# How far off the assumed recipe may be. Used only for kcal_low and kcal_high.
OIL_SPREAD, COOKED_WEIGHT_SPREAD = 0.5, 0.15


def _read(name):
    with open(HERE / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _is_fat(code):  # IFCT group T is oils and ghee; 173410 is butter
    return code.startswith("T") or code == "173410"


def build() -> list[dict]:
    ingredients, dishes = load_ingredients(), load_dishes()
    recipes = defaultdict(list)
    for row in _read("recipes.csv"):
        recipes[row["dish_id"]].append((row["code"], float(row["raw_g"])))

    out = []
    for row in _read("cooked_weights.csv"):
        dish_id, cooked_g = row["dish_id"], float(row["cooked_g"])
        recipe = recipes[dish_id]

        def total(field, fat_factor=1.0):
            # A blank ingredient value counts as 0; only fibre has any (checked by the tests).
            return sum((ingredients[c][field] or 0) * g / 100 * (fat_factor if _is_fat(c) else 1)
                       for c, g in recipe)

        per_100 = {f: round(total(f) / cooked_g * 100, 1) for f in FIELDS}
        low = high = per_100["kcal"]
        eaten_as_is = cooked_g == sum(g for _, g in recipe)  # fruit, salad, curd, papad
        if not eaten_as_is:
            low = round(total("kcal", 1 - OIL_SPREAD) / (cooked_g * (1 + COOKED_WEIGHT_SPREAD)) * 100, 1)
            high = round(total("kcal", 1 + OIL_SPREAD) / (cooked_g * (1 - COOKED_WEIGHT_SPREAD)) * 100, 1)

        databases = sorted({ingredients[c]["database"] for c, _ in recipe if c != "173468"})
        kind = "" if eaten_as_is and len(recipe) == 1 else " recipe"
        out.append({
            "dish_id": dish_id, **per_100, "kcal_low": low, "kcal_high": high,
            "status": ("check_label" if "CHECK" in dishes[dish_id]["notes"]
                       else "direct" if not kind else "estimated_recipe"),
            "source": f"{' + '.join(databases)}{kind}: {dishes[dish_id]['display_name']}",
        })
    return out


def load_table() -> dict[str, dict]:
    with open(TABLE, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for field in (*FIELDS, "kcal_low", "kcal_high"):
            row[field] = float(row[field])
    return {row["dish_id"]: row for row in rows}


def nutrients_for(dish_id: str, grams: float, table=None) -> dict:
    """Nutrients of one portion, in the shared schema. KeyError if the dish has no recipe yet."""
    row = (table or load_table())[dish_id]
    values = {f: round(row[f] * grams / 100, 1) for f in Nutrients.model_fields}
    return {"nutrients": Nutrients(**values).model_dump(), "source": row["source"]}


if __name__ == "__main__":
    rows = build()
    with open(TABLE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} dishes to {TABLE.name}")
