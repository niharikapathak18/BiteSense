"""True nutrients for every weighed plate (roadmap Day 3).

    python -m eval.ground_truth                      # reads the published gram file from GitHub
    python -m eval.ground_truth --weights all_food_data.json

Writes eval/ground_truth.csv, one row per dish on a plate. plate_id is "<date>/<set>",
for example "20250512/Set1", as in the Weight Estimation Dataset (Arora et al., 2025).
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import urlopen

from nutrition.dishes import build_index, resolve
from nutrition.table import load_table, nutrients_for

URL = ("https://raw.githubusercontent.com/yasharora102/Indian_Thali_ICVGIP2025/main/"
       "weight_estimation/all_food_data.json")
OUT = Path(__file__).parent / "ground_truth.csv"
PUBLISHED = Path(__file__).parent / "published_kcal.csv"
NUTRIENTS = ("kcal", "protein_g", "carbs_g", "fat_g", "sodium_mg")
COLUMNS = ("plate_id", "dish_id", "grams", *NUTRIENTS, "published_kcal", "flag")


def _standard_portions(weights) -> set:
    """(date, label) pairs where at least 90% of 10+ plates share one weight.

    These look like one serving weighed once and copied, so they say little about a mass model.
    """
    seen = defaultdict(list)
    for date, plates in weights.items():
        for items in plates.values():
            for item in items:
                seen[date, item["food_item"]].append(item["weight"])
    return {key for key, v in seen.items()
            if len(v) >= 10 and Counter(v).most_common(1)[0][1] >= 0.9 * len(v)}


def published_kcal_per_g() -> dict[str, float]:
    """The dataset authors' own calories per gram, from their six labelled example plates.

    They do not come from our nutrition table, so they are an independent check on it.
    """
    index, grams, kcal = build_index(), Counter(), Counter()
    with open(PUBLISHED, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            dish_id = resolve(row["label"], index)
            grams[dish_id] += float(row["grams"])
            kcal[dish_id] += float(row["kcal"])
    return {d: kcal[d] / grams[d] for d in grams}


def make_row(plate_id, dish_id, grams, table) -> dict:
    """One dish on one plate. flag is "no_weight", "bad_weight", "no_nutrition" or ""."""
    row = {"plate_id": plate_id, "dish_id": dish_id, "grams": grams, **dict.fromkeys(NUTRIENTS, ""),
           "published_kcal": "", "flag": ""}
    if grams is None:  # we know the dish was there, but nobody weighed it
        row |= {"grams": "", "flag": "no_weight"}
    elif grams <= 0:
        row["flag"] = "bad_weight"
    elif dish_id not in table:
        row["flag"] = "no_nutrition"
    else:
        row.update(nutrients_for(dish_id, grams, table)["nutrients"])
    return row


def save(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def build(weights: dict) -> list[dict]:
    """flag is one of: "", standard_portion, no_nutrition (dish has no recipe), bad_weight (0 g)."""
    index, table, standard = build_index(), load_table(), _standard_portions(weights)
    published = published_kcal_per_g()
    rows = []
    for date, plates in weights.items():
        for plate, items in plates.items():
            for item in items:
                label, grams = item["food_item"], item["weight"]
                dish_id = resolve(label, index)
                if dish_id is None:
                    raise ValueError(f"{label!r} on {date}/{plate} is not in dataset_labels.csv")
                row = make_row(f"{date}/{plate}", dish_id, grams, table)
                if not row["flag"] and (date, label) in standard:
                    row["flag"] = "standard_portion"
                if grams > 0 and dish_id in published:
                    row["published_kcal"] = round(published[dish_id] * grams, 1)
                rows.append(row)
    return rows


def load(path=OUT) -> dict[str, dict]:
    """plate_id -> {"grams": {dish: g}, "nutrients": {...} or None, "published_kcal": total or None}.

    A total is None when any dish on the plate has no value, because it would be too low.
    A dish with a bad or missing weight stays in "grams" as None: it was on the plate, its mass is unknown.
    """
    plates = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            plate = plates.setdefault(row["plate_id"], {"grams": {}, "nutrients": dict.fromkeys(NUTRIENTS, 0.0),
                                                       "published_kcal": 0.0})
            if row["dish_id"] in plate["grams"]:
                raise ValueError(f"{row['dish_id']} is listed twice on {row['plate_id']}")
            plate["grams"][row["dish_id"]] = None if row["flag"] in ("bad_weight", "no_weight") else float(row["grams"])
            if not row.get("published_kcal"):
                plate["published_kcal"] = None
            elif plate["published_kcal"] is not None:
                plate["published_kcal"] += float(row["published_kcal"])
            if row["kcal"] == "":
                plate["nutrients"] = None
            elif plate["nutrients"] is not None:
                for n in NUTRIENTS:
                    plate["nutrients"][n] += float(row[n])
    return plates


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", help="local all_food_data.json; default is the published file")
    args = ap.parse_args()
    if args.weights:
        weights = json.loads(Path(args.weights).read_text(encoding="utf-8"))
    else:
        with urlopen(URL, timeout=60) as response:
            weights = json.load(response)
    rows = build(weights)
    save(rows, OUT)
    plates = load()
    complete = [p for p in plates.values() if p["nutrients"]]
    print(f"{len(plates)} plates, {len(rows)} dishes, flags: {dict(Counter(r['flag'] or 'ok' for r in rows))}")
    print(f"{len(complete)} plates have complete nutrient totals")
    print(f"{sum(p['published_kcal'] is not None for p in plates.values())} plates have a complete published calorie total")


if __name__ == "__main__":
    main()
