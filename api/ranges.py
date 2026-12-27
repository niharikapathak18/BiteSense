"""How far off a portion weight read from a photo may be.

    python -m api.ranges hybrid.jsonl truth.csv      # measure again when there are more weighed plates

The factors below hold the true weight for about 8 of 10 dishes. They come from 42 dishes on 6 weighed
plates (dataset authors' example video, gemini-3.5-flash-lite, 27 Dec 2026), so they are provisional.
The model tends to guess big portions too light, which is why the range reaches further up than down.
"""
import csv
import json
import sys

from nutrition.schema import MealResult

SMALL_G = 50  # below this the model is relatively less exact: pickles, chutney, papad
SMALL, LARGE = (0.4, 2.5), (0.75, 1.9)


def grams_range(grams: float) -> tuple[float, float]:
    low, high = SMALL if grams < SMALL_G else LARGE
    return round(grams * low), round(grams * high)


def add_ranges(result: MealResult) -> MealResult:
    """Fill grams_range where a pipeline gave none. A pipeline's own range is kept."""
    items = [i if i.grams_range or not i.grams else i.model_copy(update={"grams_range": _around(i.grams)})
             for i in result.items]
    return result.model_copy(update={"items": items})


def _around(grams):
    low, high = grams_range(grams)
    return min(low, grams), max(high, grams)  # rounding must not push the estimate outside its own range


def kcal_range(item) -> tuple[float, float]:
    """The same portion range in kcal. No range (a weight the user typed) gives no spread."""
    kcal = item.nutrients.kcal
    if not item.grams_range or not item.grams:
        return kcal, kcal
    low, high = item.grams_range
    return round(kcal * low / item.grams), round(kcal * high / item.grams)


def total_range(items) -> tuple[float, float]:
    """Lows and highs are added up, not averaged out: the model misjudges a whole plate in one direction."""
    ranges = [kcal_range(i) for i in items]
    return sum(r[0] for r in ranges), sum(r[1] for r in ranges)


def measure(results_path, truth_path) -> dict[str, list[float]]:
    """True weight divided by estimated weight, for every dish named correctly on a weighed plate."""
    with open(truth_path, newline="", encoding="utf-8") as f:
        truth = {(r["plate_id"], r["dish_id"]): float(r["grams"]) for r in csv.DictReader(f)
                 if r["grams"] and float(r["grams"]) > 0}
    ratios = {"small": [], "large": []}
    with open(results_path, encoding="utf-8") as f:
        for row in map(json.loads, f):
            for item in row["result"]["items"]:
                true = truth.get((row["plate_id"], item["dish"]))
                if true and item["grams"]:
                    ratios["small" if item["grams"] < SMALL_G else "large"].append(true / item["grams"])
    return ratios


if __name__ == "__main__":
    for name, ratios in measure(*sys.argv[1:3]).items():
        ratios.sort()
        low, high = SMALL if name == "small" else LARGE
        inside = sum(low <= r <= high for r in ratios)
        cut = len(ratios) // 10
        print(f"{name}: {len(ratios)} dishes, middle 80% is {ratios[cut]:.2f} to {ratios[-1 - cut]:.2f}; "
              f"{inside} inside {low} to {high}")
