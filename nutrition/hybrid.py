"""Hybrid pipeline (roadmap Day 5): the vision model sees, our nutrition table counts.

    from nutrition.hybrid import analyze
    result = analyze("plate.jpg")        # a MealResult, pipeline="hybrid"

    python -m nutrition.hybrid plate.jpg
    python -m nutrition.hybrid --batch photos.csv --out hybrid.jsonl

Step 1 is the same question, and the same saved answer, as in the direct VLM pipeline. So both
pipelines get identical dishes and grams, and any difference between them comes only from where the
nutrient numbers come from. Setup and saved answers work as described in nutrition/vlm.py.

A dish that is not in the table gets the model's own estimate, and its source says so.
"""
from nutrition.schema import Item, MealResult, Nutrients, sum_nutrients
from nutrition.table import load_table, nutrients_for
from nutrition.vlm import VLM, estimate_nutrients, identify, main, prepare_photo


def analyze(path, vlm: VLM | None = None) -> MealResult:
    vlm = vlm or VLM()
    photo, table = prepare_photo(path), load_table()
    seen, latency = identify(photo, vlm)
    estimates, extra = estimate_nutrients(photo, [d for d in seen if d.dish_id not in table], vlm)
    estimates = iter(estimates)
    items = []
    for d in seen:
        if d.dish_id in table:
            found = nutrients_for(d.dish_id, d.grams, table)
            items.append(Item(dish=d.dish_id, confidence=d.confidence, grams=d.grams,
                              nutrients=Nutrients(**found["nutrients"]), source=found["source"]))
        else:
            items.append(next(estimates))
    return MealResult(pipeline="hybrid", items=items, totals=sum_nutrients(items), latency_ms=latency + extra)


if __name__ == "__main__":
    main(analyze, "hybrid", __doc__)
