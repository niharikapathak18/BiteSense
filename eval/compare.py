"""The comparison table for the paper (roadmap Day 8): every pipeline next to two plain guesses.

    python -m eval.compare eval/results/vlm.jsonl eval/results/hybrid.jsonl --truth eval/results/truth.csv

Every file must cover the same photos. Writes comparison.md next to the first predictions file, or to --out.
A weight error covers only the dishes that pipeline found, so compare weights on the shared dishes instead.

The guesses use no photo at all. A pipeline that does not beat them is not yet useful for that number:
  calories  the median total of all weighed plates that are not in the test
  weight    the mean weight of that dish on those plates, for the dishes the first pipeline got right
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

from eval.evaluate import evaluate, read_predictions
from eval.ground_truth import load
from nutrition.dishes import load_dishes

ROWS = (("Photos", "photos", "{:.0f}"), ("Dish precision", "dish_precision", "{:.2f}"),
        ("Dish recall", "dish_recall", "{:.2f}"), ("Dish micro-F1", "dish_micro_f1", "{:.2f}"),
        ("Dish macro-F1", "dish_macro_f1", "{:.2f}"), ("Weight error per dish found (g)", "mass_mae_g", "{:.0f}"),
        ("Dishes that error covers", "mass_pairs", "{:.0f}"),
        ("Calorie error, our table (kcal)", "kcal_mae", "{:.0f}"), ("Calorie error, our table (%)", "kcal_mape_pct", "{:.0f}"),
        ("Calorie error, authors' values (kcal)", "published_kcal_mae", "{:.0f}"),
        ("Calorie error, authors' values (%)", "published_kcal_mape_pct", "{:.0f}"),
        ("Protein error (g)", "protein_g_mae", "{:.1f}"), ("Carbohydrate error (g)", "carbs_g_mae", "{:.1f}"),
        ("Fat error (g)", "fat_g_mae", "{:.1f}"), ("Median time per photo (s)", "latency_ms_median", "{:.1f}"))


def guesses(truth, others, found) -> dict:
    """Scores of the two plain guesses. found: the (plate, dish) pairs to score weights on."""
    out = {}
    for name, value in (("kcal", lambda p: p["nutrients"] and p["nutrients"]["kcal"]),
                        ("published_kcal", lambda p: p.get("published_kcal"))):
        known = [v for p in others.values() if (v := value(p))]
        true = [v for p in truth.values() if (v := value(p))]
        if true and known:
            guess = median(known)
            out |= {f"{name}_mae": mean(abs(guess - t) for t in true),
                    f"{name}_mape_pct": 100 * mean(abs(guess - t) / t for t in true)}
    weights = defaultdict(list)
    for plate in others.values():
        for dish, grams in plate["grams"].items():
            if grams:
                weights[dish].append(grams)
    errors = [abs(mean(weights[d]) - truth[p]["grams"][d]) for p, d in found if truth[p]["grams"][d] and weights[d]]
    if errors:
        out["mass_mae_g"] = mean(errors)
    return out


def dish_errors(run, truth):
    """Per category: dishes on the plates and how many were named; and how many misses were a mix-up
    with another dish of the same category on the same photo."""
    category = {d: r["category"] for d, r in load_dishes().items()}
    seen, named, mixed, missed = Counter(), Counter(), 0, 0
    for plate_id, result in run.values():
        true, got = set(truth[plate_id]["grams"]), {i.dish for i in result.items}
        spare = Counter(category.get(d) for d in got - true)
        for dish in true:
            c = category[dish]
            seen[c] += 1
            named[c] += dish in got
            if dish not in got:
                missed += 1
                if spare[c]:
                    spare[c] -= 1
                    mixed += 1
    return [(c, named[c], n) for c, n in seen.most_common()], mixed, missed


def shared_weights(paths, truth):
    """Mean weight error of every pipeline on the weighed dishes all of them found."""
    errors = []
    for path in paths:
        grams = defaultdict(float)
        for plate_id, result in read_predictions(path).values():
            for item in result.items:
                grams[plate_id, item.dish] += item.grams
        errors.append({(p, d): abs(g - truth[p]["grams"][d]) for (p, d), g in grams.items() if truth[p]["grams"].get(d)})
    shared = set.intersection(*map(set, errors))
    return shared, [mean(e[k] for k in shared) if shared else None for e in errors]


def report(paths, truth) -> str:
    rows, run = evaluate(paths, truth=truth), read_predictions(paths[0])
    plates = {p: truth[p] for p, _ in run.values()}
    found = {(p, i.dish) for p, r in run.values() for i in r.items if i.dish in truth[p]["grams"]}
    guess = guesses(plates, {p: v for p, v in load().items() if p not in plates}, found)
    cell = lambda row, key, form: "-" if row.get(key) is None else form.format(row[key] / (1000 if "_ms_" in key else 1))
    lines = ["| | " + " | ".join(r["pipeline"] for r in rows) + " | guess without a photo |",
             "| --- |" + " ---: |" * (len(rows) + 1)]
    lines += [f"| {name} | " + " | ".join(cell(r, key, form) for r in [*rows, guess]) + " |" for name, key, form in ROWS]
    r = rows[0]
    lines += ["", f"Calories, our table: {r['nutrient_photos']} photos. "
              f"Calories, authors' values: {r['published_photos']} photos."]
    shared, errors = shared_weights(paths, truth)
    if shared and len({row["mass_pairs"] for row in rows}) > 1:
        same = guesses(plates, {p: v for p, v in load().items() if p not in plates}, shared).get("mass_mae_g")
        lines += ["", f"Weight error on the {len(shared)} dishes every pipeline found: "
                  + ", ".join(f"{row['pipeline']} {e:.0f} g" for row, e in zip(rows, errors))
                  + (f", guess {same:.0f} g." if same is not None else ".")]
    done = set()
    for path, row in zip(paths, rows):
        table, mixed, missed = dish_errors(read_predictions(path), truth)
        if str(table) in done:  # hybrid names the same dishes as vlm
            continue
        done.add(str(table))
        lines += ["", f"## Which dishes `{row['pipeline']}` names correctly", "", "| Kind of dish | Named | On the plates |",
                  "| --- | ---: | ---: |"] + [f"| {c} | {k} | {n} |" for c, k, n in table]
        lines += ["", f"{mixed} of the {missed} missed dishes were given the name of another dish of the same kind."]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("predictions", nargs="+")
    ap.add_argument("--truth", help="ground truth CSV; default is the published plates")
    ap.add_argument("--out", type=Path, help="where to write the table")
    args = ap.parse_args()
    text = report(args.predictions, load(args.truth) if args.truth else load())
    out = args.out or Path(args.predictions[0]).with_name("comparison.md")
    out.write_text("<!-- Written by eval/compare.py. Do not edit. -->\n" + text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
