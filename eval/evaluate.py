"""Score one or more pipelines on the same plates and print one comparison table.

    python -m eval.evaluate conventional.jsonl vlm.jsonl hybrid.jsonl --plates splits/test.csv

Each predictions file has one JSON object per photo:
    {"image_id": "IMG_01.jpg", "plate_id": "20250512/Set1", "result": { ...MealResult... }}

--plates is a CSV with a plate_id column. Every listed plate must be predicted by every pipeline,
and every pipeline must use the same photos, otherwise the script stops: a pipeline must not look
better because it skipped hard photos.

mAP@50 and mIoU are not here. They need the mask files and belong to the vision evaluation.
"""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

from eval.ground_truth import load
from nutrition.schema import MealResult

MACROS = ("kcal", "protein_g", "carbs_g", "fat_g")


def read_predictions(path) -> dict[str, tuple[str, MealResult]]:
    """image_id -> (plate_id, result). Every result is validated against the shared schema."""
    out = {}
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            image_id, plate_id, result = row["image_id"], row["plate_id"], MealResult.model_validate(row["result"])
        except (KeyError, ValueError) as e:
            raise SystemExit(f"{path}, line {n}: {type(e).__name__}: {e}")
        if image_id in out:
            raise SystemExit(f"{path}, line {n}: image {image_id} appears twice")
        out[image_id] = (plate_id, result)
    if len({r.pipeline for _, r in out.values()}) != 1:
        raise SystemExit(f"{path}: expected results from exactly one pipeline")
    return out


def _errors(pairs) -> dict:
    """pairs of (predicted, true)"""
    diffs = [p - t for p, t in pairs]
    if not diffs:
        return {"mae": None, "rmse": None, "bias": None}
    return {"mae": mean(map(abs, diffs)), "rmse": math.sqrt(mean(d * d for d in diffs)), "bias": mean(diffs)}


def score(predictions, truth) -> dict:
    tp, fp, fn = Counter(), Counter(), Counter()
    dish_mass, plate_nutrients, relative_kcal = [], defaultdict(list), []
    published = []
    for plate_id, result in predictions.values():
        true = truth[plate_id]
        grams = defaultdict(float)
        for item in result.items:  # two boxes of the same dish count as one dish
            grams[item.dish] += item.grams
        tp.update(grams.keys() & true["grams"].keys())
        fp.update(grams.keys() - true["grams"].keys())
        fn.update(true["grams"].keys() - grams.keys())
        dish_mass += [(grams[d], g) for d, g in true["grams"].items() if d in grams and g is not None]
        if true["nutrients"]:
            for n in MACROS:
                plate_nutrients[n].append((getattr(result.totals, n), true["nutrients"][n]))
            relative_kcal.append(abs(result.totals.kcal - true["nutrients"]["kcal"]) / true["nutrients"]["kcal"])

        if true.get("published_kcal"):
            published.append((result.totals.kcal, true["published_kcal"]))

    # Macro-F1 averages over dishes really present, so one invented dish name does not add a class.
    # Invented dishes still cost precision and micro-F1.
    present = [d for d in tp.keys() | fn.keys()]
    f1 = [2 * tp[d] / (2 * tp[d] + fp[d] + fn[d]) for d in present]
    t, p, n = tp.total(), fp.total(), fn.total()
    mass, out = _errors(dish_mass), {
        "photos": len(predictions),
        "plates": len({plate for plate, _ in predictions.values()}),
        "dish_precision": t / (t + p) if t + p else 0.0,
        "dish_recall": t / (t + n) if t + n else 0.0,
        "dish_micro_f1": 2 * t / (2 * t + p + n) if t + p + n else 0.0,
        "dish_macro_f1": mean(f1) if f1 else 0.0,
        "mass_pairs": len(dish_mass),
    }
    out |= {"mass_mae_g": mass["mae"], "mass_rmse_g": mass["rmse"], "nutrient_photos": len(relative_kcal)}
    for macro in MACROS:
        e = _errors(plate_nutrients[macro])
        out |= {f"{macro}_mae": e["mae"], f"{macro}_rmse": e["rmse"]}
    out["kcal_bias"] = _errors(plate_nutrients["kcal"])["bias"]
    out["kcal_mape_pct"] = 100 * mean(relative_kcal) if relative_kcal else None
    # The same calories against the dataset authors' values, which do not come from our nutrition table.
    e = _errors(published)
    out |= {"published_photos": len(published), "published_kcal_mae": e["mae"], "published_kcal_bias": e["bias"],
            "published_kcal_mape_pct": 100 * mean(abs(p - t) / t for p, t in published) if published else None}
    out["latency_ms_median"] = median(r.latency_ms for _, r in predictions.values())
    return out


def evaluate(paths, plates=None, truth=None) -> list[dict]:
    truth = truth or load()
    runs = [read_predictions(p) for p in paths]
    if plates is not None:
        runs = [{i: v for i, v in run.items() if v[0] in plates} for run in runs]
    for path, run in zip(paths, runs):
        if unknown := {plate for plate, _ in run.values()} - truth.keys():
            raise SystemExit(f"{path}: plates without ground truth: {sorted(unknown)[:5]}")
        if plates is not None and (missing := set(plates) - {plate for plate, _ in run.values()}):
            raise SystemExit(f"{path}: {len(missing)} plates have no prediction: {sorted(missing)[:5]}")
        if {i: v[0] for i, v in run.items()} != {i: v[0] for i, v in runs[0].items()}:
            raise SystemExit(f"{path} and {paths[0]} do not cover the same photos and plates")
    rows = [{"pipeline": next(iter(run.values()))[1].pipeline, **score(run, truth)} for run in runs]
    if len({r["pipeline"] for r in rows}) != len(rows):
        raise SystemExit("two files hold results of the same pipeline")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("predictions", nargs="+")
    ap.add_argument("--plates", help="CSV with a plate_id column, for example the test split")
    ap.add_argument("--truth", help="ground truth CSV; default is the published plates")
    ap.add_argument("--out", help="also save the table as CSV")
    args = ap.parse_args()
    plates = None
    if args.plates:
        with open(args.plates, newline="", encoding="utf-8") as f:
            plates = {row["plate_id"] for row in csv.DictReader(f)}
    rows = evaluate(args.predictions, plates, load(args.truth) if args.truth else None)
    show = lambda v: "-" if v is None else f"{v:.3f}" if isinstance(v, float) else str(v)
    for key in rows[0]:
        print(f"{key:20}" + "".join(f"{show(r[key]):>16}" for r in rows))
    if args.out:
        with open(args.out, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
