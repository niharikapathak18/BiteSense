"""Scores detection and naming on the RASOI photos.

    python -m vision.evaluate --split tune              # to choose settings
    python -m vision.evaluate --split test --out ...    # the 40 official photos, once, at the end

mAP@50 needs a box and the right name. "Found" ignores the name. Masks are not scored: RASOI has none.
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from vision.data import MAX_SIDE, SHARED, _is_tune, _upright, load_labels, read_boxes
from vision.metrics import iou, map50


def load_split(cache: Path, split):
    """photo path -> [(dish, box)] in pixels of the photo shrunk to MAX_SIDE"""
    labels = load_labels()
    if split == "test":
        folder, sheet = cache / "rasoi/Validation Set/Validation Set/Thali images_validation", \
            cache / "rasoi/Validation Set/Validation Set/validation_set.xlsx"
    else:
        folder, sheet = cache / SHARED / "COMPOSITE THALI/RAW IMAGES", \
            cache / SHARED / "COMPOSITE THALI/ANNOTATION/Annotation.xlsx"
    return {folder / name: boxes for name, boxes in sorted(read_boxes(sheet, labels).items())
            if split == "test" or _is_tune(name)}


def score(predicted, kept, truth) -> dict:
    """predicted holds every box, for mAP. kept holds the boxes the pipeline really reports, for the rest."""
    tp = fp = fn = found = total = right = 0
    confusions = Counter()
    for photo, true in truth.items():
        names, want = {n for n, _, _ in kept[photo]}, {n for n, _ in true}
        tp, fp, fn = tp + len(names & want), fp + len(names - want), fn + len(want - names)
        used = set()
        for dish, box in true:
            total += 1
            options = [(iou(box, b), i) for i, (_, _, b) in enumerate(kept[photo]) if i not in used]
            overlap, i = max(options, default=(0, -1))
            if overlap >= 0.5:
                used.add(i)
                found += 1
                name = kept[photo][i][0]
                right += name == dish
                if name != dish:
                    confusions[f"{dish} -> {name}"] += 1
    value, per_dish = map50(predicted, truth)
    any_name = lambda rows: {k: [("dish", *b[1:]) for b in v] for k, v in rows.items()}
    return {"photos": len(truth), "dishes_on_plates": total, "map50": value,
            "map50_any_name": map50(any_name(predicted), any_name(truth))[0], "found": found / total,
            "named_right_when_found": right / found if found else 0, "dish_micro_f1": 2 * tp / (2 * tp + fp + fn),
            "per_dish_ap50": per_dish, "confusions": dict(confusions.most_common(15))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, default=Path(".cache/vision"))
    ap.add_argument("--split", choices=("tune", "test"), default="tune")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    from vision.pipeline import detect
    predicted, kept, truth = {}, {}, {}
    rows = lambda found: [(d.dish, d.confidence, d.bbox) for d in found]
    for path, boxes in load_split(args.cache, args.split).items():
        image = _upright(path)
        shrink = min(1, MAX_SIDE / max(image.size))
        image.thumbnail((MAX_SIDE, MAX_SIDE))
        truth[path.name] = [(d, tuple(v * shrink for v in box)) for d, *box in boxes]
        predicted[path.name] = rows(detect(image, everything=True, masks=False))
        kept[path.name] = rows(detect(image, masks=False))
    result = score(predicted, kept, truth)
    print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in result.items()
                      if k != "per_dish_ap50"}, indent=1))
    if args.out:
        boxes = Counter(d for rows in truth.values() for d, _ in rows)
        with open(args.out, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["dish_id", "boxes", "ap50"])
            w.writerows([d, boxes[d], round(ap, 3)] for d, ap in sorted(result["per_dish_ap50"].items()))


if __name__ == "__main__":
    main()
