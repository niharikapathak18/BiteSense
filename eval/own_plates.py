"""Read our own weighed plates: a weight sheet and a folder of photos.

    python -m eval.own_plates weights.csv photos/

weights.csv has the columns plate_id, dish, grams, one row per dish. Photos are named by plate,
such as P01_top.jpg and P01_side.jpg. Next to weights.csv this writes:

    ground_truth.csv   for evaluate.py --truth
    photos.csv         for nutrition.vlm and nutrition.hybrid --batch

It stops with a full list of problems instead of guessing, so nothing is left out by accident.
"""
import argparse
import csv
import difflib
import os
from pathlib import Path

from eval.ground_truth import load, make_row, save
from nutrition.dishes import build_index, resolve, slug
from nutrition.table import load_table

PHOTO_TYPES = {".jpg", ".jpeg", ".png", ".webp"}


def read_weights(path) -> tuple[list[dict], set[str], list[str]]:
    """Rows for ground_truth.csv, every plate_id in the sheet, and a list of problems."""
    index, table = build_index(), load_table()
    rows, plates, problems, seen = [], set(), [], set()
    with open(path, newline="", encoding="utf-8-sig") as f:  # Excel adds a marker at the start
        reader = csv.DictReader(f)
        if missing := {"plate_id", "dish", "grams"} - set(reader.fieldnames or []):
            return [], set(), [f"{path} has no column {', '.join(sorted(missing))}"]
        for n, row in enumerate(reader, 2):
            plate, dish = (row["plate_id"] or "").strip(), (row["dish"] or "").strip()
            if not plate and not dish:
                continue
            where, dish_id = f"line {n} ({plate}, {dish})", resolve(dish, index)
            try:
                grams = float(row["grams"])
            except (TypeError, ValueError):
                grams = 0.0
            plates.add(plate)
            if not plate:
                problems.append(f"{where}: no plate_id")
            if not 0 < grams < 2000:
                problems.append(f"{where}: grams is {row['grams']!r}")
            if dish_id is None:
                near = [index[k] for k in difflib.get_close_matches(slug(dish), index, n=3)]
                hint = f"; did you mean {' or '.join(dict.fromkeys(near))}?" if near else ""
                problems.append(f"{where}: dish is not in nutrition/dishes.csv{hint}")
            elif (plate, dish_id) in seen:
                problems.append(f"{where}: {dish_id} is already on this plate")
            else:
                seen.add((plate, dish_id))
                rows.append(make_row(plate, dish_id, grams, table))
    return rows, plates, problems


def find_photos(folder, plates, relative_to) -> tuple[list[dict], list[str]]:
    rows, problems = [], []
    for photo in sorted(Path(folder).iterdir()):
        if photo.name.startswith("."):
            continue
        plate = photo.stem.split("_")[0]
        if photo.suffix.lower() == ".heic":
            problems.append(f"{photo.name}: iPhone HEIC photo, export it as JPEG first")
        elif photo.suffix.lower() not in PHOTO_TYPES:
            continue
        elif plate not in plates:
            problems.append(f"{photo.name}: no weights for plate {plate}")
        else:
            rows.append({"image_id": photo.name, "plate_id": plate, "path": os.path.relpath(photo.resolve(), relative_to)})
    named = {p.stem.split("_")[0] for p in Path(folder).iterdir()}
    problems += [f"plate {p} has weights but no photo" for p in sorted(plates - named)]
    return rows, problems


def convert(weights, photos) -> tuple[int, int]:
    folder = Path(weights).resolve().parent
    rows, plates, problems = read_weights(weights)
    images, more = find_photos(photos, plates, folder)
    problems += more
    if problems:
        raise SystemExit("Please fix these first:\n  " + "\n  ".join(problems))
    save(rows, folder / "ground_truth.csv")
    with open(folder / "photos.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image_id", "plate_id", "path"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(images)
    return len(plates), len(images)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("weights")
    ap.add_argument("photos")
    args = ap.parse_args()
    plates, images = convert(args.weights, args.photos)
    truth = load(Path(args.weights).resolve().parent / "ground_truth.csv")
    complete = sum(p["nutrients"] is not None for p in truth.values())
    print(f"{plates} plates, {images} photos, {complete} plates with full calorie totals")


if __name__ == "__main__":
    main()
