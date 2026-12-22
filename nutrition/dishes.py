"""Dish list and name matching.

python -m nutrition.dishes                       coverage summary
python -m nutrition.dishes --check classes.txt   compare with the dataset's class names, one per line
"""
import argparse
import csv
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent


def _read(name):
    with open(HERE / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _split(cell):
    return [p.strip() for p in cell.split(";") if p.strip()]


def load_dishes() -> dict[str, dict]:
    """dish_id -> row, with the list-valued columns split."""
    out = {}
    for row in _read("dishes.csv"):
        for col in ("aliases", "datasets", "ifct_codes", "usda_fdc_ids"):
            row[col] = _split(row[col])
        if row["dish_id"] in out:
            raise ValueError(f"duplicate dish_id {row['dish_id']}")
        out[row["dish_id"]] = row
    return out


def load_ingredients() -> dict[str, dict]:
    """IFCT code or USDA FDC id -> row, nutrients per 100 g as floats (None if not looked up)."""
    out = {}
    for row in _read("ingredients.csv"):
        for col in ("kcal", "protein_g", "carbs_g", "fat_g", "fibre_g", "sodium_mg"):
            row[col] = float(row[col]) if row[col] else None
        out[row["code"]] = row
    return out


def load_dataset_labels() -> list[dict]:
    """Class labels published with the Indian Thali datasets, each with its dish_id.

    ITD: Indian Thali Dataset (segmentation masks). WED: Weight Estimation Dataset (grams).
    """
    return _read("dataset_labels.csv")


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def build_index(dishes=None) -> dict[str, str]:
    """Every known spelling -> dish_id. Raises if two dishes claim one spelling."""
    index = {}
    for dish_id, row in (dishes or load_dishes()).items():
        for name in [dish_id, row["display_name"], *row["aliases"]]:
            if index.setdefault(slug(name), dish_id) != dish_id:
                raise ValueError(f"{name!r} is used by both {index[slug(name)]} and {dish_id}")
    for row in load_dataset_labels():
        if index.setdefault(slug(row["label"]), row["dish_id"]) != row["dish_id"]:
            raise ValueError(f"dataset label {row['label']!r} clashes with {index[slug(row['label'])]}")
    return index


def resolve(name: str, index=None):
    """Exact match after normalising case and punctuation. None when unknown: never guesses."""
    return (index or build_index()).get(slug(name))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", metavar="FILE", help="text file with one dataset class name per line")
    args = ap.parse_args()
    dishes = load_dishes()
    print(f"{len(dishes)} dishes:", dict(Counter(d["match_type"] for d in dishes.values())))
    print("in the datasets:", sum(bool(d["datasets"]) for d in dishes.values()))
    for dish_id, d in dishes.items():
        if d["datasets"] and "CHECK" in d["notes"]:
            print(f"  look at photos of {dish_id}: {d['notes']}")
    if args.check:
        names = [n.strip() for n in Path(args.check).read_text(encoding="utf-8").splitlines() if n.strip()]
        index = build_index(dishes)
        hits = {n: resolve(n, index) for n in names}
        missing = [n for n, d in hits.items() if d is None]
        print(f"{len(names) - len(missing)} of {len(names)} dataset classes matched")
        for n in missing:
            print("  NOT IN dishes.csv:", n)
        raise SystemExit(1 if missing else 0)


if __name__ == "__main__":
    main()
