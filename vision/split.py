"""One fixed train/val/test split of the 282 weighed plates (roadmap, Day 1 contract 1).

    python -m vision.split        # writes splits/train.csv, val.csv, test.csv

Splits by plate, never by photo, so views of one plate cannot land on both sides. Each serving day is
split 70/15/15 on its own, because most dishes were served on only one or two days: holding out whole
days would leave test dishes that training never saw. The order comes from a hash of the plate_id, so
the split is the same on every machine and does not move when plates are added.
Nobody tunes on test.csv.
"""
import csv
import hashlib
from collections import defaultdict
from pathlib import Path

from eval.ground_truth import load

SPLITS = Path(__file__).parent.parent / "splits"
VAL, TEST = 0.15, 0.15


def make_split(plate_ids) -> dict[str, list[str]]:
    days, out = defaultdict(list), {"train": [], "val": [], "test": []}
    for plate in plate_ids:
        days[plate.split("/")[0]].append(plate)
    for _, plates in sorted(days.items()):
        plates.sort(key=lambda p: hashlib.sha256(p.encode()).hexdigest())
        test, val = round(TEST * len(plates)), round(VAL * len(plates))
        out["test"] += plates[:test]
        out["val"] += plates[test:test + val]
        out["train"] += plates[test + val:]
    return {name: sorted(plates) for name, plates in out.items()}


def read_split(name) -> set[str]:
    with open(SPLITS / f"{name}.csv", newline="", encoding="utf-8") as f:
        return {row["plate_id"] for row in csv.DictReader(f)}


def main():
    SPLITS.mkdir(exist_ok=True)
    for name, plates in make_split(load()).items():
        with open(SPLITS / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
            f.write("plate_id\n" + "".join(f"{p}\n" for p in plates))
        print(f"{name}: {len(plates)} plates")


if __name__ == "__main__":
    main()
