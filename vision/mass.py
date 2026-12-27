"""Portion weight and its range for each dish on a plate (roadmap Days 5 and 6).

    from vision.mass import MassModel
    MassModel.load().predict("sambar")               # Portion(grams=..., low=..., high=...)

    python -m vision.mass            # refit on splits/train.csv and save
    python -m vision.mass --score    # errors on val and on serving days left out of training
    python -m vision.mass --trays .cache/vision    # total weight of RASOI trays, a kitchen it never saw

What it knows: how much of each dish people were served on the weighed plates. A dish that was never weighed
gets the typical weight of its category (dal, rice, bread, ...).

Area is not used. In a one-off fit on 59 RASOI trays with a visible total weight, scaling by the share
of the tray a dish covers made the total worse (leave-one-out error 65 g without area, 82 g with it):
a compartment looks equally full at 80 g and at 230 g of porridge.

Range: 80% interval. Each serving day is predicted by a model that never saw that day, and the range is
the size of those errors (split conformal by day). This is the roadmap's fallback for MC-Dropout. Errors on
plates from the same day would be too small: a new kitchen serves different portions.
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median

from eval.ground_truth import load as load_truth
from nutrition.dishes import load_dishes
from vision.split import read_split

READINGS = Path(__file__).parent / "rasoi_scale_readings.csv"
SAVED = Path(__file__).parent / "mass_model.json"
COVERAGE = 0.8
MIN_PLATES = 5        # weighed plates needed before a dish gets its own weight
MIN_ERRORS = 30       # errors needed before a category gets its own range


@dataclass(frozen=True)
class Portion:
    grams: float
    low: float
    high: float
    basis: str  # "dish", "category" or "all": what the weight was learned from


def conformal_quantile(errors, coverage=COVERAGE) -> float:
    """The k-th smallest error, k = ceil((n + 1) * coverage). Infinite when n is too small to promise that."""
    k = math.ceil((len(errors) + 1) * coverage)
    return sorted(errors)[k - 1] if k <= len(errors) else math.inf


class MassModel:
    def __init__(self, params: dict):
        self.p = params
        self.categories = {d: row["category"] for d, row in load_dishes().items()}

    @classmethod
    def load(cls, path=SAVED):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def save(self, path=SAVED):
        Path(path).write_text(json.dumps(self.p, indent=1, sort_keys=True) + "\n", encoding="utf-8")

    @classmethod
    def fit(cls, truth, train):
        """truth: as eval.ground_truth.load()"""
        model = cls._fit_weights(truth, train)
        model._fit_spread(truth, train)
        return model

    @classmethod
    def _fit_weights(cls, truth, train):
        model = cls({"dish": {}, "category": {}, "all": 0.0, "spread": {}})
        by_dish, by_category = defaultdict(list), defaultdict(list)
        for _, dish, grams in _pairs(truth, train):
            by_dish[dish].append(grams)
        for dish, grams in by_dish.items():  # one vote per dish, so a common dish does not set its category
            by_category[model.categories.get(dish)].append(median(grams))
        model.p["dish"] = {d: median(g) for d, g in by_dish.items() if len(g) >= MIN_PLATES}
        model.p["category"] = {c: median(g) for c, g in by_category.items() if c}
        model.p["all"] = median(median(g) for g in by_dish.values())
        return model

    def _fit_spread(self, truth, train):
        # Errors are relative, |log(true / predicted)|: 20 g off matters for chutney, not for rice.
        found = defaultdict(list)
        for day in sorted({p.split("/")[0] for p in train}):
            others = [p for p in train if not p.startswith(day)]
            if not others:
                raise ValueError("a range needs plates from at least two days")
            model = self._fit_weights(truth, others)
            for plate, dish, grams in _pairs(truth, [p for p in train if p.startswith(day)]):
                guess, basis = model._grams(dish)
                error = abs(math.log(grams / guess))
                if basis == "dish":
                    found["dish"].append(error)
                    found[self.categories.get(dish)].append(error)
                else:
                    found["unseen"].append(error)
        # A dish that was never weighed is never given a tighter range than one that was.
        found["unseen"] = found["unseen"] if len(found["unseen"]) >= MIN_ERRORS else found["dish"] + found["unseen"]
        self.p["spread"] = {k: round(conformal_quantile(v), 4) for k, v in found.items()
                            if k and len(v) >= (MIN_ERRORS if k not in ("dish", "unseen") else 1)}
        self.p["spread"]["unseen"] = max(self.p["spread"]["unseen"], self.p["spread"]["dish"])

    def _grams(self, dish) -> tuple[float, str]:
        if dish in self.p["dish"]:
            return self.p["dish"][dish], "dish"
        category = self.categories.get(dish)
        if category in self.p["category"]:
            return self.p["category"][category], "category"
        return self.p["all"], "all"

    def predict(self, dish: str) -> Portion:
        """Weight of everything of this dish on the plate, however many pieces it is in."""
        grams, basis = self._grams(dish)
        spreads = self.p["spread"]
        spread = spreads.get(self.categories.get(dish), spreads["dish"]) if basis == "dish" else spreads["unseen"]
        return Portion(round(grams, 1), round(grams * math.exp(-spread), 1), round(grams * math.exp(spread), 1), basis)


def _pairs(truth, plates):
    for plate in sorted(plates):
        for dish, grams in truth[plate]["grams"].items():
            if grams:
                yield plate, dish, grams


def errors(model, truth, plates) -> dict:
    rows = [(model.predict(d), g) for _, d, g in _pairs(truth, plates)]
    return {"portions": len(rows),
            "mae_g": mean(abs(p.grams - g) for p, g in rows),
            "mape_pct": 100 * mean(abs(p.grams - g) / g for p, g in rows),
            "in_range_pct": 100 * mean(p.low <= g <= p.high for p, g in rows),
            "own_dish_pct": 100 * mean(p.basis == "dish" for p, _ in rows)}


def tray_totals(model, cache) -> dict:
    """Six-part RASOI trays: predicted weight of everything on the tray against the scale in the photo.

    The dish names are the true ones. Trays with bowls are left out: the bowl may be on the scale too.
    """
    from vision.data import SHARED, load_labels, plate_number, read_boxes
    labels, truth = load_labels(), {}
    with open(READINGS, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            truth[r["photo_set"], int(r["plate"])] = float(r["total_g"])
    sheets = {"composite": Path(cache) / SHARED / "COMPOSITE THALI/ANNOTATION/Annotation.xlsx",
              "validation": Path(cache) / "rasoi/Validation Set/Validation Set/validation_set.xlsx"}
    rows = []
    for name, sheet in sheets.items():
        for photo, boxes in read_boxes(sheet, labels).items():
            total = truth.get((name, plate_number(photo)))
            if total and len(boxes) >= 5:
                rows.append((sum(model.predict(d).grams for d in {b[0] for b in boxes}), total))
    middle = median(t for _, t in rows)
    return {"trays": len(rows), "mae_g": mean(abs(p - t) for p, t in rows), "bias_g": mean(p - t for p, t in rows),
            "mape_pct": 100 * mean(abs(p - t) / t for p, t in rows),
            "mape_pct_if_always_the_middle_tray": 100 * mean(abs(middle - t) / t for _, t in rows)}


def leave_day_out(truth, plates) -> dict:
    """Fit without one serving day, score on it. Harder than val, and closer to a new kitchen."""
    rows = []
    for day in sorted({p.split("/")[0] for p in plates}):
        model = MassModel.fit(truth, [p for p in plates if not p.startswith(day)])
        rows.append(errors(model, truth, [p for p in plates if p.startswith(day)]))
    total = sum(r["portions"] for r in rows)
    return {"portions": total} | {k: sum(r[k] * r["portions"] for r in rows) / total for k in rows[0] if k != "portions"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--trays", metavar="CACHE", help="folder that holds rasoi/, as in vision/data.py")
    args = ap.parse_args()
    truth, train, val = load_truth(), read_split("train"), read_split("val")
    show = lambda r: "  ".join(f"{k} {v:.1f}" for k, v in r.items())
    if args.trays:
        print("RASOI trays:", show(tray_totals(MassModel.load(), args.trays)))
        return
    if args.score:
        print("val, same serving days:", show(errors(MassModel.load(), truth, val)))
        print("train, unseen day:     ", show(leave_day_out(truth, train)))
        return
    model = MassModel.fit(truth, train)
    model.save()
    print(f"saved {SAVED.name}: {len(model.p['dish'])} dishes, spread: {model.p['spread']}")


if __name__ == "__main__":
    main()
