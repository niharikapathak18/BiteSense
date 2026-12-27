"""Turns what the vision models saw into the shared result format (nutrition.schema.MealResult).

This file needs no deep-learning package, so the app and the tests can use it on their own.
"""
import json
from collections import defaultdict
from dataclasses import dataclass
from statistics import median

import numpy as np

from nutrition.dishes import load_dishes
from nutrition.schema import Item, MealResult, Nutrients, sum_nutrients
from nutrition.table import load_table, nutrients_for
from vision.mass import MassModel


@dataclass
class Detection:
    dish: str                                  # dish_id from nutrition/dishes.csv
    confidence: float
    bbox: tuple[float, float, float, float]    # x1, y1, x2, y2 in pixels of the original photo
    mask: np.ndarray | None = None             # bool, height x width of the original photo

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return float(self.mask.sum()) if self.mask is not None and self.mask.any() else (x2 - x1) * (y2 - y1)


def encode_mask(mask: np.ndarray) -> str:
    """COCO's uncompressed run-length format as JSON: column by column, starting with the zeros."""
    flat = np.asarray(mask, dtype=bool).flatten(order="F")
    edges = np.flatnonzero(np.diff(flat)) + 1
    counts = np.diff(np.concatenate([[0], edges, [flat.size]])).tolist()
    return json.dumps({"size": list(mask.shape), "counts": ([0] if flat.size and flat[0] else []) + counts})


def decode_mask(rle: str) -> np.ndarray:
    data = json.loads(rle)
    values = np.arange(len(data["counts"])) % 2 == 1
    return np.repeat(values, data["counts"]).reshape(data["size"], order="F")


def nutrients_of(dish: str, grams: float, table, categories) -> tuple[Nutrients, str]:
    if dish in table:
        found = nutrients_for(dish, grams, table)
        return Nutrients(**found["nutrients"]), found["source"]
    category = categories.get(dish)
    rows = [r for d, r in table.items() if categories.get(d) == category] or list(table.values())
    values = {f: round(median(r[f] for r in rows) * grams / 100, 1) for f in Nutrients.model_fields}
    return Nutrients(**values), f"estimate: middle value of our {category or 'known'} dishes, no recipe for this one"


def build_result(detections: list[Detection], latency_ms: float, plate_area: float | None = None,
                 mass: MassModel | None = None) -> MealResult:
    """plate_area: pixels of the plate, or of the photo if unknown. Only used once the mass model uses area.

    The mass model weighs a dish as a whole, so two rotis share the weight of "roti on this plate" by area.
    """
    mass, table = mass or MassModel.load(), load_table()
    categories = {d: row["category"] for d, row in load_dishes().items()}
    pieces = defaultdict(list)
    for d in detections:
        pieces[d.dish].append(d)
    items = []
    for dish, group in pieces.items():
        total = sum(d.area for d in group)
        portion = mass.predict(dish, total / plate_area if plate_area else None)
        for d in group:
            share = d.area / total if total else 1 / len(group)
            grams = round(portion.grams * share, 1)
            nutrients, source = nutrients_of(dish, grams, table, categories)
            items.append(Item(
                dish=dish, confidence=round(min(1.0, d.confidence), 3), bbox=tuple(round(v, 1) for v in d.bbox),
                mask_rle=encode_mask(d.mask) if d.mask is not None and d.mask.any() else None, grams=grams,
                grams_range=(min(grams, round(portion.low * share, 1)), max(grams, round(portion.high * share, 1))),
                nutrients=nutrients, source=source))
    return MealResult(pipeline="conventional", items=items, totals=sum_nutrients(items), latency_ms=latency_ms)
