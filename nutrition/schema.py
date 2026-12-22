"""The one output schema every pipeline returns (roadmap, Day 1 contract 2).

    from nutrition.schema import MealResult
    result = MealResult.model_validate(some_dict)   # raises if the shape is wrong

FastAPI can use it directly: @app.post("/analyze", response_model=MealResult)
Print the JSON Schema for the frontend: python -m nutrition.schema
"""
import json
from typing import Annotated, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

NonNeg = Annotated[float, Field(ge=0, allow_inf_nan=False)]
# Totals may differ from the sum of the items by rounding only.
TOTALS_TOLERANCE = {"kcal": 2.0, "protein_g": 0.5, "carbs_g": 0.5, "fat_g": 0.5, "sodium_mg": 5.0}


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a misspelt key fails loudly


class Nutrients(_Strict):
    kcal: NonNeg
    protein_g: NonNeg
    carbs_g: NonNeg
    fat_g: NonNeg
    # Not in the roadmap's example. Optional, because the Day 6 recommender flags sodium.
    sodium_mg: Optional[NonNeg] = None


class Item(_Strict):
    dish: str = Field(pattern=r"^[a-z0-9]+(_[a-z0-9]+)*$", description="dish_id from dishes.csv")
    confidence: Optional[float] = Field(default=None, ge=0, le=1, description="null if the pipeline has none")
    bbox: Optional[tuple[NonNeg, NonNeg, NonNeg, NonNeg]] = Field(
        default=None, description="x1, y1, x2, y2 in pixels of the original image; null for VLM pipelines")
    mask_rle: Optional[str] = None
    grams: NonNeg
    grams_range: Optional[tuple[NonNeg, NonNeg]] = None
    nutrients: Nutrients = Field(description="for the whole portion, not per 100 g")
    source: str = Field(min_length=1, description="where the nutrient numbers came from")

    @model_validator(mode="after")
    def _check_geometry(self):
        if self.bbox and not (self.bbox[0] < self.bbox[2] and self.bbox[1] < self.bbox[3]):
            raise ValueError("bbox must be [x1, y1, x2, y2] with x1 < x2 and y1 < y2")
        if self.grams_range and not (self.grams_range[0] <= self.grams <= self.grams_range[1]):
            raise ValueError("grams must lie inside grams_range")
        return self


class MealResult(_Strict):
    pipeline: Literal["conventional", "vlm", "hybrid"]
    items: list[Item]
    totals: Nutrients
    recommendation: str = ""
    latency_ms: NonNeg

    @model_validator(mode="after")
    def _check_totals(self):
        expected = sum_nutrients(self.items)
        for key, tolerance in TOTALS_TOLERANCE.items():
            want, got = getattr(expected, key), getattr(self.totals, key)
            if want is None and got is None:
                continue
            if want is None or got is None or abs(want - got) > tolerance:
                raise ValueError(f"totals.{key} is {got}, but the items add up to {want}")
        return self


def sum_nutrients(items) -> Nutrients:
    """Add up the items. Sodium stays null unless every item reports it."""
    def total(key):
        values = [getattr(i.nutrients, key) for i in items]
        return None if None in values else round(sum(values), 2)

    out = {k: total(k) for k in ("kcal", "protein_g", "carbs_g", "fat_g")}
    out["sodium_mg"] = total("sodium_mg") if items else None
    return Nutrients(**out)


if __name__ == "__main__":
    print(json.dumps(MealResult.model_json_schema(), indent=2))
