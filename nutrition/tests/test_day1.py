import copy
import unittest

from pydantic import ValidationError

from nutrition.dishes import build_index, load_dataset_labels, load_dishes, load_ingredients, resolve
from nutrition.schema import MealResult

GOOD = {
    "pipeline": "hybrid",
    "items": [
        {"dish": "dal_tadka", "confidence": 0.91, "bbox": [10, 20, 200, 220], "grams": 180,
         "grams_range": [150, 210], "source": "IFCT 2017 recipe: dal tadka",
         "nutrients": {"kcal": 210, "protein_g": 10.4, "carbs_g": 26.1, "fat_g": 7.2}},
        {"dish": "steamed_rice", "grams": 150, "source": "IFCT 2017 A015",
         "nutrients": {"kcal": 195, "protein_g": 4.0, "carbs_g": 42.0, "fat_g": 0.4}},
    ],
    "totals": {"kcal": 405, "protein_g": 14.4, "carbs_g": 68.1, "fat_g": 7.6},
    "recommendation": "",
    "latency_ms": 850,
}


class SchemaTest(unittest.TestCase):
    def broken(self, edit):
        bad = copy.deepcopy(GOOD)
        edit(bad)
        with self.assertRaises(ValidationError):
            MealResult.model_validate(bad)

    def test_good_result_survives_json_round_trip(self):
        first = MealResult.model_validate(GOOD)
        self.assertEqual(MealResult.model_validate_json(first.model_dump_json()), first)

    def test_empty_plate_is_valid(self):
        zero = dict.fromkeys(("kcal", "protein_g", "carbs_g", "fat_g"), 0)
        MealResult.model_validate({**GOOD, "items": [], "totals": zero})

    def test_bad_results_are_rejected(self):
        self.broken(lambda r: r["totals"].update(kcal=640))
        self.broken(lambda r: r["items"][0].update(gram=5))
        self.broken(lambda r: r["items"][0].update(grams=500))
        self.broken(lambda r: r["items"][0].update(bbox=[200, 20, 10, 220]))
        self.broken(lambda r: r["items"][0].update(dish="Dal Tadka"))
        self.broken(lambda r: r["items"][0].pop("source"))
        self.broken(lambda r: r.update(pipeline="yolo"))

    def test_sodium_is_optional_but_must_add_up(self):
        r = copy.deepcopy(GOOD)
        for item in r["items"]:
            item["nutrients"]["sodium_mg"] = 200
        r["totals"]["sodium_mg"] = 400
        MealResult.model_validate(r)
        r["totals"]["sodium_mg"] = 100
        with self.assertRaises(ValidationError):
            MealResult.model_validate(r)


class DishTest(unittest.TestCase):
    def setUp(self):
        self.dishes, self.ingredients = load_dishes(), load_ingredients()

    def test_every_dish_has_a_match_and_every_code_exists(self):
        for dish_id, row in self.dishes.items():
            codes = row["ifct_codes"] + row["usda_fdc_ids"]
            self.assertEqual(bool(codes), row["match_type"] != "needs_label_check", dish_id)
            for code in codes:
                self.assertIn(code, self.ingredients, dish_id)

    def test_dish_ids_fit_the_schema(self):
        for dish_id in self.dishes:
            MealResult.model_validate({**GOOD, "items": [{**GOOD["items"][0], "dish": dish_id}],
                                       "totals": GOOD["items"][0]["nutrients"]})

    def test_names_resolve(self):
        index = build_index(self.dishes)
        self.assertEqual(resolve("Roti", index), "chapati")
        self.assertEqual(resolve("DAL-FRY", index), "dal_tadka")
        self.assertIsNone(resolve("pizza", index))

    def test_every_dataset_label_resolves(self):
        labels, index = load_dataset_labels(), build_index(self.dishes)
        for name, count in (("ITD", 50), ("WED", 41)):
            rows = [r for r in labels if r["dataset"] == name]
            self.assertEqual(len(rows), count)
            # Two labels of one dataset must never merge, or macro-F1 would be wrong.
            self.assertEqual(len({r["dish_id"] for r in rows}), count)
            for r in rows:
                self.assertIn(r["dish_id"], self.dishes)
                self.assertEqual(resolve(r["label"], index), r["dish_id"])

    def test_edible_fats_have_energy(self):
        # The IFCT transcription stores 0 kJ for oils and ghee; we must not inherit that.
        for code in ("T012", "T013"):
            self.assertEqual(self.ingredients[code]["kcal"], 900)


if __name__ == "__main__":
    unittest.main()
