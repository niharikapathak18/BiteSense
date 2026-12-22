import csv
import unittest

from nutrition.dishes import HERE, load_dishes, load_ingredients
from nutrition.schema import Nutrients
from nutrition.table import FIELDS, _read, build, load_table, nutrients_for


class TableTest(unittest.TestCase):
    def setUp(self):
        self.table, self.dishes, self.ingredients = load_table(), load_dishes(), load_ingredients()

    def test_saved_table_is_up_to_date(self):
        with open(HERE / "nutrients_per_100g.csv", newline="", encoding="utf-8") as f:
            saved = list(csv.DictReader(f))
        self.assertEqual(saved, [{k: str(v) for k, v in row.items()} for row in build()],
                         "run: python -m nutrition.table")

    def test_every_matchable_dataset_dish_is_in_the_table(self):
        want = {d for d, r in self.dishes.items()
                if r["datasets"] and r["match_type"] != "needs_label_check"}
        self.assertEqual(set(self.table), want)

    def test_recipes_use_the_codes_listed_in_dishes_csv(self):
        used = {}
        for row in _read("recipes.csv"):
            used.setdefault(row["dish_id"], set()).add(row["code"])
        for dish_id, codes in used.items():
            row = self.dishes[dish_id]
            self.assertEqual(codes, set(row["ifct_codes"] + row["usda_fdc_ids"]), dish_id)

    def test_only_fibre_may_be_blank(self):
        for row in _read("recipes.csv"):
            for field in FIELDS:
                if field != "fibre_g":
                    self.assertIsNotNone(self.ingredients[row["code"]][field], (row["code"], field))

    def test_values_are_physically_possible(self):
        for dish_id, r in self.table.items():
            solids = r["protein_g"] + r["carbs_g"] + r["fat_g"] + r["fibre_g"]
            self.assertLess(solids, 100, dish_id)
            atwater = 4 * r["protein_g"] + 4 * r["carbs_g"] + 9 * r["fat_g"]
            # Up to 2 kcal/g of fibre, plus rounding and small differences between databases.
            self.assertLess(abs(r["kcal"] - atwater - r["fibre_g"]), 0.1 * r["kcal"] + r["fibre_g"] + 3, dish_id)
            self.assertTrue(r["kcal_low"] <= r["kcal"] <= r["kcal_high"], dish_id)

    def test_rice_agrees_with_usda_cooked_rice(self):
        # USDA FDC 2708402, "Rice, cooked, NFS": 129 kcal per 100 g.
        self.assertAlmostEqual(self.table["steamed_rice"]["kcal"], 129, delta=6)

    def test_portion_lookup_scales_and_fits_the_schema(self):
        got = nutrients_for("dal_tadka", 200)
        self.assertAlmostEqual(got["nutrients"]["kcal"], 2 * self.table["dal_tadka"]["kcal"], places=1)
        Nutrients.model_validate(got["nutrients"])
        with self.assertRaises(KeyError):
            nutrients_for("sweet_unspecified", 50)


if __name__ == "__main__":
    unittest.main()
