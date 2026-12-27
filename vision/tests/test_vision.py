import math
import unittest

import numpy as np

from eval.ground_truth import load
from nutrition.schema import MealResult
from vision.mass import MassModel, conformal_quantile
from vision.metrics import map50, miou
from vision.result import Detection, build_result, decode_mask, encode_mask
from vision.split import make_split, read_split


class Split(unittest.TestCase):
    def test_saved_split_is_complete_and_current(self):
        parts = {n: read_split(n) for n in ("train", "val", "test")}
        self.assertEqual(parts, {n: set(p) for n, p in make_split(load()).items()})
        self.assertEqual(sum(map(len, parts.values())), len(load()))
        self.assertEqual(set.union(*parts.values()), set(load()))

    def test_order_of_input_does_not_matter(self):
        plates = sorted(load())
        self.assertEqual(make_split(plates), make_split(plates[::-1]))


class Mass(unittest.TestCase):
    def test_conformal_quantile(self):
        self.assertEqual(conformal_quantile(list(range(1, 10)), 0.8), 8)
        self.assertEqual(conformal_quantile([1, 2], 0.8), math.inf)

    def test_saved_model_is_current(self):
        self.assertEqual(MassModel.load().p, MassModel.fit(load(), read_split("train")).p)

    def test_unweighed_dish_uses_its_category_and_a_wider_range(self):
        model = MassModel.load()
        known, unseen = model.predict("sambar"), model.predict("dal_makhani")
        self.assertEqual((known.basis, unseen.basis), ("dish", "category"))
        self.assertGreater(unseen.high / unseen.low, known.high / known.low)
        self.assertTrue(known.low < known.grams < known.high)

    def test_area_is_learned_when_there_are_photos(self):
        plates = [f"d{i % 3}/{i}" for i in range(60)]
        truth = {p: {"grams": {"sambar": 100.0 + i}} for i, p in enumerate(plates)}
        areas = {(p, "sambar"): truth[p]["grams"]["sambar"] / 1000 for p in plates}
        model = MassModel.fit(truth, plates, areas)
        self.assertTrue(model.uses_area)
        self.assertAlmostEqual(model.predict("sambar", 0.12).grams, 120, delta=1)
        self.assertFalse(MassModel.fit(truth, plates).uses_area)


class Result(unittest.TestCase):
    def test_mask_round_trip(self):
        rng = np.random.default_rng(0)
        for mask in (rng.random((7, 5)) > 0.5, np.zeros((3, 4), bool), np.ones((3, 4), bool)):
            np.testing.assert_array_equal(decode_mask(encode_mask(mask)), mask)

    def test_two_rotis_share_one_weight(self):
        one = build_result([Detection("chapati", 0.9, (0, 0, 10, 10))], 5)
        two = build_result([Detection("chapati", 0.9, (0, 0, 10, 10)), Detection("chapati", 0.8, (20, 0, 30, 30))], 5)
        self.assertAlmostEqual(sum(i.grams for i in two.items), one.items[0].grams, delta=0.2)
        self.assertLess(two.items[0].grams, two.items[1].grams)

    def test_dish_without_recipe_and_empty_photo(self):
        result = build_result([Detection("non_spicy_curry", 0.7, (0, 0, 10, 10))], 5)
        self.assertIn("estimate", result.items[0].source)
        MealResult.model_validate_json(result.model_dump_json())
        self.assertEqual(build_result([], 5).totals.kcal, 0)


class Metrics(unittest.TestCase):
    def test_map50(self):
        truth = {"a": [("dal", (0, 0, 10, 10)), ("rice", (20, 20, 30, 30))]}
        exact = {"a": [("dal", 0.9, (0, 0, 10, 10)), ("rice", 0.9, (20, 20, 30, 30))]}
        self.assertEqual(map50(exact, truth)[0], 1.0)
        self.assertEqual(map50({"a": [("dal", 0.9, (0, 0, 10, 10))]}, truth)[0], 0.5)
        twice = {"a": [("dal", 0.9, (50, 50, 60, 60)), ("dal", 0.8, (0, 0, 10, 10)), ("dal", 0.7, (0, 0, 10, 10))]}
        self.assertEqual(map50(twice, truth)[1]["dal"], 0.5)

    def test_miou(self):
        true = np.array([[1, 1], [2, 0]])
        self.assertEqual(miou([(true, true)])[0], 1.0)
        self.assertEqual(miou([(np.array([[1, 0], [2, 0]]), true)])[0], 0.75)


if __name__ == "__main__":
    unittest.main()
