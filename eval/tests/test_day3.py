import csv
import json
import tempfile
import unittest
from pathlib import Path

from eval.evaluate import evaluate
from eval.ground_truth import PUBLISHED, build, load
from nutrition.dishes import build_index, resolve
from nutrition.table import load_table, nutrients_for


def meal(pipeline, *items, kcal_off=0.0):
    """A valid result. items are (dish_id, grams)."""
    out = []
    for dish, grams in items:
        n = nutrients_for(dish, grams)
        n["nutrients"]["kcal"] += kcal_off / len(items)
        out.append({"dish": dish, "grams": grams, **n})
    keys = ("kcal", "protein_g", "carbs_g", "fat_g", "sodium_mg")
    return {"pipeline": pipeline, "items": out, "latency_ms": 100,
            "totals": {k: sum(i["nutrients"][k] for i in out) for k in keys}}


class GroundTruthTest(unittest.TestCase):
    def test_saved_file_covers_the_dataset(self):
        plates = load()
        self.assertEqual(len(plates), 282)
        self.assertEqual(sum(len(p["grams"]) for p in plates.values()), 3279)

    def test_plate_total_is_the_sum_of_its_dishes(self):
        plate = load()["20250512/Set1"]
        table = load_table()
        want = sum(table[d]["kcal"] * g / 100 for d, g in plate["grams"].items())
        self.assertAlmostEqual(plate["nutrients"]["kcal"], want, delta=1)

    def test_published_plates_match_the_weights(self):
        plates, index, totals = load(), build_index(), {}
        with open(PUBLISHED, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                self.assertEqual(plates[row["plate_id"]]["grams"][resolve(row["label"], index)], float(row["grams"]))
                totals[row["plate_id"]] = totals.get(row["plate_id"], 0) + float(row["kcal"])
        for plate_id, total in totals.items():
            self.assertAlmostEqual(plates[plate_id]["published_kcal"], total, delta=3)

    def test_problem_rows_are_flagged(self):
        rows = build({"d": {
            "a": [{"food_item": "steamed-rice", "weight": 0}],
            "b": [{"food_item": "non-spicy-curry", "weight": 90}],
            **{f"s{i}": [{"food_item": "raita", "weight": 145}] for i in range(10)}}})
        self.assertEqual([r["flag"] for r in rows[:3]], ["bad_weight", "no_nutrition", "standard_portion"])
        with self.assertRaises(ValueError):
            build({"d": {"a": [{"food_item": "pizza", "weight": 90}]}})
        self.assertEqual(rows[0]["published_kcal"], "")
        self.assertGreater(rows[1]["published_kcal"], 0)  # the authors have calories for this dish, we do not


class EvaluateTest(unittest.TestCase):
    TRUTH = {
        "p1": {"grams": {"steamed_rice": 200.0, "dal_tadka": 100.0}, "nutrients": None},
        "p2": {"grams": {"curd": 100.0}, "nutrients": None},
    }

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.truth = {k: dict(v) for k, v in self.TRUTH.items()}
        self.truth["p1"]["nutrients"] = meal("vlm", ("steamed_rice", 200), ("dal_tadka", 100))["totals"]

    def save(self, name, *rows):
        path = Path(self.dir.name) / name
        path.write_text("\n".join(json.dumps({"image_id": i, "plate_id": p, "result": r}) for i, p, r in rows))
        return path

    def test_perfect_prediction(self):
        f = self.save("a", ("1", "p1", meal("hybrid", ("steamed_rice", 200), ("dal_tadka", 100))),
                      ("2", "p2", meal("hybrid", ("curd", 100))))
        [r] = evaluate([f], {"p1", "p2"}, self.truth)
        self.assertEqual((r["dish_macro_f1"], r["mass_mae_g"], r["kcal_mae"]), (1, 0, 0))
        self.assertEqual((r["photos"], r["nutrient_photos"]), (2, 1))  # p2 has no complete total

    def test_known_errors(self):
        # Rice 50 g too heavy, dal missed, papad invented.
        f = self.save("a", ("1", "p1", meal("vlm", ("steamed_rice", 250), ("papad", 10))))
        [r] = evaluate([f], {"p1"}, self.truth)
        self.assertEqual((r["dish_precision"], r["dish_recall"], r["dish_micro_f1"]), (0.5, 0.5, 0.5))
        self.assertEqual(r["dish_macro_f1"], 0.5)
        self.assertEqual((r["mass_mae_g"], r["mass_pairs"]), (50, 1))

    def test_calorie_error_and_sign(self):
        f = self.save("a", ("1", "p1", meal("vlm", ("steamed_rice", 200), ("dal_tadka", 100), kcal_off=-40)))
        [r] = evaluate([f], {"p1"}, self.truth)
        self.assertAlmostEqual(r["kcal_mae"], 40)
        self.assertAlmostEqual(r["kcal_bias"], -40)

    def test_published_calories_are_scored_separately(self):
        self.truth["p2"]["published_kcal"] = 100.0
        f = self.save("a", ("2", "p2", meal("vlm", ("curd", 100))))
        [r] = evaluate([f], {"p2"}, self.truth)
        self.assertEqual((r["nutrient_photos"], r["published_photos"]), (0, 1))
        self.assertAlmostEqual(r["published_kcal_bias"], nutrients_for("curd", 100)["nutrients"]["kcal"] - 100)

    def test_a_split_dish_is_added_up(self):
        f = self.save("a", ("1", "p1", meal("vlm", ("steamed_rice", 120), ("steamed_rice", 80), ("dal_tadka", 100))))
        [r] = evaluate([f], {"p1"}, self.truth)
        self.assertEqual((r["mass_mae_g"], r["dish_precision"]), (0, 1))

    def test_unfair_or_broken_input_is_refused(self):
        rice, curd = meal("vlm", ("steamed_rice", 200)), meal("vlm", ("curd", 100))
        both = self.save("both", ("1", "p1", rice), ("2", "p2", curd))
        one = self.save("one", ("1", "p1", meal("hybrid", ("steamed_rice", 200))))
        bad = self.save("bad", ("1", "p1", {**rice, "totals": {**rice["totals"], "kcal": 9999}}))
        for files, plates in (([one], {"p1", "p2"}), ([both, one], None), ([bad], None),
                              ([both, both], None), ([self.save("x", ("1", "nope", rice))], None)):
            with self.assertRaises(SystemExit):
                evaluate(files, plates, self.truth)


if __name__ == "__main__":
    unittest.main()
