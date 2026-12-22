import csv
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from eval.evaluate import evaluate
from eval.ground_truth import load
from eval.own_plates import convert
from nutrition import hybrid, vlm
from nutrition.table import nutrients_for

DISHES = {"dishes": [{"dish_id": "steamed_rice", "grams": 150, "confidence": 0.9},
                     {"dish_id": "Misal", "grams": 200}, {"dish_id": "curd", "grams": 80}]}


class FakeVLM(vlm.VLM):
    """Prepared answers instead of the internet."""

    def __init__(self, folder):
        super().__init__("stand-in", "http://unused", "x", folder)
        self.asked = []

    def _call(self, messages):
        prompt = messages[0]["content"][0]["text"]
        self.asked.append(prompt)
        if "List every separate dish" in prompt:
            return json.dumps(DISHES), 100
        names = [line[2:].split(":")[0] for line in prompt.splitlines() if line.startswith("- ")]
        return json.dumps({"portions": [{"dish_id": n, "kcal": 100, "protein_g": 1, "carbs_g": 2,
                                         "fat_g": 3, "sodium_mg": 4} for n in names]}), 10


class Day5Test(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)
        (self.dir / "photos").mkdir()
        self.photo("P01_top.jpg")
        self.vlm = FakeVLM(self.dir / "cache")

    def photo(self, name):
        Image.new("RGB", (60, 40), "orange").save(self.dir / "photos" / name)
        return self.dir / "photos" / name

    def weights(self, *rows):
        path = self.dir / "weights.csv"
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            csv.writer(f).writerows([["plate_id", "dish", "grams"], *rows])
        return path

    def test_hybrid_uses_the_table_and_says_when_it_cannot(self):
        rice, misal, curd = hybrid.analyze(self.dir / "photos/P01_top.jpg", self.vlm).items
        self.assertEqual(rice.nutrients.model_dump(), nutrients_for("steamed_rice", 150)["nutrients"])
        self.assertEqual((misal.dish, misal.nutrients.kcal), ("misal", 100))
        self.assertIn("VLM estimate", misal.source)
        self.assertIn("USDA", curd.source)
        self.assertEqual(self.vlm.asked[1].count("\n- "), 1)  # only the missing dish is asked about

    def test_both_pipelines_see_the_same_dishes(self):
        photo = self.dir / "photos/P01_top.jpg"
        a, b = vlm.analyze(photo, self.vlm), hybrid.analyze(photo, self.vlm)
        self.assertEqual([(i.dish, i.grams) for i in a.items], [(i.dish, i.grams) for i in b.items])
        self.assertNotEqual(a.totals.kcal, b.totals.kcal)
        self.assertEqual(sum("List every separate dish" in p for p in self.vlm.asked), 1)

    def test_own_plates_through_to_the_score(self):
        self.photo("P01_side.jpg")
        self.assertEqual(convert(self.weights(["P01", "Rice", 150], ["P01", "dahi", 100]), self.dir / "photos"), (1, 2))
        files = []
        for name, module in (("vlm", vlm), ("hybrid", hybrid)):
            files.append(self.dir / f"{name}.jsonl")
            self.assertEqual(vlm.run_batch(self.dir / "photos.csv", files[-1], self.vlm, module.analyze), [])
        rows = evaluate(files, truth=load(self.dir / "ground_truth.csv"))
        self.assertEqual([r["pipeline"] for r in rows], ["vlm", "hybrid"])
        self.assertEqual({r["mass_mae_g"] for r in rows}, {10})  # curd is 20 g off, rice is exact

    def test_problems_are_all_listed(self):
        self.photo("P09_top.jpg")
        path = self.weights(["P01", "steemed rice", 150], ["P01", "curd", "abc"], ["P02", "papad", 9])
        with self.assertRaises(SystemExit) as stop:
            convert(path, self.dir / "photos")
        for text in ("did you mean steamed_rice", "grams is 'abc'", "no weights for plate P09", "P02 has weights but no photo"):
            self.assertIn(text, str(stop.exception))
        self.assertFalse((self.dir / "ground_truth.csv").exists())


if __name__ == "__main__":
    unittest.main()
