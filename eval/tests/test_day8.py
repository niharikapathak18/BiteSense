import unittest
from pathlib import Path

from eval.compare import guesses, report
from eval.ground_truth import load
from eval.video_plates import truth_rows

RESULTS = Path(__file__).parent.parent / "results"


class CompareTest(unittest.TestCase):
    def test_guess_ignores_the_photo(self):
        plate = lambda kcal, grams: {"grams": {"curd": grams}, "nutrients": {"kcal": kcal}}
        got = guesses({"t": plate(1000, 150)}, {"a": plate(700, 100), "b": plate(900, 120)}, {("t", "curd")})
        self.assertEqual((got["kcal_mae"], got["kcal_mape_pct"], got["mass_mae_g"]), (200, 20, 40))
        self.assertNotIn("published_kcal_mae", got)

    def test_video_plates(self):
        rows = truth_rows()
        self.assertEqual(len({r["plate_id"] for r in rows}), 12)
        self.assertEqual(sum(r["flag"] == "no_weight" for r in rows), 45)

    def test_saved_comparison_is_current(self):
        for folder in RESULTS.glob("gemini-*"):
            text = report([folder / "vlm.jsonl", folder / "hybrid.jsonl"], load(RESULTS / "truth.csv"))
            self.assertTrue((folder / "comparison.md").read_text(encoding="utf-8").endswith(text), folder.name)


if __name__ == "__main__":
    unittest.main()
