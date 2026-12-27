"""No network and no key needed: the model is replaced by prepared answers."""
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient
from PIL import Image

from api import main, pipelines
from api.ranges import add_ranges, measure, total_range
from nutrition.schema import Item, MealResult, sum_nutrients
from nutrition.table import nutrients_for
from nutrition.vlm import QuotaError, VLMError

PROFILE = {"age": 20, "sex": "female", "weight_kg": 55}


def meal(*portions, pipeline="hybrid"):
    items = [Item(dish=d, grams=g, **nutrients_for(d, g)) for d, g in portions]
    return MealResult(pipeline=pipeline, items=items, totals=sum_nutrients(items), latency_ms=5)


def jpeg():
    out = io.BytesIO()
    Image.new("RGB", (40, 30), "orange").save(out, "JPEG")
    return out.getvalue()


class ApiTest(unittest.TestCase):
    def setUp(self):
        self.web = TestClient(main.app)
        main.limiter = main.Limiter()

    def analyze(self, data=None, pipeline="hybrid", **run):
        with mock.patch.object(pipelines, "run", **run) as called:
            answer = self.web.post("/api/analyze", files={"photo": ("p.jpg", data or jpeg())}, data={"pipeline": pipeline})
        self.called = called
        return answer

    def edit(self, result, **change):
        return self.web.post("/api/edit", json={"result": result.model_dump(), **change})

    def test_photo_gives_dishes_with_names_and_ranges_and_is_deleted(self):
        answer = self.analyze(return_value=meal(("steamed_rice", 100), ("dal_tadka", 150))).json()
        self.assertEqual([v["name"] for v in answer["view"]], ["Steamed rice", "Dal tadka"])
        low, high = answer["result"]["items"][0]["grams_range"]
        self.assertTrue(low < 100 < high)
        self.assertTrue(answer["kcal_range"][0] < answer["result"]["totals"]["kcal"] < answer["kcal_range"][1])
        self.assertFalse(Path(self.called.call_args.args[1]).exists())

    def test_files_that_are_not_photos_are_refused_before_the_model_is_asked(self):
        self.assertEqual(self.analyze(b"<svg onload=alert(1)>").status_code, 415)
        self.called.assert_not_called()
        self.assertEqual(self.analyze(b"x" * (main.MAX_BYTES + 1)).status_code, 413)

    def test_model_errors_do_not_leak_details(self):
        for error, status in ((QuotaError("key abc123"), 429), (VLMError("key abc123"), 502)):
            with self.assertLogs("bitesense"):
                answer = self.analyze(side_effect=error)
            self.assertEqual(answer.status_code, status)
            self.assertNotIn("abc123", answer.text)

    def test_limits(self):
        for _ in range(main.PER_MINUTE):
            self.assertEqual(self.analyze(return_value=meal(("curd", 100))).status_code, 200)
        self.assertEqual(self.analyze(return_value=meal(("curd", 100))).status_code, 429)
        main.limiter = main.Limiter()
        with mock.patch.object(main, "PER_DAY", 0):
            self.assertEqual(self.analyze(return_value=meal(("curd", 100))).status_code, 429)

    def test_missing_pipeline_says_so(self):
        answer = self.web.post("/api/analyze", files={"photo": ("p.jpg", jpeg())}, data={"pipeline": "conventional"})
        if not pipelines.available()["conventional"]:
            self.assertEqual(answer.status_code, 503)

    def test_new_weight_scales_and_loses_its_range(self):
        result = add_ranges(meal(("steamed_rice", 100), ("curd", 100)))
        answer = self.edit(result, index=0, grams=200).json()
        item = answer["result"]["items"][0]
        self.assertAlmostEqual(item["nutrients"]["kcal"], 2 * result.items[0].nutrients.kcal, delta=0.2)
        self.assertIsNone(item["grams_range"])
        self.assertEqual(answer["view"][0]["kcal_range"], [item["nutrients"]["kcal"]] * 2)

    def test_new_dish_uses_the_table_and_keeps_the_weight_range(self):
        answer = self.edit(add_ranges(meal(("dal_tadka", 100), pipeline="vlm")), index=0, dish="sambar").json()["result"]
        self.assertEqual(answer["items"][0]["nutrients"], nutrients_for("sambar", 100)["nutrients"])
        self.assertIsNotNone(answer["items"][0]["grams_range"])

    def test_add_remove_and_bad_edits(self):
        result = meal(("curd", 100))
        self.assertEqual(len(self.edit(result, dish="papad", grams=10).json()["result"]["items"]), 2)
        self.assertEqual(self.edit(result, index=0, grams=0).json()["result"]["items"], [])
        for bad in ({"index": 5, "grams": 10}, {"dish": "pizza", "grams": 10}, {"dish": "papad"}, {"grams": 10}, {"dish": "papad", "grams": 0}):
            self.assertEqual(self.edit(result, **bad).status_code, 422, bad)

    def test_advice_and_targets(self):
        body = {"result": meal(("steamed_rice", 600)).model_dump(), "profile": PROFILE}
        self.assertIn("not medical advice", self.web.post("/api/advice", json=body).json()["text"])
        self.assertGreater(self.web.post("/api/targets", json=PROFILE).json()["kcal"], 1000)
        self.assertEqual(self.web.post("/api/targets", json=PROFILE | {"age": 12}).status_code, 422)

    def test_pages_and_headers(self):
        page = self.web.get("/")
        self.assertIn("BiteSense", page.text)
        self.assertIn("default-src 'self'", page.headers["content-security-policy"])
        self.assertEqual(self.web.get("/../.env").status_code, 404)
        self.assertTrue(all(d["name"] for d in self.web.get("/api/dishes").json()))


class RangeTest(unittest.TestCase):
    def test_total_adds_lows_and_highs(self):
        result = add_ranges(meal(("steamed_rice", 100), ("papad", 10)))
        low, high = total_range(result.items)
        self.assertTrue(low < result.totals.kcal < high)

    def test_measure_reads_the_evaluation_files(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "t.csv").write_text("plate_id,dish_id,grams\nP1,curd,150\nP1,papad,\n")
            row = '{"plate_id": "P1", "result": {"items": [{"dish": "curd", "grams": 100}, {"dish": "papad", "grams": 9}]}}\n'
            Path(d, "r.jsonl").write_text(row)
            self.assertEqual(measure(Path(d, "r.jsonl"), Path(d, "t.csv")), {"small": [], "large": [1.5]})


if __name__ == "__main__":
    unittest.main()
