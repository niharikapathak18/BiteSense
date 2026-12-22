import csv
import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

from PIL import Image

from nutrition.vlm import MAX_SIDE, VLM, VLMError, analyze, prepare_photo, run_batch

DISHES = {"dishes": [{"dish_id": "Phulka", "grams": 60, "confidence": 0.9},
                     {"dish_id": "Misal Pav", "grams": 200}]}
NUTRIENTS = {"portions": [
    {"dish_id": "chapati", "kcal": 150, "protein_g": 5, "carbs_g": 30, "fat_g": 1, "sodium_mg": 140},
    {"dish_id": "misal_pav", "kcal": 340, "protein_g": 11, "carbs_g": 45, "fat_g": 13, "sodium_mg": 700}]}


class StandInModel(BaseHTTPRequestHandler):
    """Answers like an OpenAI-style server, from a list of prepared replies."""

    def do_POST(self):
        self.server.requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        text, status = self.server.replies.pop(0), 200
        if isinstance(text, tuple):  # (HTTP status, error text)
            status, text = text
        body = json.dumps({"id": "x", "object": "chat.completion", "created": 0, "model": "stand-in",
                           "choices": [{"index": 0, "finish_reason": "stop",
                                        "message": {"role": "assistant", "content": text}}]}).encode()
        body = body if status == 200 else text.encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


class VLMTest(unittest.TestCase):
    def setUp(self):
        self.server = HTTPServer(("127.0.0.1", 0), StandInModel)
        self.server.requests, self.server.replies = [], []
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)
        self.photo = self.dir / "plate.jpg"
        Image.new("RGB", (3000, 1500), "orange").save(self.photo)
        self.vlm = VLM("stand-in", f"http://127.0.0.1:{self.server.server_port}/v1", "test", self.dir / "cache")

    def reply(self, *answers):
        self.server.replies += [a if isinstance(a, (str, tuple)) else json.dumps(a) for a in answers]

    def test_full_run(self):
        self.reply("Here you go:\n```json\n" + json.dumps(DISHES) + "\n```", NUTRIENTS)
        result = analyze(self.photo, self.vlm)
        self.assertEqual([i.dish for i in result.items], ["chapati", "misal_pav"])  # alias mapped, unknown kept
        self.assertEqual((result.pipeline, result.totals.kcal, result.totals.sodium_mg), ("vlm", 490, 840))
        first = self.server.requests[0]["messages"][0]["content"]
        self.assertIn("steamed_rice", first[0]["text"])
        self.assertTrue(first[1]["image_url"]["url"].startswith("data:image/jpeg;base64,"))

    def test_second_run_uses_saved_answers(self):
        self.reply(DISHES, NUTRIENTS)
        first = analyze(self.photo, self.vlm)
        self.assertEqual(analyze(self.photo, self.vlm), first)
        self.assertEqual(len(self.server.requests), 2)

    def test_bad_answer_is_asked_again_once(self):
        wrong_order = {"portions": NUTRIENTS["portions"][::-1]}
        self.reply(DISHES, wrong_order, NUTRIENTS)
        self.assertEqual(analyze(self.photo, self.vlm).totals.kcal, 490)
        self.reply("no idea", '{"dishes": [{"dish_id": "curd", "grams": -5}]}')
        other = self.dir / "other.jpg"
        Image.new("RGB", (100, 100), "white").save(other)
        with self.assertRaises(VLMError):
            analyze(other, self.vlm)

    @mock.patch("nutrition.vlm.time.sleep")
    def test_busy_service_is_tried_again(self, sleep):
        self.reply((503, "busy"), (429, "Please retry in 12.5s."), DISHES, NUTRIENTS)
        self.assertEqual(analyze(self.photo, self.vlm).totals.kcal, 490)
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [20, 13.5])

    @mock.patch("nutrition.vlm.time.sleep")
    def test_batch_stops_at_a_daily_limit(self, sleep):
        (self.dir / "photos.csv").write_text("image_id,plate_id,path\n1,a,plate.jpg\n2,b,plate.jpg\n")
        self.reply((429, "Please retry in 19h37m33.2s."))
        self.assertEqual(run_batch(self.dir / "photos.csv", self.dir / "out.jsonl", self.vlm), ["1", "2"])
        self.assertEqual(len(self.server.requests), 1)  # no quota wasted on retries or the second photo
        sleep.assert_not_called()

    def test_no_food(self):
        self.reply({"dishes": []})
        result = analyze(self.photo, self.vlm)
        self.assertEqual((result.items, result.totals.kcal), ([], 0))

    def test_photo_is_shrunk_and_loses_metadata(self):
        exif = Image.Exif()
        exif[0x010E] = "secret place"
        Image.new("RGB", (3000, 1500)).save(self.photo, exif=exif)
        data = prepare_photo(self.photo)
        self.assertNotIn(b"secret place", data)
        (self.dir / "small.jpg").write_bytes(data)
        with Image.open(self.dir / "small.jpg") as im:
            self.assertEqual(max(im.size), MAX_SIDE)

    def test_batch_reports_failures_and_feeds_the_evaluation(self):
        from eval.evaluate import read_predictions
        with open(self.dir / "photos.csv", "w", newline="") as f:
            csv.writer(f).writerows([["image_id", "plate_id", "path"], ["1", "20250512/Set1", "plate.jpg"],
                                     ["2", "20250512/Set2", "missing.jpg"]])
        self.reply(DISHES, NUTRIENTS)
        out = self.dir / "vlm.jsonl"
        self.assertEqual(run_batch(self.dir / "photos.csv", out, self.vlm), ["2"])
        self.assertEqual(list(read_predictions(out)), ["1"])


if __name__ == "__main__":
    unittest.main()
