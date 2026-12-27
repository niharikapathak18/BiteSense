import csv
import re
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class DataDictionaryTest(unittest.TestCase):
    def test_every_csv_has_its_columns_and_row_count_described(self):
        text = (ROOT / "data" / "README.md").read_text(encoding="utf-8")
        parts = {part.split("\n", 1)[0]: part for part in re.split(r"\n### ", text)[1:]}
        files = subprocess.run(["git", "ls-files", "*.csv"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
        for name in files:
            with self.subTest(name):
                part = next((p for title, p in parts.items() if f"`{name}`" in title), None)
                self.assertIsNotNone(part, "not in the data dictionary")
                with open(ROOT / name, newline="", encoding="utf-8") as f:
                    rows = list(csv.DictReader(f))
                self.assertIn(f"{len(rows):,}", part.split("\n", 1)[0])
                if name != "eval/results/truth.csv":  # described as "the same columns"
                    self.assertEqual([c for c in rows[0] if f"`{c}`" not in part], [])


if __name__ == "__main__":
    unittest.main()
