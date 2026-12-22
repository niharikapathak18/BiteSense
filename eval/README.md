# eval/

| File | What it is |
| --- | --- |
| `ground_truth.py` | Turns the published plate weights into true kcal and macros |
| `ground_truth.csv` | The result: 282 plates, 3,279 dishes. Built, don't edit |
| `own_plates.py` | Reads our own weighed plates and photos |
| `evaluate.py` | Scores all three pipelines on the same photos and prints one table |

```
python -m eval.ground_truth       # rebuild after the nutrition table changes (needs internet)
python -m eval.evaluate conventional.jsonl vlm.jsonl hybrid.jsonl --plates splits/test.csv --out eval/results.csv
python -m unittest discover -s eval/tests -t .
```

Each pipeline writes one line per photo:
`{"image_id": "IMG_01.jpg", "plate_id": "20250512/Set1", "result": {...MealResult...}}`

## Our own plates

`weights.csv` has the columns `plate_id,dish,grams`, one row per dish. Photos are named `P01_top.jpg`,
`P01_side.jpg`. Photos of people, or with private things in view, must not go into this public repo.

```
python -m eval.own_plates own/weights.csv own/photos
python -m nutrition.vlm    --batch own/photos.csv --out vlm.jsonl
python -m nutrition.hybrid --batch own/photos.csv --out hybrid.jsonl
python -m eval.evaluate vlm.jsonl hybrid.jsonl --truth own/ground_truth.csv
```

## What to know before using the numbers

- **"True" calories are measured grams times our own nutrition table.** The grams are measured; the
  calories are not. The conventional and hybrid pipelines use the same table, so an error in it
  cancels out for them but counts against the direct VLM. Say this in the paper, and lead with
  dish F1 and mass error, which do not depend on the table.
- 218 of 282 plates have a full calorie total. 63 have "non-spicy-curry", which has no nutrition match
  yet, and one has a 0 g rice entry. The other 64 still count for dish and mass scores.
- `standard_portion` (476 rows): at least 90% of that day's plates share one weight, for example
  curd at 177 g on all 30. They look copied, not weighed one by one. They are kept in the scores.
- mAP@50 and mIoU need the mask files and come from the vision evaluation.

Weights: Arora, Arun and Jawahar (2025), "What is there in an Indian Thali?", ICVGIP.
