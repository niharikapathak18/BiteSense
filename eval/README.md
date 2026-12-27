# eval/

| File | What it is |
| --- | --- |
| `ground_truth.py` | Turns the published plate weights into true kcal and macros |
| `ground_truth.csv` | The result: 282 plates, 3,279 dishes. Built, don't edit |
| `published_kcal.csv` | The dataset authors' own grams and calories, read from their six labelled example plates |
| `own_plates.py` | Reads our own weighed plates and photos |
| `evaluate.py` | Scores all three pipelines on the same photos and prints one table |
| `video_plates.py` | Makes 12 test photos from the authors' example video, while the dataset is offline |
| `compare.py` | The comparison table for the paper, with two guesses that use no photo |
| `results/` | Predictions and `comparison.md` for each model |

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

## The 12-plate test (27 Dec)

The dataset download has been offline since at least 22 Dec, so the 70/15/15 split could not be used. The test is
the 12 plates in the authors' video: 6 with measured grams, and 6 with dish names only.
`results/comparison.md` has all three pipelines. To make it again:

```
python -m eval.video_plates WED_Annotated_Examples.mp4 .cache/video_plates
python -m eval.compare eval/results/gemini-3.5-flash-lite/vlm.jsonl \
    eval/results/gemini-3.5-flash-lite/hybrid.jsonl vision/results/conventional.jsonl \
    --truth eval/results/truth.csv --out eval/results/comparison.md
```

- **The conventional pipeline came last.** It learned dish names from photos of steel trays, and these are round
  plates with bowls. It names a quarter of the dishes and so misses much of the food.
- **No pipeline beats a guess on calories yet.** The median total of the other plates is closer than
  any pipeline. These plates all come from one canteen, which makes guessing easy; it would work less
  well on meals from elsewhere.
- With 4 to 6 plates per calorie figure, the gap between direct and hybrid is too small to call.

## What to know before using the numbers

- **"True" calories are measured grams times our own nutrition table.** The grams are measured; the
  calories are not. The conventional and hybrid pipelines use the same table, so an error in it
  cancels out for them but counts against the direct VLM. Say this in the paper, and lead with
  dish F1 and mass error, which do not depend on the table.
- **`published_kcal` is a second reference that does not use our table.** It comes from the authors'
  video of example plates (`WED_Annotated_Examples.mp4`). All 68 weights in it match the published
  weights. It covers 30 of the 41 labels and gives 173 plates a full total, including all 63 with
  "non-spicy-curry". `evaluate.py` reports it as `published_kcal_*`. Report both.
- On the 110 plates with both totals, ours is a median 13% lower. The largest differences that matter:
  non-spicy dal (72 against 187 kcal per 100 g), sambar (59 against 114), rajma (108 against 165) and
  chutney (200 against 50). We do not know how the authors got their calories, so neither side is
  proven right, and our recipes were not changed to match.
- 218 of 282 plates have a full calorie total. 63 have "non-spicy-curry", which has no nutrition match
  in our table (the bowls in the
  video show different vegetables on different days), and one has a 0 g rice entry. These 64 still count
  for dish and mass scores.
- `standard_portion` (476 rows): at least 90% of that day's plates share one weight, for example
  curd at 177 g on all 30. They look copied, not weighed one by one. They are kept in the scores.
- mAP@50 and mIoU need the mask files and come from the vision evaluation.

Weights: Arora, Arun and Jawahar (2025), "What is there in an Indian Thali?", ICVGIP.
