# vision/

The conventional pipeline: find each dish in the photo, name it, estimate its weight, look up its nutrition.

| File | What it is |
| --- | --- |
| `split.py` | Writes `splits/train.csv`, `val.csv` and `test.csv`: 196, 43 and 43 weighed plates |
| `mass.py`, `mass_model.json` | Weight of each dish and its 80% range |
| `result.py` | Turns detections into the shared `MealResult` |
| `metrics.py` | mAP@50 and mIoU |

```
python -m vision.mass            # refit after eval/ground_truth.csv changes
python -m vision.mass --score
python -m unittest discover -s vision/tests -t .
```

The detector and the dish classifier are not here yet.

## Portion weight: what the numbers mean

There are no photos of weighed plates yet, so the weight comes from the dish name alone: the middle weight
of that dish on the training plates. It does not look at how full the plate is. `MassModel.fit(..., areas=...)`
learns from the area of each dish once such photos exist.

| Scored on | Mean error | Mean relative error | True weight inside the 80% range |
| --- | --- | --- | --- |
| val: other plates from the same serving days | 23.7 g | 30% | 88% |
| training plates, each serving day left out in turn | 37.2 g | 48% | 78% |

- **Quote the second row for a new kitchen.** The first is lower because the same canteen serves the same
  portions on the same day.
- These scores use the true dish names. In the full pipeline a wrong name also gives a wrong weight.
- 14% of the portions in the second row are dishes that day alone served, so they got their category's weight.
- The test split has not been scored.
- Some published weights look copied, not weighed one by one (`standard_portion` in `eval/README.md`).
  They make the first row look better than it is.

Weights: Arora, Arun and Jawahar (2025), "What is there in an Indian Thali?", ICVGIP.
