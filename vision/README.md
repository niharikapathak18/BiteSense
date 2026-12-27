# vision/

The conventional pipeline: find each dish in the photo, name it, outline it, estimate its weight, look up its nutrition.

```
import vision
vision.ready()                 # True when the weights and packages are on this machine
vision.predict("plate.jpg")    # MealResult, pipeline="conventional"
```

| File | What it is |
| --- | --- |
| `pipeline.py` | The whole pipeline, for one photo or a batch |
| `data.py`, `rasoi_labels.csv` | Turns the downloaded photo sets into training pictures; RASOI label to our `dish_id` |
| `train_detector.py` | YOLO11-small, finds dishes without naming them |
| `train_classifier.py` | EfficientNet-B0, names one dish out of 53 |
| `evaluate.py`, `metrics.py` | mAP@50, dishes found, dishes named; mIoU |
| `mass.py`, `mass_model.json` | Weight of each dish and its 80% range |
| `rasoi_scale_readings.csv` | Total food weight on RASOI plates, read by eye off the kitchen scale in each photo |
| `split.py` | Writes `splits/`: 196, 43 and 43 weighed plates |
| `results/` | AP per dish on the RASOI test photos, and the predictions for the 12 example plates |

## Setup

`pip install -r vision/requirements.txt`. The three weight files (`detector.pt`, `classifier.pt`, `mobile_sam.pt`)
are not in this repo, because the photos behind them may not be redistributed. Put them in `vision/weights/`, or
name their folder in `BITESENSE_WEIGHTS`. To train them again, in under an hour on an Apple M5:

```
python -m vision.data                 # its first lines say which photo sets to download, and where to
python -m vision.train_detector --data .cache/vision/yolo1/data.yaml --name one_class
python -m vision.train_classifier
python -m vision.evaluate --split test
```

`detector.pt` is `runs/one_class/weights/best.pt`. `mobile_sam.pt` is the released MobileSAM file, not trained further.

## Results

| | RASOI test photos | Example plates from the Indian Thali video |
| --- | ---: | ---: |
| Photos | 40 | 12 |
| Dishes found, any name | 94% | not measured, no boxes |
| Named right, when found | 77% | not measured |
| mAP@50, right name needed | 0.66 | not measured |
| mAP@50, any name | 0.98 | not measured |
| Dish micro-F1 | **0.76** | **0.31** (Gemini: 0.63) |

- **It works on steel compartment trays and fails on round plates with bowls.** Nearly all its thali training
  photos are compartment trays from one canteen. On the 12 example plates it calls most gravies chicken curry,
  misses dishes that touch each other, and once marked an empty table as curd.
- Settings were chosen on 17 other RASOI photos. The 40 test photos and the 12 example plates were each scored
  once, with the settings already fixed.
- A detector that also names the dishes was worse at naming on the 17 photos (mAP@50 0.55 against 0.64).
- **mIoU is not reported.** No set we have contains masks. The outlines come from MobileSAM and were only looked at.
- Many small vegetable dishes were merged into `mixed_veg_curry`, because most had one or two photos. RASOI's
  "dal" is any dal, and is stored as `dal_tadka`.
- Dishes such as beetroot poriyal, bisi bele bath and payasam are in none of the training photos.

## Portion weight

The weight is the middle weight of that dish on the training plates. It does not look at how full the plate is.

| Scored with the true dish names | Mean error | Mean relative error | True weight inside the 80% range |
| --- | ---: | ---: | ---: |
| val: other plates from the same serving days | 23.7 g | 30% | 88% |
| training plates, each serving day left out in turn | 37.2 g | 48% | 78% |
| 59 RASOI trays, total weight of the tray | 103 g | 17% | - |

- **Quote the second row for a new kitchen.** The first is lower because a canteen serves the same portions all day.
- **The model does not beat a plain guess on whole trays:** always answering the middle tray's weight gives 16%.
- Area did not help. In a one-off fit on those 59 trays, scaling by the share of the tray a dish covers raised the
  leave-one-out error from 65 g to 82 g. A compartment looks equally full at 80 g and at 230 g of porridge.
- RASOI's single-dish photos also show weights, but those portions fill the largest compartment. Using them made
  tray totals much worse (35%), so they are left out.
- The weighed test split has not been scored. It has no photos.

## Sources

- Weights and example plates: Arora, Arun and Jawahar (2025), "What is there in an Indian Thali?", ICVGIP.
- RASOI Challenge Dataset, Food Computing Lab, Ashoka University, India. CC BY-NC-SA 4.0, research use only.
- SOHL multi-dish set (MIT). It lists 377 photos, but they are three altered copies of 127.
- Indian Food Images Dataset, Kaggle user iamsouravbanerjee. Collected from Google Images, licence unclear.
- Ultralytics YOLO is AGPL-3.0. That matters if the app is ever offered with closed source.
