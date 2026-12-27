# Data dictionary

Every data file in this repo, what each column means, and what to be careful about.

## The datasets

Both come from Arora, Arun and Jawahar (2025), "What is there in an Indian Thali?", ICVGIP (IIIT Hyderabad).
Labels and weights are from github.com/yasharora102/Indian_Thali_ICVGIP2025.

| | ITD | WED |
| --- | --- | --- |
| Holds | 796 plates with a mask per dish | Plates with the weight of each dish |
| Dish labels | 50 | 41 |
| Weights | None | 282 plates in the published file (the paper says 267) |
| Used for | Finding and naming dishes | Weight and calorie error |

- **The photos are not here.** The download site did not work from 22 to 27 December 2026. We have 12 photos,
  cut from the authors' example video. They belong to the authors, so they are not in this public repo.
- **One kitchen, two weeks.** The 282 plates were served from 12 to 26 May 2025 in one canteen, with 10 to 14
  dishes each. Rice, curd and salad are on every plate. Results may not hold for homes, restaurants or other regions.
- **No meat, fish or egg dish** is among the 41 WED labels. The app knows five, but none could be tested.

## Names used everywhere

| Name | Meaning |
| --- | --- |
| `dish_id` | Our name for a dish, such as `dal_tadka`. All spellings map to it through `nutrition/dishes.csv` |
| `plate_id` | One served plate, such as `20250512/Set1`: date, then set. `ITD-video-1` is a plate from the video |
| `kcal`, `protein_g`, `carbs_g`, `fat_g`, `fibre_g`, `sodium_mg` | Energy in kilocalories, then grams, sodium in milligrams |

An empty cell always means "not known", never zero.

## Plates and weights

### `eval/ground_truth.csv`: 3,279 rows, one dish on one plate

| Column | Meaning |
| --- | --- |
| `plate_id`, `dish_id` | Which plate, which dish |
| `grams` | Published weight of the portion. Median 94 g, highest 681 g |
| `kcal`, `protein_g`, `carbs_g`, `fat_g`, `sodium_mg` | **Calculated**: weight times our nutrition table. Not measured |
| `published_kcal` | Weight times the dataset authors' own calories per gram, where known |
| `flag` | See below |

| `flag` | Rows | Meaning |
| --- | ---: | --- |
| empty | 2,739 | Nothing to note |
| `standard_portion` | 476 | Nearly all plates that day have the same weight, so it was probably copied |
| `no_nutrition` | 63 | The label "non-spicy-curry" does not say what the food is |
| `bad_weight` | 1 | The published weight is 0 g |
| `no_weight` | 0 | Only the dish name is known. Used in `eval/results/truth.csv` |

### `eval/results/truth.csv`: 113 rows

The same columns for the 12 test plates. Six have weights; six (45 rows) have dish names only.

### `eval/published_kcal.csv`: 68 rows

| Column | Meaning |
| --- | --- |
| `plate_id`, `label` | Plate, and the dish as the authors spell it |
| `grams`, `kcal` | Values shown in the authors' video. They do not say how they got the calories |

### `eval/itd_video_labels.csv`: 45 rows

| Column | Meaning |
| --- | --- |
| `plate_id`, `label` | Dish names read from the video for six ITD plates |

### `splits/train.csv`, `splits/val.csv`, `splits/test.csv`: 196, 43 and 43 rows

| Column | Meaning |
| --- | --- |
| `plate_id` | A plate in that split. Split by plate within each serving day. Never tune on test |

## Dishes and nutrition

### `nutrition/dishes.csv`: 105 rows, one dish

| Column | Meaning |
| --- | --- |
| `dish_id`, `display_name` | Our name, and the name people see |
| `aliases` | Other spellings, separated by `;` |
| `category` | One of rice, bread, dal, legume, vegetable, paneer, non_veg, side, snack, south_indian, sweet, fruit |
| `match_type` | `ifct_single`: one IFCT food. `ifct_recipe`: built from IFCT ingredients. `usda_dish`, `usda_only`: USDA entry. `usda_recipe`: USDA main ingredient. `needs_label_check`: no match, the label is unclear |
| `datasets` | ITD, WED, both, or empty for a dish we added |
| `ifct_codes`, `usda_fdc_ids` | Source codes, separated by `;` |
| `notes` | Open points. `CHECK` means someone should look at the photos |

### `nutrition/dataset_labels.csv`: 91 rows, one label of one dataset

| Column | Meaning |
| --- | --- |
| `dataset`, `label_index`, `label` | ITD or WED, the label's number there, and its exact spelling |
| `dish_id` | The dish we map it to |

### `nutrition/ingredients.csv`: 84 rows, one raw ingredient, per 100 g

| Column | Meaning |
| --- | --- |
| `code`, `name` | IFCT 2017 code or USDA FDC id, and the name there |
| `database` | `IFCT 2017` (72) or `USDA FDC` (12) |
| `kcal`, `protein_g`, `carbs_g`, `fat_g`, `fibre_g`, `sodium_mg` | Per 100 g. IFCT carbohydrate excludes fibre, USDA carbohydrate includes it |
| `provenance` | How the value was obtained, and whether it needs rechecking |

### `nutrition/recipes.csv`: 702 rows, one ingredient of one dish

| Column | Meaning |
| --- | --- |
| `dish_id`, `code` | The dish and the ingredient |
| `raw_g` | Raw grams in the recipe. **An estimate written by an AI, not measured** |

### `nutrition/cooked_weights.csv`: 102 rows

| Column | Meaning |
| --- | --- |
| `dish_id` | The dish |
| `cooked_g` | Weight of the finished dish made from that recipe. **Also an AI estimate** |

### `nutrition/nutrients_per_100g.csv`: 102 rows, one cooked dish, per 100 g

Built from the three files above by `python -m nutrition.table`. Do not edit it.

| Column | Meaning |
| --- | --- |
| `dish_id` | The dish |
| `kcal`, `protein_g`, `carbs_g`, `fat_g`, `fibre_g`, `sodium_mg` | Per 100 g as eaten |
| `kcal_low`, `kcal_high` | With 50% less or more oil, and a cooked weight 15% heavier or lighter. Not a confidence interval |
| `status` | `direct`: a database value (8). `estimated_recipe`: calculated (82). `check_label`: calculated, and the label is a guess (12) |
| `source` | The text the app shows as the source |

### `nutrition/indb_comparison.csv`: 43 rows

| Column | Meaning |
| --- | --- |
| `dish_id`, `indb_code`, `indb_name` | Our dish and the closest recipe in the Indian Nutrient Databank |
| `our_kcal`, `our_kcal_low`, `our_kcal_high`, `indb_kcal` | Per 100 g, ours and theirs |
| `indb_inside_our_range` | `yes` or `no` |

## Models and predictions

- `vision/mass_model.json`: middle weight in grams per dish and per category, learned from the training plates.
- `eval/results/<model>/vlm.jsonl` and `hybrid.jsonl`: one line per test photo, with `image_id`, `plate_id` and
  `result`. `nutrition/schema.py` defines `result`, and `python -m nutrition.schema` prints it.

## Personal data

The repo holds no photos of people and no user data. The app saves profile and daily log in the user's own
browser. Photos of our own plates must not show faces or private things if they are ever shared.

## Sources to cite

- Arora, Arun, Jawahar (2025). What is there in an Indian Thali? ICVGIP.
- Longvah et al. (2017). Indian Food Composition Tables. NIN Hyderabad.
- USDA FoodData Central.
- Vijayakumar et al. (2024). Development of an Indian Food Composition Database. Curr Dev Nutr 8(7):103790.
