# nutrition/

Niharika's layer: turns "which dish, how many grams" into calories and macros with a cited source.

| File | What it is |
| --- | --- |
| `schema.py` | `MealResult`, the one output shape that all three pipelines return |
| `dishes.csv` | Dish list, with the IFCT 2017 codes and USDA FDC ids each dish is built from |
| `ingredients.csv` | Values per 100 g for every code used in `dishes.csv` |
| `dataset_labels.csv` | Every class label in the team's two datasets, with its dish_id |
| `recipes.csv` | Raw grams of each ingredient per dish. **Edit this to correct a recipe** |
| `cooked_weights.csv` | Weight of the finished dish made from that recipe |
| `nutrients_per_100g.csv` | The result: kcal and macros per 100 g cooked. Built by `table.py`, don't edit |
| `table.py` | Builds that table, and `nutrients_for("dal_tadka", 180)` for the hybrid pipeline |
| `indb_comparison.csv` | Our kcal next to the Indian Nutrient Databank's, for 43 dishes |
| `vlm.py` | Direct VLM pipeline: photo in, dishes, grams and nutrients out |
| `hybrid.py` | Hybrid pipeline: the VLM names dishes and grams, our table gives the nutrients |
| `recommend.py` | Advice for one meal from a profile (age, sex, weight, goal), by fixed rules |
| `dishes.py` | Loads the tables and turns any spelling ("Roti") into a dish_id ("chapati") |

```
pip install -r nutrition/requirements.txt
python -m unittest discover -s nutrition/tests -t .
python -m nutrition.dishes --check classes.txt
python -m nutrition.table      # rebuild after editing a recipe
```

## Direct VLM pipeline

1. Copy `.env.example` to `.env` and paste your API key there. Git ignores `.env`. The repo is public,
   so never put the key anywhere else.
2. Try one photo: `python -m nutrition.vlm plate.jpg`
3. Run many: `python -m nutrition.vlm --batch photos.csv --out vlm.jsonl`, then score `vlm.jsonl` with
   `eval/evaluate.py`. `photos.csv` has the columns `image_id,plate_id,path`.

- The model is a setting, so models can be compared on the same photos without changing code.
  Choose it on training plates, never on test plates.
- The model picks from our dish list, so its names can be scored. A dish it names outside the list is
  kept and counts as wrong.
- Each photo needs two requests, and the hybrid pipeline reuses the first one. On 22 Dec a free Gemini key
  allowed 20 requests a day for `gemini-3.8-flash`, so about 10 photos. A batch stops when the daily limit
  is reached. Limits are counted per model: https://aistudio.google.com/rate-limit
- Use one model for all photos in a comparison.
- Answers are saved in `.cache/vlm`. Rerunning is free, and a stopped batch continues. Editing a prompt
  or changing the model asks again.
- Photos are shrunk to 1024 px and stripped of location data before they are sent. On Google's free
  tier, what you send may be used to improve its products, so send food only, no people.

## Hybrid pipeline

`python -m nutrition.hybrid plate.jpg`, with the same options as `nutrition.vlm`. It asks the same first
question and reuses the saved answer, so both pipelines see the same dishes and grams. Their dish and
mass scores will therefore be equal; only the nutrient columns can differ. A dish missing from our table
gets the model's own estimate, and its `source` says so.

## Recommendations

```
python -m nutrition.recommend hybrid.jsonl --age 20 --sex female --weight 55 --rewrite
```

For the app: `with_advice(result, Profile(age=20, sex="female", weight_kg=55))` returns the result with
`recommendation` filled in. Pass a `VLM()` as the third argument to have it reworded.

- Fixed rules check energy, protein, fat and sodium against one meal's share of the day (a third by
  default). `--rewrite` lets the language model reword the text, at one extra request per meal. If it adds a
  number or a medical word, the rule text is used instead.
- Targets follow ICMR-NIN (2020). Our formula gives its published energy needs for 25-year-olds to within
  1%. The activity factors 1.4, 1.8 and 2.3 were worked out from that table, not read from the report.
- Our own choices, not from a guideline: the goal changes energy by -15% or +10%, a meal within 15% of its
  share counts as on target, and all meals get an equal share.
- Adults only, and not for pregnancy or illness. Sodium is the least certain value, because the salt in
  each recipe is assumed. Say in the app that this is not medical advice.

## The datasets

The papers list names one Indian dataset with plates, masks and grams: Arora, Arun and Jawahar (2025),
"What is there in an Indian Thali?". `dataset_labels.csv` holds its class labels, read from
github.com/yasharora102/Indian_Thali_ICVGIP2025.

- **ITD**, 50 dish labels, 796 plates with masks, no grams. For recognition and segmentation.
- **WED**, 41 dish labels with grams per dish. For the mass model and all calorie error numbers.

The two sets spell dishes differently (`Phulka`, `live-roti-with-ghee`, `ivy-gourd-fry` and
`dondakaya-fry`). Always go through `dish_id`: `resolve("dondakaya-fry")` gives `ivy_gourd_fry`.

Things seen in the published gram file (`weight_estimation/all_food_data.json`), to handle on Day 3:

- It lists 282 plates; the paper says 267.
- Some dishes have one repeated weight (bisi-bele-bath 178 g and raita 145 g on all 25 plates),
  so these look like a standard bowl, not a weighing of each portion.
- At least one steamed-rice entry is 0 g.
- Many dishes appear on one date only. Split by plate within each date, not by date.

## Status of the data

- 72 dishes cover all 91 labels. Another 33 common dishes are not in either dataset, but have recipes too,
  for our own plates and the app.
- Rows with `CHECK` in the notes need a look at the photos. Three of them (`needs_label_check`)
  have no nutrition match, because the label does not say what the food is.
- `match_type`: `ifct_single` is one IFCT food, `ifct_recipe` is built from IFCT ingredients,
  `usda_dish` and `usda_only` are USDA entries, `usda_recipe` has a USDA main ingredient.
- **Recipe grams, oil and cooked weights are estimates written by Claude**, not measured and not from
  the dataset. Say so in the paper, or replace them with a cited recipe source.
- `kcal_low` and `kcal_high` show the effect of 50% less or more oil and a cooked weight 15% heavier
  or lighter. They are a sensitivity range, not a confidence interval.
- `status`: `direct` is a database value, `estimated_recipe` is computed, `check_label` also depends on
  a guess about what the label means.
- Checked against USDA cooked entries: rice 127 vs 129 kcal; dal 109 vs 145 kcal (USDA FDC 2707427).
- USDA cooked entries for the other 33: paratha 314 vs 326, idli 130 vs 128, plain dosa 198 vs 210,
  masala dosa 174 vs 184, palak paneer 125 vs 101 kcal.
- Compared with 43 similar recipes in the Indian Nutrient Databank (`indb_comparison.csv`): the databank
  value is inside our low-high range for 23, and the typical gap is about 24%. Its recipes differ from
  ours, so this is a plausibility check. Its deep-fried and kofta entries count all the frying oil
  (pakora 675 kcal), so they were left out. After the comparison, the cooked weights of sambar,
  payasam and semiya were changed; nothing else was tuned to match.
- Curd, sugar, butter and cream values come from a mirror of USDA SR Legacy. Recheck them on FDC.
- IFCT values were read from the transcription at github.com/nodef/ifct2017 (AGPL-3.0), which stores
  0 energy for oils and ghee. Those rows use 9 kcal per gram of fat. Spot-check against the book.
- IFCT carbohydrate excludes fibre; USDA carbohydrate includes it. Keep that in mind when mixing them.

Cite: Longvah et al. (2017), Indian Food Composition Tables, NIN Hyderabad; USDA FoodData Central.
Vijayakumar et al. (2024), Development of an Indian Food Composition Database, Curr Dev Nutr 8(7):103790.
