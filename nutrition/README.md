# nutrition/

Niharika's layer: turns "which dish, how many grams" into calories and macros with a cited source.

| File | What it is |
| --- | --- |
| `schema.py` | `MealResult`, the one output shape that all three pipelines return |
| `dishes.csv` | Dish list, with the IFCT 2017 codes and USDA FDC ids each dish is built from |
| `ingredients.csv` | Values per 100 g for every code used in `dishes.csv` |
| `dataset_labels.csv` | Every class label in the team's two datasets, with its dish_id |
| `dishes.py` | Loads the tables and turns any spelling ("Roti") into a dish_id ("chapati") |

```
pip install -r nutrition/requirements.txt
python -m unittest discover -s nutrition/tests -t .
python -m nutrition.dishes --check classes.txt
```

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

- 72 dishes cover all 91 labels. Another 33 common dishes are not in either dataset: do them last.
- Rows with `CHECK` in the notes need a look at the photos. Three of them (`needs_label_check`)
  have no nutrition match, because the label does not say what the food is.
- `match_type`: `ifct_single` is one IFCT food, `ifct_recipe` is built from IFCT ingredients,
  `usda_dish` and `usda_only` are USDA entries, `usda_recipe` has a USDA main ingredient.
- IFCT values are for **raw** ingredients. Recipe grams, cooked yield and oil are the Day 2 step, so
  nothing here is a per-dish calorie value yet.
- The ingredient lists are typical recipes, not measured ones. Regional names were read by Claude: have a Telugu speaker check them.
- Curd, sugar and butter have USDA ids but blank values. Cream and pav have no match yet.
- IFCT values were read from the transcription at github.com/nodef/ifct2017 (AGPL-3.0), which stores
  0 energy for oils and ghee. Those two rows use 9 kcal per gram of fat. Spot-check against the book.
- IFCT carbohydrate excludes fibre; USDA carbohydrate includes it. Keep that in mind when mixing them.

Cite: Longvah et al. (2017), Indian Food Composition Tables, NIN Hyderabad; USDA FoodData Central.
