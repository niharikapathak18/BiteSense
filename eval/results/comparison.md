<!-- Written by eval/compare.py. Do not edit. -->
| | vlm | hybrid | conventional | guess without a photo |
| --- | ---: | ---: | ---: | ---: |
| Photos | 12 | 12 | 12 | - |
| Dish precision | 0.64 | 0.64 | 0.40 | - |
| Dish recall | 0.63 | 0.63 | 0.25 | - |
| Dish micro-F1 | 0.63 | 0.63 | 0.31 | - |
| Dish macro-F1 | 0.42 | 0.42 | 0.15 | - |
| Weight error per dish found (g) | 32 | 32 | 24 | 25 |
| Dishes that error covers | 42 | 42 | 16 | - |
| Calorie error, our table (kcal) | 230 | 194 | 380 | 143 |
| Calorie error, our table (%) | 23 | 18 | 36 | 15 |
| Calorie error, authors' values (kcal) | 344 | 382 | 452 | 148 |
| Calorie error, authors' values (%) | 27 | 29 | 37 | 13 |
| Protein error (g) | 8.3 | 8.7 | 13.8 | - |
| Carbohydrate error (g) | 31.1 | 29.4 | 70.0 | - |
| Fat error (g) | 11.7 | 7.6 | 6.7 | - |
| Median time per photo (s) | 8.4 | 5.7 | 0.2 | - |

Calories, our table: 4 photos. Calories, authors' values: 6 photos.

Weight error on the 16 dishes every pipeline found: vlm 44 g, hybrid 44 g, conventional 24 g, guess 25 g.

## Which dishes `vlm` names correctly

| Kind of dish | Named | On the plates |
| --- | ---: | ---: |
| side | 29 | 32 |
| dal | 10 | 20 |
| rice | 14 | 18 |
| vegetable | 2 | 16 |
| fruit | 7 | 9 |
| bread | 7 | 7 |
| legume | 1 | 5 |
| paneer | 0 | 3 |
| sweet | 1 | 3 |

27 of the 42 missed dishes were given the name of another dish of the same kind.

## Which dishes `conventional` names correctly

| Kind of dish | Named | On the plates |
| --- | ---: | ---: |
| side | 11 | 32 |
| dal | 3 | 20 |
| rice | 7 | 18 |
| vegetable | 0 | 16 |
| fruit | 2 | 9 |
| bread | 5 | 7 |
| legume | 0 | 5 |
| paneer | 0 | 3 |
| sweet | 0 | 3 |

18 of the 85 missed dishes were given the name of another dish of the same kind.
