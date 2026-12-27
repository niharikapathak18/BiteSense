# api/

| Address | What it does |
| --- | --- |
| `POST /api/analyze` | Form with `photo` and `pipeline` (`hybrid`, `vlm`, `conventional`). Returns the shared `MealResult`, plus display names and calorie ranges |
| `POST /api/edit` | Corrects, adds or removes one dish and recalculates |
| `POST /api/advice` | Diet advice for a result and a profile |
| `POST /api/targets` | Daily targets for a profile |
| `GET /api/dishes` | Dishes with nutrition data |
| `GET /api/health` | Which pipelines this server can run |

Try them at `/docs`. Tests need no key: `python -m unittest discover -s api/tests -t .`

- **The key stays on the server.** The browser never receives it, and model errors go to the log only.
- **Photos are deleted after the scan.** The model's answers are cached in `.cache/vlm`, without the photo.
  Profile and daily log are saved only in the user's browser. Each request for advice sends the profile to the
  server, which does not keep it. Photos do go to Google Gemini.
- **Limits:** 6 model calls a minute per visitor and `DAILY_LIMIT` (200) a day for everyone, because the free
  Gemini key allows 500 requests a day and a photo can need two. The counts restart with the server.
- **Ranges:** `ranges.py` explains the weight range. It holds the true weight for about 8 of 10 dishes on
  only 6 weighed plates, so measure it again when there are more: `python -m api.ranges hybrid.jsonl truth.csv`

## Adding our trained model

The app offers "Our trained model" once the `vision` package has:

```python
def ready() -> bool: ...                  # the weights are on this machine
def predict(path) -> MealResult: ...      # pipeline="conventional"
```
