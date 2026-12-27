# BiteSense

Photograph an Indian meal and see each dish, its estimated weight, its calories and nutrients with their
source, and short advice for your own needs.

## Run it on your computer

```
pip install -r api/requirements.txt
cp .env.example .env          # paste your Gemini key into .env, and set VLM_MODEL=gemini-3.5-flash-lite
uvicorn api.main:app          # then open http://localhost:8000
```

To try it on a phone on the same Wi-Fi, add `--host 0.0.0.0` and open `http://<your computer's IP>:8000`.

## Put it online

[Deploy on Render](https://render.com/deploy?repo=https://github.com/niharikapathak18/BiteSense). Sign in,
paste the Gemini key when asked, and Render gives you a link. It reads `render.yaml`, so there is nothing
else to set. On the free plan the app sleeps after 15 quiet minutes, and the next visit takes about a minute.

## What is where

| Folder | What it is |
| --- | --- |
| `app/` | The web app: plain HTML, CSS and JavaScript, no build step |
| `api/` | FastAPI server for the app. See [api/README.md](api/README.md) |
| `nutrition/` | Nutrition table, the two Gemini pipelines, diet advice |
| `vision/` | Our own detection and weight models |
| `eval/` | Scoring and results |
| `splits/` | Train, validation and test plates |
| `data/` | [Data dictionary](data/README.md): every data file and column |

Estimates from a photo are rough. This is a student project for healthy adults, not medical advice.
