"""BiteSense API and web app (roadmap: api/).

    uvicorn api.main:app --reload        # then open http://localhost:8000

Photos are analysed and then deleted. Profiles and the daily log stay in the user's browser.
"""
import logging
import os
import tempfile
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

from api import pipelines
from api.ranges import add_ranges, kcal_range, total_range
from nutrition.dishes import load_dishes
from nutrition.recommend import Advice, Profile, daily_targets, recommend, rewrite
from nutrition.schema import Item, MealResult, Nutrients, sum_nutrients
from nutrition.table import load_table, nutrients_for
from nutrition.vlm import QuotaError, VLMError

log = logging.getLogger("bitesense")
APP = Path(__file__).resolve().parent.parent / "app"
MAX_BYTES = 12 * 1024 * 1024
PER_MINUTE = 6  # model calls one visitor may start
# Everyone together. One photo can cost two model requests and the free Gemini limit is 500 a day.
PER_DAY = int(os.getenv("DAILY_LIMIT", "200"))

DISHES, TABLE = load_dishes(), load_table()
app = FastAPI(title="BiteSense", version="1.0")


class DishView(BaseModel):
    name: str
    category: str
    kcal_range: tuple[float, float]


class Analysis(BaseModel):
    result: MealResult
    view: list[DishView]  # one per item, in the same order
    kcal_range: tuple[float, float]


class Edit(BaseModel):
    result: MealResult
    index: Optional[int] = Field(default=None, ge=0, description="which item; null adds a dish")
    dish: Optional[str] = None
    grams: Optional[float] = Field(default=None, ge=0, le=3000, description="0 removes the dish")


class AdviceRequest(BaseModel):
    result: MealResult
    profile: Profile
    simple_words: bool = Field(default=False, description="let the language model reword the advice")


class Limiter:
    """Counts model calls in memory. Enough for one server process, which is all we run."""

    def __init__(self):
        self.lock, self.day, self.used = threading.Lock(), "", 0
        self.recent = defaultdict(deque)

    def take(self, visitor: str):
        now, today = time.time(), time.strftime("%Y-%m-%d", time.gmtime())
        with self.lock:
            if today != self.day:
                self.day, self.used = today, 0
                self.recent.clear()
            times = self.recent[visitor]
            while times and times[0] < now - 60:
                times.popleft()
            if len(times) >= PER_MINUTE:
                raise HTTPException(429, "That was a lot of photos in one minute. Wait a minute, then try again.")
            if self.used >= PER_DAY:
                raise HTTPException(429, "BiteSense has used up its photos for today. Try again tomorrow.")
            times.append(now)
            self.used += 1


limiter = Limiter()


def describe(result: MealResult) -> Analysis:
    def view(item: Item):
        row = DISHES.get(item.dish)
        return DishView(name=row["display_name"] if row else item.dish.replace("_", " ").capitalize(),
                        category=row["category"] if row else "other", kcal_range=kcal_range(item))

    return Analysis(result=result, view=[view(i) for i in result.items], kcal_range=total_range(result.items))


@app.middleware("http")
async def guard(request: Request, call_next):
    if request.method == "POST":
        size = request.headers.get("content-length", "")
        if not size.isdigit():
            return JSONResponse({"detail": "The request has no size."}, 411)
        if int(size) > MAX_BYTES:
            return JSONResponse({"detail": "This photo is larger than 12 MB. Choose a smaller one."}, 413)
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    if not request.url.path.startswith(("/docs", "/openapi")):  # the API docs page loads from a CDN
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' blob: data:; object-src 'none'; frame-ancestors 'none'")
    return response


@app.get("/api/health")
def health():
    return {"ok": True, "pipelines": pipelines.available()}


@app.get("/api/dishes")
def dishes():
    """Dishes with nutrition data, for correcting a wrong name."""
    return [{"id": d, "name": r["display_name"], "aliases": ", ".join(r["aliases"])}
            for d, r in DISHES.items() if d in TABLE]


@app.post("/api/analyze")
def analyze(request: Request, photo: UploadFile = File(),
            pipeline: Literal["hybrid", "vlm", "conventional"] = Form("hybrid")) -> Analysis:
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "photo"
        path.write_bytes(photo.file.read())
        try:
            with Image.open(path) as im:
                im.verify()
        except Exception:  # Pillow raises many types for broken or hostile files
            raise HTTPException(415, "This file is not a photo we can read. Use a JPEG, PNG or WebP image.")
        limiter.take(request.client.host if request.client else "unknown")
        try:
            return describe(add_ranges(pipelines.run(pipeline, path)))
        except pipelines.NotReady as e:
            raise HTTPException(503, str(e))
        except QuotaError as e:
            log.warning("quota: %s", e)
            raise HTTPException(429, "The AI model has reached its free limit. Try again later.")
        except VLMError as e:  # the details may name the account, so they go to the log only
            log.error("model: %s", e)
            raise HTTPException(502, "The AI model did not answer properly. Try again in a minute.")


@app.post("/api/edit")
def edit(change: Edit) -> Analysis:
    """Correct one dish. A changed weight scales the portion; a changed dish takes its values from the table."""
    items = list(change.result.items)
    old = None
    if change.index is not None:
        if change.index >= len(items):
            raise HTTPException(422, "That dish is no longer on the plate.")
        old = items[change.index]
    if change.dish and change.dish not in TABLE:
        raise HTTPException(422, "We have no nutrition data for that dish.")

    grams = change.grams if change.grams is not None else old.grams if old else None
    if grams == 0 and old:
        items.pop(change.index)
    elif not grams or not (old or change.dish):
        raise HTTPException(422, "Give the dish and its weight in grams.")
    else:
        same_weight = old is not None and change.grams is None
        spread = old.grams_range if same_weight else None  # a weight the user typed has no range
        if change.dish and not (old and change.dish == old.dish):
            new = Item(dish=change.dish, grams=grams, grams_range=spread, **nutrients_for(change.dish, grams, TABLE))
        elif not old.grams:
            raise HTTPException(422, "This dish has no weight to scale from. Choose the dish again.")
        else:
            scaled = {k: None if v is None else round(v * grams / old.grams, 1)
                      for k, v in old.nutrients.model_dump().items()}
            new = old.model_copy(update={"grams": grams, "grams_range": spread, "nutrients": Nutrients(**scaled)})
        if old:
            items[change.index] = new
        else:
            items.append(new)
    return describe(MealResult(pipeline=change.result.pipeline, items=items, totals=sum_nutrients(items),
                               latency_ms=change.result.latency_ms))


@app.post("/api/advice")
def advice(request: Request, body: AdviceRequest) -> Advice:
    out = recommend(body.result, body.profile)
    if body.simple_words and out.flags and (model := pipelines.language_model()):
        limiter.take(request.client.host if request.client else "unknown")
        out = out.model_copy(update={"text": rewrite(out, model)})
    return out


@app.post("/api/targets")
def targets(profile: Profile) -> Nutrients:
    return daily_targets(profile)[0]


app.mount("/", StaticFiles(directory=APP, html=True), name="app")
