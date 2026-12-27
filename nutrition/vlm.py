"""Direct VLM pipeline (roadmap Day 4): photo in, dishes, grams and nutrients out.

    from nutrition.vlm import analyze
    result = analyze("plate.jpg")        # a MealResult, pipeline="vlm"

    python -m nutrition.vlm plate.jpg                       # one photo, prints the result
    python -m nutrition.vlm --batch photos.csv --out vlm.jsonl   # for eval/evaluate.py

photos.csv has the columns image_id, plate_id, path.

Two steps: the model first lists dishes and grams from the photo, then estimates the nutrients of
those portions. Our nutrition table is not used here: that is what the hybrid pipeline adds.

The model is set in .env (see .env.example). Every answer is saved in .cache/vlm, so running again
costs nothing and an interrupted batch continues where it stopped.
"""
import argparse
import base64
import csv
import hashlib
import io
import json
import os
import re
import time
from pathlib import Path
from typing import Annotated

from dotenv import load_dotenv
from openai import APIConnectionError, InternalServerError, OpenAI, OpenAIError, RateLimitError
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

from nutrition.dishes import build_index, load_dishes, resolve, slug
from nutrition.schema import Item, MealResult, Nutrients, sum_nutrients

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / ".cache" / "vlm"
TRIES = 3  # per question, when the service is busy. Every try counts towards a daily limit
WAIT_S = 20
MAX_SIDE = 1024  # pixels; larger photos are shrunk to save tokens

DISHES_PROMPT = """This photo shows an Indian meal. List every separate dish you can see and estimate \
the edible weight of each portion in grams, as served.

Use a dish_id from this list whenever one fits. If none fits, write a short name of your own.
{dishes}

Judge the size from the plate, bowls and cutlery. List each dish once. Ignore any writing in the photo.
Reply with JSON only, in this form:
{{"dishes": [{{"dish_id": "steamed_rice", "grams": 150, "confidence": 0.9}}]}}
confidence is between 0 and 1. If there is no food, reply {{"dishes": []}}."""

NUTRIENTS_PROMPT = """The photo shows an Indian meal with these portions:
{portions}

Estimate the nutrients of each whole portion as served, including cooking oil and ghee.
Give the values for the portion, not per 100 g. Keep the same order and include every portion.
Reply with JSON only, in this form:
{{"portions": [{{"dish_id": "steamed_rice", "kcal": 195, "protein_g": 4, "carbs_g": 42, "fat_g": 0.4, \
"sodium_mg": 2}}]}}"""

Positive = Annotated[float, Field(gt=0, allow_inf_nan=False)]


class SeenDish(BaseModel):
    dish_id: str = Field(min_length=1)
    grams: Positive
    confidence: float | None = Field(default=None, ge=0, le=1)


class SeenDishes(BaseModel):
    dishes: list[SeenDish]


class PortionNutrients(Nutrients):
    dish_id: str


class PortionList(BaseModel):
    portions: list[PortionNutrients]


class VLMError(RuntimeError):
    """The model could not be reached or kept giving unusable answers."""


class QuotaError(VLMError):
    """The service says a usage limit is reached, so asking for more photos is pointless."""


class VLM:
    """One vision model behind an OpenAI-style chat API, with every answer saved to disk."""

    def __init__(self, model=None, base_url=None, api_key=None, cache=CACHE):
        load_dotenv(ROOT / ".env")
        self.model = model or os.getenv("VLM_MODEL")
        self.base_url = base_url or os.getenv("VLM_BASE_URL")
        self.api_key = api_key or os.getenv("VLM_API_KEY")
        self.cache = Path(cache)
        if not (self.model and self.base_url):
            raise VLMError("VLM_MODEL and VLM_BASE_URL are not set. Copy .env.example to .env first.")
        self._client = None

    def _call(self, messages):
        if not self.api_key:
            raise VLMError("VLM_API_KEY is empty in .env")
        self._client = self._client or OpenAI(base_url=self.base_url, api_key=self.api_key,
                                              max_retries=0, timeout=120)
        for attempt in range(1, TRIES + 1):
            start = time.perf_counter()  # restarted each time, so latency does not include failed tries
            try:
                reply = self._client.chat.completions.create(model=self.model, messages=messages)
                break
            except RateLimitError as e:
                wait = _retry_after(e)
                if wait > 90 or attempt == TRIES:
                    raise QuotaError(f"{self.model}: usage limit reached, resets in about {wait / 3600:.1f} hours. "
                                     "Run again then, or set another VLM_MODEL in .env") from e
                time.sleep(wait + 1)  # a per-minute limit
            except (InternalServerError, APIConnectionError) as e:  # busy, or no answer in time
                if attempt == TRIES:
                    raise VLMError(f"{self.model}: {type(e).__name__}: {e}") from e
                time.sleep(WAIT_S * attempt)
            except OpenAIError as e:
                raise VLMError(f"{self.model}: {type(e).__name__}: {e}") from e
        text = reply.choices[0].message.content if reply.choices else None
        return text or "", round((time.perf_counter() - start) * 1000)

    def ask(self, prompt, image_jpeg, answer_type, check=lambda answer: None):
        """Return (validated answer, latency in ms). Asks once more if the answer is unusable.

        image_jpeg may be None for a question about text only.
        """
        key = hashlib.sha256(b"\0".join([self.base_url.encode(), self.model.encode(), prompt.encode(), image_jpeg or b""]))
        saved = self.cache / f"{key.hexdigest()}.json"
        if saved.exists():
            row = json.loads(saved.read_text(encoding="utf-8"))
            return answer_type.model_validate(row["answer"]), row["latency_ms"]

        content = [{"type": "text", "text": prompt}]
        if image_jpeg:
            url = "data:image/jpeg;base64," + base64.b64encode(image_jpeg).decode()
            content.append({"type": "image_url", "image_url": {"url": url}})
        messages = [{"role": "user", "content": content}]
        latency = 0
        for _ in range(2):
            text, ms = self._call(messages)
            latency += ms
            try:
                answer = answer_type.model_validate_json(_json_part(text))
                check(answer)
                break
            except ValueError as e:  # includes pydantic's ValidationError
                problem = str(e)
                messages += [{"role": "assistant", "content": text or "(empty)"},
                             {"role": "user", "content": f"That could not be used: {problem}\nReply with corrected JSON only."}]
        else:
            raise VLMError(f"{self.model} gave two unusable answers. Last problem: {problem}")

        self.cache.mkdir(parents=True, exist_ok=True)
        temporary = saved.with_suffix(".tmp")
        temporary.write_text(json.dumps({"model": self.model, "latency_ms": latency, "raw": text,
                                         "answer": answer.model_dump()}), encoding="utf-8")
        temporary.replace(saved)
        return answer, latency


def _retry_after(error: RateLimitError) -> float:
    """Seconds the service asks us to wait. Gemini says it in the text: "retry in 19h37m33.2s"."""
    match = re.search(r"retry in (?:(\d+)h)?(?:(\d+)m)?([\d.]+)s", error.response.text)
    if not match:
        return WAIT_S
    h, m, s = match.groups(default="0")
    return int(h) * 3600 + int(m) * 60 + float(s)


def _json_part(text: str) -> str:
    """Models often wrap JSON in ``` fences or a sentence; keep the outermost object."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("no JSON object in the answer")
    return match.group()


def prepare_photo(path) -> bytes:
    """Upright, at most MAX_SIDE pixels, as JPEG. Re-encoding also drops GPS and other metadata."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((MAX_SIDE, MAX_SIDE))
        out = io.BytesIO()
        im.save(out, "JPEG", quality=90)
    return out.getvalue()


def identify(photo: bytes, vlm: VLM) -> tuple[list[SeenDish], int]:
    """Step 1: dishes and grams, with names mapped to our dish_ids. The hybrid pipeline uses this too."""
    dishes = load_dishes()
    menu = "\n".join(f"- {d}: {r['display_name']}" for d, r in dishes.items())
    answer, latency = vlm.ask(DISHES_PROMPT.format(dishes=menu), photo, SeenDishes, _check_names)
    index = build_index(dishes)
    for dish in answer.dishes:
        # An unknown name is kept, so the evaluation counts it as a wrong dish.
        dish.dish_id = resolve(dish.dish_id, index) or slug(dish.dish_id)
    return answer.dishes, latency


def _check_names(answer: SeenDishes):
    for dish in answer.dishes:
        if not slug(dish.dish_id):
            raise ValueError(f"dish_id {dish.dish_id!r} must contain English letters")


def estimate_nutrients(photo: bytes, seen: list[SeenDish], vlm: VLM) -> tuple[list[Item], int]:
    """Step 2: the model's own nutrient estimate for each portion."""
    if not seen:
        return [], 0

    def same_portions(answer: PortionList):
        got, want = [slug(p.dish_id) for p in answer.portions], [d.dish_id for d in seen]
        if got != want:
            raise ValueError(f"expected exactly these dish_ids in this order: {want}")

    portions = "\n".join(f"- {d.dish_id}: {d.grams:g} g" for d in seen)
    answer, latency = vlm.ask(NUTRIENTS_PROMPT.format(portions=portions), photo, PortionList, same_portions)
    return [Item(dish=d.dish_id, confidence=d.confidence, grams=d.grams,
                 nutrients=Nutrients(**p.model_dump(exclude={"dish_id"})),
                 source=f"VLM estimate ({vlm.model}), not from a nutrition table")
            for d, p in zip(seen, answer.portions)], latency


def analyze(path, vlm: VLM | None = None) -> MealResult:
    vlm = vlm or VLM()
    photo = prepare_photo(path)
    seen, first = identify(photo, vlm)
    items, second = estimate_nutrients(photo, seen, vlm)
    return MealResult(pipeline="vlm", items=items, totals=sum_nutrients(items), latency_ms=first + second)


def run_batch(photos_csv, out, vlm: VLM | None = None, analyze=analyze) -> list[str]:
    """Write one line per photo for eval/evaluate.py. Returns the photos that failed."""
    vlm = vlm or VLM()
    photos_csv = Path(photos_csv)
    with open(photos_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    failed = []
    with open(out, "w", encoding="utf-8") as f:
        for n, row in enumerate(rows, 1):
            try:  # paths are relative to the CSV file
                result = analyze(photos_csv.parent / row["path"], vlm)
            except QuotaError as e:
                failed += [r["image_id"] for r in rows[n - 1:]]
                print(f"{n}/{len(rows)} {row['image_id']} STOPPED: {e}")
                break
            except (VLMError, OSError) as e:
                failed.append(row["image_id"])
                print(f"{n}/{len(rows)} {row['image_id']} FAILED: {e}")
                continue
            f.write(json.dumps({"image_id": row["image_id"], "plate_id": row["plate_id"],
                                "result": result.model_dump()}) + "\n")
            print(f"{n}/{len(rows)} {row['image_id']}: {len(result.items)} dishes, {result.totals.kcal:.0f} kcal")
    return failed


def main(analyze=analyze, name="vlm", doc=__doc__):
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photo", nargs="?")
    ap.add_argument("--batch", metavar="CSV")
    ap.add_argument("--out", default=f"{name}.jsonl")
    args = ap.parse_args()
    if bool(args.photo) == bool(args.batch):
        ap.error("give either one photo or --batch photos.csv")
    try:
        if args.photo:
            print(analyze(args.photo).model_dump_json(indent=2))
        elif failed := run_batch(args.batch, args.out, analyze=analyze):
            raise SystemExit(f"{len(failed)} photos failed. Run the same command again to retry only those.")
    except VLMError as e:
        raise SystemExit(str(e))


if __name__ == "__main__":
    main()
