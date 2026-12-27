"""Diet recommender (roadmap Day 6): one meal and a profile in, short plain advice out.

    from nutrition.recommend import Profile, with_advice
    result = with_advice(result, Profile(age=20, sex="female", weight_kg=55))   # fills result.recommendation

    python -m nutrition.recommend hybrid.jsonl --age 20 --sex female --weight 55
    (add --rewrite to let the language model reword the advice)

Fixed rules decide what to say. The language model may only reword it: if its text contains a number the
rules did not produce, or a medical word, the rule text is used instead.

Daily targets follow ICMR-NIN (2020), "Nutrient requirements for Indians":
  energy   FAO/WHO/UNU basal rate, lowered 10% (men) or 9% (women), times the activity level
  protein  0.83 g per kg body weight        fat  15-35% of energy        sodium  2000 mg
This is general guidance for healthy adults, not medical advice.
"""
import argparse
import json
import re
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, Field

from nutrition.dishes import load_dishes
from nutrition.schema import MealResult, Nutrients

# kcal/day = a * kg + b, for ages 18-29, 30-59 and 60+ (FAO/WHO/UNU 1985, Schofield)
BASAL = {"male": ((15.057, 692.2), (11.472, 873.1), (11.711, 587.7)),
         "female": ((14.818, 486.6), (8.126, 845.6), (9.082, 658.5))}
INDIAN_FACTOR = {"male": 0.90, "female": 0.91}
# Not printed in the summary we read. These values reproduce its energy table (see test_day6.py).
ACTIVITY = {"sedentary": 1.4, "moderate": 1.8, "heavy": 2.3}
GOAL = {"lose": 0.85, "maintain": 1.0, "gain": 1.10}  # our choice, deliberately mild
PROTEIN_G_PER_KG = 0.83
FAT_SHARE = (0.15, 0.35)
SODIUM_MG = 2000
NEAR = 0.15  # within 15% of a meal's share counts as on target; photo estimates are not finer than that
FOOTER = "These are estimates from a photo and general guidance for healthy adults, not medical advice."


class Profile(BaseModel):
    age: int = Field(ge=18, le=100, description="adults only: children need different targets")
    sex: Literal["male", "female"] = Field(description="the energy equations exist only for these two")
    weight_kg: float = Field(ge=30, le=250)
    height_cm: Optional[float] = Field(default=None, ge=120, le=230)
    activity: Literal["sedentary", "moderate", "heavy"] = "sedentary"
    goal: Literal["lose", "maintain", "gain"] = "maintain"
    meals_per_day: int = Field(default=3, ge=1, le=6)


class Flag(BaseModel):
    nutrient: Literal["energy", "protein", "fat", "sodium"]
    level: Literal["low", "ok", "high"]
    message: str


class Advice(BaseModel):
    daily: Nutrients  # targets; fat_g and sodium_mg are upper limits
    meal: Nutrients  # one meal's share of them
    flags: list[Flag]
    text: str


def daily_targets(p: Profile) -> tuple[Nutrients, str]:
    """Targets for one day, and a note when the goal was not applied."""
    a, b = BASAL[p.sex][0 if p.age < 30 else 1 if p.age < 60 else 2]
    basal = (a * p.weight_kg + b) * INDIAN_FACTOR[p.sex]
    goal, note = p.goal, ""
    if goal == "lose" and p.height_cm and p.weight_kg / (p.height_cm / 100) ** 2 < 18.5:
        goal, note = "maintain", "Your weight is already low for your height, so this uses a target for keeping your weight."
    kcal = max(basal * ACTIVITY[p.activity] * GOAL[goal], basal)
    protein, fat = PROTEIN_G_PER_KG * p.weight_kg, kcal * FAT_SHARE[1] / 9
    return Nutrients(kcal=round(kcal), protein_g=round(protein, 1), fat_g=round(fat, 1), sodium_mg=SODIUM_MG,
                     carbs_g=round((kcal - 4 * protein - 0.25 * kcal) / 4, 1)), note  # carbs: the rest, at 25% fat


def _main_sources(result, key, names) -> str:
    """The one or two dishes that bring most of a nutrient, as words."""
    amounts = {}
    for item in result.items:
        amounts[item.dish] = amounts.get(item.dish, 0) + (getattr(item.nutrients, key) or 0)
    total = sum(amounts.values())
    top = sorted(amounts, key=amounts.get, reverse=True)[:2]
    if len(top) == 2 and (amounts[top[0]] > 0.5 * total or amounts[top[1]] < 0.15 * total):
        top = top[:1]
    return " and ".join(names.get(d, d.replace("_", " ")).split(" (")[0].lower() for d in top)


def recommend(result: MealResult, profile: Profile) -> Advice:
    daily, note = daily_targets(profile)
    meal = Nutrients(**{k: round(v / profile.meals_per_day, 1) for k, v in daily.model_dump().items()})
    if not result.items:
        return Advice(daily=daily, meal=meal, flags=[], text="No food was found in this photo, so there is no advice.")
    got, names = result.totals, {d: r["display_name"] for d, r in load_dishes().items()}
    flags = []

    def add(nutrient, level, message):
        flags.append(Flag(nutrient=nutrient, level=level, message=message))

    if got.kcal > meal.kcal * (1 + NEAR):
        add("energy", "high", f"This meal has about {got.kcal:.0f} kcal, more than one meal's share of your day "
            f"(about {meal.kcal:.0f} kcal). Most of it comes from {_main_sources(result, 'kcal', names)}, so a "
            "smaller portion there makes the biggest difference.")
    elif got.kcal < meal.kcal * (1 - NEAR):
        add("energy", "low", f"This meal has about {got.kcal:.0f} kcal, less than one meal's share of your day "
            f"(about {meal.kcal:.0f} kcal). That is fine if your other meals are bigger.")
    else:
        add("energy", "ok", f"This meal has about {got.kcal:.0f} kcal, close to one meal's share of your day.")

    if got.protein_g < meal.protein_g * (1 - NEAR):
        add("protein", "low", f"Protein is low: about {got.protein_g:.0f} g, and one meal's share is about "
            f"{meal.protein_g:.0f} g. A bowl of dal, curd, paneer or sprouts would help.")
    else:
        add("protein", "ok", f"Protein is good, at about {got.protein_g:.0f} g.")

    share = 9 * got.fat_g / got.kcal if got.kcal else 0
    if share > FAT_SHARE[1]:
        add("fat", "high", f"Fat gives about {100 * share:.0f}% of the energy, above the suggested "
            f"{100 * FAT_SHARE[1]:.0f}%. It comes mainly from {_main_sources(result, 'fat_g', names)}. "
            "Less oil or a smaller portion would lower it.")
    else:
        add("fat", "ok", f"Fat is within the suggested range, at about {100 * share:.0f}% of the energy.")

    if got.sodium_mg is not None:
        if got.sodium_mg > meal.sodium_mg * (1 + NEAR):
            add("sodium", "high", f"Salt looks high: about {got.sodium_mg:.0f} mg of sodium, and the limit for a "
                f"whole day is {SODIUM_MG} mg. It comes mainly from {_main_sources(result, 'sodium_mg', names)}. "
                "Go easy on salt, pickle and papad in your other meals.")
        else:
            add("sodium", "ok", "Salt is within one meal's share of the daily limit.")

    problems = [f for f in flags if f.level != "ok"]
    good = [f for f in flags if f.level == "ok"]
    lines = [note] if note else []
    lines += [f.message for f in problems] or ["This meal fits your targets well."]
    lines += [f.message for f in good[:1]] if problems else [f.message for f in good]
    return Advice(daily=daily, meal=meal, flags=flags, text=" ".join(lines + [FOOTER]))


REWRITE_PROMPT = """Rewrite this meal feedback for a student in India: friendly, simple words, at most 90 words.
Keep every fact and number exactly as it is. Add no new facts, numbers, foods or health claims.
Do not mention diseases, treatment or medicines. Leave out the last sentence about estimates; it is added later.
Reply with JSON only: {{"text": "..."}}

Feedback:
{text}"""
MEDICAL = re.compile(r"diabet|hypertens|blood pressure|blood sugar|cholesterol|heart|kidney|cancer|disease|disorder|"
                     r"cure|treat|diagnos|medicin|prevent|doctor|obes", re.I)


class Rewritten(BaseModel):
    text: str = Field(min_length=20, max_length=900)


def rewrite(advice: Advice, vlm) -> str:
    """The advice in friendlier words, or the rule text unchanged if the model breaks a rule or fails."""
    from nutrition.vlm import VLMError

    rules = advice.text.removesuffix(FOOTER).strip()
    numbers = lambda text: set(re.findall(r"\d+(?:\.\d+)?", text.replace(",", "")))

    def check(answer: Rewritten):
        if extra := numbers(answer.text) - numbers(rules):
            raise ValueError(f"these numbers are not in the feedback: {sorted(extra)}")
        if word := MEDICAL.search(answer.text):
            raise ValueError(f"do not use the word {word.group()!r}")
        # Seen in a real answer: "your day's share of about 553 kcal", which is one meal's share.
        if "one meal's share" in rules and not re.search(r"(?:one|per|each|a|this|single) meal", answer.text, re.I):
            raise ValueError("keep it clear that the targets are for one meal, not for the day")

    if not advice.flags:
        return advice.text
    try:
        answer, _ = vlm.ask(REWRITE_PROMPT.format(text=rules), None, Rewritten, check)
    except VLMError:
        return advice.text
    return f"{answer.text.strip()} {FOOTER}"


def with_advice(result: MealResult, profile: Profile, vlm=None) -> MealResult:
    """A copy of the result with its recommendation filled in. Pass a VLM to have it reworded."""
    advice = recommend(result, profile)
    return result.model_copy(update={"recommendation": rewrite(advice, vlm) if vlm else advice.text})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", help="a .jsonl file from nutrition.vlm or nutrition.hybrid")
    ap.add_argument("--age", type=int, required=True)
    ap.add_argument("--sex", choices=list(BASAL), required=True)
    ap.add_argument("--weight", type=float, required=True, help="kg")
    ap.add_argument("--height", type=float, help="cm")
    ap.add_argument("--activity", choices=list(ACTIVITY), default="sedentary")
    ap.add_argument("--goal", choices=list(GOAL), default="maintain")
    ap.add_argument("--rewrite", action="store_true", help="let the language model reword the advice")
    args = ap.parse_args()
    profile = Profile(age=args.age, sex=args.sex, weight_kg=args.weight, height_cm=args.height,
                      activity=args.activity, goal=args.goal)
    vlm = None
    if args.rewrite:
        from nutrition.vlm import VLM
        vlm = VLM()
    for line in Path(args.results).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        result = with_advice(MealResult.model_validate(row["result"]), profile, vlm)
        print(f"{row['image_id']}: {result.recommendation}\n")


if __name__ == "__main__":
    main()
