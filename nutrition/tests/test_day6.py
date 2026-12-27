import unittest

from pydantic import ValidationError

from nutrition.recommend import FOOTER, Profile, daily_targets, recommend, rewrite, with_advice
from nutrition.schema import Item, MealResult, sum_nutrients
from nutrition.table import nutrients_for
from nutrition.vlm import VLMError


def meal(*items):
    items = [Item(dish=d, grams=g, **nutrients_for(d, g)) for d, g in items]
    return MealResult(pipeline="hybrid", items=items, totals=sum_nutrients(items), latency_ms=1)


def levels(advice):
    return {f.nutrient: f.level for f in advice.flags}


ANU = Profile(age=20, sex="female", weight_kg=55)


class FakeModel:
    """Returns prepared texts and applies the same check the real client does."""

    def __init__(self, *texts):
        self.texts = list(texts)

    def ask(self, prompt, image, answer_type, check):
        for text in self.texts:
            answer = answer_type(text=text)
            try:
                check(answer)
                return answer, 1
            except ValueError:
                pass
        raise VLMError("unusable")


class TargetsTest(unittest.TestCase):
    def test_energy_matches_the_icmr_nin_2020_table(self):
        published = {("male", 65): (2110, 2710, 3470), ("female", 55): (1660, 2130, 2720)}
        for (sex, kg), row in published.items():
            for activity, want in zip(("sedentary", "moderate", "heavy"), row):
                got = daily_targets(Profile(age=25, sex=sex, weight_kg=kg, activity=activity))[0].kcal
                self.assertAlmostEqual(got / want, 1, delta=0.01, msg=(sex, activity))
        for sex, kg, want in (("male", 65, 1700), ("female", 55, 1500)):
            self.assertAlmostEqual(daily_targets(Profile(age=65, sex=sex, weight_kg=kg))[0].kcal / want, 1, delta=0.02)

    def test_goal_is_mild_and_not_applied_when_underweight(self):
        base = daily_targets(ANU)[0].kcal
        self.assertAlmostEqual(daily_targets(ANU.model_copy(update={"goal": "lose"}))[0].kcal, 0.85 * base, delta=1)
        thin = Profile(age=20, sex="female", weight_kg=42, height_cm=165, goal="lose")
        kcal, note = daily_targets(thin)
        self.assertEqual(kcal, daily_targets(thin.model_copy(update={"goal": "maintain"}))[0])
        self.assertIn(note, recommend(meal(("curd", 100)), thin).text)

    def test_children_are_refused(self):
        with self.assertRaises(ValidationError):
            Profile(age=12, sex="male", weight_kg=40)


class RulesTest(unittest.TestCase):
    def test_salty_fatty_low_protein_meal(self):
        advice = recommend(meal(("steamed_rice", 100), ("mango_pickle", 40), ("fried_papad_rings", 40)), ANU)
        self.assertEqual(levels(advice), {"energy": "low", "protein": "low", "fat": "high", "sodium": "high"})
        self.assertIn("mango pickle", advice.text)

    def test_big_meal_names_the_main_source(self):
        advice = recommend(meal(("steamed_rice", 600), ("curd", 200)), ANU)
        self.assertEqual(levels(advice)["energy"], "high")
        self.assertIn("comes from steamed rice,", advice.text)

    def test_missing_sodium_is_not_reported_as_fine(self):
        result = meal(("curd", 200))
        result.items[0].nutrients.sodium_mg = result.totals.sodium_mg = None
        self.assertNotIn("sodium", levels(recommend(result, ANU)))

    def test_empty_photo(self):
        self.assertIn("No food", recommend(meal(), ANU).text)

    def test_result_is_filled_and_original_kept(self):
        result = meal(("steamed_rice", 200), ("dal_tadka", 200))
        self.assertTrue(with_advice(result, ANU).recommendation.endswith(FOOTER))
        self.assertEqual(result.recommendation, "")


class RewriteTest(unittest.TestCase):
    def setUp(self):
        self.advice = recommend(meal(("steamed_rice", 600), ("curd", 200)), ANU)

    def test_good_rewrite_is_used_with_the_footer(self):
        text = rewrite(self.advice, FakeModel("A slightly smaller scoop of rice would bring this closer to one meal's share."))
        self.assertTrue(text.startswith("A slightly smaller") and text.endswith(FOOTER))

    def test_a_meal_target_may_not_turn_into_a_daily_one(self):
        bad = FakeModel("This is more than your day's share, so take a smaller scoop of rice.")
        self.assertEqual(rewrite(self.advice, bad), self.advice.text)

    def test_new_numbers_and_medical_claims_fall_back_to_the_rules(self):
        bad = FakeModel("Eat only 123 grams of rice from now on, please.", "This meal can cause diabetes over time.")
        self.assertEqual(rewrite(self.advice, bad), self.advice.text)


if __name__ == "__main__":
    unittest.main()
