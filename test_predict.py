"""Run with python -m unittest -v test_predict."""
import unittest
import pandas as pd
from predict import INDEX, RESULT, load_through, predict, split


class SelectorTests(unittest.TestCase):
    def test_earlier_cutoff_after_later_request(self):
        late, _ = predict(2026, 23)
        miami, rows = predict(2026, 4)
        china, _ = predict(2026, 2)
        opening, _ = predict(2026, 1)
        previous, _ = predict(2025, 24)
        for info, count, last in [(late, 274, (2026,22)), (miami, 255, (2026,3)),
                                  (china, 253, (2026,1)), (opening, 252, (2025,24)),
                                  (previous, 251, (2025,23))]:
            self.assertEqual(info["training_races"], count)
            self.assertEqual((info["last_year"], info["last_round"]), last)
            self.assertEqual(info["season_races"], info["round"] - 1)
        self.assertEqual(len(rows), 22)
        self.assertEqual(rows.predicted_rank.tolist(), list(range(1,23)))
        self.assertTrue(rows.dnf_probability.between(0,1).all())

    def test_target_and_future_cannot_change_prediction(self):
        raw = load_through(2026, 23)
        _, baseline = predict(2026, 4)
        target = (raw.year == 2026) & (raw["round"] == 4)
        later = (raw.year == 2026) & (raw["round"] > 4)
        raw.loc[target | later, "status"] = "Disqualified"
        for col in set(RESULT) - {"status"}:
            raw.loc[target | later, col] = 999
        raw.loc[target, "Circuit"] = "unavailable"
        raw.loc[later, "grid"] = 1
        raw.loc[later, "temp"] = 999
        _, changed = predict(2026, 4, frame=raw)
        pd.testing.assert_frame_equal(baseline, changed, check_exact=True)

        for model in ("XGBoost Delta", "Two-stage Ranker"):
            _, ref = predict(2026, 4, model=model)
            _, actual = predict(2026, 4, frame=raw, model=model)
            pd.testing.assert_frame_equal(ref, actual, check_exact=True)

    def test_tuning_cutoff(self):
        from predict import ranking_option
        from unittest.mock import patch
        scores = pd.DataFrame(dict(model=["Ridge"]*4, validation=[2020,2020,2021,2021],
                                   option=[0,1,0,1], score=[.1,.2,.9,.1]))
        with patch("predict.pd.read_csv", return_value=scores):
            self.assertEqual(ranking_option("Ridge", 2020), 0)
            self.assertEqual(ranking_option("Ridge", 2021), 1)
            self.assertEqual(ranking_option("Ridge", 2022), 0)

    def test_previous_round_contributes(self):
        raw = load_through(2026, 4)
        self.assertTrue(raw.loc[(raw.year == 2026) & (raw["round"] == 4), RESULT].isna().all().all())
        train, field = split(raw, 2026, 4)
        self.assertEqual(set(train.loc[train.year == 2026, "round"]), {1, 2, 3})
        self.assertTrue(field[["finish","dnf"]].isna().all().all())
        for row in field.itertuples():
            past = train[train.driver == row.driver]
            if len(past):
                self.assertAlmostEqual(row.form, past.finish.tail(5).mean())
        with self.assertRaisesRegex(ValueError, "incomplete"):
            split(raw[~((raw.year == 2026) & (raw["round"] == 3))], 2026, 4)

    def test_invalid_requests(self):
        self.assertEqual(len(INDEX), 275)
        for key in [(2014,1), (2026,0), (2026,24), (2030,1)]:
            with self.assertRaises(ValueError):
                predict(*key)


if __name__ == "__main__":
    unittest.main()

