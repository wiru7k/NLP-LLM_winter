import hashlib
import unittest

from final_solution import (
    REFERENCE_SHA,
    ROOT,
    assemble,
    counts,
    error_report,
    load_rows,
    render_answer,
    run_dir,
    submission,
)
from v11_long import choose_price
from v13_units import extend_price, learn_units


class TestRules(unittest.TestCase):
    def test_scoring_example(self):
        pairs = [
            ("13 тысяч", "13 тысяч"),
            ("NONE", "1 лям"),
            ("8.5к", "8к"),
            ("шесть сотен", "NONE"),
            ("NONE", "NONE"),
        ]
        result = counts(pairs)
        self.assertEqual((result["P"], result["T"], result["C"]), (3, 3, 1))
        self.assertAlmostEqual(result["f1"], 1 / 3)

    def test_mixture_uses_price_and_threshold(self):
        item = {
            "rubert": {"20": 0.4},
            "qwen": {"20": 0.5, "NONE": 0.5},
            "mixed": {"20": 0.45},
        }
        self.assertEqual(choose_price(item, 0.5, 0.45), "20")
        self.assertEqual(choose_price(item, 0.5, 0.46), "NONE")

    def test_suffix_only_from_fit(self):
        units = learn_units(
            {1: {"split": "fit", "gold": "15 К"}, 2: {"split": "val", "gold": "9 тыс"}}
        )
        self.assertEqual(units, {"к"})
        item = dict(qa=0.85, offer=0.4, gap=1.5, price="12,5 К")
        self.assertEqual(extend_price("12,5", item, units, 0.85), "12,5 К")
        for change in (
            dict(qa=0.84),
            dict(offer=0.39),
            dict(gap=1.49),
            dict(price="12,5 тыс"),
            dict(price="12,50 К"),
            dict(price="15 К"),
        ):
            self.assertEqual(extend_price("12,5", item | change, units, 0.85), "12,5")
        self.assertEqual(extend_price("NONE", item, units, 0.85), "NONE")

    def test_buyer_and_csv(self):
        rows = {
            "007": dict(split="test", messages=[[True, "За 14"], [False, "Дам 12,5к"]])
        }
        data = render_answer(submission(rows, {"007": "12,5к"}))
        self.assertEqual(data.decode(), 'chat_id,target_price\n007,"12,5к"\n')
        for bad in ["14", "", " 12,5к", "12500", "none"]:
            with self.assertRaises(ValueError):
                submission(rows, {"007": bad})


class TestLocalRun(unittest.TestCase):
    def test_final(self):
        if not (ROOT / "avito_v11_input.zip").exists() and not (
            run_dir(13) / "v13_scores.jsonl"
        ).exists():
            self.skipTest("Для полной сборки нужны закрытые локальные артефакты")
        rows = load_rows(13)
        stages = assemble(rows)
        final = stages["V13_units"]
        data = render_answer(submission(rows, final))
        self.assertEqual(hashlib.sha256(data).hexdigest(), REFERENCE_SHA)
        val = error_report(rows, final)
        self.assertAlmostEqual(sum(r["f1"] for r in val) / 4, 0.8958538582136405)
        for a, b, n in [("V10", "V11_long", 4), ("V11_long", "V13_units", 1)]:
            self.assertEqual(
                sum(
                    stages[a][i] != stages[b][i]
                    for i, r in rows.items()
                    if r["split"] == "test"
                ),
                n,
            )


if __name__ == "__main__":
    unittest.main()
