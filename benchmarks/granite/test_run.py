import unittest

from run import compare, summarize


class SummaryTest(unittest.TestCase):
    def test_warmup_excluded_by_drivers_first_row_is_prefill(self):
        rows = "1000000000 3\n100000000 2\n400000000 5\n"
        result = summarize(rows * 2, 128, 2, 2)
        self.assertEqual(result["prefill_tok_s"], 128)
        self.assertEqual(result["decode_tok_s"], 4)
        self.assertEqual(result["first_token_ms"], 1000)
        self.assertEqual(result["decode_p50_ms"], 250)
        self.assertEqual(result["decode_p95_ms"], 400)
        self.assertEqual(result["top1"], [3, 2, 5])

    def test_ratio_only_uses_matching_precision(self):
        results = {
            "engine": summarize("10 1\n20 2", 1, 1, 1),
            "f32": summarize("20 1\n10 3", 1, 1, 1),
            "native": summarize("5 4\n5 2", 1, 1, 1),
        }
        self.assertEqual(compare(results), {"prefill_tok_s": 2, "decode_tok_s": 0.5})
        self.assertEqual(results["f32"]["top1_mismatches"], [1])
        self.assertEqual(results["native"]["top1_mismatches"], [0])

    def test_rejects_incomplete_or_unstable_runs(self):
        for rows in ("10 1", "10 1\n20 2\n10 1\n20 3", "10 1\n0 2\n10 1\n20 2"):
            with self.assertRaises(ValueError):
                summarize(rows, 1, 1, 2)


if __name__ == "__main__":
    unittest.main()
