import unittest
from copy import deepcopy
from statistics import median

from prompt_sweep import DECODE, HERE, LENGTHS, MODES, REPEATS, parse_sample, read, tokens, validate_controls


class PromptSweepTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = read(HERE.parent / "performance/history/granite-pr48.json.gz")

    def test_saved_rates_and_fixture(self):
        meta = self.report["metadata"]
        validate_controls(self.report, meta)
        self.assertEqual(tokens(512), tokens(4096)[:640])
        self.assertEqual(meta["tokens"], tokens(4096))
        self.assertEqual(meta["tokens"][:640], meta["tokens"][640:1280])
        reused = set()
        for n in LENGTHS:
            for mode in MODES:
                sample = self.report["samples"][str(n)][mode]
                if "reused_from" in sample:
                    reused.add((n, mode))
                self.assertEqual(len(sample["top1"]), DECODE + 1)
                self.assertEqual(len(sample["prefill_ns"]), REPEATS)
                self.assertEqual(sample["prefill_tok_s"], median(n * 1e9 / t for t in sample["prefill_ns"]))
                self.assertEqual(sample["decode_tok_s"],
                                 median(DECODE * 1e9 / sum(ts) for ts in sample["decode_ns"]))
        self.assertEqual(reused, {(128, "engine"), (128, "native"), (512, "engine")})

    def test_reject_mismatched_controls(self):
        meta = self.report["metadata"]
        with self.assertRaisesRegex(ValueError, "gpu"):
            validate_controls(self.report, dict(meta, gpu="another device"))
        swapped = deepcopy(self.report)
        swapped["samples"]["512"]["flash"]["flash_attention"] = False
        with self.assertRaisesRegex(ValueError, "512 flash"):
            validate_controls(swapped, meta)

    def test_verify_flash_graph_and_precision(self):
        log = ("offloaded 25/25 layers to GPU\nflash_attn = enabled\nFLASH_ATTN_EXT\n"
               "n_batch = 512\nn_ubatch = 512\nK (f32) V (f32)")
        text = "10 1\n" * (REPEATS * (DECODE + 1))
        self.assertTrue(parse_sample(512, "flash", text, log)["flash_attention"])
        for marker in ("FLASH_ATTN_EXT", "K (f32)", "n_ubatch", "enabled"):
            with self.assertRaises(ValueError):
                parse_sample(512, "flash", text, log.replace(marker, ""))

    def test_engine_flash_sweep(self):
        report = read(HERE.parent / "performance/history/granite-pr50.json.gz")
        validate_controls(self.report, report["metadata"])
        for n in LENGTHS:
            row = report["samples"][str(n)]
            for mode in ("native", "flash"):
                expected = self.report["samples"][str(n)][mode].copy()
                expected.setdefault("reused_from", self.report["metadata"]["revision"])
                self.assertEqual(row[mode], expected)
            sample = row["engine"]
            self.assertNotIn("reused_from", sample)
            self.assertEqual(len(sample["top1"]), DECODE + 1)
            self.assertEqual(len(sample["prefill_ns"]), REPEATS)
            self.assertEqual([len(run) for run in sample["decode_ns"]], [DECODE] * REPEATS)
            self.assertEqual(sample["prefill_tok_s"], median(n * 1e9 / t for t in sample["prefill_ns"]))
            self.assertEqual(sample["decode_tok_s"], median(DECODE * 1e9 / sum(ts) for ts in sample["decode_ns"]))

    def test_fused_down_sweep(self):
        history = HERE.parent / "performance/history"
        baseline = read(history / "granite-pr58.json.gz")
        report = read(history / "granite-pr63.json.gz")
        validate_controls(baseline, report["metadata"])
        self.assertTrue(report["metadata"]["fused_down"])
        for n in LENGTHS:
            row = report["samples"][str(n)]
            for mode in ("native", "flash"):
                self.assertEqual(row[mode], baseline["samples"][str(n)][mode])
            engine = row["engine"]
            runs = engine["runs"]
            self.assertEqual(len(runs), REPEATS)
            for run in runs:
                self.assertEqual(len(run["top1"]), DECODE + 1)
                self.assertEqual(len(run["decode_ns"][0]), DECODE)
            self.assertEqual(engine["prefill_tok_s"], median(n * 1e9 / r["prefill_ns"][0] for r in runs))
            self.assertEqual(engine["decode_tok_s"], median(DECODE * 1e9 / sum(r["decode_ns"][0]) for r in runs))

    def test_auto_down_sweep(self):
        history = HERE.parent / "performance/history"
        baseline = read(history / "granite-pr58.json.gz")
        report = read(history / "granite-pr64.json.gz")
        self.assertEqual(report["metadata"]["down"], "auto")
        validate_controls(baseline, report["metadata"])
        for n in LENGTHS:
            row = report["samples"][str(n)]
            old = baseline["samples"][str(n)]
            for mode in ("native", "flash"):
                self.assertEqual(row[mode], old[mode])
            engine = row["engine"]
            runs = engine["runs"]
            self.assertEqual(len(runs), REPEATS)
            for run in runs:
                self.assertEqual(run["top1"], old["engine"]["top1"])
                self.assertEqual(len(run["decode_ns"][0]), DECODE)
            self.assertEqual(engine["prefill_tok_s"], median(n * 1e9 / r["prefill_ns"][0] for r in runs))
            self.assertEqual(engine["decode_tok_s"], median(DECODE * 1e9 / sum(r["decode_ns"][0]) for r in runs))

    def test_multiwarp_sweeps(self):
        for revision in (51, 52, 53, 54, 55):
            with self.subTest(revision=revision):
                self.check_multiwarp_sweep(revision, revision - 1)
        # PR #56 only measured generic Int8.
        self.check_multiwarp_sweep(57, 55)
        self.check_multiwarp_sweep(58, 57)

    def check_multiwarp_sweep(self, revision, baseline):
        history = HERE.parent / "performance/history"
        previous = read(history / f"granite-pr{baseline}.json.gz")
        report = read(history / f"granite-pr{revision}.json.gz")
        validate_controls(previous, report["metadata"])
        for n in LENGTHS:
            row = report["samples"][str(n)]
            old = previous["samples"][str(n)]
            for mode in ("native", "flash"):
                self.assertEqual(row[mode], old[mode])
            sample = row["engine"]
            self.assertNotIn("reused_from", sample)
            self.assertEqual(sample["top1"], old["engine"]["top1"])
            self.assertEqual(len(sample["prefill_ns"]), REPEATS)
            self.assertEqual([len(run) for run in sample["decode_ns"]], [DECODE] * REPEATS)
            self.assertEqual(sample["prefill_tok_s"], median(n * 1e9 / t for t in sample["prefill_ns"]))
            self.assertEqual(sample["decode_tok_s"], median(DECODE * 1e9 / sum(ts) for ts in sample["decode_ns"]))
