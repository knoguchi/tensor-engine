import unittest

from ops import aggregate
from q8_profile import prefill
from run import compare, engine_results, offloaded_layers, references, summarize


class SummaryTest(unittest.TestCase):
    def test_prefill_trace_ignores_decode_and_rejects_truncation(self):
        prompt = [("q8_embed",), ("q8_matrix",), ("token_top1",)]
        decode = [("q8_embed",), ("q8_vector",), ("token_top1",)]
        self.assertEqual(list(prefill(prompt + decode + prompt)), [prompt, prompt])
        integer = [("q8_embed",), ("q81_matrix",), ("token_top1",)]
        self.assertEqual(list(prefill(integer + decode)), [integer])
        with self.assertRaises(ValueError):
            list(prefill(prompt[:-1]))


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

    def test_operator_totals_keep_placement_and_phase_separate(self):
        row = dict(budget_bytes="16", phase="decode", device="CUDA", op="MatMul",
                   calls="2", elapsed_ns="7", h2d_bytes="8", d2h_bytes="0")
        groups = aggregate([row, row, dict(row, phase="prefill"), dict(row, device="CPU")])
        self.assertEqual(len(groups), 3)
        self.assertEqual(groups[16, "decode", "CUDA", "MatMul"], [4, 14, 16, 0])

    def test_reference_reuses_only_controls_and_checks_conditions(self):
        meta = dict(sha256="model", tokens=[1, 2], prompt=1, decode=1, repeats=1,
                    warmups=1, threads=1, kv="f32", cpu="cpu", gpu="gpu", cuda_mib=[1],
                    llama_backend="cuda", llama="revision", ggml="ggml", dirty=False)
        report = dict(metadata=meta, results={"engine": {}, "f32": {}, "native": {}, "gpu-1MiB": {}})
        self.assertEqual(set(references(report, meta)), {"engine", "f32", "native"})
        for key in ("tokens", "sha256", "gpu", "cuda_mib", "llama"):
            with self.assertRaisesRegex(ValueError, key):
                references(report, {**meta, key: None})
        for changes in (dict(dirty=True), dict(reference_revision="other")):
            with self.assertRaises(ValueError):
                references(dict(report, metadata={**meta, **changes}), meta)
        gpu = engine_results("90 1 100\n70 3 100\n", [1], 1, 1, 1, cuda_only=True)
        self.assertEqual(list(gpu), ["gpu-1MiB"])
        self.assertEqual(gpu["gpu-1MiB"]["top1"], [1, 3])

    def test_graph_counters_include_first_launch(self):
        rows = "100 1 128 0 0\n70 2 128 1 1\n50 3 128 0 1\n"
        result = engine_results(rows * 2, [1], 1, 2, 2, cuda_only=True)["gpu-1MiB"]
        self.assertEqual((result["graph_captures"], result["graph_launches"]), (2, 4))
        with self.assertRaises(ValueError):
            engine_results(rows.replace("1 1\n", "1 0\n"), [1], 1, 2, 1, cuda_only=True)

    def test_require_full_cuda_offload(self):
        self.assertEqual(offloaded_layers("load_tensors: offloaded 25/25 layers to GPU"), 25)
        for log in ["", "offloaded 1/25 layers to GPU", "offloaded 0/0 layers to GPU"]:
            with self.assertRaises(RuntimeError):
                offloaded_layers(log)

    def test_budget_phases_have_separate_predictions_and_cache_sizes(self):
        cpu = "100 1 0\n80 2 0\n"
        gpu = "90 1 1048576\n70 3 512\n"
        results = engine_results(cpu + gpu, [1], 1, 1, 1)
        self.assertEqual(results["engine"]["top1"], [1, 2])
        self.assertEqual(results["gpu-1MiB"]["top1"], [1, 3])
        self.assertEqual(results["gpu-1MiB"]["cached_bytes"], [1048576, 512])
        with self.assertRaises(ValueError):
            engine_results(cpu + gpu.replace("1048576", "1048577"), [1], 1, 1, 1)
        with self.assertRaises(ValueError):
            engine_results(cpu, [1], 1, 1, 1)


if __name__ == "__main__":
    unittest.main()
