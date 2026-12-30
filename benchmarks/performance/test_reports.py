import io
import json
import costs
import placement_report
import pressure
import device_io
from pathlib import Path
import unittest
from contextlib import redirect_stdout
from copy import deepcopy

from clickhouse import report as clickhouse_report
from clickhouse_llm import report as granite_report
from compare import compare, load, summarize
from grouped import summary
from graph_buffers import compare as buffer_report
from graph_storage import compare as storage_report
from graph_pipeline import compare as graph_report, LIMITS
from grouped_shared_io import MINIMUM, compare as shared_io_report
from grouped_download import PAIRED, UPLOAD_ONLY, compare as download_report, union, intersect
from grouped_overlap import FULL, compare as overlap_report
from grouped_warmup import compare as warmup_report
from grouped_eviction import compare as eviction_report
from grouped_budget import BUDGETS, report as budget_report
from grouped_reserve import prepare_ms, results as reserve_results
from grouped_shared import compare as shared_comparison
from grouped_cache import cycles, results as cache_results
from grouped_graph import results as graph_results
from grouped_replay import results as replay_results
from grouped_workspace import profile, results as workspace_results
from grouped_auto import results as auto_results
from grouped_fusion import results as fusion_results
from grouped_chain import compare_sum, summary as chain_summary
from grouped_pipeline import compare_inputs, summary as pipeline_summary
from run import cases, read_samples


class Reports(unittest.TestCase):
    def test_clickhouse_granite_io(self):
        comparison = list(granite_report.compare())
        self.assertEqual(len(comparison), 12)
        for old, new in zip(comparison[::2], comparison[1::2]):
            self.assertEqual(old["tokens"], new["tokens"])
            for key in ("weights", "prefill_gpu", "decode_gpu", "host"):
                self.assertEqual(old[key], new[key])
                self.assertGreater(old[key], 0)
            self.assertEqual(old["device_calls"] + new["device_calls"], 0)
        old, new = (granite_report.traffic(granite_report.ROOT / v)
                    for v in granite_report.VARIANTS)
        self.assertEqual(old, new)
        self.assertTrue(all(r["d2d"] == 0 and min(r["h2d"], r["d2h"]) > 0
                            for r in old.values()))

    def test_device_graph_io(self):
        for name in ("before", "uncached", "after"):
            data = device_io.read(device_io.HISTORY / f"{name}.csv")
            for (_, rows), (_, calls, size) in data.items():
                self.assertEqual(calls, 3 if name == "before" else 0)
                self.assertEqual(size, calls * rows * 512 * 4)


    def test_pressure(self):
        cases = list(pressure.compare())
        self.assertEqual(len(cases), 318)
        self.assertEqual(sum(s == "common" for s, *_ in cases), 264)
        for rows, budget in ((1024, 6), (4096, 24)):
            [(old, new)] = [(a, b) for suite, m, key, a, b in cases
                            if suite == "fork" and m == budget and key == ("fork_mul", rows, 512, 512)]
            size = rows * 512 * 4
            self.assertEqual(old[6:], (size, size))
            self.assertEqual(new[6:], (0, 0))
            self.assertEqual((old[4], new[4]), (budget * pressure.MIB,) * 2)


    def setUp(self):
        rows = read_samples(
            "cpu_rows,gpu_rows,elapsed_ns,h2d_bytes,d2h_bytes,max_abs_error\n"
            "1,2,1000000,12,4,0\n1,2,3000000,12,4,0\n1,2,2000000,12,4,0\n"
        )
        self.report = {
            "schema": 1,
            "metadata": {"profile": "smoke", "version": "0.3.0", "revision": "abc",
                         "cpu": "A", "dirty": False, "repeats": 3},
            "samples": [dict(row, kind="direct", rows=3, k=2, width=1, tiles=1) for row in rows],
        }

    def test_cost_placement(self):
        cases = {(budget, *key): data for budget, key, data in placement_report.compare()}
        self.assertEqual(len(cases), 264)
        for budget in (16, 128):
            def decision(op, rows):
                return cases[budget, op, rows, 512, 512]["cost"][1:]
            self.assertEqual(decision("matmul", 8), (0, 0, 0))
            self.assertEqual(decision("matmul_warm", 8), (16384, 16384, 1))
            self.assertEqual(decision("matmul_chain", 8), (16384, 16384, 3))
            self.assertEqual(decision("add_softmax", 64), (131072, 131072, 1))

    def test_operator_costs(self):
        result = costs.export(costs.ROOT)
        self.assertEqual(result, json.loads((costs.ROOT / "costs.json").read_text()))
        self.assertEqual(len(result["costs"]), 114)
        for record in result["costs"]:
            self.assertEqual("cached_weight" in record["wall_ns"], record["op"] == "matmul")
            self.assertEqual("rhs_dma" in record["device_ns"], bool(record["rhs_bytes"]))
            self.assertLessEqual(record["max_abs_error"], 1e-4)
            for clock in ("wall_ns", "device_ns"):
                for times in record[clock].values():
                    self.assertTrue(0 < times["p50"] <= times["p95"])

    def test_clickhouse_baseline(self):
        total = 0
        for level in clickhouse_report.LEVELS:
            folder = clickhouse_report.HISTORY / str(level)
            row = clickhouse_report.summary(folder, level)
            count, qps, avg, p50, p95, p99, wait, _, held, share, busy, gpu = row
            total += count
            self.assertTrue(0 < p50 <= p95 <= p99)
            self.assertTrue(0 < wait + held <= avg)
            self.assertTrue(0 < share <= 100 and 0 < busy <= 100 and 0 < gpu <= 100)
            self.assertAlmostEqual(qps * held / 10, busy)
        self.assertEqual(total, 44067)

    def test_persistent_buffers(self):
        rows = list(buffer_report())
        self.assertEqual(len(rows), 12)
        for order, budget, a, b, old, new in rows:
            with self.subTest(order=order, budget=budget):
                self.assertTrue(a > 0 and b > 0)
                self.assertEqual(old[2], new[2])
                self.assertEqual(old[6:], new[6:])

    def test_shared_storage(self):
        rows = list(storage_report())
        self.assertEqual(len(rows), 12)
        for order, budget, old, new in rows:
            with self.subTest(order=order, budget=budget):
                self.assertEqual(old[2], new[2])
                self.assertEqual(old[6:], new[6:])
                self.assertGreater(new[0], 0)

    def test_graph_pipeline(self):
        root = Path(__file__).parent / "history/graph-pr77"
        for path in (root, root / "reuse"):
            rows = list(graph_report(path))
            self.assertEqual(len(rows), 24)
            for order, budget, mode, data in rows:
                warm, first, graphs, up, down, triple, live, pool, pinned = data
                self.assertTrue(warm > 0 and first > 0 and 0 < live <= pool)
                if mode == "session":
                    self.assertEqual((graphs, up, down, triple, pinned), (0, 0, 0, 0, 0))
                else:
                    self.assertEqual(graphs, 5 + LIMITS.index(budget))
                    self.assertGreater(pinned, 0)
                    if budget == LIMITS[-1]:
                        self.assertGreater(triple, 0, order)

    def test_grouped(self):
        results = summary(Path(__file__).parent / "history/grouped-pr58")
        self.assertEqual([r[0] for r in results], [128, 512, 1024, 2048, 4096])
        self.assertTrue(all(t > 0 for row in results for t in row[1:]))

    def test_grouped_pipeline(self):
        samples = pipeline_summary(Path(__file__).parent / "history/grouped-pr59")
        self.assertEqual([s[0] for s in samples], [128, 512, 1024, 2048, 4096])
        for rows, _, _, h, d, h2, d2 in samples:
            self.assertEqual(h2, rows * (512 + 8) * 4)
            self.assertEqual(d2, rows * 1024 * 4)
            self.assertEqual((h - h2, d - d2), (8 * d2, 8 * d2))

    def test_resident_inputs(self):
        history = Path(__file__).parent / "history"
        samples = list(compare_inputs(history / "grouped-pr60", history / "grouped-pr59"))
        self.assertEqual(len(samples), 5)
        for rows, _, _, h, d, h2, d2 in samples:
            self.assertEqual((h, d), (rows * (512 + 8) * 4, rows * 1024 * 4))
            self.assertEqual((h2, d2), (0, d + 4))

    def test_grouped_chain(self):
        samples = chain_summary(Path(__file__).parent / "history/grouped-pr61")
        self.assertEqual(len(samples), 15)
        for rows, depth, _, _, h, d, h2, d2 in samples:
            final = rows * 8 * 512 * 4
            # A pair produces twice the final width, then the final width.
            outputs = (depth // 2) * 3 * final
            self.assertEqual((h, d), (outputs - final, outputs + 4 * depth))
            self.assertEqual((h2, d2), (0, final + 4))

    def test_grouped_chain_sum(self):
        history = Path(__file__).parent / "history"
        results = list(compare_sum(history / "grouped-pr62", history / "grouped-pr61"))
        self.assertEqual(len(results), 15)
        for rows, _, _, _, h, d, h2, d2 in results:
            self.assertEqual((h, h2), (0, 0))
            self.assertEqual(d2, rows * 512 * 4 + 4)
            self.assertEqual(d - 4, 8 * (d2 - 4))

    def test_fused_peaks(self):
        history = Path(__file__).parent / "history"
        data = list(fusion_results(history / "grouped-pr63", history / "grouped-pr62"))
        self.assertEqual(len(data), 15)
        for rows, _, _, old, _, new in data:
            self.assertGreater(new, 34)
            self.assertGreaterEqual(old - new, rows * 8 * 512 * 4 / (1 << 20))

    def test_download_intervals(self):
        kernels = union([(6, 10), (0, 4), (3, 5)])
        self.assertEqual(kernels, [(0, 5), (6, 10)])
        both = list(intersect(kernels, [(2, 7), (8, 9)]))
        self.assertEqual(list(intersect([(3, 6), (7, 10)], both)), [(3, 5), (8, 9)])

    def test_grouped_download(self):
        cases = list(download_report(Path(__file__).parent / "history" / "grouped-pr76"))
        self.assertEqual(len(cases), 36)
        for _, limit, pr, data, (down, triple) in cases:
            self.assertTrue(0 <= triple <= down <= 1)
            if pr == 75 or limit <= UPLOAD_ONLY:
                self.assertEqual(down, 0)
            if pr == 76 and limit >= PAIRED:
                self.assertEqual(data[2] * 2**20, PAIRED)
                self.assertGreater(triple, 0)

    def test_grouped_overlap(self):
        root = Path(__file__).parent / "history" / "grouped-pr75"
        cases = list(overlap_report(root))
        self.assertEqual(len(cases), 16)
        for _, budget, old, (times, fraction, held, _, _, pinned) in cases:
            self.assertEqual(old is not None, budget in (MINIMUM, *BUDGETS))
            self.assertEqual(fraction == 0, budget == MINIMUM)
            self.assertEqual(pinned == 0, budget == MINIMUM)
            self.assertTrue(all(t > 0 for t in times))
            self.assertLessEqual(held * 2**20, budget)
            if budget >= FULL:
                self.assertEqual(held * 2**20, FULL)

    def test_grouped_shared_io(self):
        root = Path(__file__).parent / "history" / "grouped-pr74"
        cases = list(shared_io_report(root))
        self.assertEqual(len(cases), 12)
        for _, budget, total, old, new, refresh in cases:
            self.assertEqual(old is None, budget == MINIMUM)
            self.assertEqual(new[1:4], (15, 0, total))
            self.assertEqual(new[-1], MINIMUM)
            self.assertEqual(new[7] * 2**20, MINIMUM)
            self.assertTrue(all(t > 0 for t in refresh))

    def test_grouped_warmup(self):
        root = Path(__file__).parent / "history" / "grouped-pr73"
        cases = list(warmup_report(root))
        self.assertEqual(len(cases), 10)
        misses = 0
        for _, _, (old, _), (new, prep) in cases:
            self.assertEqual(old[1:4], new[1:4])  # graph counts and hits
            self.assertEqual(old[7:], new[7:])  # peaks and scratch
            for t, total in zip(prep, new[4:7], strict=True):
                self.assertEqual(t > 0, new[2] > 0)
                self.assertLess(t, total)
            misses += new[2]
        self.assertEqual(misses, 276)

    def test_grouped_eviction(self):
        root = Path(__file__).parent / "history" / "grouped-pr72"
        cases = list(eviction_report(root))
        for mode, hits in (("uniform", [15, 30, 45, 75, 75]), ("skew", [57, 72, 90, 120, 120])):
            runs = [(total, data) for name, _, total, data in cases if name == mode]
            self.assertEqual([data[3] for _, data in runs], hits)
            for total, data in runs:
                self.assertEqual(data[2] + data[3], total)

    def test_grouped_budget(self):
        history = Path(__file__).parent / "history"
        data = [budget_report(history / "grouped-pr71" / str(n), n) for n in BUDGETS]
        self.assertEqual([r[3] for r in data], [15, 45, 45, 75, 75])
        self.assertEqual([r[-1] for r in data], [0, 0, 0, 172266496, 172266496])
        self.assertEqual([r[1:3] for r in data[-2:]], [(15, 0), (15, 0)])
        for pr in (69, 70):
            self.assertEqual(budget_report(history / f"grouped-pr{pr}")[3], 75)

    def test_grouped_reservation(self):
        history = Path(__file__).parent / "history"
        directory = history / "grouped-pr70"
        data = list(reserve_results(directory, history / "grouped-pr69"))
        self.assertEqual(len(data), 15)
        self.assertEqual(prepare_ms(directory, 4), 5.552434)
        self.assertEqual(list(cycles(directory))[1], (4, 5.514688, 10.643941, 6.599829))
        self.assertEqual((directory / "pool.csv").read_text().splitlines()[-1],
                         "70,240149508,268435456,90,15,0")

    def test_shared_grouped_scratch(self):
        history = Path(__file__).parent / "history"
        directory = history / "grouped-pr69"
        data = list(shared_comparison(directory, history / "grouped-pr68"))
        self.assertEqual(len(data), 15)
        self.assertEqual({(p, q) for *_, p, q in data},
                         {(396324100 / 2**20, 240149508 / 2**20)})
        self.assertEqual(list(cycles(directory))[1], (4, 5.510037, 10.620328, 6.492832))

    def test_grouped_cache(self):
        history = Path(__file__).parent / "history"
        directory = history / "grouped-pr68"
        data = list(cache_results(directory, history / "grouped-pr67"))
        self.assertEqual(len(data), 15)
        self.assertEqual({row[5] for row in data}, {(360672512 + 4) / 2**20 + 34})
        self.assertEqual(list(cycles(directory))[1], (4, 5.561785, 16.512794, 6.654778))

    def test_grouped_graph(self):
        history = Path(__file__).parent / "history"
        data = list(graph_results(history / "grouped-pr67", history / "grouped-pr66"))
        self.assertEqual(len(data), 15)
        for _, _, old, new, setup, first, p, q, u, v in data:
            self.assertGreater(min(old, new, setup, first), 0)
            self.assertEqual((p, u), (q, v))
        self.assertEqual(data[-2][:4], (4096, 4, 2.792177, 2.747584))

    def test_grouped_replay(self):
        history = Path(__file__).parent / "history"
        data = list(replay_results(history / "grouped-pr66", history / "grouped-pr65"))
        self.assertEqual(len(data), 15)
        for (rows, _), before, after in data:
            self.assertEqual(before[1], 4 if rows < 1024 else 3)
            self.assertEqual(after[1], 0)
            self.assertLessEqual(after[2], before[2])
            self.assertGreater(after[3], before[3])
            self.assertEqual(after[2], after[3] + (4 + rows * 520 * 4) / 2**20 + 34)

    def test_grouped_workspace(self):
        history = Path(__file__).parent / "history"
        directory = history / "grouped-pr65"
        data = list(workspace_results(directory, history))
        self.assertEqual(len(data), 15)
        self.assertEqual(data[-2], (4096, 4, 4.469066, 5.071696, 2.816905))
        traces = list(profile(directory / "phases.csv"))
        self.assertEqual(traces[1][-2:], (None, None))
        self.assertEqual(traces[2][-3:], (9, 256, 96))
        self.assertEqual(traces[3][-3:], (3, 224, 224))

    def test_automatic_grouped_dispatch(self):
        history = Path(__file__).parent / "history"
        data = list(auto_results(history / "grouped-pr64", history))
        self.assertEqual(len(data), 15)
        for rows, _, mode, *_ in data:
            self.assertEqual(mode, "ordered" if rows < 1024 else "fused")

    def test_matrix(self):
        self.assertEqual(len(list(cases("release"))), 25)
        self.assertEqual(list(cases("int8")), [c for c in cases("release") if c[0] == "int8"])
        self.assertEqual(list(cases("int8-pipeline")),
                         [("int8-pipeline", *c[1:]) for c in cases("int8")])
        for _, rows, k, width, tiles in cases("large"):
            self.assertEqual(rows % 3, 0)
            self.assertEqual(k * width * tiles * 4, 17 * 1024**3)

    def test_q8_comparison(self):
        history = Path(__file__).parent / "history/cuda-q81"
        before, after = [load(history / f"{name}.json.gz") for name in ("before", "after")]
        for report in (before, after):
            self.assertEqual(report["metadata"]["profile"], "q8")
            self.assertFalse(report["metadata"]["dirty"])
            self.assertEqual({(s["kind"], s["rows"], s["k"], s["width"], s["tiles"])
                              for s in report["samples"]}, set(cases("q8")))
            self.assertEqual(max(s["max_abs_error"] for s in report["samples"]), 0)
        old, new = summarize(before), summarize(after)
        self.assertEqual(len(new), 24)
        self.assertEqual({k: v[1] for k, v in old.items()}, {k: v[1] for k, v in new.items()})

    def test_latency_change(self):
        new = deepcopy(self.report)
        new["metadata"]["version"] = "0.4.0"
        for row in new["samples"]:
            row["elapsed_ns"] //= 2
        with redirect_stdout(io.StringIO()) as output:
            compare([self.report, new])
        self.assertIn("2.0000 | 3.0000 | 12 | 4", output.getvalue())
        self.assertIn("-50.0%", output.getvalue())

    def test_mismatch(self):
        new = deepcopy(self.report)
        new["metadata"]["cpu"] = "B"
        with self.assertRaisesRegex(ValueError, "different cpu"):
            compare([self.report, new])
        self.report["samples"].pop()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            summarize(self.report)

    def test_granite(self):
        report = {"metadata": {"sha256": "abc"}, "results": {
            "engine": {"prefill_ns": [1, 2], "decode_ns": [[3, 4], [5, 6]]}}}
        self.assertEqual(summarize(report)["engine decode"], ([3, 4, 5, 6], None))

    def test_budget(self):
        for row in self.report["samples"]:
            row.update(kind="budget", budget_bytes=1024)
        self.assertEqual(summarize(self.report)["budget rows=3 bytes=1024"][1], (12, 4))

    def test_residency_groups_phases_separately(self):
        samples = read_samples(
            "rows,budget_bytes,phase,h2d_bytes,d2h_bytes,elapsed_ns,cached_bytes\n"
            "1,16,cold,8,4,100,4\n1,16,warm,4,4,80,4\n"
        )
        self.report["samples"] = [dict(s, kind="residency") for s in samples]
        self.report["metadata"]["repeats"] = 1
        result = summarize(self.report)
        self.assertEqual(result["residency rows=1 bytes=16 warm"], ([80], (4, 4)))
        self.assertEqual(len(result), 2)

    def test_granite_version_comparison(self):
        report = {"metadata": {"sha256": "abc", "dirty": False, "revision": "123",
                               "llama_backend": "cuda", "cuda_mib": [64]},
                  "results": {"engine": {"prefill_ns": [10], "decode_ns": [[5]],
                                         "prefill_tok_s": 100, "decode_tok_s": 20}}}
        new = deepcopy(report)
        new["results"]["engine"]["decode_tok_s"] = 25
        with redirect_stdout(io.StringIO()) as output:
            compare([report, new])
        self.assertIn("+25.0%", output.getvalue())
        new["metadata"]["llama_backend"] = "cpu"
        with self.assertRaisesRegex(ValueError, "llama_backend"):
            compare([report, new])
