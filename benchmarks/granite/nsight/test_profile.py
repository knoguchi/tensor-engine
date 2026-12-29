import csv
import gzip
from pathlib import Path
import unittest

from extract import group
from report import steps

PROFILE = Path(__file__).resolve().parents[2] / "performance/history/granite-pr38"


class ProfileTest(unittest.TestCase):
    def test_assignments(self):
        for name in ("attention_split", "attention_merge", "prefill_attention"):
            self.assertEqual(group(name, 16, 16, None), "attention")
        for name in ("router_partial", "router_select"):
            self.assertEqual(group(name, 32, 1, None), "router")
        self.assertEqual(group("q81_grouped", 8, 160, None), "expert")
        self.assertEqual(group("q81_expert_pair", 32, 64, None), "expert")
        self.assertEqual(group("q81_matrix", 8, 64, None), "expert")
        self.assertEqual(group("q81_matrix", 16, 1, None), "dense")
        self.assertEqual(group("Kernel2", 2, 1, ("splitKreduce_kernel",)), "router")
        self.assertEqual(group("Kernel2", 2, 1, ("cpy_scalar",)), "attention")
        self.assertEqual(group("quantize_q8_1", 4, 1, ("mul_mat_vec_q", 512, 8)), "expert")
        self.assertEqual(group("quantize_q8_1", 4, 1, ("mul_mat_vec_q", 512, 1)), "norm_pack")

    def test_timeline(self):
        data = steps(PROFILE)
        self.assertEqual(len(data), 258)
        for (backend, step), row in data.items():
            self.assertGreaterEqual(row["outside"], 0)
            self.assertGreater(row["busy"], 0)
            calls = {"engine": (461, 365), "llama": (892, 655)}
            self.assertEqual(row["calls"], calls[backend][int(step > 0)])
            for category in ("attention", "router", "expert", "dense", "norm_pack"):
                self.assertGreater(row[category], 0)

    def test_counters(self):
        with gzip.open(PROFILE / "counters.csv.gz", "rt") as f:
            reader = csv.DictReader(f)
            self.assertEqual(next(reader)["backend"], "units")
            rows = list(reader)
        for backend, expected in (("engine", (20, 18)), ("llama", (36, 21))):
            for phase, count in zip(("prefill", "decode64"), expected):
                for cache in ("all", "none"):
                    selected = [r for r in rows if (r["backend"], r["phase"], r["cache"])
                                == (backend, phase, cache)]
                    self.assertEqual(len(selected), count)
                    self.assertTrue(all(int(r["gpu__time_duration.sum"]) > 0 for r in selected))

    def test_split_profile(self):
        profile = PROFILE.parent / "granite-pr44"
        data = steps(profile)
        self.assertEqual(set(data), {("engine", i) for i in range(129)})
        with gzip.open(profile / "timeline.csv.gz", "rt") as f:
            rows = list(csv.DictReader(f))
        for i in range(129):
            sample = data["engine", i]
            self.assertEqual(sample["calls"], 389 if i else 461)
            attention = {r["kernel"]: int(r["calls"]) for r in rows
                         if r["group"] == "attention" and int(r["step"]) == i}
            if i:
                self.assertEqual(attention["attention_split"], 24)
                self.assertEqual(attention["attention_merge"], 24)
                self.assertNotIn("causal_attention", attention)
            else:
                self.assertEqual(attention["causal_attention"], 24)

    def test_router_profile(self):
        profile = PROFILE.parent / "granite-pr45"
        data = steps(profile)
        with gzip.open(profile / "timeline.csv.gz", "rt") as f:
            rows = [r for r in csv.DictReader(f) if r["group"] == "router"]
        for step in range(129):
            self.assertEqual(data["engine", step]["calls"], 365 if step else 461)
            expected = (["router_partial", "router_select"] if step
                        else ["router_product", "route_topk", "route_weights"])
            self.assertEqual({r["kernel"]: int(r["calls"]) for r in rows
                              if int(r["step"]) == step}, dict.fromkeys(expected, 24))

    def test_prefill_experts(self):
        profile = PROFILE.parent / "granite-pr46"
        data = steps(profile)
        self.assertEqual(set(data), {("engine", i) for i in range(129)})
        with gzip.open(profile / "timeline.csv.gz", "rt") as f:
            calls = {r["kernel"]: int(r["calls"]) for r in csv.DictReader(f)
                     if r["step"] == "0" and r["group"] == "expert"}
        for name in ("q81_routes", "q81_expert_pair", "swiglu_q81", "q81_matrix"):
            self.assertEqual(calls[name], 23)
        for name in ("q81_gate_up", "q81_selected", "quantize_q81"):
            self.assertEqual(calls[name], 1)
        for step in range(1, 129):
            self.assertEqual(data["engine", step]["calls"], 365)

    def test_prefill_attention(self):
        profile = PROFILE.parent / "granite-pr47"
        data = steps(profile)
        self.assertEqual(set(data), {("engine", i) for i in range(129)})
        with gzip.open(profile / "timeline.csv.gz", "rt") as f:
            rows = [r for r in csv.DictReader(f) if r["group"] == "attention"]
        prompt = [r for r in rows if r["step"] == "0"]
        self.assertEqual({r["kernel"] for r in prompt},
                         {"rotary_table", "append_kv", "prefill_attention"})
        tiled = [r for r in rows if r["kernel"] == "prefill_attention"]
        self.assertEqual(len(tiled), 1)
        self.assertEqual([int(tiled[0][k]) for k in ("step", "gx", "bx", "calls")],
                         [0, 512, 128, 24])
        for name in ("attention_split", "attention_merge"):
            self.assertEqual(sum(int(r["calls"]) for r in rows if r["kernel"] == name),
                             128 * 24)

    def test_long_prefill(self):
        profile = PROFILE.parent / "granite-pr49"
        data = steps(profile)
        self.assertEqual(set(data), {("engine", 0), ("llama", 0)})
        with gzip.open(profile / "timeline.csv.gz", "rt") as f:
            rows = list(csv.DictReader(f))
        for backend, calls in (("engine", 435), ("llama", 749)):
            sample = data[backend, 0]
            self.assertEqual(sample["calls"], calls)
            self.assertEqual(sum(sample[k] for k in (
                "attention", "expert", "dense", "router", "norm_pack", "other")), sample["busy"])
            self.assertGreater(sample["expert"], sample["gemm"])
            self.assertGreater(sample["gemm"], 0)
        for r in rows:
            if r["kernel"].startswith("flash_attn_") or r["kernel"] == "prefill_attention":
                self.assertEqual((r["group"], r["calls"]), ("attention", "24"))
            if r["kernel"] == "mul_mat_q":
                expert = r["gx"] in ("288", "2304")
                self.assertEqual(r["group"], "expert" if expert else "dense")
        self.assertEqual(group("Kernel2", 64, 1, ("topk_moe_cuda",), True), "router")
        for x in (288, 2304):
            self.assertEqual(group("quantize_mmq_q8_1", 4096, 2, ("mul_mat_q", x, 1), True), "expert")
        with gzip.open(profile / "counters.csv.gz", "rt") as f:
            reader = csv.DictReader(f)
            next(reader)
            rows = list(reader)
        for backend, count in (("engine", 26), ("llama", 33)):
            for cache in ("all", "none"):
                selected = [r for r in rows if (r["backend"], r["phase"], r["cache"])
                            == (backend, "prefill", cache)]
                self.assertEqual(len(selected), count)
                self.assertTrue(all(int(r["gpu__time_duration.sum"]) > 0 for r in selected))

    def test_flash_prefill(self):
        profile = PROFILE.parent / "granite-pr50"
        self.assertEqual(group("flash_prefill", 1024, 1, None, True), "attention")
        data = steps(profile)
        self.assertEqual(set(data), {("engine", 0)})
        self.assertEqual(data["engine", 0]["calls"], 435)
        with gzip.open(profile / "timeline.csv.gz", "rt") as f:
            rows = [r for r in csv.DictReader(f) if r["group"] == "attention"]
        self.assertEqual({r["kernel"] for r in rows}, {"rotary_table", "append_kv", "flash_prefill"})
        flash = next(r for r in rows if r["kernel"] == "flash_prefill")
        self.assertEqual([int(flash[k]) for k in ("gx", "bx", "calls")], [1024, 128, 24])
        with gzip.open(profile / "counters.csv.gz", "rt") as f:
            metric = "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active"
            active = {r["cache"]: float(r[metric]) for r in csv.DictReader(f)
                      if r["Kernel Name"] == "flash_prefill"}
        self.assertEqual(set(active), {"all", "none"})
        self.assertGreater(min(active.values()), 0)

    def test_multiwarp_experts(self):
        profile = PROFILE.parent / "granite-pr51"
        data = steps(profile)
        self.assertEqual(set(data), {("engine", 0)})
        self.assertEqual(data["engine", 0]["calls"], 412)
        with gzip.open(profile / "timeline.csv.gz", "rt") as f:
            rows = list(csv.DictReader(f))
        self.assertNotIn("swiglu_q81", {r["kernel"] for r in rows})
        fused = {"q81_expert_glu", "q81_expert_down"}
        launches = [r for r in rows if r["kernel"] in fused]
        self.assertEqual({r["kernel"] for r in launches}, fused)
        self.assertEqual(data["engine", 0]["gemm"], sum(int(r["kernel_ns"]) for r in launches))
        for r in launches:
            self.assertEqual(group(r["kernel"], 8, 160, None, True), "expert")
            self.assertEqual([int(r[k]) for k in ("gx", "gy", "gz", "bx", "by", "calls")],
                             [8, 160, 4, 32, 8, 23])
        with gzip.open(profile / "counters.csv.gz", "rt") as f:
            metric = "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active"
            active = {(r["Kernel Name"], r["cache"]): float(r[metric]) for r in csv.DictReader(f)
                      if r["Kernel Name"] in fused}
        self.assertEqual(set(active), {(op, cache) for op in fused for cache in ("all", "none")})
        self.assertGreater(min(active.values()), 0)

    def test_multiwarp_dense(self):
        profile = PROFILE.parent / "granite-pr52"
        data = steps(profile)
        self.assertEqual(set(data), {("engine", 0)})
        self.assertEqual(data["engine", 0]["calls"], 412)
        for tile in ("32x32", "32x64", "64x128"):
            self.assertEqual(group("q81_dense_" + tile, 8, 1, None, True), "dense")
        with gzip.open(profile / "timeline.csv.gz", "rt") as f:
            rows = [r for r in csv.DictReader(f) if r["group"] == "dense"]
        self.assertEqual({r["kernel"] for r in rows}, {"q81_dense_64x128", "q81_vector"})
        projections = [r for r in rows if r["kernel"] == "q81_dense_64x128"]
        self.assertEqual(sorted(int(r["gx"]) for r in projections), [4, 8])
        for r in projections:
            self.assertEqual([int(r[k]) for k in ("gy", "gz", "bx", "by", "calls")],
                             [1, 64, 32, 8, 48])
        with gzip.open(profile / "counters.csv.gz", "rt") as f:
            rows = [r for r in csv.DictReader(f) if r["Kernel Name"] == "q81_dense_64x128"]
        self.assertEqual(sorted(r["cache"] for r in rows), ["all", "all", "none", "none"])
        for r in rows:
            self.assertEqual(int(r["launch__shared_mem_per_block_static"]), 27648)
            self.assertGreater(float(r["sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active"]), 0)

    def test_pipelined_experts(self):
        for revision, glu, down in ((53, 30720, 30720), (54, 26624, 26624), (55, 26624, 39936)):
            with self.subTest(revision=revision):
                self.check_pipelined_experts(revision, glu, down)

    def check_pipelined_experts(self, revision, glu, down):
        profile = PROFILE.parent / f"granite-pr{revision}"
        data = steps(profile)
        self.assertEqual(set(data), {("engine", 0)})
        self.assertEqual(data["engine", 0]["calls"], 412)
        names = {"q81_expert_glu", "q81_expert_down"}
        with gzip.open(profile / "timeline.csv.gz", "rt") as f:
            rows = [r for r in csv.DictReader(f) if r["kernel"] in names]
        self.assertEqual({r["kernel"]: int(r["calls"]) for r in rows}, dict.fromkeys(names, 23))
        self.assertEqual(sum(int(r["kernel_ns"]) for r in rows), data["engine", 0]["gemm"])
        with gzip.open(profile / "counters.csv.gz", "rt") as f:
            rows = [r for r in csv.DictReader(f) if r["Kernel Name"] in names]
        self.assertEqual({(r["Kernel Name"], r["cache"]) for r in rows},
                         {(name, cache) for name in names for cache in ("all", "none")})
        for r in rows:
            size = down if r["Kernel Name"] == "q81_expert_down" else glu
            self.assertEqual(int(r["launch__shared_mem_per_block_static"]), size)
            if revision >= 55:
                reads = int(r["lts__t_sectors_srcunit_tex_op_read.sum"])
                misses = int(r["lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum"])
                self.assertGreater(reads, misses)
                self.assertGreater(misses, 0)
            if revision >= 54:
                self.assertGreater(int(r["sm__inst_executed_op_ldsm.sum"]), 0)
                self.assertEqual(int(r["l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum"]), 0)
                conflicts = int(r["l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum"])
                if revision == 55 and r["Kernel Name"] == "q81_expert_down":
                    # The third stage trades some shared load conflicts for fewer DRAM reads.
                    waves = int(r["l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum"])
                    self.assertLess(conflicts * 100, waves)
                else:
                    self.assertEqual(conflicts, 0)
            for limit in ("registers", "shared_mem", "warps"):
                self.assertGreaterEqual(int(r["launch__occupancy_limit_" + limit]), 2)

    def test_down_locality(self):
        def down(revision):
            profile = PROFILE.parent / f"granite-pr{revision}"
            with gzip.open(profile / "counters.csv.gz", "rt") as f:
                return {r["cache"]: r for r in csv.DictReader(f)
                        if r["Kernel Name"] == "q81_expert_down"}

        old, new = down(54), down(55)
        for cache in ("all", "none"):
            for metric in ("dram__bytes_read.sum", "lts__t_sectors_lookup_miss.sum"):
                self.assertLess(int(new[cache][metric]), int(old[cache][metric]))
