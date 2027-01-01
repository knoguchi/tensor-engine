"""Correlate CUDA work to NVTX scopes by launch, including replayed kernels."""

import csv
import re
import sqlite3
import sys
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path
from statistics import median

root = Path(sys.argv[1])


def lookup(rows):
    starts = [a for a, _, _ in rows]

    def get(t):
        i = bisect_right(starts, t) - 1
        return rows[i][2] if i >= 0 and t < rows[i][1] else ""

    return get


def write(name, header, rows):
    with open(name + ".csv", "w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header.split())
        w.writerows(rows)


def group(k):
    if k in ("rank_one_scan_f32", "gated_delta_net_cuda"):
        return "scan"
    if (
        k
        in (
            "kernel",
            "Kernel2",
            "bf16_gemv",
            "pack_bf16",
            "selected_column_f32",
            "narrow_f32_gemv",
            "strided_matmul",
            "mul_mat_vec_f",
            "mul_mat_f_ids",
            "mm_ids_helper",
            "splitKreduce_kernel",
            "k_compute_batched_ptrs",
        )
        or "gem" in k
    ):
        return "matrix"
    if k.startswith(
        ("top_k", "topk", "k_argsort", "gather", "k_get", "k_set", "lightning")
    ):
        return "index"
    if k.startswith(("strided_map", "cpy", "concat", "fill")):
        return "layout"
    if k.startswith("expression_"):
        return "fused"
    if "reduce" in k or "norm" in k or "soft" in k or "reduction" in k:
        return "reduction"
    if k.startswith(("dsv", "ssm", "rope")):
        return "special"
    if k.startswith(("elementwise", "unary", "k_bin", "scale", "op_")):
        return "pointwise"
    if k in ("te_expression", "grouped_rows_f32"):
        return k
    raise ValueError(k)


def ids(path):
    return [
        (int(t), int(i))
        for t, i in re.findall(r"^(\d+) (\d+)$", path.read_text(), re.MULTILINE)
    ]


def scope(g):
    for label, part in [
        ("HC", "hyper_connection"),
        ("MoE", ".mlp"),
        ("linear", ".linear_attn"),
        ("indexed", ".self_attn"),
        ("PLE", ".ple"),
        ("residual", "residual"),
        ("head", "head"),
    ]:
        if part in g:
            return label
    return g or "other"


detail = []
summary = []
scopes = []
families = []


def trace(tag):
    db = sqlite3.connect(
        (root / (tag + ".sqlite")).resolve().as_uri() + "?mode=ro", uri=True
    )
    nv = list(
        db.execute(
            "select start,end,text from NVTX_EVENTS where end is not null order by start"
        )
    )
    phases = [r for r in nv if r[2] in ("prefill", "decode")]
    assert [p for _, _, p in phases] == (["prefill"] + ["decode"] * 16) * 3
    phase = lookup([(a, b, (i // 17, p)) for i, (a, b, p) in enumerate(phases)])
    graph = lookup([r for r in nv if r not in phases and not r[2].startswith("op:")])
    op = lookup([r for r in nv if r[2].startswith("op:")])
    counts = defaultdict(int)
    times = defaultdict(int)
    metrics = defaultdict(lambda: defaultdict(int))
    spans = defaultdict(list)

    def add(t, kind, name, dur, actual=None, sz=0, replay=0):
        key = phase(t)
        if not key or not key[0]:
            return
        m = metrics[key]
        if kind == "h2d" and sz == 4:
            m["word_uploads"] += 1
        m[kind] += 1
        m[kind + "_ns"] += dur
        m[kind + "_bytes"] += sz
        if actual is not None:
            spans[key].append((actual, actual + dur))
        if kind == "kernel":
            m["replayed"] += bool(replay)
            m["scan"] += group(name) == "scan"
        elif kind == "api":
            if "Synchronize" in name:
                m["sync_ns"] += dur
                m["sync"] += 1
            if "AllocAsync" in name:
                m["alloc"] += 1
            if "GraphLaunch" in name:
                m["graph_launch"] += 1
        idx = (*key, graph(t), op(t) if kind == "kernel" else "", kind, name)
        counts[idx] += 1
        times[idx] += dur

    launch = {}
    for t, dur, corr, k in db.execute(
        "select start,end-start,correlationId,value from CUPTI_ACTIVITY_KIND_RUNTIME join StringIds on nameId=id"
    ):
        launch[corr] = t
        add(t, "api", k, dur)
    for t, dur, corr, k, g in db.execute(
        "select start,end-start,correlationId,value,graphId from CUPTI_ACTIVITY_KIND_KERNEL join StringIds on shortName=id"
    ):
        add(launch[corr], "kernel", k, dur, t, replay=g)
    for t, dur, corr, k, sz in db.execute(
        "select start,end-start,correlationId,copyKind,bytes from CUPTI_ACTIVITY_KIND_MEMCPY"
    ):
        add(
            launch[corr],
            {1: "h2d", 2: "d2h", 8: "d2d"}.get(k, "other"),
            "copy",
            dur,
            t,
            sz,
        )
    for key, m in sorted(metrics.items()):
        assert m["scan"] > 0
        end = 0
        for a, b in sorted(spans[key]):
            m["active_ns"] += max(0, b - max(end, a))
            end = max(end, b)
        m["wall_ns"] = sum(
            b - a for i, (a, b, p) in enumerate(phases) if (i // 17, p) == key
        )
        summary.append([tag, *key, *(m[k] for k in fields.split())])
    groups = defaultdict(lambda: [0, 0])
    for idx in sorted(counts):
        _run, p, g, _o, kind, name = idx
        detail.append([tag, *idx, counts[idx], times[idx]])
        if kind != "kernel":
            continue
        for key in [("family", p, group(name)), ("scope", p, scope(g))]:
            a = groups[key]
            a[0] += counts[idx]
            a[1] += times[idx]
    for (cat, p, k), (count, ns) in sorted(groups.items()):
        n = 2 if p == "prefill" else 32
        (scopes if cat == "scope" else families).append(
            [tag, p, k, count / n, round(ns / n / 1000, 3)]
        )
    db.close()


fields = "wall_ns active_ns kernel kernel_ns replayed graph_launch scan alloc api api_ns sync sync_ns h2d h2d_bytes d2h d2h_bytes d2d d2d_bytes word_uploads"
# Optional explicit tags for newer measurements with phase markers only.
if len(sys.argv) > 2:
    for tag in sys.argv[2:]:
        trace(tag)
    write("trace", "trace run phase " + fields, summary)
    write("families", "trace phase family calls gpu_us", families)
    write("detail", "tag run phase graph op kind name calls ns", detail)
    sys.exit(0)
if (root / "resident128.sqlite").exists():
    trace("resident128")
    write("resident-trace", "trace run phase " + fields, summary)
    write("resident-families", "trace phase family calls gpu_us", families)
    sys.exit(0)
for length in (32, 128):
    for backend in ("te", "llama"):
        trace(backend + str(length))
trace("single128")
trace("prev128")
trace("eager128")
ops = defaultdict(lambda: [0, 0])
for tag, run, phase, graph, op, kind, name, calls, ns in detail:
    if kind != "kernel":
        continue
    label = op.split(":")[1] if op else name
    v = ops[tag, phase, label]
    v[0] += calls
    v[1] += ns
write(
    "operators",
    "trace phase op calls gpu_us",
    [
        (tag, p, k, c / n, round(ns / n / 1000, 3))
        for (tag, p, k), (c, ns) in sorted(ops.items())
        for n in [2 if p == "prefill" else 32]
    ],
)
write("operations", "trace run phase graph op kind name calls ns", detail)
write("summary", "trace run phase " + fields, summary)
write("scopes", "trace phase scope calls gpu_us", scopes)
write("families", "trace phase family calls gpu_us", families)

trials = []
predictions = {}
for n in (32, 128):
    variants = {
        "saved_te": f"new-{n}",
        "saved_llama": f"llama-{n}",
        "pool": f"plain-{n}",
    }
    if n == 128:
        variants.update(
            {v: f"test-{v}" for v in ("plain", "single", "native", "eager")}
        )
    for v, prefix in variants.items():
        key = (n, "llama" if v in ("saved_llama", "native", "eager") else "te")
        warm = []
        for rnd in range(1, n // 16 + 1):
            samples = ids(root / f"{prefix}-{rnd}.out")
            assert len(samples) == 102
            for run in range(6):
                a = samples[17 * run : 17 * (run + 1)]
                pp = a[0][0]
                tg = sum(t for t, _ in a[1:])
                pred = [i for _, i in a]
                assert pred == predictions.setdefault(key, pred), (v, rnd, run, pred)
                trials.append([n, v, rnd, run + 1, pp, tg, " ".join(map(str, pred))])
                if run:
                    warm.append((pp, tg))
        pp, tg = map(median, zip(*warm))
        print(
            n,
            v,
            round(n * 1e9 / pp),
            round(16e9 / tg),
            round(pp / 1000, 2),
            round(tg / 16000, 2),
        )
    for v in ["te", "llama"] if n == 32 else ["te", "llama", "single", "eager", "prev"]:
        observed = [i for t, i in ids(root / f"{v}{n}.out")]
        assert len(observed) in (34, 51)
        assert observed == predictions[
            n, "te" if v in ("te", "single", "prev") else "llama"
        ] * (len(observed) // 17)
    diff = [
        (i, a, b)
        for i, (a, b) in enumerate(zip(predictions[n, "te"], predictions[n, "llama"]))
        if a != b
    ]
    print(n, diff)
    assert diff == ([] if n == 32 else [(5, 6043, 1420)])
write(
    "timings", "prompt variant round run prefill_ns decode_16_ns predicted_ids", trials
)
