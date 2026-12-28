"""Print latency and transfer trends across one or more versioned reports."""

import argparse
from collections import defaultdict
import gzip
import json
import math
from pathlib import Path
from statistics import median


def load(path):
    reader = gzip.open if path.suffix == ".gz" else open
    with reader(path, "rt") as source:
        return json.load(source)


def summarize(report):
    meta = report["metadata"]
    if "results" in report and "sha256" in meta:
        result = {}
        for engine, data in report["results"].items():
            result[f"{engine} prefill"] = (data["prefill_ns"], None)
            result[f"{engine} decode"] = ([v for run in data["decode_ns"] for v in run], None)
        return result
    if report.get("schema") != 1:
        raise ValueError("unknown report format")
    grouped = defaultdict(list)
    for s in report["samples"]:
        if s["kind"] == "residency":
            key = f'residency rows={s["rows"]} bytes={s["budget_bytes"]} {s["phase"]}'
        elif s["kind"] == "budget":
            key = f'budget rows={s["rows"]} bytes={s["budget_bytes"]}'
        else:
            key = (f'{s["kind"]} {s["rows"]}×{s["k"]}×{s["width"]} tiles={s["tiles"]} '
                   f'CPU/GPU={s["cpu_rows"]}/{s["gpu_rows"]}')
        grouped[key].append(s)
    result = {}
    for key, samples in grouped.items():
        if len(samples) != meta["repeats"]:
            raise ValueError(f"incomplete samples for {key}")
        transfers = {(s["h2d_bytes"], s["d2h_bytes"]) for s in samples}
        if len(transfers) != 1:
            raise ValueError(f"inconsistent transfers for {key}")
        result[key] = ([s["elapsed_ns"] for s in samples], transfers.pop())
    if not result:
        raise ValueError("empty report")
    return result


def granite_rates(reports):
    print("\n| Series | Run | Prefill tok/s | Decode tok/s | Δ prefill vs 1 | Δ decode vs 1 | Top-1 differences vs CPU |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for name, first in reports[0]["results"].items():
        for i, report in enumerate(reports):
            data = report["results"][name]
            prefill = data["prefill_tok_s"]
            decode = data["decode_tok_s"]
            differences = len(data.get("top1_mismatches", []))
            label = name
            if name.startswith("gpu-"):
                label += " " + report["metadata"].get("gpu_weights", "F32")
            if name.startswith("gpu-") and "gpu_activations" in report["metadata"]:
                label += " × " + report["metadata"]["gpu_activations"]
            print(f"| {label} | {i+1} | {prefill:.2f} | {decode:.2f} "
                  f"| {prefill / first['prefill_tok_s'] - 1:+.1%} "
                  f"| {decode / first['decode_tok_s'] - 1:+.1%} | {differences} |")


def compare(reports):
    base = reports[0]["metadata"]
    summaries = []
    for report in reports:
        meta = report["metadata"]
        for field in ("profile", "cpu", "gpu", "env", "mode", "warmup", "warmups", "repeats",
                      "cuda_mib", "llama_backend", "sha256", "prompt", "decode", "tokens", "kv", "threads", "llama", "ggml"):
            if meta.get(field) != base.get(field):
                raise ValueError(f"cannot compare different {field}")
        summary = summarize(report)
        if summaries and summary.keys() != summaries[0].keys():
            raise ValueError("workload sets differ")
        summaries.append(summary)
    for i, report in enumerate(reports):
        meta = report["metadata"]
        label = meta.get("version", "Granite") + "@" + meta["revision"][:10]
        if "reference_revision" in meta:
            label += " (CPU and llama.cpp from " + meta["reference_revision"][:10] + ")"
        if meta["dirty"]:
            label += " (dirty)"
        changed = [k for k in ("platform", "rustc", "nvcc", "cxx", "numpy", "gguf")
                   if meta.get(k) != base.get(k)]
        print(f'{i+1}. {label}' + (f' — changed {", ".join(changed)}' if changed else ""))
    if "results" in reports[0]:
        granite_rates(reports)
    print("\n| Workload | Run | Median ms | p95 ms | H→D bytes | D→H bytes | Δ median vs 1 |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for key in summaries[0]:
        baseline = median(summaries[0][key][0])
        for i, summary in enumerate(summaries):
            times, traffic = summary[key]
            mid = median(times)
            p95 = sorted(times)[math.ceil(len(times)*0.95)-1]
            up, down = traffic or ("—", "—")
            print(f"| {key} | {i+1} | {mid/1e6:.4f} | {p95/1e6:.4f} | {up} | {down} "
                  f"| {mid/baseline-1:+.1%} |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    args = parser.parse_args()
    try:
        compare([load(path) for path in args.reports])
    except ValueError as error:
        parser.error(str(error))
