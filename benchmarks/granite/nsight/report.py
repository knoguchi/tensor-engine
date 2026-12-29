"""Compare step means in microseconds. Kernel times come from Systems, counters from Compute."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
from pathlib import Path
import statistics


def steps(path):
    result = defaultdict(Counter)
    with gzip.open(path / "timeline.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            sample = result[row["backend"], int(row["step"])]
            sample["wall"] = int(row["wall_ns"])
            sample["busy"] = int(row["busy_ns"])
            sample["outside"] = sample["wall"] - sample["busy"]
            sample[row["group"]] += int(row["kernel_ns"])
            if row["group"] == "expert" and row["kernel"] in (
                    "q81_expert_pair", "q81_matrix", "q81_expert_glu", "q81_expert_down", "q81_grouped", "mul_mat_q"):
                sample["gemm"] += int(row["kernel_ns"])
            sample["calls"] += int(row["calls"])
    return dict(result)


def compare(data, indices, reference):
    names = ["expert", "attention", "router", "dense", "norm_pack", "other",
             "busy", "outside", "wall", "calls"]
    if ("engine", 1) not in data:
        names.insert(1, "  gemm")
    for name in names:
        a, b = (statistics.mean(samples[backend, i][name.strip()] for i in indices)
                / (1 if name == "calls" else 1000) for samples, backend in ((data, "engine"), reference))
        print(f"{name:12} {a:10.2f} {b:10.2f} {a-b:+10.2f}")


STALLS = ("long_scoreboard", "barrier", "wait", "mio_throttle", "short_scoreboard")


def counters(path, cache):
    with gzip.open(path / "counters.csv.gz", "rt") as f:
        rows = csv.DictReader(f)
        next(rows)  # units
        for row in rows:
            if row["cache"] != cache:
                continue
            label = row["Kernel Name"].removeprefix("void ").split("<")[0]
            print(row["backend"], row["phase"], label, row["Grid Size"],
                  row["launch__registers_per_thread"],
                  row["sm__warps_active.avg.pct_of_peak_sustained_active"],
                  row["sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active"],
                  row["gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed"],
                  row["lts__t_sector_hit_rate.pct"],
                  *(row.get(f"smsp__average_warps_issue_stalled_{name}_per_issue_active.ratio", "-")
                    for name in STALLS),
                  row.get("derived__local_spilling_requests", "-"),
                  row.get("derived__shared_spilling_requests", "-"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("--counters", choices=["all", "none"])
    parser.add_argument("--baseline", type=Path, help="compare against a saved engine profile")
    args = parser.parse_args()
    samples = steps(args.profile)
    reference = (steps(args.baseline), "engine") if args.baseline else (samples, "llama")
    label = "baseline" if args.baseline else "llama"
    for title, indices in [("prefill", [0]), ("decode", range(1, 129)), ("decode64", [64]),
                           ("first32", range(1, 33)), ("last32", range(97, 129))]:
        if title != "prefill" and ("engine", 1) not in samples:
            continue
        print(f"{title:12}     engine {label:>10}      delta")
        compare(samples, indices, reference)
    if args.counters:
        print("backend phase kernel grid registers occupancy% tensor% DRAM% L2-hit%",
              *STALLS, "local-spills shared-spills")
        counters(args.profile, args.counters)
