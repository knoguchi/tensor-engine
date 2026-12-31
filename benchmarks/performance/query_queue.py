"""Replay the bounded GPU queue and cancellation checks."""
import csv
import math
from pathlib import Path
from statistics import median
import sys

MIB = 1 << 20


def read(path):
    with path.open() as source:
        return [{k: int(v) for k, v in r.items()} for r in csv.DictReader(source)]


def report(folder):
    data = read(folder / "queries.csv")
    assert {r["clients"] for r in data} == {1, 2, 4, 8, 16, 32}
    print("| Clients | Queries/s | p50 ms | p95 ms | p99 ms | Wait p95 ms | Peak MiB | Reserved MiB |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for n in (1, 2, 4, 8, 16, 32):
        calls = [r for r in data if r["clients"] == n]
        assert sorted((r["worker"], r["trial"]) for r in calls) == [
            (i, j) for i in range(n) for j in range(32)]
        elapsed = max(r["end_ns"] for r in calls) - min(r["start_ns"] for r in calls)
        latency = sorted((r["end_ns"] - r["start_ns"]) / 1e6 for r in calls)
        wait = sorted(r["wait_ns"] / 1e6 for r in calls)
        assert all(0 <= r["wait_ns"] <= r["end_ns"] - r["start_ns"] for r in calls)
        assert all(r["query_peak"] == 6*MIB and r["peak_running"] <= 2
                   and r["peak_waiting"] <= 32 for r in calls)
        (peak, reserved), = {(r["pool_peak"], r["peak_reserved"]) for r in calls}
        assert 6*MIB <= peak <= reserved <= 12*MIB
        p95 = math.ceil(.95 * len(calls)) - 1
        p99 = math.ceil(.99 * len(calls)) - 1
        print(f"| {n} | {len(calls)*1e9/elapsed:.1f} | {median(latency):.3f} | "
              f"{latency[p95]:.3f} | {latency[p99]:.3f} | {wait[p95]:.3f} | "
              f"{peak/MIB:.1f} | {reserved/MIB:.1f} |")

    cancelled = read(folder / "cancel.csv")
    assert [r["trial"] for r in cancelled] == list(range(5))
    for r in cancelled:
        assert 0 < r["submitted"] < 1024 and r["live_at_cancel"] > 0
        assert r["reserved_after"] == r["live_after"] == r["waiting_ops"] == 0
        assert r["rejected"] == r["recovered"] == 1
    times = [r["cancel_ns"]/1e3 for r in cancelled]
    delta = max(abs(r["free_before"]-r["free_after"]) for r in cancelled)
    print(f"\nCancellation through worker return took {median(times):.2f} µs "
          f"at the median ({min(times):.2f}–{max(times):.2f} µs). "
          f"Maximum absolute change in CUDA free memory was {delta:,} bytes.")


if __name__ == "__main__":
    report(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/"history/query-queue")
