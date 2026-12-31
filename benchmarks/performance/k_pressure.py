"""Replay #144 latency, storage and per-worker GPU overlap against #143."""
import csv
import gzip
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

from k_pipeline import HISTORY, MIB, overlap, samples, trace


def rows(path):
    with path.open() as f:
        for row in csv.DictReader(f):
            yield {key: int(value) for key, value in row.items()}


def extract(prefix):
    # Join by launch thread. Intersecting activities from different
    # sessions would give false overlap even for two synchronous calls.
    source = prefix.with_suffix(".sqlite")
    if source.exists():
        with sqlite3.connect(source.as_uri() + "?mode=ro", uri=True) as db, \
                gzip.open(prefix.with_suffix(".csv.gz"), "wt") as out:
            w = csv.writer(out, lineterminator="\n")
            w.writerow(["start", "end", "kind", "bytes", "stream", "tid"])
            w.writerows(db.execute("""
                SELECT k.start,k.end,copyKind,bytes,streamId,globalTid&16777215
                  FROM CUPTI_ACTIVITY_KIND_MEMCPY k
                  LEFT JOIN CUPTI_ACTIVITY_KIND_RUNTIME r USING(correlationId)
                UNION ALL
                SELECT k.start,k.end,0,0,streamId,globalTid&16777215
                  FROM CUPTI_ACTIVITY_KIND_KERNEL k
                  LEFT JOIN CUPTI_ACTIVITY_KIND_RUNTIME r USING(correlationId)
                ORDER BY 1
            """))
    by_tid = defaultdict(list)
    for *event, tid in trace(prefix.parent, prefix.name):
        by_tid[tid].append(event)
    return {tid: iter(events) for tid, events in by_tid.items()}


def shape(row):
    return tuple(row[k] for k in ("m", "k", "n", "budget"))


def read(prefix, sessions, trials):
    result = defaultdict(list)
    for row in rows(prefix.with_suffix(".csv")):
        key = shape(row)
        m, k, n, budget = key
        assert row["sessions"] == sessions and 1 <= row["active"] <= sessions
        assert row["h2d"] == (m+n)*k*4 and row["d2h"] == m*n*4
        assert row["error"] == 0 and 0 < row["peak"] <= budget
        assert row["pinned_after"] >= row["pinned_before"]
        if not row["trial"]:
            assert row["pinned_before"] == 0
        result[key].append(row)
    events = extract(prefix)
    rates = defaultdict(list)
    choices = defaultdict(set)
    for r in rows(prefix.with_name(prefix.name + "-trace.csv")):
        key = shape(r)
        mode = "async" if r["mode"] == 2 else "sync"
        choices[key, r["trial"]].add("A" if mode == "async" else "S")
        rate = overlap(events[r["tid"]], *key[:3], mode)
        if mode == "sync":
            assert rate == (0, 0)
        rates[key, r["trial"]].append(rate)
    assert all(next(it, None) is None for it in events.values())
    for key, group in result.items():
        extended = sessions == 2 and key[-1] == 1024*MIB
        calls = 4 if extended else trials
        assert sorted((r["worker"], r["trial"]) for r in group) == [
            (w, t) for w in range(sessions) for t in range(calls)]
        assert all(len(rates[key, t]) == sessions for t in range(4 if extended else 2))
    return result, rates, choices


def fmt(values, digits=3):
    return " / ".join(f"{v:.{digits}f}" for v in values)


def report(folder, size, sessions):
    trials = 2 if size == "large" else 7
    new, rates, choices = read(folder / (size + ("-pair" if sessions == 2 else "-solo")), sessions, trials)
    if sessions == 2:
        old, old_rates, _ = read(folder / (size + "-legacy"), sessions, trials)
    else:
        saved = HISTORY / "k-panel-cost"
        old = {k: list(v.values()) for k, v in samples(saved / (size+".csv"), None, trials).items()}
        events = trace(saved, size+"-auto")
        old_rates = {}
        for key, group in old.items():
            mode = "async" if group[0]["mode"] == 2 else "sync"
            old_rates[key, 0] = [overlap(events, *key[:3], mode)]
        assert next(events, None) is None
    assert old.keys() == new.keys()
    for key, group in old.items():
        m, k, n, budget = key
        extended = sessions == 2 and budget == 1024*MIB
        for phase in range(4 if extended else 2):
            def select(data):
                if extended:
                    return [r for r in data if r["trial"] == phase]
                return [r for r in data if bool(r["trial"]) == bool(phase)]
            before, after = select(group), select(new[key])
            a, b = [median(r["ns"] for r in data)/1e6 for data in (before, after)]
            peaks = [max(r["peak"] for r in data)/MIB for data in (before, after)]
            pin = max(r["pinned_after"] for r in after)/MIB
            modes = "/".join(sorted({"A" if r["mode"] == 2 else "S" for r in after}))
            traced = "/".join(sorted(choices[key, phase]))
            if traced != modes:
                modes += f" ({traced})"

            def percent(source):
                if (key, phase) not in source:
                    return "—"
                return fmt([median(v) for v in zip(*source[key, phase])], 2)
            label = str(phase+1) if extended else ("repeat" if phase else "first")
            print(f"| {m}×{k}×{n} | {budget//MIB} | {label} | {modes} | "
                  f"{a:.3f} / {b:.3f} | {100*(b/a-1):+.2f}% | {fmt([(m+n)*k*4/MIB,m*n*4/MIB])} | "
                  f"{fmt(peaks)} | {pin:.3f} | {percent(old_rates)} | {percent(rates)} |")


        if extended:
            def summary(records):
                times = [r["ns"] / 1e6 for r in records]
                slower = [max(r["ns"] for r in records if r["trial"] == i) / 1e6 for i in range(4)]
                return sum(times) / len(times), sum(slower)
            old_mean, old_sum = summary(group)
            new_mean, new_sum = summary(new[key])
            print(f"\nAt 1 GiB per session, mean latency over eight calls changed from "
                  f"{old_mean:.3f} to {new_mean:.3f} ms ({100*(new_mean/old_mean-1):+.2f}%). "
                  f"The sum of the slower worker times across four rounds changed from "
                  f"{old_sum:.3f} to {new_sum:.3f} ms ({100*(new_sum/old_sum-1):+.2f}%).")


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve() if len(sys.argv)>1 else HISTORY / "k-panel-pressure"
    for count in (1, 2):
        print(f"\n### {count} concurrent session{'s' if count>1 else ''}\n")
        print("| M×K×N | Budget | Call | Mode | Time ms | Change | H2D / D2H | GPU peak | Pinned | Old overlap % | New overlap % |")
        print("|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for case in ("small", "large"):
            report(root, case, count)
