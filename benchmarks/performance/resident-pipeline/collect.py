"""Verify fixed-continuation predictions and summarize Qwen4 Wide runs."""

import csv
import re
import sys
from pathlib import Path
from statistics import median


def samples(folder, n, variant, trace):
    if trace:
        stem = folder / f"{variant}{n}"
        path = stem.with_suffix(".trace")
        log = stem.with_suffix(".log").read_text()
        steps = log.split("boundary")[:-1]
        assert len(steps) == 4 * 17
    else:
        first = (n == 32) == (variant == "after")
        stem = folder / f"{'first' if first else 'second'}{n}"
        path = stem.with_suffix(".txt")
        log = stem.with_suffix(".err").read_text()
    hits = re.search(r"plan_hits=(\d+)", log)
    graphs = re.search(r"device_graphs: (\d+)", log)[1]
    rows = [line.split() for line in path.read_text().splitlines()]
    assert len(rows) == (4 if trace else 6) * 17
    for i in range(0, len(rows), 17):
        times, ids = zip(*rows[i : i + 17], strict=True)
        waits = [""] * 4
        if trace:
            waits = []
            for phase in (steps[i : i + 1], steps[i + 1 : i + 17]):
                spans = re.findall(r"interval,wait,(\d+),(\d+),0", "".join(phase))
                assert spans
                waits.extend([sum(int(b) - int(a) for a, b in spans), len(spans)])
        yield [
            variant,
            n,
            "trace" if trace else "speed",
            i // 17 + 1,
            times[0],
            sum(map(int, times[1:])),
            *waits,
            " ".join(ids),
            graphs,
            hits[1] if hits else "",
        ]


def main(folder, baseline):
    with baseline.open() as f:
        saved = [
            r
            for r in csv.DictReader(f)
            if r["fixture"] == "wide"
            and r["process"] == "sweep"
            and r["backend"] in {"te-metal", "llama-metal-native"}
        ]
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(
        [
            "variant",
            "prompt",
            "mode",
            "run",
            "prefill_ns",
            "decode_16_ns",
            "prefill_wait_ns",
            "prefill_calls",
            "decode_16_wait_ns",
            "decode_16_calls",
            "predicted_ids",
            "process_graphs",
            "process_hits",
        ]
    )
    for n in (32, 128):
        predictions = set()
        for backend in ("te-metal", "llama-metal-native"):
            runs = [
                r for r in saved if r["backend"] == backend and int(r["prompt"]) == n
            ]
            assert len(runs) == 6
            for r in runs:
                predictions.add(r["predicted_ids"])
                w.writerow(
                    [
                        backend,
                        n,
                        "saved",
                        r["run"],
                        r["prefill_ns"],
                        r["decode_16_ns"],
                        "",
                        "",
                        "",
                        "",
                        r["predicted_ids"],
                        "",
                        "",
                    ]
                )
            report(backend, n, [(r["prefill_ns"], r["decode_16_ns"]) for r in runs[1:]])
        for variant in ("before", "after"):
            for trace in (False, True):
                runs = list(samples(folder, n, variant, trace))
                for row in runs:
                    predictions.add(row[10])
                    w.writerow(row)
                if trace:
                    print(
                        variant,
                        n,
                        "wait ms",
                        *[
                            median(r[i] for r in runs[1:]) / scale
                            for i, scale in [(6, 1e6), (8, 16e6)]
                        ],
                        file=sys.stderr,
                    )
                else:
                    report(variant, n, [r[4:6] for r in runs[1:]])
        assert len(predictions) == 1


def report(name, n, times):
    p, d = zip(*times, strict=True)
    print(
        name,
        n,
        n * 1e9 / median(map(int, p)),
        16e9 / median(map(int, d)),
        file=sys.stderr,
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
