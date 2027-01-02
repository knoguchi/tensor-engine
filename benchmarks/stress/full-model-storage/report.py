"""Summarize captured storage measurements and compare fixed-token predictions."""
import csv
import re
import sys
from pathlib import Path
from statistics import median


def read_run(root, case, prompt):
    path = root / case
    timings = [tuple(map(int, line.split())) for line in (path / "stdout.txt").read_text().splitlines()]
    phases = re.findall(
        r"storage (prefill|decode) logical=(\d+) physical=Some\((\d+)\)",
        (path / "stderr.txt").read_text(),
    )
    if len(timings) != len(phases) or len(timings) < 2 or phases[0][0] != "prefill":
        raise ValueError(f"incomplete measurement for {case}")
    with (path / "samples.csv").open() as f:
        samples = list(csv.DictReader(f))
    assert max(int(row.get("open_checkpoint_files") or 0) for row in samples) == 3
    prefill, decode = timings[0][0], median(t[0] for t in timings[1:])
    ids = [token for _, token in timings]
    return [
        case, prompt, len(timings) - 1, f"{prompt * 1e9 / prefill:.6f}", f"{1e9 / decode:.6f}",
        int(phases[0][1]), *(int(s[1]) for s in phases[1:]),
        sum(int(s[2]) for s in phases),
        max(int(row["peak_rss_kib"]) for row in samples),
        max(int(row["vram_mib"]) for row in samples),
        " ".join(map(str, ids)),
    ], ids


def check_cancellation(root):
    path = root / "cancel"
    log = (path / "stderr.txt").read_text()
    assert "cancelled session_dropped" in log and "resident_bytes: 0" in log
    assert re.search(r"storage cancel logical=[1-9]\d*", log), log
    with (path / "samples.csv").open() as f:
        samples = [row for row in csv.DictReader(f) if row["open_checkpoint_files"]]
    assert not (path / "stdout.txt").read_text().strip()
    assert max(int(row["open_checkpoint_files"]) for row in samples) == 3
    assert samples[-1]["open_checkpoint_files"] == "0"
    peak = max(int(row["vram_mib"]) for row in samples)
    final = int(samples[-1]["vram_mib"])
    assert final < peak
    print(f"Cancelled decode GPU memory {peak} -> {final} MiB, open model files 3 -> 0", file=sys.stderr)


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow([
        "case", "prompt_tokens", "decode_tokens", "prefill_tok_s", "decode_tok_s",
        "prefill_logical_bytes", "decode_1_logical_bytes", "decode_2_logical_bytes",
        "physical_bytes", "peak_rss_kib", "peak_vram_mib", "top1",
    ])
    first = None
    for case in ("gpu-10g", "gpu-12g", "cpu-control"):
        row, ids = read_run(root, case, 4)
        if first is None:
            first = ids
        elif ids != first:
            raise ValueError(f"predictions changed across plans: {first} / {ids}")
        out.writerow(row)
    check_cancellation(root)
    ref = root / "reference.txt"
    if ref.is_file():
        tokens = [int(token) for token in re.findall(r"^\d+ llama\.cpp (\d+)$", ref.read_text(), re.M)]
        assert len(tokens) == 6
        print(f"TE IDs {first}, reference IDs at the same positions {tokens[3:]}", file=sys.stderr)
