"""Sample process RAM, VRAM and checkpoint handles while running a pinned model."""
import argparse
import csv
import json
import subprocess
import time
from pathlib import Path


def collect(root, model, command):
    manifest = json.loads((model / "packed-checkpoint.json").read_text())
    shard_paths = {(model / name).resolve() for name in manifest["files"]}
    root.mkdir()
    with (
        (root / "stdout.txt").open("w") as stdout,
        (root / "stderr.txt").open("w") as stderr,
        (root / "samples.csv").open("w") as samples,
    ):
        out = csv.writer(samples, lineterminator="\n")
        out.writerow(["elapsed_ms", "rss_kib", "peak_rss_kib", "vram_mib", "open_checkpoint_files"])
        start = time.monotonic()
        proc = subprocess.Popen(command, stdout=stdout, stderr=stderr)
        try:
            while proc.poll() is None:
                proc_dir = Path(f"/proc/{proc.pid}")
                rss = {}
                try:
                    for line in (proc_dir / "status").read_text().splitlines():
                        name, text = line.split(":", 1)
                        if name in {"VmRSS", "VmHWM"}:
                            rss[name] = int(text.split()[0])
                except (FileNotFoundError, ProcessLookupError):
                    continue
                try:
                    descriptors = sum(
                        path.readlink() in shard_paths for path in (proc_dir / "fd").iterdir()
                    )
                except OSError:
                    if proc.poll() is not None:
                        break
                    descriptors = ""
                query = subprocess.check_output(
                    ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
                    text=True,
                )
                total = 0
                for row in csv.reader(query.splitlines()):
                    if len(row) == 2 and row[0].strip() == str(proc.pid):
                        total += int(row[1])
                out.writerow([round((time.monotonic() - start) * 1000), rss.get("VmRSS", 0),
                              rss.get("VmHWM", 0), total, descriptors])
                samples.flush()
                time.sleep(0.08)
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()
    if proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, command)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    collect(args.results, args.model, args.command)
