"""Start and stop only the private instance owned by this benchmark."""
from pathlib import Path
import argparse
import os
import subprocess
import time

root = Path.cwd()
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("variant", choices=["before", "after"])
parser.add_argument("--trace", action="store_true")
parser.add_argument("--single", action="store_true")
opts = parser.parse_args()
v = root / opts.variant
ch = str(v / "clickhouse")
client = [ch, "client", "--port", "29300", "--query", "SELECT 1"]


def ready():
    return subprocess.run(client, capture_output=True).returncode == 0


if ready():
    raise SystemExit("private port in use")
env = dict(os.environ, TE88_LOG=str(v/"calls"), TE88_TRACE=str(root/"enable"),
           CLICKHOUSE_WATCHDOG_ENABLE="0")
cmd = [ch, "server", "--config-file", str(root/"config.xml")]
if opts.trace:
    env.update(CUDA_INJECTION64_PATH=str(root/"activity.so"), TE88_ACTIVITY=str(v/"events"))
    env["TE88_LOG"] = str(v/"trace-calls")
with (v/("profile.out" if opts.trace else "server.out")).open("w") as out:
    p = subprocess.Popen(cmd, env=env, stdout=out, stderr=out)
    try:
        for _ in range(180):
            if p.poll() is not None:
                raise RuntimeError("server exited")
            if ready():
                break
            time.sleep(.5)
        else:
            raise RuntimeError("server startup timeout")
        subprocess.run(["python3", "run.py", opts.variant, *(["--trace"] if opts.trace else []), *(["--trials","1"] if opts.single else [])],
                       check=True)
    finally:
        if p.poll() is None:
            p.terminate()
            p.wait(timeout=150)
