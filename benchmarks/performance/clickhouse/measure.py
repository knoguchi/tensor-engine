"""Run only against the dedicated local server in this benchmark directory."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import csv
import http.client
from pathlib import Path
import threading
import time

LEVELS = (1, 2, 4, 8, 16, 32)
TRACE = Path("locks.csv")
clock = time.perf_counter_ns


def connect():
    return http.client.HTTPConnection("127.0.0.1", 18180, timeout=60)


def execute(conn, sql):
    conn.request("POST", "/", sql)
    response = conn.getresponse()
    body = response.read().decode().strip()
    if response.status != 200:
        raise RuntimeError(body[:1500])
    return body


def setup():
    conn = connect()
    for sql in (
        "CREATE TABLE te80_weights (position UInt32, tensor Tensor(Float32)) ENGINE=MergeTree ORDER BY position",
        """INSERT INTO te80_weights SELECT 0,
           ([512,512],arrayMap(i -> toFloat32(i % 513 = 0),range(262144)))::Tensor(Float32)""",
        "CREATE TABLE te80_input (x Tensor(Float32,[512])) ENGINE=Memory",
        """INSERT INTO te80_input SELECT
           arrayWithConstant(512,toFloat32(number))::Tensor(Float32,[512]) FROM numbers(1024)""",
    ):
        execute(conn, sql)
    conn.close()


def query():
    expr = "x"
    for _ in range(32):
        expr = f"(matmul {expr} w)"
    return f"""SELECT sum(tensor_run('(graph (per_row x Float32)
        (shared w Float32 (512 512)) (output {expr}))',
        'te80_weights',x).1.data[1]) FROM te80_input
        SETTINGS max_threads=1, max_block_size=1024, use_query_cache=0"""


def gpu_reader():
    nv = ct.CDLL("libnvidia-ml.so.1")
    handle = ct.c_void_p()
    if nv.nvmlInit_v2() or nv.nvmlDeviceGetHandleByIndex_v2(0, ct.byref(handle)):
        raise RuntimeError("NVML device 0 unavailable")

    def sample():
        rates = (ct.c_uint * 2)()
        if nv.nvmlDeviceGetUtilizationRates(handle, ct.byref(rates)):
            raise RuntimeError("GPU utilization unavailable")
        return rates[0]
    return sample


def run(level, seconds, folder, sample):
    sql = query()
    ready = threading.Barrier(level+1, timeout=65)
    go = threading.Event()
    stop = threading.Event()

    def worker():
        conn = connect()
        try:
            for _ in range(3):
                if execute(conn, sql) != "523776":
                    raise ValueError("wrong warmup checksum")
            ready.wait()
            go.wait()
            times = []
            while not stop.is_set():
                before = clock()
                result = execute(conn, sql)
                times.append((before, clock()))
                if result != "523776":
                    raise ValueError("wrong checksum")
            return times
        except Exception:
            ready.abort()
            raise
        finally:
            conn.close()

    with ThreadPoolExecutor(level) as pool:
        tasks = [pool.submit(worker) for _ in range(level)]
        samples = []
        try:
            ready.wait()
            offset = TRACE.stat().st_size
            start = clock()
            go.set()
            while clock() - start < seconds * 1e9:
                samples.append((clock()-start, sample()))
                time.sleep(.1)
        finally:
            stop.set()
            go.set()
        requests = [(i, a-start, b-start) for i, task in enumerate(tasks) for a, b in task.result()]
    with TRACE.open("rb") as trace:
        trace.seek(offset)
        locks = [tuple(map(int, row.split(b","))) for row in trace]
    if len(locks) != len(requests) or any(r != 1024 for r, _, _ in locks):
        raise ValueError(f"{len(requests)} queries, {len(locks)} GPU calls, rows {set(r for r, _, _ in locks)}")
    folder.mkdir(parents=True)
    for name, header, rows in (
        ("requests", ("worker","start_ns","end_ns"), requests),
        ("locks", ("rows","wait_ns","execute_ns"), locks),
        ("gpu", ("offset_ns","gpu_percent"), samples),
    ):
        with (folder / f"{name}.csv").open("x") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(header)
            w.writerows(rows)
    print(level, len(requests), samples[-1], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--setup", action="store_true")
    parser.add_argument("--seconds", type=int, default=10)
    parser.add_argument("--levels", type=int, nargs="+", default=LEVELS)
    args = parser.parse_args()
    if args.seconds < 2 or args.output.exists() or any(n not in LEVELS for n in args.levels):
        parser.error("use a fresh output directory, valid levels and at least two seconds")
    if args.setup:
        setup()
    reader = gpu_reader()
    for n in args.levels:
        run(n, args.seconds, args.output / str(n), reader)
