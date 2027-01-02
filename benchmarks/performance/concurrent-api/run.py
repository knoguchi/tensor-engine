"""Measure a private GPU server or the C ABI with identical closed-loop clients."""

import csv
import ctypes as ct
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "clickhouse"))
import measure as ch


def query():
    sql = ch.query()
    expression = os.environ.get("TE_BENCH_EXPRESSION")
    if os.environ.get("TE_BENCH_SMALL") == "1" or expression:
        expr = "x"
        for _ in range(32):
            expr = f"(matmul {expr} w)"
        replacement = "(matmul x w)"
        if expression == "tensor":
            for _ in range(15):
                replacement = f"(add {replacement} x)"
            replacement = f"(mul {replacement} 0.0625)"
        elif expression:
            for _ in range(8):
                replacement = f"(mul (mul {replacement} 2.0) 0.5)"
        sql = sql.replace(expr, replacement)
    return sql


class Process(ct.Structure):
    _fields_ = [
        ("pid", ct.c_uint),
        ("used", ct.c_ulonglong),
        ("gpu", ct.c_uint),
        ("compute", ct.c_uint),
    ]


def reader(pid):
    nv = ct.CDLL("libnvidia-ml.so.1")
    handle = ct.c_void_p()
    util = ch.gpu_reader()
    if nv.nvmlDeviceGetHandleByIndex_v2(0, ct.byref(handle)):
        raise RuntimeError("GPU not found")

    def sample():
        processes = (Process * 128)()
        count = ct.c_uint(len(processes))
        if nv.nvmlDeviceGetComputeRunningProcesses_v3(
            handle, ct.byref(count), processes
        ):
            raise RuntimeError("NVML process query failed")
        used = next(p.used for p in processes[: count.value] if p.pid == pid)
        rss = int(Path(f"/proc/{pid}/statm").read_text().split()[1]) * os.sysconf(
            "SC_PAGE_SIZE"
        )
        return util(), used, rss

    return sample


def run(folder, level, seconds, sample, lib):
    rows = int(os.environ.get("TE_BENCH_ROWS", "1024"))
    expected = 1 if rows == 1 else 523776
    placements = ch.TRACE.with_suffix(".placement")
    ready = threading.Barrier(level + 1, timeout=120)
    go = threading.Event()
    stop = threading.Event()
    sql = (
        query()
        .replace("tensor_run", "tensorGraphEvaluate")
        .replace(".1.data[1]", ".1[1]")
    )

    def worker():
        conn = None
        try:
            if lib:
                out = (ct.c_float * (1024 * 512))()

                def submit():
                    return lib.request(out)
            else:
                conn = ch.connect()

                def submit():
                    return int(ch.execute(conn, sql))

            for _ in range(3):
                if submit() != expected:
                    raise ValueError("warmup checksum")
            ready.wait()
            go.wait()
            times = []
            while not stop.is_set():
                a = time.perf_counter_ns()
                result = submit()
                times.append((a, time.perf_counter_ns()))
                if result != expected:
                    raise ValueError("checksum")
            return times
        except Exception:
            ready.abort()
            raise
        finally:
            if conn:
                conn.close()

    with ThreadPoolExecutor(level) as pool:
        tasks = [pool.submit(worker) for _ in range(level)]
        gpu = []
        try:
            ready.wait()
            offset = ch.TRACE.stat().st_size
            placement_offset = (
                placements.stat().st_size if placements.exists() else None
            )
            start = time.perf_counter_ns()
            go.set()
            while (now := time.perf_counter_ns()) - start < seconds * 1e9:
                gpu.append((now - start, *sample()))
                time.sleep(0.05)
        except Exception:
            for task in tasks:
                if task.done() and task.exception():
                    task.result()
            raise
        finally:
            stop.set()
            go.set()
        requests = [
            (i, a - start, b - start)
            for i, t in enumerate(tasks)
            for a, b in t.result()
        ]
    with ch.TRACE.open("rb") as f:
        f.seek(offset)
        locks = [tuple(map(int, r.split(b","))) for r in f]
    if len(locks) != len(requests) or any(r != rows for r, _, _ in locks):
        raise ValueError((len(requests), len(locks), locks[:3]))
    folder.mkdir(parents=True)
    for name, header, rows in [
        ("requests", "worker start_ns end_ns", requests),
        ("locks", "rows wait_ns held_ns", locks),
        ("gpu", "offset_ns utilization vram rss", gpu),
    ]:
        with (folder / (name + ".csv")).open("x") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(header.split())
            w.writerows(rows)
    if placement_offset is not None:
        with (
            placements.open("rb") as source,
            (folder / "placement.csv").open("wb") as sink,
        ):
            source.seek(placement_offset)
            records = source.readlines()
            if len(records) != len(requests):
                raise ValueError(
                    f"{len(records)} placement records for {len(requests)} requests"
                )
            sink.write(b"cpu_steps,gpu_steps,upload_bytes,download_bytes,calibrated\n")
            sink.writelines(records)
    print(folder, len(locks), gpu[-1], flush=True)


if __name__ == "__main__":
    mode, folder, seconds, *levels = sys.argv[1:]
    lib = None
    if mode == "c":
        lib = ct.CDLL("./client.so")
        lib.start.argtypes = [ct.c_char_p]
        lib.request.argtypes = [ct.POINTER(ct.c_float)]
        lib.finish.restype = None
        if lib.start(query().split("'")[1].encode()):
            raise RuntimeError("model load")
        pid = os.getpid()
    else:
        pid = int(mode)
    try:
        sample = reader(pid)
        for n in map(int, levels or ch.LEVELS):
            run(Path(folder) / str(n), n, int(seconds), sample, lib)
    finally:
        if lib:
            lib.finish()
