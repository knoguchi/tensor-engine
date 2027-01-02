"""Check that concurrent callers keep one weight and release its last owner."""

import ctypes as ct
import threading
from concurrent.futures import ThreadPoolExecutor

lib = ct.CDLL("./client.so")
lib.start.argtypes = [ct.c_char_p]
lib.request.argtypes = [ct.POINTER(ct.c_float)]
lib.te_device_constant_bytes.restype = ct.c_uint64
lib.finish.restype = None

expr = "x"
for _ in range(32):
    expr = f"(matmul {expr} w)"
graph = f"(graph (per_row x Float32) (shared w Float32 (512 512)) (output {expr}))"
assert lib.start(graph.encode()) == 0
start = threading.Barrier(2, timeout=10)


def worker():
    output = (ct.c_float * (1024 * 512))()
    start.wait()
    for _ in range(10):
        assert lib.request(output) == 523776


try:
    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(worker) for _ in range(2)]
        for job in jobs:
            job.result()
    assert lib.te_device_constant_bytes() == 512 * 512 * 4
finally:
    lib.finish()
assert lib.te_device_constant_bytes() == 0
print("Concurrent reads used one retained allocation, released with its model")
