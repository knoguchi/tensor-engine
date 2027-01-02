"""Exercise the C cancellation API against the CUDA benchmark model."""

import ctypes as ct
import threading
import time

lib = ct.CDLL("./client.so")
lib.start.argtypes = [ct.c_char_p]
lib.te_query_create.restype = ct.c_void_p
lib.te_query_cancel.argtypes = [ct.c_void_p]
lib.te_query_release.argtypes = [ct.c_void_p]
lib.cancel_request.argtypes = [ct.POINTER(ct.c_float), ct.c_void_p]
lib.request.argtypes = [ct.POINTER(ct.c_float)]
lib.finish.restype = None

expr = "x"
for _ in range(96):
    expr = f"(matmul {expr} w)"
graph = f"(graph (per_row x Float32) (shared w Float32 (512 512)) (output {expr}))"
assert lib.start(graph.encode()) == 0
output = (ct.c_float * (1024 * 512))()
try:
    assert lib.request(output) == 523776
    query = lib.te_query_create()
    try:
        lib.te_query_cancel(query)
        assert lib.cancel_request(output, query) == 14
        assert lib.cancel_request(output, query) == 8
    finally:
        lib.te_query_release(query)
    for delay in (0.0005, 0.001, 0.0015):
        query = lib.te_query_create()
        result = []
        thread = threading.Thread(
            target=lambda result=result, query=query: result.append(
                lib.cancel_request(output, query)
            )
        )
        thread.start()
        time.sleep(delay)
        lib.te_query_cancel(query)
        thread.join()
        lib.te_query_release(query)
        assert result == [14], result
        assert lib.request(output) == 523776
finally:
    lib.finish()
print("Pre-cancel, handle reuse, concurrent cancellation and valid retries passed")
