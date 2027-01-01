"""Measure peak CUDA process memory in an isolated trial on black."""

import ctypes as ct
import subprocess
import time
from tempfile import TemporaryFile


class Process(ct.Structure):
    # nvmlProcessInfo_v2_t
    _fields_ = [
        ("pid", ct.c_uint),
        ("used", ct.c_ulonglong),
        ("gpu_instance", ct.c_uint),
        ("compute_instance", ct.c_uint),
    ]


def memory_trial(command, env):
    """Sample VRAM owned by the specific CUDA process in a separate trial."""
    nvml = ct.CDLL("libnvidia-ml.so.1")
    device = ct.c_void_p()
    if nvml.nvmlInit_v2():
        raise RuntimeError("NVML unavailable")
    peak = samples = 0
    try:
        if nvml.nvmlDeviceGetHandleByIndex_v2(0, ct.byref(device)):
            raise RuntimeError("expected black's NVIDIA GPU at index 0")
        # Keep polling independent of output size, even for long decode runs.
        with (
            TemporaryFile(mode="w+") as stdout,
            TemporaryFile(mode="w+") as stderr,
            subprocess.Popen(command, env=env, stdout=stdout, stderr=stderr) as child,
        ):
            while child.poll() is None:
                processes = (Process * 64)()
                count = ct.c_uint(len(processes))
                if nvml.nvmlDeviceGetComputeRunningProcesses_v3(
                    device, ct.byref(count), processes
                ):
                    raise RuntimeError("failed to query NVML processes")
                for p in processes[: count.value]:
                    if p.pid == child.pid and p.used != 2**64 - 1:
                        peak = max(peak, p.used)
                        samples += 1
                time.sleep(0.001)
            stdout.seek(0)
            stderr.seek(0)
            out, err = stdout.read(), stderr.read()
            if child.returncode:
                raise RuntimeError(err)
            if not peak:
                raise RuntimeError("NVML did not observe the CUDA process")
    finally:
        nvml.nvmlShutdown()
    return out, err, peak, samples
