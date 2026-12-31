"""Create a private, fully written 32 GiB Linux benchmark file."""
import os
import struct
import sys

block = struct.pack("=8f", *range(1, 9)) * 32768
with open(sys.argv[1], "xb") as f:
    for i in range(32768):
        f.write(block)
        if i % 512 == 511:
            f.flush()
            os.fdatasync(f.fileno())
            os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
