"""Compare two complete TE_TRANSFORM_DIR snapshots of the same revision."""
import math
import struct
import sys
from pathlib import Path


def compare(left, right):
    files = {p.name for p in left.glob("*.bin")}
    other = {p.name for p in right.glob("*.bin")}
    # 20 shapes, three CPU splits, two GPU modes, three budgets
    # with two placements, 15 packed runs and 8 split fusion runs.
    expected = 20 * (3 + 2 + 3 * 2) + 15 + 8
    if files != other or len(files) != expected:
        raise ValueError(f"incomplete or different runs {len(files)}, {len(other)}, {files ^ other}")
    stats = {}
    for name in sorted(files):
        fields = dict(part.split("=") for part in name[:-4].split() if "=" in part)
        rows = int(fields["rows"])
        height, width = map(int, fields["shape"].split("x"))
        mode = name.split()[3]
        if fields.get("fusion") == "true":
            mode = "gpu-fused"
        count, elements, absolute, relative = stats.get(mode, (0, 0, 0., 0.))
        size = rows * height * (3 * width + 1)
        fmt = f"<{size}f"
        a, b = (struct.unpack(fmt, (folder / name).read_bytes()) for folder in (left, right))
        for i, (x, y) in enumerate(zip(a, b)):
            # Only the second output is a reduction. Require exact order
            # and values for the other three, including the repeated output.
            reduction = rows * height * width <= i < rows * height * (width + 1)
            scale = max(abs(x), abs(y))
            delta = abs(x-y)
            limit = 1e-5 * (1 + scale) if reduction else 0.
            if not (math.isfinite(x) and math.isfinite(y) and delta <= limit):
                raise ValueError(f"{name} element {i} differs {x} vs {y}")
            absolute = max(absolute, delta)
            if scale:
                relative = max(relative, delta / scale)
        stats[mode] = (count + 1, elements + size, absolute, relative)
    print("mode cases elements max_absolute max_relative")
    for mode, values in sorted(stats.items()):
        print(mode, *values)


if __name__ == "__main__":
    compare(Path(sys.argv[1]), Path(sys.argv[2]))
