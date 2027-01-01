"""Count the Qwen4 kernels inside and outside CUDA graph submissions."""

import csv
import sqlite3
import sys
from pathlib import Path


def main(dest):
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(["prompt", "mode", "kernel", "launches", "in_graph"])
    for n in [32, 128]:
        for mode in ["off", "on"]:
            path = dest / f"{mode}-{n}.sqlite"
            with sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True) as db:
                for kernel, count, nodes in db.execute("""
                    SELECT s.value, count(*), sum(coalesce(k.graphNodeId,0)!=0)
                    FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName=s.id
                    GROUP BY s.value ORDER BY s.value
                """):
                    w.writerow([n, mode, kernel, count, nodes])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
