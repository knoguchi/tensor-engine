"""Download only analysis messages for the Arkansas hindcast."""

import itertools
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import eccodes as ec

URL = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.20250501/conus/hrrr.t01z.wrfprsf00.grib2"
LEVELS = list(range(1000, 249, -50))
VAR = ["HGT", "TMP", "SPFH", "UGRD", "VGRD", "VVEL", "CLMR", "RWMR"]


def fetch(key):
    name, level = key
    p = Path("analysis") / f"{name}{level}.grb"
    first, last = offsets[key]
    if not p.exists():
        subprocess.run(
            [
                "curl",
                "--retry",
                "3",
                "-fsSL",
                "-r",
                f"{first}-{last}",
                URL,
                "-o",
                str(p) + ".tmp",
            ],
            check=True,
        )
        tmp = Path(str(p) + ".tmp")
        if tmp.stat().st_size != last - first + 1:
            raise ValueError(key)
        tmp.replace(p)
    return p


if __name__ == "__main__":
    Path("analysis").mkdir(exist_ok=True)
    idx = Path("analysis.idx")
    if not idx.exists():
        idx.write_bytes(subprocess.check_output(["curl", "-fsSL", URL + ".idx"]))
    rows = [r.split(":") for r in idx.read_text().splitlines()]
    offsets = {
        (r[3], float(r[4].split()[0])): (int(r[1]), int(n[1]) - 1)
        for r, n in itertools.pairwise(rows)
        if r[4] in {f"{h} mb" for h in LEVELS}
        and r[5] == "anl"
        and r[2] == "d=2025050101"
    }
    keys = [(name, h) for h in LEVELS for name in VAR]
    with ThreadPoolExecutor(6) as pool:
        for p in pool.map(fetch, keys):
            with open(p, "rb") as f:
                g = ec.codes_grib_new_from_file(f)
                print(
                    p,
                    *[
                        ec.codes_get(g, k)
                        for k in (
                            "shortName",
                            "level",
                            "dataDate",
                            "dataTime",
                            "step",
                            "units",
                        )
                    ],
                    flush=True,
                )
                if p.name == "HGT1000.grb":
                    print(
                        {
                            k: ec.codes_get(g, k)
                            for k in [
                                "Nx",
                                "Ny",
                                "LoVInDegrees",
                                "Latin1InDegrees",
                                "Latin2InDegrees",
                                "LaDInDegrees",
                                "DxInMetres",
                                "DyInMetres",
                                "latitudeOfFirstGridPointInDegrees",
                                "longitudeOfFirstGridPointInDegrees",
                                "scanningMode",
                                "uvRelativeToGrid",
                                "radius",
                            ]
                        },
                        flush=True,
                    )
                ec.codes_release(g)
