"""Acquire and crop the fixed, historical MRMS case. No model fitting here."""
from concurrent.futures import ThreadPoolExecutor
import gzip
from pathlib import Path
import time
from urllib.request import urlopen

import eccodes as ec
import numpy as np

ROOT = Path("raw")
ROOT.mkdir(exist_ok=True)
DATE = "20250501"
BASE = f"https://noaa-mrms-pds.s3.amazonaws.com/CONUS/PrecipRate_00.00/{DATE}"


def fetch(t):
    stamp = f"{t // 30:02}{2 * (t % 30):02}00"
    path = ROOT / f"{stamp}.gz"
    if not path.exists():
        for retry in range(4):
            try:
                with urlopen(f"{BASE}/MRMS_PrecipRate_00.00_{DATE}-{stamp}.grib2.gz", timeout=30) as f:
                    blob = f.read()
                gzip.decompress(blob)
                path.write_bytes(blob)
                break
            except OSError:
                if retry == 3:
                    raise
                time.sleep(2 ** retry)
    return path


def crop(path):
    g = ec.codes_new_from_message(gzip.decompress(path.read_bytes()))
    try:
        for key, value in dict(Ni=7000, Nj=3500, scanningMode=0, dataDate=int(DATE),
                               dataTime=int(path.stem[:4]), latitudeOfFirstGridPointInDegrees=54.995,
                               longitudeOfFirstGridPointInDegrees=230.005,
                               iDirectionIncrementInDegrees=0.01, jDirectionIncrementInDegrees=0.01).items():
            if ec.codes_get(g, key) != value:
                raise ValueError(f"{path}: unexpected {key}")
        # Keep a 96-cell halo around the 448 x 320 evaluation region.
        a = ec.codes_get_values(g).reshape(3500, 7000)[1844:2356, 3344:3984]
        if not np.all(np.isfinite(a) & (a >= 0) & (a != ec.codes_get(g, "missingValue"))):
            raise ValueError(f"{path}: missing data inside crop")
        return a.astype("<f4")
    finally:
        ec.codes_release(g)


with ThreadPoolExecutor(5) as pool, open("rain.tmp", "wb") as output:
    for t, path in enumerate(pool.map(fetch, range(61))):
        output.write(t.to_bytes(4, "little"))
        crop(path).tofile(output)
Path("rain.tmp").replace("rain.bin")
