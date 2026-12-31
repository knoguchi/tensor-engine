"""Cross-check the SQL fit and every forecast score, then validate both APNGs."""
import csv
from pathlib import Path
from struct import unpack_from
from zlib import crc32

import numpy as np


def check_animation(name, width, count):
    data = Path(name).read_bytes()
    assert data.startswith(b"\x89PNG\r\n\x1a\n")
    pos, frames, seq = 8, 0, 0
    while pos < len(data):
        size, kind = unpack_from(">I4s", data, pos)
        chunk = data[pos+8:pos+8+size]
        assert crc32(kind+chunk) == unpack_from(">I", data, pos+8+size)[0]
        if kind == b"IHDR":
            assert unpack_from(">II", chunk) == (width, 510)
        if kind == b"acTL":
            assert unpack_from(">I", chunk)[0] == count
        if kind in (b"fcTL", b"fdAT"):
            assert unpack_from(">I", chunk)[0] == seq
            seq += 1
        if kind == b"fcTL":
            frames += 1
            assert unpack_from(">IIII", chunk, 4) == (width, 510, 0, 0)
        pos += size+12
    assert frames == count and kind == b"IEND" and pos == len(data)


def shift(t, x=0, y=0):
    return rain[t, 96-y:416-y, 96-x:544-x]


rows = np.fromfile("rain.bin", dtype=[("t","<u4"),("map","<f4",(512,640))])
np.testing.assert_array_equal(rows["t"], np.arange(61))
rain = rows["map"]
scores = np.loadtxt("scores.tsv")
assert scores.shape == (32,3)
dx, dy, cost = scores[0]
old = np.sqrt(rain[:30:10].astype(float))
new = np.sqrt(rain[10:31:10, 100:416:8, 100:544:8].astype(float))


def loss(x,y):
    return np.square(old[:, 100-y:416-y:8, 100-x:544-x:8] - new).sum()


optimum = min((loss(x,y), x*x+y*y, y, x) for y in range(-32,33,2) for x in range(-32,33,2))
assert (dy,dx) == optimum[2:]
np.testing.assert_allclose(cost, optimum[0], rtol=1e-5)
for h,(minutes,mae,baseline) in enumerate(scores[1:]):
    assert minutes == 2*h
    actual = shift(30+h)
    prediction = shift(30,round(dx*h/10),round(dy*h/10))
    errors = [np.abs(a-actual).mean(dtype=np.float64) for a in [prediction,shift(30)]]
    np.testing.assert_allclose([mae,baseline],errors,rtol=1e-6)
check_animation("history.png",544,61)
check_animation("compare.png",1040,31)
print("Verified 1089 shifts, 31 lead times and both animations.")

# CSI: fraction of the union of forecast and observed rain cells in common.
with open("overlap.csv","w") as stream:
    writer=csv.writer(stream,lineterminator="\n")
    writer.writerow(["minutes","threshold_mm_h","method","predicted","observed","hits","CSI"])
    for h in range(31):
        target=shift(30+h)
        prediction=shift(30,round(dx*h/10),round(dy*h/10))
        for threshold in [1,5,10,20,30]:
            for method,field in [("motion",prediction),("persistence",shift(30))]:
                x,y=field>=threshold,target>=threshold
                hits=(x&y).sum()
                union=(x|y).sum()
                writer.writerow([2*h,threshold,method,x.sum(),y.sum(),hits,hits/union if union else ""])
