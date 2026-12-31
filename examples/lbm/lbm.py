"""Single relaxation time D2Q9. Positive y points up, x points downstream."""

import ctypes as ct
from pathlib import Path

import numpy as np

C = np.array(
    [(0, 0), (1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1)]
)
W = np.array([4 / 9] + [1 / 9] * 4 + [1 / 36] * 4)
OPP = [0, 3, 4, 1, 2, 7, 8, 5, 6]


def equilibrium(u, v):
    return np.asarray(
        [
            w
            * (
                1
                + 3 * (x * u + y * v)
                + 4.5 * (x * u + y * v) ** 2
                - 1.5 * (u * u + v * v)
            )
            for (x, y), w in zip(C, W)
        ],
        dtype="f",
    )


def setup(solid, speed):
    h, w = solid.shape
    y, x = np.indices((h, w))
    idx = np.arange(h * w, dtype=np.uint32).reshape(h, w)
    links = []
    for i, (cx, cy) in enumerate(C):
        source = np.roll(idx, (cy, cx), (0, 1))
        link = np.where(
            solid.ravel()[source], OPP[i] * idx.size + idx, i * idx.size + source
        )
        link[solid] = i * idx.size + idx[solid]
        link[:, 0] = 9 * idx.size + i
        link[:, -1] = link[:, -2]
        links.append(link)
    # A weak, localized transverse pulse breaks exact reflection symmetry.
    v = (
        0.01
        * speed
        * np.exp(-((x - w * 0.18) ** 2 + (y - h * 0.5) ** 2) / (h * 0.05) ** 2)
    )
    return (
        np.asarray(links, dtype=np.uint32),
        equilibrium(speed, 0.0),
        equilibrium(speed, v),
    )


def graph(n, omega, shared=True, *, steps=None, interval=1):
    decl = "shared" if shared else "per_row"
    bind = ["(s (gather (concat f inlet 0) links 0))"]

    def add(*xs):
        val = xs[0]
        for x in xs[1:]:
            val = f"(add {val} {x})"
        return val

    for i in range(9):
        bind.append(f"(p{i} (slice s 0 {i * n} {n}))")
    bind.append("(rho " + add(*(f"p{i}" for i in range(9))) + ")")
    for d, k in enumerate("uv"):
        terms = [
            f"p{i}" if c == 1 else f"(mul p{i} -1.0)"
            for i, c in enumerate(C[:, d])
            if c
        ]
        bind.append(f"({k} (mul {add(*terms)} (reciprocal rho)))")
    bind.append("(base (add (mul (add (mul u u) (mul v v)) -1.5) 1.0))")
    out = "h0"
    for i, ((x, y), weight) in enumerate(zip(C, W)):
        eq = "base"
        if i:
            bind.append(f"(d{i} (add (mul u {float(x)}) (mul v {float(y)})))")
            eq = f"(add base (mul d{i} (add (mul d{i} 4.5) 3.0)))"
        bind.append(
            f"(h{i} (add (mul p{i} {1 - omega}) (mul (mul rho {weight * omega}) {eq})))"
        )
        if i:
            out = f"(concat {out} h{i} 0)"
    inputs = f"({decl} links UInt32) ({decl} inlet Float32)"
    bindings = "\n".join(bind)
    if steps is None:
        return (
            f"(graph {inputs} (per_row f Float32) (let* ({bindings}) (output {out})))"
        )

    # A row of history per tick, so ClickHouse can index the time axis.
    if not 1 <= interval <= 0xFFFFFFFF:
        raise ValueError("interval must fit a positive UInt32")
    last = " last" if steps % interval else ""
    sampling = f"(every {interval}{last}) " if interval > 1 else ""
    return f"""(graph {inputs} (per_row initial Float32)
(loop {steps} ((f initial))
(let* ({bindings}
(updated {out}))
(next updated)
(collect {sampling}(reshape updated 1 {9 * n})))))"""


def solve(solid, speed, re, length, steps, interval, observe, gpu=True):
    if solid.dtype != np.bool_ or solid.ndim != 2 or not 0 < solid.size < 2**32 // 9:
        raise ValueError("expected a nonempty 2D boolean mask with UInt32 links")
    if not (
        0 < steps < 2**31 - 1
        and 0 < interval < 2**31
        and speed > 0
        and re > 0
        and length > 0
    ):
        raise ValueError("invalid integration parameters")
    links, inlet, start = setup(solid, speed)
    omega = 1 / (0.5 + 3 * speed * length / re)
    source = graph(solid.size, omega)
    sample = np.empty_like(start)
    lib = ct.CDLL(str(Path("resident.so").resolve()))
    error = ct.create_string_buffer(256)
    failures = []

    @ct.CFUNCTYPE(ct.c_int, ct.c_int)
    def callback(step):
        try:
            if not np.isfinite(sample).all():
                raise ValueError(f"nonfinite at {step}")
            observe(step, sample)
            return 0
        except BaseException as exc:  # noqa: BLE001 - rethrow after returning through C
            failures.append(exc)
            return 1

    rc = lib.solve(
        source.encode(),
        gpu,
        ct.c_uint64(start.size),
        *(ct.c_void_p(a.ctypes.data) for a in (links, inlet, start, sample)),
        steps,
        interval,
        callback,
        error,
    )
    if failures:
        raise failures[0]
    if rc:
        raise RuntimeError(error.value)


def velocity(f):
    rho = f.sum(axis=0)
    return (f[1] + f[5] + f[8] - f[3] - f[6] - f[7]) / rho, (
        f[2] + f[5] + f[6] - f[4] - f[7] - f[8]
    ) / rho
