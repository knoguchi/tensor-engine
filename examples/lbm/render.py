"""Render signed curl and passive tracers from saved TE velocities."""

import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

cv2.setNumThreads(1)
BG = (6, 15, 29)
WHITE = (242, 248, 251)
MUTED = (159, 187, 208)
BLUE = (68, 193, 252)
ORANGE = (255, 144, 73)
FONT = "/usr/share/fonts/truetype/lato/Lato-"
colors = np.array(
    [
        [164, 234, 255],
        [38, 156, 241],
        [16, 68, 126],
        [10, 27, 47],
        [113, 44, 44],
        [242, 96, 40],
        [255, 219, 117],
    ]
)
palette = np.array(
    [
        np.interp(np.linspace(-1, 1, 256), [-1, -0.5, -0.13, 0, 0.13, 0.5, 1], c)
        for c in colors.T
    ]
).T.astype("uint8")


def label(image, xy, text, size, color=WHITE, bold=False):
    font = ImageFont.truetype(FONT + ("Bold" if bold else "Regular") + ".ttf", size)
    ImageDraw.Draw(image).text(xy, text, font=font, fill=color, anchor="lt")


class Panel:
    def __init__(self, name, box, factor, count):
        meta = np.load(name + ".npz")
        self.mask = meta["mask"]
        self.velocity = np.memmap(
            name + ".bin", "<f4", "r", shape=(240, 2, *self.mask.shape)
        )
        self.speed = meta["speed"]
        self.scale = float(meta["length"] / meta["speed"])
        self.dt = int(meta["interval"])
        self.factor = factor
        self.box = box
        x, y, w, h = box
        self.crop = np.s_[y : y + h, x : x + w]
        self.size = (w * factor, h * factor)
        self.rng = np.random.default_rng(737)
        self.p = self.rng.random((count, 2)) * [w, h] + [x, y]
        self.age = self.rng.integers(0, 60, count)
        self.body = (
            cv2.resize(
                self.mask[self.crop].astype("f")[::-1],
                self.size,
                interpolation=cv2.INTER_LINEAR,
            )
            > 0.5
        )

    def frame(self, i):
        u, v = self.velocity[i].copy()
        u[self.mask] = v[self.mask] = 0
        curl = (np.gradient(v, axis=1) - np.gradient(u, axis=0)) * self.scale
        x, y, w, h = self.box
        field = cv2.resize(
            curl[self.crop][::-1], self.size, interpolation=cv2.INTER_LINEAR
        )
        image = palette[
            np.clip(127.5 + field * (127.5 / (6 if self.factor == 3 else 2)), 0, 255)
            .round()
            .astype("uint8")
        ]

        def flow(p):
            px, py = p.astype("f").T
            return np.column_stack(
                [
                    cv2.remap(z, px[:, None], py[:, None], cv2.INTER_LINEAR)
                    for z in (u, v)
                ]
            )

        old = self.p.copy()
        for _ in range(4):
            self.p += flow(self.p) * (0.25 * self.dt)
        self.age += 1
        a, b = self.p.T
        replace = (a < x) | (a >= x + w) | (b < y) | (b >= y + h) | (self.age >= 60)
        leave = a >= x + w
        self.p[replace] = self.rng.random((replace.sum(), 2)) * [w, h] + [x, y]
        # Replenish the inlet for every tracer leaving the viewport downstream.
        self.p[leave, 0] = x + self.rng.random(leave.sum()) * self.dt * float(
            self.speed
        )
        self.age[replace] = 0
        # Endpoints of each streak come from the same advected particle.
        lines = np.stack([old, self.p], axis=1)
        lines = (lines - [x - 0.5, y + h - 0.5]) * [self.factor, -self.factor]
        alpha = np.zeros(image.shape[:2], np.uint8)
        for k in range(1, 5):
            opacity = np.minimum(np.minimum(self.age, 60 - self.age), 8)
            ids = (opacity > 2 * k - 2) & (opacity <= 2 * k)
            cv2.polylines(
                alpha,
                np.round(lines[ids] * 16).astype(np.int32),
                False,
                37 * k,
                1,
                cv2.LINE_AA,
                4,
            )
        image = cv2.add(image, cv2.cvtColor(alpha, cv2.COLOR_GRAY2RGB))
        image[self.body] = WHITE
        return image


def movie(wing):
    if not wing:
        from check import period

        cycles, st = period()
    name = "airfoil" if wing else "wake"
    width, height = (1536, 1180) if wing else (1536, 900)
    panels = (
        [Panel("wing" + str(a), (125, 124, 480, 102), 3, 2400) for a in [0, 10, 20]]
        if wing
        else [Panel("cylinder", (52, 37, 360, 166), 4, 4200)]
    )
    base = Image.new("RGB", (width, height), BG)
    label(base, (48, 26), "TENSOR ENGINE     /     CUDA     +     D2Q9", 19, BLUE, True)
    label(
        base,
        (48, 59),
        "Boeing 737    /    Midspan airfoil"
        if wing
        else "Cylinder    /    Kármán vortex street",
        38,
        WHITE,
        True,
    )
    label(
        base,
        (1030, 31),
        "B737B     •     Re 800     •     2D"
        if wing
        else "Re 100     •     D = 18 cells     •     2D",
        23,
        MUTED,
        True,
    )
    label(base, (1030, 73), "FREE STREAM     →", 19, WHITE, True)
    bottom = height - 50
    label(base, (48, bottom), "Clockwise", 20, BLUE, True)
    label(base, (474, bottom), "Counterclockwise", 20, ORANGE, True)
    label(
        base,
        (710, bottom),
        "Color: signed vorticity     /     White: passive tracers",
        20,
        MUTED,
    )
    base.paste(Image.fromarray(palette[None]).resize((294, 13)), (158, bottom + 4))
    positions = [124, 444, 764] if wing else [124]
    if wing:
        label(
            base,
            (48, 1091),
            "UIUC B737B    /    Independent low-speed runs at fixed angles of attack",
            19,
            MUTED,
        )
    else:
        label(
            base,
            (48, 809),
            f"Wake probe at 4D downstream    /    {cycles} cycles    /    Strouhal number {st:.3f}",
            20,
            MUTED,
        )
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        "20",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-threads",
        "5",
        "-crf",
        "17",
        "-preset",
        "fast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        name + ".mp4",
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for i in range(240):
            image = base.copy()
            for j, (panel, y) in enumerate(zip(panels, positions)):
                image.paste(Image.fromarray(panel.frame(i)), (48, y))
                if wing:
                    ImageDraw.Draw(image).rounded_rectangle(
                        (65, y + 14, 161, y + 61), radius=8, fill=BG
                    )
                    label(image, (79, y + 24), f"{j * 10}°", 29, WHITE, True)
            step = (32000 if wing else 28000) - (239 - i) * panel.dt
            label(image, (1275, bottom), f"STEP  {step:05d}", 20, WHITE, True)
            if i == 150:
                image.save(name + ".png")
            proc.stdin.write(image.tobytes())
    if proc.returncode:
        raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    movie(sys.argv[1] == "wing")
