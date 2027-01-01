import os
import runpy
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from report import qwen, read, report, traces


def release_inputs(p, long_run=False):
    here = Path(__file__).parent
    archive = here.parent / "performance/cross-platform/v0.5.0"
    shutil.copy((archive if long_run else here / "baseline") / "errors.csv", p)
    if long_run:
        shutil.copy(archive / "drift.csv", p)
    rows = ["backend,case,trial,ms,host_bytes,device_bytes,steps,interval"]
    for device in ("mac-cpu", "black-cpu", "mac-metal", "black-cuda", "black-direct"):
        cpu = device.endswith("-cpu")
        count = 3 if cpu else 6
        for n in (128,) if cpu else (128, 4096):
            raw = p / f"{device}-granite-{n}.out"
            ids = " ".join(["7"] * 129)
            raw.write_text("".join(f"{i},1,2,{ids}\n" for i in range(count)))
            raw.with_suffix(".log").touch()
        if device == "black-direct":
            continue
        for n in (32, 128):
            raw = p / f"{device}-qwen-{n}.out"
            raw.write_text("2 3\n" * 17 * count)
            raw.with_suffix(".log").touch()
        (p / f"{device}-sim-long.out").touch()
        for case, schedule, trials in (
            ("wind", "4096,64" if long_run else "256,8", 3 if long_run else 10),
            ("weather", "2400,600" if long_run else "1200,600", 3),
        ):
            for trial in range(1, trials + 1):
                rows.append(
                    f"{device},{case},{trial},1,64,{0 if cpu else 64},{schedule}"
                )
    (p / "times.csv").write_text("\n".join(rows) + "\n")


class Tests(unittest.TestCase):
    def test_runner_separates_long_and_short(self):
        script = Path(__file__).resolve().with_name("run.py")
        with TemporaryDirectory() as tmp:
            previous = Path.cwd()
            try:
                os.chdir(tmp)
                for flags, env, expected in (
                    (["--long"], "0", "1"),
                    ([], "1", "1"),
                    ([], "0", None),
                ):
                    with (
                        patch.dict(os.environ, TE_LONG=env),
                        patch("sys.argv", [str(script), "sim", "cpu", *flags]),
                        patch("subprocess.run") as call,
                        patch("builtins.print"),
                    ):
                        runpy.run_path(str(script), run_name="__main__")
                        options = call.call_args.kwargs
                        self.assertEqual(options["env"].get("TE_LONG"), expected)
                        suffix = "-sim-long.out" if expected else "-sim.out"
                        self.assertTrue(options["stdout"].name.endswith(suffix))
            finally:
                os.chdir(previous)

    def test_release_long_preserves_known_failures(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            release_inputs(p, long_run=True)
            with self.assertRaisesRegex(ValueError, "48 comparisons outside tolerance"):
                report(p, p, p, long_run=True, release=True)
            self.assertEqual(len(read(p / "failed-checkpoints.csv")), 48)
            self.assertEqual(len(read(p / "predictions.csv")), 16)
            timings = read(p / "timings.csv")
            self.assertEqual(
                {
                    (r["case"], r["size"], r["samples"])
                    for r in timings
                    if r["phase"] == "trajectory"
                },
                {("wind", "4096", "3"), ("weather", "2400", "3")},
            )
            self.assertEqual(
                {
                    r["value"]
                    for r in read(p / "counters.csv")
                    if r["counter"] == "sample_interval"
                },
                {"64", "600"},
            )
            with self.assertRaisesRegex(ValueError, "mixed simulation schedule"):
                report(p, p, p, release=True)

    def test_release_coverage(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            release_inputs(p)
            (p / "black-cuda-qwen-128.log").write_text("peak_pool_bytes: Some(123)")
            report(p, p, p, release=True)
            self.assertEqual(
                [
                    r["value"]
                    for r in read(p / "counters.csv")
                    if r["counter"] == "peak_pool_bytes"
                ],
                ["123"],
            )
            self.assertEqual(read(p / "failed-checkpoints.csv"), [])
            times = (p / "times.csv").read_text()
            errors = (p / "errors.csv").read_text()
            for file, changed, reason in [
                (
                    "times.csv",
                    times.replace(",64,64,256", ",64,0,256", 1),
                    "unexpected simulation memory",
                ),
                (
                    "times.csv",
                    times.replace(",256,8", ",256,64", 1),
                    "mixed simulation",
                ),
                (
                    "times.csv",
                    times.replace("wind,1,", "wind,2,", 1),
                    "simulation runs",
                ),
                (
                    "times.csv",
                    times.replace(",steps,interval", ""),
                    "missing simulation",
                ),
                ("errors.csv", errors.rsplit("\n", 2)[0], "checkpoints"),
                ("errors.csv", errors.replace("1e-05", "0.1", 1), "checkpoints"),
            ]:
                with self.subTest(reason=reason):
                    path = p / file
                    original = path.read_text()
                    path.write_text(changed)
                    with self.assertRaisesRegex(ValueError, reason):
                        report(p, p, p, release=True)
                    path.write_text(original)
            (p / "black-cuda-qwen-128.out").unlink()
            with self.assertRaisesRegex(ValueError, "model runs"):
                report(p, p, p, release=True)

    def test_stage_only_without_trajectories(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            data = p / "mac-metal-stages.out"
            rows = ["stage,run,ns"] + [
                f"{s},{i},100"
                for s in ("wind_step", "rk1", "rk2", "rk3", "physics")
                for i in range(9)
            ]
            data.write_text("\n".join(rows))
            report(p, None, p, stages_only=True)
            self.assertEqual(len(read(p / "timings.csv")), 5)
            data.write_text("\n".join(rows[:-1]))
            with self.assertRaisesRegex(ValueError, "incomplete"):
                report(p, None, p, stages_only=True)

    def test_continuation(self):
        with self.assertRaises(ValueError):
            list(qwen(["1 2"] * 16))
        run, pp, tg, ids = next(qwen(["10 20"] + ["2 1"] * 16))
        self.assertEqual((run, pp, tg), (0, 10, 32))
        self.assertEqual(len(ids.split()), 17)

    def test_cold_and_trace_excluded(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "times.csv").write_text(
                "backend,case,trial,ms,host_bytes,device_bytes\n"
            )
            (p / "errors.csv").write_text("max_abs,atol\n0,0\n")
            (p / "mac-metal-stages-trace.out").write_text("not timings")
            (p / "mac-metal-stages-trace.log").write_text("interval,up,10,13,22\n")
            self.assertEqual(next(traces(p))[1:], ("up", 1, 3, 22))
            raw = p / "mac-cpu-qwen-32.out"
            raw.with_suffix(".log").write_text("")
            block = "2 3\n" * 17
            raw.write_text("100 3\n" * 17 + block * 2)
            report(p, p, p)
            self.assertEqual(
                [float(x["median_ns"]) for x in read(p / "timings.csv")], [32, 2]
            )
            raw.write_text(block * 2 + "2 4\n" + block[:-4])
            with self.assertRaisesRegex(ValueError, "unstable"):
                report(p, p, p)
            raw.write_text(block)
            with self.assertRaisesRegex(ValueError, "incomplete"):
                report(p, p, p)


if __name__ == "__main__":
    unittest.main()
