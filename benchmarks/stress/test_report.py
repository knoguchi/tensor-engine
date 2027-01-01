import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from report import qwen, read, report, traces


class Tests(unittest.TestCase):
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
