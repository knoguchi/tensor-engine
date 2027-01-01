import csv
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import metal_sweep as sweep


class MetalSweepTest(unittest.TestCase):
    def test_saved_controls_and_cpu_reference(self):
        calls = []

        def sample(work, mode, n):
            calls.append((mode, n))
            ids = [1] * 17
            if mode == "metal-native":
                ids[-1] = 2
            return 100, 10, 123, " ".join(map(str, ids)), "0"

        out = io.StringIO()
        with patch.object(sweep, "result", sample), redirect_stdout(out):
            sweep.report(None)
        rows = list(csv.DictReader(io.StringIO(out.getvalue())))
        self.assertEqual(len(rows), 24)
        self.assertEqual(len(calls), 16)
        self.assertEqual(sum(r["source"] == "188" for r in rows), 8)
        self.assertFalse(any(n <= 1024 and m in ("cpu", "metal") for m, n in calls))
        self.assertEqual([r["matches_cpu"] for r in rows[-4:]], ["17", "17", "16", "17"])

    def test_llama_timing_and_wrong_flash_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "metal-native32.csv").write_text("32000000 7\n" + "10000000 8\n" * 16)
            log = path / "metal-native32.time"
            log.write_text("offloaded 25/25 layers to GPU\nflash_attn = disabled\n"
                           "MTL0 (Apple M4 Pro)\nn_batch = 32\nn_ubatch = 32\n"
                           "MTL0_Mapped model buffer size = 11.00 MiB\n"
                           "MTL0 KV buffer size = 1.00 MiB\nMTL0 compute buffer size = 2.50 MiB\n"
                           "K (f32) V (f32)\n123 peak memory footprint\n")
            pp, tg, peak, ids, mib = sweep.result(path, "metal-native", 32)
            self.assertEqual((pp, tg, peak), ("1000.000", "100.000", 123))
            self.assertEqual(mib, "14.50")
            self.assertEqual(ids.split(), ["7"] + ["8"] * 16)
            log.write_text(log.read_text().replace("disabled", "enabled"))
            with self.assertRaises(ValueError):
                sweep.result(path, "metal-native", 32)
