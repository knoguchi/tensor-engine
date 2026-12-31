"""Fault injection against the runner's own report."""
import sys
import unittest
from pathlib import Path

from cross_arch import compare


class Comparison(unittest.TestCase):
    def test_faults(self):
        rows = Path(sys.argv[1]).read_text().splitlines()
        for col in (2, 3, 4, 5):
            with self.subTest(column=col), self.assertRaises(ValueError):
                compare(rows, self.edit(rows, 0, col, "changed"))
        with self.assertRaises(ValueError):
            compare(rows, rows[:-1])
        for op, marker, replacement in [
            ("add", "7f7f8080", "00"),  # signed saturation
            ("abs", "0000c07f", "0000807f"),  # NaN to infinity
            ("abs", "0000807f", "000080ff"),  # infinity sign
            ("scalar", "0000803e", "0000803f"),  # 0.25 to 1
        ]:
            with self.subTest(op=op, marker=marker):
                i = next(i for i, line in enumerate(rows) if line.startswith(op+"\t")
                         and marker in line.split("\t")[-1])
                raw = rows[i].split("\t")[-1].replace(marker, replacement.ljust(len(marker), "0"), 1)
                bad = self.edit(rows, i, -1, raw)
                with self.assertRaises(ValueError):
                    compare(rows, bad)
                if op == "add":
                    with self.assertRaises(ValueError):
                        compare(bad, bad)

    @staticmethod
    def edit(rows, index, col, value):
        changed = rows.copy()
        fields = changed[index].split("\t")
        fields[col] = value
        changed[index] = "\t".join(fields)
        return changed


if __name__ == "__main__":
    unittest.main(argv=sys.argv[:1])
