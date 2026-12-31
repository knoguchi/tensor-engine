"""CPU-only checks for replay and overlapping Metal compute passes."""
import csv
from contextlib import redirect_stdout
from io import StringIO
import unittest

from analyze import HERE, analyze, step


class Profiles(unittest.TestCase):
    def test_replay(self):
        output = StringIO(newline="")
        with redirect_stdout(output):
            analyze(HERE / 'm4-pro')
        self.assertEqual(output.getvalue().encode(), (HERE / 'summary.csv').read_bytes())

    def test_te_replay(self):
        for name in ('grouped', 'flash'):
            with self.subTest(name=name):
                output = StringIO(newline="")
                with redirect_stdout(output):
                    analyze(HERE / name, te_only=True)
                self.assertEqual(output.getvalue().encode(), (HERE / f'{name}.csv').read_bytes())

    def test_flash_predictions(self):
        with (HERE.parent / 'metal-189.csv').open() as source:
            cpu = {int(r['prompt']): r['predictions'] for r in csv.DictReader(source)
                   if r['backend'] == 'cpu'}
        for file, lengths in [('flash-times.csv', sorted(cpu)), ('flash-rested.csv', [2048, 4096])]:
            with (HERE / file).open() as source:
                rows = list(csv.DictReader(source))
            self.assertEqual([(int(r['trial']), int(r['prompt'])) for r in rows],
                             [(t, n) for t in range(1, 4) for n in lengths])
            for row in rows:
                self.assertEqual(row['predictions'], cpu[int(row['prompt'])])

    def test_overlap(self):
        def sample(op, a, b):
            return dict(op=op, node=op, start_tick=a, end_tick=b, ns_per_tick=1, step_ns=10000000)

        result = step([sample('dense', 1000000, 5000000),
                       sample('down', 3000000, 6000000)])
        self.assertEqual(result['gpu'], 5)
        self.assertEqual(result['dense'], 3)
        self.assertEqual(result['down'], 2)
        self.assertEqual(result['outside'], 5)

    def test_invalid_timestamp(self):
        with self.assertRaises(ValueError):
            step([dict(op='glu', node='glu', start_tick=2, end_tick=1,
                       ns_per_tick=1, step_ns=1000)])


if __name__ == '__main__':
    unittest.main()
