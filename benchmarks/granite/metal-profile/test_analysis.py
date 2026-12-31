"""CPU-only checks for replay and overlapping Metal compute passes."""
import csv
import gzip
from collections import Counter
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
        for name in ('grouped', 'flash', 'expert', 'dense'):
            with self.subTest(name=name):
                output = StringIO(newline="")
                with redirect_stdout(output):
                    analyze(HERE / name, te_only=True)
                self.assertEqual(output.getvalue().encode(), (HERE / f'{name}.csv').read_bytes())

    def test_expert_dispatches(self):
        for prompt in (32, 128, 512, 1024, 2048, 4096):
            with gzip.open(HERE / 'expert' / f'metal-{prompt}.csv.gz', 'rt') as source:
                ops = Counter((r['step'], r['op'], r['node']) for r in csv.DictReader(source))
            self.assertEqual(ops['0', 'expert_glu', 'gate_up'], 23)
            self.assertEqual(ops['0', 'tiled_mm', 'down'], 23)
            self.assertEqual(ops['0', 'product', 'gate_up'], 2)
            self.assertEqual(ops['0', 'glu', 'glu'], 1)
            self.assertEqual(ops['0', 'product', 'down'], 1)
            self.assertEqual(sum(v for (_, op, _), v in ops.items() if op == 'expert_glu'), 23)

    def test_dense_dispatches(self):
        for prompt in (32, 128, 512, 1024, 2048, 4096):
            with gzip.open(HERE / 'dense' / f'metal-{prompt}.csv.gz', 'rt') as source:
                ops = Counter((r['step'], r['op']) for r in csv.DictReader(source))
            for op in ('dense_qkv', 'dense_residual'):
                self.assertEqual(ops['0', op], 24)
                self.assertEqual(ops['1', op], 0)
            self.assertEqual(ops['0', 'rotate_store'], 0)
            self.assertEqual(ops['1', 'rotate_store'], 24)

    def test_predictions(self):
        with (HERE.parent / 'metal-189.csv').open() as source:
            cpu = {int(r['prompt']): r['predictions'] for r in csv.DictReader(source)
                   if r['backend'] == 'cpu'}
        for name in ('flash', 'expert', 'dense'):
            for kind, lengths in [('times', sorted(cpu)), ('rested', [2048, 4096])]:
                with (HERE / f'{name}-{kind}.csv').open() as source:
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
