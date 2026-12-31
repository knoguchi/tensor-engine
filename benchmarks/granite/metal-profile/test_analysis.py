"""CPU-only checks for replay and overlapping Metal compute passes."""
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

    def test_grouped_replay(self):
        output = StringIO(newline="")
        with redirect_stdout(output):
            analyze(HERE / 'grouped', te_only=True)
        self.assertEqual(output.getvalue().encode(), (HERE / 'grouped.csv').read_bytes())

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
