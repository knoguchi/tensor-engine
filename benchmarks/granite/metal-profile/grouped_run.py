"""Run just the TE Metal controls from #189, with one process per prompt."""
import argparse
import csv
from pathlib import Path
import re
import subprocess
import sys
import time

here = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("model", type=Path)
parser.add_argument("work", type=Path)
parser.add_argument("--report", action="store_true")
parser.add_argument("--trials", type=int, help="fresh processes per length (default reproduces grouped sweep)")
parser.add_argument("--rested-long", action="store_true",
                    help="only 2048 and 4096 tokens, pause 15 seconds before each process")
args = parser.parse_args()
if args.rested_long and not args.trials:
    parser.error("--rested-long requires --trials")
if args.trials is not None and args.trials < 1:
    parser.error("trials must be positive")
model, work, replay = args.model, args.work, args.report
if not replay:
    work.mkdir(parents=True)
    subprocess.run(['cargo', 'build', '--release', '--locked', '-p', 'tensor-engine-llm',
                    '--features', 'metal', '--example', 'metal_granite'], check=True)
with (here.parent/'metal-189.csv').open() as f:
    controls = [row for row in csv.DictReader(f) if row['backend'] == 'metal']
writer = csv.writer(sys.stdout, lineterminator='\n')
writer.writerow(['prompt','trial','prefill_tok_s','decode_tok_s','peak_footprint_bytes',
                 'metal_buffer_bytes','weight_bytes','input_bytes','output_bytes','dispatches',
                 'predictions'])
for trial in range(1, (args.trials or 5) + 1):
    for row in controls:
        n = row['prompt']
        if args.rested_long and int(n) < 2048:
            continue
        if not args.trials and trial > 1 and n != '512':
            continue
        stem = f'metal{n}' if trial == 1 else f'extra{trial}'
        if args.trials:
            stem = f'metal{n}-{trial}'
        out, log = work/(stem+'.csv'), work/(stem+'.time')
        if not replay:
            if args.rested_long:
                time.sleep(15)
            with out.open('w') as stdout, log.open('w') as stderr:
                subprocess.run(['/usr/bin/time', '-l', 'target/release/examples/metal_granite',
                                'metal', model, n], check=True, stdout=stdout, stderr=stderr)
        length, pp, tg, ids, weights, inp, read, buffers, launches = out.read_text().strip().split(',')
        if length != n or ids != row['predictions']:
            raise ValueError((stem, length, ids, row['predictions']))
        peak = re.search(r'(\d+)\s+peak memory footprint', log.read_text())[1]
        writer.writerow([n, trial, pp, tg, peak, buffers, weights, inp, read, launches, ids])
