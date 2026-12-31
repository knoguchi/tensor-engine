"""Run just the TE Metal controls from #189, with one process per prompt."""
import csv
from pathlib import Path
import re
import subprocess
import sys

here = Path(__file__).resolve().parent
model, work = map(Path, sys.argv[1:3])
replay = '--report' in sys.argv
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
for trial in range(1, 6):
    for row in controls:
        n = row['prompt']
        if trial > 1 and n != '512':
            continue
        stem = f'metal{n}' if trial == 1 else f'extra{trial}'
        out, log = work/(stem+'.csv'), work/(stem+'.time')
        if not replay:
            with out.open('w') as stdout, log.open('w') as stderr:
                subprocess.run(['/usr/bin/time', '-l', 'target/release/examples/metal_granite',
                                'metal', model, n], check=True, stdout=stdout, stderr=stderr)
        length, pp, tg, ids, weights, inp, read, buffers, launches = out.read_text().strip().split(',')
        if length != n or ids != row['predictions']:
            raise ValueError((stem, length, ids, row['predictions']))
        peak = re.search(r'(\d+)\s+peak memory footprint', log.read_text())[1]
        writer.writerow([n, trial, pp, tg, peak, buffers, weights, inp, read, launches, ids])
