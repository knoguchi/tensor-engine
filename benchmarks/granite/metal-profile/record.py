"""Capture Metal pass timestamps, preserving the #189 token stream."""
import csv
import gzip
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys

here = Path(__file__).resolve().parent
te_only = "--te-only" in sys.argv
if te_only:
    sys.argv.remove("--te-only")
work, model, archive = map(Path, sys.argv[1:])
with model.open('rb') as f:
    if hashlib.file_digest(f, 'sha256').hexdigest() != '087517eafc83e81a7b5ae440be1145fe96ffcd954c93b85d703c80f4f3399de8':
        sys.exit("Expected the #189 Granite GGUF")
archive.mkdir(parents=True, exist_ok=True)
with (here.parent / 'metal-189.csv').open() as f:
    controls = list(csv.DictReader(f))
for row in controls:
    mode, n = row['backend'], int(row['prompt'])
    if mode == 'cpu' or (te_only and mode != 'metal'):
        continue
    name = f'{mode}-{n}'
    dest = archive / (name + '.csv.gz')
    if dest.exists():
        continue
    if mode == 'metal':
        args = [work / 'te/target/release/examples/metal_granite', 'metal', work / 'model', str(n)]
    else:
        args = [work / 'llama', model, mode, '1', str(n),
                *(str(100 + i * 17 % 4000) for i in range(n+16))]
    trace = work / (name + '.csv')
    env = dict(os.environ, PROFILE_BACKENDS=str((work/'plugins').resolve()), METAL_TRACE_CSV=str(trace))
    run = subprocess.run(args, text=True, env=env, capture_output=True)
    (work / (name + '.log')).write_text(run.stderr)
    run.check_returncode()
    if mode == 'metal':
        ids = run.stdout.split(',')[3]
    else:
        flash = 'enabled' if mode.endswith('flash') else 'disabled'
        if not all(key in run.stderr for key in ('offloaded 25/25 layers to GPU', 'K (f32)', 'V (f32)',
                'plugins/libggml-metal.so')) or not re.search(rf'flash_attn\s*=\s*{flash}', run.stderr):
            raise ValueError(name)
        ids = ' '.join(line.split()[1] for line in run.stdout.splitlines())
    if ids != row['predictions']:
        raise ValueError((name, ids, row['predictions']))
    raw = trace.read_bytes()
    if not raw.startswith(b'step,pass,op,node,kernels,'):
        raise ValueError(name)
    dest.write_bytes(gzip.compress(raw, mtime=0))
    print(name, ids, flush=True)
