"""Replay timestamp archives. Times are milliseconds per prefill or per decode."""
from collections import Counter, defaultdict
import csv
import gzip
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
GROUPS = ('gate_up', 'down', 'dense', 'attention', 'kv_copy', 'rope_store',
          'route', 'glu', 'norm', 'residual', 'output', 'other')


def group(op, node):
    if op.islower():
        return dict(merge_attention='attention', flash_prefill='attention', attend='attention', rotate_store='rope_store', rms='norm',
                    greedy='output', embed='other').get(node, node)
    if op == 'MUL_MAT_ID':
        return 'down' if node.startswith('ffn_moe_down') else 'gate_up'
    if op == 'CPY' and node.startswith('cache_'):
        return 'kv_copy'
    if op in ('SET_ROWS', 'ROPE'):
        return 'rope_store'
    if node.startswith('kq') or op == 'FLASH_ATTN_EXT':
        return 'attention'
    if node.startswith(('ffn_moe_logits', 'ffn_moe_probs')):
        return 'route'
    if op == 'MUL_MAT':
        return 'output' if node.startswith('node_') else 'dense'
    if node == 'result_output':
        return 'output'
    if op == 'SCALE' and node != 'embd':
        return 'residual'
    return {'ADD':'residual', 'MUL':'residual', 'RMS_NORM':'norm', 'GLU':'glu',
            'GET_ROWS':'other', 'SCALE':'other', 'DUP':'other'}[op]


def step(rows):
    # Share overlapping time equally among active passes. Each interval
    # contributes once, even when Q, K and V or gate and up run in parallel.
    events = []
    scale = float(rows[0]['ns_per_tick']) / 1e6
    wall = int(rows[0]['step_ns']) / 1e6
    for r in rows:
        a, b = int(r['start_tick']), int(r['end_tick'])
        if not a and not b and not r['kernels'] and r['op'] in ('DUP', 'SET_ROWS'):
            continue
        if not 0 < a < b:
            raise ValueError(r)
        key = group(r['op'], r['node'])
        events.extend([(a, 1, key), (b, -1, key)])
    active, result = Counter(), Counter()
    prev = 0
    for tick, change, key in sorted(events):
        if active:
            share = (tick-prev)*scale / active.total()
            for name, count in active.items():
                result[name] += count * share
        active[key] += change
        if not active[key]:
            del active[key]
        prev = tick
    gpu = result.total()
    if not 0 < gpu <= wall or result.keys() - set(GROUPS) - {'expert_tiles'}:
        raise ValueError((gpu, wall, result))
    result.update(wall=wall, gpu=gpu, outside=wall-gpu, passes=len(events)//2)
    return result


def analyze(folder, te_only=False):
    writer = csv.writer(sys.stdout, lineterminator='\n')
    keys = ('wall','gpu','outside','passes',*GROUPS)
    if te_only:
        keys += ('expert_tiles',)
    writer.writerow(['mode','prompt','phase','baseline',*keys])
    with (HERE.parent/'metal-189.csv').open() as f:
        controls = list(csv.DictReader(f))
    for row in controls:
        mode, n = row['backend'], int(row['prompt'])
        if mode == 'cpu' or (te_only and mode != 'metal'):
            continue
        steps = defaultdict(list)
        with gzip.open(folder/f'{mode}-{n}.csv.gz', 'rt') as f:
            for r in csv.DictReader(f):
                steps[int(r['step'])].append(r)
        if set(steps) != set(range(17)):
            raise ValueError((mode,n))
        for phase, indices, tokens in [('prefill',[0],n), ('decode',range(1,17),1)]:
            base = tokens * 1000 / float(row[phase+'_tok_s'])
            times = sum((step(steps[i]) for i in indices), Counter())
            writer.writerow([mode,n,phase,round(base,6),*(round(times[k]/len(indices),6) for k in keys)])


if __name__ == '__main__':
    analyze(Path(sys.argv[1]), te_only="--te-only" in sys.argv)
