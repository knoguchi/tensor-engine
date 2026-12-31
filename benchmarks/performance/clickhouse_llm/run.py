"""Run sequential Granite queries against an isolated, instrumented ClickHouse."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import uuid


def query(sql, *args):
    cmd = [str(binary), 'client', '--port', str(opts.port), *args, '--query', sql]
    return subprocess.check_output(cmd, text=True).strip()


def run(length, steps, trial):
    messages = json.dumps([dict(role="user", content=" hello" * (length - 53) + "東京の歴史を教えて")],
                          ensure_ascii=False)
    tag = "te88_" + uuid.uuid4().hex
    position = log.stat().st_size if log.exists() else 0
    sql = """WITH llm_generate_q8('granite', llm_apply_template('granite', {messages:String}),
             {steps:UInt32}) AS tokens SELECT tokens FORMAT JSONEachRow"""
    ids = json.loads(query(sql, '--query_id='+tag, '--param_messages='+messages,
                           f'--param_steps={steps}'))['tokens']
    with log.open() as f:
        f.seek(position)
        data = list(csv.reader(f))
    if len(ids) != steps or len(data) != steps:
        raise ValueError((len(ids), len(data), steps))
    digest = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
    for i, (api, n, start, end, code, host, gpu, weights) in enumerate(data):
        if int(n) != (length if i == 0 else 1) or int(code) or int(end) <= int(start):
            raise ValueError(data[i])
        calls.writerow([length, trial, i, api, int(start)-int(data[0][2]),
                        int(end)-int(start), host, gpu, weights])
    queries[tag] = (length, trial, digest)
    print(length, trial, len(ids), digest[:8], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--port', type=int, default=29300)
    parser.add_argument('--trace', action='store_true')
    parser.add_argument('--lengths', type=int, nargs='+', default=[53,128,512,1024,2048,4096])
    parser.add_argument('--trials', type=int, default=5)
    opts = parser.parse_args()
    folder = opts.directory.resolve()
    binary = folder / 'clickhouse'
    log = folder / ('trace-calls' if opts.trace else 'calls')
    flag = folder.parent / 'enable'
    prefix = 'trace-' if opts.trace else ''
    queries = {}
    with (folder / (prefix+'samples.csv')).open('w') as f:
        calls = csv.writer(f, lineterminator='\n')
        calls.writerow('length,trial,step,api,offset_ns,elapsed_ns,host_bytes,gpu_bytes,weights'.split(','))
        if flag.exists():
            raise RuntimeError("trace marker already exists")
        run(53, 4, -1)
        if opts.trace:
            flag.touch(exist_ok=False)
        try:
            for length in opts.lengths:
                for trial in range(1 if opts.trace else opts.trials):
                    run(length, 5 if opts.trace else 32, trial)
                    f.flush()
        finally:
            if opts.trace:
                flag.unlink()
    query("SYSTEM FLUSH LOGS")
    rows = query("""SELECT query_id,query_duration_ms,ProfileEvents['TensorEnginePeakHostBytes'],
        ProfileEvents['TensorEnginePeakGPUBytes'] FROM system.query_log
        WHERE type='QueryFinish' AND startsWith(query_id,'te88_') FORMAT TSV""")
    with (folder / (prefix+'sql.csv')).open('w') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['length','trial','sha256','duration_ms','host_bytes','gpu_bytes'])
        for line in rows.splitlines():
            tag, *metrics = line.split('\t')
            if tag in queries:
                writer.writerow([*queries.pop(tag), *metrics])
    if queries:
        raise ValueError("missing query_log records")
