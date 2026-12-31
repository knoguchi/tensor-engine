"""Save portable Nsight counters and per-step CUDA timelines from capture.sh."""
import argparse
import collections
import csv
import gzip
import io
from pathlib import Path
import sqlite3


def group(name, x, y, following, long_prefill=False):
    """Granite 1B A400M, 128 or 4096 prompt tokens. Use the next launch to distinguish CUTLASS roles."""
    expert_grids = (288, 2304) if long_prefill else (64, 512)
    if name == "quantize_q81" and x == 16:
        return "expert"
    if name in ("quantize_q8_1", "quantize_mmq_q8_1") and following:
        op, gx, gy = following[:3]
        if (op == "mul_mat_q" and gx in expert_grids) or (op == "mul_mat_vec_q" and gy == 8):
            return "expert"
    if name.startswith("q81_dense_"):
        return "dense"
    if name == "q81_matrix":
        return "expert" if y > 1 else "dense"
    if name == "mul_mat_q":
        return "expert" if x in expert_grids else "dense"
    if name == "mul_mat_vec_q":
        return "expert" if y == 8 else "dense"
    if name in ("q81_expert_glu", "q81_expert_down", "q81_grouped",
                "q81_expert_pair", "q81_gate_up", "q81_selected", "swiglu_q81", "mm_ids_helper", "q81_routes"):
        return "expert"
    if name in ("q81_vector", "q81_qkv", "mul_mat_q_stream_k_fixup"):
        return "dense"
    if name == "Kernel2":
        return "router" if following and following[0] in ("splitKreduce_kernel", "topk_moe_cuda") else "attention"
    if name == "mul_mat_vec_f":
        return "router" if y == 1 else "attention"
    if name in ("causal_attention", "prefill_attention", "flash_prefill", "attention_split", "attention_merge",
                "flash_attn_ext_f16", "flash_attn_mask_to_KV_max", "flash_attn_stream_k_fixup_general",
                "append_kv", "rope_norm", "k_set_rows", "soft_max_f32",
                "cpy_scalar", "k_compute_batched_ptrs", "rotary_table"):
        return "attention"
    if name in ("router_product", "router_partial", "router_select",
                "splitKreduce_kernel", "route_topk", "route_weights", "topk_moe_cuda"):
        return "router"
    if name.startswith(("quantize_", "rms_")):
        return "norm_pack"
    return "other"


def timeline(db, writer, backend, long_prefill=False):
    ranges = db.execute("""SELECT text,start,end FROM NVTX_EVENTS
        WHERE text IN ('prefill','decode','decode64') ORDER BY start""").fetchall()
    if [r[0] for r in ranges] != ["prefill"] + ["decode"]*63 + ["decode64"] + ["decode"]*64:
        raise ValueError("expected one marked prefill and 128 decode steps")
    if long_prefill:
        ranges = ranges[:1]
    kernels = iter(db.execute("""SELECT value,gridX,gridY,gridZ,blockX,blockY,blockZ,
        registersPerThread,start,end FROM CUPTI_ACTIVITY_KIND_KERNEL
        JOIN StringIds ON id=shortName ORDER BY start"""))
    row = next(kernels, None)
    for step, (_, start, end) in enumerate(ranges):
        while row and row[-2] < start:
            row = next(kernels, None)
        counts = collections.defaultdict(list)
        last = start
        busy = 0
        while row and row[-2] < end:
            *key, begin, finish = row
            if finish > end:
                raise ValueError("incomplete NVTX range")
            busy += max(0, finish-max(last, begin))
            last = max(last, finish)
            row = next(kernels, None)
            category = group(*key[:3], row if row and row[-2] < end else None, long_prefill)
            counts[category, *key].append(finish-begin)
        if not counts:
            raise ValueError("no kernels in range")
        for key, lengths in counts.items():
            writer.writerow([backend, step, end-start, busy, *key, len(lengths), sum(lengths)])


def counters(src, writer, backends, phases):
    header = None
    for backend in backends:
        for phase in phases:
            for cache, suffix in (("all", "-all"), ("none", "-none")):
                with (src / f"{backend}-{phase}{suffix}.csv").open() as f:
                    reader = csv.DictReader(f)
                    units = next(reader)
                    # Drop host, process, device identifiers and tool paths.
                    keys = [k for k in units if k in ("Kernel Name", "Block Size", "Grid Size", "CC")
                            or k.startswith(("dram__", "gpu__", "sm__", "smsp__", "lts__", "l1tex__",
                                             "launch__", "derived__"))]
                    keys = [k for k in keys if not k.endswith(("_id", "_pcs"))]
                    if not header:
                        header = keys
                        writer.writerow(["backend", "phase", "cache", *keys])
                        writer.writerow(["units", "", "", *(units[k] for k in keys)])
                    if header != keys:
                        raise ValueError("inconsistent metric set")
                    samples = list(reader)
                    if not samples:
                        raise ValueError("empty capture")
                    for r in samples:
                        writer.writerow([backend, phase, cache, *(r[k] for k in keys)])


def save(path, callback):
    data = io.StringIO()
    callback(csv.writer(data, lineterminator="\n"))
    with path.open("xb") as f:
        f.write(gzip.compress(data.getvalue().encode(), mtime=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--engine-only", action="store_true")
    parser.add_argument("--long-prefill", action="store_true", help="4096-token prefill with llama.cpp Flash Attention")
    args = parser.parse_args()
    phases = ("prefill",) if args.long_prefill else ("prefill", "decode64")
    backends = ("engine",) if args.engine_only else ("engine", "llama")
    args.dest.mkdir(parents=True, exist_ok=True)

    def traces(writer):
        writer.writerow("backend step wall_ns busy_ns group kernel gx gy gz bx by bz regs calls kernel_ns".split())
        for backend in backends:
            path = args.src / f"{backend}.sqlite"
            with sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True) as db:
                timeline(db, writer, backend, args.long_prefill)

    save(args.dest / "timeline.csv.gz", traces)
    save(args.dest / "counters.csv.gz", lambda writer: counters(args.src, writer, backends, phases))


if __name__ == "__main__":
    main()
