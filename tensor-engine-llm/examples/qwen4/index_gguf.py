"""Index local Qwen4 text GGUF shards for the TE storage reader.

Keep large matrices in their original files. Only write the tensors whose
head order, normalization convention or scalar representation changes.
Requires a gguf Python package that supports the checkpoint's tensor types.
"""
import argparse
import json
from pathlib import Path

import gguf
import numpy as np


def index(shards, root):
    readers = [gguf.GGUFReader(path) for path in shards]
    first = readers[0]

    def meta(key):
        return first.fields[key].contents()

    if meta("general.architecture") != "qwen4exp":
        raise ValueError("expected Qwen4Exp text shards")
    if any(
        any("hadamard" in key for key in reader.fields)
        for reader in readers
    ):
        raise ValueError("Hadamard-transformed weights require activation transforms")
    if len(readers) > 1:
        if any(
            reader.fields["split.count"].contents() != len(readers)
            or reader.fields["split.no"].contents() != i
            for i, reader in enumerate(readers)
        ):
            raise ValueError("provide all GGUF shards in sequence")
    source = {}
    for file, reader in enumerate(readers):
        for tensor in reader.tensors:
            if tensor.name in source:
                raise ValueError(f"duplicate GGUF tensor {tensor.name}")
            source[tensor.name] = (file, tensor)

    def cfg(name):
        return meta("qwen4exp." + name)

    h = cfg("embedding_length")
    layers = cfg("block_count") - cfg("nextn_predict_layers")
    linear = cfg("attention.recurrent_layers")[:layers]
    d = cfg("attention.key_length")
    k_heads = cfg("ssm.group_count")
    v_heads = cfg("ssm.time_step_rank")
    head_v = cfg("ssm.state_size")
    hc = cfg("hyper_connection.count")
    low = cfg("hyper_connection.low_rank")
    ple_layers = cfg("ple.layers")
    compress = {value for value in cfg("attention.compress_ratios") if value}
    if len(compress) != 1 or len(ple_layers) != 1 or v_heads % k_heads:
        raise ValueError("unsupported Qwen4 variant")
    text = {
        "hidden_size": h,
        "vocab_size": int(source["token_embd.weight"][1].shape[1]),
        "layer_types": ["linear_attention" if recurrent else "full_attention" for recurrent in linear],
        "num_hidden_layers": layers,
        "num_experts": cfg("expert_count"),
        "num_experts_per_tok": cfg("expert_used_count"),
        "hc_count": hc,
        "rms_norm_eps": cfg("attention.layer_norm_rms_epsilon"),
        "eos_token_id": cfg("ple.eos_token_id"),
        "ple_layer_ids": [i + 1 for i in ple_layers],
        "ngram_size": cfg("ple.ngram_size"),
        "heads_per_ngram": cfg("ple.heads_per_ngram"),
        "split_ngram_parts": 1,
        "linear_num_value_heads": v_heads,
        "linear_num_key_heads": k_heads,
        "linear_key_head_dim": head_v,
        "linear_value_head_dim": head_v,
        "num_attention_heads": cfg("attention.head_count"),
        "num_key_value_heads": cfg("attention.head_count_kv"),
        "head_dim": d,
        "indexer_head_dim": cfg("attention.indexer.key_length"),
        "indexer_n_heads": cfg("attention.indexer.head_count"),
        "indexer_budget": cfg("attention.indexer.top_k"),
        "indexer_compress_ratio": compress.pop(),
        "rope_parameters": {
            "rope_theta": cfg("rope.freq_base"),
            "partial_rotary_factor": cfg("rope.dimension_count") / d,
        },
        "output_gate_type": "sigmoid",
        "norm_topk_prob": True,
        "max_position_embeddings": cfg("context_length"),
    }
    root.mkdir()
    tensors = {}

    def part(key, row=None, groups=1):
        file, tensor = source[key]
        shape = list(map(int, tensor.shape[::-1]))
        count = int(np.prod(shape, dtype=np.int64))
        if count <= 0 or count % groups:
            raise ValueError(f"invalid tensor shape {key}")
        width, size = gguf.GGML_QUANT_SIZES[tensor.tensor_type]
        start = 0
        if row is not None:
            if len(shape) != 2:
                raise ValueError(f"expected a matrix for {key}")
            a, b = row
            if not 0 <= a < b <= shape[0]:
                raise ValueError(f"invalid row range for {key}")
            start = a * shape[1]
            shape[0] = b - a
            count = shape[0] * shape[1]
        if start % width or count // groups % width:
            raise ValueError(f"unaligned quantized range for {key}")
        return shape, {
            "file": file,
            "offset": tensor.data_offset + start // width * size,
            "format": tensor.tensor_type.name,
            "elements": count // groups,
        }

    def put(name, shape, parts, groups=1):
        if name in tensors:
            raise ValueError(f"duplicate target {name}")
        tensors[name] = {"shape": shape, "groups": groups, "segments": parts}

    def alias(name, key, shape=None, row=None):
        original, seg = part(key, row=row)
        put(name, shape or original, [seg])

    def merge(name, keys, groups):
        entries = [part(key, groups=groups) for key in keys]
        shape = entries[0][0].copy()
        axis = 0 if groups == 1 else 1
        shape[axis] = sum(s[axis] for s, _ in entries)
        put(name, shape, [seg for _, seg in entries], groups)

    def dense(key):
        tensor = source[key][1]
        return gguf.dequantize(tensor.data, tensor.tensor_type)

    def materialize(name, values, dtype="F32"):
        values = np.ascontiguousarray(values, dtype="<i8" if dtype == "I64" else "<f4")
        offset = sidecar.tell()
        sidecar.write(memoryview(values).cast("B"))
        put(name, list(values.shape), [{
            "file": len(shards), "offset": offset, "format": dtype, "elements": values.size,
        }])

    def undo_norm(name, key):
        materialize(name, dense(key) - 1)

    def hc_weights(target, src, side):
        undo_norm(target + ".hc_norm.weight", src + "_norm.weight")
        alias(target + ".input_mix_weight_up.weight", src + "_up.weight")
        if side:
            merged = src + "_down_inject.weight"
            alias(target + ".input_mix_weight_down.weight", merged, row=(0, low))
            alias(target + ".block_inject_weight.weight", merged, row=(low, low + hc))
        else:
            alias(target + ".input_mix_weight_down.weight", src + "_down.weight")

    def unshuffle(values, axis, width):
        # GGUF interleaves the V heads of each K head into tiled order.
        if values.shape[axis] != v_heads * width:
            raise ValueError("unexpected recurrent head width")
        repeats = v_heads // k_heads
        grouped = np.arange(v_heads * width).reshape(repeats, k_heads, width)
        return np.take(values, grouped.transpose(1, 0, 2).ravel(), axis=axis)

    with (root / "layout.bin").open("xb") as sidecar:
        alias("embed_tokens.weight", "token_embd.weight")
        alias("lm_head.weight", "output.weight")
        hc_weights("hyper_connection_mixer", "output_hc", False)
        for i in range(layers):
            dest, src = f"layers.{i}", f"blk.{i}"
            hc_weights(dest + ".attn_hyper_connection", src + ".hc_attn", True)
            hc_weights(dest + ".mlp_hyper_connection", src + ".hc_ffn", True)
            mlp = dest + ".mlp"
            alias(mlp + ".gate.weight", src + ".ffn_gate_inp.weight")
            alias(mlp + ".shared_expert_gate.weight", src + ".ffn_gate_inp_shexp.weight", [1, h])
            for proj in ("gate", "up", "down"):
                alias(f"{mlp}.shared_expert.{proj}_proj.weight", f"{src}.ffn_{proj}_shexp.weight")
            merge(mlp + ".experts.gate_up_proj", [src + ".ffn_gate_exps.weight", src + ".ffn_up_exps.weight"], text["num_experts"])
            alias(mlp + ".experts.down_proj", src + ".ffn_down_exps.weight")
            if linear[i]:
                p = dest + ".linear_attn."
                qkv_gate = dense(src + ".attn_qkv_gate.weight")
                qk = 2 * k_heads * head_v
                qkv_end = qk + v_heads * head_v
                materialize(p + "in_proj_qkv.weight", np.concatenate(
                    (qkv_gate[:qk], unshuffle(qkv_gate[qk:qkv_end], 0, head_v))
                ))
                materialize(p + "in_proj_z.weight", unshuffle(qkv_gate[qkv_end:], 0, head_v))
                del qkv_gate
                beta_alpha = dense(src + ".ssm_beta_alpha.weight")
                materialize(p + "in_proj_b.weight", unshuffle(beta_alpha[:v_heads], 0, 1))
                materialize(p + "in_proj_a.weight", unshuffle(beta_alpha[v_heads:], 0, 1))
                materialize(p + "A_log", np.log(-unshuffle(dense(src + ".ssm_a"), 0, 1)))
                materialize(p + "dt_bias", unshuffle(dense(src + ".ssm_dt.bias"), 0, 1))
                conv = dense(src + ".ssm_conv1d.weight")
                materialize(p + "conv1d.weight", np.concatenate(
                    (conv[:qk], unshuffle(conv[qk:], 0, head_v))
                )[:, None, :])
                materialize(p + "out_proj.weight", unshuffle(dense(src + ".ssm_out.weight"), 1, head_v))
                alias(p + "norm.weight", src + ".ssm_norm.weight")
            else:
                p = dest + ".self_attn."
                for a, b in (("q", "q"), ("k", "k"), ("v", "v"), ("o", "output")):
                    alias(p + a + "_proj.weight", src + ".attn_" + b + ".weight")
                for head in ("q", "k"):
                    undo_norm(p + head + "_norm.weight", src + ".attn_" + head + "_norm.weight")
                    undo_norm(p + "indexer." + head + "_layernorm.weight", src + ".indexer." + head + "_norm.weight")
                merge(p + "indexer.index_qk_proj.weight", [
                    src + ".indexer.q_proj.weight", src + ".indexer.k_proj.weight",
                ], 1)
            if i in ple_layers:
                p = dest + ".ple."
                for proj in ("key", "value"):
                    alias(p + proj + "_proj.weight", src + ".ple_" + proj + ".weight")
                for kind in ("key", "query", "conv"):
                    undo_norm(p + "norm_" + kind + ".weight", src + ".ple_norm_" + kind + ".weight")
                shape, _ = part(src + ".ple_conv1d.weight")
                alias(p + "conv1d.weight", src + ".ple_conv1d.weight", [shape[0], 1, shape[1]])
                e = p + "ple_embedding."
                alias(e + "ngram_embedding.shard_0.weight", "per_layer_token_embd.weight")
                for dst, key in (
                    ("layer_multipliers", "layer_multipliers"),
                    ("ngram_heads_offsets", "head_offsets"),
                    ("ngram_heads_vocab_sizes", "head_vocab_sizes"),
                ):
                    materialize(e + dst, cfg("ple." + key), "I64")

    (root / "config.json").write_text(json.dumps({"model_type": "qwen4_moe", "text_config": text}))
    (root / "packed-checkpoint.json").write_text(json.dumps({
        "files": [str(p.resolve(strict=True)) for p in shards] + ["layout.bin"],
        "tensors": tensors,
    }))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="new directory for the index and reordered weights")
    parser.add_argument("shards", type=Path, nargs="+", help="local GGUF shards in order")
    args = parser.parse_args()
    index(args.shards, args.root)
