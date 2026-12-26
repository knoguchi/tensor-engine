"""Writes the weights of a Granite MoE GGUF file for the `granite` example.

Usage: python3 export.py model.gguf directory

Needs the `gguf` package. Writes `weights.bin`, all tensors as Float32, and
`model.txt`, which lists the parameters and the shape and position of each
tensor. Matrices are transposed to [inputs, outputs], as `matmul` takes them.
"""

import sys
from pathlib import Path

import numpy as np
from gguf import GGMLQuantizationType, GGUFReader
from gguf.quants import dequantize

reader = GGUFReader(sys.argv[1])
directory = Path(sys.argv[2])
directory.mkdir(parents=True, exist_ok=True)

PARAMETERS = {
    "layers": "block_count",
    "embedding": "embedding_length",
    "heads": "attention.head_count",
    "kv_heads": "attention.head_count_kv",
    "experts_used": "expert_used_count",
    "rope_base": "rope.freq_base",
    "rms_epsilon": "attention.layer_norm_rms_epsilon",
    "attention_scale": "attention.scale",
    "embedding_scale": "embedding_scale",
    "residual_scale": "residual_scale",
    "logit_scale": "logit_scale",
}
lines = [
    f"parameter {name} {reader.get_field('granitemoe.' + key).contents()!r}"
    for name, key in PARAMETERS.items()
]

position = 0
q8_position = 0
with open(directory / "weights.bin", "wb") as file, open(
    directory / "weights_q8.bin", "wb"
) as q8_file:
    for tensor in reader.tensors:
        shape = tuple(int(dim) for dim in reversed(tensor.shape.tolist()))
        if tensor.tensor_type == GGMLQuantizationType.Q8_0 and tensor.name == "token_embd.weight":
            # The logits are a product with the embeddings as a matrix of shape
            # [embedding, vocabulary]. Its columns are the embedding rows, which
            # are already blocks of 32 values, so the bytes are written as they are.
            # The float copy below is still needed to gather the embeddings.
            np.ascontiguousarray(tensor.data).tofile(q8_file)
            lines.append(f"tensor output.weight {q8_position} q8 {shape[1]} {shape[0]}")
            q8_position += int(np.prod(shape)) // 32
        # The embedding is gathered and transposed, which Q8_0 does not support yet.
        if tensor.tensor_type == GGMLQuantizationType.Q8_0 and tensor.name != "token_embd.weight":
            # The GGUF bytes are the engine's Q8_0 matrices as they are: blocks of
            # 32 values run along each column, which is the first matrix axis.
            dims = list(shape)
            if len(dims) > 1:
                dims[-1], dims[-2] = dims[-2], dims[-1]
            np.ascontiguousarray(tensor.data).tofile(q8_file)
            lines.append(f"tensor {tensor.name} {q8_position} q8 {' '.join(map(str, dims))}")
            q8_position += int(np.prod(dims)) // 32
            continue
        values = dequantize(tensor.data, tensor.tensor_type).astype("<f4").reshape(shape)
        if values.ndim > 1:
            values = values.swapaxes(-1, -2)
        np.ascontiguousarray(values).tofile(file)
        dims = " ".join(map(str, values.shape))
        lines.append(f"tensor {tensor.name} {position} f32 {dims}")
        position += values.size
(directory / "model.txt").write_text("\n".join(lines) + "\n")
