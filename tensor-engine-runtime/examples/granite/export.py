"""Writes the weights of a Granite MoE GGUF file for the `granite` example.

Usage: python3 export.py model.gguf directory [--metadata-only | --stdout]

For the benchmark, first write only model.txt, then stream weights to stdout.

Needs the `gguf` package. Writes `weights.bin`, all tensors as Float32, and
`model.txt`, which lists the parameters and the shape and position of each
tensor. Matrices are transposed to [inputs, outputs], as `matmul` takes them.
"""

import sys
from pathlib import Path

import numpy as np
from gguf import GGUFReader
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


def weights(file):
    position = 0
    for tensor in reader.tensors:
        shape = tuple(reversed(tensor.shape.tolist()))
        dims = list(shape)
        if len(dims) > 1:
            dims[-1], dims[-2] = dims[-2], dims[-1]
        if file is not None:
            values = dequantize(tensor.data, tensor.tensor_type).astype("<f4", copy=False).reshape(shape)
            if values.ndim > 1:
                values = values.swapaxes(-1, -2)
            file.write(memoryview(np.ascontiguousarray(values)).cast("B"))
        lines.append(f"tensor {tensor.name} {position} " + " ".join(map(str, dims)))
        position += int(np.prod(shape))


if sys.argv[3:] == ["--stdout"]:
    weights(sys.stdout.buffer)
    sys.exit(0)
if sys.argv[3:] == ["--metadata-only"]:
    weights(None)
elif len(sys.argv) == 3:
    with open(directory / "weights.bin", "wb") as file:
        weights(file)
else:
    sys.exit(__doc__)
(directory / "model.txt").write_text("\n".join(lines) + "\n")
