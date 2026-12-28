"""Writes the weights of a Granite MoE GGUF file for the `granite` example.

Usage: python3 export.py model.gguf directory [--q8] [--metadata-only | --stdout]

For the benchmark, first write only model.txt, then stream weights to stdout.

With --q8, keep output-major Q8_0 codes and scales for CUDA. Positions
remain logical element offsets. Routers and norm vectors stay F32.

Needs the `gguf` package. By default writes `weights.bin`, all tensors as Float32, and
`model.txt`, which lists the parameters and the shape and position of each
tensor. Matrices are transposed to [inputs, outputs], as `matmul` takes them.
"""

import sys
from pathlib import Path

import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize

packed = "--q8" in sys.argv[3:]
if packed:
    sys.argv.remove("--q8")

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
    if packed:
        lines.insert(0, "granite-q8_0-v1")
    for tensor in reader.tensors:
        shape = tuple(reversed(tensor.shape.tolist()))
        dims = list(shape)
        if len(dims) > 1:
            dims[-1], dims[-2] = dims[-2], dims[-1]
        raw = packed and len(shape) > 1 and not tensor.name.endswith(".ffn_gate_inp.weight")
        if packed and tensor.tensor_type.name != ("Q8_0" if raw else "F32"):
            raise ValueError(f"unexpected storage for {tensor.name}: {tensor.tensor_type.name}")
        if file is not None:
            if raw:
                # Separate scales from signed codes for aligned vector reads.
                # Keep GGUF output-major order within each matrix.
                blocks = tensor.data.view(np.uint8).reshape(-1, 34)
                for field in (blocks[:, 2:], blocks[:, :2]):
                    file.write(memoryview(np.ascontiguousarray(field)).cast("B"))
            else:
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
