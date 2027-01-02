"""Add 1 MiB host upload markers to a disposable CUDA benchmark source tree."""

from pathlib import Path

path = Path("tensor-engine-cuda/src/graph.rs")
source = path.read_text()
for marker, size in (
    ('.map_err(|e| driver_error("copy to the device", &e))?;', "bytes.len()"),
    ('sent.map_err(|e| driver_error("queue graph input", &e))?;', "bytes.len()"),
    (".and(self.finish_graph_step())?;", "data.byte_len()"),
):
    matches = source.count(marker)
    if not matches and "data." in size:
        continue
    if matches != 1:
        raise ValueError(marker)
    source = source.replace(
        marker,
        marker
        + f"""
        if {size} == 512 * 512 * 4 {{
            eprintln!("TE_WEIGHT_DMA,{{}}", {size});
        }}""",
        1,
    )
path.write_text(source)
