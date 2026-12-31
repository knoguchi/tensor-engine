# Standalone Tensor Engine

Start with a simulation that only needs the TE library. The Python drivers
build tensor graphs and call the C ABI. They also handle inputs, numerical
checks and visualization.

Compare [execution time and memory use](../docs/performance.md) on CPU, Metal and CUDA.

| Experiment | What to look for |
|---|---|
| [Wind tunnel](lbm/README.md) | Watch the two videos, measure vortex shedding and compare the B737B section at three angles. |

For SQL execution and snapshot tables, see [ClickHouse integration examples](clickhouse.md).
