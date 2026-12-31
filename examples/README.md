# Standalone Tensor Engine

Start with a simulation that only needs the TE library. The Python drivers
build tensor graphs and call the C ABI. They also handle inputs, numerical
checks and visualization.

The C drivers run on CPU or CUDA. To try the simulation graphs on Metal,
use the [Rust validation example](../docs/validation.md#reproduce). It
checks individual steps against CPU results on the same Mac.

| Experiment | What to look for |
|---|---|
| [Wind tunnel](lbm/README.md) | Watch the two videos, measure vortex shedding and compare the B737B section at three angles. |
| [Moist convection](weather/README.md) | Check the warm-rain graph against Fortran and run a historical Arkansas hindcast. |

For SQL execution and snapshot tables, see [ClickHouse integration examples](clickhouse.md).
