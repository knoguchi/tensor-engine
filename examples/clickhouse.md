# ClickHouse integration examples

Use a ClickHouse binary built with the [Tensor Engine integration](../docs/clickhouse-integration.md).
These examples use ClickHouse Local and a fresh temporary database.

| Experiment | What ClickHouse does |
|---|---|
| [Wind tunnel](lbm/clickhouse.md) | Apply the same collision and streaming graph as standalone TE and save the distributions every eight steps. |
| [Warm bubble](weather/README.md#replay-in-clickhouse) | Keep Runge–Kutta stages in tables and resume from a raining atmosphere. |
| [Radar nowcast](mrms/README.md) | Fit a translation, score forecasts against observations and render two animations. |

The [standalone examples](README.md) explain the physical models.
