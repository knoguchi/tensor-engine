# Rainfall nowcast in ClickHouse

This historical experiment uses the [NOAA MRMS](https://registry.opendata.aws/noaa-mrms-pds/)
CONUS PrecipRate product on 1 May 2025. The question is whether translating
a radar field predicts local intensity better than holding the field fixed.
Use it for demonstration only.

## Run the example

On Linux use a [ClickHouse build with Tensor Engine](../../docs/clickhouse-integration.md)
and PNG output. The tested binary on black used the fixed-array-gpu
worktree based on 6977c8c87f39 with local adapter changes, linked with TE
develop b0d9cbc. The example runs on CPU with ClickHouse Local. It requires
Python 3.12, FreeType and the Lato Regular and Bold fonts under
`/usr/share/fonts/truetype/lato`. Run in a fresh directory. The script
replaces its own output files.

```sh
cd examples/mrms
python3 -m venv .venv
source .venv/bin/activate
python -m pip install eccodes==2.51.0 numpy==2.6.0 freetype-py==2.5.1
CLICKHOUSE=/absolute/path/to/clickhouse ./run.sh
```

Open `radar.html` in a browser. The slider advances in two-minute steps.
The standalone animations are `history.png` and `compare.png`. The first
row of `scores.tsv` contains the east and south displacement in cells per
20 minutes and the fitting loss. Remaining rows give lead minutes, motion
MAE and persistence MAE in mm/h. See `overlap.csv` for threshold scores.

## Trace the calculation

1. [Fetch](fetch.py) 61 gzip-compressed GRIB2 files between 00:00 and
   02:00 UTC. Check times and coordinates, then crop to a 512 × 640 field.
   Negative or missing values in the crop stop the run.
2. [ClickHouse SQL](forecast.sql) loads the frames and pairs observations
   at 00:00, 00:20, 00:40 and 01:00 UTC. A TE graph compares square-root
   intensities over 1,089 displacements sampled on a 32 × 32 cell radius
   at two-cell increments. Each comparison uses 2,240 points every eighth
   cell in both directions. SQL selects the lowest sum of squared differences.
3. A second graph gathers values from the 01:00 field at inverse-shifted
   positions rounded to the nearest cell. The 96-cell border covers the
   largest displacement. Verification compares 448 × 320 cells from 95.60°W
   to 91.12°W and 32.40°N to 35.60°N. Later observations are reserved for
   evaluation.
4. [FreeType](labels.py) supplies glyph coverage. [ClickHouse](render.sql)
   colors the maps, adds labels, and writes APNG frames via `FORMAT PNG`.
   [Independent checks](check.py) repeat the search and scoring in NumPy
   and check PNG chunks and frame counts. The [viewer](viewer.py) repackages
   the original compressed scanlines for offline playback.

## What fails at one hour

The best shift was 20 cells east and eight north per 20 minutes. The
60-minute MAE fell from 3.24 to 2.59 mm/h. Persistence was better at
two and four minutes. At 20 mm/h the forecast covered 3,237 cells,
observations covered 2,086, and only 287 were common. The critical success
index (intersection divided by union) was 5.7%. A single translation cannot
represent local motion, growth or decay. These results come from one event.
