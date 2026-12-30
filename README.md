# Assessing building energy resilience across heatwaves: A multi-stage index for identifying persistent vulnerability and diagnosing its sources

[中文说明](README_CN.md) · [Methods and data](docs/ANALYSIS.md) · [Data availability](docs/DATA_AVAILABILITY.md)

The Building Energy Resilience Index (BERI) summarises four stages of cooling service across eight historical heatwaves. The analysis compares 650 representative designs at rated and reduced cooling capacity, during a 24-hour power outage and after restoration. The four stage scores show where each design loses thermal protection.

## Reproduce the main calculations

Run these commands from the repository root with Python 3.11 or later.

```bash
python -m pip install numpy pandas
python -B src/run_pipeline.py
```

The script recomputes BERI from stage-level simulation outputs and checks persistent low ratings, changes in the weakest stage and the 2022 component scores. It also verifies the [residential exposure table](result/figure_source_data/residential_exposure.csv) using simulated 15-minute room temperatures and occupancy. For the exposure comparison alone, run `python -B src/analysis/residential_exposure.py`.

## Reproduce the figures and comparisons

Run "python -m pip install matplotlib" and "python -B src/run_pipeline.py --figures" for the eight figures with public inputs. The [plot guide](plot/README.md) lists the figures. No EnergyPlus installation is needed for these commands.

The analysis uses [the event and scoring settings](config/beri.json), [reported electricity sales](data/energy/SOURCE_residential_sales_2023.csv) and [simulation summaries](result/figure_source_data/). Of 93 pairs of closely matched residential designs, 52 had different weakest stages. The supplementary ranking comparison in Table S17 follows 59 designs across four additional events.

## Interpreting heat exposure

Building DH32 measures indoor overheating with room-area weights. Residential exposure follows people through the living room and bedroom. The analysis accumulates time above 32 °C in each room, weighted by temperature excess and the number of people present. Mean exposure is expressed in K·h per resident and total burden in person·K·h. The four heatwaves with complete outage trajectories for all 480 residential designs support this comparison.

## Other workflows

- [Analysis guide](docs/ANALYSIS.md) covers ranking stability, sensitivity tables and the complete local workflow.
- [EnergyPlus replay](docs/REPLAY.md) requires local model inputs, archived trajectories and the Windows runtime.
- [Earlier release](docs/GETTING_STARTED.md) describes the separate dataset, notebook and figures under `result/`, `plot/` and `output/`. These use the earlier building inventory and exposure definitions.

Code is distributed under the [MIT License](LICENSE). Third-party data and derived records are subject to the [provider terms](docs/SOURCE_AND_LICENSES.csv).
