# Analysis results

The [current inputs](figure_source_data/design_stages.csv) contain one row per representative design and heatwave. The four additional events use [a compact residential table](figure_source_data/supplementary_design_cases.csv.gz). See the [analysis guide](../docs/ANALYSIS.md) for sample definitions and commands. The optional table scripts write to analysis/beri/ and analysis/screening/.

## Earlier release

See the [analysis guide](../docs/ANALYSIS.md) for the current BERI and population exposure calculations.

- `building_event_outcomes/` contains one accepted building-level Parquet table for each of the eight assessment events.
- `analysis/` contains cross-event, city, recovery and screening summaries.
- `validation/` contains held-out comparison and sensitivity tables.
- `figure_source_data/` contains the compact tables read directly by the main-figure cells and selected supplementary-figure cells.
- `accepted/` contains the complete unpacked final production outputs in the local root; it is excluded from Git because of size.
- `archive/` contains the compact accepted eight-event review archive and checksum retained through Git LFS.

These are scientific outputs, not primary observations. Variable definitions are indexed in `../docs/DATA_DICTIONARY.csv`; panel-level use is listed in `../docs/FIGURE_SOURCE_DATA_CONTRACT.csv`.
