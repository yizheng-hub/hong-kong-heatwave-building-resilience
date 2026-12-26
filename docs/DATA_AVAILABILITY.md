# Data availability and redistribution boundary

## Building resilience and residential exposure

The [analysis inputs](../revision/Source_data/Figure_source_data/) include design-level aggregates across eight events, eligible 2022 component scores without spatial identifiers, simulated room occupancy and temperature for the four complete residential outages, and population weights grouped by building type and floor position. The [analysis guide](../revision/README.md) describes how to reproduce the scores and the exposure comparison. Recreating individual spatial layers and the full set of figures requires the local project data.

## Earlier release

The following files accompany the earlier inventory and analysis.

- Prepared building-component and spatial-link tables.
- Prepared map boundaries and simplified road context used by the figures.
- Accepted building-event outcomes for all eight assessment events.
- Compact panel source tables, cross-event analyses and validation summaries.
- The editable plotting notebook and its 23 PNG figures.
- The eight-event results archive and checks used by the validation scripts.

## Original inputs

`data/` is the exclusive location for original/provider inputs in the complete local root. `data/SOURCE_MANIFEST.csv` records the actual local path, provider file identity and access status for HK-BFETD, HKO, NASA POWER, CMIP6, Census, EMSD, roads and external validation datasets. Generated mappings and prepared weather products are under `intermediate/source_derived/`, not under `data/`.

## Not redistributed

- Restricted campus meter records and any provider-controlled raw observations.
- Multi-gigabyte compiled physical inputs and accepted EnergyPlus output directories.
- The pinned local EnergyPlus installation.
- Original provider files whose redistribution conditions are source-specific or whose archives are impractically large for Git.
- Manuscript or Supplementary Information files.

For the earlier release, the repository includes the derived outputs needed to regenerate the figures. The complete local dataset supports the additional `--full-local` checks.

Consult `SOURCE_AND_LICENSES.csv`, `PROJECT_CONTENTS.csv` and `../data/SOURCE_MANIFEST.csv` before redistributing third-party material.
