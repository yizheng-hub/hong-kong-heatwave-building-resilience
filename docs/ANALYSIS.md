# Building energy resilience and residential heat exposure

From the repository root, use Python 3.11 or later with NumPy and pandas.

    python -B src/run_pipeline.py

The settings in config/beri.json define the score threshold for pairing, rank precision and event sets. The script verifies the simulation aggregates, recalculates stage scores and BERI, checks persistent low scores and identifies changes in the weakest stage. Its pairwise overlap summarises all 28 event pairs. The stability analysis in the detailed tables compares each event with the median of the other seven.

## Design comparisons across heatwaves (Sections 3.4–3.7 and S15–S16)

    python -B src/analysis/cross_event_checks.py

The script uses the published stage summaries and `result/figure_source_data/supplementary_design_cases.csv.gz`. It checks the eight-event rankings, the four additional heatwaves in Table S17, household routines, outage schedules and cooling capacity. It reads summary data only and requires no EnergyPlus runs.

The matched comparison uses the same housing type, floor position and household group with an absolute difference in unrounded BERI of at most 0.005. Fig. 6c uses a separate comparison based on scores rounded to three decimals. Table S17 uses the same 59 designs for both historical rankings and shares the six places equally among seven tied designs in the grouped ranking.

## Building and neighbourhood results (Sections 3.3–3.5)

    python -B src/analysis/resilience_profiles.py
    python -B plot/Fig6.py

The first command calculates component quartiles and weakest stages, neighbourhood means, the shares of residents and exposure in the lowest-scoring tenth of residential floor area, the equal-area comparisons in Table S5c and floor contrasts in Table S5d. The second draws Fig. 6 as PNG and PDF with Matplotlib. Use Times New Roman for the published typography. Panel c uses two illustrative pairs of residential designs. The pair count uses **all** 480 residential designs, counting each unordered pair within a three-decimal BERI group once.

The eight events have 313 residential and 68 commercial designs with four scores in every event. In the 2022 event, 480 residential and 159 commercial designs have four scores. The grouped file area_profiles.csv combines components with the same use, neighbourhood and stage profile at ten decimal places. It gives counts, gross floor area in square metres, rated electricity in kWh, allocated residents and person-degree-hours. The comparison uses the fractional share of each tied area at the selection boundary. The full stock and the scored stock have different denominators. The windows.csv file gives whole-window electricity intensities and scored-area means.

For a local check of the grouped file, the two market areas and Moran’s I, add --local followed by the directory containing the corresponding stock85.parquet, atlas207_pid.parquet, footprints.parquet and housing_market_areas.geoparquet. This requires PyArrow, Shapely 2 and pyproj. Individual geographical records are excluded from this release.

The legends in Fig. 5 identify building uses, the 15-minute power curves and three quantities mapped for each neighbourhood. To draw Figs. 4 and 5 from the local spatial archive, supply the folder containing the matching stock, building footprints, roads, housing market areas, use assignments, neighbourhood power series and windows table. Use the same release of all inputs. The local figure check assembles these in a temporary folder.

    python -B plot/Fig4_5.py PATH_TO_SPATIAL_ARCHIVE

## Residential electricity comparisons (Section 3.2)

    python -B plot/Fig3.py

Fig. 3 uses aggregate monthly shares, seasonal household electricity (kWh per day) and hourly CVRMSE (%) for three staff housing supplies. The plotted summaries contain no individual meter readings. The household field comparison uses the seasonal totals and cooling shares in Table S2.

## Stage profiles, cooling service and recovery (Sections 3.5–3.7)

    python -B src/analysis/stage_diagnostics.py
    python -B plot/Fig7.py
    python -B plot/Fig8.py
    python -B plot/S3_17.py --published

The plots use the published simulation summaries and write PNG and PDF files to `output/figures/beri`. Fig. 7 also accepts an output directory. Use Matplotlib and Times New Roman for the published layout. The `--published` option draws Figs. S8, S10 and S15 from the files in this repository. Running the full supplementary series requires the local archive.

* **Figs. 8 and S10.** `power_2022.csv` contains simulated housing and commercial power in MW at 15-minute intervals in Hong Kong time. `power_differences.csv` reports reduced minus rated power at the rated peak (`delta_at_N`) and the largest simultaneous increase (`max_sync`) in MW. Panel S10b subtracts the two independent peaks in `event_demand.csv`.
* **Fig. S8.** For each event and use, the bars bound the area-weighted mean by assigning zero or one to each missing stage. The dots use complete designs only.
* **Fig. S15.** The script draws 64 sets of weights from a Dirichlet distribution with four unit parameters and seed 134. It calculates each design’s eight-event median under each set, then compares its rank with the equal-weight ranking. The lowest tenth contains 32 of 313 residential designs or seven of 68 commercial designs. Axis ranges differ between panels.

* **Outage weather (Section 3.5).** `outage_temperatures.csv` contains the hourly dry-bulb inputs for the two outages in the paired tenement comparison. Select `temperature_c` from the corrected weather series at the 24 hourly timestamps starting at each Table S1 interruption, including the start and excluding restoration. The starts are 22 August 2017 at 13:00 and 26 July 2023 at 15:00 (Hong Kong time). The outdoor mean uses all 24 hours. The indoor median uses each design's occupied degree-hours above 32 °C divided by its occupied hours.
* **Fig. 7 and Table S8b.** Panels a and b use all complete designs in 2022. Panel c uses the same complete designs across the eight heatwaves. Panel d follows the 14 residential designs in every lowest decile. Rows are sorted by floor position, operating design and household group. For each event, the mean absolute difference compares BERI in that event with the median of the other seven. The two median stage scores refer to the 14 designs only.
* **Cooling at 70% capacity.** Join `cooling_load_hours.csv` to `design_stages.csv` by event, prototype, floor, operating design and household group. The column `hours_at_limit` counts requested hours at or above 70% of rated output during normal operation, weighted by conditioned zone area. Divide this value and the additional degree-hours `dB` by the corresponding requested hours `H`. The paired cooling sample contains 323 residential and 170 commercial designs with eight events each. Each design receives equal weight.
* **Demand and timing.** In `event_demand.csv`, the default values use rated capacity. Limited values use 70% capacity. Peaks are 15 min means except for `hourly_peak_MW`. The education comparison removes educational buildings before finding the maximum. For events with a Sunday peak at 13:45 Hong Kong time, `education_change_pct` gives the change in mean educational demand between the hours beginning at 13:00 and 14:00. Other events have no entry for this comparison.
* **Storage experiment.** Each row of `storage_pairs.csv` compares the thicker internal layer with the reference in one dwelling type and heatwave. The differences in degree-hours (`delta_Kh`) and duration (`delta_h`) refer to the hottest occupied room at each interval. The change in additional cooling deficit is `delta_S - delta_S0`, where the two terms are the changes in degree-hours after restoration and under uninterrupted operation over the same hours.

## Residential electricity checks (Tables S14–S15 and Fig. S25)

    python -B src/analysis/utility_comparison.py
    python -B src/analysis/housing_peaks.py --meter-archive path/to/All_Data.zip
    python -B plot/S25.py

Table S14 compares each period's share of annual residential sales with household-weighted simulations in approximate supply areas. CLP Power quarterly sales are differences of cumulative disclosures. HK Electric first-half shares use district totals. Coverage varies by area.

For Table S15, supply the original HKUST electricity dataset (Li et al., Scientific Data 11, 1284, 2024) as All_Data.zip. Install openpyxl to read the meter archive. The script fits a separate multiplier to each feeder on matched hours from 1 May to 25 June 2023 and tests it from 10 July to 6 August. Daily peak error compares magnitudes independently of timing. Timing uses a circular clock and reports both any tied maximum and the first maximum. The multiplier applies only to feeder loads.

The heatwave profiles use 96 private high-rise designs and contemporaneous meter readings, each normalised by its event mean. The July 2023 window overlaps the test period. The figure can be drawn directly from the published mean profiles. Use --help on the two comparison scripts for options to rebuild the model series from local inputs.

## Residential indoor heat exposure (Table S13)

    python -B src/analysis/residential_exposure.py

The script recomputes the full-sample and higher-support results for Hong Kong, Ho Man Tin, Mong Kok and Tsim Sha Tsui and compares them with the distributed table. The 2009, 2014, 2018 and 2022 events each have 480 complete residential outage trajectories.

The [data directory](../result/figure_source_data/) includes the following files.

| File | Contents |
|---|---|
| `room_occupancy.npz` | One array per year, ordered by residential design in the stage table, then by 96 quarter-hours, room (living room, bedroom) and variable (air temperature in °C, simulated occupants). |
| `resident_weights.csv` | Allocated population by dwelling type and floor position for each study area and sample. |
| `residential_exposure.csv` | Mean exposure (K·h per resident) and total burden (person·K·h). The `resident_` columns use room occupancy. The `area_` columns use room-area weights. The `high` flag selects the subset with stronger building inventory evidence. |

At each 15-minute interval, multiply the temperature excess above 32 °C in each room by its simulated occupants and 0.25 h. Sum over rooms and the 24-hour outage to obtain the household burden. All trajectories include an interval with the full household present, so the maximum combined room count gives the household size. Within each dwelling type and floor position, divide the sum of household burdens weighted by represented households by the corresponding number of residents. Multiply the resulting exposure by the allocated population of each group and sum to obtain regional burden. Dividing by the regional population gives mean exposure.

For the area-weighted comparison, the occupied living room and bedroom contribute 44/82 and 38/82 of their degree-hours, respectively. Average these values using household weights within each group and apply the same spatial population allocation. Building DH32 and BERI retain their area-based room weights throughout.

### Population allocation (Section S12)

    python -B src/analysis/population_sensitivity.py

The script compares two allocations of the 2021 Census population. Both retain the census total in each Small Subunit Group (SSUG) with eligible housing. Both use residential space on residential land first. Where an SSUG has no such space, both use all compatible residential space there. The same 3,976 people in three groups with no eligible housing remain unallocated. Neighbourhood boundaries can cut across SSUGs, so the populations within those boundaries can change slightly.

The main allocation uses residential floor area. The alternative uses represented households multiplied by mean household size for each dwelling type and floor position. The number of households in a residential layer is proportional to mapped area divided by prototype area within each of three housing classes. The 2023 totals are 824,300 for public rental, 420,500 for subsidised sale and 1,430,500 for private housing. The private class combines high-rises, older tenements and village houses. The four outage simulations and the exposure per resident in each type and floor position are fixed.

The public inputs are the original weights and the alternative weights in `resident_weights_households.csv`, aggregated by study area, dwelling type and floor position. The script recomputes the four events from room trajectories and checks both allocations against `population_sensitivity.csv`. The last two columns give exposure per resident (K·h) and total exposure (person·K·h).

To reconstruct the alternative weights from local spatial inputs, call `household_weights(layers, census, designs, rooms)` in the same module. Each residential layer has a type and floor key (`cell`), SSUG (`ssug`), study area (`region`), land-use code (`land_code`, residential codes 1–3) and household count (`hh`). Use a Series indexed by SSUG for census counts, the design stage table for designs and the room occupancy archive for rooms. The function checks that each assigned SSUG total is preserved.

## Building design scores

result/figure_source_data/design_stages.csv contains 650 designs across eight events. R denotes residential designs and B commercial designs. The design key is pid, floor, slot and arm. Area and household weights are separate. B and B+dB are rated and reduced-capacity thermal deficits over requested hours H. DH32 and S are outage and restoration deficits over Hocc and hR respectively. Each stage uses 1/(1+D/1 K) with D in kelvin. A complete four_local score averages N, C, O and R. Missing scores remain missing.

scores.csv.gz in the same folder contains only use class, five model scores, DH32 and occupied outage hours for 215,611 eligible 2022 components, sorted without identifiers, geometry or population. The public calculations use these de-identified scores. The earlier stages207.csv is retained for comparison with the original solver replay only.

For detailed tables install SciPy and run the following from the repository root. Derived tables go to result/analysis/beri/ or result/analysis/screening/. Run screening.py before screening_checks.py.

    python -B src/analysis/aggregation_checks.py
    python -B src/analysis/same_stage.py
    python -B src/analysis/shortlist_sensitivity.py
    python -B src/analysis/screening.py
    python -B src/analysis/screening_checks.py

This release reproduces downstream analyses from simulation aggregates. Full solver replay, geographical joins, meter comparisons and document assembly require local archives.

## EnergyPlus input replay

Use [REPLAY.md](REPLAY.md) for the portable solver entry, case inventory, input checks and output isolation. Full replay needs the local archives and the bundled Windows engine.
