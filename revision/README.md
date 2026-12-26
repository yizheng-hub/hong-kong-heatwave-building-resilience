# Revised heatwave resilience assessment

Run python -B revision/reproduce.py from the repository root with Python 3.11+, pandas and NumPy. This checks file hashes, recomputes four scores and BERI from eligible design-event aggregates and checks persistent low scores and changes in the weakest stage. Pairwise overlap averages all 28 event pairs. Stability tables use leave-one-event-out comparisons.

Source_data/Figure_source_data/stages207.csv contains 650 designs across eight events. R denotes residential designs and B commercial designs. The design key is pid, floor, slot and arm. Area and household weights are separate. B and B+dB are rated and reduced-capacity thermal deficits over requested hours H. DH32 and S are outage and restoration deficits over Hocc and hR respectively. Each stage uses 1/(1+D/1 K) with D in kelvin. A complete four_local score averages N, C, O and R. Missing scores remain missing.

scores.csv.gz in the same folder contains only use class, five model scores, DH32 and occupied outage hours for 215,610 eligible 2022 components, sorted without identifiers, geometry or population. The local analysis reads stock85.parquet when present.

For detailed tables install SciPy and run the following from the repository root. Scripts write derived tables next to the scripts.

    python -B revision/Research_analysis/BERI218/audit.py
    python -B revision/Research_analysis/BERI218/same_stage.py
    python -B revision/Research_analysis/Screening217/check.py
    python -B revision/Research_analysis/Screening217/verify.py

This release reproduces downstream analyses from simulation aggregates. Full solver replay, geographical joins, meter comparisons and document assembly require local archives. The local migration guide is LOCAL.md.

## EnergyPlus input replay

Use [REPLAY.md](REPLAY.md) for the portable solver entry, case inventory, input checks and output isolation. Full replay needs the local archives and the bundled Windows engine.
