"""Mean daily load profiles during two Hong Kong heatwaves."""
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

root = Path(__file__).resolve().parents[1]
data = pd.read_csv(root / "result/figure_source_data/housing_profiles.csv")
out = root / "output/figures/beri"
out.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 10, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .65,
                     "xtick.major.width": .6, "ytick.major.width": .6, "axes.axisbelow": True})
fig, axes = plt.subplots(2, 3, figsize=(7.9, 4.7), sharex=True, sharey=True)
fig.subplots_adjust(left=.08, right=.98, top=.94, bottom=.19, hspace=.30, wspace=.12)
for i, year in enumerate([2022, 2023]):
    for j, feeder in enumerate(["T3–4", "T8–14", "P–S"]):
        ax = axes[i, j]
        sub = data[(data.year == year) & (data.feeder == feeder)]
        if sub.hour.tolist() != list(range(24)):
            raise ValueError("Expected one mean per hour")
        ax.set_title(f"({'abcdef'[3*i+j]}) {feeder}, {year}", loc="left", weight="bold", fontsize=11, pad=5)
        ax.grid(axis="y", color="#e5e5e5", lw=.55)
        ax.plot(sub.hour, sub.measured, color="#5798CE", lw=1.65, label="Measured")
        ax.plot(sub.hour, sub.simulated, color="#EB7455", ls="--", lw=1.65, label="Simulated")
        ax.set(xlim=(-.15,23.15), ylim=(0,2), xticks=[0, 4, 8, 12, 16, 20, 23],
               yticks=[0,.5,1,1.5,2])
fig.text(.53, .085, "Hour of day (HKT)", ha="center")
fig.text(.005, .57, "Hourly load / event mean", va="center", rotation=90)
fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=2, loc="lower center",
           frameon=False, bbox_to_anchor=(.5,-.005))
for ext in ("png", "pdf"):
    fig.savefig(out / f"S25.{ext}", dpi=600, bbox_inches="tight", pad_inches=.06)
