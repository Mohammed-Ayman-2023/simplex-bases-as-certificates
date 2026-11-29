"""plotstyle.py -- one consistent, print-friendly style for all report figures.
Categorical colours are used in a FIXED order (slot 1 = blue, 2 = orange, ...);
an entity keeps its colour in every figure."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4",
          "#008300", "#6250d6", "#e34948"]
TEXT, TEXT2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3de", "#fcfcfb"

# fixed entity -> colour map used across ALL figures
COLOR = {"RSM (LU+eta)": SERIES[0], "RSM (explicit $B^{-1}$)": SERIES[6],
         "RSM (PFI)": SERIES[2], "Tableau": SERIES[1], "HiGHS dual simplex": SERIES[3],
         "HiGHS IPM": SERIES[4],
         "Dantzig": SERIES[0], "Bland": SERIES[1], "Steepest edge": SERIES[2],
         "HiGHS (no presolve)": SERIES[3]}

plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.titlesize": 9,
    "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 2.0, "lines.markersize": 5, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.dpi": 200, "figure.dpi": 120,
    "mathtext.fontset": "cm",
})
