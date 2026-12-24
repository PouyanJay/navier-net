"""Shared look of the report's figures."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

INK, MUTED, RULE, FILL = "#1c2430", "#5b6675", "#d9dde3", "#d5dae1"
BLUE, ORANGE, PURPLE, RED, GREEN, GREY = "#2f6fb5", "#d9631e", "#7a4fb0", "#d1343f", "#2e8b6f", "#b3bac4"
R = "./paper/flow-reversal"
FIGS, EVID = f"{R}/figs", f"{R}/evidence"
plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "text.color": INK, "axes.labelcolor": INK,
    "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 3, "lines.linewidth": 1.4, "legend.frameon": False,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "axes.spines.top": False, "axes.spines.right": False,
})
# two hues through a neutral grey: signed fields
DIVERGING = LinearSegmentedColormap.from_list("bgr", ["#14427a", "#2f6fb5", "#9dbfe3", "#e9ebee", "#f0b08c", "#d9631e", "#8c3209"])
SEQ_BLUE = LinearSegmentedColormap.from_list("sb", ["#f4f7fb", "#b7d0ea", "#5e97d1", "#2f6fb5", "#143f73"])
SEQ_WARM = LinearSegmentedColormap.from_list("sw", ["#fbf6ee", "#f6d9a8", "#f0a868", "#d9631e", "#7f2d08"])
SEQ_PURPLE = LinearSegmentedColormap.from_list("sp", ["#f7f5fb", "#d2c4ea", "#a487d3", "#7a4fb0", "#432368"])


def frame_time_ms(k):
    return 0.5 * (k - 1)


def save(fig, name):
    fig.savefig(f"{FIGS}/{name}.pdf", dpi=600); fig.savefig(f"{FIGS}/{name}.png", dpi=300); plt.close(fig)
    print("saved", name)
