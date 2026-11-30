"""Fig. 3 - Accuracy vs. power trade-off on Jetson Nano (bubble area ~ RTF).

All numbers come from one benchmark session (benchmark_variants.py, MAXN,
jetson_clocks, ONNX Runtime CUDA EP, 11,005 test clips). Edit DATA and re-run:

    python plot_fig3_power_accuracy.py   ->  fig3_power_accuracy.pdf / .png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# name: (power W, accuracy %, RTF, marker, role)
# TODO(before submission): ResNet18 / MobileNetV2 accuracies are from the original
# (Mixup-label-bug) training - update after retraining with the fixed code.
DATA = {
    "AST (Teacher)":        (7.44, 98.14, 0.246, "o", "baseline"),
    "ResNet18":             (6.36, 94.91, 0.041, "s", "baseline"),
    "MobileNetV2":          (6.77, 95.65, 0.011, "^", "baseline"),
    "QANet-Lite (Scratch)": (6.08, 96.07, 0.010, "D", "ours_s"),
    "QANet-Lite (KD)":      (6.04, 96.87, 0.010, "*", "ours_kd"),
}

# Colours: ours = two validated categorical slots; baselines = neutral ink,
# told apart by marker shape and a direct label (never by colour alone).
COLOR = {"ours_kd": "#257de0", "ours_s": "#f47230", "baseline": "#6b6b6b"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

def area(rtf):                       # marker area grows with RTF (slower = bigger)
    return 60 + 2600 * rtf

LABEL_OFFSET = {                     # (dx, dy) in points, hand-tuned to avoid overlaps
    "AST (Teacher)":        (-10, -18),
    "ResNet18":             (10, -4),
    "MobileNetV2":          (10, -4),
    "QANet-Lite (Scratch)": (12, -10),
    "QANet-Lite (KD)":      (12, 4),
}

plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans",
                     "axes.edgecolor": "#bdbdbd", "axes.linewidth": 0.8})
fig, ax = plt.subplots(figsize=(5.0, 3.6), dpi=300)

# low-power region that holds both QANet-Lite variants
ax.axvspan(5.9, 6.2, color="#257de0", alpha=0.07, lw=0, zorder=0)
ax.text(5.915, 98.45, "Ideal edge\ndeployment zone", fontsize=7.5, color="#1d5fa8",
        style="italic", va="top", fontweight="bold")

for name, (p, acc, rtf, mk, role) in DATA.items():
    size = area(rtf) * (2.2 if mk == "*" else 1.0)          # stars read small
    ax.scatter(p, acc, s=size, marker=mk, color=COLOR[role],
               alpha=0.85 if role == "baseline" else 1.0,
               edgecolor="white", linewidth=1.2, zorder=3)
    dx, dy = LABEL_OFFSET[name]
    ax.annotate(name, (p, acc), xytext=(dx, dy), textcoords="offset points",
                fontsize=8, color=TEXT, va="center",
                fontweight="bold" if role == "ours_kd" else "normal",
                ha="right" if dx < 0 else "left")

ax.set_xlim(5.85, 7.75)
ax.set_ylim(94.4, 98.6)
ax.set_xlabel("Average power consumption (W)  ↓", color=TEXT)
ax.set_ylabel("Accuracy (%)  ↑", color=TEXT)
ax.set_title("Accuracy vs. power on Jetson Nano", fontsize=10, color=TEXT, pad=8)
ax.grid(True, color=GRID, lw=0.6, zorder=0)
ax.tick_params(colors=TEXT2, labelsize=8)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)

# size legend for RTF
handles = [Line2D([], [], marker="o", ls="", markerfacecolor="none",
                  markeredgecolor=TEXT2, markersize=(area(r)) ** 0.5 / 1.25,
                  label=f"RTF = {r:.3f}") for r in (0.010, 0.041, 0.246)]
leg = ax.legend(handles=handles, title="Bubble size = RTF", loc="lower right",
                fontsize=7, title_fontsize=7.5, frameon=True, labelspacing=1.3,
                borderpad=0.9, handletextpad=1.2)
leg.get_frame().set_edgecolor("#d0d0d0")

fig.tight_layout()
fig.savefig("fig3_power_accuracy.pdf", bbox_inches="tight")
fig.savefig("fig3_power_accuracy.png", bbox_inches="tight", dpi=300)
print("saved fig3_power_accuracy.pdf / .png")
