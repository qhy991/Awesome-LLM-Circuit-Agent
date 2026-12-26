"""Draw the survey's RTL trace and the first comparator case in AMS-LayoutBench."""
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle

out = Path(__file__).resolve().parent / "figures"
palette = json.loads((out / "paper-palette.yaml").read_text())["semantic"]
ink, muted, neutral, stroke, accent, warning, white = (
    palette[key] for key in ("ink", "muted", "neutral", "stroke", "accent", "warning", "canvas"))
mpl.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none",
                     "pdf.fonttype": 42, "svg.hashsalt": "framework", "savefig.bbox": None})
fig = plt.figure(figsize=(160 / 25.4, 88 / 25.4), facecolor=white)
ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 454), ylim=(250, 0))
ax.axis("off")


def label(x, y, value, color=ink, size=8.5, bold=False, center=False):
    ax.text(x, y, value, ha="center" if center else "left", va="center", color=color,
            weight="bold" if bold else "normal", fontsize=size, zorder=5)


def line(x, y, xend, yend, color=stroke, width=.8):
    ax.plot([x, xend], [y, yend], color=color, lw=width, solid_capstyle="butt")


def module(left, right, title, detail, border=stroke):
    ax.add_patch(FancyBboxPatch((left, 23), right - left, 32,
                               boxstyle="round,pad=0,rounding_size=3",
                               facecolor=white, edgecolor=border, lw=1))
    mid = (left + right) / 2
    label(mid, 33, title, bold=True, center=True)
    label(mid, 45, detail, muted, 8, center=True)


def arrow(start, end):
    line(start, 39, end - 4, 39, ink, 1.1)
    ax.add_patch(Polygon([(end - 5, 36.5), (end, 39), (end - 5, 41.5)], color=ink, lw=0))


label(4, 10, "Agent search", size=10, bold=True)
label(269, 10, "Independent acceptance", size=10, bold=True)
module(4, 71, "Agent", "Edit design")
module(86, 155, "EDA tools", "Run checks")
module(170, 254, "Submission", "Freeze one design", accent)
module(269, 358, "Verifier", "Test frozen design")
module(373, 450, "Decision", "Pass or fail")
for start, end in ((71, 86), (155, 170), (254, 269), (358, 373)):
    arrow(start + 1, end - 1)
ax.plot([120, 120, 38, 38], [55, 69, 69, 59], linestyle=(0, (3, 2)), lw=1.1, color=accent)
ax.add_patch(Polygon([(35.5, 61), (38, 56), (40.5, 61)], color=accent, lw=0))
label(79, 69, "Feedback", accent, 8, True, True)
ax.texts[-1].set_bbox(dict(facecolor=white, edgecolor="none", pad=2))
label(269, 69, "The verdict stays hidden during search.", muted, 8)
line(4, 84, 450, 84, neutral)
line(4, 163, 450, 163)
line(227, 95, 227, 154)
line(227, 175, 227, 242)

label(4, 98, "Digital", bold=True)
label(48, 98, "RTL with no stalls", muted)
label(240, 98, "Same RTL", bold=True)
label(299, 98, "Stall on the second edge", muted)

for left, stalled in ((4, False), (240, True)):
    label(left, 121, "Ready", muted, 8)
    label(left, 143, "Received", muted, 8)
    x = left + 52
    step = 29
    for index in range(5):
        line(x + step * index, 110, x + step * index, 151)
    if stalled:
        ax.add_patch(Rectangle((x + step, 110), step, 41, color=warning, alpha=.09, lw=0))
        ax.plot([x, x + step, x + step, x + 2 * step, x + 2 * step, x + 4 * step],
                [115, 115, 127, 127, 115, 115], lw=1.4, color=ink)
    else:
        line(x, 115, x + 4 * step, 115, ink, 1.4)
    for i, symbol in enumerate("A–C–" if stalled else "ABC–"):
        color = warning if stalled and i == 1 else muted if symbol == "–" else ink
        label(x + step * (i + .5), 143, symbol, color, bold=True, center=True)
label(429, 143, "B lost", warning, 8, True, True)
label(193, 143, "Pass", accent, 8, True, True)

label(4, 177, "Analog", bold=True)
label(48, 177, "Comparator, 241 agent tests", muted)
label(240, 177, "Same layout", bold=True)
label(309, 177, "Local mismatch at 3.12 V", muted)
for left, value, color, caption in ((4, .825, accent, "Max. absolute offset   0.825 mV"),
                                    (240, 1.127, warning, "Absolute offset   1.127 mV")):
    start = left + 4
    limit = start + 153
    label(left, 196, caption, color, bold=True)
    line(start + value * 153, 216, start + 153 * 1.25, 216, stroke, 1.2)
    ax.add_patch(Rectangle((start, 212.5), value * 153, 7, color=color, lw=0))
    line(limit, 206, limit, 225, ink, 1.1)
    label(limit, 235, "1 mV limit", muted, 8, center=True)
    label(start, 235, "0", muted, 8, center=True)

for ext in ("pdf", "svg", "png"):
    fig.savefig(out / ("framework." + ext), dpi=381)
plt.close(fig)
