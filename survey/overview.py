"""Draw the survey's examples of design decisions and independent acceptance."""
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon

out = Path(__file__).resolve().parent / "figures"
colors = json.loads((out / "paper-palette.yaml").read_text())["semantic"]
ink, muted, neutral, stroke, accent, white = (
    colors[key] for key in ("ink", "muted", "neutral", "stroke", "accent", "canvas"))
mpl.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none",
                     "pdf.fonttype": 42, "svg.hashsalt": "overview", "savefig.bbox": None})
fig = plt.figure(figsize=(160 / 25.4, 108 / 25.4), facecolor=white)
ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 454), ylim=(306, 0))
ax.axis("off")


def label(x, y, value, color=ink, size=8.5, bold=False, center=False, clear=False):
    ax.text(x, y, value, ha="center" if center else "left", va="center", color=color,
            weight="bold" if bold else "normal", fontsize=size, zorder=5,
            bbox=dict(facecolor=white, edgecolor="none", pad=2.5) if clear else None)


def path(*points, color=stroke, width=.8, feedback=False):
    ax.plot(*zip(*points), color=color, lw=width, linestyle=(0, (3, 2)) if feedback else "-",
            solid_capstyle="butt", solid_joinstyle="round")


def box(x, y, w, h, color=stroke):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=3",
                               facecolor=white, edgecolor=color, lw=1))


def arrow(*points, color=ink, feedback=False):
    x, y = points[-1]
    x0, y0 = points[-2]
    dx = (x > x0) - (x < x0)
    dy = (y > y0) - (y < y0)
    back = (x - 5 * dx, y - 5 * dy)
    path(*points[:-1], (x - 4 * dx, y - 4 * dy), color=color, width=1.1, feedback=feedback)
    corners = [(back[0] + s * dy, back[1] - s * dx) for s in (2.6, -2.6)]
    ax.add_patch(Polygon([(x, y), *corners], color=color, lw=0))


box(4, 3, 446, 34)
label(13, 14, "Human specification", size=10, bold=True)
label(13, 27, "Defines the task and permitted edits", muted, 8)
path((177, 9), (177, 31))
label(190, 14, "Fixed requirements", bold=True)
label(190, 27, "Behavior, timing, operating conditions and error limits", muted, 8)
arrow((36, 37), (36, 61))
arrow((442, 37), (442, 273), (419, 273), color=muted)

box(4, 62, 115, 131)
label(13, 76, "Agent decisions", size=10, bold=True)
for y, title, detail in (
        (97, "Coordinator", "Choose a candidate"),
        (129, "Optimizer or tool", "Choose the next edit"),
        (161, "Memory and budget", "Save, resume or stop")):
    path((13, y - 11), (110, y - 11))
    label(13, y, title, bold=True)
    label(13, y + 13, detail, muted, 8)

label(138, 49, "Editable design", muted, 8.5, bold=True)
label(314, 49, "Visible reports", accent, 8.5, bold=True)
for y, title, left, right, tool, first, second in (
        (62, "Digital", ("RTL", "Synthesis"), ("Placement", "Routing"),
         "Simulation + STA", "Signal traces", "Setup and hold slack"),
        (135, "Analog", ("Topology", "Sizing"), ("Layout", "Extraction"),
         "SPICE after PEX", "Gain and offset", "Stability margins")):
    box(138, y, 157, 58)
    label(148, y + 12, title, size=10, bold=True)
    for i, (before, after) in enumerate(zip(left, right)):
        label(148, y + 30 + i * 14, before, muted)
        label(228, y + 30 + i * 14, after, muted)
    arrow((195, y + 37), (218, y + 37))
    arrow((120, y + 29), (137, y + 29))
    arrow((296, y + 29), (313, y + 29))
    box(314, y, 101, 58)
    label(322, y + 12, tool, bold=True)
    label(322, y + 30, first, muted, 8)
    label(322, y + 44, second, muted, 8)
path((415, 164), (427, 164), color=accent, width=1.1, feedback=True)
arrow((415, 91), (427, 91), (427, 210), (91, 210), (91, 194), color=accent, feedback=True)
label(259, 210, "Feedback guides the next decision", accent, bold=True, center=True, clear=True)
arrow((36, 193), (36, 247))
path((59, 230), (415, 230), color=neutral)
label(237, 230, "No edits after submission", muted, 8, True, True, True)
box(4, 248, 115, 52, accent)
label(13, 260, "Submission", bold=True)
label(13, 275, "Select and freeze", muted)
label(13, 288, "one design version", muted)
arrow((120, 274), (137, 274))
box(138, 248, 280, 52)
label(148, 260, "Independent verification", size=10, bold=True)
label(148, 275, "Check the frozen design against the original requirements.", muted)
label(148, 288, "Hidden test results never return to the agent.", muted)

for ext in ("pdf", "svg", "png"):
    fig.savefig(out / ("overview." + ext), dpi=381)
plt.close(fig)
