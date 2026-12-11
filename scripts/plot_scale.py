"""Render the public SRAM latency figure. Optional dependency matplotlib."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator

ROOT = Path(__file__).resolve().parents[1]
records = json.loads((ROOT / "benchmarks/gpu-scale.json").read_text())["records"]
cases = [row for row in records if row["case"] == "sram"]
cpu = [row for row in cases if row["lanes"] == row["cpu_lanes"]]
if len(cases) != 21 or len(cpu) != 13 or records[-1]["case"] != "finish":
    raise ValueError("expected the complete default GPU scale benchmark")

ink, slate, copper, sea = "#122D43", "#516477", "#B74717", "#007564"
fig, ax = plt.subplots(figsize=(11.5, 5.45))
fig.subplots_adjust(left=0.107, right=0.963, top=0.766, bottom=0.204)
fig.text(
    0.041,
    0.895,
    "How batch size affects SRAM simulation time",
    size=20,
    color=ink,
    weight="bold",
)
fig.text(
    0.042,
    0.823,
    "Independent Level 1 cells   /   12 cycles per cell   /   Median warm call, including transfers",
    size=12,
    color=slate,
)
ax.set_xscale("log", base=2)
ax.set_yscale("log")
ax.set_xlim(0.82, 1.34e6)
ax.set_ylim(0.60, 1600)
ax.set_xticks(
    [1, 16, 256, 4096, 65536, 1048576],
    ["1", "16", "256", "4,096", "65,536", "1,048,576"],
)
ax.set_yticks([1, 10, 100, 1000], ["1 ms", "10 ms", "100 ms", "1 s"])
ax.yaxis.set_minor_locator(NullLocator())
ax.tick_params(axis="both", length=0, pad=8, colors=slate, labelsize=11)
for spine in ax.spines.values():
    spine.set_visible(False)
ax.grid(axis="y", color="#D9E2E8", lw=0.9)
for points, field, color in [(cpu, "cpu_ms", copper), (cases, "cuda_ms", sea)]:
    ax.plot(
        [r["lanes"] for r in points],
        [r[field] for r in points],
        marker="o",
        ms=6,
        color=color,
        lw=2.6,
        mec="white",
        mew=0.8,
    )
ax.text(
    4.2,
    230,
    "CPU  /  OpenCL, up to 4 threads",
    color=copper,
    fontsize=11,
    weight="bold",
)
ax.text(
    300, 4.2, "GPU  /  A100 80 GB", color=sea, fontsize=11, weight="bold", ha="center"
)
ax.text(
    5700, 600, f"{cpu[-1]['cpu_ms']:.1f} ms", color=copper, fontsize=11, weight="bold"
)
ax.text(
    8600,
    6.2,
    f"{cpu[-1]['cuda_ms']:.1f} ms",
    color=sea,
    fontsize=11,
    weight="bold",
    ha="center",
)
ax.text(
    660000,
    670,
    f"{cases[-1]['cuda_ms']:.1f} ms",
    color=sea,
    fontsize=11,
    weight="bold",
    ha="right",
)
fig.text(
    0.042,
    0.049,
    "Cells per batch on a log scale. Above 4,096 cells, CPU checks sample 1,024 lanes and omit a speed ratio.",
    fontsize=10.8,
    color=slate,
)
fig.savefig(ROOT / "docs/scale.png", dpi=160, facecolor="white")
