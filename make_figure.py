"""Draw figures/exam.png and fill the table in README.md from runs/long100.jsonl. Needs pandas and matplotlib."""
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ARMS = {"fixed": "the basic loop", "no-tenure": "never drops a piece", "uniform": "wider range of goal sizes, picked evenly",
        "adaptive": "wider range, leaning to solvable sizes", "adaptive-yield": "wider range, leaning to sizes that gave new pieces",
        "wipe-warrants": "forgets all but its library every 10 ticks", "wipe-destruct": "forgets everything every 10 ticks"}
INK, INK2, GRID, SURFACE, BLUE, GRAY = "#191919", "#666666", "#e3e3e3", "#ffffff", "#257de0", "#a8a8a8"


def load():
    d = pd.read_json(HERE / "runs/long100.jsonl", lines=True)
    d = d[d.tick >= 0].drop_duplicates(["arm", "seed", "tick"])     # 21 runs were saved twice, with equal rows
    return d.pivot_table(index=["arm", "seed"], columns="tick", values="comp")


def table(c):
    lines = ["| version | tick 0 | tick 10 | tick 100 | lowest and highest run at tick 100 |", "|---|---|---|---|---|"]
    for arm, name in ARMS.items():
        a = c.loc[arm]
        lines.append(f"| {name} | {a[0].mean():.1f} | {a[10].mean():.1f} | {a[100].mean():.1f} | {a[100].min():.0f} and {a[100].max():.0f} |")
    return lines


def draw(c):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8.6, 4.5), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    base = c.loc["fixed"]
    ax.fill_between(base.columns, base.min(), base.max(), color=BLUE, alpha=0.10, lw=0)
    for arm in ARMS:
        if arm != "fixed":
            ax.plot(c.columns, c.loc[arm].mean(), color=GRAY, lw=1.4, zorder=2)
    ax.plot(base.columns, base.mean(), color=BLUE, lw=2.4, zorder=3)
    ax.text(101.5, base[100].mean(), "the basic loop,\nmean of 12 runs", color=INK, fontsize=9.5, va="top")
    ax.text(101.5, c.loc["adaptive"][100].mean() + 0.1, "six variants", color=INK2, fontsize=9.5, va="bottom")
    ax.text(60, base[60].max() - 0.4, "best and worst run of the basic loop", color=INK2, fontsize=9, ha="center", va="top")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 24)
    ax.set_yticks(range(0, 25, 4))
    ax.set_xlabel("tick", color=INK2, fontsize=9.5)
    ax.set_ylabel("exam tasks within reach, of 24", color=INK2, fontsize=9.5)
    ax.text(0, 1.10, "It learns quickly, and then it stops", transform=ax.transAxes, fontsize=12.5, color=INK, weight="bold")
    ax.text(0, 1.035, "Exam score of a program that sets its own goals. The exam is never used to pick them.",
            transform=ax.transAxes, fontsize=9.5, color=INK2)
    (HERE / "figures").mkdir(exist_ok=True)
    fig.savefig(HERE / "figures/exam.png", dpi=170, facecolor=SURFACE, bbox_inches="tight")


def main():
    c = load()
    readme = HERE / "README.md"
    block = "<!-- begin:exam -->\n" + "\n".join(table(c)) + "\n<!-- end:exam -->"
    text, n = re.subn(r"<!-- begin:exam -->.*?<!-- end:exam -->", lambda _: block, readme.read_text(), flags=re.S)
    if n != 1:
        sys.exit("README.md needs one begin/end pair for exam")
    readme.write_text(text)
    draw(c)


if __name__ == "__main__":
    main()
