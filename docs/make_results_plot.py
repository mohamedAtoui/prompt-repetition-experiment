"""Accuracy plot for the README.

Numbers are the preliminary run reported in README.md: Qwen2.5-1.5B, n=50.

    uv run --with matplotlib python docs/make_results_plot.py
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BENCHMARKS = ["ARC-Challenge", "OpenBookQA", "NameIndex"]
# baseline, repeat x2, repeat x3, options-first  (None = not run)
VALUES = {
    "baseline":      [22, 32, 2.0],
    "repeat x2":     [40, 36, 6.7],
    "repeat x3":     [44, 30, 8.0],
    "options-first": [26, 28, None],
}
# Significance of the best repetition variant vs baseline, from McNemar's test.
VERDICTS = ["p = 0.022", "p = 0.773", "not tested"]

THEMES = {
    "light": dict(surface="#fcfcfb", primary="#0b0b0b", secondary="#52514e", grid="#e3e2df",
                  ramp=["#bcd4f2", "#6ea4e2", "#1a5fa8"], other="#eb6834"),
    "dark": dict(surface="#1a1a19", primary="#ffffff", secondary="#c3c2b7", grid="#33322f",
                 ramp=["#2c4straight", "#3987e5", "#8fbdf0"], other="#d95926"),
}
THEMES["dark"]["ramp"] = ["#24405e", "#3987e5", "#9dc6f5"]


def render(theme: str, path: str) -> None:
    t = THEMES[theme]
    colors = dict(zip(["baseline", "repeat x2", "repeat x3"], t["ramp"], strict=True))
    colors["options-first"] = t["other"]

    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    fig.patch.set_facecolor(t["surface"])
    ax.set_facecolor(t["surface"])

    x = np.arange(len(BENCHMARKS))
    width = 0.20
    for i, (name, vals) in enumerate(VALUES.items()):
        offs = (i - 1.5) * width
        for j, v in enumerate(vals):
            if v is None:
                continue
            ax.bar(x[j] + offs, v, width * 0.9, color=colors[name],
                   zorder=3, label=name if j == 0 else None)
            ax.annotate(f"{v:g}", (x[j] + offs, v), xytext=(0, 4),
                        textcoords="offset points", ha="center", fontsize=8.5,
                        color=t["secondary"])

    ax.set_xticks(x)
    ax.set_xticklabels(BENCHMARKS, fontsize=11, color=t["primary"])
    ax.set_ylabel("accuracy (%)", fontsize=10, color=t["secondary"])
    ax.set_ylim(0, 56)
    ax.tick_params(colors=t["secondary"], labelsize=9)
    ax.yaxis.grid(True, color=t["grid"], lw=1, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(t["grid"])

    for j, verdict in enumerate(VERDICTS):
        ax.annotate(verdict, (x[j], 52), ha="center", fontsize=9,
                    color=t["primary"] if "0.022" in verdict else t["secondary"],
                    fontweight="bold" if "0.022" in verdict else "normal")

    ax.set_title("Repeating the prompt helps on ARC-Challenge, not on OpenBookQA",
                 fontsize=12.5, color=t["primary"], loc="left", pad=38, fontweight="bold")
    leg = ax.legend(loc="lower left", bbox_to_anchor=(0, 1.005), ncol=4, frameon=False,
                    fontsize=9.5, handletextpad=0.5, columnspacing=1.8, borderaxespad=0)
    for text in leg.get_texts():
        text.set_color(t["secondary"])

    ax.annotate("Qwen2.5-1.5B, n = 50 per benchmark. p-values are McNemar's test, "
                "best repetition variant vs baseline.",
                xy=(0, -0.16), xycoords="axes fraction", fontsize=8.5, color=t["secondary"])

    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=t["surface"])
    plt.close(fig)
    print("wrote", path)


if __name__ == "__main__":
    render("light", "docs/assets/results-light.png")
    render("dark", "docs/assets/results-dark.png")
