"""Charts for the README, written by `python -m kalshi_weather.evaluate`."""
import numpy as np

from .brackets import bracket_probability

INK = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
# Color follows the forecast, in every chart. Three checked hues plus neutral gray.
SERIES = {
    "With NWS forecast (v3)": "#257de0",
    "Original 2024 model": "#f47230",
    "NWS GFS MOS alone": "#00b894",
    "History only (v2)": "#9a9a9a",
}
DOTPLOT = list(SERIES)                     # the four forecasts the dot plot compares
SHORT = {"nyc": "New York", "mia": "Miami", "chi": "Chicago", "aus": "Austin"}


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    family = "Inter" if any("Inter" in f.name for f in font_manager.fontManager.ttflist) else "DejaVu Sans"
    plt.rcParams.update({
        "font.family": family, "font.size": 10, "text.color": INK,
        "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.titlecolor": INK,
        "axes.titleweight": "semibold", "axes.titlesize": 11, "axes.titlelocation": "left",
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "figure.facecolor": "white", "savefig.facecolor": "white",
    })
    return plt


def _year_to_show(index):
    last = index.year.max()
    return last if (index.year == last).sum() >= 300 else last - 1


def backtest_grid(runs, main, path):
    """2x2 small multiples: actual high vs. forecasts for the latest full test year."""
    plt = _style()
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.6), dpi=160, sharey=True)
    for ax, (key, (index, actual, preds)) in zip(axes.flat, runs.items()):
        year = _year_to_show(index)
        m = index.year == year
        ax.plot(index[m], actual[m], color=INK, lw=1.1, label="Actual high")
        ax.plot(index[m], preds[main][m], color=SERIES.get(main, "#257de0"), lw=1.2, label=main)
        if "Original 2024 model" in preds:
            ax.plot(index[m], preds["Original 2024 model"][m], color=SERIES["Original 2024 model"],
                    lw=2, ls=(0, (4, 2)), label="Original 2024 model")
        mae = np.abs(preds[main][m] - actual[m]).mean()
        ax.set_title(f"{SHORT[key]}  ·  {year}", pad=6)
        ax.text(0.99, 0.04, f"avg error {mae:.1f}°F", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=9, color=MUTED)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_ylim(-5, 110)
        ax.xaxis.set_major_locator(plt.matplotlib.dates.MonthLocator(bymonth=[1, 4, 7, 10]))
        ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%b"))
    for ax in axes[:, 0]:
        ax.set_ylabel("Daily high (°F)")
    fig.tight_layout(rect=(0, 0, 1, 0.9), h_pad=2.0)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.suptitle("Out-of-sample forecasts: the model never saw these years", x=0.012, y=0.985,
                 ha="left", fontsize=13, fontweight="semibold")
    fig.legend(handles, labels, loc="upper left", ncol=3, frameon=False, fontsize=10,
               bbox_to_anchor=(0.005, 0.955))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def error_dotplot(results, path):
    """One row per city, one dot per forecast: average error on the test years."""
    plt = _style()
    keys = list(results)
    fig, ax = plt.subplots(figsize=(9, 3.6), dpi=160)
    names = [n for n in DOTPLOT if n in results[keys[0]][0]]
    main = results[keys[0]][1]["main"]
    for i, key in enumerate(keys):
        rows = results[key][0]
        y = len(keys) - 1 - i
        vals = [rows[n]["MAE (F)"] for n in names]
        ax.plot([min(vals), max(vals)], [y, y], color=GRID, lw=2, zorder=1)
        for n in names:
            v = rows[n]["MAE (F)"]
            ax.scatter(v, y, s=90, color=SERIES[n], edgecolor="white", linewidth=2, zorder=3,
                       label=n if i == 0 else None)
        best = rows[main]["MAE (F)"]
        ax.annotate(f"{best:.1f}", (best, y), xytext=(0, 9), textcoords="offset points",
                    ha="center", fontsize=9, color=INK, fontweight="semibold")
        if "Original 2024 model" in rows:
            v1 = rows["Original 2024 model"]["MAE (F)"]
            ax.annotate(f"{v1:.1f}", (v1, y), xytext=(0, 9), textcoords="offset points",
                        ha="center", fontsize=9, color=MUTED)
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels([SHORT[k] for k in reversed(keys)], fontsize=10, color=INK)
    ax.set_ylim(-0.6, len(keys) - 0.3)
    ax.set_xlim(0, None)
    ax.set_xlabel("Average forecast error, 2020 to today (°F, lower is better)")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=4, frameon=False,
              fontsize=9, handletextpad=0.3, columnspacing=1.4)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def bracket_example(day, mu, sigma, actual, city_name, path, width=2, span=8):
    """The model's chance for each 2-degree bracket on one test day."""
    plt = _style()
    start = int(np.floor((mu - span * width / 2) / width) * width)
    lows = [start + width * k for k in range(span)]
    probs = [bracket_probability(lo, lo + width - 1, mu, sigma) for lo in lows]
    below = bracket_probability(None, lows[0] - 1, mu, sigma)
    above = bracket_probability(lows[-1] + width, None, mu, sigma)
    labels = [f"≤{lows[0] - 1}°"] + [f"{lo}–{lo + width - 1}°" for lo in lows] + [f"≥{lows[-1] + width}°"]
    values = [below] + probs + [above]
    hit = [(actual <= lows[0] - 1)] + [lo <= actual <= lo + width - 1 for lo in lows] + [actual >= lows[-1] + width]

    fig, ax = plt.subplots(figsize=(10, 3.6), dpi=160)
    colors = ["#1757ac" if h else "#9dc8f7" for h in hit]
    bars = ax.bar(range(len(values)), values, color=colors, width=0.8, edgecolor="white", linewidth=2)
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.006, f"{v:.0%}", ha="center", va="bottom",
                fontsize=9, color=INK)
    i_hit = hit.index(True)
    top = values[i_hit] + max(values) * 0.12
    ax.annotate(f"Actual high: {actual:.0f}°F", (i_hit, top), xytext=(0, 18),
                textcoords="offset points", ha="center", fontsize=9, fontweight="semibold",
                color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=1))
    ax.set_xticks(range(len(values)))
    ax.set_xticklabels(labels)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_ylim(0, max(values) * 1.5)
    ax.set_title(f"{city_name}, {day:%b %d, %Y}: forecast {mu:.1f}°F ± {sigma:.1f}°F, "
                 "as a chance for each Kalshi-style bracket", pad=8)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
