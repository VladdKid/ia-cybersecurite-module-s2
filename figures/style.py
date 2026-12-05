import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
import numpy as np

BG = "#13263B"
PANEL = "#172A40"
PANEL2 = "#1E3146"
EDGE = "#33465D"
INK = "#EDF2F8"
INK2 = "#A9BFD6"
GREEN = "#34B57F"
AMBER = "#E0A44C"
BLUE = "#7FB2E5"
SAND = "#DBC6AD"
RED = "#D9605A"
TEAL = "#4FBFB1"

rcParams.update({
    "figure.facecolor": PANEL,
    "axes.facecolor": BG,
    "savefig.facecolor": PANEL,
    "axes.edgecolor": EDGE,
    "axes.labelcolor": INK,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "text.color": INK,
    "grid.color": EDGE,
    "grid.linewidth": 0.6,
    "axes.grid": True,
    "grid.alpha": 0.45,
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "axes.titlesize": 15,
    "axes.titleweight": "bold",
    "axes.labelsize": 12,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "legend.frameon": False,
    "legend.fontsize": 10.5,
})

OUT = "C:/Users/grine/Documents/Qoder/2026-12-04/9a9595cc/figures/"


def newfig(w=6.6, h=3.7, cols=1, rows=1, fs=13):
    fig, ax = plt.subplots(rows, cols, figsize=(w, h), squeeze=False)
    fig.set_facecolor(PANEL)
    ax = ax.ravel()
    for a in ax:
        a.set_facecolor(BG)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            a.spines[s].set_color(EDGE)
    return fig, (ax if cols * rows > 1 else ax[0])


def _shrink(ax, obj, floor=8.0):
    """Réduit un titre d'axes jusqu'à ce qu'il tienne dans la largeur de l'axes."""
    fig = ax.figure
    for _ in range(30):
        fig.canvas.draw()
        rend = fig.canvas.get_renderer()
        w = obj.get_window_extent(renderer=rend).width
        if w <= ax.get_window_extent(renderer=rend).width * 1.06:
            return
        obj.set_fontsize(max(floor, obj.get_fontsize() - 0.6))
        if obj.get_fontsize() <= floor:
            return


def _fit_captions(fig):
    """Ancre les légendes de bas de page et les replit si elles dépassent la largeur."""
    import math
    import textwrap
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    limit = fig.get_size_inches()[0] * fig.dpi * 0.92
    nlines = 1
    found = False
    for t in fig.texts:
        if "\n" in t.get_text() or t.get_ha() != "center" or t.get_position()[1] > 0.06:
            continue
        found = True
        t.set_va("bottom")
        t.set_y(0.006)
        w = t.get_window_extent(renderer=rend).width
        if w <= limit:
            continue
        txt = t.get_text()
        n = max(2, math.ceil(w / limit))
        t.set_text("\n".join(textwrap.wrap(txt, int(len(txt) / n) + 1)))
        nlines = max(nlines, t.get_text().count("\n") + 1)
    return nlines, found


def save(fig, name, dpi=260):
    n, has = _fit_captions(fig)
    rect = [0, 0.045 + 0.048 * (n - 1), 1, 1] if has else None
    fig.tight_layout(pad=0.9, rect=rect)
    fig.savefig(OUT + name, dpi=dpi)
    plt.close(fig)
    print("wrote", name)


def clean(ax, xl="", yl="", title="", legend=False, grid=True):
    ax.set_xlabel(xl, labelpad=6)
    ax.set_ylabel(yl, labelpad=6)
    if title:
        ax.set_title(title, pad=10, color=INK)
        _shrink(ax, ax.title)
    ax.grid(grid)
    if legend:
        ax.legend(loc="best", labelcolor=INK)


def note(ax, txt, x=0.02, y=0.03, color=INK2, size=10.5):
    ax.text(x, y, txt, transform=ax.transAxes, fontsize=size, color=color, va="bottom")
