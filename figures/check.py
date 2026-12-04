import style
from style import plt

_orig = style.save

def save(fig, name, dpi=260):
    n = style._fit_captions(fig)
    rect = [0, 0.055 + 0.048 * (n - 1), 1, 1] if n > 1 else None
    fig.tight_layout(pad=0.9, rect=rect)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    fb = fig.bbox
    bad = []
    for t in fig.texts:
        w = t.get_window_extent(renderer=rend)
        if w.x0 < -2 or w.x1 > fb.width + 2 or w.y1 > fb.height + 2:
            bad.append(("figtext", t.get_text()[:40], round(w.x0), round(w.x1), round(w.y1)))
    for ax in fig.axes:
        for t in list(ax.texts) + [ax.title, ax.xaxis.label, ax.yaxis.label]:
            if not t.get_text().strip():
                continue
            w = t.get_window_extent(renderer=rend)
            if w.x0 < -2 or w.x1 > fb.width + 2 or w.y0 < -2 or w.y1 > fb.height + 2:
                bad.append(("ax", t.get_text()[:40], round(w.x0), round(w.x1), round(w.y1)))
    _orig(fig, name, dpi)
    if bad:
        print("OVERFLOW", name)
        for b in bad:
            print("   ", b)

style.save = save
import sys
for m in sys.argv[1:]:
    __import__(m)
