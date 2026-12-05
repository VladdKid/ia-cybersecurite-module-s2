import numpy as np
from style import *
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

rng = np.random.default_rng(42)
CHIFFRES = {}

# ------------------------------------------------------- f00 l'echelle du cours
fig, ax = newfig(10.2, 4.9)
ax.set_facecolor(PANEL)
steps = [
    (r"$\hat{y} = \mathrm{mode}\{h_1(x),\,\dots,\,h_T(x)\}$", "Forêt aléatoire",
     "« lequel ? » — déjà vu en séance 1", 1),
    (r"$\hat{y} = w\,x + b$", "Régression linéaire", "« combien ? »", 0),
    (r"$E = \frac{1}{n}\sum_i (y_i - \hat{y}_i)^2$", "Une erreur à minimiser",
     "la perte, dite « loss »", 0),
    (r"$w \leftarrow w - \alpha\,\partial E/\partial w$", "Descente de gradient",
     "un pas, puis un autre", 0),
    (r"$\hat{y} = w_1 x + w_2 x^2 + w_3 x^3$", "Polynôme", "la droite, mais pliée", 0),
    (r"$J = \sum_k \sum_{x \in C_k} \| x - \mu_k \|^2$", "K-means",
     "« qui va avec qui ? », sans étiquette", 0),
    (r"$a = \sigma(\sum_i w_i x_i + b)$", "Un neurone, puis les empiler",
     "la même droite, composée", 0),
]
top = 4.62
for i, (eq, name, sub, known) in enumerate(steps):
    c = GREEN if known else AMBER
    y = top - i * 0.63
    ax.add_patch(plt.Rectangle((1.15, y - 0.50), 11.15, 0.55, facecolor=PANEL2,
                               edgecolor=EDGE, lw=1.0, zorder=2))
    ax.add_patch(plt.Rectangle((0.30, y - 0.50), 0.72, 0.55, facecolor=c, edgecolor="none", zorder=3))
    ax.text(0.66, y - 0.225, str(i + 1), ha="center", va="center", fontsize=15,
            weight="bold", color=BG, zorder=4)
    ax.text(1.45, y - 0.225, eq, ha="left", va="center", fontsize=14.5, color=INK, zorder=4)
    ax.text(5.55, y - 0.225, name, ha="left", va="center", fontsize=11.8, color=INK,
            weight="bold", zorder=4)
    ax.text(8.35, y - 0.225, sub, ha="left", va="center", fontsize=10.6, color=INK2, zorder=4)
ax.annotate("", xy=(0.12, top - 4.15), xytext=(0.12, top + 0.06),
            arrowprops=dict(arrowstyle="-|>", color=INK2, lw=2.0))
ax.text(-0.02, top - 2.05, "complexité croissante", rotation=90, ha="center", va="center",
        fontsize=10.5, color=INK2)
ax.text(0.30, top + 0.22, "Sept équations, sept modèles", fontsize=17.5, weight="bold", color=INK)
ax.text(8.35, top + 0.245, "une seule ligne de plus à chaque fois", fontsize=11, color=INK2)
ax.text(5.55, top + 0.245, "vert = déjà fait", fontsize=10.2, color=GREEN)
ax.set_xlim(-0.25, 12.6); ax.set_ylim(0.05, 5.15); ax.axis("off")
save(fig, "f00_echelle.png")

# ------------------------------------------------------- f01 ou on en etait
fig, axs = newfig(9.6, 3.4, cols=3)
lab = [
    ("Supervisé : l'étiquette existe déjà",
     "un humain a rempli la colonne y\navant l'entraînement — séance 1", GREEN),
    ("Limite 1 : rien à étiqueter",
     "un profil jamais rencontré\nn'a pas de colonne « y »", AMBER),
    ("Limite 2 : « lequel ? » ≠ « combien ? »",
     "estimer un prix, un temps, une\nconsommation — et trier des milliers de lignes", BLUE),
]
a0 = axs[0]
g1 = rng.normal([-1.1, -.6], [.5, .45], (70, 2))
g2 = rng.normal([1.0, .75], [.5, .4], (34, 2))
a0.scatter(g1[:, 0], g1[:, 1], s=26, color=GREEN, alpha=.85)
a0.scatter(g2[:, 0], g2[:, 1], s=26, color=RED, alpha=.85)
a0.plot([-2, 2], [-1.15, 1.45], color=INK, lw=2.2)
a0.text(-1.98, 1.82, "classe A", fontsize=10.5, color=GREEN, weight="bold")
a0.text(1.98, 1.82, "classe B", fontsize=10.5, color=RED, weight="bold", ha="right")
a1 = axs[1]
a1.scatter(g1[:, 0], g1[:, 1], s=26, color=GREEN, alpha=.85)
unk = rng.uniform(-2, 2, (26, 2))
a1.scatter(unk[:, 0], unk[:, 1], s=30, facecolor="none", edgecolor=AMBER, lw=1.6)
a1.scatter([.30], [1.45], s=250, facecolor="none", edgecolor=AMBER, lw=2.4, zorder=5)
a1.text(.30, 1.45, "?", fontsize=15, color=AMBER, ha="center", va="center",
        weight="bold", zorder=6)
a1.plot([-2, 2], [-1.15, 1.45], color=INK2, lw=1.6, ls=":")
a2 = axs[2]
t = np.linspace(-2, 2, 60)
a2.plot(t, 1.1 * np.sin(1.6 * t) + .3, color=BLUE, lw=2.4)
a2.fill_between(t, 1.1 * np.sin(1.6 * t) + .3 - .35, 1.1 * np.sin(1.6 * t) + .3 + .35,
                color=BLUE, alpha=.18)
a2.set_ylim(-2.2, 2.2)
for a, (t1, t2, c) in zip(axs, lab):
    a.set_title(t1, fontsize=11, color=c, weight="bold", pad=9)
    a.set_xticks([]); a.set_yticks([]); a.grid(False)
    a.set_xlim(-2.2, 2.2); a.set_ylim(-2.2, 2.2)
    a.text(.5, .045, t2, transform=a.transAxes, ha="center", va="bottom",
           fontsize=9.8, color=INK2)
    for s in a.spines.values():
        s.set_visible(True); s.set_color(EDGE)
axs[0].set_ylabel("2 variables résumées")
fig.text(0.5, 0.012, "Séance 1 : classification supervisée.  Séance 2 : ce qu'une étiquette ne sait pas faire.",
         ha="center", fontsize=10.5, color=INK2)
save(fig, "f01_rappel.png")

# ------------------------------------------------- f10 probleme regression
fig, axs = newfig(9.6, 3.4, cols=3)
t = np.arange(1, 41)
axs[0].plot(t, 180 + 6.5 * t + rng.normal(0, 26, 40), color=BLUE, lw=1.9, marker="o", ms=3.4)
axs[0].set_title("Prix d'un appartement\n(en milliers d'euros)", fontsize=11.5, color=BLUE)
axs[1].plot(t, 28 + 11 * np.sin(t / 6) + rng.normal(0, 4, 40), color=GREEN, lw=1.9)
axs[1].set_title("Temps de trajet porte à porte\n(en minutes)", fontsize=11.5, color=GREEN)
axs[2].bar(t, rng.gamma(2.2, 6.0, 40), color=SAND, alpha=.9)
axs[2].set_title("Consommation d'un logement\n(kWh par jour)", fontsize=11.5, color=SAND)
for a in axs:
    a.set_xticks([]); a.set_yticks([])
    a.grid(True, alpha=.25)
fig.text(0.5, 0.015, "Sortie = un nombre continu, pas une classe.  Trois questions qu'un classifieur ne pose pas.",
         ha="center", fontsize=10.5, color=INK2)
save(fig, "f10_probleme_regression.png")

# ------------------------------------------------------------- f11 la droite
xx = np.linspace(25, 120, 100)
w0, b0 = 3.2, 90.0
yy = b0 + w0 * xx + rng.normal(0, 26, 100)
xs, ys = xx[:-1], yy[:-1]
CHIFFRES["droite"] = (w0, b0)
fig, ax = newfig(6.8, 3.9)
ax.scatter(xs, ys, s=34, color=INK2, alpha=.8, zorder=3, label="annonces observées")
ax.plot(xx, b0 + w0 * xx, color=GREEN, lw=2.6, zorder=4,
        label=r"$\hat{y} = 90 + 3{,}2\,x$")
x1t, x2t = 60, 100
y1t, y2t = b0 + w0 * x1t, b0 + w0 * x2t
ax.plot([x1t, x2t], [y1t, y1t], color=AMBER, lw=1.7, ls="--", zorder=5)
ax.plot([x2t, x2t], [y1t, y2t], color=AMBER, lw=1.7, ls="--", zorder=5)
ax.text(79, y1t + 6, "Δx = +40 m²", color=AMBER, fontsize=10.2, ha="center", va="bottom",
        zorder=7, bbox=dict(boxstyle="round,pad=0.18", fc=BG, ec="none", alpha=.75))
ax.text(x2t + 2.5, (y1t + y2t) / 2, "Δy = +128 k€", color=AMBER, fontsize=10.2,
        ha="left", va="center", zorder=7)
ax.text(x2t + 2.5, 205, "w = Δy ÷ Δx\n+3,2 k€ par m²", color=AMBER, fontsize=11,
        ha="left", va="center", weight="bold", zorder=7)
ax.plot(25, b0 + w0 * 25, marker="o", ms=10, color=AMBER, zorder=6)
ax.annotate("b = le biais : la base hors surface", xy=(26.5, b0 + w0 * 26 + 3),
            xytext=(34, 118), fontsize=10.4, color=AMBER, va="bottom", zorder=7,
            arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.3))
ax.set_ylim(60, 545)
ax.set_xlabel("x = surface en m² (une seule variable)")
ax.set_ylabel("y = prix demandé (k€)")
clean(ax, title=r"Étape 1 — $\hat{y} = w\,x + b$", legend=True)
ax.legend(loc="upper left", labelcolor=INK)
note(ax, "Deux paramètres seulement : w et b.")
save(fig, "f11_droite.png")

# ------------------------------------------------------------------ f12 perte
fig, axs = newfig(9.4, 3.6, cols=2)
cands = [(90, 3.2, GREEN, "choix retenu"), (230, 1.5, AMBER, "mauvais w"), (15, 4.4, BLUE, "mauvais b")]
a = axs[0]
a.scatter(xs, ys, s=26, color=INK2, alpha=.7)
for b_, w_, c_, lb in cands:
    a.plot(xs, b_ + w_ * xs, color=c_, lw=2.0, alpha=.9, label=lb)
for b_, w_, c_, lb in cands[:1]:
    for xi, yi in zip(xs[::9], ys[::9]):
        a.plot([xi, xi], [yi, b_ + w_ * xi], color=c_, lw=1.0, alpha=.7)
clean(a, xl="surface (m²)", yl="prix (k€)", title="Trois droites, trois modèles", legend=True)
b2 = axs[1]
b2.set_facecolor(PANEL)
mse_list = {}
for b_, w_, c_, lb in cands:
    e = np.mean((ys - (b_ + w_ * xs)) ** 2)
    mse_list[lb] = e
    b2.barh(lb, e, color=c_, height=.55)
    b2.text(e + 60, lb, f"MSE = {e:,.0f} k€²".replace(",", " "), va="center", fontsize=11, color=INK)
b2.set_xlim(0, max(mse_list.values()) * 1.5)
b2.grid(axis="y", alpha=.3)
b2.set_xlabel("moyenne des carrés des écarts (Mean Squared Error)")
clean(b2, title=r"Étape 2 — $E(w,b) = \frac{1}{n}\sum_i (y_i - \hat{y}_i)^2$")
CHIFFRES["mse"] = mse_list
save(fig, "f12_perte.png")

# ------------------------------------------------------------ f13 gradient
fig, axs = newfig(9.8, 3.5, cols=3)
w_g = np.linspace(-0.6, 2.8, 160); b_g = np.linspace(-2.0, 1.6, 160)
W, B = np.meshgrid(w_g, b_g)
Z = 0.9 * (W - 1.0) ** 2 + 2.6 * (B - 0.2) ** 2 + 0.55 * (W - 1.0) * (B - 0.2)
cfg = [(0.02, 22, "η = 0,02 — trop petit", "rampe,\nne finit jamais", AMBER),
       (0.24, 22, "η = 0,24 — bien réglé", "atteint le fond\nen quelques pas", GREEN),
       (1.15, 14, "η = 1,15 — trop grand", "rebondit,\nsort du cadre", RED)]
for a, (lr, nstep, cap, sub, c) in zip(axs, cfg):
    a.contourf(W, B, Z, levels=18, cmap="viridis", alpha=.55)
    a.contour(W, B, Z, levels=9, colors=EDGE, linewidths=.55, alpha=.9)
    wv, bv = 2.35, -1.55
    pts = [(wv, bv)]
    for _ in range(nstep):
        gw = 1.8 * (wv - 1.0) + 0.55 * (bv - 0.2)
        gb = 5.2 * (bv - 0.2) + 0.55 * (wv - 1.0)
        wv, bv = wv - lr * gw, bv - lr * gb
        pts.append((wv, bv))
    pts = np.array(pts)
    a.plot(pts[:, 0], pts[:, 1], color=c, lw=1.9, zorder=4)
    a.scatter(*pts[0], s=62, color=INK, zorder=6, marker="o", ec=c, lw=1.5, label="départ")
    a.scatter(*pts[-1], s=95, color=c, zorder=6, marker="*", label="dernier pas")
    a.scatter(1.0, 0.2, s=210, facecolor="none", edgecolor=INK2, lw=1.6,
              zorder=5, marker="s", label="minimum")
    a.set_xlim(-0.6, 2.8); a.set_ylim(-2.0, 1.6)
    a.set_title(cap, fontsize=11.5, color=c, weight="bold", pad=8)
    a.text(.5, .035, sub, transform=a.transAxes, ha="center", va="bottom",
           fontsize=9.3, color=INK2, zorder=8,
           bbox=dict(boxstyle="round,pad=0.28", fc=BG, ec="none", alpha=.9))
    a.set_xlabel("w (pente)"); a.set_ylabel("b (biais)")
    a.grid(False)
axs[0].legend(loc="upper left", labelcolor=INK, fontsize=8.4)
fig.text(0.5, 0.012, r"Descente de gradient :  $w \leftarrow w - \eta \cdot \partial E / \partial w$"
         "   ·   η = taille du pas (learning rate)   ·   surface d'erreur : schéma pédagogique.",
         ha="center", fontsize=10.2, color=INK2)
save(fig, "f13_gradient.png")

# ----------------------------------------------------- f14 regression/classe
fig, axs = newfig(9.4, 3.5, cols=2)
r14 = np.random.default_rng(14)
x1 = np.linspace(0, 10, 60)
y_cls = (x1 + r14.normal(0, 1.0, 60) > 5.5).astype(float)
pts = np.column_stack([x1, y_cls + r14.normal(0, .04, 60)])
colours = [GREEN if v == 0 else RED for v in y_cls]
a = axs[0]
a.axhspan(0, 1, color=INK2, alpha=.07)
a.axhspan(1, 2.05, color=RED, alpha=.10)
a.axhspan(-.6, 0, color=RED, alpha=.10)
a.scatter(pts[:, 0], pts[:, 1], s=30, c=colours, alpha=.9, zorder=3)
a.plot(x1, 0.02 + 0.19 * x1, color=AMBER, lw=2.4, zorder=4,
       label=r"droite $\hat{y} = w\,x + b$")
a.axhline(0.5, color=INK2, lw=1, ls=":", zorder=2)
a.text(10.35, 1.52, "au-dessus de 1 :\nrien ne vaut « 1,6 »", fontsize=9.8, color=RED,
       ha="left", va="center")
a.text(10.35, -.30, "en dessous de 0 :\n« −0,4 » n'existe pas", fontsize=9.8, color=RED,
       ha="left", va="center")
a.text(10.35, .25, "seule la bande\n0 … 1 a un sens", fontsize=9.8, color=INK2,
       ha="left", va="center")
a.set_xlim(-.5, 13.6)
a.set_ylim(-.6, 2.05)
clean(a, xl="x", yl="y ∈ {0 ; 1}", title="Régression sur du 0/1 : ça sort de l'échelle",
      legend=True)
a.legend(loc="upper left", labelcolor=INK)
b = axs[1]
b.scatter(pts[:, 0], pts[:, 1], s=30, c=colours, alpha=.9, zorder=3)
b.axvline(5.5, color=BLUE, lw=2.4, zorder=4)
b.fill_betweenx([-.6, 2.05], 5.5, 13.6, color=RED, alpha=.07)
b.text(6.1, -.35, "classe « oui »", color=RED, fontsize=10.2, va="center")
b.text(4.9, -.35, "classe « non »", color=GREEN, fontsize=10.2, ha="right", va="center")
b.text(10.35, 1.5, "on ne prédit plus\nun nombre : on range", fontsize=9.8, color=INK2,
       ha="left", va="center")
b.set_xlim(-.5, 13.6)
b.set_ylim(-.6, 2.05)
clean(b, xl="x", yl="", title="Classification : une frontière, pas une droite")
fig.text(0.5, 0.012, "Même donnée, deux questions : « combien ? » (régression) ou « lequel ? » (classification).",
         ha="center", fontsize=10.5, color=INK2)
save(fig, "f14_reg_vs_classif.png")

# ------------------------------------------------------------ f15 non lineaire
v = np.sort(rng.uniform(20, 140, 70))
Yc = 0.0040 * (v - 68) ** 2 + 4.3 + rng.normal(0, .55, 70)
fig, axs = newfig(9.6, 3.2, cols=3)
for a, deg, cap, c in zip(axs, [1, 3, 14],
                          ["deg. 1 — trop simple\n(sous-apprentissage)",
                           "deg. 3 — juste\n(généralise)",
                           "deg. 14 — trop malin\n(sur-apprentissage)"],
                          [BLUE, GREEN, RED]):
    a.scatter(v, Yc, s=26, color=INK2, alpha=.75, zorder=3)
    vp = np.linspace(20, 140, 400)
    cf = np.polyfit(v, Yc, deg)
    a.plot(vp, np.polyval(cf, vp), color=c, lw=2.3, zorder=4)
    a.scatter(v[8:36:6], Yc[8:36:6], s=52, facecolor="none", edgecolor=AMBER, lw=1.8, zorder=5)
    a.set_title(cap, fontsize=11, color=c)
    a.set_xlabel("vitesse (km/h)")
    a.grid(True, alpha=.3)
axs[0].set_ylabel("consommation\n(L / 100 km)")
fig.text(0.5, 0.012, "Anneaux orange = les mêmes points dans les trois panneaux : seul le modèle change. "
         "Un degré de trop et le bruit devient une règle.",
         ha="center", fontsize=10.5, color=INK2)
save(fig, "f15_non_lineaire.png")

# ------------------------------------------------------------------ f16 poids
feats = ["surface (m²)", "nb de pièces", "année de construction", "étage",
         "distance au centre (km)", "nb de photos de l'annonce"]
w_true = np.array([3.4, 1.3, 2.1, 0.5, -2.6, 0.02])
r2 = np.random.default_rng(5)
Xf = r2.normal(size=(400, 6))
yf = 250 + Xf @ w_true * 40 + np.random.default_rng(6).normal(0, 9, 400)
mdl = LinearRegression().fit((Xf - Xf.mean(0)) / Xf.std(0), (yf - yf.mean()) / yf.std())
wts = mdl.coef_
CHIFFRES["poids"] = dict(zip(feats, np.round(wts, 3)))
fig, axs = newfig(9.5, 3.5, cols=2)
a = axs[0]
order = np.argsort(np.abs(wts))
a.barh([feats[i] for i in order], wts[order],
       color=[RED if wts[i] < 0 else (AMBER if abs(wts[i]) < .1 else GREEN) for i in order],
       height=.62)
for i, k in enumerate(order):
    a.text(wts[k] + (.07 if wts[k] >= 0 else -0.07), i, f"{wts[k]:+.2f}",
           va="center", ha="left" if wts[k] >= 0 else "right", fontsize=10, color=INK)
a.axvline(0, color=INK2, lw=1.1)
a.set_xlim(wts.min() * 1.6, wts.max() * 1.6)
clean(a, xl=r"poids $w_j$ : effet sur le prix, variables centrées réduites",
      title=r"$\hat{y} = w_1x_1 + \cdots + w_6x_6 + b$")
b = axs[1]; b.set_facecolor(PANEL)
b.text(.04, .86, "Ce que le modèle a appris", fontsize=13, weight="bold", color=INK,
       transform=b.transAxes)
b.text(.04, .66, "« À surface égale, s'éloigner du centre fait baisser\n"
                 "le prix : le poids est négatif. »", fontsize=10.4, color=GREEN,
       transform=b.transAxes, va="top")
b.text(.04, .38, "« Le nombre de photos ne pèse presque rien :\n"
                 "il ne dit rien que la surface ne dise déjà. »",
       fontsize=10.4, color=AMBER, transform=b.transAxes, va="top")
b.text(.04, .13, "Un modèle linéaire est lisible :\nchaque w est une phrase.",
       fontsize=10.4, color=INK2, transform=b.transAxes, va="top")
b.set_xticks([]); b.set_yticks([]); b.grid(False)
for s in b.spines.values():
    s.set_visible(True); s.set_color(EDGE)
fig.text(0.5, 0.012, "Poids réellement appris par régression linéaire sur 400 annonces simulées "
         "à 6 variables réduites (scikit-learn).", ha="center", fontsize=10.2, color=INK2)
save(fig, "f16_poids.png")

# ---------------------------------------------------------------- f17 metrique
xt = np.linspace(25, 120, 90)
yt = 90 + 3.2 * xt + rng.normal(0, 34, 90)
m = make_pipeline(StandardScaler(), LinearRegression()).fit(xt.reshape(-1, 1), yt)
yp = m.predict(xt.reshape(-1, 1))
mse = np.mean((yt - yp) ** 2); rmse = np.sqrt(mse)
r2s = 1 - np.sum((yt - yp) ** 2) / np.sum((yt - yt.mean()) ** 2)
mae = np.mean(np.abs(yt - yp))
CHIFFRES["metriques"] = (round(mae, 1), round(rmse, 1), round(r2s, 3))
fig, axs = newfig(9.4, 3.4, cols=2)
axs[0].scatter(yt, yp, s=30, color=BLUE, alpha=.85)
lim = [min(yt.min(), yp.min()) - 12, max(yt.max(), yp.max()) + 12]
axs[0].plot(lim, lim, color=INK2, lw=1.4, ls="--", label="parfaite")
clean(axs[0], xl="prix vraiment demandé (k€)", yl="prix prédit (k€)",
      title="Prédit vs observé", legend=True)
axs[1].hist(yt - yp, bins=22, color=GREEN, alpha=.9)
axs[1].axvline(0, color=INK2, lw=1.2, ls="--")
clean(axs[1], xl="écart (résidu) en k€", yl="nombre d'annonces",
      title="Répartition des résidus")
fig.text(0.5, 0.012, f"MAE = {mae:.0f} k€   ·   RMSE = {rmse:.0f} k€   ·   "
         f"R² = {r2s:.2f}  (fraction de la variance expliquée)",
         ha="center", fontsize=11.5, color=AMBER)
save(fig, "f17_metrics.png")

print("\n--- chiffres à reporter dans le deck ---")
for k, v in CHIFFRES.items():
    print(k, ":", v)
