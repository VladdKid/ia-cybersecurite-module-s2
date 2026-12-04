import numpy as np
from style import *
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

rng = np.random.default_rng(42)

# ---------------------------------------------------------------- f00 ladder
fig, ax = newfig(10.2, 4.9)
ax.set_facecolor(PANEL)
steps = [
    (r"$\hat{y} = w\,x + b$", "Régression linéaire", "« combien ? »", 0),
    (r"$E = \frac{1}{n}\sum_i (y_i - \hat{y}_i)^2$", "Une erreur à minimiser", "apprendre = descendre", 0),
    (r"$p = \sigma(w\,x + b)$", "Classification", "« lequel ? » — séance 1", 1),
    (r"$h = \sigma(W_1 x + b_1)$", "Couche cachée", "deux équations composées", 0),
    (r"$J = \sum_k \sum_{x \in C_k} \| x - \mu_k \|^2$", "Clustering (k-means)", "« qui va avec qui ? », sans étiquette", 0),
    (r"$\hat{x} = f(g(x))$", "Autoencodeur", "compresser puis reconstruire", 0),
    (r"$a(x) = \| x - \hat{x} \|^2$", "Détection d'anomalie", "le résidu devient l'alerte", 0),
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
    ("Supervisé : on avait les étiquettes",
     "chaque ligne porte déjà « benin »\nou « phishing » → frontière apprise", GREEN),
    ("Limite 1 : rien à étiqueter",
     "une attaque jamais vue\nn'a pas de colonne « y »", AMBER),
    ("Limite 2 : « lequel ? » ≠ « combien ? »",
     "grader un risque, estimer un volume,\ntrier 4 000 alertes", BLUE),
]
a0 = axs[0]
ben = rng.normal([-1.1, -.6], [.5, .45], (70, 2))
phi = rng.normal([1.0, .75], [.5, .4], (34, 2))
a0.scatter(ben[:, 0], ben[:, 1], s=26, color=GREEN, alpha=.85)
a0.scatter(phi[:, 0], phi[:, 1], s=26, color=RED, alpha=.85)
a0.plot([-2, 2], [-1.15, 1.45], color=INK, lw=2.2)
a0.text(-1.75, -1.55, "benin", fontsize=10, color=GREEN)
a0.text(1.05, -1.55, "phishing", fontsize=10, color=RED)
a1 = axs[1]
a1.scatter(ben[:, 0], ben[:, 1], s=26, color=GREEN, alpha=.85)
unk = rng.uniform(-2, 2, (26, 2))
a1.scatter(unk[:, 0], unk[:, 1], s=30, facecolor="none", edgecolor=AMBER, lw=1.6)
a1.text(0, -1.85, "inconnu : classe ?", fontsize=10.5, color=AMBER, ha="center")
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
axs[0].set_ylabel("score 2D des variables")
fig.text(0.5, 0.012, "Séance 1 : classification supervisée.  Séance 2 : ce qu'elle ne peut pas faire.",
         ha="center", fontsize=10.5, color=INK2)
save(fig, "f01_rappel.png")

# ------------------------------------------------- f10 probleme regression
fig, axs = newfig(9.6, 3.4, cols=3)
t = np.arange(1, 41)
axs[0].bar(t, rng.gamma(2.0, 1.4, 40), color=BLUE, alpha=.9)
axs[0].set_title("Score de gravité\n(CVSS 0 → 10)", fontsize=11.5, color=BLUE)
axs[1].plot(t, 6 + 4 * np.sin(t / 5) + rng.normal(0, .9, 40), color=GREEN, lw=1.8)
axs[1].plot(t, np.poly1d(np.polyfit(t, 6 + 4 * np.sin(t / 5), 3))(t), color=AMBER, lw=2.2, ls="--")
axs[1].set_title("Débit attaquant\n(prévision de volumétrie)", fontsize=11.5, color=GREEN)
axs[2].scatter(rng.gamma(2, 8, 60), rng.gamma(2, 30, 60), s=24, color=SAND, alpha=.85)
axs[2].set_title("Temps de remédiation\n(en jours, continu)", fontsize=11.5, color=SAND)
for a in axs:
    a.set_xticks([]); a.set_yticks([])
    a.grid(True, alpha=.25)
fig.text(0.5, 0.015, "Sortie = un nombre, pas une classe.  Exemples de problèmes récurrents en cybersécurité.",
         ha="center", fontsize=10.5, color=INK2)
save(fig, "f10_probleme_regression.png")

# ------------------------------------------------------------- f11 la droite
xx = np.linspace(0, 10, 100)
w0, b0 = 7.4, 12.0
yy = b0 + w0 * xx + rng.normal(0, 9, 100)
fig, ax = newfig(6.8, 3.9)
ax.scatter(xx[:-1], yy[:-1], s=34, color=INK2, alpha=.8, zorder=3, label="observations")
ax.plot(xx, b0 + w0 * xx, color=GREEN, lw=2.6, zorder=4,
        label=r"$\hat{y} = 12 + 7{,}4\,x$")
ax.annotate("", xy=(7.5, b0 + w0 * 7.5), xytext=(4.5, b0 + w0 * 4.5),
            arrowprops=dict(arrowstyle="-", color=AMBER, lw=1.8))
ax.text(6.05, b0 + w0 * 6.0 - 16, "w = pente", color=AMBER, fontsize=11, weight="bold")
ax.plot(0, b0, marker="o", ms=10, color=AMBER, zorder=5)
ax.annotate("b = biais\n(ce que je prédis\nquand x = 0)", xy=(0.1, b0), xytext=(1.1, 45),
            fontsize=10.5, color=AMBER,
            arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.2))
ax.set_xlabel("x = requêtes suspectes par heure (une variable)")
ax.set_ylabel("y = volume de trafic sortant (Mb/h)")
clean(ax, title=r"Étape 1 — $\hat{y} = w\,x + b$", legend=True)
note(ax, "Deux paramètres seulement : w et b. Le modèle ne « devine » pas : il trace.")
save(fig, "f11_droite.png")

# ------------------------------------------------------------------ f12 perte
fig, axs = newfig(9.4, 3.6, cols=2)
xs = xx[:-1]; ys = yy[:-1]
cands = [(12, 7.4, GREEN, "choix retenu"), (40, 3.0, AMBER, "mauvais w"), (0, 11.0, BLUE, "mauvais b")]
a = axs[0]
a.scatter(xs, ys, s=26, color=INK2, alpha=.7)
for b_, w_, c_, lb in cands:
    a.plot(xs, b_ + w_ * xs, color=c_, lw=2.0, alpha=.9, label=lb)
for b_, w_, c_, lb in cands[:1]:
    for xi, yi in zip(xs[::9], ys[::9]):
        a.plot([xi, xi], [yi, b_ + w_ * xi], color=c_, lw=1.0, alpha=.7)
clean(a, xl="x", yl="y", title="Trois droites, trois modèles", legend=True)
b2 = axs[1]
b2.set_facecolor(PANEL)
for b_, w_, c_, lb in cands:
    e = np.sum((ys - (b_ + w_ * xs)) ** 2) / len(ys)
    b2.barh(lb, e, color=c_, height=.55)
    b2.text(e + 40, lb, f"MSE = {e:,.0f}".replace(",", " "), va="center", fontsize=11, color=INK)
b2.set_xlim(0, max(np.sum((ys - (12 + 7.4 * xs)) ** 2) / len(ys), 900) * 1.55)
b2.grid(axis="y", alpha=.3)
b2.set_xlabel("Moyenne des carrés des écarts (Mean Squared Error)")
clean(b2, title=r"Étape 2 — $E(w,b) = \frac{1}{n}\sum_i (y_i - \hat{y}_i)^2$")
save(fig, "f12_perte.png")

# ------------------------------------------------------------ f13 gradient
xn = xs / 10.0
yn = (ys - 12.0) / 74.0
fig, axs = newfig(9.8, 3.5, cols=3)
w_g = np.linspace(-0.6, 2.8, 160); b_g = np.linspace(-2.0, 1.6, 160)
W, B = np.meshgrid(w_g, b_g)
dw, db = W - 1.0, B - 0.2
Z = 0.9 * dw ** 2 + 2.6 * db ** 2 + 0.55 * dw * db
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
           fontsize=9.3, color=INK2)
    a.set_xlabel("w (pente)"); a.set_ylabel("b (biais)")
    a.grid(False)
axs[0].legend(loc="upper left", labelcolor=INK, fontsize=8.4)
fig.text(0.5, 0.012, r"Descente de gradient :  $w \leftarrow w - \eta \cdot \partial E / \partial w$"
         "   ·   η = taille du pas (learning rate)   ·   surface d'erreur : schéma pédagogique.",
         ha="center", fontsize=10.2, color=INK2)
save(fig, "f13_gradient.png")

# ----------------------------------------------------- f14 regression/classe
fig, axs = newfig(9.4, 3.5, cols=2)
x1 = np.linspace(0, 10, 60)
y_cls = (x1 + rng.normal(0, 1.0, 60) > 5.5).astype(float)
axs[0].scatter(x1, y_cls + rng.normal(0, .04, 60), s=30,
               c=[GREEN if v == 0 else RED for v in y_cls], alpha=.9)
axs[0].plot(x1, np.clip(0.02 + 0.19 * x1, -0.1, 1.1), color=AMBER, lw=2.4)
axs[0].axhline(0.5, color=INK2, lw=1, ls=":")
clean(axs[0], xl="x", yl="y ∈ {0 ; 1}",
      title="Régression sur du 0/1 : ça sort de l'échelle")
axs[1].scatter(x1, y_cls + rng.normal(0, .04, 60), s=30,
               c=[GREEN if v == 0 else RED for v in y_cls], alpha=.9)
axs[1].axvline(5.5, color=BLUE, lw=2.4)
axs[1].fill_betweenx([-.2, 1.2], 5.5, 10.2, color=RED, alpha=.07)
axs[1].text(7.7, 0.12, "classe « malveillant »", color=RED, fontsize=10)
clean(axs[1], xl="x", yl="", title="Classification : une frontière, pas une droite")
fig.text(0.5, 0.012, "Même donnée, deux questions : « combien ? » (régression) ou « lequel ? » (classification).",
         ha="center", fontsize=10.5, color=INK2)
save(fig, "f14_reg_vs_classif.png")

# ------------------------------------------------------------ f15 non lineaire
X = np.sort(rng.uniform(0, 8, 70))
Ytr = np.sin(1.5 * X) * 3 + 4 + rng.normal(0, .45, 70)
fig, axs = newfig(9.6, 3.2, cols=3)
for a, deg, cap, c in zip(axs, [1, 3, 14],
                          ["deg. 1 — trop simple\n(sous-apprentissage)",
                           "deg. 3 — juste\n(généralise)",
                           "deg. 14 — trop malin\n(sur-apprentissage)"],
                          [BLUE, GREEN, RED]):
    a.scatter(X, Ytr, s=26, color=INK2, alpha=.75, zorder=3)
    xp = np.linspace(0, 8, 400)
    cf = np.polyfit(X, Ytr, deg)
    a.plot(xp, np.polyval(cf, xp), color=c, lw=2.3, zorder=4)
    a.scatter(X[5:30:4], Ytr[5:30:4], s=52, facecolor="none", edgecolor=AMBER, lw=1.8, zorder=5)
    a.set_title(cap, fontsize=11, color=c)
    a.set_xlabel("fluctuation du débit")
    a.grid(True, alpha=.3)
axs[0].set_ylabel("incident détecté / jour")
fig.text(0.5, 0.012, "Anneaux orange = les mêmes points dans les trois panneaux : seul le modèle change. "
         "Un degré de trop et le bruit devient une règle.",
         ha="center", fontsize=10.5, color=INK2)
save(fig, "f15_non_lineaire.png")

# ------------------------------------------------------------------ f16 poids
feats = ["nb de flux / min", "taille moy. paquet", "variété des IP dest.",
         "ratio sortant/entrant", "régularité des intervalles", "pays de dest."]
w_true = np.array([2.9, 1.1, 2.2, 3.4, 2.6, 0.7])
Xf = np.random.default_rng(5).normal(size=(400, 6))
yf = Xf @ w_true + np.random.default_rng(6).normal(0, 1.0, 400)
wts = LinearRegression().fit(Xf, yf).coef_
fig, axs = newfig(9.5, 3.5, cols=2)
a = axs[0]
order = np.argsort(wts)
a.barh([feats[i] for i in order], wts[order],
       color=[GREEN if wts[i] < 3 else AMBER for i in order], height=.62)
for i, k in enumerate(order):
    a.text(wts[k] + .08, i, f"{wts[k]:.1f}", va="center", fontsize=10, color=INK)
a.set_xlim(0, wts.max() * 1.22)
clean(a, xl=r"poids $w_j$ (effet sur le score, variables réduites)",
      title=r"$\hat{y} = w_1x_1 + \cdots + w_6x_6 + b$")
b = axs[1]; b.set_facecolor(PANEL)
b.text(.04, .86, "Ce que le modèle a appris", fontsize=13, weight="bold", color=INK,
       transform=b.transAxes)
b.text(.04, .66, "« Plus le ratio sortant/entrant est haut, plus le nœud\n"
                 "ressemble à une machine qui envoie une attaque\n"
                 "de déni de service. »", fontsize=10, color=GREEN,
       transform=b.transAxes, va="top")
b.text(.04, .36, "« Le pays de destination ne pèse presque rien :\n"
                 "à supprimer — il apporte du bruit. »",
       fontsize=10, color=AMBER, transform=b.transAxes, va="top")
b.text(.04, .13, "Un modèle linéaire est lisible :\nchaque w est une phrase.",
       fontsize=10, color=INK2, transform=b.transAxes, va="top")
b.set_xticks([]); b.set_yticks([]); b.grid(False)
for s in b.spines.values():
    s.set_visible(True); s.set_color(EDGE)
fig.text(0.5, 0.012, "Poids réellement appris par régression linéaire sur 400 flux simulés "
         "à 6 variables réduites (scikit-learn).", ha="center", fontsize=10.2, color=INK2)
save(fig, "f16_poids.png")

# ---------------------------------------------------------------- f17 metrique
xt = np.linspace(0, 12, 90)
yt = 18 + 6.2 * xt + rng.normal(0, 14, 90)
m = make_pipeline(StandardScaler(), LinearRegression()).fit(xt.reshape(-1, 1), yt)
yp = m.predict(xt.reshape(-1, 1))
mse = np.mean((yt - yp) ** 2); rmse = np.sqrt(mse)
r2 = 1 - np.sum((yt - yp) ** 2) / np.sum((yt - yt.mean()) ** 2)
mae = np.mean(np.abs(yt - yp))
fig, axs = newfig(9.4, 3.4, cols=2)
axs[0].scatter(yt, yp, s=30, color=BLUE, alpha=.85)
lim = [min(yt.min(), yp.min()) - 5, max(yt.max(), yp.max()) + 5]
axs[0].plot(lim, lim, color=INK2, lw=1.4, ls="--", label="parfaite")
clean(axs[0], xl="vrai volume observé", yl="volume prédit",
      title="Prédit vs observé", legend=True)
axs[1].hist(yt - yp, bins=22, color=GREEN, alpha=.9)
axs[1].axvline(0, color=INK2, lw=1.2, ls="--")
clean(axs[1], xl="écart (résidu)", yl="nombre d'observations",
      title="Répartition des résidus")
fig.text(0.5, 0.012, f"MAE = {mae:.1f} Mb/h   ·   RMSE = {rmse:.1f} Mb/h   ·   "
         f"R² = {r2:.2f}  (fraction de la variance expliquée)",
         ha="center", fontsize=11.5, color=AMBER)
save(fig, "f17_metrics.png")
