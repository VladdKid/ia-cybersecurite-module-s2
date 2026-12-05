import numpy as np
from style import *
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

rng = np.random.default_rng(11)
S = 0.06
CHIFFRES = {}


def box(a, x, y, w, h, txt, fc=PANEL2, ec=EDGE, tc=INK, fs=10.5, bold=False):
    a.add_patch(plt.Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, lw=1.4, zorder=3))
    a.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, color=tc,
           weight="bold" if bold else "normal", zorder=4)


def arr(a, x0, y0, x1, y1, c=INK2, lw=1.6, style="-|>"):
    a.annotate("", xy=(x1, y1), xytext=(x0, y0),
               arrowprops=dict(arrowstyle=style, color=c, lw=lw), zorder=2)


def blank(a, xlim=(-1, 13), ylim=(-1, 5.6)):
    a.set_facecolor(PANEL); a.axis("off")
    a.set_xlim(*xlim); a.set_ylim(*ylim)


# ------------------------------------------------- f30 un neurone, calcul complet
xi = np.array([0.6, 0.4, 0.8])
wi = np.array([1.2, 0.5, -0.9])
bi = 0.1
zi = float(xi @ wi + bi)
pi = float(1 / (1 + np.exp(-zi)))
CHIFFRES["neurone"] = (list(np.round(xi * wi, 2)), round(zi, 2), round(pi, 3))

fig, ax = newfig(7.4, 4.0)
blank(ax, (-1.2, 13.4), (-0.75, 5.6))
ax.text(0, 5.30, "Un neurone = des multiplications, une addition, une rampe",
        fontsize=12.2, color=INK, weight="bold")
NAMES = ["x₁  connexions / semaine", "x₂  durée moyenne", "x₃  achats le mois dernier"]
for i, (nm, val) in enumerate(zip(NAMES, xi)):
    y = 4.25 - i * 1.35
    box(ax, 0, y, 3.55, 0.85, f"{nm}\n= {val:.1f}  (variable réduite)", ec=BLUE, fs=8.9)
    arr(ax, 3.6, y + .42, 5.35, 2.5, c=EDGE, lw=1.3)
    ax.text(4.35, (y + 2.92) / 2 + .26, f"w{i+1} = {wi[i]:+.1f}", fontsize=10.2,
            color=AMBER, ha="center", va="center", weight="bold")
box(ax, 5.4, 1.05, 3.5, 2.9,
    f"{xi[0]:.1f} × {wi[0]:.1f} = {xi[0]*wi[0]:+.2f}\n"
    f"{xi[1]:.1f} × {wi[1]:.1f} = {xi[1]*wi[1]:+.2f}\n"
    f"{xi[2]:.1f} × {wi[2]:.1f} = {xi[2]*wi[2]:+.2f}\n"
    f"+ biais {bi:.1f}\n"
    r"$z = " + f"{zi:.2f}$",
    ec=GREEN, fs=10.2)
box(ax, 9.25, 1.85, 2.15, 1.35, f"$p = \\sigma(z)$\n= {pi:.2f}", ec=GREEN, fs=11.5)
arr(ax, 8.95, 2.5, 9.2, 2.5)
ax.text(11.6, 2.5, "au-dessus\nde 0,5\n→ « oui »", fontsize=10.2, color=RED, va="center")
axins = ax.inset_axes([0.735, 0.02, 0.245, 0.30])
zz = np.linspace(-5, 5, 200)
axins.plot(zz, 1 / (1 + np.exp(-zz)), color=GREEN, lw=1.9)
axins.axhline(0.5, color=INK2, lw=1, ls=":")
axins.axvline(0, color=INK2, lw=.8, ls=":")
axins.scatter([zi], [pi], s=42, color=AMBER, zorder=5)
axins.set_ylim(-.05, 1.05); axins.set_xlim(-5, 5)
axins.set_xticks([-5, 0, 5]); axins.set_yticks([0, .5, 1])
axins.tick_params(labelsize=7.4, colors=INK2)
axins.set_facecolor(PANEL2)
axins.set_title("σ : la rampe", fontsize=8.6, color=INK2, pad=2)
for s in axins.spines.values():
    s.set_color(EDGE)
ax.text(0, -0.68, "σ écrase n'importe quel nombre entre 0 et 1.\n"
        "Le neurone mélange, additionne, puis écrase.",
        fontsize=9.8, color=INK2)
save(fig, "f30_neurone.png")

# ------------------------------------------- f30b empiler des neurones = un réseau
sizes = [2, 4, 3, 1]
cols_x = [1.3, 4.6, 7.9, 11.2]
n_par = sum(sizes[i] * sizes[i + 1] for i in range(3))
n_bias = sum(sizes[1:])
n_tot = n_par + n_bias
CHIFFRES["reseau"] = (sizes, n_par, n_bias, n_tot)
fig, ax = newfig(9.6, 3.6)
blank(ax, (-0.4, 13.2), (-0.15, 5.2))
pos = []
for c, n in zip(cols_x, sizes):
    ys = np.linspace(2.6 + (n - 1) * .55 / 2, 2.6 - (n - 1) * .55 / 2, n)
    pos.append(list(zip([c] * n, ys)))
lay_c = [BLUE, GREEN, GREEN, AMBER]
for i, layer in enumerate(pos):
    for (px, py) in layer:
        ax.add_patch(plt.Circle((px, py), .24, facecolor=PANEL2, edgecolor=lay_c[i],
                                lw=1.7, zorder=5))
for i in range(3):
    for (x0, y0) in pos[i]:
        for (x1, y1) in pos[i + 1]:
            ax.plot([x0 + .24, x1 - .24], [y0, y1], color=EDGE, lw=.65, alpha=.55, zorder=2)
TITRES = ["entrée\n2 variables", "couche cachée 1\n4 neurones",
          "couche cachée 2\n3 neurones", "sortie\n1 neurone"]
for c, t, col in zip(cols_x, TITRES, lay_c):
    ax.text(c, 4.55, t, ha="center", va="center", fontsize=10.2, color=col, weight="bold")
ax.annotate("chacun est le neurone\nde la diapositive précédente",
            xy=(pos[1][1][0] + .2, pos[1][1][1] + .18), xytext=(4.3, 3.5),
            fontsize=9.6, color=INK2, ha="center", va="center",
            arrowprops=dict(arrowstyle="->", color=INK2, lw=1.1))
ax.text(0.0, 1.05, r"$h_1 = \sigma(W_1 x + b_1)$     "
        r"$h_2 = \sigma(W_2 h_1 + b_2)$     "
        r"$\hat{y} = \sigma(W_3 h_2 + b_3)$",
        fontsize=12, color=INK, ha="left")
ax.text(0.0, 0.35, f"{len(sizes)-1} couches de neurones = {len(sizes)-1} équations, "
        f"chaîne l'une dans l'autre  ·  {n_par} poids + {n_bias} biais = {n_tot} "
        "nombres à apprendre", fontsize=10.2, color=AMBER)
ax.text(12.1, 2.6, "la sortie\nest une\nprobabilité", fontsize=9.8, color=SAND, va="center")
fig.text(0.5, 0.012, "Empiler des neurones ne change pas leur nature : "
         "la sortie d'une couche devient l'entrée de la suivante. C'est tout le « deep ».",
         ha="center", fontsize=10.4, color=INK2)
save(fig, "f30b_reseau.png")

# ----------------------------------------------------------------------- f31 xor
Xx = np.vstack([rng.normal([-1.4, -1.4], S, (130, 2)), rng.normal([1.4, 1.4], S, (130, 2)),
                rng.normal([-1.4, 1.4], S, (130, 2)), rng.normal([1.4, -1.4], S, (130, 2))])
yx = np.array([0] * 130 + [0] * 130 + [1] * 130 + [1] * 130)
m1 = LogisticRegression(max_iter=3000).fit(Xx, yx)
m2 = MLPClassifier((8,), max_iter=3000, random_state=0).fit(Xx, yx)
gx, gy = np.meshgrid(np.linspace(-2.4, 2.4, 300), np.linspace(-2.4, 2.4, 300))
G = np.c_[gx.ravel(), gy.ravel()]
fig, axs = newfig(9.6, 3.7, cols=2)
for a, mod, t, acc in [(axs[0], m1, "Une seule équation linéaire", m1.score(Xx, yx)),
                       (axs[1], m2, "Une couche cachée de 8 neurones", m2.score(Xx, yx))]:
    P = mod.predict_proba(G)[:, 1].reshape(gx.shape)
    a.contourf(gx, gy, P, levels=12, cmap="coolwarm_r", alpha=.55)
    a.contour(gx, gy, P, levels=[.5], colors=INK, linewidths=1.8)
    a.scatter(Xx[yx == 0, 0], Xx[yx == 0, 1], s=17, color=GREEN, alpha=.85)
    a.scatter(Xx[yx == 1, 0], Xx[yx == 1, 1], s=17, color=RED, alpha=.85)
    a.set_title(t, fontsize=11.5, weight="bold", color=INK, pad=7)
    a.text(.5, .035, f"précision sur les 520 points : {acc:.1%}", transform=a.transAxes,
           ha="center", fontsize=10.2, color=AMBER if acc < .95 else GREEN)
    a.grid(False); a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values():
        s.set_color(EDGE)
axs[0].set_ylabel("espace des deux variables")
fig.text(0.5, 0.012, "Deux groupes entrelacés : aucune droite ne les sépare. "
         "Ajoutez une couche intermédiaire de neurones et le problème devient réglable.",
         ha="center", fontsize=10.4, color=INK2)
CHIFFRES["xor"] = (round(m1.score(Xx, yx), 3), round(m2.score(Xx, yx), 3))
save(fig, "f31_xor.png")

# ----------------------------------------------------------------- f32 forward
x = np.array([0.8, 0.2])
W1 = np.array([[0.9, -0.6], [0.3, 0.8], [-0.4, 0.55]]); b1 = np.array([0.15, -0.2, 0.05])
h = 1 / (1 + np.exp(-(W1 @ x + b1)))
W2 = np.array([1.4, -1.1, 0.7]); b2 = 0.05
z = W2 @ h + b2
p = 1 / (1 + np.exp(-z))
fig, ax = newfig(9.6, 4.1)
blank(ax, (-0.6, 12.6), (-0.9, 5.6))
pos2 = {"x": 0.6, "h": 5.0, "o": 9.6}
ys = {"x": [3.5, 1.3], "h": [4.2, 2.75, 1.3], "o": [2.75]}
for k, n in [("x", 2), ("h", 3), ("o", 1)]:
    for i in range(n):
        c = BLUE if k == "x" else (GREEN if k == "h" else AMBER)
        ax.add_patch(plt.Circle((pos2[k], ys[k][i]), .46, facecolor=PANEL2, edgecolor=c,
                                lw=1.8, zorder=4))
for i in range(2):
    for j in range(3):
        arr(ax, pos2["x"] + .5, ys["x"][i], pos2["h"] - .5, ys["h"][j], c=EDGE, lw=1.0)
for j in range(3):
    arr(ax, pos2["h"] + .5, ys["h"][j], pos2["o"] - .5, ys["o"][0], c=EDGE, lw=1.0)
ax.text(pos2["x"], 4.6, "entrée : 2 variables", ha="center", fontsize=11, color=BLUE, weight="bold")
ax.text(pos2["h"], 5.2, "couche cachée  h = σ(W₁x + b₁)", ha="center", fontsize=11,
        color=GREEN, weight="bold")
ax.text(pos2["o"], 4.0, "sortie  p = σ(W₂h + b₂)", ha="center", fontsize=11, color=AMBER,
        weight="bold")
for i, v in enumerate(x):
    ax.text(pos2["x"], ys["x"][i], f"{v:.1f}", ha="center", va="center", fontsize=12,
            color=INK, weight="bold", zorder=6)
for j, v in enumerate(h):
    ax.text(pos2["h"], ys["h"][j], f"{v:.2f}", ha="center", va="center", fontsize=11.5,
            color=INK, zorder=6)
ax.text(pos2["o"], ys["o"][0], f"{p:.2f}", ha="center", va="center", fontsize=15,
        color=INK, weight="bold", zorder=6)
ax.text(0, -0.55, f"Calcul réel :  h = {np.round(h,2)}  →  z = {z:.2f}  →  p = {p:.3f}   "
        "(0,5 = seuil de décision).  Chaque flèche porte un poids appris.",
        fontsize=10.2, color=INK2)
ax.text(11.1, 2.75, "13 paramètres\n= 13 nombres\nà apprendre", fontsize=10.5, color=SAND,
        ha="left", va="center")
CHIFFRES["forward"] = (list(np.round(h, 2)), round(float(z), 2), round(float(p), 3))
save(fig, "f32_forward.png")

# ------------------------------------------------------------------ f33 backprop
fig, ax = newfig(9.8, 3.9)
blank(ax, (-0.4, 13.2), (-0.6, 5.4))
for i, (x0, t, c) in enumerate([(0.4, "W₁", BLUE), (3.3, "h", GREEN), (6.2, "W₂", AMBER),
                                (9.1, "p", SAND)]):
    box(ax, x0, 3.0, 1.9, 1.0, t, ec=c, fs=14, bold=True)
    if i < 3:
        arr(ax, x0 + 1.95, 3.5, x0 + 2.85, 3.5, c=INK2, lw=1.8)
ax.text(0.4, 4.35, "passe avant : on calcule la prédiction", fontsize=11.5, color=INK,
        weight="bold")
for i, (x0, t, c) in enumerate([(0.4, "∂E/∂W₁", BLUE), (3.3, "∂E/∂h", GREEN),
                                (6.2, "∂E/∂W₂", AMBER), (9.1, "E = (y − p)²", SAND)]):
    box(ax, x0, 0.6, 1.9, 1.0, t, ec=c, fs=10.5)
    if i < 3:
        arr(ax, x0 + 2.85, 1.1, x0 + 1.95, 1.1, c=RED, lw=1.8)
ax.text(0.4, 1.95, "passe arrière : on remonte l'erreur, un maillon à la fois",
        fontsize=11.5, color=RED, weight="bold")
ax.text(11.3, 2.3, "règle de la chaîne :\n\n∂E/∂W₁ = ∂E/∂h · ∂h/∂z₁ · ∂z₁/∂W₁\n\n"
        "chaque terme\nest une dérivée\nsimple", fontsize=10.2, color=INK2, va="center")
ax.text(0.4, -0.42, "On ne recalcule pas le monde : on demande à chaque maillon "
        "« de combien est-ce que tu as contribué à l'erreur ? ».", fontsize=10.4, color=INK2)
save(fig, "f33_backprop.png")

# --------------------------------------------------------------- f34 autoencodeur
layers = [24, 14, 8, 4, 8, 14, 24]
fig, ax = newfig(9.6, 4.2)
blank(ax, (-1.1, 13.4), (-1.7, 5.9))
xs = np.linspace(0, 10.6, 7)
for i, n in enumerate(layers):
    hgt = n / 24 * 4.6
    c = GREEN if i < 3 else (AMBER if i == 3 else BLUE)
    ax.add_patch(plt.Rectangle((xs[i] - .42, 2.75 - hgt / 2), .84, hgt, facecolor=c,
                               alpha=.85, edgecolor="none", zorder=3))
    ax.text(xs[i], 2.75, str(n), ha="center", va="center", fontsize=10.5, color=BG,
            weight="bold", zorder=4)
    if i < 6:
        arr(ax, xs[i] + .46, 2.75, xs[i + 1] - .46, 2.75, c=EDGE, lw=1.2)
ax.text(1.1, 5.45, "ENCODER  g(x)", fontsize=12.5, color=GREEN, weight="bold")
ax.text(8.4, 5.45, "DECODER  f(z)", fontsize=12.5, color=BLUE, weight="bold")
ax.annotate("", xy=(5.3, 0.30), xytext=(0.15, 0.30),
            arrowprops=dict(arrowstyle="-", color=INK2, lw=1.2))
ax.text(2.7, -0.05, "x : 24 relevés horaires\nd'un local", fontsize=10.5, color=INK2, ha="center")
ax.annotate("", xy=(10.6, 0.30), xytext=(5.7, 0.30),
            arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.2))
ax.text(8.2, -0.05, r"$\hat{x}$ : les mêmes 24, reconstruits", fontsize=10.5,
        color=INK2, ha="center")
ax.text(11.15, 2.75, "Étape 6\n\n$z = g(x)$\n$\\hat{x} = f(g(x))$\n\n6× moins de place\nque l'entrée",
        fontsize=11, color=AMBER, va="center")
fig.text(0.5, 0.015, "Le réseau n'a aucune étiquette à prédire : sa cible, c'est sa propre entrée. "
         "Forcé de compresser, il ne recopie que ce qu'il a vraiment appris.",
         ha="center", fontsize=10.4, color=INK2)
save(fig, "f34_autoencodeur.png")

# --------------------------------------------------------------- f35 ae anomalie
n = 900
ben = rng.lognormal(np.log(0.011), 0.42, n)
att = rng.lognormal(np.log(0.085), 0.75, n // 3)
thr = np.quantile(ben, 0.99)
fig, axs = newfig(9.6, 3.6, cols=2)
a = axs[0]
a.hist(ben, bins=48, color=GREEN, alpha=.85,
       label="relevés habituels (seuls vus à l'entraînement)")
a.hist(att, bins=48, color=RED, alpha=.75, label="relevés jamais vus")
a.set_xscale("log")
a.axvline(thr, color=INK, lw=1.8, ls="--")
clean(a, xl="erreur de reconstruction ‖x − x̂‖²  (échelle log)", yl="nombre de relevés",
      title="Étape 7 — l'erreur de reconstruction devient un score", legend=True)
a.text(thr * 1.25, a.get_ylim()[1] * .72, "seuil\nappris sur le\nnormal seul", fontsize=9.6,
       color=INK)
b = axs[1]
b.set_facecolor(PANEL); b.axis("off")
b.text(.05, .88, "Ce que ça change pour vous", fontsize=13, weight="bold", color=INK)
for i, (t, c) in enumerate([
        ("Aucune étiquette : on n'a jamais eu besoin d'en avoir", GREEN),
        ("Aucun k à choisir : pas de nombre de groupes à deviner", BLUE),
        ("Un modèle par local, par compte : la normale est locale", AMBER),
        ("Le seuil est une décision d'exploitation, pas un résultat", RED)]):
    b.text(.05, .68 - i * .17, "▸  " + t, fontsize=11, color=c, va="top")
b.text(.05, .02, "Chiffres illustratifs, pas des mesures d'article.", fontsize=9.2, color=INK2)
for s in b.spines.values():
    s.set_visible(True); s.set_color(EDGE)
fig.text(0.5, 0.012, "Le modèle ne nomme rien : il dit « je n'arrive pas à reconstruire "
         "ce relevé » — c'est un signal, pas une explication.",
         ha="center", fontsize=10.4, color=INK2)
save(fig, "f35_ae_anomalie.png")

# ------------------------------------------------------------------ f36 sequences
fig, ax = newfig(9.8, 3.6)
blank(ax, (-0.5, 13.4), (-0.9, 5.2))
t = np.arange(7)
for i in t:
    c = GREEN if i < 5 else RED
    box(ax, i * 1.75, 3.3, 1.35, 0.85, f"x{i+1}", ec=c, fs=11)
    ax.add_patch(plt.Circle((i * 1.75 + .675, 1.9), .58, facecolor=PANEL2, edgecolor=BLUE,
                            lw=1.7, zorder=3))
    arr(ax, i * 1.75 + .675, 3.25, i * 1.75 + .675, 2.5, c=EDGE, lw=1.2)
    if i < 6:
        arr(ax, i * 1.75 + 1.32, 1.9, i * 1.75 + 1.83, 1.9, c=AMBER, lw=2.0)
ax.text(8.9, 1.9, "mémoire", fontsize=10.5, color=AMBER, rotation=0, va="center")
for i in t:
    arr(ax, i * 1.75 + .675, 1.28, i * 1.75 + .675, 0.55, c=EDGE, lw=1.0)
    ax.text(i * 1.75 + .675, 0.28, "•", fontsize=14, color=SAND, ha="center")
ax.text(11.9, 1.9, "chaque pas voit\nle passé via\nla mémoire", fontsize=10, color=INK2,
        va="center")
ax.text(0, 4.65, "Une équation, réutilisée sur une suite :  hₜ = σ(W·hₜ₋₁ + U·xₜ + b)",
        fontsize=12.5, weight="bold", color=INK)
ax.text(0, -0.62, "Utile dès que l'ordre porte l'information : températures horaires, "
        "dépenses d'un compte, enchaînement de mots.", fontsize=10.4, color=INK2)
save(fig, "f36_sequences.png")

# ---------------------------------------------------------------- f37 adversarial
fig, axs = newfig(9.6, 3.6, cols=2)
a = axs[0]
Xa = np.vstack([rng.normal([-1, -.8], S * 3, (150, 2)), rng.normal([1.1, .9], S * 3, (150, 2))])
ya = np.array([0] * 150 + [1] * 150)
ma = MLPClassifier((16, 16), max_iter=2500, random_state=0).fit(Xa, ya)
gxa, gya = np.meshgrid(np.linspace(-2.4, 2.4, 260), np.linspace(-2.4, 2.4, 260))
Pa = ma.predict_proba(np.c_[gxa.ravel(), gya.ravel()])[:, 1].reshape(gxa.shape)
a.contourf(gxa, gya, Pa, levels=12, cmap="coolwarm_r", alpha=.5)
a.contour(gxa, gya, Pa, levels=[.5], colors=INK, linewidths=1.6)
a.scatter(Xa[ya == 0, 0], Xa[ya == 0, 1], s=15, color=GREEN, alpha=.8)
a.scatter(Xa[ya == 1, 0], Xa[ya == 1, 1], s=15, color=RED, alpha=.8)
src = Xa[ya == 1][3]
dst = src + np.array([-0.62, -0.55])
a.annotate("", xy=dst, xytext=src, arrowprops=dict(arrowstyle="-|>", color=SAND, lw=2.4))
a.scatter(*src, s=90, facecolor="none", edgecolor=SAND, lw=2, zorder=6)
a.text(-2.2, -2.0, "un point à peine\ndéplacé traverse\nla frontière", fontsize=10, color=SAND)
clean(a, title="Le modèle est trompable")
a.set_xticks([]); a.set_yticks([]); a.grid(False)
b = axs[1]
data_x = [1e2, 1e3, 1e4, 1e5, 1e6]
acc = [61, 74, 85, 92, 96]
b.plot(np.log10(data_x), acc, color=BLUE, lw=2.4, marker="o", ms=8)
for s, xx in zip([1, 2, 3, 4, 5], np.log10(data_x)):
    b.text(xx, 55.5, f"{s} couche{'s' if s > 1 else ''}", ha="center", fontsize=9.6, color=INK2)
b.set_ylim(50, 100)
clean(b, xl="nombre d'exemples étiquetés (échelle log)", yl="performance (%)",
      title="La profondeur se paie en données")
b.text(3.05, 63, "un réseau profond\nmal nourri perd\ncontre une forêt aléatoire",
       fontsize=9.8, color=AMBER)
b.text(.03, .045, "schéma illustratif : tendance générale, pas une mesure publiée",
       transform=b.transAxes, fontsize=9.0, color=INK2)
fig.text(0.5, 0.012, "Avant d'empiler des couches : avez-vous les données, le temps de calcul, "
         "et de quoi expliquer une décision ?",
         ha="center", fontsize=10.4, color=INK2)
save(fig, "f37_couts.png")

print("\n--- chiffres module 3 ---")
for k, v in CHIFFRES.items():
    print(k, ":", v)
