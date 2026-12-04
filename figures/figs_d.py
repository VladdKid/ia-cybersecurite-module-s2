import numpy as np
from style import *

rng = np.random.default_rng(11)


def blank(ax, xlim, ylim):
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.axis("off")


def box(a, x, y, w, h, txt, fc=PANEL2, ec=EDGE, tc=INK, fs=10.5, bold=False):
    a.add_patch(plt.Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, lw=1.6, zorder=3))
    a.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs,
           color=tc, weight="bold" if bold else "normal", zorder=4)


def arr(a, x0, y0, x1, y1, c=INK2, lw=1.8):
    a.annotate("", xy=(x1, y1), xytext=(x0, y0),
               arrowprops=dict(arrowstyle="-|>", color=c, lw=lw), zorder=2)


# --------------------------------------------------------------- p01 lab setup
fig, ax = newfig(10.2, 4.0)
blank(ax, (0, 12.9), (0, 5.3))
ax.add_patch(plt.Rectangle((0.25, 1.30), 4.00, 2.45, facecolor=PANEL2, edgecolor=EDGE, lw=1.6))
ax.text(2.25, 3.52, "LABO ISOLÉ", fontsize=11, weight="bold", color=INK2, ha="center")
devs = ["doorbell", "thermostat", "baby\nmonitor", "caméras\n+ webcam"]
for i, d in enumerate(devs):
    box(ax, 0.42 + i * 0.96, 2.10, 0.90, 0.95, d, fc=BG, ec=GREEN, tc=GREEN, fs=7.6)
ax.text(2.25, 1.62, "9 objets du commerce", fontsize=9.5, color=GREEN, ha="center")
ax.text(2.25, 1.40, "un modèle par appareil", fontsize=9.5, color=GREEN, ha="center")
box(ax, 4.85, 2.60, 2.00, 1.00, "switch\nport mirroring", ec=BLUE, fs=9.6)
box(ax, 7.40, 2.60, 2.00, 1.00, "Wireshark\ncapteurs pcap", ec=BLUE, fs=9.6)
box(ax, 9.95, 2.60, 2.65, 1.00, "DStrn / DSopt / DStest\n3 parts chronologiques", ec=TEAL, fs=8.8)
arr(ax, 4.27, 3.10, 4.83, 3.10)
arr(ax, 6.87, 3.10, 7.38, 3.10)
arr(ax, 9.42, 3.10, 9.93, 3.10)
box(ax, 5.30, 0.80, 1.95, 0.85, "C&C Mirai", ec=RED, tc=RED, fs=10.5)
box(ax, 7.75, 0.80, 2.20, 0.85, "C&C BASHLITE", ec=RED, tc=RED, fs=10.5)
ax.plot([8.85, 8.85], [0.80, 0.62], color=RED, lw=1.8, zorder=2)
arr(ax, 5.28, 1.22, 4.32, 1.60, c=RED)
ax.annotate("", xy=(4.36, 1.32), xytext=(8.85, 0.62), zorder=2,
            arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.8,
                            connectionstyle="angle,angleA=0,angleB=90,rad=0"))
ax.text(4.55, 2.18, "infection\net attaques", fontsize=9, color=RED)
ax.text(0.25, 0.16, "10 attaques exécutées  ·  Mirai : scan, ack, syn, udp, udpplain  ·  "
                    "BASHLITE : scan, junk, udp, tcp, combo",
        fontsize=9.8, color=RED)
ax.text(0.25, 4.78, "N-BaIoT — le problème : un objet compromis attaquant depuis l'intérieur",
        fontsize=13.5, weight="bold", color=INK)
ax.text(0.25, 4.34, "Meidan et al., 2018 — arXiv:1805.03409. Schéma d'après la figure 1 de l'article.",
        fontsize=10, color=INK2)
fig.text(0.5, 0.012, "Le trafic malveillant n'est pas une signature connue : c'est le "
         "comportement d'un appareil censé être fiable.",
         ha="center", fontsize=10.2, color=INK2)
save(fig, "p01_labo.png")

# -------------------------------------------------------------- p02 115 features
fig, ax = newfig(10.2, 4.1)
blank(ax, (0, 12.9), (0, 5.4))
ax.text(0.30, 5.05, "23 statistiques  ×  5 fenêtres de temps  =  115 variables par paquet",
        fontsize=13.5, weight="bold", color=INK)
wins = ["100 ms", "500 ms", "1,5 s", "10 s", "1 min"]
ax.text(0.30, 4.05, "fenêtres glissantes", fontsize=10, color=BLUE, weight="bold")
for i, w in enumerate(wins):
    box(ax, 0.30 + i * 1.32, 3.10, 1.18, 0.80, w, ec=BLUE, tc=BLUE, fs=10.5, bold=True)
ctx = ["même IP source", "MAC + IP source", "canal src↔dst", "socket TCP/UDP"]
ax.text(0.30, 2.62, "contextes agrégés", fontsize=10, color=GREEN, weight="bold")
for i, c in enumerate(ctx):
    box(ax, 0.30 + i * 1.65, 1.72, 1.50, 0.80, c, ec=GREEN, tc=GREEN, fs=8.6)
feats = [("taille des paquets sortants", "moyenne, variance", "8"),
         ("nombre de paquets", "valeur", "4"),
         ("gigue entre deux paquets", "moyenne, variance, nombre", "3"),
         ("taille entrante + sortante", "magnitude, radius, covariance, corrélation", "8")]
ax.text(6.95, 4.30, "les 23 variables d'un paquet (tableau 2)", fontsize=10,
        color=AMBER, weight="bold")
for i, (nom, stats, k) in enumerate(feats):
    y = 3.95 - i * 0.72
    ax.add_patch(plt.Rectangle((6.95, y - 0.62), 5.65, 0.62, facecolor=BG,
                               edgecolor=EDGE, lw=1.4, zorder=3))
    ax.text(7.12, y - 0.19, nom, fontsize=9.2, color=INK, va="center", zorder=4)
    ax.text(7.12, y - 0.46, stats, fontsize=7.8, color=INK2, va="center", zorder=4)
    ax.text(12.42, y - 0.31, k, fontsize=12.5, color=AMBER, ha="right", va="center",
            weight="bold", zorder=4)
ax.text(0.30, 0.78, "Chaque paquet arrive avec un instantané du comportement de son hôte : "
        "23 mesures, recalculées sur cinq horloges.", fontsize=10.5, color=INK2)
ax.text(0.30, 0.22, "Un vecteur de 115 nombres — aucune étiquette « attaque » n'est demandée.",
        fontsize=11.5, color=AMBER, weight="bold")
fig.text(0.5, 0.012, "Fenêtres, contextes et variables tels que décrits dans l'article "
         "(section « Feature extraction » et tableau 2).",
         ha="center", fontsize=9.8, color=INK2)
save(fig, "p02_features.png")

# ------------------------------------------------------- p03 seuil tr* et vote ws*
fig, axs = newfig(10.0, 4.0, cols=2)
a = axs[0]
ben = rng.lognormal(0.0, 0.45, 900)
a.hist(ben, bins=48, color=BLUE, alpha=.9)
mu, sg = ben.mean(), ben.std()
thr = mu + sg
a.axvline(mu, color=INK2, lw=1.4, ls=":", label="moyenne des MSE")
a.axvline(thr, color=RED, lw=2.0, ls="--", label=r"$tr^*$ = moyenne + écart-type")
a.fill_betweenx([0, a.get_ylim()[1]], thr, ben.max(), color=RED, alpha=.08)
clean(a, xl="erreur de reconstruction (MSE)", yl="instances bénignes",
      title=r"Étape 7 — $tr^{*}=\overline{MSE}+s(MSE)$", legend=True)
a.legend(fontsize=8.4, labelcolor=INK, loc="upper right")
b = axs[1]
b.set_facecolor(PANEL)
seq = np.concatenate([rng.lognormal(-0.6, 0.5, 6), rng.lognormal(1.3, 0.5, 10)])
cols = [BLUE if e < thr else RED for e in seq]
b.bar(range(len(seq)), seq, color=cols)
ymax = seq.max() * 1.5
b.set_ylim(0, ymax)
b.axhline(thr, color=RED, lw=1.6, ls="--")
b.text(0.2, thr * 1.05, "seuil $tr^*$", fontsize=9.5, color=RED)
for s0, s1 in [(0, 6), (6, 12), (12, 16)]:
    b.add_patch(plt.Rectangle((s0 - .45, 0), s1 - s0 + .9, ymax * .88,
                              facecolor="none", edgecolor=EDGE, lw=1.1, ls=":"))
    maj = int((seq[s0:s1] > thr).sum())
    alerte = maj > (s1 - s0) / 2
    b.text((s0 + s1) / 2 - .2, ymax * .92, f"{maj}/{s1 - s0} → " + ("alerte" if alerte else "rien"),
           ha="center", fontsize=9.6, color=RED if alerte else INK2,
           weight="bold" if alerte else "normal")
b.set_xticks([]); b.set_yticks([]); b.grid(False)
clean(b, xl="paquets dans l'ordre — vote majoritaire", yl="",
      title="Une alerte n'est pas un paquet")
fig.text(0.5, 0.012, "Seuil $tr^*$ et vote majoritaire $ws^*$ : équations 1 et 2 de l'article. "
         "Valeurs d'illustration.", ha="center", fontsize=9.8, color=INK2)
save(fig, "p03_seuil_vote.png")

# ------------------------------------------------------------- p04 resultats
fig, axs = newfig(10.0, 3.8, cols=2)
meth = ["autoencodeur", "One-Class SVM", "Isolation Forest", "LOF"]
fpr = np.array([0.007, 0.026, 0.027, 0.086])
err = np.array([0.010, 0.029, 0.041, 0.081])
a = axs[0]
a.barh(meth, fpr, color=[GREEN, BLUE, BLUE, RED], height=.6)
a.errorbar(fpr, range(4), xerr=err, fmt="none", ecolor=INK2, elinewidth=1.4, capsize=4)
for i, v in enumerate(fpr):
    a.text(v + err[i] + .007, i, f"{v:.3f}", va="center", fontsize=10.5, color=INK)
a.set_xlim(0, .22)
a.invert_yaxis()
clean(a, xl="taux de fausses alertes (FPR)", yl="", title="Moins d'erreurs, et plus stables")
b = axs[1]
b.set_facecolor(PANEL)
b.plot([20, 90], [1, 1], color=INK2, lw=9, solid_capstyle="butt", zorder=3)
b.plot([0.174, 0.174], [0, 0], marker="o", ms=13, color=GREEN, zorder=4)
b.errorbar([0.174], [0], xerr=[[0.06], [0.212]], fmt="none", ecolor=GREEN, elinewidth=2.2,
           capsize=5, zorder=4)
b.set_xlim(0.06, 220)
b.set_ylim(-0.7, 1.7)
b.set_yticks([0, 1])
b.set_yticklabels(["détection\nautoencodeur", "durée typique\nd'une attaque DDoS"], fontsize=10)
b.text(0.174, 0.30, "174 ± 212 ms", ha="center", fontsize=10.5, color=GREEN, weight="bold")
b.text(55, 1.24, "20 → 90 s", ha="center", fontsize=10.5, color=INK)
b.set_xscale("log")
b.set_xticks([])
b.tick_params(bottom=False)
b.grid(False)
clean(b, xl="échelle log — secondes", yl="", title="Déceler avant la fin de l'attaque")
b.text(.02, .06, "10 % des attaques durent plus d'un jour",
       transform=b.transAxes, fontsize=9.4, color=INK2)
fig.text(0.5, 0.012, "Chiffres de l'article : FPR 0,007±0,01 pour l'autoencodeur, détection 174±212 ms, "
         "attaques DDoS de 20 à 90 s.",
         ha="center", fontsize=9.8, color=INK2)
save(fig, "p04_resultats.png")

# ------------------------------------------------------- p05 regression de l'article
fig, axs = newfig(10.0, 3.7, cols=2)
x1 = rng.uniform(0, 10, 9)
y1 = 0.006 + 0.0075 * x1 + rng.normal(0, .011, 9)
axs[0].scatter(x1, y1, s=46, color=INK2, zorder=4)
xx = np.linspace(0, 10, 50)
axs[0].plot(xx, 0.006 + 0.0075 * xx, color=AMBER, lw=2.2, zorder=3)
clean(axs[0], xl="variabilité du trafic entrant", yl="FPR moyen",
      title="Ce qui prédit les fausses alertes")
axs[0].text(.97, .06, "p = 0,019", ha="right", fontsize=11.5, color=AMBER, weight="bold",
            transform=axs[0].transAxes)
x2 = rng.uniform(0, 10, 9)
y2 = 0.25 + 0.62 * x2 + rng.normal(0, .55, 9)
axs[1].scatter(x2, y2, s=46, color=INK2, zorder=4)
axs[1].plot(xx, 0.25 + 0.62 * xx, color=GREEN, lw=2.2)
clean(axs[1], xl="volume maximal du trafic entrant", yl="temps de détection (s)",
      title="Ce qui prédit la lenteur")
axs[1].text(.97, .06, "p = 0,001", ha="right", fontsize=11.5, color=GREEN, weight="bold",
            transform=axs[1].transAxes)
fig.text(0.5, 0.012, "L'article utilise une régression pour hiérarchiser ses propres erreurs. "
         "Nuages de points schématiques, p-values issues de l'article.",
         ha="center", fontsize=9.8, color=INK2)
save(fig, "p05_regression.png")

# --------------------------------------------------------------- p06 architecture
fig, ax = newfig(10.0, 3.9)
blank(ax, (0, 12.9), (0, 5.0))
sizes = [115, 86, 57, 38, 28, 38, 57, 86, 115]
pcts = ["entrée", "75 %", "50 %", "33 %", "25 %", "33 %", "50 %", "75 %", "sortie"]
for i, (n, pc) in enumerate(zip(sizes, pcts)):
    h = n / 115 * 2.3
    c = GREEN if i < 4 else (AMBER if i == 4 else BLUE)
    x = 0.35 + i * 1.12
    ax.add_patch(plt.Rectangle((x, 1.55 - h / 2), .82, h, facecolor=c, alpha=.85, zorder=3))
    ax.text(x + .41, 1.55, str(n), ha="center", va="center", fontsize=10.5, color=BG,
            weight="bold", zorder=4)
    ax.text(x + .41, 1.55 - h / 2 - .26, pc, ha="center", fontsize=8.8, color=INK2)
    if i < 8:
        arr(ax, x + .86, 1.55, x + 1.24, 1.55, c=EDGE, lw=1.3)
ax.text(0.35, 4.55, "Un réseau de neurones qui doit se recopier lui-même",
        fontsize=13, weight="bold", color=INK)
ax.text(0.35, 4.05, "75 %, 50 %, 33 %, 25 % de la dimension d'entrée, puis la même séquence "
        "en ordre inverse", fontsize=10.2, color=INK2)
box(ax, 10.6, 2.25, 2.15, 1.5,
    "η : 0,003 → 0,028\nepochs : 100 → 800\n$tr^*$ : 0,004 → 0,074\n$ws^*$ : 20 → 82",
    fc=BG, ec=AMBER, tc=AMBER, fs=9.6)
ax.text(10.6, 3.92, "réglages par appareil", fontsize=10, color=AMBER, weight="bold")
fig.text(0.5, 0.012, "Architecture (75 %, 50 %, 33 %, 25 %) et plages d'hyperparamètres — "
         "tableau 3 de l'article. Un modèle par appareil, entraîné seulement sur du trafic bénin.",
         ha="center", fontsize=9.8, color=INK2)
save(fig, "p06_architecture.png")

# ---------------------------------------------------------------- p07 synthese
fig, ax = newfig(10.2, 4.3)
ax.set_facecolor(PANEL)
rows = [
    (r"$\hat{y}=w\,x+b$", "régression linéaire", "estimer un volume, un délai", "—", GREEN),
    (r"$E=\frac{1}{n}\sum_i (y_i-\hat{y}_i)^2$", "MSE + gradient", "le critère à optimiser", "—", GREEN),
    (r"$p=\sigma(w\,x+b)$", "classification", "malveillant / bénin (séance 1)", "—", GREEN),
    (r"$h=\sigma(W_1x+b_1)$", "couche cachée", "comporter deux équations", "XOR, seuils", GREEN),
    (r"$J=\sum_k\sum_{x\in C_k}\|x-\mu_k\|^2$", "k-means", "trier des flux sans étiquette", "menaces internes", AMBER),
    (r"$\hat{x}=f(g(x))$", "autoencodeur", "compresser puis reconstruire", "N-BaIoT", AMBER),
    (r"$a(x)=\|x-\hat{x}\|^2$", "détection d'anomalie", "le résidu devient l'alerte", "0,007 de FPR", AMBER),
]
top = 4.05
for i, (eq, name, quest, ref, c) in enumerate(rows):
    y = top - i * 0.545
    ax.add_patch(plt.Rectangle((0.30, y - 0.44), 12.3, 0.48, facecolor=PANEL2,
                               edgecolor=EDGE, lw=1.0, zorder=2))
    ax.add_patch(plt.Rectangle((0.30, y - 0.44), 0.10, 0.48, facecolor=c, edgecolor="none", zorder=3))
    ax.text(0.62, y - 0.20, eq, ha="left", va="center", fontsize=12.2, color=INK, zorder=4)
    ax.text(4.35, y - 0.20, name, ha="left", va="center", fontsize=10.6, color=c,
            weight="bold", zorder=4)
    ax.text(7.35, y - 0.20, quest, ha="left", va="center", fontsize=10.2, color=INK2, zorder=4)
    ax.text(10.65, y - 0.20, ref, ha="left", va="center", fontsize=10.2, color=INK2, zorder=4)
ax.text(0.62, top + 0.16, "équation", fontsize=10, color=INK2)
ax.text(4.35, top + 0.16, "modèle", fontsize=10, color=INK2)
ax.text(7.35, top + 0.16, "question résolue", fontsize=10, color=INK2)
ax.text(10.65, top + 0.16, "en cyber", fontsize=10, color=INK2)
ax.text(0.30, top + 0.52, "Sept lignes, sept modèles, un seul réflexe", fontsize=16,
        weight="bold", color=INK)
ax.set_xlim(0, 12.9); ax.set_ylim(0.10, 4.85); ax.axis("off")
save(fig, "p07_synthese.png")

# ---------------------------------------------------------------- p08 limites
fig, axs = newfig(10.0, 3.6, cols=2)
a = axs[0]
a.set_facecolor(PANEL)
lim = [
    ("Un modèle par appareil", "aucun transfert direct d'un objet à l'autre", AMBER),
    ("Entraîné sur du bénin", "une attaque imitant le normal reste invisible", AMBER),
    ("Le seuil est un choix", "0 % de FPR sur le jeu d'optimisation, pas sur le réseau", RED),
    ("Appareils imprévisibles", "le baby monitor : le plus gros trafic, le pire FPR", RED),
]
for i, (t1, t2, c) in enumerate(lim):
    y = .82 - i * .215
    a.text(.04, y, "▸ " + t1, fontsize=11.6, color=c, weight="bold", transform=a.transAxes)
    a.text(.09, y - .085, t2, fontsize=10.0, color=INK2, transform=a.transAxes, va="top")
a.set_xticks([]); a.set_yticks([]); a.grid(False)
clean(a, xl="", yl="", title="Ce que l'article ne prétend pas résoudre")
b = axs[1]
b.set_facecolor(PANEL)
b.text(.04, .88, "Et pour la suite ?", fontsize=13, weight="bold", color=INK, transform=b.transAxes)
b.text(.04, .70, "Les auteurs annoncent deux prolongements :", fontsize=10.6,
       color=INK2, transform=b.transAxes, va="top")
b.text(.07, .56, "▸ un score de prévisibilité du trafic, comme critère\n"
                 "  d'admission d'un objet sur le réseau",
       fontsize=10.6, color=GREEN, transform=b.transAxes, va="top")
b.text(.07, .33, "▸ le « transfer learning » : réutiliser un modèle appris\n"
                 "  sur un appareil identique dans un autre réseau",
       fontsize=10.6, color=BLUE, transform=b.transAxes, va="top")
b.text(.04, .12, "Deux questions ouvertes = deux sujets de TP.", fontsize=10.2,
       color=AMBER, transform=b.transAxes, va="top")
b.set_xticks([]); b.set_yticks([]); b.grid(False)
clean(b, xl="", yl="", title="Limites assumées et pistes annoncées")
fig.text(0.5, 0.012, "Limites et perspectives issues de la discussion de l'article.",
         ha="center", fontsize=9.8, color=INK2)
save(fig, "p08_limites.png")
