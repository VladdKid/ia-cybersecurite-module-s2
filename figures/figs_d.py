import numpy as np
from style import *
from collections import Counter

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


def entropie(nom):
    n = len(nom)
    c = Counter(nom)
    return -sum((k / n) * np.log(k / n) for k in c.values()), c


def fr(x, d=2):
    return f"{x:.{d}f}".replace(".", ",")


# les deux noms réellement mesurés sur cette page
NORMAL = "www.wikipedia.org"
AB = "abcdefghijklmnopqrstuvwxyz234567"
TUNNEL = "".join(rng.choice(list(AB), size=40)) + ".dnshax.se"
H_NORM, C_NORM = entropie(NORMAL)
H_TUN, C_TUN = entropie(TUNNEL)
H_MAX = np.log(32)
MESURES = (len(NORMAL), H_NORM, len(TUNNEL), H_TUN)

# ------------------------------------------------------------ p01 le probleme
fig, ax = newfig(10.2, 4.0)
blank(ax, (0, 12.9), (0, 5.3))
ax.text(0.25, 5.00, "Le seul trou que le pare-feu laisse ouvert : le port 53",
        fontsize=13.5, weight="bold", color=INK)
ax.text(0.25, 4.56, "Berg & Forsberg, 2019 — arXiv:1906.11246. Le DNS est réputé sûr, "
        "donc filtré sans être regardé.", fontsize=10, color=INK2)
# le pare-feu, avec son trou
for y0, h0 in [(0.95, 1.25), (3.05, 1.10)]:
    ax.add_patch(plt.Rectangle((5.95, y0), 0.75, h0, facecolor=EDGE, edgecolor=RED, lw=1.6, zorder=3))
ax.add_patch(plt.Rectangle((5.95, 2.20), 0.75, 0.85, facecolor=BG, edgecolor=GREEN,
                           lw=1.8, ls="--", zorder=3))
ax.text(6.32, 4.22, "PARE-FEU", fontsize=9.5, color=RED, ha="center", weight="bold")
ax.text(6.32, 2.62, "53\nUDP", fontsize=8.6, color=GREEN, ha="center", va="center",
        weight="bold")
# lane du haut : DNS normal
box(ax, 0.35, 3.30, 2.30, 0.85, "poste de travail", ec=BLUE, fs=9.6)
box(ax, 9.90, 3.30, 2.65, 0.85, "résolveur DNS\nrécursif", ec=BLUE, fs=9.6)
arr(ax, 2.70, 3.72, 5.90, 2.85, c=INK2)
arr(ax, 6.75, 2.85, 9.85, 3.72, c=INK2)
ax.text(0.35, 3.05, "requête :  " + NORMAL, fontsize=9.4, color=INK)
ax.text(0.35, 2.72, f"{len(NORMAL)} octets de nom, 1 mot lisible, destination connue",
        fontsize=8.8, color=INK2)
# lane du bas : tunnel
box(ax, 0.35, 1.30, 2.30, 0.85, "poste compromis", ec=RED, tc=RED, fs=9.6)
box(ax, 9.90, 1.30, 2.65, 0.85, "serveur autoritaire\ndnshax.se + dnscat2", ec=RED, tc=RED, fs=8.6)
arr(ax, 2.70, 1.72, 5.90, 2.45, c=RED)
arr(ax, 6.75, 2.45, 9.85, 1.72, c=RED)
ax.text(0.35, 1.05, "requête :  " + TUNNEL[:20] + "…dnshax.se", fontsize=9.4, color=RED)
ax.text(0.35, 0.72, f"{len(TUNNEL)} octets de nom, type TXT, un sous-domaine aléatoire à chaque paquet",
        fontsize=8.8, color=INK2)
ax.text(6.55, 0.30, "la session SSH / SFTP / Telnet est découpée, puis écrite dans le nom",
        fontsize=9.6, color=AMBER)
fig.text(0.5, 0.012, "Même port, même protocole, même traversée du pare-feu : seule la "
         "statistique du nom sépare les deux lignes.",
         ha="center", fontsize=10.2, color=INK2)
save(fig, "p01_probleme.png")

# ------------------------------------------------------- p02 trois variables
fig, ax = newfig(10.2, 4.2)
blank(ax, (0, 12.9), (0, 5.4))
ax.text(0.25, 5.12, "Trois variables par requête — une seule formule", fontsize=13.5,
        weight="bold", color=INK)
ax.text(0.25, 4.70, "L'équation du module 3 (somme pondérée) suffit à peine ici : "
        "la première variable est déjà un calcul sur les octets du nom.",
        fontsize=9.8, color=INK2)
box(ax, 0.30, 3.45, 5.55, 1.00, "\n" + NORMAL, ec=BLUE, tc=INK, fs=11.5)
box(ax, 0.30, 2.10, 5.55, 1.00, "\n" + TUNNEL[:26] + "…dnshax.se", ec=RED, tc=INK, fs=8.6)
ax.text(0.48, 4.22, "nom bénin", fontsize=8.4, color=BLUE, va="top")
ax.text(0.48, 2.87, "nom tunnelisé", fontsize=8.4, color=RED, va="top")
rows = [("longueur du nom", f"{len(NORMAL)} octets", f"{len(TUNNEL)} octets"),
        ("entropie du nom", fr(H_NORM), fr(H_TUN))]
for i, (lab, v1, v2) in enumerate(rows):
    y = 1.68 - i * 0.48
    ax.text(0.30, y, lab, fontsize=9.6, color=INK2, va="center")
    ax.text(3.05, y, v1, fontsize=9.6, color=BLUE, va="center", ha="center")
    ax.text(5.10, y, v2, fontsize=9.6, color=RED, va="center", ha="center")
ax.text(0.30, 0.72, "3ᵉ variable : longueur du paquet IP,\n"
        "requête et réponse — un nom long gonfle le paquet.", fontsize=9.2, color=INK2,
        va="top")
# panneau droit : la formule + les deux histogrammes
ax.add_patch(plt.Rectangle((6.30, 0.30), 6.35, 4.32, facecolor=BG, edgecolor=EDGE, lw=1.4))
ax.text(9.47, 4.48, "entropie de Shannon, sur les octets du nom", fontsize=10,
        color=AMBER, ha="center", weight="bold")
ax.text(9.47, 3.86, r"$H(X) = -\sum_{k=1}^{n} p_k \ln p_k$", fontsize=13.5, color=INK, ha="center")
ECH = 3.30
BASE = 2.60
for j, (nom, cnt, col, hval) in enumerate([(NORMAL, C_NORM, BLUE, H_NORM),
                                           (TUNNEL, C_TUN, RED, H_TUN)]):
    top = cnt.most_common(9)
    vals = np.array([c / len(nom) for _, c in top])
    x0 = 6.80 + j * 3.05
    ax.bar(x0 + np.arange(len(top)) * 0.31, vals * ECH, bottom=BASE, width=0.25,
           color=col, alpha=.85, zorder=4)
    ax.text(x0 + 1.24, 3.52, f"{len(cnt)} octets distincts", fontsize=7.8,
            color=INK2, ha="center")
    ax.text(x0 + 1.24, 2.24, f"H = {fr(hval)}", fontsize=13.5, color=col, ha="center",
            weight="bold")
    ax.text(x0 + 1.24, 1.92, f"octet le plus fréquent : {fr(vals.max())}",
            fontsize=8.0, color=INK2, ha="center")
ax.plot([6.62, 12.48], [BASE + ECH / 32, BASE + ECH / 32], color=INK2, lw=1.0, ls=":", zorder=5)
ax.text(6.62, 1.48, "Plus les barres collent à la pointillée — 1/32, un tirage\n"
        f"parfaitement à plat — plus H monte. Plafond : ln 32 = {fr(H_MAX)}.",
        fontsize=9.2, color=INK2, va="top")
ax.text(6.62, 0.62, f"Le nom tunnelisé : {H_TUN / H_MAX * 100:.0f} % du plafond. "
        f"Le nom utile : {H_NORM / H_MAX * 100:.0f} %.", fontsize=9.8, color=INK)
fig.text(0.5, 0.012, f"Les deux noms et les deux entropies sont calculés sur cette page, "
         f"pas recopiés de l'article : {fr(H_NORM)} contre {fr(H_TUN)} "
         f"(plafond théorique {fr(H_MAX)} sur 32 symboles).",
         ha="center", fontsize=9.8, color=INK2)
save(fig, "p02_variables.png")

# ------------------------------------------------------ p03 dispositif
fig, ax = newfig(10.2, 4.0)
blank(ax, (0, 12.9), (0, 5.3))
ax.text(0.25, 5.00, "Fabriquer un jeu de données d'attaque, soi-même", fontsize=13.5,
        weight="bold", color=INK)
ax.text(0.25, 4.58, "Section 3.2 : « abusing the DNS-protocol can be considered malicious or "
        "even illegal ». D'où un laboratoire maison.", fontsize=10, color=INK2)
etapes = [("labo isolé\nVMs + dnscat2", RED), ("tcpdump\nsur l'hôte", BLUE),
          ("> 4 Go\nde .pcap", BLUE), ("scapy\nextraction", GREEN),
          ("≈ 229 Mo\nde CSV", GREEN), ("scikit-learn\nMLP / RF", AMBER)]
for i, (t, c) in enumerate(etapes):
    x = 0.30 + i * 2.12
    box(ax, x, 3.10, 1.92, 1.05, t, ec=c, fs=9.0)
    if i < 5:
        arr(ax, x + 1.94, 3.62, x + 2.10, 3.62)
stats = [("bénin", "CAIDA — ≈ 1 GiB de vrai trafic DNS, en pcap gzippés"),
         ("malveillant", "SSH, SFTP, Telnet tunnelisés par dnscat2, domaine dnshax.se"),
         ("volume", "1 101 594 requêtes+réponses par protocole, 4 406 376 au total"),
         ("évaluation", "20-fold cross-validation, puis test de Friedman + Holm")]
for i, (k, v) in enumerate(stats):
    y = 2.25 - i * 0.52
    ax.text(0.30, y, k, fontsize=9.6, color=AMBER, va="center", weight="bold")
    ax.text(2.15, y, v, fontsize=9.6, color=INK, va="center")
ax.add_patch(plt.Rectangle((9.55, 0.55), 3.10, 1.95, facecolor=PANEL2, edgecolor=GREEN, lw=1.8))
ax.text(11.10, 2.10, "place de stockage", fontsize=9.2, color=INK2, ha="center")
ax.text(11.10, 1.52, "− 95 %", fontsize=25, color=GREEN, ha="center", weight="bold")
ax.text(11.10, 0.86, "4 Go de paquets bruts\ndevenus 229 Mo de variables", fontsize=8.4,
        color=INK2, ha="center")
fig.text(0.5, 0.012, "C'est le même geste qu'en séance : on ne garde pas la donnée, on garde "
         "trois statistiques qui la résument.",
         ha="center", fontsize=10.2, color=INK2)
save(fig, "p03_dispositif.png")

# ------------------------------------------------------- p04 les six algorithmes
fig, ax = newfig(10.2, 4.0)
blank(ax, (0, 12.9), (0, 5.3))
ax.text(0.25, 5.00, "Deux modèles, trois jeux de variables : six algorithmes comparés",
        fontsize=13.5, weight="bold", color=INK)
ax.text(0.25, 4.58, "Tableau 2 de l'article. Le message du module 3 tient en une ligne : "
        "mêmes nombres, deux familles de modèles.", fontsize=10, color=INK2)
# MLP
ax.add_patch(plt.Rectangle((0.30, 1.95), 5.90, 2.35, facecolor=BG, edgecolor=EDGE, lw=1.4))
ax.text(3.25, 4.08, "Réseau de neurones (multicouche)", fontsize=10, color=AMBER,
        ha="center", weight="bold")
lay = [(0.85, 3), (2.55, 4), (4.25, 4), (5.55, 1)]
pos = {}
for li, (x, n) in enumerate(lay):
    ys = np.linspace(2.48, 3.72, n)
    pos[li] = list(zip([x] * n, ys))
    for y in ys:
        ax.add_patch(plt.Circle((x, y), 0.13, facecolor=PANEL2, edgecolor=BLUE, lw=1.5, zorder=5))
for li in range(3):
    for (xa, ya) in pos[li]:
        for (xb, yb) in pos[li + 1]:
            ax.plot([xa + .13, xb - .13], [ya, yb], color=EDGE, lw=.5, alpha=.55, zorder=2)
ax.text(0.85, 2.20, "3 variables", fontsize=8.2, color=INK2, ha="center")
ax.text(5.55, 2.20, "classe", fontsize=8.2, color=INK2, ha="center")
# foret
ax.add_patch(plt.Rectangle((6.60, 1.95), 5.90, 2.35, facecolor=BG, edgecolor=EDGE, lw=1.4))
ax.text(9.55, 4.08, "Forêt aléatoire", fontsize=10, color=AMBER, ha="center", weight="bold")
for i in range(5):
    x = 7.30 + i * 1.08
    root = (x, 3.66)
    mid = [(x - .34, 3.22), (x + .34, 3.22)]
    leaf = [(x - .48, 2.78), (x - .20, 2.78), (x + .20, 2.78), (x + .48, 2.78)]
    for m in mid:
        ax.plot([root[0], m[0]], [root[1], m[1]], color=GREEN, lw=1.1, zorder=3)
    for k, m in enumerate(mid):
        for l in leaf[2 * k:2 * k + 2]:
            ax.plot([m[0], l[0]], [m[1], l[1]], color=GREEN, lw=1.0, alpha=.8, zorder=3)
    for pth in [root] + mid + leaf:
        ax.add_patch(plt.Circle(pth, 0.055, facecolor=GREEN, edgecolor="none", zorder=4))
ax.text(9.55, 2.32, "des centaines d'arbres, puis un vote", fontsize=8.6, color=INK2, ha="center")
# les trois jeux
jeux = [("Query", "requêtes seules", BLUE), ("Full", "requêtes + réponses", GREEN),
        ("Response", "réponses seules", AMBER)]
for i, (k, v, c) in enumerate(jeux):
    x = 0.30 + i * 4.25
    box(ax, x, 0.55, 4.05, 0.95, f"{k}   —   {v}", ec=c, fs=10.0)
fig.text(0.5, 0.012, "Chaque combinaison modèle × jeu de variables est un algorithme à part "
         "entière, évalué sur les 20 plis.",
         ha="center", fontsize=10.2, color=INK2)
save(fig, "p04_algorithmes.png")

# ------------------------------------------------------- p05 resultats
fig, axs = newfig(10.2, 3.9, cols=2)
acc = {"Query": (0.819, 0.817), "Full": (0.830, 0.839), "Response": (0.585, 0.821)}
labels = list(acc)
xs = np.arange(3)
axs[0].bar(xs - 0.19, [acc[k][0] for k in labels], 0.34, color=AMBER, label="réseau de neurones")
axs[0].bar(xs + 0.19, [acc[k][1] for k in labels], 0.34, color=TEAL, label="forêt aléatoire")
for i, k in enumerate(labels):
    for dx, v, c in [(-0.19, acc[k][0], AMBER), (0.19, acc[k][1], TEAL)]:
        axs[0].text(i + dx, v + 0.015, f"{v:.3f}".replace(".", ","), ha="center",
                    fontsize=9.6, color=c, weight="bold")
axs[0].set_ylim(0.45, 1.06)
axs[0].set_xticks(xs)
axs[0].set_xticklabels(["requêtes\nseules", "requêtes\n+ réponses", "réponses\nseules"])
clean(axs[0], yl="exactitude", title="Le jeu de variables change tout, pour un seul modèle",
      legend=True)
axs[0].legend(loc="upper center", ncol=2, fontsize=9.5)
axs[0].axhline(0.830, color=INK2, lw=1, ls=":")
axs[0].annotate("0,585 : le réseau s'effondre", xy=(1.81, 0.60), xytext=(1.98, 0.90),
                fontsize=9.4, color=RED, ha="center", va="center",
                arrowprops=dict(arrowstyle="->", color=RED, lw=1.3))
# droite : ce que chaque modele retient
prot = ["DNS\nnormal", "SFTP", "SSH", "Telnet"]
rapp_nn = [1.000, 0.999, 0.977, 0.345]
rapp_rf = [1.000, 0.999, 0.747, 0.610]
axs[1].barh(np.arange(4) - 0.17, rapp_nn, 0.3, color=AMBER, label="réseau de neurones")
axs[1].barh(np.arange(4) + 0.17, rapp_rf, 0.3, color=TEAL, label="forêt aléatoire")
for i in range(4):
    axs[1].text(rapp_nn[i] + 0.02, i - 0.17, f"{rapp_nn[i]:.3f}".replace(".", ","),
                va="center", fontsize=9.2, color=AMBER)
    axs[1].text(rapp_rf[i] + 0.02, i + 0.17, f"{rapp_rf[i]:.3f}".replace(".", ","),
                va="center", fontsize=9.2, color=TEAL)
axs[1].set_yticks(range(4)); axs[1].set_yticklabels(prot, fontsize=9.5)
axs[1].set_xlim(0, 1.30)
axs[1].invert_yaxis()
clean(axs[1], xl="rappel (jeu complet)", title="Le normal est trivial, le Telnet non", legend=True)
axs[1].legend(loc="lower right", fontsize=9.5)
fig.text(0.5, 0.012, "Tableaux 3, 4 et 5 de Berg & Forsberg, arXiv:1906.11246 — chiffres tels "
         "que publiés, recopiés sans recalcul.",
         ha="center", fontsize=9.8, color=INK2)
save(fig, "p05_resultats.png")

# --------------------------------------------------- p06 ou le modele se trompe
fig, ax = newfig(10.2, 3.9)
blank(ax, (0, 12.9), (0, 5.2))
ax.text(0.25, 4.95, "Lire une matrice de confusion sans matrice de confusion",
        fontsize=13.5, weight="bold", color=INK)
ax.text(0.25, 4.55, "Tableau 3 (jeu complet) : précision et rappel se lisent ensemble, "
        "et racontent une histoire.", fontsize=10, color=INK2)
t3 = [("DNS", 1.000, 1.000, 1.000, 1.000), ("SFTP", 1.000, 0.999, 1.000, 0.999),
      ("SSH", 0.599, 0.977, 0.657, 0.747), ("Telnet", 0.936, 0.345, 0.706, 0.610)]
ax.text(3.60, 4.16, "réseau de neurones", fontsize=10, color=AMBER, weight="bold", ha="center")
ax.text(10.20, 4.16, "forêt aléatoire", fontsize=10, color=TEAL, weight="bold", ha="center")
ax.text(0.30, 4.16, "P = précision\nR = rappel", fontsize=8.6, color=INK2, va="center")


def paire(x0, yc, p, r, c):
    for k, v in enumerate([p, r]):
        y = yc - 0.06 - k * 0.35
        if k == 0:
            ax.barh(y, v * 3.30, 0.26, left=x0, color=c, zorder=4)
        else:
            ax.barh(y, v * 3.30, 0.26, left=x0, facecolor="none", edgecolor=c, lw=1.5, zorder=4)
        ax.text(x0 - 0.16, y, "P" if k == 0 else "R", fontsize=8.8, color=INK2,
                ha="right", va="center")
        ax.text(x0 + v * 3.30 + 0.10, y, f"{v:.3f}".replace(".", ","), fontsize=8.8,
                color=c, va="center")


for i, (nom, pnn, rnn, prf, rrf) in enumerate(t3):
    yc = 3.86 - i * 0.78
    ax.text(0.30, yc - 0.21, nom, fontsize=10.2, color=INK, va="center", weight="bold")
    paire(2.05, yc, pnn, rnn, AMBER)
    paire(8.65, yc, prf, rrf, TEAL)
    ax.plot([7.05, 7.05], [1.00, 4.32], color=EDGE, lw=1.0, zorder=2)
ax.text(0.30, 0.62, "Le réseau de neurones annonce SSH presque tout le temps : rappel 0,977 "
        "mais précision 0,599.", fontsize=10.2, color=INK)
ax.text(0.30, 0.28, "Et il rate deux Telnet sur trois (rappel 0,345) — la forêt, elle, descend "
        "à 0,610 sans s'effondrer.", fontsize=10.2, color=RED)
fig.text(0.5, 0.012, "Barres tracées à partir des valeurs publiées ; l'échelle est identique "
         "dans les deux panneaux.",
         ha="center", fontsize=9.8, color=INK2)
save(fig, "p06_erreurs.png")

# --------------------------------------------------- p07 est-ce reel ?
fig, ax = newfig(10.2, 3.9)
blank(ax, (0, 12.9), (0, 5.2))
ax.text(0.25, 4.95, "La différence est-elle réelle, ou est-ce du bruit ?", fontsize=13.5,
        weight="bold", color=INK)
ax.text(0.25, 4.55, "Section 4.4 : six algorithmes, vingt plis, un test de Friedman puis un "
        "post-hoc de Holm.", fontsize=10, color=INK2)
ax.add_patch(plt.Rectangle((0.30, 2.45), 6.05, 1.75, facecolor=BG, edgecolor=EDGE, lw=1.4))
ax.text(0.55, 3.92, "statistique F du test de Friedman", fontsize=9.4, color=INK2)
ax.text(0.55, 3.08, "154,970", fontsize=23, color=GREEN, weight="bold")
ax.text(3.20, 3.42, "contre une valeur critique de", fontsize=9.4, color=INK2, ha="left")
ax.text(3.20, 2.98, "2,310", fontsize=17, color=AMBER, weight="bold", ha="left")
ax.text(0.30, 2.18, "degrés de liberté 5 et 95, α = 0,05 :", fontsize=9.6, color=INK, va="top")
ax.text(0.30, 1.86, "l'écart entre les six algorithmes n'est pas un hasard.", fontsize=9.6,
        color=INK, va="top")
ph = [("Réponse, réseau de neurones", "7,429", "0,000", True),
      ("Complet, forêt aléatoire", "−6,857", "0,000", True),
      ("Requête, forêt aléatoire", "3,786", "0,000", True),
      ("Complet, réseau de neurones", "−3,286", "0,000", True),
      ("Réponse, forêt aléatoire", "0,643", "0,211", False)]
ax.text(6.85, 4.12, "post-hoc de Holm : chaque algorithme face à la référence", fontsize=9.6,
        color=AMBER, weight="bold")
ax.text(10.60, 3.86, "z", fontsize=8.6, color=INK2, ha="center")
ax.text(12.15, 3.86, "p", fontsize=8.6, color=INK2, ha="center")
for i, (nom, z, p, rej) in enumerate(ph):
    y = 3.55 - i * 0.55
    c = RED if rej else GREEN
    ax.text(6.85, y, nom, fontsize=9.4, color=INK, va="center")
    ax.text(10.60, y, f"z = {z}", fontsize=9.0, color=INK2, va="center", ha="center")
    ax.text(12.15, y, f"p = {p}", fontsize=9.0, color=c, va="center", ha="center", weight="bold")
ax.plot([6.85, 12.65], [1.05, 1.05], color=EDGE, lw=1.0)
ax.text(6.85, 0.80, "Seul ce couple n'est pas distinguable de la référence :",
        fontsize=9.8, color=GREEN, va="top")
ax.text(6.85, 0.48, "les réponses seules + une forêt aléatoire.",
        fontsize=9.8, color=GREEN, va="top")
fig.text(0.5, 0.012, "Tableau 6 de l'article. Le message n'est pas « ce modèle est meilleur » "
         "mais « ces six algorithmes ne sont pas interchangeables ».",
         ha="center", fontsize=10.2, color=INK2)
save(fig, "p07_signification.png")

# --------------------------------------------------- p08 limites
fig, ax = newfig(10.2, 4.0)
blank(ax, (0, 12.9), (0, 5.3))
ax.text(0.25, 5.02, "Ce que l'article montre — et ce qu'il ne montre pas", fontsize=13.5,
        weight="bold", color=INK)
montre = ["Trois variables suffisent à voir un tunnel.",
          "Requête ET réponse battent chaque moitié seule.",
          "− 95 % de stockage : des stats, pas des paquets.",
          "Une forêt tient tête à un réseau de neurones.",
          "Jeu de données et pcap publiés : reproductible."]
limites = ["Un seul outil de tunnel (dnscat2), trois protocoles.",
           "Trafic légitime de CAIDA, attaque venue d'un labo.",
           "0,83 d'exactitude = une requête sur six ratée.",
           "Ni taux de faux positifs, ni délai de détection.",
           "Preprint arXiv : pas encore relu par des pairs."]
ax.add_patch(plt.Rectangle((0.30, 0.45), 6.05, 4.25, facecolor=BG, edgecolor=GREEN, lw=1.6))
ax.add_patch(plt.Rectangle((6.75, 0.45), 5.90, 4.25, facecolor=BG, edgecolor=RED, lw=1.6))
ax.text(3.32, 4.42, "À RETENIR", fontsize=10, color=GREEN, ha="center", weight="bold")
ax.text(9.70, 4.42, "À DISCUTER", fontsize=10, color=RED, ha="center", weight="bold")
for i, t in enumerate(montre):
    ax.text(0.55, 3.95 - i * 0.72, "▸  " + t, fontsize=9.8, color=INK, va="top")
for i, t in enumerate(limites):
    ax.text(7.00, 3.95 - i * 0.72, "▸  " + t, fontsize=9.8, color=INK, va="top")
fig.text(0.5, 0.012, "Séance suivante : reproduire l'idée en TP sur un autre outil, et mesurer "
         "ce que l'article ne mesure pas.",
         ha="center", fontsize=10.2, color=INK2)
save(fig, "p08_limites.png")

print("mesures p02 :", MESURES, "H_max", round(H_MAX, 3))
