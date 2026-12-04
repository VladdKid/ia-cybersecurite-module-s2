import numpy as np
from style import *
from matplotlib.patches import Ellipse as mpl_ellipse
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.ensemble import IsolationForest

rng = np.random.default_rng(7)


def flows(n=520):
    """Quatre comportements réseau plausibles, sans étiquette affichée."""
    g = []
    g.append(rng.normal([15, 500], [2.0, 45], (n // 4, 2)))      # navigation normale
    g.append(rng.normal([48, 1500], [4.0, 90], (n // 4, 2)))     # sauvegarde / transfert
    g.append(rng.normal([2.5, 90], [0.6, 18], (n // 4, 2)))      # beaconing C2
    g.append(rng.normal([38, 260], [3.5, 40], (n // 4, 2)))      # scan lent (reconnaissance)
    return np.vstack(g)


X = flows()
XL = np.repeat([0, 1, 2, 3], len(X) // 4)
AX = "intervalle entre deux paquets (s)"
AY = "taille moyenne des paquets (octets)"

# ------------------------------------------------------ f20 superv vs non superv
fig, axs = newfig(9.8, 3.6, cols=2)
cmap = [GREEN, BLUE, AMBER, SAND]
NOMS = ["navigation", "gros transfert", "beaconing C2", "scan lent"]
OFFS = [(0, 190), (0, -260), (0, 190), (0, -260)]
a = axs[0]
for k in range(4):
    m = XL == k
    a.scatter(X[m, 0], X[m, 1], s=24, color=cmap[k], alpha=.85)
    cx, cy = X[m, 0].mean(), X[m, 1].mean()
    a.text(cx + OFFS[k][0], cy + OFFS[k][1], NOMS[k], ha="center", fontsize=10.2, color=cmap[k])
clean(a, xl=AX, yl=AY, title="Supervisé : les noms sont connus")
b = axs[1]
b.scatter(X[:, 0], X[:, 1], s=24, color=INK2, alpha=.75)
for k in range(4):
    m = XL == k
    cx, cy = X[m, 0].mean(), X[m, 1].mean()
    b.text(cx, cy + OFFS[k][1] * .55, "?", fontsize=24, ha="center", va="center",
           color=AMBER, weight="bold")
clean(b, xl=AX, yl="", title="Non supervisé : les points, pas les noms")
fig.text(0.5, 0.012, "En SOC, la colonne « y » n'existe presque jamais : "
         "personne n'a étiqueté l'attaque que vous cherchez.",
         ha="center", fontsize=10.5, color=INK2)
save(fig, "f20_sup_vs_unsup.png")

# ---------------------------------------------------------- f21 objectif kmeans
km = KMeans(n_clusters=4, n_init=25, random_state=3).fit(X)
cent = km.cluster_centers_
lab4 = km.labels_
fig, ax = newfig(7.6, 4.2)
for k in range(4):
    m = lab4 == k
    ax.scatter(X[m, 0], X[m, 1], s=26, color=cmap[k], alpha=.8, label=f"cluster {k+1}")
for k in range(4):
    m = X[lab4 == k]
    cx, cy = m[:, 0].mean(), m[:, 1].mean()
    ax.scatter(cx, cy, s=230, marker="X", color=INK, zorder=6, ec="none")
    for p in m[::17]:
        ax.plot([p[0], cx], [p[1], cy], color=INK2, lw=.8, alpha=.5, zorder=4)
    ax.text(cx + 1.6, cy + 105, r"$\mu_{%d}$" % (k + 1), ha="left", fontsize=12.5, color=INK,
            zorder=7)
clean(ax, xl=AX, yl=AY)
ax.set_title(r"Étape 5 — minimiser $J=\sum_k\sum_{x\in C_k}\|x-\mu_k\|^2$", fontsize=12.5, pad=12)
ax.legend(fontsize=9, labelcolor=INK, loc="lower right", ncol=2)
fig.text(0.5, 0.015, "Traits gris = écart de chaque flux à la moyenne de son cluster. "
         "K-means raccourcit tous ces traits à la fois.",
         ha="center", fontsize=10.2, color=INK2)
save(fig, "f21_kmeans_objectif.png")

# ------------------------------------------------------------- f22 kmeans étapes
def kmeans_steps(X, k, iters):
    c = X[rng.choice(len(X), k, replace=False)].copy()
    hist = []
    for it in range(iters):
        d = ((X[:, None, :] - c[None, :, :]) ** 2).sum(-1)
        lab = d.argmin(1)
        hist.append((c.copy(), lab.copy()))
        for j in range(k):
            if (lab == j).any():
                c[j] = X[lab == j].mean(0)
    d = ((X[:, None, :] - c[None, :, :]) ** 2).sum(-1)
    return hist, c, d.argmin(1)


hist, cf, lf = kmeans_steps(X, 4, 12)
picks = [0, 2, 5, 11]
titles = ["1. quatre centroïdes\nau hasard", "2. chaque point rejoint\nle plus proche",
          "3. le centroïde recale\nla moyenne", "4. plus rien ne bouge"]
fig, axs = newfig(9.9, 3.5, cols=4)
for a, it, t in zip(axs, picks, titles):
    c, lab = hist[it]
    for k in range(4):
        m = lab == k
        a.scatter(X[m, 0], X[m, 1], s=15, color=cmap[k], alpha=.75)
    a.scatter(c[:, 0], c[:, 1], s=170, marker="X", color=INK, ec=BG, lw=1.2, zorder=6)
    a.set_title(t, fontsize=10.0, color=INK, weight="bold", pad=6)
    a.grid(True, alpha=.22)
    a.set_xticks([]); a.set_yticks([])
    a.set_xlim(-8, 72); a.set_ylim(-160, 1900)
axs[0].set_ylabel(AY, fontsize=10.5)
def _J(c, lab):
    return float(((X - c[lab]) ** 2).sum())


ratio = _J(*hist[-1]) / _J(*hist[0])
axs[3].text(.97, .05, f"J divisé par {1/ratio:.1f}", transform=axs[3].transAxes,
            ha="right", fontsize=9.6, color=GREEN)
fig.text(0.5, 0.012, "Quatre instants sur 12 itérations. L'algorithme ne comprend pas les groupes : "
         "il raccourcit les distances aux centroïdes.",
         ha="center", fontsize=9.9, color=INK2)
save(fig, "f22_kmeans_etapes.png")

# --------------------------------------------------------------- f23 choix de k
Xs = (X - X.mean(0)) / X.std(0)
Ks = list(range(2, 9))
inertia, sil = [], []
for k in Ks:
    m = KMeans(n_clusters=k, n_init=12, random_state=0).fit(X)
    inertia.append(m.inertia_)
    sil.append(silhouette_score(Xs, m.labels_))
fig, axs = newfig(9.6, 3.4, cols=2)
a = axs[0]
a.plot(list(Ks), inertia, color=BLUE, lw=2.4, marker="o", ms=7)
a.axvline(4, color=AMBER, lw=1.4, ls="--")
a.annotate("« coude »\nk = 4 ?", xy=(4, inertia[2]), xytext=(5.2, inertia[0] * .55),
           fontsize=10.5, color=AMBER, arrowprops=dict(arrowstyle="->", color=AMBER))
clean(a, xl="k — nombre de clusters demandé", yl="J (inertie intra-cluster)",
      title="Le coude : J chute puis s'aplatit")
b = axs[1]
best = int(np.argmax(sil))
b.bar([str(k) for k in Ks], sil, color=[GREEN if k == Ks[best] else BLUE for k in Ks])
b.set_ylim(0, 1)
b.axhline(max(sil), color=GREEN, lw=1.2, ls=":")
clean(b, xl="k", yl="score de silhouette (0 → 1)",
      title="La silhouette : les clusters sont-ils compacts ?")
b.text((best + .5) / len(Ks), min(.97, max(sil) + .09), "le plus haut ici", ha="center",
       fontsize=9.6, color=GREEN, transform=b.transAxes)
fig.text(0.5, 0.012, "Aucun des deux graphiques ne dit ce que sont les groupes : "
         "c'est l'analyste qui nomme, donc qui décide.",
         ha="center", fontsize=10.5, color=INK2)
save(fig, "f23_choix_k.png")

# ------------------------------------------------------------------- f24 dbscan
Xs = (X - X.mean(0)) / X.std(0)
EPS = 0.20
db = DBSCAN(eps=EPS, min_samples=12).fit(Xs)
lb = db.labels_
noise = lb == -1
sd = X.std(0)
fig, axs = newfig(9.7, 3.6, cols=2)
a = axs[0]
cols_lab = {0: GREEN, 1: BLUE, 2: AMBER, 3: SAND}
for l in sorted(set(lb) - {-1}):
    m = lb == l
    a.scatter(X[m, 0], X[m, 1], s=24, color=cols_lab.get(l % 4, INK2), alpha=.85)
a.scatter(X[noise, 0], X[noise, 1], s=46, facecolor="none", edgecolor=RED, lw=1.5,
          label=f"bruit = anomalie ({noise.sum()} flux)")
p = X[XL == 2].mean(0)
a.add_patch(mpl_ellipse(p, EPS * sd[0], EPS * sd[1], facecolor="none", edgecolor=INK,
                        lw=1.6, ls="--"))
a.annotate("ε = rayon de voisinage", xy=(p[0] + EPS * sd[0], p[1] + EPS * sd[1]),
           xytext=(16, p[1] + 620), fontsize=10, color=INK,
           arrowprops=dict(arrowstyle="->", color=INK, lw=1.1))
clean(a, xl=AX, yl=AY, title="DBSCAN : la densité, pas le nombre", legend=True)
a.legend(fontsize=8.8, labelcolor=INK, loc="upper right")
b = axs[1]
t = np.arange(0, 60, 0.35)
b.plot(t, 900 + 60 * np.sin(t), color=GREEN, lw=1.6)
b.scatter(t[::4], 900 + 60 * np.sin(t[::4]), s=22, color=GREEN)
b.scatter(rng.uniform(0, 60, 26), rng.uniform(1500, 2100, 26), s=26, color=INK2, alpha=.7)
b.scatter([18.2, 33.6, 47.1], [1880, 1960, 1720], s=70, facecolor="none", edgecolor=RED, lw=1.8)
b.text(1.0, 2230, "3 appels sortants isolés → bruit pour DBSCAN,\nmais c'est l'alerte qu'on cherchait",
       fontsize=9.6, color=RED)
b.set_ylim(700, 2450)
clean(b, xl="temps (min)", yl="destinataires / requête",
      title="Beaconing régulier = cluster dense")
fig.text(0.5, 0.012, "Variables réduites avant calcul des distances. DBSCAN ne demande pas k : "
         "il demande « à quelle distance est-on encore ensemble ? ».",
         ha="center", fontsize=10.2, color=INK2)
save(fig, "f24_dbscan.png")

# --------------------------------------------------------------- f25 pca / tsne
Xh = np.vstack([rng.normal(mu, sd, (170, 22)) for mu, sd in
                [([2] * 22, 1.0), ([0] * 22, 1.0), ([-2] * 22, 1.0), ([1.5, -1.5] + [0] * 20, .8)]])
yh = np.repeat([0, 1, 2, 3], 170)
p2 = PCA(n_components=2, random_state=0).fit_transform(Xh)
ts = TSNE(n_components=2, perplexity=28, random_state=0, init="pca",
          learning_rate="auto").fit_transform(Xh)
fig, axs = newfig(9.6, 3.6, cols=2)
for a, P, t, c in [(axs[0], p2, "PCA — axes linéaires, variance maximale", BLUE),
                   (axs[1], ts, "t-SNE — voisins conservés, groupes isolés", AMBER)]:
    for k in range(4):
        m = yh == k
        a.scatter(P[m, 0], P[m, 1], s=22, color=cmap[k], alpha=.85)
    clean(a, title=t)
    a.set_xticks([]); a.set_yticks([])
axs[0].set_xlabel("composante 1")
axs[1].set_xlabel("dimension artificielle")
fig.text(0.5, 0.012, "22 statistiques ici, 115 dans un flux réel : elles ne s'affichent pas. "
         "On les projette en 2D pour regarder — et la projection change ce que vous verrez.",
         ha="center", fontsize=10.4, color=INK2)
save(fig, "f25_pca_tsne.png")

# ------------------------------------------------------- f26 anomalie par distance
cent_s = (cent - X.mean(0)) / X.std(0)
d2 = ((Xs[:, None, :] - cent_s[None, :, :]) ** 2).sum(-1)
dmin = d2.min(1)
order = np.argsort(dmin)[::-1]
thr = np.quantile(dmin, 0.97)
fig, axs = newfig(9.7, 3.5, cols=2)
a = axs[0]
y = np.sort(dmin)[::-1]
a.plot(range(len(y)), y, color=BLUE, lw=1.8)
a.axhline(thr, color=RED, lw=1.6, ls="--")
a.fill_between(range(len(y)), thr, y.max(), where=y > thr, color=RED, alpha=.25)
clean(a, xl="flux triés, du plus éloigné au plus proche",
      yl="distance² au centroïde le plus proche",
      title="Un seuil, et l'anomalie devient une liste")
a.text(.42, .82, f"au-dessus du seuil :\n{int((dmin > thr).sum())} flux à examiner",
       fontsize=10.5, color=RED, transform=a.transAxes)
b = axs[1]
for k in range(4):
    m = lab4 == k
    b.scatter(X[m, 0], X[m, 1], s=20, color=cmap[k], alpha=.55)
out = dmin > thr
b.scatter(X[out, 0], X[out, 1], s=78, facecolor="none", edgecolor=RED, lw=1.7)
clean(b, xl=AX, yl=AY, title="Les mêmes points, vus de dessus")
note(b, f"{out.sum()} flux hors norme sur {len(X)}  ·  seuil = 97e percentile",
     x=0.02, y=0.93, color=RED, size=10.2)
fig.text(0.5, 0.012, "Distance sur variables réduites. Le seuil est une décision "
         "d'exploitation, pas une propriété des données.",
         ha="center", fontsize=10.2, color=INK2)
save(fig, "f26_anomalie_seuil.png")

# ------------------------------------------------------------ f27 isolation forest
iso = IsolationForest(n_estimators=300, random_state=0).fit(X)
sc = -iso.score_samples(X)
fig, axs = newfig(9.7, 3.6, cols=2)
a = axs[0]
a.scatter(X[:, 0], X[:, 1], s=20, color=INK2, alpha=.5)
rare = int(np.argmax(sc))
dense = int(np.argmin(sc))
rx, ry = X[rare]
dx, dy = X[dense]
a.axvline(rx, color=RED, lw=1.6, ls="--")
a.axhline(ry, color=RED, lw=1.6, ls="--")
a.scatter(rx, ry, s=170, color=RED, zorder=6, ec=INK, lw=1.2)
a.annotate("isolé en 2 coupures", xy=(rx, ry), xytext=(.03, .90), textcoords="axes fraction",
           fontsize=10.8, color=RED, weight="bold",
           arrowprops=dict(arrowstyle="->", color=RED, lw=1.4))
for off in [-10, -6.5, -3, -1.0, 2.0, 5.5]:
    a.axvline(dx + off, color=BLUE, lw=1.0, alpha=.55, ls=":")
a.scatter(dx, dy, s=170, color=BLUE, zorder=6, ec=INK, lw=1.2)
a.annotate("encore mélangé après 6 coupures", xy=(dx, dy), xytext=(.60, .06),
           textcoords="axes fraction", fontsize=10.8, color=BLUE, weight="bold",
           arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.4))
clean(a, xl=AX, yl=AY, title="Isoler, pas classifier")
b = axs[1]
b.hist(sc, bins=30, color=BLUE, alpha=.9)
b.set_yscale("log")
q = np.quantile(sc, 0.97)
top = b.get_ylim()[1]
b.axvline(q, color=RED, lw=1.7, ls="--")
b.text(q * .995, top * .55, f"seuil → {int((sc > q).sum())} flux\nsur {len(sc)}",
       fontsize=10, color=RED, ha="right", va="center")
clean(b, xl="score (plus haut = plus rare)",
      yl="nombre de flux (échelle log)",
      title="Le score est une rareté, pas une classe")
fig.text(0.5, 0.012, "Aucun k à choisir, aucun centre à deviner : un point rare se sépare vite.",
         ha="center", fontsize=10.2, color=INK2)
save(fig, "f27_isolation_forest.png")

# ----------------------------------------------------------- f28 chaine threat hunting
fig, ax = newfig(10.2, 3.1)
ax.set_facecolor(PANEL); ax.axis("off")
stages = [("Flux NetFlow\n4 000 000 lignes", INK2), ("23 statistiques\npar fenêtre de temps", INK2),
          ("k-means / DBSCAN\n→ 12 groupes", AMBER), ("l'analyste nomme\nles groupes", GREEN),
          ("1 groupe = 40 hôtes\nqui beaconent", RED)]
x = 0.25
for i, (txt, c) in enumerate(stages):
    ax.add_patch(plt.Rectangle((x, 1.05), 2.05, 1.05, facecolor=PANEL2, edgecolor=c, lw=1.7))
    ax.text(x + 1.025, 1.575, txt, ha="center", va="center", fontsize=10.4, color=c)
    if i < 4:
        ax.annotate("", xy=(x + 2.35, 1.575), xytext=(x + 2.10, 1.575),
                    arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.8))
    x += 2.48
ax.text(0.25, 2.42, "Ce que le clustering change dans un SOC", fontsize=15.5, weight="bold", color=INK)
ax.text(0.25, 0.72, "On ne cherche plus une signature connue : on cherche « ces 40 machines "
         "se ressemblent et aucune ne devrait ».", fontsize=11, color=INK2)
ax.text(0.25, 0.34, "Résultat d'exploitation illustratif — pas un chiffre d'article.",
        fontsize=9.4, color=INK2)
ax.set_xlim(0, 12.6); ax.set_ylim(0, 2.75)
save(fig, "f28_threat_hunting.png")
