import numpy as np
from style import *
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.ensemble import IsolationForest

rng = np.random.default_rng(7)
CHIFFRES = {}


def sessions(n=520):
    """Quatre profils d'usage d'un service, sans étiquette affichée."""
    g = []
    g.append(rng.normal([2.2, 6.2], [0.85, 1.5], (n // 4, 2)))     # peu souvent, assez longtemps
    g.append(rng.normal([14.5, 41.0], [2.6, 6.5], (n // 4, 2)))    # souvent, longues sessions
    g.append(rng.normal([2.6, 38.0], [0.9, 5.0], (n // 4, 2)))     # rare mais très long
    g.append(rng.normal([9.2, 17.0], [2.0, 4.0], (n // 4, 2)))     # usage quotidien équilibré
    return np.vstack(g)


X = sessions()
XL = np.repeat([0, 1, 2, 3], len(X) // 4)
AX = "connexions par semaine"
AY = "durée moyenne (min)"
cmap = [GREEN, BLUE, AMBER, SAND]
NOMS = ["petits usages", "gros utilisateurs", "sessions longues", "usage équilibré"]

# ------------------------------------------------------ f20 superv vs non superv
fig, axs = newfig(9.8, 3.6, cols=2)
a = axs[0]
for k in range(4):
    m = XL == k
    a.scatter(X[m, 0], X[m, 1], s=24, color=cmap[k], alpha=.85, label=NOMS[k])
clean(a, xl=AX, yl=AY, title="Supervisé : les noms sont connus")
a.legend(loc="lower right", fontsize=9.2, labelcolor=INK, ncol=2,
         framealpha=.9, facecolor=BG, edgecolor=EDGE)
b = axs[1]
b.scatter(X[:, 0], X[:, 1], s=24, color=INK2, alpha=.75)
for k in range(4):
    m = XL == k
    cx, cy = X[m, 0].mean(), X[m, 1].mean()
    b.scatter(cx, cy, s=430, facecolor="none", edgecolor=AMBER, lw=2.2, zorder=5)
    b.text(cx, cy, "?", fontsize=19, ha="center", va="center", color=AMBER,
           weight="bold", zorder=6)
clean(b, xl=AX, yl="", title="Non supervisé : les points, pas les noms")
fig.text(0.5, 0.012, "Ici, personne n'a rempli la colonne « segment » : "
         "les groupes doivent sortir des coordonnées, pas d'une liste déjà écrite.",
         ha="center", fontsize=10.5, color=INK2)
save(fig, "f20_sup_vs_unsup.png")

# ---------------------------------------------------------- f21 objectif kmeans
km = KMeans(n_clusters=4, n_init=25, random_state=3).fit(X)
cent = km.cluster_centers_
lab4 = km.labels_
fig, ax = newfig(7.6, 4.2)
for k in range(4):
    m = lab4 == k
    ax.scatter(X[m, 0], X[m, 1], s=26, color=cmap[k], alpha=.8, label=f"groupe {k+1}")
for k in range(4):
    m = X[lab4 == k]
    cx, cy = m[:, 0].mean(), m[:, 1].mean()
    ax.scatter(cx, cy, s=230, marker="X", color=INK, zorder=6, ec="none")
    for p in m[::17]:
        ax.plot([p[0], cx], [p[1], cy], color=INK2, lw=.8, alpha=.5, zorder=4)
    ax.text(cx + 0.7, cy + 2.6, r"$\mu_{%d}$" % (k + 1), ha="left", fontsize=12.5, color=INK,
            zorder=8, bbox=dict(boxstyle="round,pad=0.16", fc=BG, ec="none", alpha=.85))
clean(ax, xl=AX, yl=AY)
ax.set_title(r"Étape 5 — minimiser $J=\sum_k\sum_{x\in C_k}\|x-\mu_k\|^2$", fontsize=12.5, pad=12)
ax.legend(fontsize=9, labelcolor=INK, loc="lower right", ncol=2,
          framealpha=.9, facecolor=BG, edgecolor=EDGE)
fig.text(0.5, 0.015, "Traits gris = écart de chaque client à la moyenne de son groupe. "
         "K-means raccourcit tous ces traits à la fois.",
         ha="center", fontsize=10.2, color=INK2)
CHIFFRES["J"] = (float(km.inertia_), float(np.sum((X - X.mean(0)) ** 2)))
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
    a.set_xlim(-1.5, 23.5); a.set_ylim(-4, 62)
axs[0].set_ylabel(AY, fontsize=10.5)
def _J(c, lab):
    return float(((X - c[lab]) ** 2).sum())


ratio = _J(*hist[-1]) / _J(*hist[0])
axs[3].text(.97, .05, f"J divisé par {1/ratio:.1f}", transform=axs[3].transAxes,
            ha="right", fontsize=9.6, color=GREEN)
fig.text(0.5, 0.012, "Quatre instants sur 12 itérations. L'algorithme ne comprend pas les groupes : "
         "il raccourcit les distances aux centroïdes.",
         ha="center", fontsize=9.9, color=INK2)
CHIFFRES["etapes"] = (1 / ratio, _J(*hist[0]), _J(*hist[-1]))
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
clean(a, xl="k — nombre de groupes demandé", yl="J (inertie intra-groupe)",
      title="Le coude : J chute puis s'aplatit")
b = axs[1]
best = int(np.argmax(sil))
b.bar([str(k) for k in Ks], sil, color=[GREEN if k == Ks[best] else BLUE for k in Ks])
b.set_ylim(0, 1)
b.axhline(max(sil), color=GREEN, lw=1.2, ls=":")
clean(b, xl="k", yl="score de silhouette (0 → 1)",
      title="La silhouette : les groupes sont-ils compacts ?")
b.text((best + .5) / len(Ks), min(.97, max(sil) + .09), "le plus haut ici", ha="center",
       fontsize=9.6, color=GREEN, transform=b.transAxes)
fig.text(0.5, 0.012, "Aucun des deux graphiques ne dit ce que sont les groupes : "
         "c'est l'analyste qui nomme, donc qui décide.",
         ha="center", fontsize=10.5, color=INK2)
CHIFFRES["k"] = dict(zip(Ks, np.round(sil, 3)))
CHIFFRES["k_best"] = Ks[best]
save(fig, "f23_choix_k.png")

# ------------------------------------------------------------------- f24 dbscan
Xs = (X - X.mean(0)) / X.std(0)
EPS = 0.30
db = DBSCAN(eps=EPS, min_samples=12).fit(Xs)
lb = db.labels_
noise = lb == -1
fig, axs = newfig(9.7, 3.6, cols=2)
a = axs[0]
cols_lab = {0: GREEN, 1: BLUE, 2: AMBER, 3: SAND}
for l in sorted(set(lb) - {-1}):
    m = lb == l
    a.scatter(X[m, 0], X[m, 1], s=24, color=cols_lab.get(l % 4, INK2), alpha=.85)
a.scatter(X[noise, 0], X[noise, 1], s=46, facecolor="none", edgecolor=RED, lw=1.5,
          label=f"bruit = hors norme ({noise.sum()} clients)")
clean(a, xl=AX, yl=AY, title="DBSCAN : la densité, pas le nombre", legend=True)
a.legend(fontsize=8.8, labelcolor=INK, loc="lower right",
         framealpha=.9, facecolor=BG, edgecolor=EDGE)
b = axs[1]
b.set_facecolor(PANEL2)
b1 = rng.normal([2.2, 1.8], [.42, .42], (20, 2))
b2 = rng.normal([7.0, 1.5], [.38, .38], (16, 2))
b.scatter(b1[:, 0], b1[:, 1], s=26, color=SAND, alpha=.9, zorder=3)
b.scatter(b2[:, 0], b2[:, 1], s=26, color=BLUE, alpha=.9, zorder=3)
iso_pts = [(4.6, 4.6), (8.9, 4.3), (1.0, 4.9)]
b.scatter([p[0] for p in iso_pts], [p[1] for p in iso_pts], s=34, color=RED, zorder=4)
b.add_patch(plt.Circle((2.2, 1.8), .8, facecolor="none", edgecolor=INK, lw=1.8, zorder=5))
b.add_patch(plt.Circle((4.6, 4.6), .8, facecolor="none", edgecolor=RED, lw=1.8,
                       ls="--", zorder=5))
b.plot([2.2, 3.0], [1.8, 1.8], color=INK, lw=1.4, zorder=6)
b.text(2.62, 1.92, "ε", fontsize=12, color=INK, ha="center", va="bottom", zorder=7)
b.text(2.2, 3.15, f"point central :\n{int(((b1[:,0]-2.2)**2 + (b1[:,1]-1.8)**2 <= .64).sum()) + 1} voisins",
       fontsize=10.2, color=INK, ha="center", va="center")
b.text(5.55, 5.3, "isolé : aucun voisin\ndans ε → « bruit »", fontsize=10.2, color=RED,
       ha="left", va="center")
b.text(7.0, 3.05, "second groupe dense", fontsize=10.2, color=BLUE, ha="center", va="center")
b.set_xlim(0, 10); b.set_ylim(0.4, 6.2)
b.set_xticks([]); b.set_yticks([]); b.grid(False)
clean(b, xl="deux variables réduites (schéma)", yl="",
      title="Deux réglages suffisent : ε et min_samples")
fig.text(0.5, 0.012, "Variables réduites avant calcul des distances. DBSCAN ne demande pas k : "
         "il demande « à quelle distance est-on encore ensemble ? ».",
         ha="center", fontsize=10.2, color=INK2)
CHIFFRES["dbscan"] = (int(noise.sum()), int(len(set(lb)) - 1))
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
fig.text(0.5, 0.012, "22 variables de fiche client ici, souvent 200 dans un vrai fichier : "
         "elles ne s'affichent pas. On les projette en 2D pour regarder — et la projection "
         "change ce que vous verrez.",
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
clean(a, xl="clients triés, du plus éloigné au plus proche",
      yl="distance² au centroïde",
      title="Un seuil, et l'anomalie devient une liste")
a.text(.42, .82, f"au-dessus du seuil :\n{int((dmin > thr).sum())} clients à regarder",
       fontsize=10.5, color=RED, transform=a.transAxes)
b = axs[1]
for k in range(4):
    m = lab4 == k
    b.scatter(X[m, 0], X[m, 1], s=20, color=cmap[k], alpha=.55)
out = dmin > thr
b.scatter(X[out, 0], X[out, 1], s=78, facecolor="none", edgecolor=RED, lw=1.7)
clean(b, xl=AX, yl=AY, title="Les mêmes points, vus de dessus")
note(b, f"{out.sum()} hors norme sur {len(X)}", x=0.60, y=0.035, color=RED, size=10.2)
fig.text(0.5, 0.012, "Distance² sur variables réduites, seuil = 97e percentile : "
         "c'est une décision d'exploitation, pas une propriété des données.",
         ha="center", fontsize=10.2, color=INK2)
CHIFFRES["seuil"] = (int((dmin > thr).sum()), int(thr))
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
a.annotate("isolé en 2 coupures", xy=(rx, ry), xytext=(.26, .94), textcoords="axes fraction",
           fontsize=10.8, color=RED, weight="bold", ha="left", va="top",
           arrowprops=dict(arrowstyle="->", color=RED, lw=1.4))
for off in [-4.5, -2.9, -1.3, -0.45, 0.9, 2.5]:
    a.axvline(dx + off, color=BLUE, lw=1.0, alpha=.55, ls=":")
a.scatter(dx, dy, s=170, color=BLUE, zorder=6, ec=INK, lw=1.2)
a.annotate("encore mélangé\naprès 6 coupures", xy=(dx, dy), xytext=(.55, .035),
           textcoords="axes fraction", fontsize=10.8, color=BLUE, weight="bold",
           ha="left", va="bottom",
           arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.4))
clean(a, xl=AX, yl=AY, title="Isoler, pas classifier")
b = axs[1]
b.hist(sc, bins=30, color=BLUE, alpha=.9)
b.set_yscale("log")
q = np.quantile(sc, 0.97)
top = b.get_ylim()[1]
b.axvline(q, color=RED, lw=1.7, ls="--")
b.text(q * .995, top * .55, f"seuil → {int((sc > q).sum())} clients\nsur {len(sc)}",
       fontsize=10, color=RED, ha="right", va="center")
clean(b, xl="score (plus haut = plus rare)",
      yl="nombre de clients (échelle log)",
      title="Le score est une rareté, pas une classe")
fig.text(0.5, 0.012, "Aucun k à choisir, aucun centre à deviner : un point rare se sépare vite.",
         ha="center", fontsize=10.2, color=INK2)
CHIFFRES["iso"] = (int((sc > q).sum()), float(sc[rare]), float(sc[dense]))
save(fig, "f27_isolation_forest.png")

# --------------------------------------------------------- f28 chaine d'exploration
fig, ax = newfig(12.4, 3.15)
ax.set_facecolor(PANEL)
ax.axis("off")
stages = [("Fichier clients\n4 000 000 lignes", INK2), ("une statistique\npar client", INK2),
          ("k-means / DBSCAN\n→ des groupes", AMBER), ("on nomme les groupes\nà la main", GREEN),
          ("un groupe de 40 clients\nque rien ne relie", RED)]
box_w, box_h, gap, x0, y0 = 2.14, 1.20, 0.34, 0.28, 0.72
for i, (txt, c) in enumerate(stages):
    x = x0 + i * (box_w + gap)
    ax.add_patch(plt.Rectangle((x, y0), box_w, box_h, facecolor=PANEL2, edgecolor=c, lw=1.9))
    ax.text(x + box_w / 2, y0 + box_h / 2, txt, ha="center", va="center",
            fontsize=12.2, color=c, linespacing=1.55)
    if i < len(stages) - 1:
        ax.annotate("", xy=(x + box_w + gap - 0.05, y0 + box_h / 2),
                    xytext=(x + box_w + 0.05, y0 + box_h / 2),
                    arrowprops=dict(arrowstyle="-|>", color=INK2, lw=2.0))
ax.set_xlim(0, 12.4); ax.set_ylim(0, 2.64)
fig.text(0.5, 0.015, "Chaîne illustrative : les chiffres sont un exemple de cours, pas le résultat d'une étude.",
         ha="center", fontsize=10.5, color=INK2)
save(fig, "f28_pipeline.png")

print("\n--- chiffres module 2 ---")
for k, v in CHIFFRES.items():
    print(k, ":", v)
