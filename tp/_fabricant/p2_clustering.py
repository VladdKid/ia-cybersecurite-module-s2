# -*- coding: utf-8 -*-
"""Partie 2 — Clustering : trouver des groupes sans étiquette."""

from _spec import code, exo, md, questions

CELLULES = [
    md("""
## Partie 2 · Clustering non supervisé

En classification, on vous donnait `y`. Ici, il n'y a pas de `y` : on cherche une
**structure** dans les seules variables. Le contrat change, et avec lui la façon de
vérifier. On ne demande plus « combien de bonnes réponses ? » mais « ces groupes
tiennent-ils ? » et « que veulent-ils dire ? ».

Deux familles, deux logiques :

- **k-means** suppose un nombre `k` de groupes et les rend compacts. Il minimise
  $$J=\\sum_{k}\\sum_{x\\in C_k}\\lVert x-\\mu_k\\rVert^2$$
  où `mu_k` est le centre (le *centroïde*) du groupe `k`.
- **DBSCAN** ne suppose rien : il relie les points proches et laisse seuls ceux qui
  n'ont pas de voisin. Ce qui reste seul est, par définition, une anomalie.

Il n'y a pas de « vrai » `k` caché dans les données. Il y a une hypothèse que vous
assumez, et un nom que vous posez dessus.
"""),

    md("""
### 2.1 · Combien de groupes ?

Deux courbes, deux critères, et ils ne coïncident pas toujours :

- l'**inertie** `J` : plus elle est basse, plus les points sont près de leur centre.
  Elle baisse toujours quand on augmente `k` — donc elle ne peut pas, seule, dire où
  s'arrêter. On cherche le *coude*.
- la **silhouette** : pour chaque flux, `(b - a) / max(a, b)`, où `a` est sa distance
  moyenne à son propre groupe et `b` la distance moyenne au groupe voisin le plus
  proche. Proche de 1 = groupes nets ; près de 0 = frontière floue ; négatif = le flux
  est probablement mal affecté. On moyenne sur tous les flux.

**Coût de calcul.** La silhouette compare tous les points à tous les autres : en
115 dimensions et 18 900 lignes, c'est des gigaoctets. On sous-échantille — et on
l'écrit, parce qu'un chiffre sans sa méthode de calcul ne vaut rien.
"""),

    code("""
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score

sous = X_strn[::9]            # 1 point sur 9 : 2 100 flux suffisent pour une courbe
ks = range(2, 9)
print(f"{len(X_strn)} flux pour k-means, {len(sous)} pour la silhouette")
"""),

    exo("2.1", "Coude et silhouette", """
Pour chaque `k` de 2 à 8 : ajustez un `KMeans`, relevez l'inertie, et calculez la
silhouette sur le sous-échantillon.
""", """
deux listes de 7 valeurs, `inerties` et `silhouettes`, et un `k` recommandé.
""", """
`KMeans(n_clusters=k, n_init=10, random_state=0).fit(X)` possède un attribut
`.inertia_` ; `silhouette_score(sous, modele.labels_)` rend un seul nombre.
N'oubliez pas `random_state` : sans graine, deux exécutions donnent deux réponses.
""", """
inerties, silhouettes = [], []
for k in ks:
    km = ...
    inerties.append(...)
    silhouettes.append(...)

meilleur_k = ...   # le k qui maximise la silhouette

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(list(ks), inerties, color=O.COULEURS["bleu"], marker="o")
ax[0].set_xlabel("k demandé"), ax[0].set_ylabel("inertie J")
ax[0].set_title("Coude ?")
ax[1].bar([str(k) for k in ks], silhouettes,
          color=[O.COULEURS["vert"] if k == meilleur_k else O.COULEURS["bleu"] for k in ks])
ax[1].set_xlabel("k"), ax[1].set_ylabel("silhouette")
ax[1].set_title("La plus haute ici ne veut pas dire la seule bonne")
plt.tight_layout()
plt.show()

O.verif("2.1", len(inerties) == 7 and len(silhouettes) == 7
        and max(silhouettes) == silhouettes[list(ks).index(meilleur_k)],
        "sept valeurs par critère, et un k cohérent avec la courbe",
        f"{inerties}, {silhouettes}, k={meilleur_k}")
bilan_k = pd.DataFrame(dict(k=list(ks), inertie=np.round(np.asarray(inerties) / 1e6, 2),
                            silhouette=np.round(silhouettes, 3)))
print(bilan_k.to_string(index=False))
print(f"k = {meilleur_k} · silhouette {max(silhouettes):.3f}")
""", """
inerties, silhouettes = [], []
for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X_strn)
    inerties.append(float(km.inertia_))
    silhouettes.append(float(silhouette_score(sous, km.labels_[::9])))

meilleur_k = list(ks)[int(np.argmax(silhouettes))]

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(list(ks), inerties, color=O.COULEURS["bleu"], marker="o")
ax[0].set_xlabel("k demandé"), ax[0].set_ylabel("inertie J")
ax[0].set_title("Coude ?")
ax[1].bar([str(k) for k in ks], silhouettes,
          color=[O.COULEURS["vert"] if k == meilleur_k else O.COULEURS["bleu"] for k in ks])
ax[1].set_xlabel("k"), ax[1].set_ylabel("silhouette")
ax[1].set_title("La plus haute ici ne veut pas dire la seule bonne")
plt.tight_layout()
plt.show()

O.verif("2.1", len(inerties) == 7 and len(silhouettes) == 7
        and max(silhouettes) == silhouettes[list(ks).index(meilleur_k)],
        "sept valeurs par critère, et un k cohérent avec la courbe",
        f"{inerties}, {silhouettes}, k={meilleur_k}")
bilan_k = pd.DataFrame(dict(k=list(ks), inertie=np.round(np.asarray(inerties) / 1e6, 2),
                            silhouette=np.round(silhouettes, 3)))
print(bilan_k.to_string(index=False))
print(f"k = {meilleur_k} · silhouette {max(silhouettes):.3f}")
"""),

    md("""
### 2.2 · Nommer les groupes

Un cluster n'existe pas tant qu'il n'a pas de nom. La méthode honnête : pour chaque
groupe, regarder la **moyenne des variables brutes** (pas réduites — une moyenne de
score z ne se lit pas) et repérer ce qui le distingue. Vous écrirez alors une
hypothèse d'exploitation, pas une découverte : « ce groupe ressemble à du beaconing,
parce que ses intervalles sont réguliers et ses paquets petits ».
"""),

    exo("2.2", "La partition et ses moyennes", """
Retenez un `k` — pas nécessairement celui de la silhouette maximale : regardez le
tableau `bilan_k` et décidez quelle partition est utile à un analyste. Affectez les flux
d'apprentissage, puis dressez le tableau des moyennes par groupe sur cinq variables qui
se lisent en unités brutes : débits, taille moyenne, intervalle, corrélation.
""", """
un nuage 2D coloré par groupe attribué, et un tableau d'une ligne par groupe.
Vous écrirez sous le graphique le nom que vous donnez à chacun — trois au minimum, donc
si votre `k` vaut 2, recommencez avec un `k` plus grand et dites pourquoi.
""", """
`km = KMeans(n_clusters=meilleur_k, ...).fit(X_strn)` puis `km.labels_` (un entier par
flux). Reprenez `Y` de la partie 0 : même projection, autres couleurs. Pour les
moyennes : `strn.groupby(km.labels_)[["sortant_nb@500ms", ...]].mean()`.
""", """
km = ...
groupes = km.labels_

moyennes = ...

fig, ax = plt.subplots(figsize=(8, 5))
O.nuage(ax, Y, groupes, sous=4)
ax.set_title(f"k-means, k = {meilleur_k} — les groupes ne sont pas encore nommés")
plt.show()
print(moyennes.round(3).to_string())
O.verif("2.2", moyennes.shape[0] == meilleur_k,
        "une ligne par groupe", f"{moyennes.shape[0]} lignes")
""", """
km = KMeans(n_clusters=meilleur_k, n_init=25, random_state=0).fit(X_strn)
groupes = km.labels_

vue = ["sortant_nb@500ms", "entrant_nb@500ms", "sortant_taille_moy@500ms",
       "iat_moy@500ms", "entrant_corr@500ms"]
moyennes = strn.groupby(groupes)[vue].mean()

fig, ax = plt.subplots(figsize=(8, 5))
O.nuage(ax, Y, groupes, sous=4)
ax.set_title(f"k-means, k = {meilleur_k} — les groupes ne sont pas encore nommés")
plt.show()
print(moyennes.round(3).to_string())
O.verif("2.2", moyennes.shape[0] == meilleur_k,
        "une ligne par groupe", f"{moyennes.shape[0]} lignes")
"""),

    md("""
### 2.3 · DBSCAN, ou laisser les points décident

`eps` est le rayon de voisinage : « à quelle distance est-on encore ensemble ? ».
`min_samples` est la densité exigée pour qu'un point soit un point de départ de
cluster. Ce sont deux décisions d'exploitation, pas des hyperparamètres magiques : les
doubler, c'est fusionner des groupes ; les diviser, c'est noyer tout le monde dans le
bruit (les points étiquetés `-1`).

Ici, on travaille dans le plan de la partie 0 : DBSCAN y reste rapide, et c'est un
rappel que la réduction change la réponse — le même `eps` dans les 115 dimensions
d'origine ne donnerait pas les mêmes groupes.
"""),

    exo("2.3", "Deux valeurs d'eps", """
Sur le sous-échantillon réduit, lancez DBSCAN avec `eps=0.2` puis `eps=0.6`, en
gardant `min_samples=15`. Comptez les clusters trouvés et la part de points mis au
rebut.
""", """
deux lignes comparables : `eps`, `clusters`, `pourcentage de bruit`.
""", """
`DBSCAN(eps=e, min_samples=15).fit_predict(Y_sous)` renvoie des étiquettes où `-1`
signifie « bruit ». Le nombre de clusters vaut `labels.max() + 1`.
""", """
lignes = []
for e in [0.2, 0.6]:
    lab = ...
    lignes.append(dict(eps=e, clusters=..., bruit_pct=...))

dbscan_compare = pd.DataFrame(lignes)
O.verif("2.3", (dbscan_compare["clusters"] > 0).all()
        and dbscan_compare["bruit_pct"].iloc[0] > dbscan_compare["bruit_pct"].iloc[1],
        "qu'un eps plus grand fusionne les groupes et rejette moins de points",
        f"\\n{dbscan_compare}")
print(dbscan_compare.to_string(index=False))
""", """
lignes = []
for e in [0.2, 0.6]:
    lab = DBSCAN(eps=e, min_samples=15).fit_predict(Y)
    lignes.append(dict(eps=e, clusters=int(lab.max() + 1),
                       bruit_pct=round(100 * float(np.mean(lab == -1)), 1)))

dbscan_compare = pd.DataFrame(lignes)
O.verif("2.3", (dbscan_compare["clusters"] > 0).all()
        and dbscan_compare["bruit_pct"].iloc[0] > dbscan_compare["bruit_pct"].iloc[1],
        "qu'un eps plus grand fusionne les groupes et rejette moins de points",
        f"\\n{dbscan_compare}")
print(dbscan_compare.to_string(index=False))
"""),

    md("""
### 2.4 · Un cluster comme détecteur d'anomalie

Le chemin le plus court entre le clustering et le SOC : pour chaque flux, sa distance
au centroïde **le plus proche**. Un flux loin de tous les groupes est soit un nouveau
comportement légitime, soit une anomalie. Le classement est mécanique ; la décision ne
l'est pas. On fixe le seuil à un percentile des flux d'apprentissage — donc on choisit
d'avance combien de faux positifs par tranche de 100 flux on accepte d'ouvrir.
"""),

    exo("2.4", "Classer les flux par éloignement", """
Calculez, pour les flux de la part de **test**, la distance au centroïde le plus
proche, puis relevez les flux au-dessus du 97ᵉ percentile de cette distance calculée
sur `DStrn`.
""", """
un tableau des 15 flux les plus éloignés, avec leur `appareil`, et le nombre total de
flux dépassant le seuil.
""", """
`cent = km.cluster_centers_`. La distance au centroïde le plus proche :
`((X_test[:, None, :] - cent) ** 2).sum(-1).min(1)` — lisez cette ligne à voix haute,
c'est la formule de `J` appliquée à un point.
""", """
dist = ...
seuil = ...            # 97e percentile des distances sur DStrn
hors_norme = ...

O.verif("2.4", len(dist) == len(X_test) and 0 < len(hors_norme) < len(dist) / 10,
        "une distance par flux de test, et un nombre d'alertes raisonnable",
        f"{len(dist)} distances, {len(hors_norme)} alertes")
print(f"{len(hors_norme)} flux sur {len(dist)} au-dessus du seuil {seuil:.2f}")
tableau_alerte = test.iloc[np.argsort(dist)[::-1][:15]][["appareil", "horodatage"]]
print(tableau_alerte.to_string())
""", """
dist = np.sqrt(((X_test[:, None, :] - km.cluster_centers_[None, :, :]) ** 2).sum(-1).min(1))
dist_strn = np.sqrt(((X_strn[:, None, :] - km.cluster_centers_[None, :, :]) ** 2).sum(-1).min(1))
seuil = float(np.quantile(dist_strn, 0.97))
hors_norme = np.where(dist > seuil)[0]

O.verif("2.4", len(dist) == len(X_test) and 0 < len(hors_norme) < len(dist) / 10,
        "une distance par flux de test, et un nombre d'alertes raisonnable",
        f"{len(dist)} distances, {len(hors_norme)} alertes")
print(f"{len(hors_norme)} flux sur {len(dist)} au-dessus du seuil {seuil:.2f}")
tableau_alerte = test.iloc[np.argsort(dist)[::-1][:15]][["appareil", "horodatage"]]
print(tableau_alerte.to_string())
"""),

    questions("""
Bilan de partie 2 (à écrire)
""", [
        "Quel `k` avez-vous retenu, et lequel des deux critères a pesé le plus ? "
        "Justifiez en une phrase.",
        "Nommez vos groupes. Quels noms ont résisté au tableau des moyennes, lesquels "
        "se sont révélés être un artefact de la projection ?",
        "Vos 15 flux les plus éloignés sont-ils réellement des attaques ? Vous ne "
        "pouvez pas encore le savoir — qu'est-ce qui vous empêcherait de le vérifier, "
        "et à quel prix ?",
        "Un cluster peut-il être composé d'un seul appareil ? Si oui, que vaut la "
        "phrase « ce cluster est suspect » ?",
    ], "Le livrable annoncé est : un k justifié et trois groupes nommés.")
]
