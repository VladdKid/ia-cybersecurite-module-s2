# -*- coding: utf-8 -*-
"""Exercice 3 — Clustering non supervisé : k-means, rien d'autre.

Le jeu `flux_iot.csv` n'a aucune étiquette utilisable en apprentissage : c'est le contrat
de l'exercice. On réduit, on projette, on choisit k, on nomme les groupes — et seulement à
la fin on ouvre `verite_test.csv` pour voir ce que k-means a vraiment trouvé.
"""

from _spec import code, exo, md, questions

CELLULES = [
    md("""
## Exercice 3 · K-means : trouver des groupes sans étiquette

Exercice 1, on vous donnait `y`. Ici, il n'y a **pas de `y`** : on cherche une structure
dans les seules variables. Le contrat change, et avec lui la façon de vérifier. On ne demande
plus « combien de bonnes réponses ? » mais « ces groupes tiennent-ils ? » et « que veulent-ils
dire ? ».

$$J=\\sum_{k}\\sum_{x\\in C_k}\\lVert x-\\mu_k\\rVert^2$$

`J` est l'**inertie** : la somme des carrés des distances de chaque point au centre de son
groupe. `k`-means cherche la partition qui la rend la plus petite — et c'est le seul objectif
de l'algorithme. Tout le reste de l'exercice consiste à comprendre ce que cet objectif ne dit
pas.

L'algorithme est une alternance de deux gestes, répétés jusqu'à stabilisation :

1. **Affecter** : chaque point rejoint le centroïde le plus proche.
2. **Recaler** : chaque centroïde va à la moyenne des points qui le rejoignent.

Il n'y a pas de « vrai `k` » caché dans les données. Il y a une hypothèse que vous assumez,
et un nom que vous posez dessus.
"""),

    md("""
### 3.1 · Le matériel

`data/flux_iot.csv` : 27 000 flux de neuf objets, 115 statistiques par flux (23 mesures ×
5 fenêtres de temps). Le format imite celui des jeux de flux IoT de la littérature (Meidan
et al., arXiv:1805.03409) ; les valeurs sont **simulées** par `generer_donnees.py`.

| colonne | contenu |
| --- | --- |
| `appareil`, `type_appareil` | l'émetteur du flux (9 appareils, 6 types) |
| `horodatage` | à peu près un flux toutes les 2 s |
| `part` | `DStrn` (apprentissage), `DSopt` (réglage), `DStest` (évaluation) |
| 115 colonnes `statistique@fenetre` | les variables, seules entrées du modèle |

Il existe un fichier d'étiquettes, `data/verite_test.csv`. **Ne le chargez pas avant 3.5.**
Non pour vous piéger : pour respecter le contrat. Un clustering qui connaîtrait la réponse
avant de la chercher ne montre plus rien.
"""),

    code("""
df, VARS = O.charger_flux()
print(f"{len(df)} flux · {len(VARS)} variables")
df.head(3).iloc[:, :6]
"""),

    md("""
### 3.2 · Mettre à l'échelle, sinon k-means ne voit qu'une variable

$$z = \\frac{x - \\mu}{\\sigma}$$

k-means additionne des distances entre variables. Une variance de taille de paquet se compte
en dizaines de milliers d'octets², un intervalle en secondes : sans réduction, la distance est
entièrement commandée par les colonnes déjà grandes, et le regroupement que vous obtenez est
un artefact d'unité — pas un comportement réseau.

**Règle absolue.** La moyenne `mu` et l'écart-type `sigma` viennent de `DStrn` **seulement**.
Les calculer sur tout le jeu, attaques comprises, s'appelle une **fuite de données** : votre
évaluation future est contaminée par ce qu'elle devait ignorer.
"""),

    exo("3.1", "Réduire sans tricher", """
Séparez les trois parts, puis réduisez les 115 variables. Le réducteur doit être **ajusté sur
`DStrn`** et seulement **appliqué** aux deux autres parts.
""", """
`X_strn`, `X_sopt`, `X_test` trois matrices de 115 colonnes, dont la moyenne vaut environ 0
pour `X_strn`.
""", """
`O.scaler()` renvoie un `StandardScaler`. `.fit(X)` calcule moyenne et écart-type,
`.transform(X)` les applique, `.fit_transform(X)` fait les deux d'un coup — donc
`.fit_transform` ne doit apparaître que sur `DStrn`.
""", """
strn = ...
sopt = ...
test = ...

reducteur = ...
X_strn = ...
X_sopt = ...
X_test = ...

O.verif("3.1", np.allclose(X_strn.mean(axis=0), 0, atol=1e-9) and X_strn.shape[1] == 115,
        "des colonnes centrées sur DStrn et 115 colonnes",
        f"moyennes entre {X_strn.mean(axis=0).min():.3f} et {X_strn.mean(axis=0).max():.3f}")
print("écart-type par variable (extrait) :", X_strn.std(axis=0)[:4])
""", """
strn = df[df.part == "DStrn"]
sopt = df[df.part == "DSopt"]
test = df[df.part == "DStest"]

reducteur = O.scaler().fit(strn[VARS])          # ajusté sur le seul DStrn
X_strn = reducteur.transform(strn[VARS])
X_sopt = reducteur.transform(sopt[VARS])
X_test = reducteur.transform(test[VARS])

O.verif("3.1", np.allclose(X_strn.mean(axis=0), 0, atol=1e-9) and X_strn.shape[1] == 115,
        "des colonnes centrées sur DStrn et 115 colonnes",
        f"moyennes entre {X_strn.mean(axis=0).min():.3f} et {X_strn.mean(axis=0).max():.3f}")
print("écart-type par variable (extrait) :", X_strn.std(axis=0)[:4])
"""),

    md("""
### 3.3 · Regarder : la projection en 2D

115 variables ne s'affichent pas. On les projette dans un plan avec l'**ACP** (analyse en
composantes principales) : on cherche les deux directions qui expliquent le plus de variation,
et on dessine les points dessus.

**Attention, et c'est le point important.** Ce que vous voyez sur ce graphique est un choix de
représentation, pas une propriété des données. Deux projets différents peuvent donner deux
impressions opposées sur le même jeu. Notez la proportion de variation expliquée : c'est ce
que vous perdez en regardant le plan.
"""),

    exo("3.2", "Projeter et quantifier ce qu'on perd", """
Projetez les flux réduits dans le plan principal et relevez la proportion de variation
expliquée par les deux axes.
""", """
un tableau `Y` de 2 colonnes, et un nombre `variance_2d` entre 0 et 1.
""", """
`O.pca2d(X)` renvoie `(Y, ratios)` où `ratios` contient les deux proportions. Faites la somme.
La couleur vient de `type_appareil` : on ne clusterise pas encore, on regarde.
""", """
Y, ratios = ...
variance_2d = ...

fig, ax = plt.subplots(figsize=(8, 5))
O.nuage(ax, Y, strn["type_appareil"].to_numpy(), sous=4)
ax.set_title(f"Les 115 variables vues de dessus — {variance_2d:.0%} de la variation")
plt.show()

O.verif("3.2", 0 < variance_2d <= 1 and Y.shape[1] == 2,
        "une projection à 2 colonnes et une somme de proportions entre 0 et 1",
        f"{Y.shape}, {variance_2d}")
print(f"variance expliquée : axe 1 = {ratios[0]:.1%}, axe 2 = {ratios[1]:.1%}, "
      f"total = {variance_2d:.1%}")
""", """
Y, ratios = O.pca2d(X_strn)
variance_2d = float(ratios.sum())

fig, ax = plt.subplots(figsize=(8, 5))
O.nuage(ax, Y, strn["type_appareil"].to_numpy(), sous=4)
ax.set_title(f"Les 115 variables vues de dessus — {variance_2d:.0%} de la variation")
plt.show()

O.verif("3.2", 0 < variance_2d <= 1 and Y.shape[1] == 2,
        "une projection à 2 colonnes et une somme de proportions entre 0 et 1",
        f"{Y.shape}, {variance_2d}")
print(f"variance expliquée : axe 1 = {ratios[0]:.1%}, axe 2 = {ratios[1]:.1%}, "
      f"total = {variance_2d:.1%}")
"""),

    md("""
### 3.4 · Combien de groupes ?

Deux courbes, deux critères, et ils ne coïncident pas toujours :

- l'**inertie** `J` : plus elle est basse, plus les points sont près de leur centre. Elle
  baisse toujours quand on augmente `k` — avec autant de groupes que de points, elle vaut 0.
  Elle ne peut donc pas, seule, dire où s'arrêter. On cherche le *coude*.
- la **silhouette** : pour chaque flux, `(b - a) / max(a, b)`, où `a` est sa distance moyenne à
  son propre groupe et `b` la distance moyenne au groupe voisin le plus proche. Proche de 1 =
  groupes nets ; près de 0 = frontière floue ; négatif = le flux est probablement mal affecté.
  On moyenne sur tous les flux.

**Coût de calcul.** La silhouette compare tous les points à tous les autres : en 115 dimensions
et 18 900 lignes, c'est des gigaoctets. On sous-échantille — et on l'écrit, parce qu'un chiffre
sans sa méthode de calcul ne vaut rien.

**Et la graine.** Les centroïdes partent de positions aléatoires : sans `random_state`, deux
exécutions donnent deux partitions différentes, et vous ne saurez jamais si une amélioration
vient de votre `k` ou du tirage.
"""),

    exo("3.3", "Coude et silhouette", """
Pour chaque `k` de 2 à 8 : ajustez un `KMeans` sur `X_strn`, relevez l'inertie, et calculez la
silhouette sur le sous-échantillon.
""", """
deux listes de 7 valeurs, `inerties` et `silhouettes`, et un `k` recommandé.
""", """
`KMeans(n_clusters=k, n_init=10, random_state=0).fit(X)` possède un attribut `.inertia_` ;
`silhouette_score(sous, modele.labels_)` rend un seul nombre.
""", """
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

sous = X_strn[::9]            # 1 point sur 9 : 2 100 flux suffisent pour une courbe
ks = range(2, 9)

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

O.verif("3.3", len(inerties) == 7 and len(silhouettes) == 7
        and max(silhouettes) == silhouettes[list(ks).index(meilleur_k)],
        "sept valeurs par critère, et un k cohérent avec la courbe",
        f"{inerties}, {silhouettes}, k={meilleur_k}")
bilan_k = pd.DataFrame(dict(k=list(ks), inertie=np.round(np.asarray(inerties) / 1e6, 2),
                            silhouette=np.round(silhouettes, 3)))
print(bilan_k.to_string(index=False))
print(f"k = {meilleur_k} · silhouette {max(silhouettes):.3f}")
""", """
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

sous = X_strn[::9]            # 1 point sur 9 : 2 100 flux suffisent pour une courbe
ks = range(2, 9)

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

O.verif("3.3", len(inerties) == 7 and len(silhouettes) == 7
        and max(silhouettes) == silhouettes[list(ks).index(meilleur_k)],
        "sept valeurs par critère, et un k cohérent avec la courbe",
        f"{inerties}, {silhouettes}, k={meilleur_k}")
bilan_k = pd.DataFrame(dict(k=list(ks), inertie=np.round(np.asarray(inerties) / 1e6, 2),
                            silhouette=np.round(silhouettes, 3)))
print(bilan_k.to_string(index=False))
print(f"k = {meilleur_k} · silhouette {max(silhouettes):.3f}")
"""),

    md("""
### 3.5 · Nommer les groupes

Un cluster n'existe pas tant qu'il n'a pas de nom. La méthode honnête : pour chaque groupe,
regarder la **moyenne des variables brutes** (pas réduites — une moyenne de score z ne se lit
pas) et repérer ce qui le distingue. Vous écrirez alors une hypothèse d'exploitation, pas une
découverte : « ce groupe ressemble à du beaconing, parce que ses intervalles sont réguliers et
ses paquets petits ».
"""),

    exo("3.4", "La partition et ses moyennes", """
Retenez un `k` — pas nécessairement celui de la silhouette maximale : regardez `bilan_k` et
décidez quelle partition est utile à un analyste. Affectez les flux d'apprentissage, puis
dressez le tableau des moyennes par groupe sur cinq variables qui se lisent en unités brutes.
""", """
un nuage 2D coloré par groupe attribué, et un tableau d'une ligne par groupe. Vous écrirez
sous le graphique le nom que vous donnez à chacun — trois au minimum, donc si votre `k` vaut 2,
reprenez avec un `k` plus grand et dites pourquoi.
""", """
`km = KMeans(n_clusters=k_choisi, n_init=25, random_state=0).fit(X_strn)` puis `km.labels_`
(un entier par flux). Reprenez `Y` de 3.2 : même projection, autres couleurs. Pour les
moyennes : `strn.groupby(km.labels_)[["sortant_nb@500ms", ...]].mean()`.
""", """
k_choisi = ...
km = ...
groupes = km.labels_

moyennes = ...

fig, ax = plt.subplots(figsize=(8, 5))
O.nuage(ax, Y, groupes, sous=4)
ax.set_title(f"k-means, k = {k_choisi} — les groupes ne sont pas encore nommés")
plt.show()
print(moyennes.round(3).to_string())
O.verif("3.4", moyennes.shape[0] == k_choisi and k_choisi >= 3,
        "une ligne par groupe, et trois groupes au minimum pour pouvoir les nommer",
        f"{moyennes.shape[0]} lignes pour k = {k_choisi}")
""", """
k_choisi = 5
km = KMeans(n_clusters=k_choisi, n_init=25, random_state=0).fit(X_strn)
groupes = km.labels_

vue = ["sortant_nb@500ms", "entrant_nb@500ms", "sortant_taille_moy@500ms",
       "iat_moy@500ms", "entrant_corr@500ms"]
moyennes = strn.groupby(groupes)[vue].mean()

fig, ax = plt.subplots(figsize=(8, 5))
O.nuage(ax, Y, groupes, sous=4)
ax.set_title(f"k-means, k = {k_choisi} — les groupes ne sont pas encore nommés")
plt.show()
print(moyennes.round(3).to_string())
O.verif("3.4", moyennes.shape[0] == k_choisi and k_choisi >= 3,
        "une ligne par groupe, et trois groupes au minimum pour pouvoir les nommer",
        f"{moyennes.shape[0]} lignes pour k = {k_choisi}")
"""),

    md("""
### 3.6 · Maintenant vous pouvez ouvrir la vérité

`data/verite_test.csv` contient les étiquettes de la **partie de test uniquement** : `benin`,
`mirai-syn`, `mirai-ack`, `mirai-udp`, `mirai-scan`, `bashlite-junk`. La partition que vous
venez de construire ne les a jamais vues — k-means n'a vu que 115 nombres par flux.

C'est le moment de la question honnête : **qu'a trouvé l'algorithme ?** On croise groupe
attribué contre étiquette réelle, sur les mêmes lignes. Le nombre à calculer est la **pureté** :
pour chaque groupe, la fraction de ses flux qui partagent son étiquette majoritaire, puis la
moyenne pondérée par la taille des groupes.
"""),

    exo("3.5", "Groupes et étiquettes", """
Affectez les flux de la part de test avec le `km` entraîné sur `DStrn`, chargez les
étiquettes, croisez-les, et calculez la pureté.
""", """
un tableau `croisement` (groupes x étiquettes) et un flottant `purete`.
""", """
`test.index` donne la position de chaque flux dans `flux_iot.csv` : c'est la colonne `ligne`
de `verite_test.csv`. `O.charger_verites()` puis `.set_index("ligne").loc[test.index, "label"]`.
Pour la pureté : `croisement.max(axis=1).sum() / croisement.to_numpy().sum()`.
""", """
vrais = O.charger_verites()
lab = ...
groupes_test = ...

croisement = ...
purete = ...

O.verif("3.5", croisement.to_numpy().sum() == len(test) and 0 < purete <= 1,
        "un croisement qui compte tous les flux de test et une pureté entre 0 et 1",
        f"{croisement.to_numpy().sum()} flux, pureté {purete:.3f}")
print(croisement.to_string())
print(f"pureté de la partition : {purete:.3f} · un hasard bien réparti donnerait "
      f"{croisement.max(axis=0).sum() / len(test):.3f}")
""", """
vrais = O.charger_verites()
lab = vrais.set_index("ligne").loc[test.index, "label"].to_numpy()
groupes_test = km.predict(X_test)

croisement = pd.crosstab(groupes_test, lab)
purete = float(croisement.max(axis=1).sum() / croisement.to_numpy().sum())

O.verif("3.5", croisement.to_numpy().sum() == len(test) and 0 < purete <= 1,
        "un croisement qui compte tous les flux de test et une pureté entre 0 et 1",
        f"{croisement.to_numpy().sum()} flux, pureté {purete:.3f}")
print(croisement.to_string())
print(f"pureté de la partition : {purete:.3f} · un hasard bien réparti donnerait "
      f"{croisement.max(axis=0).sum() / len(test):.3f}")
"""),

    questions("""
Bilan de l'exercice 3 (réponse écrite, en français)
""", [
        "Quel `k` avez-vous retenu, et lequel des deux critères a pesé le plus ? Justifiez "
        "en une phrase.",
        "Nommez vos groupes. Quels noms ont résisté au tableau des moyennes, lesquels se sont "
        "révélés un artefact de la projection ?",
        "Que sépare réellement votre partition — les appareils, les attaques, ou le débit ? "
        "Répondez avec le tableau 3.6, pas avec votre intuition.",
        "La pureté est calculée **avec** les étiquettes. Pourquoi ce chiffre ne prouve-t-il "
        "pas que votre clustering fonctionne en production, alors qu'il est excellent ici ?",
        "Un cluster peut-il être composé d'un seul appareil ? Si oui, que vaut la phrase "
        "« ce cluster est suspect » ?",
    ], "Livrable annoncé : un k justifié, trois groupes nommés, une pureté commentée. "
       "Insérez une cellule markdown sous ces questions.")
]
