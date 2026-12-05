# -*- coding: utf-8 -*-
"""Partie 0 — Préparer le terrain."""

from _spec import code, code_etudiant, exo, md, questions

CELLULES = [
    md("""
## Partie 0 · Préparer le terrain

Deux questions avant n'importe quel modèle :

1. **De quoi parle-t-on ?** Une ligne = un flux réseau résumé par 115 statistiques.
2. **Est-ce comparables ?** Ces statistiques ne sont pas dans la même unité : une
   variance de taille de paquet se compte en dizaines de milliers d'octets², un
   intervalle en secondes.

Sans mise à l'échelle, un algorithme qui additionne des distances (k-means, DBSCAN,
un réseau de neurones) ne verra que les variables déjà grandes. C'est un choix de
votre part, pas une propriété du réseau.

**Vocabulaire.** *variable* (ou *caractéristique*, *feature*) = une colonne.
*observation* (ou *exemple*, *flux*) = une ligne. *étiquette* = la réponse qu'on
voudrait prédire ; ici, elle n'existe pas.
"""),

    code("""
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import outils as O

O.style()                      # mêmes couleurs que le diaporama
# Bruit de machine, sans rapport avec le TP :joblib cherche le nombre de coeurs
# physiques et le trouve parfois pas sous Windows. On lui donne.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))
import warnings
warnings.filterwarnings("ignore", message=".*physical cores.*")
np.set_printoptions(precision=3, suppress=True)
pd.set_option("display.width", 130)
print("dossier de sorties :", O.SORTIES)
"""),

    code_etudiant("""
# Appelé une seule fois : si vous laissez un « ... » dans une cellule, le message
# d'erreur devient « À COMPLÉTER » au lieu d'un TypeError illisible.
O.accroche_todo()
print("aide aux exercices à trous activée")
"""),

    md("""
### Les fichiers fournis

| fichier | contenu | quand l'utiliser |
| --- | --- | --- |
| `data/flux_iot.csv` | 115 variables + `appareil` + `horodatage` + `part` | tout le TP |
| `data/debit.csv` | 6 variables + un débit en Mb/h | partie 1 (régression) |
| `data/verite_test.csv` | les **étiquettes** de la part de test | partie 3, à la fin seulement |

`part` vaut `DStrn` (apprentissage), `DSopt` (réglages) ou `DStest` (évaluation) : c'est la
découpe chronologique des jeux de flux IoT de la littérature (Meidan et al., 2018,
arXiv:1805.03409), qui sert de format au jeu simulé. Les données sont **simulées** en local
par `generer_donnees.py` : mêmes familles de variables, rafales d'attaque en fin de série.
Elles ne remplacent pas une capture réelle.
"""),

    code("""
df, VARS = O.charger_flux()
print(f"{len(df)} flux · {len(VARS)} variables")
df.head(3).iloc[:, :6]
"""),

    exo("0.1", "Regarder avant de modéliser", """
Trois chiffres suffisent à savoir si le jeu est utilisable : le nombre de lignes,
le nombre de variables, et la répartition des flux entre les trois parts. Comptez
aussi les flux par appareil : un modèle entraîné par appareil ne verra pas la même
quantité de données partout.
""", """
un tableau `lignes par appareil et par part`, et le nombre de variables dont
l'écart-type est nul sur la part `DStrn`.
""", """
`df.groupby([...])["colonne"].count().unstack()` fait le tableau ;
`df.loc[df.part == "DStrn", VARS].std() == 0` donne les variables mortes.
""", """
tableau = ...
variables_mortes = ...   # nombre de colonnes sans aucune variation sur DStrn

O.verif("0.1", len(VARS) == 115 and tableau.shape[1] == 3,
        "un tableau à 9 appareils et 3 parts, et 115 variables", f"{tableau.shape}, {len(VARS)} variables")
print(tableau)
print("variables sans variation :", variables_mortes)
""", """
tableau = df.groupby(["appareil", "part"])["horodatage"].count().unstack()
variables_mortes = int((df.loc[df.part == "DStrn", VARS].std() == 0).sum())

O.verif("0.1", len(VARS) == 115 and tableau.shape[1] == 3,
        "un tableau à 9 appareils et 3 parts, et 115 variables", f"{tableau.shape}, {len(VARS)} variables")
print(tableau)
print("variables sans variation :", variables_mortes)
"""),

    md("""
### 0.2 · Mettre à l'échelle

On transforme chaque variable en **score z** : on retire sa moyenne, on divise par
son écart-type.

$$z = \\frac{x - \\mu}{\\sigma}$$

Après ça, toute variable a une moyenne de 0 et un écart-type de 1 : elles pèsent
désormais le même poids dans une distance.

**Règle absolue.** La moyenne et l'écart-type viennent de `DStrn` **seulement**.
Calculer `mu` et `sigma` sur tout le jeu, y compris sur les attaques de la part de
test, s'appelle une **fuite de données** (*data leakage*) : votre évaluation future
est déjà contaminée par ce qu'elle est censée ignorer.
"""),

    exo("0.2", "Réduire sans tricher", """
Séparez les trois parts, puis réduisez les 115 variables. Le réducteur doit être
**ajusté sur DStrn** et seulement **appliqué** aux deux autres parts.
""", """
`X_strn`, `X_sopt`, `X_test` trois matrices de même nombre de colonnes, dont la
moyenne vaut environ 0 pour `X_strn`.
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

O.verif("0.2", np.allclose(X_strn.mean(axis=0), 0, atol=1e-9) and X_strn.shape[1] == 115,
        "des colonnes centrées sur DStrn et 115 colonnes",
        f"moyennes entre {X_strn.mean(axis=0).min():.3f} et {X_strn.mean(axis=0).max():.3f}")
print("moyenne par variable (extrait) :", X_strn.mean(axis=0)[:4])
print("écart-type par variable (extrait) :", X_strn.std(axis=0)[:4])
""", """
strn = df[df.part == "DStrn"]
sopt = df[df.part == "DSopt"]
test = df[df.part == "DStest"]

reducteur = O.scaler().fit(strn[VARS])          # ajusté sur le seul DStrn
X_strn = reducteur.transform(strn[VARS])
X_sopt = reducteur.transform(sopt[VARS])
X_test = reducteur.transform(test[VARS])

O.verif("0.2", np.allclose(X_strn.mean(axis=0), 0, atol=1e-9) and X_strn.shape[1] == 115,
        "des colonnes centrées sur DStrn et 115 colonnes",
        f"moyennes entre {X_strn.mean(axis=0).min():.3f} et {X_strn.mean(axis=0).max():.3f}")
print("moyenne par variable (extrait) :", X_strn.mean(axis=0)[:4])
print("écart-type par variable (extrait) :", X_strn.std(axis=0)[:4])
"""),

    md("""
### 0.3 · Regarder : la projection en 2D

115 variables ne s'affichent pas. On les projette dans un plan avec l'**ACP**
(analyse en composantes principales) : on cherche les deux directions qui expliquent
le plus de variation, et on dessine les points dessus.

**Attention, et c'est le point important.** Ce que vous voyez sur ce graphique est un
choix de représentation, pas une propriété des données. Deux projets différents
peuvent donner deux impressions opposées sur le même jeu. Notez la proportion de
variation expliquée : c'est ce que vous perdez en regardant le plan.
"""),

    exo("0.3", "Projeter et quantifier ce qu'on perd", """
Projetez les flux réduits dans le plan principal et relevez la proportion de
variation expliquée par les deux axes.
""", """
un tableau `Y` de 2 colonnes, et un nombre `variance_2d` entre 0 et 1.
""", """
`O.pca2d(X)` renvoie `(Y, ratios)` où `ratios` contient les deux proportions.
Faites la somme.
""", """
Y, ratios = ...
variance_2d = ...

O.verif("0.3", 0 < variance_2d <= 1 and Y.shape[1] == 2,
        "une projection à 2 colonnes et une somme de proportions entre 0 et 1",
        f"{Y.shape}, {variance_2d}")
print(f"variance expliquée : axe 1 = {ratios[0]:.1%}, axe 2 = {ratios[1]:.1%}, "
      f"total = {variance_2d:.1%}")
""", """
Y, ratios = O.pca2d(X_strn)
variance_2d = float(ratios.sum())

O.verif("0.3", 0 < variance_2d <= 1 and Y.shape[1] == 2,
        "une projection à 2 colonnes et une somme de proportions entre 0 et 1",
        f"{Y.shape}, {variance_2d}")
print(f"variance expliquée : axe 1 = {ratios[0]:.1%}, axe 2 = {ratios[1]:.1%}, "
      f"total = {variance_2d:.1%}")
"""),

    code("""
fig, ax = plt.subplots(figsize=(8, 5))
O.nuage(ax, Y, strn["type_appareil"].to_numpy(), sous=4)
ax.set_title(f"Les 115 variables vues de dessus — {variance_2d:.0%} de la variation")
plt.show()
"""),

    questions("""
Questions de partie 0 (réponse écrite dans le notebook)
""", [
        "Que voyez-vous sur ce nuage, en une phrase ? Nommez ce que vous prenez pour "
        "des groupes.",
        "Quelle proportion de la variation totale avez-vous perdue en passant de 115 "
        "à 2 dimensions ?",
        "Un appareil apparaît-il isolé des autres ? Est-ce une anomalie, ou un simple "
        "profil différent ?",
        "Si vous aviez réduit les variables sur tout le jeu, qu'auriez-vous appris "
        "sans le vouloir ?",
    ], "Répondez en français, dans une cellule markdown insérée sous le graphique.")
]
