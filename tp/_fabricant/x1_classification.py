# -*- coding: utf-8 -*-
"""Exercice 1 — Classification supervisée : la forêt qui vote.

Rappel de la séance 1, mais écrit pour être rejoué seul : les étudiants ont des
étiquettes, un déséquilibre de 75 %, et doivent constater que l'exactitude seule ne
dit rien. L'exercice se termine sur la colonne sans lien avec la cible : importance
faible, puis preuve qu'elle ne vaut rien.
"""

from _spec import code, exo, md, questions

CELLULES = [
    md("""
## Exercice 1 · Classification : une forêt qui vote

En séance 1, vous aviez déjà classé. On reprend le geste, mais avec une question de
cybersécurité explicite : **à quelle famille appartient cette connexion ?**

Un classifieur répond par une **classe** parmi un nombre fini. La forêt aléatoire ne
retient pas une règle, elle en retient `T` :

$$\\hat{y} = \\mathrm{mode}\\big(\\{h_1(x),\\ h_2(x),\\ \\dots,\\ h_T(x)\\}\\big)$$

Chaque `h_t` est un arbre : une suite de **seuils** sur une variable — « `nb_ports_distincts`
> 7 ? » — qui coupe le jeu en deux, encore, jusqu'à des feuilles presque pures. Chaque arbre
est entraîné sur un échantillon tiré avec remise et sur un sous-ensemble aléatoire des
variables. C'est cette double randomness qui compte : `T` arbres entraînés sur les mêmes
données et les mêmes variables voteraient tous comme un seul, et le vote ne corrigerait rien.

**Pourquoi s'en soucier en SOC ?** Un IDS à signature rate ce qu'il ne connaît pas. Un
classifieur appris sur du trafic étiqueté, lui, classe ce qu'il n'a jamais vu — à condition
qu'on lui ait fourni des étiquettes, ce que la partie non supervisée de la séance n'exige pas.
"""),

    md("""
### Le matériel

`data/ids.csv` contient 12 000 connexions d'un périmètre simulé, dix variables descriptives,
une colonne qui ne sert à rien, et une cible `classe` à cinq modalités :

| classe | ce que ça imite |
| --- | --- |
| `benin` | le trafic normal du parc |
| `scan` | un hôte qui sonde ports et adresses |
| `brute_force` | des tentatives d'authentification rapprochées |
| `ddos_syn` | un débit de SYN sans accusés |
| `exfiltration` | peu de connexions, mais grosses et lentes |

Les effectifs ne sont pas égaux, et c'est le sujet de l'exercice : le `benin` représente
75 % du jeu. La colonne `part` vaut `APP` (70 % de chaque classe) ou `TEST` (30 %) ; le
découpage est déjà fait, stratifié, reproductible. Vous n'avez pas à y toucher — vous avez
à ne pas l'oublier.
"""),

    code("""
ids, VARS_IDS = O.charger_ids()
print(ids.shape, len(VARS_IDS), "variables")
ids.head(3).iloc[:, :6]
"""),

    exo("1.1", "Compter avant de prédire", """
Répartissez les connexions entre les classes et les parts, puis calculez le **plancher** :
l'exactitude d'un modèle qui répondrait `benin` à toutes les lignes. Notez aussi la part du
`benin` dans le seul `TEST`.
""", """
un tableau `effectifs` (classes x parts) et un flottant `plancher` entre 0 et 1.
""", """
`pd.crosstab(ids["classe"], ids["part"])` fait le tableau. Pour le plancher :
`O.exactitude_naive(y)` renvoie la fréquence de la classe majoritaire — lisez son code,
c'est trois lignes.
""", """
effectifs = ...
plancher = ...

O.verif("1.1", effectifs.sum().sum() == len(ids) and 0.70 < plancher < 0.80,
        "un tableau qui compte bien les 12 000 lignes et un plancher proche de 0,75",
        f"{effectifs.sum().sum()} lignes, plancher {plancher:.3f}")
print(effectifs.to_string())
print(f"un modèle qui dit toujours « benin » gagne {plancher:.1%} d'exactitude sans rien voir")
""", """
effectifs = pd.crosstab(ids["classe"], ids["part"])
plancher = O.exactitude_naive(ids["classe"])

O.verif("1.1", effectifs.sum().sum() == len(ids) and 0.70 < plancher < 0.80,
        "un tableau qui compte bien les 12 000 lignes et un plancher proche de 0,75",
        f"{effectifs.sum().sum()} lignes, plancher {plancher:.3f}")
print(effectifs.to_string())
print(f"un modèle qui dit toujours « benin » gagne {plancher:.1%} d'exactitude sans rien voir")
"""),

    md("""
### 1.2 · Entraîner la forêt

Un arbre seul est **instable** : changez deux lignes du jeu d'apprentissage et sa
première coupe bouge. Le remède n'est pas un meilleur arbre, c'est une *dizaine de
mauvais arbres indépendants* — la forêt réduit la variance, pas le biais.

Deux réflexes de mise en forme, avant le premier `fit` :

- les variables explicatives forment un `DataFrame` **sans la cible** : glisser
  `classe` parmi les variables d'entrée n'est pas une erreur signalée, c'est une
  fuite de données ;
- la part `TEST` ne sert qu'une fois, à la fin. La regarder pour choisir vos
  hyperparamètres revient à corriger l'examen avant de le noter.

Une forêt ne se met pas à l'échelle : ses coupes sont des comparaisons (`x > 7`), donc
insensibles à l'unité. Retenez cette différence, l'exercice 4 y reviendra — un réseau de
neurones, lui, a besoin de la réduction.
"""),

    exo("1.2", "Faire voter les arbres", """
Entraînez une `RandomForestClassifier` de 200 arbres sur la part `APP` (graine fixée),
prédisez la part `TEST`, calculez l'exactitude.
""", """
`pred` : 3 600 classes prédites, et un flottant `exactitude` comparable au `plancher`.
""", """
`RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=-1)` — `n_jobs=-1`
utilise les cœurs, sinon l'entraînement traîne. Méthodes : `.fit(X, y)`, `.predict(X)`.
Exactitude : `np.mean(pred == y)` ou `score`.
""", """
from sklearn.ensemble import RandomForestClassifier

X_app = ...
y_app = ...
X_test = ...
y_test = ...

foret = ...
pred = ...
exactitude = ...

O.verif("1.2", len(pred) == 3600 and exactitude > plancher + 0.15,
        "3 600 prédictions et une exactitude nettement au-dessus du plancher",
        f"{len(pred)} prédictions, exactitude {exactitude:.3f} (plancher {plancher:.3f})")
print(f"exactitude {exactitude:.3f} · plancher {plancher:.3f}")
""", """
from sklearn.ensemble import RandomForestClassifier

X_app = ids.loc[ids.part == "APP", VARS_IDS]
y_app = ids.loc[ids.part == "APP", "classe"]
X_test = ids.loc[ids.part == "TEST", VARS_IDS]
y_test = ids.loc[ids.part == "TEST", "classe"]

foret = RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=-1).fit(X_app, y_app)
pred = foret.predict(X_test)
exactitude = float(np.mean(pred == y_test))

O.verif("1.2", len(pred) == 3600 and exactitude > plancher + 0.15,
        "3 600 prédictions et une exactitude nettement au-dessus du plancher",
        f"{len(pred)} prédictions, exactitude {exactitude:.3f} (plancher {plancher:.3f})")
print(f"exactitude {exactitude:.3f} · plancher {plancher:.3f}")
"""),

    md("""
### 1.3 · Une métrique par classe, sinon on ne voit rien

`exactitude = 0,98` est un bon chiffre. Il est aussi presque vide : la classe
`exfiltration` ne pèse que 60 lignes sur 3 600, elle peut être ratée deux fois sur cinq
sans bouger l'exactitude de plus d'un point.

On repart donc de la **matrice de confusion** : ses lignes sont la vérité, ses colonnes la
prédiction. Pour une classe `c` donnée :

- **vrais positifs** `TP` : la case `(c, c)` — annoncée `c`, et `c`.
- **faux négatifs** : la ligne `c` moins `TP` — c'était `c`, le modèle a dit autre chose.
- **faux positifs** : la colonne `c` moins `TP` — le modèle a dit `c`, ce n'était pas `c`.

$$\\text{rappel}_c = \\frac{TP_c}{TP_c + FN_c}\\quad\\text{« sur ce qui était }c\\text{, qu'en a-t-il vu ?»}$$

$$\\text{précision}_c = \\frac{TP_c}{TP_c + FP_c}\\quad\\text{« sur ce qu'il annonce }c\\text{, a-t-il raison ?»}$$

Les deux se contredisent utilement : abaisser la barre d'un classifieur augmente le rappel
d'une classe rare et fait tomber sa précision. C'est ce couple, pas l'exactitude, qui décide
si un détecteur est exploitable.
"""),

    exo("1.3", "Écrire la matrice, puis le rappel", """
Dressez la matrice de confusion avec `pd.crosstab` **seulement** — c'est un comptage, pas
une fonction de bibliothèque. Puis calculez, par classe, le rappel et la précision à partir
des cases, et comparez au calcul de `sklearn.metrics`.
""", """
`M` : matrice carrée 5x5 dont les lignes somment aux effectifs réels ; `rappel` et
`precision` : deux `Series` indexées par classe.
""", """
`pd.crosstab(y_test, pred)` : lignes = vrai, colonnes = prédit. Réindexez avec
`reindex(index=noms, columns=noms, fill_value=0)` pour que toutes les classes apparaissent.
Rappel = diagonale / somme de la ligne. Précision = diagonale / somme de la colonne.
""", """
noms = sorted(y_test.unique())
M = ...

TP = np.diag(M.to_numpy())
rappel = ...
precision = ...

from sklearn.metrics import precision_score, recall_score
O.verif("1.3", M.to_numpy().sum() == len(y_test)
        and np.allclose(rappel, recall_score(y_test, pred, labels=noms, average=None))
        and np.allclose(precision, precision_score(y_test, pred, labels=noms, average=None)),
        "les mêmes valeurs que sklearn, obtenues par un comptage",
        f"somme {M.to_numpy().sum()}, rappel {np.round(rappel, 3).tolist()}")
print(M.to_string())
print(pd.DataFrame({"rappel": rappel, "precision": precision}).round(3).to_string())
""", """
noms = sorted(y_test.unique())
M = pd.crosstab(y_test, pred).reindex(index=noms, columns=noms, fill_value=0)

TP = np.diag(M.to_numpy())
rappel = pd.Series(TP / M.sum(axis=1).to_numpy(), index=noms)
precision = pd.Series(TP / M.sum(axis=0).to_numpy(), index=noms)

from sklearn.metrics import precision_score, recall_score
O.verif("1.3", M.to_numpy().sum() == len(y_test)
        and np.allclose(rappel, recall_score(y_test, pred, labels=noms, average=None))
        and np.allclose(precision, precision_score(y_test, pred, labels=noms, average=None)),
        "les mêmes valeurs que sklearn, obtenues par un comptage",
        f"somme {M.to_numpy().sum()}, rappel {np.round(rappel, 3).tolist()}")
print(M.to_string())
print(pd.DataFrame({"rappel": rappel, "precision": precision}).round(3).to_string())
"""),

    code("""
fig, ax = plt.subplots(figsize=(6.6, 5.4))
O.carte_confusion(ax, M.to_numpy(), noms)
ax.set_title("La forêt se trompe peu, et surtout sur la classe rare")
plt.tight_layout()
plt.show()

ratée = rappel.idxmin()
print(f"classe la moins bien vue : {ratée} — rappel {rappel.min():.3f} "
      f"sur {int(M.loc[ratée].sum())} connexions de test")
"""),

    md("""
### 1.4 · Les variables qui parlent, et celle qui ment

Une forêt expose `feature_importances_` : la part de réduction d'impureté apportée par
chaque variable, sommée sur tous les arbres, normalisée pour que le total fasse 1. C'est
séduisant et dangereux : **une importance n'est pas une cause**, et elle n'est jamais
exactement nulle — un arbre toujours plus haut trouvera toujours une coupe qui sépare
deux classes par hasard, dans le bruit.

La colonne `nb_requetes_ntp` a été générée sans aucun lien avec les classes. Vous allez
d'abord voir qu'elle reçoit une petite importance, puis le prouver par un test.
"""),

    exo("1.4", "Classer les importances", """
Récupérez les importances de la forêt, classez-les de la plus forte à la plus faible, et
repérez la colonne inutile.
""", """
une `Series` `importances` triée, dont le total vaut 1, et un nom
`sans_interet = "..."`.
""", """
`foret.feature_importances_` est un tableau dans l'ordre des colonnes de `X_app` :
`pd.Series(foret.feature_importances_, index=X_app.columns)`. Tri par valeur.
""", """
importances = ...
importances_tries = ...
sans_interet = ...   # le nom de la colonne, entre guillemets

O.verif("1.4", np.isclose(importances.sum(), 1.0)
        and abs(importances.loc[sans_interet]) < 0.03,
        "des importances qui somment à 1, et la colonne utile la plus faible",
        f"total {importances.sum():.3f} · {sans_interet} = {importances.loc[sans_interet]:.4f}")
print(importances_tries.round(4).to_string())
""", """
importances = pd.Series(foret.feature_importances_, index=X_app.columns)
importances_tries = importances.sort_values(ascending=False)
sans_interet = importances_tries.index[-1]

O.verif("1.4", np.isclose(importances.sum(), 1.0)
        and abs(importances.loc[sans_interet]) < 0.03,
        "des importances qui somment à 1, et la colonne utile la plus faible",
        f"total {importances.sum():.3f} · {sans_interet} = {importances.loc[sans_interet]:.4f}")
print(importances_tries.round(4).to_string())
"""),

    exo("1.5", "Le test qui tranche", """
Entraînez une seconde forêt **avec cette seule colonne**, et mesurez son exactitude sur le
même `TEST`. Concluez : la petite importance mesurée en 1.4 était-elle un début de signal ?
""", """
`exactitude_seule` : un flottant à comparer à `plancher`.
""", """
Même classifieur, même graine, une colonne : `X_app[[sans_interet]]` (notez la double
parenthèse, qui garde un `DataFrame` au lieu d'une `Series`).
""", """
seule = ...
...
exactitude_seule = ...

O.verif("1.5", exactitude_seule < plancher + 0.03,
        "qu'une forêt entraînée sur la colonne inutile ne dépasse pas le plancher",
        f"exactitude {exactitude_seule:.3f} pour un plancher à {plancher:.3f}")
print(f"une forêt, une seule variable : {exactitude_seule:.3f} · plancher {plancher:.3f}")
""", """
seule = RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=-1)
seule.fit(X_app[[sans_interet]], y_app)
exactitude_seule = float(np.mean(seule.predict(X_test[[sans_interet]]) == y_test))

O.verif("1.5", exactitude_seule < plancher + 0.03,
        "qu'une forêt entraînée sur la colonne inutile ne dépasse pas le plancher",
        f"exactitude {exactitude_seule:.3f} pour un plancher à {plancher:.3f}")
print(f"une forêt, une seule variable : {exactitude_seule:.3f} · plancher {plancher:.3f}")
"""),

    questions("""
Bilan de l'exercice 1 (réponse écrite, en français)
""", [
        "Votre exactitude est de 0,98, le plancher de 0,75. Écrivez la phrase que vous "
        "diriez à un responsable, avec les deux chiffres et la métrique par classe — "
        "laquelle des deux classes doit être citée, et pourquoi ?",
        "`exfiltration` est la classe la moins bien rappelée. Est-ce un manque de données, "
        "un manque de variables, ou un vrai recouvrement de profils ? Regardez la ligne "
        "correspondante dans la matrice avant de répondre.",
        "La colonne inutile a une importance de quelques millièmes. Qu'est-ce que le test "
        "de l'exercice 1.5 prouve, et ce que les importances seules ne prouvaient pas ?",
        "Vous avez 200 arbres. Que se passe-t-il si vous passez à 2 000, et pourquoi ce "
        "n'est pas la valeur qui ajuste le modèle ?",
    ], "Livrable annoncé : une matrice de confusion, un rappel par classe, une variable "
       "inutile confondue. Insérez une cellule markdown sous ces questions.")
]
