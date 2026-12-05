# -*- coding: utf-8 -*-
"""Exercice 2 — Régression : la forme la plus simple d'un modèle.

Une cible continue, trois métriques écrites à la main, une variable inutile démasquée
par son poids, et un bonus polynôme pour voir le surapprentissage costaud plutôt que
spectaculaire.
"""

from _spec import code, exo, md, questions

CELLULES = [
    md("""
## Exercice 2 · Régression : combien, pas lequel

Dans l'exercice 1, la réponse était une **classe** parmi cinq. Ici la réponse est un
**nombre** : « combien de Mb/h sur ce collecteur ? ». Le modèle est une somme pondérée de
variables plus une constante :

$$\\hat{y} = w_1x_1 + w_2x_2 + \\dots + w_nx_n + b$$

Apprendre veut dire trouver les valeurs de `w` et `b` qui rendent la prédiction `y_hat`
aussi proche que possible de la réalité `y`. Le désaccord entre les deux s'appelle l'erreur,
ou la **perte** ; la choisir et la minimiser est tout l'algorithme.

Gardez la différence avec l'exercice 1 en tête : une sortie continue n'a pas de classe à
deviner, donc **pas d'exactitude**. On rend des écarts, en unités de la cible.
"""),

    md("""
### 2.1 · Le matériel

`data/debit.csv` contient 600 relevés horaires d'un collecteur de flux, six variables
descriptives et une cible : le débit sortant en Mb/h. **L'une des six variables ne sert à
rien** : elle a été générée sans lien avec le débit. Vous ne savez pas laquelle, et c'est
précisément ce que la régression va vous dire.

Pourquoi s'en soucier ? Parce qu'en SOC, la tentation est de donner au modèle toutes les
colonnes du journal. Une variable inutile n'est pas neutre : elle capte du bruit et elle se
pare d'un poids non nul qui ressemblera à une cause.
"""),

    code("""
debit = O.charger_debit()
print(debit.shape)
debit.head(3)
"""),

    exo("2.1", "Découper dans l'ordre", """
Séparez les 70 premiers pour cent (les plus anciens) pour l'apprentissage, le reste pour
l'évaluation. La cible est `debit_Mb_h` ; les variables explicatives sont les six colonnes
de mesure.
""", """
`Xr_strn`, `yr_strn`, `Xr_test`, `yr_test` aux bonnes tailles.
""", """
Comme `debit` est trié par `heure`, un simple découpage positionnel suffit :
`debit.iloc[:n]` et `debit.iloc[n:]`. Ne mélangez pas les lignes avant de découper : sur une
série temporelle, un tirage aléatoire fait apprendre demain dans les données d'hier.
""", """
n_strn = int(len(debit) * 0.7)
Xr_strn = ...
yr_strn = ...
Xr_test = ...
yr_test = ...

O.verif("2.1", len(Xr_strn) == 420 and len(Xr_test) == 180 and Xr_strn.shape[1] == 6,
        "420 lignes d'apprentissage, 180 d'évaluation, 6 variables",
        f"{len(Xr_strn)}, {len(Xr_test)}, {Xr_strn.shape[1]}")
print(Xr_strn.columns.tolist())
""", """
n_strn = int(len(debit) * 0.7)
Xr_strn = debit.iloc[:n_strn, 1:7]
yr_strn = debit.iloc[:n_strn]["debit_Mb_h"]
Xr_test = debit.iloc[n_strn:, 1:7]
yr_test = debit.iloc[n_strn:]["debit_Mb_h"]

O.verif("2.1", len(Xr_strn) == 420 and len(Xr_test) == 180 and Xr_strn.shape[1] == 6,
        "420 lignes d'apprentissage, 180 d'évaluation, 6 variables",
        f"{len(Xr_strn)}, {len(Xr_test)}, {Xr_strn.shape[1]}")
print(Xr_strn.columns.tolist())
"""),

    md("""
### Avant de calculer : la perte, la MSE, le gradient

Quatre mots reviennent dans tout le TP. Ils ne désignent rien de technique au-delà de leur
sens ordinaire, et les connaître avant de coder évite de croire qu'un sigle est un résultat.

**La perte** (en anglais *loss*, ou « erreur ») est **un seul nombre** qui dit à quel point
le modèle se trompe. Sans elle, l'affirmation « ce modèle est meilleur » est vide : il faut
un chiffre. Il se construit en trois gestes — l'écart `y - y_hat`, le signe retiré, la
moyenne sur toutes les lignes.

$$\\mathrm{MSE} = \\frac{1}{n}\\sum_{i=1}^{n}(y_i - \\hat{y}_i)^2$$

**La MSE** — *Mean Squared Error*, la moyenne des carrés des écarts — est la perte la plus
courante. Le carré fait deux choses : il empêche un écart positif et un écart négatif de
s'annuler, et il grossit les gros ratés (un écart de 10 Mb/h coûte 100, dix écarts de
1 Mb/h coûtent 10). C'est un **choix de valeur**, pas une loi : la MAE de l'exercice 2.4 est
la même idée sans le carré, et elle punit beaucoup moins les extrêmes.

**Le gradient** est la pente de cette perte par rapport à chaque poids : « si je bouge `w`
de 0,01, la perte monte ou descend, et de combien ? ». Il se note `∂E/∂w`. Un modèle à
31 paramètres a 31 pentes — l'ensemble, c'est le gradient.

**La descente de gradient** est la façon de trouver les poids sans les calculer d'un coup :
on mesure la pente, on fait un petit pas **dans le sens contraire** de la pente, on
recommence. La taille de ce pas est `α`, le **taux d'apprentissage**.

Pourquoi s'infliger des pas alors qu'une droite se résout exactement ? Parce que la solution
exacte n'existe que lorsque la perte est un polynôme du second degré des poids. Dès qu'un
réseau de neurones s'en mêle (exercice 4), il ne reste que descendre — et vous le ferez sans
l'écrire : `MLPRegressor(solver="adam")` descend à votre place. Vous l'écrirez une fois, à la
main, dans l'exercice 4.1.
"""),

    md("""
### 2.2 · Ajuster la droite

`LinearRegression()` résout le problème exactement (pas de descente de gradient ici) : il
trouve les poids qui minimisent la somme des carrés des écarts. On l'enveloppe dans un
`Pipeline` pour que la réduction des variables fasse partie du modèle — sinon, `Xr_test`
n'aurait jamais été transformé de la même manière que `Xr_strn`, et les poids ne se
compareraient plus.

La réduction (`StandardScaler`) ne change **pas** la prédiction d'une régression linéaire,
mais elle change la lecture des poids : sans elle, un coefficient se compare en unités de la
variable, et `debit_Mb_h` par paquet de 1 500 octets n'est pas comparable à un ratio entre 0
et 1.
"""),

    exo("2.2", "Entraîner et prédire", """
Construisez un pipeline `StandardScaler` + `LinearRegression`, ajustez-le sur `Xr_strn`, puis
prédisez le débit de la part de test.
""", """
un tableau `predictions` de 180 valeurs.
""", """
`Pipeline([("reduction", StandardScaler()), ("modele", LinearRegression())])` — les deux
dernières classes viennent de `sklearn.preprocessing` et `sklearn.linear_model`. Méthodes :
`.fit(X, y)`, `.predict(X)`.
""", """
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

modele = ...
...
predictions = ...

O.verif("2.2", len(predictions) == len(yr_test) and np.isfinite(predictions).all(),
        "180 prédictions finies", f"{len(predictions)} prédictions")
print(predictions[:5])
""", """
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

modele = Pipeline([("reduction", StandardScaler()), ("modele", LinearRegression())])
modele.fit(Xr_strn, yr_strn)
predictions = modele.predict(Xr_test)

O.verif("2.2", len(predictions) == len(yr_test) and np.isfinite(predictions).all(),
        "180 prédictions finies", f"{len(predictions)} prédictions")
print(predictions[:5])
"""),

    md("""
### 2.3 · Trois façons de mesurer l'écart

Écrire les formules vous-même, une fois, sert à comprendre ce que les métriques cachent.
Soient `y` la réalité et `y_hat` la prédiction, sur `n` flux :

- **MAE** — erreur absolue moyenne : la moyenne des `|y - y_hat|`. En unités de la cible,
  donc lisible pour un exploitant : « en moyenne, à côté de tant de Mb/h ».
- **RMSE** — racine de la moyenne des `(y - y_hat)²`. Elle punit lourdement les gros ratés ;
  c'est la métrique à regarder quand une erreur de 100 Mb/h coûte bien plus que dix erreurs
  de 10. Notez que `RMSE = racine(MSE)` : la perte et la métrique rendue lisible sont la même
  chose, remise à l'échelle.
- **R²** — la part de variation expliquée : `1 - (somme des carrés des écarts) / (somme des
  carrés des écarts à la moyenne)`. 1 = parfait, 0 = aussi mauvais que prédire la moyenne,
  négatif = pire que la moyenne.
"""),

    exo("2.3", "MAE, RMSE, R² sans bibliothèque", """
Calculez les trois métriques avec `numpy` seulement, puis comparez au calcul fait par
`sklearn`. Un modèle n'est jamais validé par la bibliothèque qui l'a entraîné, mais par une
seconde implémentation.
""", """
`mae`, `rmse`, `r2` — trois flottants — et la confirmation qu'ils correspondent à ceux de
`sklearn.metrics`.
""", """
`ecart = yr_test - predictions`. MAE = moyenne des valeurs absolues ; RMSE = racine carrée
de la moyenne des carrés ; R² = `1 - somme(ecart²) / somme((y - moyenne(y))²)`.
`from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score`.
""", """
ecart = ...
mae = ...
rmse = ...
r2 = ...

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
O.verif("2.3", np.isclose(mae, mean_absolute_error(yr_test, predictions))
        and np.isclose(rmse, np.sqrt(mean_squared_error(yr_test, predictions)))
        and np.isclose(r2, r2_score(yr_test, predictions)),
        "les mêmes valeurs que sklearn", f"mae={mae:.3f} rmse={rmse:.3f} r2={r2:.3f}")
print(f"MAE {mae:.2f} Mb/h · RMSE {rmse:.2f} Mb/h · R² {r2:.3f}")
""", """
ecart = yr_test - predictions
mae = float(np.mean(np.abs(ecart)))
rmse = float(np.sqrt(np.mean(ecart ** 2)))
r2 = float(1 - np.sum(ecart ** 2) / np.sum((yr_test - yr_test.mean()) ** 2))

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
O.verif("2.3", np.isclose(mae, mean_absolute_error(yr_test, predictions))
        and np.isclose(rmse, np.sqrt(mean_squared_error(yr_test, predictions)))
        and np.isclose(r2, r2_score(yr_test, predictions)),
        "les mêmes valeurs que sklearn", f"mae={mae:.3f} rmse={rmse:.3f} r2={r2:.3f}")
print(f"MAE {mae:.2f} Mb/h · RMSE {rmse:.2f} Mb/h · R² {r2:.3f}")
"""),

    md("""
### 2.4 · Deux graphiques, deux questions différentes

- **Prédit contre observé** : le modèle est-il honnête partout, ou rate-t-il dans un coin du
  domaine ? L'idéal est la diagonale.
- **Résidus contre prédit** : l'écart restant est-il du bruit sans forme, ou une structure
  que le modèle n'a pas vue ? Une courbe dans les résidus veut dire qu'il reste de
  l'information exploitable — et que la droite n'était pas le bon modèle.
"""),

    exo("2.4", "Tracer", """
Tracez les deux graphiques côte à côte. Sur le premier, ajoutez la diagonale idéale.
""", """
une figure à deux sous-figures, `ax[0]` avec les points et la diagonale, `ax[1]` avec les
résidus et une ligne à zéro.
""", """
`plt.subplots(1, 2, figsize=(11, 4))`. La diagonale : `ax.plot(limite, limite, ...)`.
Pensez aux titres et aux labels : un graphique sans axes n'est pas livrable.
""", """
fig, ax = ...
...
plt.show()
""", """
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].scatter(yr_test, predictions, s=18, color=O.COULEURS["bleu"], alpha=.8)
limites = [min(yr_test.min(), predictions.min()), max(yr_test.max(), predictions.max())]
ax[0].plot(limites, limites, color=O.COULEURS["encre"], lw=1.2)
ax[0].set_xlabel("débit observé (Mb/h)")
ax[0].set_ylabel("débit prédit (Mb/h)")
ax[0].set_title(f"Prédit contre observé — R² = {r2:.2f}")

ax[1].scatter(predictions, ecart, s=18, color=O.COULEURS["ambre"], alpha=.8)
ax[1].axhline(0, color=O.COULEURS["encre"], lw=1.2)
ax[1].set_xlabel("débit prédit (Mb/h)")
ax[1].set_ylabel("écart (Mb/h)")
ax[1].set_title("Résidus : reste-t-il une forme ?")
plt.tight_layout()
plt.show()
"""),

    md("""
### 2.5 · Lire les poids

C'est la raison pour laquelle on aime la régression linéaire en contexte réglementé : le
modèle se lit. Un poids réduit de +2,3 veut dire « à variables égales, une hausse d'un
écart-type de cette variable déplace le débit de 2,3 Mb/h ». Comparez : la forêt de l'exercice
1 donne une importance, pas un sens, et pas une unité.
"""),

    exo("2.5", "Lire les poids", """
Récupérez les coefficients du modèle linéaire, classez-les du plus fort au plus faible et
identifiez la variable inutile. Les poids sont ceux du modèle **réduit** : pour les comparer
entre variables, il faut justement que la réduction ait été faite.
""", """
un `Series` des poids triés, et le nom de la variable qui ne dit rien :
`sans_interet = "..."`.
""", """
Le modèle est dans le pipeline : `modele.named_steps["modele"].coef_`. Rangez les colonnes de
`Xr_strn` comme un index : `pd.Series(coef, index=Xr_strn.columns)`.
""", """
poids = ...
poids_tries = ...
sans_interet = ...   # le nom de la colonne, entre guillemets

O.verif("2.5", abs(poids.loc[sans_interet]) < 0.15,
        "le poids le plus proche de zéro", f"{sans_interet} → {poids.loc[sans_interet]:.3f}")
print(poids_tries.round(3).to_string())
""", """
poids = pd.Series(modele.named_steps["modele"].coef_, index=Xr_strn.columns)
poids_tries = poids.sort_values(key=np.abs, ascending=False)
sans_interet = poids_tries.index[-1]

O.verif("2.5", abs(poids.loc[sans_interet]) < 0.15,
        "le poids le plus proche de zéro", f"{sans_interet} → {poids.loc[sans_interet]:.3f}")
print(poids_tries.round(3).to_string())
"""),

    md("""
### 2.6 · Bonus · la profondeur se paie

Le même piège, en version continue. On remplace une variable par un polynôme de cette
variable : degré 1 = droite, degré 3 = courbe souple, degré 14 = machine à épouser le bruit.
Notre cible est presque linéaire : le degré 14 ne peut qu'apprendre le bruit. Le dégât sera
visible mais modéré — c'est instructif, le surapprentissage n'est pas toujours spectaculaire,
il est surtout systématiquement dans le mauvais sens.
"""),

    exo("2.6", "Surapprentissage contrôlé", """
Pour chaque degré, ajustez une régression polynomiale sur `nb_flux_par_min` seule et notez
l'erreur d'apprentissage et l'erreur de test.
""", """
un tableau `degres`, `erreur_strn`, `erreur_test` — et une colonne où l'erreur de test remonte
alors que celle d'apprentissage baisse.
""", """
`Pipeline([("poly", PolynomialFeatures(deg, include_bias=False)), ("reduction",
StandardScaler()), ("m", LinearRegression())])`, puis `root_mean_squared_error`, disponible
dans `sklearn.metrics`.
""", """
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import root_mean_squared_error

resultats = []
for deg in [1, 3, 14]:
    pipe = ...
    ...
    resultats.append(dict(degre=deg, erreur_strn=..., erreur_test=...))

courbe_poly = pd.DataFrame(resultats)
O.verif("2.6", courbe_poly["erreur_test"].iloc[-1] > courbe_poly["erreur_test"].iloc[0],
        "que le degré 14 soit moins bon en test qu'en apprentissage",
        f"test : {courbe_poly['erreur_test'].tolist()}")
print(courbe_poly.round(3).to_string(index=False))
""", """
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import root_mean_squared_error

resultats = []
for deg in [1, 3, 14]:
    pipe = Pipeline([("poly", PolynomialFeatures(deg, include_bias=False)),
                     ("reduction", StandardScaler()), ("m", LinearRegression())])
    x = debit[["nb_flux_par_min"]]
    y = debit["debit_Mb_h"]
    b = int(len(debit) * 0.7)
    pipe.fit(x.iloc[:b], y.iloc[:b])
    resultats.append(dict(degre=deg,
                          erreur_strn=root_mean_squared_error(y.iloc[:b], pipe.predict(x.iloc[:b])),
                          erreur_test=root_mean_squared_error(y.iloc[b:], pipe.predict(x.iloc[b:]))))

courbe_poly = pd.DataFrame(resultats)
O.verif("2.6", courbe_poly["erreur_test"].iloc[-1] > courbe_poly["erreur_test"].iloc[0],
        "que le degré 14 soit moins bon en test qu'en apprentissage",
        f"test : {courbe_poly['erreur_test'].tolist()}")
print(courbe_poly.round(3).to_string(index=False))
"""),

    questions("""
Bilan de l'exercice 2 (réponse écrite, en français)
""", [
        "Votre MAE est une moyenne. Un exploitant qui doit intervenir sur les 1 % de flux "
        "les plus anormaux a-t-il besoin de cette moyenne ?",
        "Quel est le R² sur la part de test ? Que perdriez-vous en le traduisant à un "
        "responsable par « le modèle explique tant pour cent du trafic » ?",
        "La variable inutile a-t-elle un poids exactement nul ? Que répondez-vous à "
        "quelqu'un qui lit ce petit poids comme un début de signal ?",
        "Les résidus du graphique 2.4 sont-ils plats ? Si une forme reste, que feriez-vous "
        "de cette information — et avec quel modèle ?",
    ], "Livrable annoncé : MAE, RMSE, R², prédit-observé, résidus, la variable inutile. "
       "Insérez une cellule markdown sous ces questions.")
]
