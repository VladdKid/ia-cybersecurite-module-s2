# -*- coding: utf-8 -*-
"""Exercice 4 — Deep learning : un neurone, puis leur empilement.

Un seul neurone entraîné à la main — la seule descente de gradient écrite par les
étudiants —, puis l'empilement confié à scikit-learn, puis la comparaison avec la forêt
de l'exercice 1 sur la même table, et enfin le prix de la profondeur mesuré en lignes.
"""

from _spec import code, exo, md, questions

CELLULES = [
    md("""
## Exercice 4 · Un neurone, puis leur empilement

Un **neurone formel** ne fait rien de mystérieux. Il additionne ses entrées pondérées,
ajoute une constante, puis écrase le résultat entre 0 et 1 :

$$a = f\\big(\\textstyle\\sum_i w_i x_i + b\\big) = f(w \\cdot x + b),\\qquad
f(z)=\\frac{1}{1+e^{-z}}$$

C'est la droite de l'exercice 2 (`w · x + b`), plus une **rampe** (`f`, la sigmoïde) qui
sature de chaque côté. Ce petit objet est déjà un classifieur : `a` se lit comme une
probabilité, et un seuil à 0,5 décide la classe.

**Empilez-les et vous avez un réseau.** Une couche de `m` neurones = `m` droites calculées en
même temps, donc `m` demi-plans ; la couche suivante prend ces `m` sorties comme entrées.
Chaque couche réécrit l'espace des variables en un espace plus commode, et c'est la
composition de ces repliages qui rend possible une frontière qu'aucune droite ne trace.

Il manque une chose : comment trouver les poids de *toutes* ces couches ? — la descente de
gradient de l'exercice 2, appliquée couche par couche en repartant de la sortie. C'est la
**rétropropagation**, et vous allez d'abord écrire le cas simple, à un seul neurone.
"""),

    code("""
ids, VARS_IDS = O.charger_ids()
X_app = ids.loc[ids.part == "APP", VARS_IDS]
y_app = ids.loc[ids.part == "APP", "classe"]
X_test = ids.loc[ids.part == "TEST", VARS_IDS]
y_test = ids.loc[ids.part == "TEST", "classe"]
plancher = O.exactitude_naive(ids["classe"])
print(f"{len(X_app)} lignes d'apprentissage · {len(X_test)} de test · "
      f"{len(VARS_IDS)} variables · plancher {plancher:.2f}")
"""),

    md("""
### 4.1 · Le neurone, entraîné à la main

On prend deux variables de `data/ids.csv` et deux classes — `benin` contre `ddos_syn` — pour
pouvoir dessiner le résultat. Cette partie n'utilise **aucune** classe de scikit-learn : vous
écrivez la prédiction, la perte, le gradient, la mise à jour. C'est le seul endroit du TP où
vous le faites, et c'est celui qui explique les trois autres.

Pour une sortie sigmoïde, la perte usuelle est la **logistique** (les Anglo-Saxons disent
*binary cross-entropy*), parce qu'elle punit fort une prédiction sûre et fausse :

$$E(w,b) = -\\frac1n \\sum_i \\big[y_i \\ln a_i + (1-y_i)\\ln(1-a_i)\\big]$$

Sa pente par rapport aux poids a une forme étonnamment simple, où la dérivée de la sigmoïde se
réduit : $\\partial E/\\partial w = \\frac1n X^{\\top}(a - y)$. Le gradient est l'écart moyen,
reporté sur les variables — exactement le geste défini avant l'exercice 2.2.
"""),

    code("""
DEUX = ["nb_connexions_source", "nb_ports_distincts"]
CIBLE = "ddos_syn"

sous = ids[(ids.part == "APP") & ids.classe.isin(["benin", CIBLE])].reset_index(drop=True)
ten = ids[(ids.part == "TEST") & ids.classe.isin(["benin", CIBLE])].reset_index(drop=True)
reducteur = O.scaler().fit(sous[DEUX])
Xn, yn = reducteur.transform(sous[DEUX]), (sous.classe == CIBLE).to_numpy(float)
Xn_te, yn_te = reducteur.transform(ten[DEUX]), (ten.classe == CIBLE).to_numpy(float)
print(f"{len(yn)} flux d'apprentissage, {len(yn_te)} de test · variables : {DEUX}")
"""),

    exo("4.1", "Descendre la pente, vous-même", """
Écrivez la boucle d'apprentissage d'un neurone : prédiction sigmoïde, perte logistique,
gradient, mise à jour des poids avec un pas `alpha`. Trois cents itérations, en gardant la
perte de chaque itération dans `historique`.
""", """
`w` (deux nombres), `b`, une liste `historique` de 300 pertes décroissantes, et un flottant
`exactitude_neurone` calculé sur le test.
""", """
Sigmoïde : `1 / (1 + np.exp(-z))`. Perte : `-np.mean(y * np.log(a + 1e-12) + (1 - y) *
np.log(1 - a + 1e-12))` — le `1e-12` évite `log(0)`. Gradient : `X.T @ (a - y) / len(y)`, et
`np.mean(a - y)` pour le biais. Mise à jour : **soustraire** le gradient, `w -= alpha * grad`.
""", """
w = np.zeros(Xn.shape[1])
b = 0.0
alpha, historique = 0.5, []

for it in range(300):
    a_sig = ...
    historique.append(...)
    grad_w = ...
    grad_b = ...
    w = ...
    b = ...

proba_test = ...
exactitude_neurone = ...

O.verif("4.1", historique[-1] < historique[0] / 5 and 0.90 < exactitude_neurone <= 1.0,
        "une perte divisée par au moins cinq et une exactitude de test au-dessus de 0,90",
        f"perte {historique[0]:.3f} -> {historique[-1]:.4f}, exactitude {exactitude_neurone:.3f}")
print(f"poids appris : {np.round(w, 3)} · biais {b:.3f} · perte {historique[0]:.3f} → "
      f"{historique[-1]:.4f}")
""", """
w = np.zeros(Xn.shape[1])
b = 0.0
alpha, historique = 0.5, []

for it in range(300):
    a_sig = 1 / (1 + np.exp(-(Xn @ w + b)))
    historique.append(float(-np.mean(yn * np.log(a_sig + 1e-12)
                                     + (1 - yn) * np.log(1 - a_sig + 1e-12))))
    grad_w = Xn.T @ (a_sig - yn) / len(yn)
    grad_b = float(np.mean(a_sig - yn))
    w = w - alpha * grad_w
    b = b - alpha * grad_b

proba_test = 1 / (1 + np.exp(-(Xn_te @ w + b)))
exactitude_neurone = float(np.mean((proba_test > 0.5) == (yn_te > 0.5)))

O.verif("4.1", historique[-1] < historique[0] / 5 and 0.90 < exactitude_neurone <= 1.0,
        "une perte divisée par au moins cinq et une exactitude de test au-dessus de 0,90",
        f"perte {historique[0]:.3f} -> {historique[-1]:.4f}, exactitude {exactitude_neurone:.3f}")
print(f"poids appris : {np.round(w, 3)} · biais {b:.3f} · perte {historique[0]:.3f} → "
      f"{historique[-1]:.4f}")
"""),

    code("""
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4))

gx, gy = np.meshgrid(np.linspace(Xn[:, 0].min() - 1, Xn[:, 1].max() + 1, 120),
                     np.linspace(Xn[:, 0].min() - 1, Xn[:, 1].max() + 1, 120))
proba = 1 / (1 + np.exp(-(np.column_stack([gx.ravel(), gy.ravel()]) @ w + b)))
ax[0].contourf(gx, gy, proba.reshape(gx.shape), levels=12, cmap="Blues", alpha=.85)
ax[0].contour(gx, gy, proba.reshape(gx.shape), levels=[0.5], colors=O.COULEURS["rouge"],
              linewidths=2)
ax[0].scatter(Xn[yn == 0, 0], Xn[yn == 0, 1], s=8, color=O.COULEURS["vert"], alpha=.5,
              label="benin")
ax[0].scatter(Xn[yn == 1, 0], Xn[yn == 1, 1], s=8, color=O.COULEURS["ambre"], alpha=.6,
              label=CIBLE)
ax[0].set_xlabel(DEUX[0] + " (z)")
ax[0].set_ylabel(DEUX[1] + " (z)")
ax[0].set_title("Un neurone : une droite, deux moitiés")
ax[0].legend(fontsize=9)

ax[1].plot(historique, color=O.COULEURS["bleu"], lw=1.8)
ax[1].set_yscale("log")
ax[1].set_xlabel("itération")
ax[1].set_ylabel("perte logistique")
ax[1].set_title("La descente : chaque pas réduit la perte")
plt.tight_layout()
plt.show()
"""),

    md("""
### 4.2 · Empiler : compter ce qu'on apprend

Un réseau `11 → 32 → 16 → 5` est décrit par `hidden_layer_sizes=(32, 16)` : deux couches
cachées, de 32 puis 16 neurones, et une couche de sortie de 5 neurones — une par classe.

Un neurone possède un poids **par entrée** plus un biais. Donc une couche de `m` neurones
suivant `p` entrées coûte `p × m + m` paramètres. C'est tout, et c'est ce qui rend le compte
vérifiable à la main :

$$\\text{paramètres} = \\sum_{\\text{couches}} (n_{\\text{in}} \\times n_{\\text{out}} + n_{\\text{out}})$$

Comparez avec l'exercice 1 : une forêt de 200 arbres n'a pas de poids à lire, elle a des
milliers de coupes empilées. La lisibilité n'est pas le même objet.
"""),

    exo("4.2", "Compter les paramètres", """
Calculez le nombre de paramètres d'un réseau `11 → 32 → 16 → 5` **par le calcul**, puis
entraînez-en un sur les onze variables et retrouvez le même nombre dans `mlp.coefs_` et
`mlp.intercepts_`.
""", """
deux entiers égaux : celui de votre somme, celui de la bibliothèque.
""", """
`mlp.coefs_` est une liste de matrices (une par couche) et `mlp.intercepts_` une liste de
vecteurs. Le total vaut `sum(w.size for w in mlp.coefs_) + sum(b.size for b in
mlp.intercepts_)` — c'est exactement `O.memoire_modele(mlp)`.
""", """
from sklearn.neural_network import MLPClassifier

attente = ...
mlp = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=200, random_state=0)
...
retrouve = ...

O.verif("4.2", attente == retrouve == O.memoire_modele(mlp),
        "que le compte à la main corresponde aux tableaux de la bibliothèque",
        f"calculé {attente}, réseau {retrouve}")
print(f"11→32→16→5 = {attente} paramètres · formes des couches : "
      f"{[tuple(w.shape) for w in mlp.coefs_]}")
""", """
from sklearn.neural_network import MLPClassifier

attente = 11 * 32 + 32 + 32 * 16 + 16 + 16 * 5 + 5
mlp = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=200, random_state=0)
mlp.fit(X_app, y_app)
retrouve = sum(w.size for w in mlp.coefs_) + sum(b.size for b in mlp.intercepts_)

O.verif("4.2", attente == retrouve == O.memoire_modele(mlp),
        "que le compte à la main corresponde aux tableaux de la bibliothèque",
        f"calculé {attente}, réseau {retrouve}")
print(f"11→32→16→5 = {attente} paramètres · formes des couches : "
      f"{[tuple(w.shape) for w in mlp.coefs_]}")
"""),

    md("""
### 4.3 · Le même jeu que l'exercice 1

Revenons sur les douze mille connexions étiquetées, à cinq classes, avec les onze variables.
Vous connaissez le plancher : 0,75. Deux modèles, même découpage, mêmes métriques par classe —
et une différence de traitement qui n'est pas un détail :

| | forêt aléatoire | réseau de neurones |
| --- | --- | --- |
| mise à l'échelle | inutile (des comparaisons) | **obligatoire** (des sommes pondérées) |
| ce qu'il apprend | des seuils sur des variables | des combinaisons continues de toutes |
| lecture | des importances | rien de lisible |
| réglage principal | `n_estimators`, `max_depth` | architecture, `alpha`, `max_iter`, `learning_rate` |
| coût | parallèle, stable | une optimisation itérative, sensible à la graine |

La cellule de démarrage masque le `ConvergenceWarning: Maximum iterations (200) reached` —
retirez le filtre et il réapparaît. Ce n'est pas une faute à vous : l'optimiseur n'a pas fini
de descendre. Un modèle qui n'a pas convergé n'est pas un modèle faux, c'est un modèle dont on
ne connaît pas encore la variance. Notez-le, montez `max_iter`, et dites dans votre compte
rendu lequel des deux chiffres vous rendez.
"""),

    exo("4.3", "Forêt contre réseau, sur la même table", """
Entraînez les deux modèles sur la part `APP`, prédisez la part `TEST`, et comparez l'exactitude
et le rappel de chaque classe.
""", """
un tableau `comparatif` (une ligne par classe, deux colonnes de rappel) et deux flottants
`exactitude_foret`, `exactitude_reseau`.
""", """
`Pipeline([("reduction", StandardScaler()), ("modele", MLPClassifier(...))])` — la réduction
doit être **dans** le pipeline, sinon elle serait calculée sur l'apprentissage et le test
mélangés. Rappel par classe : `recall_score(y, pred, labels=noms, average=None)`.
""", """
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import recall_score

foret = ...
pred_foret = ...
reseau = Pipeline([...])
...
pred_reseau = ...

noms = sorted(y_app.unique())
comparatif = pd.DataFrame({"rappel foret": ..., "rappel reseau": ...}, index=noms)
exactitude_foret = ...
exactitude_reseau = ...

O.verif("4.3", comparatif.shape == (5, 2)
        and 0 <= comparatif.to_numpy().min() and comparatif.to_numpy().max() <= 1,
        "un rappel par classe pour chaque modèle, entre 0 et 1", f"\\n{comparatif.round(3)}")
print(comparatif.round(3).to_string())
print(f"exactitude : foret {exactitude_foret:.3f} · reseau {exactitude_reseau:.3f} · "
      f"plancher {plancher:.3f}")
""", """
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import recall_score

foret = RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=-1).fit(X_app, y_app)
pred_foret = foret.predict(X_test)

reseau = Pipeline([("reduction", StandardScaler()),
                   ("modele", MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=200,
                                            random_state=0))]).fit(X_app, y_app)
pred_reseau = reseau.predict(X_test)

noms = sorted(y_app.unique())
comparatif = pd.DataFrame({
    "rappel foret": recall_score(y_test, pred_foret, labels=noms, average=None),
    "rappel reseau": recall_score(y_test, pred_reseau, labels=noms, average=None),
}, index=noms)
exactitude_foret = float(np.mean(pred_foret == y_test))
exactitude_reseau = float(np.mean(pred_reseau == y_test))

O.verif("4.3", comparatif.shape == (5, 2)
        and 0 <= comparatif.to_numpy().min() and comparatif.to_numpy().max() <= 1,
        "un rappel par classe pour chaque modèle, entre 0 et 1", f"\\n{comparatif.round(3)}")
print(comparatif.round(3).to_string())
print(f"exactitude : foret {exactitude_foret:.3f} · reseau {exactitude_reseau:.3f} · "
      f"plancher {plancher:.3f}")
"""),

    md("""
### 4.4 · La profondeur se paie en données

Un réseau a un millier de paramètres, une forêt des dizaines de milliers de coupes : le compte
n'est pas ce qui départage les deux. Ce qui les départage, c'est **la façon** dont ils
utilisent les exemples. Les arbres découpent et s'arrêtent vite de progresser ; le réseau
combine en continu et continue de progresser tant qu'on lui donne de la matière.

C'est mesurable, et c'est la mesure qu'on attend de vous : réduisez l'échantillon
d'apprentissage, entraînez les deux modèles à chaque taille, tracez les deux courbes. Vous
tenez là la réponse chiffrée à la question « est-ce qu'il nous faut un réseau ? ».
"""),

    exo("4.4", "Combien de lignes faut-il ?", """
Pour 100, 400, 1 600 puis 6 300 lignes d'apprentissage tirées au sort — même graine pour les
deux modèles —, entraînez la forêt et le réseau, mesurez l'exactitude sur le même `TEST`.
""", """
un tableau `cout_donnees` : colonnes `lignes`, `foret`, `reseau` — et un écart qui se réduit
quand `lignes` augmente.
""", """
`sous = ids[ids.part == "APP"].sample(n=n, random_state=0)` dans la boucle, puis les deux
`.fit(sous[VARS_IDS], sous["classe"])`. On coupe les `ConvergenceWarning` pour cette boucle
seulement : elle réentraîne huit modèles et répéterait huit fois le même message.
""", """
import warnings
from sklearn.exceptions import ConvergenceWarning

cout_donnees = []
for n in [100, 400, 1600, 6300]:
    sous = ids[ids.part == "APP"].sample(n=n, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        ...
    cout_donnees.append(dict(lignes=n, foret=..., reseau=...))

cout_donnees = pd.DataFrame(cout_donnees)
ecart = (cout_donnees["foret"] - cout_donnees["reseau"]).to_numpy()

O.verif("4.4", len(cout_donnees) == 4 and ecart[0] > ecart[-1],
        "que l'écart forêt-réseau se réduise quand les données augmentent",
        f"\\n{cout_donnees.round(3)}")
print(cout_donnees.round(3).to_string(index=False))
print(f"écart forêt - réseau : {ecart[0]:+.3f} à {cout_donnees.lignes.iloc[0]} lignes, "
      f"{ecart[-1]:+.3f} à {cout_donnees.lignes.iloc[-1]}")
""", """
import warnings
from sklearn.exceptions import ConvergenceWarning

cout_donnees = []
for n in [100, 400, 1600, 6300]:
    sous = ids[ids.part == "APP"].sample(n=n, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        f = RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=-1)
        f.fit(sous[VARS_IDS], sous["classe"])
        r = Pipeline([("reduction", StandardScaler()),
                      ("modele", MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=300,
                                               random_state=0))])
        r.fit(sous[VARS_IDS], sous["classe"])
    cout_donnees.append(dict(lignes=n,
                             foret=float(np.mean(f.predict(X_test) == y_test)),
                             reseau=float(np.mean(r.predict(X_test) == y_test))))

cout_donnees = pd.DataFrame(cout_donnees)
ecart = (cout_donnees["foret"] - cout_donnees["reseau"]).to_numpy()

O.verif("4.4", len(cout_donnees) == 4 and ecart[0] > ecart[-1],
        "que l'écart forêt-réseau se réduise quand les données augmentent",
        f"\\n{cout_donnees.round(3)}")
print(cout_donnees.round(3).to_string(index=False))
print(f"écart forêt - réseau : {ecart[0]:+.3f} à {cout_donnees.lignes.iloc[0]} lignes, "
      f"{ecart[-1]:+.3f} à {cout_donnees.lignes.iloc[-1]}")
"""),

    code("""
fig, ax = plt.subplots(figsize=(6.4, 4))
ax.plot(cout_donnees["lignes"], cout_donnees["foret"], marker="o", color=O.COULEURS["vert"],
        lw=2, label="forêt aléatoire")
ax.plot(cout_donnees["lignes"], cout_donnees["reseau"], marker="o", color=O.COULEURS["ambre"],
        lw=2, label="réseau (32, 16)")
ax.axhline(plancher, color=O.COULEURS["encre2"], ls=":", label=f"plancher {plancher:.2f}")
ax.set_xscale("log")
ax.set_xlabel("lignes d'apprentissage")
ax.set_ylabel("exactitude sur le test")
ax.set_ylim(0.7, 1.0)
ax.set_title("Le réseau rattrape la forêt à mesure que les données arrivent")
ax.legend(fontsize=9, loc="lower right")
plt.tight_layout()
plt.show()
"""),

    questions("""
Bilan de l'exercice 4 (réponse écrite, en français)
""", [
        "Dans le neurone de 4.1, un poids vaut environ 4 et l'autre environ 0,006. Que dit "
        "chacun, en scores réduits, et lequel correspond à la variable qui sert ?",
        "Votre réseau fait 997 paramètres, la forêt 200 arbres. Pourquoi comparer ces deux "
        "nombres n'a-t-il pas de sens ?",
        "Sur ce jeu, lequel des deux modèles choisissez-vous pour une production à 500 "
        "connexions étiquetées ? et à 500 000 ? Appuyez-vous sur le tableau 4.4.",
        "Un réseau ne rend rien de lisible. Que perdez-vous concrètement, face à un analyste "
        "qui doit justifier une alerte ?",
        "Citez ce que l'entraînement du réseau vous a coûté que celui de la forêt ne coûte "
        "pas : échelle des variables, graine, convergence, temps.",
    ], "Livrable annoncé : un neurone entraîné à la main, un compte de paramètres juste, un "
       "arbitrage forêt/réseau chiffré. Insérez une cellule markdown sous ces questions.")
]
