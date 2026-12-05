# -*- coding: utf-8 -*-
"""Partie 3 — Autoencodeur : détection sans étiquette, pas à pas."""

from _spec import code, exo, md, questions

CELLULES = [
    md("""
## Partie 3 · Un réseau de neurones qui n'a rien à prédire

Un **autoencodeur** est un réseau dont la cible est sa propre entrée. On lui demande :

$$\\hat{x} = f(g(x)) \\quad\\text{aussi proche que possible de}\\quad x$$

`g` est l'**encodeur** (il compresse), `f` le **décodeur** (il reconstruit). Si la
couche du milieu est plus étroite que l'entrée, le réseau ne peut pas recopier : il doit
retenir ce qui revient toujours, c'est-à-dire **la normale**.

Détournement pour la détection : sur un trafic appris comme normal, la reconstruction
échoue. L'**erreur de reconstruction** devient le score d'anomalie. Aucun besoin
d'étiquette « attaque », aucune signature, aucun nombre de clusters à deviner — mais on
hérite de trois dettes : il faut des données normales propres, un seuil choisi par un
humain, et on ne peut pas dire *quelle* attaque a été vue.
"""),

    md("""
### Ce qu'on implémente

L'article analysé en cours — *Identifying DNS-tunneled traffic with predictive models*,
Berg & Forsberg, 2019, arXiv:1906.11246 — est **supervisé** : ses étiquettes existent, et
l'évaluation est une validation croisée. Ce qu'on reprend de lui est le geste, pas
l'algorithme : trois variables choisies à la main plutôt que cent, un jeu fabriqué en
laboratoire, deux modèles comparés sur les mêmes variables, une évaluation qui nomme ses
ratés.

Le reste vient d'une autre tradition, la détection d'anomalies sur flux IoT (Meidan et al.,
arXiv:1805.03409 — c'est aussi son format de données) : apprendre sur le **normal seul** et
régler un seuil.

| étape | dans l'article | ici |
| --- | --- | --- |
| variables | 3 par requête (longueur, entropie, taille de paquet) | 115 statistiques simulées, 9 appareils |
| données | tunnels fabriqués en laboratoire | jeu simulé, rafales d'attaque en fin de série |
| apprentissage | supervisé, étiquettes connues | non supervisé : `part == "DStrn"`, le normal seul |
| décision | une classe par requête | un score continu, `tr* = mu + sigma` sur `DSopt` |
| alerte | une prédiction par requête | vote sur `ws = 7` flux consécutifs |
| évaluation | exactitude, précision, rappel par jeu de variables | `DStest`, étiquettes cachées jusqu'à 3.4 |

Un modèle **par appareil** : la normale d'une caméra n'est pas celle d'un thermostat.
"""),

    code("""
from sklearn.neural_network import MLPRegressor

APPAREIL = "camera-1"          # changez pour votre appareil binôme
choix_strn = (strn["appareil"] == APPAREIL).to_numpy()
choix_sopt = (sopt["appareil"] == APPAREIL).to_numpy()
choix_test = (test["appareil"] == APPAREIL).to_numpy()

A, B, C = X_strn[choix_strn], X_sopt[choix_sopt], X_test[choix_test]
temps = test.loc[choix_test, "horodatage"]
lignes_test = test.index[choix_test]
print(f"{APPAREIL} : {len(A)} flux d'apprentissage, {len(B)} de réglage, {len(C)} de test")
"""),

    md("""
### 3.1 · Construire et entraîner

`MLPRegressor` est un réseau multicouche qui prédit des nombres continus — donc il peut
prédire ses propres entrées, ce qui en fait un autoencodeur sans le dire.
`hidden_layer_sizes=(58, 29, 58)` décrit l'architecture : 115 variables entrent, sont
compressées à 58, puis 29 (le **goulot**, le *codage* `z`), puis rouvertes à 58 et 115.
L'activation `logistic` est la sigmoïde vue en cours : chaque neurone calcule une
combinaison pondérée de ses entrées, l'écrase entre 0 et 1.

Un détail qui a son importance : `alpha` est le **coefficient de régularisation** (une
pénalité sur la taille des poids), et `max_iter` borne le nombre d'époques. Apprendre,
c'est descendre la pente du gradient — le geste défini en partie 1, avant les exercices :
un pas dans le sens contraire de la pente, encore et encore, jusqu'à ce que ce soit
suffisant plutôt que jusqu'à la fin du temps.

Si `ConvergenceWarning: Maximum iterations (80) reached` s'affiche, ce n'est pas une
erreur de votre part : l'optimiseur n'a pas fini de descendre. Notez-le, puis montez
`max_iter` à 150 et regardez ce que devient l'erreur moyenne sur `DStrn`. Un modèle qui
n'a pas convergé n'est pas un modèle faux, c'est un modèle dont on ne connaît pas encore
la variance.
"""),

    exo("3.1", "Entraîner sur le seul trafic normal", """
Créez l'autoencodeur, entraînez-le sur `A` en utilisant `A` comme cible, puis calculez
l'erreur de reconstruction moyenne par flux sur les trois parts.
""", """
`err_strn`, `err_sopt`, `err_test` : trois tableaux d'une dimension, une valeur par
flux, toutes positives.
""", """
`MLPRegressor(hidden_layer_sizes=(58, 29, 58), activation="logistic", solver="adam",
alpha=1e-3, max_iter=80, batch_size=128, random_state=0)` puis `.fit(A, A)`.
`ae.predict(B)` renvoie la reconstruction de `B` ; `O.mse_par_flux(B, recon)` fait la
moyenne **sur les colonnes**, ce qui laisse une erreur par flux.
""", """
ae = ...
...

err_strn = ...
err_sopt = ...
err_test = ...

n_param = sum(w.size for w in ae.coefs_) + sum(b.size for b in ae.intercepts_)
O.verif("3.1", len(err_test) == len(C) and (err_strn >= 0).all(),
        "une erreur par flux, positive", f"{len(err_test)} erreurs, min {err_strn.min()}")
print(f"{n_param} paramètres appris · erreur moyenne sur DStrn : {err_strn.mean():.3f}")
""", """
ae = MLPRegressor(hidden_layer_sizes=(58, 29, 58), activation="logistic", solver="adam",
                  alpha=1e-3, max_iter=80, batch_size=128, random_state=0).fit(A, A)

err_strn = O.mse_par_flux(A, ae.predict(A))
err_sopt = O.mse_par_flux(B, ae.predict(B))
err_test = O.mse_par_flux(C, ae.predict(C))

n_param = sum(w.size for w in ae.coefs_) + sum(b.size for b in ae.intercepts_)
O.verif("3.1", len(err_test) == len(C) and (err_strn >= 0).all(),
        "une erreur par flux, positive", f"{len(err_test)} erreurs, min {err_strn.min()}")
print(f"{n_param} paramètres appris · erreur moyenne sur DStrn : {err_strn.mean():.3f}")
"""),

    code("""
fig, ax = plt.subplots(figsize=(9, 3.6))
ax.hist(err_strn, bins=60, color=O.COULEURS["vert"], alpha=.85, label="DStrn (apprit)")
ax.hist(err_sopt, bins=60, color=O.COULEURS["bleu"], alpha=.7, label="DSopt (réglage)")
ax.set_xscale("log")
ax.set_xlabel("erreur de reconstruction par flux (échelle log)")
ax.set_ylabel("nombre de flux")
ax.set_title("La normale a une erreur, pas une forme : c'est une queue de distribution")
ax.legend()
plt.show()
"""),

    exo("3.2", "Fixer le seuil", """
Posez `tr* = mu + sigma` des erreurs de la part de réglage, la formule usuelle des
autoencodeurs. Puis comptez, sur `DSopt` seule, combien de flux normaux passent déjà
au-dessus.
""", """
un flottant `tr_star` et un pourcentage de fausses alertes sur le trafic normal.
""", """
`err_opt.mean() + err_opt.std()` — l'écart-type est celui de l'échantillon, `np.std`
par défaut. Le pourcentage : `np.mean(err_sopt > tr_star)`.
""", """
tr_star = ...
fpr_opt = ...

O.verif("3.2", tr_star > err_strn.mean() and 0 <= fpr_opt <= 0.2,
        "un seuil au-dessus de la moyenne et une fausse alerte mesurée, pas devinée",
        f"tr*={tr_star:.2f}, fpr={fpr_opt:.2%}")
print(f"tr* = {tr_star:.3f} · déjà {fpr_opt:.2%} des flux normaux de DSopt alertent")
""", """
tr_star = float(err_sopt.mean() + err_sopt.std())
fpr_opt = float(np.mean(err_sopt > tr_star))

O.verif("3.2", tr_star > err_strn.mean() and 0 <= fpr_opt <= 0.2,
        "un seuil au-dessus de la moyenne et une fausse alerte mesurée, pas devinée",
        f"tr*={tr_star:.2f}, fpr={fpr_opt:.2%}")
print(f"tr* = {tr_star:.3f} · déjà {fpr_opt:.2%} des flux normaux de DSopt alertent")
"""),

    md("""
### 3.3 · Le vote, ou payer en délai ce qu'on gagne en calme

Un flux isolé au-dessus du seuil peut être un redémarrage. Le réflexe d'exploitation est
donc d'exiger `ws` flux consécutifs au-dessus du seuil pour une seule alerte. Ce filtre a
un prix mécanique : **il retarde la détection d'environ `ws - 1` flux.** Sur une DDoS à
5 000 flux/seconde c'est négligeable ; sur un beaconing lent, c'est une heure.
"""),

    exo("3.3", "Voter, puis mesurer le taux de fausses alertes", """
Appliquez le seuil aux flux de test, puis exigez 7 flux consécutifs. Calculez le FPR :
la part de flux **normaux** de la part de test qui se retrouvent en alerte.
""", """
`alertes_brutes`, `alertes_vote` (booléens) et `fpr` en pourcentage.
""", """
`O.alerte_par_vote(err_test, tr_star, 7)` renvoie True sur la ligne qui **clôture** une
fenêtre de 7 dépassements. À ce stade vous n'avez pas les étiquettes : comptez des
alertes, pas des succès. Le FPR viendra en 3.4, quand vous saurez ce qui était normal.
""", """
alertes_brutes = ...
alertes_vote = ...
nb_alertes = ...

O.verif("3.3", np.sum(alertes_vote) <= np.sum(alertes_brutes),
        "que le vote n'augmente jamais le nombre d'alertes",
        f"{np.sum(alertes_brutes)} brutes, {np.sum(alertes_vote)} après vote")
print(f"flux au-dessus du seuil : {np.sum(alertes_brutes)} sur {len(C)}")
print(f"alertes après vote ws=7 : {np.sum(alertes_vote)}")
""", """
alertes_brutes = err_test > tr_star
alertes_vote = O.alerte_par_vote(err_test, tr_star, 7)
nb_alertes = int(np.sum(alertes_vote))

O.verif("3.3", np.sum(alertes_vote) <= np.sum(alertes_brutes),
        "que le vote n'augmente jamais le nombre d'alertes",
        f"{np.sum(alertes_brutes)} brutes, {np.sum(alertes_vote)} après vote")
print(f"flux au-dessus du seuil : {np.sum(alertes_brutes)} sur {len(C)}")
print(f"alertes après vote ws=7 : {np.sum(alertes_vote)}")
"""),

    md("""
### 3.4 · Maintenant vous pouvez ouvrir les étiquettes

Jusqu'ici, le modèle n'avait rien à comparer : c'était le principe. `data/verite_test.csv`
contient les labels de la part de test **uniquement** — la part d'apprentissage n'a jamais
vu le mot « attaque ». Un article en supervisé n'aurait pas cette contrainte ; ici, elle
vient du détecteur d'anomalies.
"""),

    code("""
vrais = O.charger_verites()
lab = vrais.set_index("ligne").loc[lignes_test, "label"].to_numpy()
print(pd.Series(lab).value_counts().to_string())
"""),

    exo("3.4", "Reconnaissance par attaque et délai", """
Pour chaque attaque présente dans `DStest` de votre appareil : quel pourcentage de ses
flux dépasse `tr*` ? quel pourcentage est retenu après le vote ? à quel délai — en
millisecondes — la première alerte du vote tombe-t-elle après le premier flux attaqué ?
""", """
un tableau par attaque, avec les trois colonnes, et un FPR global.
""", """
`O.mesurer(alertes_vote, lab, temps)` rend `(tableau, fpr)` déjà formaté : cette
fonction ne vous apprend rien, utilisez-la. Refaites l'appel avec `alertes_brutes` pour
voir ce que le vote coûte en reconnaissance et en délai.
""", """
bord_vote, fpr_vote = ...
bord_brut, fpr_brut = ...

O.verif("3.4", set(bord_vote["attaque"]) == set(np.unique(lab)) - {"benin"}
        and 0 <= fpr_vote <= 5,
        "une ligne par attaque et un FPR en pourcentage",
        f"{bord_vote.to_dict('records')}, fpr={fpr_vote}")
print("après vote :"); print(bord_vote.to_string(index=False))
print(f"FPR (flux normaux signalés) : {fpr_vote:.3f} %  seuil brut : {fpr_brut:.3f} %")
""", """
bord_vote, fpr_vote = O.mesurer(alertes_vote, lab, temps)
bord_brut, fpr_brut = O.mesurer(alertes_brutes, lab, temps)

O.verif("3.4", set(bord_vote["attaque"]) == set(np.unique(lab)) - {"benin"}
        and 0 <= fpr_vote <= 5,
        "une ligne par attaque et un FPR en pourcentage",
        f"{bord_vote.to_dict('records')}, fpr={fpr_vote}")
print("après vote :"); print(bord_vote.to_string(index=False))
print(f"FPR (flux normaux signalés) : {fpr_vote:.3f} %  seuil brut : {fpr_brut:.3f} %")
"""),

    md("""
### 3.5 · Le même score, deux méthodes

La littérature des flux IoT confronte l'autoencodeur à One-Class SVM, Isolation Forest et
LOF sur ces mêmes variables. Reproduisez le protocole avec un seul concurrent : entraîner
**seulement** sur la normale, scorer le test, régler le seuil au 99ᵉ percentile de `DSopt`.
Vous verrez que l'écart entre les méthodes se joue surtout sur l'attaque la plus discrète.
"""),

    exo("3.5", "Isolation Forest en concurrent", """
Ajustez `IsolationForest(n_estimators=200, random_state=0)` sur `A`, notez le score
`-score_samples` sur `B` et `C`, prenez le 99ᵉ percentile de `B` comme seuil, puis
mesurez FPR et reconnaissance sur les flux attaqués.
""", """
une ligne de plus dans un tableau comparatif : `methode`, `fpr_pct`, `reconnaissance_pct`.
""", """
Attention au signe : `score_samples` renvoie une densité estimée : plus elle est
basse, plus le flux est rare. On travaille donc avec `-iso.score_samples(...)`, pour
que « grand » veule dire « suspect » comme avec l'autoencodeur.
`np.quantile(score_opt, 0.99)` est le seuil équivalent à 1 % de fausses alertes.
""", """
from sklearn.ensemble import IsolationForest

iso = ...
score_opt = ...
score_test = ...
seuil_iso = ...

fpr_iso = 100 * float(np.mean(score_test[lab == "benin"] > seuil_iso))
tpr_iso = 100 * float(np.mean(score_test[lab != "benin"] > seuil_iso))
comparatif = pd.DataFrame([
    dict(methode="autoencodeur (vote ws=7)", fpr_pct=fpr_vote,
         reconnaissance_pct=round(float(bord_vote["detection_pct"].mean()), 1)),
    dict(methode="isolation_forest", fpr_pct=round(fpr_iso, 3),
         reconnaissance_pct=round(tpr_iso, 1)),
])
O.verif("3.5", 0 <= fpr_iso <= 5 and 0 <= tpr_iso <= 100,
        "deux pourcentages dans leur intervalle", f"fpr={fpr_iso}, tpr={tpr_iso}")
print(comparatif.to_string(index=False))
""", """
from sklearn.ensemble import IsolationForest

iso = IsolationForest(n_estimators=200, random_state=0).fit(A)
score_opt = -iso.score_samples(B)
score_test = -iso.score_samples(C)
seuil_iso = float(np.quantile(score_opt, 0.99))

fpr_iso = 100 * float(np.mean(score_test[lab == "benin"] > seuil_iso))
tpr_iso = 100 * float(np.mean(score_test[lab != "benin"] > seuil_iso))
comparatif = pd.DataFrame([
    dict(methode="autoencodeur (vote ws=7)", fpr_pct=fpr_vote,
         reconnaissance_pct=round(float(bord_vote["detection_pct"].mean()), 1)),
    dict(methode="isolation_forest", fpr_pct=round(fpr_iso, 3),
         reconnaissance_pct=round(tpr_iso, 1)),
])
O.verif("3.5", 0 <= fpr_iso <= 5 and 0 <= tpr_iso <= 100,
        "deux pourcentages dans leur intervalle", f"fpr={fpr_iso}, tpr={tpr_iso}")
print(comparatif.to_string(index=False))
"""),

    code("""
seuils, fpr_c, tpr_c = O.balayage_seuils(err_test[lab == "benin"], err_test[lab != "benin"])
fig, ax = plt.subplots(figsize=(6.2, 4))
ax.plot(seuils, fpr_c, color=O.COULEURS["rouge"], lw=2, label="fausses alertes (FPR)")
ax.plot(seuils, tpr_c, color=O.COULEURS["vert"], lw=2, label="attaques vues (TPR)")
ax.axvline(tr_star, color=O.COULEURS["ambre"], ls="--", lw=1.6, label=f"tr* retenu = {tr_star:.2f}")
ax.set_xscale("log")
ax.set_xlabel("seuil sur l'erreur de reconstruction")
ax.set_ylabel("pourcentage de flux")
ax.set_title("Il n'y a pas de bon seuil, il y a un coût accepté")
ax.legend()
plt.show()
"""),

    questions("""
Bilan de partie 3 — la limite assumée (à écrire)
""", [
        "Quelle attaque votre appareil détecte-t-il **le moins bien**, et que dit la "
        "moyenne de ses variables sur ce qui la rend invisible ?",
        "Le FPR que vous mesurez est une conséquence du seuil. Si l'exploitant exige "
        "deux fois moins de faux positifs, qu'est-ce que vous lui donnez en échange ?",
        "L'autoencodeur ne nomme pas l'attaque. Que fait-on de l'alerte, concrètement, "
        "entre le score et le ticket ?",
        "Un modèle par appareil coûte combien de modèles à entraîner, à mettre à jour, "
        "à surveiller, quand le parc passe de 9 à 40 000 objets ?",
        "Quelle est votre limite assumée : ce que ce détecteur ne verra pas, écrit "
        "noir sur blanc pour celui qui le déploie ?",
    ], "Livrable annoncé sur la diapositive : un FPR, un délai, une limite assumée.")
]
