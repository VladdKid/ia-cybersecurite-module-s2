# -*- coding: utf-8 -*-
"""Figures du module 1 (classification par forêt aléatoire) et de l'exercice 4.

Toutes les valeurs viennent du jeu simulé `data/ids.csv` (graine 2026), calculées ici :
aucun chiffre n'est posé à la main. Les mêmes nombres s'affichent dans les notebooks.

Usage :  python figs_e.py      (depuis le dossier figures/)
"""

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from style import *
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, precision_score, recall_score

DATA = "C:/Users/grine/Documents/Qoder/2026-12-04/9a9595cc/tp/data/ids.csv"
CLASSES = ["benin", "scan", "brute_force", "ddos_syn", "exfiltration"]
NOMS = {"benin": "bénin", "scan": "scan", "brute_force": "brute force",
        "ddos_syn": "DDoS SYN", "exfiltration": "exfiltration"}
COUL = {"benin": INK2, "scan": BLUE, "brute_force": SAND, "ddos_syn": AMBER,
        "exfiltration": RED}
CHIFFRES = {}

ids = pd.read_csv(DATA)
VARS = [c for c in ids.columns if c not in ("horodatage", "part", "classe")]
app, test = ids[ids.part == "APP"], ids[ids.part == "TEST"]
foret = RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=-1).fit(
    app[VARS], app["classe"])
pred = foret.predict(test[VARS])
y = test["classe"].to_numpy()
plancher = float((y == "benin").mean())
exactitude = float((pred == y).mean())
importances = pd.Series(foret.feature_importances_, index=VARS).sort_values(ascending=False)
rappel = pd.Series(recall_score(y, pred, average=None, labels=CLASSES), index=CLASSES)
precision = pd.Series(precision_score(y, pred, average=None, labels=CLASSES), index=CLASSES)
M = confusion_matrix(y, pred, labels=CLASSES)
CHIFFRES.update(dict(lignes_app=len(app), lignes_test=len(test), plancher=round(plancher, 3),
                     exactitude=round(exactitude, 3),
                     rappel={k: round(float(v), 3) for k, v in rappel.items()},
                     ntp=round(float(importances["nb_requetes_ntp"]), 4),
                     top=[(k, round(float(v), 3)) for k, v in importances.head(4).items()]))
print(CHIFFRES)

# ---------------------------------------------------------------- f05 le vote
fig, ax = newfig(9.5, 3.5)
ax.set_xlim(0, 100), ax.set_ylim(0, 42), ax.grid(False)
ax.set_xticks([]), ax.set_yticks([])
for s in ("left", "right", "top", "bottom"):
    ax.spines[s].set_visible(False)

ax.add_patch(plt.Rectangle((1, 12), 17, 18, facecolor=PANEL2, edgecolor=EDGE, lw=1.4))
ax.text(9.5, 25.5, "un jeu étiqueté", ha="center", fontsize=11.5, color=INK, weight="bold")
ax.text(9.5, 21.6, "12 000 connexions", ha="center", fontsize=10.5, color=INK2)
ax.text(9.5, 18.4, "5 classes\n75 % de « bénin »", ha="center", fontsize=10.5, color=INK2)
ax.text(9.5, 14.0, "x  →  y", ha="center", fontsize=12, color=AMBER, weight="bold")

for i, part in enumerate([("70 % des lignes", "réavec remise"),
                          ("70 % des lignes", "réavec remise"),
                          ("70 % des lignes", "réavec remise")]):
    yy = 33 - i * 11.5
    ax.annotate("", xy=(31, yy - 1.5), xytext=(19, 21),
                arrowprops=dict(arrowstyle="->", color=EDGE, lw=1.5))
    ax.add_patch(plt.Circle((33.5, yy - 1.5), 3.1, facecolor=PANEL, edgecolor=EDGE, lw=1.3))
    ax.text(33.5, yy - 1.5, f"B{i + 1}", ha="center", va="center", fontsize=10.5,
            color=INK2, weight="bold")
    ax.text(39.5, yy - 1.5, "échantillon tiré avec remise", va="center", fontsize=10, color=INK2)
    # un arbre : racine + deux feuilles
    ax.plot([49, 45], [yy + 2.6, yy - 0.4], color=GREEN, lw=1.6)
    ax.plot([49, 53], [yy + 2.6, yy - 0.4], color=GREEN, lw=1.6)
    ax.plot([45, 42.5], [yy - 0.4, yy - 2.6], color=GREEN, lw=1.2, alpha=.7)
    ax.plot([45, 47], [yy - 0.4, yy - 2.6], color=GREEN, lw=1.2, alpha=.7)
    ax.plot([53, 51], [yy - 0.4, yy - 2.6], color=GREEN, lw=1.2, alpha=.7)
    ax.plot([53, 55.5], [yy - 0.4, yy - 2.6], color=GREEN, lw=1.2, alpha=.7)
    for x0 in (42.5, 47, 51, 55.5):
        ax.plot([x0], [yy - 2.9], marker="o", ms=3.4, color=GREEN, alpha=.85)
    ax.annotate("", xy=(62, yy - 1.5), xytext=(57.5, yy - 1.5),
                arrowprops=dict(arrowstyle="->", color=EDGE, lw=1.5))
    ax.text(59.9, yy + 1.1, f"h{i + 1}", fontsize=10.5, color=GREEN, weight="bold")

ax.add_patch(plt.Rectangle((63, 8), 15, 26, facecolor=PANEL2, edgecolor=EDGE, lw=1.4))
ax.text(70.5, 31.2, "chaque arbre", ha="center", fontsize=11, color=INK, weight="bold")
ax.text(70.5, 27.9, "a sa propre", ha="center", fontsize=11, color=INK, weight="bold")
ax.text(70.5, 24.6, "frontière", ha="center", fontsize=11, color=INK, weight="bold")
for i, (cls, voix) in enumerate([("ddos_syn", "8"), ("ddos_syn", "7"), ("scan", "3"),
                                 ("ddos_syn", "9"), ("ddos_syn", "6")]):
    ax.text(65.2, 20.5 - i * 2.5, f"h{i + 1} →", fontsize=10, color=INK2)
    ax.text(71.5, 20.5 - i * 2.5, NOMS[cls], fontsize=10, color=COUL[cls], weight="bold")
ax.annotate("", xy=(83, 21), xytext=(78.5, 21),
            arrowprops=dict(arrowstyle="->", color=AMBER, lw=2.0))
ax.text(80.8, 23.4, "mode", ha="center", fontsize=10.5, color=AMBER, weight="bold")
ax.add_patch(plt.Rectangle((84, 14), 15, 14, facecolor=PANEL, edgecolor=AMBER, lw=1.8))
ax.text(91.5, 24.2, "ŷ = ddos_syn", ha="center", fontsize=12, color=INK, weight="bold")
ax.text(91.5, 20.4, "4 voix sur 5", ha="center", fontsize=10.5, color=AMBER)
ax.text(91.5, 17.0, "un arbre seul aurait pu\nse tromper : le vote non", ha="center",
        fontsize=9.5, color=INK2)
ax.text(50, 3.2, "Forêt aléatoire : T arbres entraînés chacun sur un échantillon différent "
        "répondent, la classe majoritaire gagne.", ha="center", fontsize=11, color=INK2)
save(fig, "f05_foret_vote.png")

# ------------------------------------------------------- f06 déséquilibre + rappel
fig, axs = newfig(9.5, 3.4, cols=2)
a0 = axs[0]
effectifs = ids["classe"].value_counts().reindex(CLASSES)[::-1]
a0.barh([NOMS[c] for c in CLASSES], effectifs.values,
        color=[COUL[c] for c in CLASSES], alpha=.9)
for i, (c, v) in enumerate(zip(list(CLASSES)[::-1], effectifs.values)):
    a0.text(v + 130, i, f"{v} · {v / len(ids):.0%}", va="center", fontsize=10.5, color=INK2)
a0.set_xlim(0, 11500)
clean(a0, "nombre de connexions", "", "Le jeu est déséquilibré par construction")
a0.axvline(effectifs.max(), color=RED, lw=1.2, ls=":")
a0.annotate("répondre « bénin » à tout\nfait déjà 75 % d'exactitude",
            xy=(9000, 4.35), xytext=(4200, 3.45), fontsize=10.5, color=RED,
            arrowprops=dict(arrowstyle="->", color=RED, lw=1.3))

a1 = axs[1]
pos = np.arange(len(CLASSES))
a1.bar(pos - 0.19, rappel.values, 0.38, color=GREEN, label="rappel (vu / réellement attaqué)")
a1.bar(pos + 0.19, precision.values, 0.38, color=BLUE, label="précision (vu / annoncé)")
for i in pos:
    a1.text(i - 0.19, rappel.values[i] + 0.02, f"{rappel.values[i]:.2f}", ha="center",
            fontsize=10, color=GREEN)
    a1.text(i + 0.19, precision.values[i] + 0.02, f"{precision.values[i]:.2f}", ha="center",
            fontsize=10, color=BLUE)
a1.axhline(exactitude, color=INK2, lw=1.2, ls="--")
a1.text(4.45, exactitude - 0.05, f"exactitude globale {exactitude:.3f}", fontsize=9.8,
        color=INK2, ha="right")
a1.set_xticks(pos, [NOMS[c] for c in CLASSES], fontsize=10)
a1.set_ylim(0, 1.14)
clean(a1, "", "taux", "Une moyenne unique cache la classe rare", legend=True)
save(fig, "f06_desequilibre_rappel.png")

# ---------------------------------------------------------------- f07 matrice
fig, ax = newfig(5.9, 4.1)
proportions = M / M.sum(axis=1, keepdims=True)
im = ax.imshow(proportions, cmap=LinearSegmentedColormap.from_list(
    "v", [PANEL, PANEL2, GREEN]), vmin=0, vmax=1)
for i in range(len(CLASSES)):
    for j in range(len(CLASSES)):
        ax.text(j, i, f"{M[i, j]}\n{proportions[i, j]:.1%}", ha="center", va="center",
                fontsize=9.6, color=INK if proportions[i, j] > 0.5 else INK2,
                weight="bold" if i == j else "normal")
ax.set_xticks(range(len(CLASSES)), [NOMS[c] for c in CLASSES], fontsize=10, rotation=28,
              ha="right")
ax.set_yticks(range(len(CLASSES)), [NOMS[c] for c in CLASSES], fontsize=10)
ax.grid(False)
clean(ax, "classe prédite", "classe réelle",
      f"Forêt aléatoire, {len(test)} flux de test — exactitude {exactitude:.3f}")
rare = M[CLASSES.index("exfiltration")]
fig.text(0.5, 0.012, f"La diagonale est la bonne réponse. Dernière ligne, la classe rare : "
         f"{int(rare[CLASSES.index('exfiltration')])} flux vus sur {int(rare.sum())}, "
         f"{int(rare.sum() - rare[CLASSES.index('exfiltration')])} laissés passer.",
         ha="center", fontsize=10.5, color=INK2)
save(fig, "f07_matrice_ids.png")

# ------------------------------------------------------------ f08 coût en données
# Reproduction exacte de l'exercice 4.4 du TP : mêmes sous-échantillons, mêmes modèles,
# pour que le diaporama et le notebook affichent les mêmes nombres.
fig, ax = newfig(6.4, 3.5)
effectifs = [100, 400, 1600, 6300]
foret_c, mlp_c = [], []
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import warnings
from sklearn.exceptions import ConvergenceWarning

for n in effectifs:
    sous = ids[ids.part == "APP"].sample(n=n, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        f = RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=-1)
        f.fit(sous[VARS], sous["classe"])
        r = Pipeline([("reduction", StandardScaler()),
                      ("modele", MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=300,
                                               random_state=0))])
        r.fit(sous[VARS], sous["classe"])
    foret_c.append(float(np.mean(f.predict(test[VARS]) == y)))
    mlp_c.append(float(np.mean(r.predict(test[VARS]) == y)))
ax.plot(effectifs, foret_c, marker="o", lw=2.4, color=GREEN, label="forêt aléatoire")
ax.plot(effectifs, mlp_c, marker="s", lw=2.4, color=AMBER, label="réseau (11 → 32 → 16 → 5)")
ax.axhline(plancher, color=RED, lw=1.3, ls=":")
ax.text(6300, plancher + 0.006, "plancher 0,750", fontsize=9.8, color=RED, ha="right")
for ys in (foret_c, mlp_c):
    for x0, y0 in zip(effectifs, ys):
        ax.text(x0, y0 + 0.006, f"{y0:.3f}", ha="center", fontsize=9.5, color=INK2)
ax.set_xscale("log")
ax.set_xticks(effectifs, [f"{e}" for e in effectifs], fontsize=10)
ax.set_ylim(0.72, 1.0)
clean(ax, "lignes d'apprentissage (échelle log)", "exactitude sur le test",
      "La profondeur se paie en données", legend=True)
fig.text(0.5, 0.012, f"Calculé sur data/ids.csv, même test pour les deux modèles : l'écart "
         f"forêt − réseau passe de {foret_c[0] - mlp_c[0]:+.3f} à 100 lignes à "
         f"{foret_c[-1] - mlp_c[-1]:+.3f} à {effectifs[-1]}.",
         ha="center", fontsize=10.5, color=INK2)
CHIFFRES["cout_donnees"] = dict(foret=[round(v, 3) for v in foret_c],
                                mlp=[round(v, 3) for v in mlp_c], effectifs=effectifs)
print(CHIFFRES["cout_donnees"])
save(fig, "f08_cout_donnees.png")

with open("chiffres_forrest.json", "w", encoding="utf-8") as fh:
    import json
    json.dump(CHIFFRES, fh, ensure_ascii=False, indent=1)
print("écrit chiffres_forrest.json")
