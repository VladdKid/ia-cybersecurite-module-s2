# -*- coding: utf-8 -*-
"""Fabrique les quatre notebooks d'exercices du TP, à partir de `_fabricant/x*.py`.

Usage :  python _construire_tp.py

Chaque exercice existe en deux versions, **une pour les étudiants (à trous) et une
corrigée**, et un seul fichier fait office de version locale et de version Colab : la
cellule de démarrage détecte où elle tourne. Attention : cette écriture repart de zéro et
**perd les sorties exécutées** des corrigés. Pour ne changer que le texte d'un notebook déjà
exécuté, utilisez `_reporter_texte.py`.
"""

import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent
sys.path.insert(0, str(RACINE / "_fabricant"))

from _spec import assembler, code, code_etudiant, ecrire, md  # noqa: E402
import x1_classification, x2_regression, x3_clustering, x4_reseau  # noqa: E402

DEPOT = "https://github.com/VladdKid/ia-cybersecurite-module-s2"
BRUTE = f"{DEPOT}/tree/main/tp"

REGLES = """
**Comment travailler**

1. La cellule de démarrage ci-dessous détecte toute seule où elle tourne : sur votre poste
   elle prend les fichiers du dossier ; sur Colab elle récupère `outils.py` et
   `generer_donnees.py` depuis le dépôt et **simule les données sur place**. Aucun jeu réel
   n'est téléchargé, tout reste calculé localement.
2. Exécutez **cellule par cellule, dans l'ordre** : chaque exercice réutilise les variables
   de la précédente. Un bloc `### Exercice n · ...` contient du code à trous : remplacez les
   `...`. `À COMPLÉTER` = il reste des `...` ; `[OK] exercice n` = c'est juste ;
   `VARIABLE MANQUANTE` = rejouez la cellule d'avant.
3. Les indices sont dans l'énoncé. Ouvrez-les après une tentative, pas avant.
4. Une section **Questions** attend une réponse écrite : insérez une cellule markdown sous la
   question et répondez en français. C'est là que se joue la note — une métrique sans
   protocole, un modèle présenté sans sa limite, ça ne passe pas.

**Ce que vous rendez**

Le notebook exécuté de bout en bout, sans cellule vide, **avec ses sorties et ses figures**
(rendez le fichier `.ipynb`, pas un script exporté), plus vos réponses écrites. Sur votre
poste : `jupyter lab <nom>.ipynb`. Sur Colab : `Fichier › Enregistrer une copie dans Drive`
avant de fermer l'onglet, sinon vos réponses sont perdues.
"""

AVERTISSEMENT_ETUDIANT = REGLES
AVERTISSEMENT_CORRIGE = (
    "> **Version complétée — réservée à l'enseignant.** Même notebook, exercices remplis. "
    "Les chiffres affichés sont réels : ils sortent du jeu simulé fourni (graine `SEED = "
    "2026`) et changeront si vous régénérez les données avec une autre graine.\n"
    + REGLES
)

# --- cellules de démarrage : local et Colab, un seul fichier ------------------
PROLOGUE = [
    md("""
## Démarrer

**Budget de la séance.** Quatre exercices, **5 h 30 de travail** au total, à faire dans
l'ordre : chacun entraîne un modèle et se termine par ses livrables. Le barème est le même
partout — la question, l'équation, la métrique, la limite.

| exercice | modèle | jeu de données | durée visée |
| --- | --- | --- | --- |
| 1 · classification | forêt aléatoire | `ids.csv` | 70 min |
| 2 · régression | droite + pipeline | `debit.csv` | 60 min |
| 3 · clustering | k-means | `flux_iot.csv` | 70 min |
| 4 · réseau | un neurone, puis MLP | `ids.csv` | 80 min |

Ouvrez le dépôt {dépôt} : les notebooks sont dans `tp/`, sous le nom
`exercice_n_....ipynb`. Les fichiers préfixés `_` et le dossier `_fabricant/` sont réservés à
l'enseignant.
""".format(dépôt=BRUTE)),

    code("""
from pathlib import Path
import os
import sys
import urllib.request

DEPOT_BRUT = "https://raw.githubusercontent.com/VladdKid/ia-cybersecurite-module-s2/main/tp"
if Path("outils.py").exists():
    sys.path.insert(0, str(Path.cwd()))
    print("exécution locale :", Path.cwd())
else:  # runtime Colab : le disque est vide, on récupère le strict nécessaire
    travail = Path("/content/tp")
    travail.mkdir(exist_ok=True)
    for f in ["outils.py", "generer_donnees.py"]:
        urllib.request.urlretrieve(f"{DEPOT_BRUT}/{f}", travail / f)
    os.chdir(travail)
    sys.path.insert(0, str(travail))
    print("exécution Colab :", travail)
"""),
]


def demarrage(donnees):
    """Cellules communes à tous les exercices, exécutées après le repérage du dossier."""
    liste = ", ".join(f"{nom!r}" for nom in donnees)
    return [
        code("""
import os
import warnings

# Bruit de machine, sans rapport avec le TP : joblib demande à Windows le nombre de coeurs
# PHYSIQUES (via wmic, souvent absent) et imprime la pile d'appels quand la requête échoue.
# Une valeur strictement inférieure aux coeurs logiques : loky garde la nôtre, la requête
# n'a plus jamais lieu. Le filtre `warnings` seul ne suffit pas, l'affichage passe par stderr.
os.environ["LOKY_MAX_CPU_COUNT"] = str(max(1, (os.cpu_count() or 4) - 1))
warnings.filterwarnings("ignore", message=".*physical cores.*")

# L'avis de non-convergence est VOLONTAIRE : le réseau de l'exercice 4 s'arrête à 200
# itérations, et l'énoncé dit quoi en penser. On le retire des sorties, pas du problème.
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)

NECESSAIRES = [%s]          # les jeux que CET exercice charge
FICHIERS = {"flux": ["flux_iot", "verite_test"], "debit": ["debit"], "ids": ["ids"]}
manquants = [f for nom in NECESSAIRES for f in FICHIERS[nom]
             if not Path("data", f + ".csv").exists()]
if manquants:                     # le nom du jeu ne vaut pas le nom du fichier
    !{sys.executable} generer_donnees.py {" ".join(NECESSAIRES)}

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import outils as O

O.style()                      # mêmes couleurs que le diaporama
np.set_printoptions(precision=3, suppress=True)
pd.set_option("display.width", 130)
print("boîte à outils :", Path(O.__file__).name, "· dossier :", Path.cwd())
""" % liste),

        code_etudiant("""
# Appelé une seule fois : si vous laissez un « ... » dans une cellule, le message d'erreur
# devient « À COMPLÉTER » au lieu d'un TypeError illisible.
O.accroche_todo()
print("aide aux exercices à trous activée")
"""),
    ]


def rendu(exercice, suivant):
    """Bloc de clôture : livrables de l'exercice et relais vers le suivant."""
    return md(f"""
## Rendu de l'exercice {exercice}

Ce qui sera lu, exactement :

| livrable | ce qui fait la différence |
{suivant["tableaux"]}

Une règle de fond, valable pour les quatre exercices : **un modèle n'est pas un résultat.**
Ce qui se rend, c'est une question, l'équation qui y répond, la métrique qui la valide, et la
limite que vous assumez. Écrivez la vôtre avant de passer au suivant.

{suivant["suite"]}
""")


EXERCICES = [
    dict(
        nom="exercice_1_classification",
        titre="# Exercice 1 · Classification : la forêt qui vote",
        sous_titre=("**Master Cybersecurité · séance S2 · travail en binôme · 70 min · "
                    "forêt aléatoire sur `data/ids.csv`**\n\n"
                    "Rappel de la séance 1, en version IDS : cinq classes de trafic, un "
                    "déséquilibre de 75 %, et l'exactitude comme seul chiffre — ce qui ne "
                    "suffit pas. Vous écrirez donc une métrique par classe, puis vous "
                    "confondrez une variable qui ne dit rien."),
        donnees=["ids"],
        corps=x1_classification.CELLULES,
        tableau=("| une matrice de confusion | vous la construisez par comptage, pas par "
                 "appel à une fonction |\n"
                 "| un rappel par classe | la classe rare est citée avec son chiffre |\n"
                 "| la colonne inutile | son importance est mesurée, puis son inutilité "
                 "prouvée |"),
        suite=("**Le suivant :** exercice 2, la régression. Même esprit, une cible qui n'est "
               "plus une classe mais un nombre — et trois sigles à définir avant de calculer."),
    ),
    dict(
        nom="exercice_2_regression",
        titre="# Exercice 2 · Régression : combien, pas lequel",
        sous_titre=("**Master Cybersecurité · séance S2 · travail en binôme · 60 min · "
                    "pipeline + moindres carrés sur `data/debit.csv`**\n\n"
                    "Une cible continue en Mb/h, six variables dont une inutile, trois "
                    "métriques à écrire à la main. Avant de calculer : ce que « perte », "
                    "« MSE », « gradient » et « descente » veulent dire — quatre mots qui "
                    "reviennent dans les quatre exercices."),
        donnees=["debit"],
        corps=x2_regression.CELLULES,
        tableau=("| MAE, RMSE, R² | calculés avec numpy, puis confrontés à sklearn |\n"
                 "| prédit contre observé, résidus | les axes et les titres sont notés |\n"
                 "| la variable inutile | son poids est lu, pas deviné |"),
        suite=("**Le suivant :** exercice 3, k-means. Ici vous aviez la réponse `y` : on va "
               "la retirer, et chercher la structure sans elle."),
    ),
    dict(
        nom="exercice_3_clustering",
        titre="# Exercice 3 · K-means : trouver des groupes sans étiquette",
        sous_titre=("**Master Cybersecurité · séance S2 · travail en binôme · 70 min · "
                    "k-means sur `data/flux_iot.csv`**\n\n"
                    "Neuf objets, 115 statistiques par flux, aucune étiquette utilisable en "
                    "apprentissage. Vous choisissez `k`, vous nommez les groupes, et à la fin "
                    "seulement vous ouvrez le fichier des vérités pour voir ce que "
                    "l'algorithme a réellement séparé."),
        donnees=["flux"],
        corps=x3_clustering.CELLULES,
        tableau=("| un `k` justifié | coude **et** silhouette, et un arbitrage écrit |\n"
                 "| trois groupes nommés | les noms viennent du tableau des moyennes |\n"
                 "| une pureté commentée | vous dites ce qu'elle ne prouve pas |"),
        suite=("**Le suivant :** exercice 4, le neurone puis le réseau. Vous écrirez enfin la "
               "descente de gradient vous-même, puis vous la confierez à scikit-learn."),
    ),
    dict(
        nom="exercice_4_reseau",
        titre="# Exercice 4 · Deep learning : un neurone, puis leur empilement",
        sous_titre=("**Master Cybersecurité · séance S2 · travail en binôme · 80 min · "
                    "un neurone écrit à la main + MLP sur `data/ids.csv`**\n\n"
                    "`a = f(w·x + b)` d'abord, une seule fois, boucle de descente comprise. "
                    "Ensuite seulement l'empilement : 11 → 32 → 16 → 5, 997 paramètres, sur la "
                    "même table que l'exercice 1 — pour que la comparaison forêt / réseau soit "
                    "honnête et chiffrée."),
        donnees=["ids"],
        corps=x4_reseau.CELLULES,
        tableau=("| un neurone entraîné à la main | perte décroissante et frontière tracées |\n"
                 "| un compte de paramètres | votre somme = celle de la bibliothèque |\n"
                 "| l'arbitrage forêt / réseau | deux courbes en fonction du nombre de lignes |"),
        suite=("**Fin du TP.** Relisez vos quatre réponses écrites ensemble : c'est elles qui "
               "forment le compte rendu, pas les sorties. Les questions ouvertes du diaporama "
               "sont les mêmes — il n'y a pas de seuil correct, pas de modèle gratuit, pas de "
               "métrique sans protocole."),
    ),
]

CIBLES = []
for exo_spec in EXERCICES:
    corps = PROLOGUE + demarrage(exo_spec["donnees"]) + exo_spec["corps"] + [
        rendu(exo_spec["nom"], dict(tableaux=exo_spec["tableau"], suite=exo_spec["suite"]))]
    CIBLES.append(dict(mode="etudiant", nom=f"{exo_spec['nom']}.ipynb",
                       titre=exo_spec["titre"], sous_titre=exo_spec["sous_titre"],
                       avertissement=AVERTISSEMENT_ETUDIANT, corps=corps))
    CIBLES.append(dict(mode="corrige", nom=f"{exo_spec['nom']}_corrige.ipynb",
                       titre=exo_spec["titre"], sous_titre=exo_spec["sous_titre"],
                       avertissement=AVERTISSEMENT_CORRIGE, corps=corps))

if __name__ == "__main__":
    for cible in CIBLES:
        nb = assembler(cible["corps"], cible["mode"], cible["titre"], cible["sous_titre"],
                       cible["avertissement"])
        ecrire(nb, RACINE / cible["nom"])
