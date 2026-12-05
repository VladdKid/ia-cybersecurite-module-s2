# -*- coding: utf-8 -*-
"""Fabrique les trois notebooks du TP à partir des fichiers de _fabricant/.

Usage :  python _construire_tp.py
Modifiez une consigne dans _fabricant/p*.py, relancez, les trois notebooks changent.
Attention : cette écriture repart de zéro et **perd les sorties exécutées** du corrigé.
Pour ne changer que le texte d'un notebook déjà exécuté, utilisez `_reporter_texte.py`.
"""

import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent
sys.path.insert(0, str(RACINE / "_fabricant"))

from _spec import assembler, code, ecrire, md  # noqa: E402
import p0_preparer, p1_regression, p2_clustering, p3_autoencodeur  # noqa: E402

TITRE = "# TP · Introduction de l'IA en cybersécurité"
SOUS_TITRE = ("**Master Cybersecurité · séance S2 · travail en binôme · 2 h 30**\n\n"
              "Régression, clustering non supervisé, puis un autoencodeur qui signale une "
              "attaque qu'il n'a jamais vue. Le notebook suit le diaporama : pour chaque "
              "modèle, la même chaîne — la question, l'équation, la métrique, la limite.")

REGLES = """
**Comment travailler**

1. Une fois pour tout le monde : `python generer_donnees.py` produit `data/`. Aucun accès
   réseau, toutes les données restent sur le poste.
2. Ouvrez ce notebook dans Jupyter (`jupyter lab`) ou VS Code, et exécutez **cellule par
   cellule**, dans l'ordre : chaque partie réutilise les variables de la précédente.
3. Un bloc `### Exercice n · ...` contient du code à compléter : remplacez les `...`.
   Un message `À COMPLÉTER` veut dire qu'il reste des `...` dans la cellule ; quand la
   cellule fonctionne, une ligne `[OK] exercice n` confirme que c'est juste. Les indices
   sont dans l'énoncé — ouvrez-les après une tentative, pas avant.
4. Après chaque partie, une **Questions** attend une réponse écrite dans une cellule
   markdown que vous insérez vous-même, en français.

**Ce que vous rendez**

Un notebook, un par binôme, exécuté de bout en bout sans erreur et sans cellule vide :
les quatre livrables (un k justifié et trois groupes nommés ; MAE, RMSE, R² et le
graphique prédit-observé ; un FPR, un délai, une limite assumée) plus les réponses
écrites. Les sorties des cellules comptent : exportez en `.ipynb`, pas en script.

**Aucune étiquette « attaque » ne vous est fournie avant la partie 3.** Ce n'est pas un
oubli : c'est le sujet.
"""

AVERTISSEMENT_ETUDIANT = REGLES
AVERTISSEMENT_CORRIGE = (
    "> **Version complétée — réservée à l'enseignant.** Ce notebook est le même que "
    "`TP_Introduction_IA_Cybersecurite.ipynb`, exercices remplis. Il sert de correction "
    "et de vérification : les chiffres affichés ici sont réels, produits par le jeu "
    "simulé fourni, et ils changeront si vous régénérez les données avec une autre graine.\n"
    + REGLES
)
AVERTISSEMENT_COLAB = (
    "> **Version Google Colab.** Même TP, mêmes exercices, même barème : seul le bloc "
    "« Préparer Colab », en tête de notebook, remplace l'installation locale. Le runtime "
    "est éphémère — enregistrez une copie sur votre Drive avant de fermer l'onglet, et "
    "notez que les données y sont **regénérées**, jamais téléchargées d'un jeu publié.\n"
    + REGLES
)

PROLOGUE_COLAB = [
    md("""
## Préparer Colab (une fois, ~30 s)

Ce notebook est la version **Google Colab** du TP : les parties 0 à 3 sont identiques à
`TP_Introduction_IA_Cybersecurite.ipynb`, seul ce bloc change.

Le disque du runtime est **éphémère** : à la fin de la session, les données et l'historique
disparaissent. Le notebook, lui, est dans votre Drive — `Fichier › Enregistrer une copie
dans Drive` avant de fermer, sinon votre réponse écrite est perdue.

La cellule suivante récupère `outils.py` et `generer_donnees.py` depuis le dépôt du cours,
puis **simule les données sur place** : `flux_iot.csv` est recalculé ici, avec la même
graine que le jeu distribué en séance. Si elle échoue (accès réseau refusé), le TP se fait
en local, comme indiqué dans `README.md`.
"""),

    code("""
import os
import sys
import urllib.request

DEPOT = "https://raw.githubusercontent.com/VladdKid/ia-cybersecurite-module-s2/main/tp"
TP = "/content/tp"
os.makedirs(TP, exist_ok=True)
for fichier in ["outils.py", "generer_donnees.py"]:
    urllib.request.urlretrieve(f"{DEPOT}/{fichier}", os.path.join(TP, fichier))
sys.path.insert(0, TP)
os.chdir(TP)
print("dossier de travail :", TP)
"""),

    code("""
!{sys.executable} generer_donnees.py

import outils as O
df_vérif, VARS_vérif = O.charger_flux()
print(f"données prêtes : {len(df_vérif)} flux · {len(VARS_vérif)} variables · "
      f"{df_vérif.appareil.nunique()} appareils")
del df_vérif, VARS_vérif
"""),

    md("""
Le décor est en place. À partir de la partie 0, exécutez les cellules **dans l'ordre** :
chacune réutilise les variables de la précédente, exactement comme sur votre poste.
"""),
]

FIN = [
    md("""
## Rendu · ce qui sera lu

| partie | livrable attendu | ce qui fait la différence |
| --- | --- | --- |
| 0 | un nuage de points et une phrase | vous dites ce que la projection **cache** |
| 1 | MAE, RMSE, R² + prédit contre observé | vous nommez la variable inutile et son poids |
| 2 | un k justifié, trois groupes nommés | les noms viennent du tableau des moyennes |
| 3 | un FPR, un délai, une limite assumée | la limite est écrite, pas implicite |

Trois règles de fond, valables pour tout le TP :

- **Une métrique sans protocole ne vaut rien.** Dites sur quelle part elle est calculée,
  avec quel sous-échantillon, quelle graine.
- **Un seuil n'est pas un résultat.** C'est une décision d'exploitation : elle appartient
  à l'exploitant, votre travail est de lui montrer le coût des deux côtés.
- **Un modèle ne nomme pas.** Il signale. Ce qui ressemble à du beaconing reste une
  hypothèse tant qu'un humain n'a pas regardé les paquets.

## Pour aller plus loin

- Rejouez la partie 3 sur un autre appareil et comparez les deux FPR : la normale est
  locale, le modèle aussi.
- Remplacez `mu + sigma` par un percentile, et tracez le couple (FPR, reconnaissance) :
  vous mesurez ce que l'article laisse de côté, le coût en exploitation.
- Cherchez ce qui rend `mirai-scan` invisible, du point de vue des variables. C'est la
  vraie question de sécurité du TP, et elle n'a pas de réponse dans le notebook.
"""),
]

CORPS = (p0_preparer.CELLULES + p1_regression.CELLULES
         + p2_clustering.CELLULES + p3_autoencodeur.CELLULES + FIN)

CIBLES = [
    dict(mode="etudiant", nom="TP_Introduction_IA_Cybersecurite.ipynb",
         avertissement=AVERTISSEMENT_ETUDIANT, corps=CORPS),
    dict(mode="corrige", nom="TP_Introduction_IA_Cybersecurite_corrige.ipynb",
         avertissement=AVERTISSEMENT_CORRIGE, corps=CORPS),
    dict(mode="etudiant", nom="TP_Introduction_IA_Cybersecurite_colab.ipynb",
         avertissement=AVERTISSEMENT_COLAB, corps=PROLOGUE_COLAB + CORPS),
]

if __name__ == "__main__":
    for cible in CIBLES:
        nb = assembler(cible["corps"], cible["mode"], TITRE, SOUS_TITRE, cible["avertissement"])
        ecrire(nb, RACINE / cible["nom"])
