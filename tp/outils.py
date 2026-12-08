# -*- coding: utf-8 -*-
"""Boîte à outils du TP — fonctions d'aide fournies (à ne pas modifier).

Ce fichier contient la mise en forme des graphiques, le chargement des données et
quelques utilitaires de mesure. Le code qui « apprend » est volontairement absent :
il est à écrire dans le notebook.

Une fonction est fournie quand elle n'apprend rien : lire un CSV, calculer une
moyenne, tracer. Une fonction est à écrire quand c'est elle qui fait le travail de
l'algorithme (moindres carrés, affectation à un centroïde, descente de gradient,
rappel à partir d'une matrice de confusion).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 0. Repérages : où sont les fichiers, et peut-on écrire à cet endroit ?
# ---------------------------------------------------------------------------
RACINE_TP = Path(__file__).resolve().parent


def chemin(*parties):
    """Chemin absolu depuis la racine du TP, quelle que soit la position du notebook."""
    return RACINE_TP.joinpath(*parties)


def dossier_ecrivable():
    """Dossier où le notebook peut écrire (sorties, figures)."""
    cible = chemin("sorties")
    try:
        cible.mkdir(exist_ok=True)
        test = cible / ".test"
        test.write_text("ok", encoding="utf-8")
        test.unlink()
        return cible
    except OSError:
        return Path.cwd()


SORTIES = dossier_ecrivable()

# ---------------------------------------------------------------------------
# 1. Style des figures : mêmes couleurs que le diaporama
# ---------------------------------------------------------------------------
COULEURS = dict(
    fond="#13263B", panneau="#172A40", panneau2="#1E3146", bordure="#33465D",
    encre="#EDF2F8", encre2="#A9BFD6",
    vert="#34B57F", ambre="#E0A44C", bleu="#7FB2E5", sable="#DBC6AD", rouge="#D9605A",
)
PALETTE = [COULEURS["vert"], COULEURS["bleu"], COULEURS["ambre"], COULEURS["sable"],
           COULEURS["rouge"], COULEURS["encre2"]]


def style():
    """Applique le thème sombre du cours à toutes les figures du notebook."""
    import matplotlib

    if "ipykernel" not in sys.modules:  # exécution sans frontend : figures en fichier
        matplotlib.use("Agg")
    matplotlib.rcParams.update({
        "figure.facecolor": COULEURS["panneau"],
        "axes.facecolor": COULEURS["fond"],
        "savefig.facecolor": COULEURS["panneau"],
        "axes.edgecolor": COULEURS["bordure"],
        "axes.labelcolor": COULEURS["encre"],
        "axes.titlecolor": COULEURS["encre"],
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "xtick.color": COULEURS["encre2"],
        "ytick.color": COULEURS["encre2"],
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "text.color": COULEURS["encre"],
        "grid.color": COULEURS["bordure"],
        "grid.alpha": 0.45,
        "axes.grid": True,
        "legend.frameon": False,
        "legend.fontsize": 10,
        "figure.autolayout": False,
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
    })


# ---------------------------------------------------------------------------
# 2. Chargement des données
# ---------------------------------------------------------------------------
def charger_flux(nom="flux_iot.csv"):
    """Lit data/nom et renvoie (tableau, liste_des_115_variables).

    Les 115 variables sont les colonnes dont le nom contient « @ » :
    `statistique@fenetre`, par exemple `iat_moy@500ms`.
    """
    f = chemin("data", nom)
    if not f.exists():
        raise FileNotFoundError(
            f"{f}\nLes données sont absentes. Dans un terminal, placez-vous dans le "
            f"dossier du TP et lancez :\n    {sys.executable} generer_donnees.py")
    df = pd.read_csv(f, parse_dates=["horodatage"])
    variables = [c for c in df.columns if "@" in c]
    return df, variables


def charger_verites():
    """Lit data/verite_test.csv (étiquettes de la part de test uniquement)."""
    return pd.read_csv(chemin("data", "verite_test.csv"), parse_dates=["horodatage"])


def charger_debit():
    """Lit data/debit.csv : table plate pour l'exercice 2 (régression)."""
    return pd.read_csv(chemin("data", "debit.csv"), parse_dates=["heure"])


def charger_ids():
    """Lit data/ids.csv : connexions étiquetées pour les exercices 1 et 4.

    Renvoie (tableau, liste_des_variables). La cible est `classe` ; les variables
    sont toutes les colonnes numériques — y compris `nb_requetes_ntp`, qui ne sert
    à rien. Comme pour le débit, c'est au modèle de vous le dire.
    """
    f = chemin("data", "ids.csv")
    if not f.exists():
        raise FileNotFoundError(
            f"{f}\nLes données sont absentes. Dans un terminal, placez-vous dans le "
            f"dossier du TP et lancez :\n    {sys.executable} generer_donnees.py ids")
    df = pd.read_csv(f, parse_dates=["horodatage"])
    variables = [c for c in df.columns if c not in ("horodatage", "part", "classe")]
    return df, variables


def charger_semaine(nom="semaine_incident.csv"):
    """Lit data/semaine_incident.csv : la semaine du site, sans aucune étiquette.

    Renvoie (tableau, liste_des_variables). Les variables sont les onze colonnes
    d'`ids.csv` — c'est voulu : un classifieur entraîné sur le corpus historique se
    transpose tel quel. La cible volumétrique `octets_sortants` reste hors de la liste,
    parce qu'elle est à prédire et non à utiliser comme variable.
    """
    f = chemin("data", nom)
    if not f.exists():
        raise FileNotFoundError(
            f"{f}\nLes données sont absentes. Dans un terminal, placez-vous dans le "
            f"dossier du TP et lancez :\n    {sys.executable} generer_donnees.py semaine")
    df = pd.read_csv(f, parse_dates=["horodatage"])
    variables = [c for c in df.columns
                 if c not in ("flux_id", "horodatage", "appareil", "zone", "octets_sortants")]
    return df, variables


def verites_semaine():
    """Les étiquettes cachées de la semaine, recalculées en mémoire. RÉSERVÉ À L'ENSEIGNANT.

    Elles ne sont jamais écrites sur le disque : un fichier d'étiquettes oublié dans
    `data/` se récupère aussi vite qu'un notebook, et la simulation est notée. Même graine
    que le CSV, donc les `flux_id` correspondent ligne pour ligne.
    """
    import generer_donnees as G

    return G.generer_semaine()[1]


def periode(colonne, pas="30min"):
    """Rabaisse des horodatages au début de leur fenêtre : `df.horodatage.dt.floor('30min')`."""
    return pd.Series(colonne).dt.floor(pas)


FAMILLES = {
    "taille des paquets": ["taille_moy", "taille_var"],
    "nombre de paquets": ["_nb"],
    "intervalles (IAT)": ["iat_"],
    "statistiques de volume": ["_mag", "_radius", "_cov", "_corr"],
}
CONTEXTES = ["entrant", "sortant", "intra", "inter"]


def famille(col):
    """Famille du tableau 2 de l'article pour une variable (ex. 'iat_moy@500ms')."""
    s = col.split("@")[0]
    if s.startswith("iat"):
        return "intervalles (IAT)"
    for nom, motifs in FAMILLES.items():
        if any(m in s for m in motifs):
            return nom
    return "autre"


def contexte(col):
    """Contexte de mesure : entrant, sortant, intra (même source), inter (global)."""
    s = col.split("@")[0]
    return s.split("_")[0] if s.split("_")[0] in CONTEXTES else "global"


def fenetre(col):
    """Fenêtre de temps associée à la variable."""
    return col.split("@")[1]


def profil_variables(variables):
    """Tableau récapitulatif : famille / contexte / fenêtre de chaque variable."""
    return pd.DataFrame({
        "variable": variables,
        "famille": [famille(v) for v in variables],
        "contexte": [contexte(v) for v in variables],
        "fenetre": [fenetre(v) for v in variables],
    })


# ---------------------------------------------------------------------------
# 3. Réduction des variables
# ---------------------------------------------------------------------------
def scaler():
    """Un StandardScaler prêt à l'emploi (z = (x - moyenne) / écart-type)."""
    from sklearn.preprocessing import StandardScaler

    return StandardScaler()


def pca2d(X, sous_echantillon=None, graine=0):
    """Projette X (déjà réduit) dans le plan des 2 premières composantes.

    Renvoie (Y, proportions_de_variance). PCA est déterministe une fois la graine
    fixée : deux binômes voient la même image.
    """
    from sklearn.decomposition import PCA

    if sous_echantillon is not None and len(X) > sous_echantillon:
        X = X[:: max(1, len(X) // sous_echantillon)]
    p = PCA(n_components=2, random_state=graine)
    Y = p.fit_transform(X)
    return Y, p.explained_variance_ratio_


def nuage(ax, Y, groupes, sous=1, taille=14, legende=True):
    """Nuage de points 2D coloré par groupe (un entier ou une chaîne par point).

    sous : n'afficher qu'un point sur `sous` (un nuage de 20 000 points est illisible).
    """
    g = np.asarray(groupes)
    noms = sorted(set(g.tolist()), key=str)
    idx = np.arange(len(g))[::max(1, sous)]
    for i, nom in enumerate(noms):
        m = idx[g[idx] == nom]
        ax.scatter(Y[m, 0], Y[m, 1], s=taille, alpha=.75,
                   color=PALETTE[i % len(PALETTE)], label=str(nom))
    if legende:
        ax.legend(fontsize=9, loc="best", ncol=min(3, len(noms) // 4 + 1))
    ax.set_xlabel("composante 1")
    ax.set_ylabel("composante 2")


# ---------------------------------------------------------------------------
# 4. Lecture d'un classifieur (exercice 1 et 4)
# ---------------------------------------------------------------------------
def carte_confusion(ax, M, noms):
    """Dessine une matrice de confusion : compte en clair, proportion en petit.

    M : tableau carré, lignes = vrai, colonnes = prédit. Afficher le nombre ET la
    proportion de la ligne, c'est ce qui rend un rappel de classe lisible à l'œil.
    """
    M = np.asarray(M, dtype=float)
    tot = M.sum(axis=1, keepdims=True)
    proportion = np.divide(M, tot, out=np.zeros_like(M), where=tot != 0)
    im = ax.imshow(proportion, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(noms)), noms, rotation=45, ha="right")
    ax.set_yticks(range(len(noms)), noms)
    for i in range(len(noms)):
        for j in range(len(noms)):
            ax.text(j, i, f"{int(M[i, j])}\n{proportion[i, j]:.0%}", ha="center",
                    va="center", fontsize=8.5,
                    color=COULEURS["fond"] if proportion[i, j] > .55 else COULEURS["encre"])
    ax.set_xlabel("prédit par le modèle")
    ax.set_ylabel("vraie classe")
    fig = ax.figure
    fig.colorbar(im, ax=ax, fraction=.046, label="part de la ligne")
    return im


def exactitude_naive(y):
    """L'exactitude d'un modèle qui répond toujours la classe majoritaire.

    C'est le chiffre à écrire à côté de celui de votre modèle : sans ce plancher,
    une exactitude de 96 % sur un jeu à 75 % de bénin ne veut rien dire.
    """
    return float(pd.Series(y).value_counts(normalize=True).iloc[0])


def memoire_modele(modele):
    """Nombre de paramètres appris : soma des poids + des biais, couche par couche."""
    return int(sum(w.size for w in modele.coefs_) + sum(b.size for b in modele.intercepts_))


# ---------------------------------------------------------------------------
# 5. Auto-évaluation des exercices
# ---------------------------------------------------------------------------
def verif(numero, condition, attendu, obtenu):
    """Valide un exercice complété. Affiche [OK] ou lève une erreur parlante."""
    if condition:
        print(f"[OK] exercice {numero}")
    else:
        raise AssertionError(
            f"[À reprendre] exercice {numero} : attendu {attendu}, obtenu {obtenu}. "
            f"Relisez l'énoncé et l'indice.")


def verif_etape(nom, condition, attendu, obtenu):
    """Comme `verif`, pour une étape de la simulation : `[OK] étape S1`.

    La simulation n'est pas une suite d'exercices mais un fil continu : ses points de
    contrôle sont des étapes (S1, S2, …), et le message doit le dire.
    """
    if condition:
        print(f"[OK] étape {nom}")
    else:
        raise AssertionError(
            f"[À reprendre] étape {nom} : attendu {attendu}, obtenu {obtenu}. "
            f"Relisez la consigne et l'indice.")


# ---------------------------------------------------------------------------
# 6. Rendu des figures
# ---------------------------------------------------------------------------
def sauvegarde_note(fig, nom):
    """Enregistre une figure dans le dossier sorties/ (utile pour le rendu rendu)."""
    f = Path(SORTIES) / nom
    fig.savefig(f, dpi=150, bbox_inches="tight")
    return f


# ---------------------------------------------------------------------------
# 7. Confort de travail : rendre l'erreur « il manque du code » lisible
# ---------------------------------------------------------------------------
def accroche_todo():
    """Remplace les erreurs Python provoquées par un `...` restant par un message clair.

    Appelé seulement dans le notebook des étudiants : le `...` de Python est un objet
    (Ellipsis), et « TypeError: cannot unpack non-iterable ellipsis object » n'apprend
    rien. Ce gestionnaire reconnaît ce cas et renvoie une consigne en français.
    """
    try:
        ip = get_ipython()          # noqa: F821 — fourni par le noyau Jupyter
    except NameError:
        return

    def gestionnaire(shell, type_exc, valeur, tb, **options):
        texte = f"{type_exc.__name__}: {valeur}".lower()
        if "ellipsis" in texte:
            print("À COMPLÉTER — cette cellule contient des « ... » : remplacez-les par "
                  "votre code. Relisez l'énoncé de l'exercice, puis l'indice.")
            return []
        if type_exc is NameError:
            print("VARIABLE MANQUANTE — une cellule précédente a échoué. Rejouez la "
                  "cellule qui précède (Menu · Run Cell and Below) avant celle-ci.")
            return []
        return shell.InteractiveTB.structured_traceback(type_exc, valeur, tb, **options)

    ip.set_custom_exc((TypeError, AttributeError, ValueError, IndexError, NameError),
                      gestionnaire)
