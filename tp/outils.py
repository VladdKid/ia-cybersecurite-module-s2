# -*- coding: utf-8 -*-
"""Boîte à outils du TP — fonctions d'aide fournies (à ne pas modifier).

Ce fichier contient la mise en forme des graphiques, le chargement des données et
quelques utilitaires de mesure. Le code qui « apprend » est volontairement absent :
il est à écrire dans le notebook.

Une fonction est fournie quand elle n'apprend rien : lire un CSV, calculer une
moyenne, tracer. Une fonction est à écrire quand c'est elle qui fait le travail de
l'algorithme (moindres carrés, affectation à un centroïde, erreur de reconstruction).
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
    """Lit data/debit.csv : table plate pour la partie régression."""
    return pd.read_csv(chemin("data", "debit.csv"), parse_dates=["heure"])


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
# 4. Mesures de détection (parties 3 et 4)
# ---------------------------------------------------------------------------
def mse_par_flux(A, B):
    """Erreur quadratique moyenne de reconstruction, une valeur par ligne (flux).

    A : matrice d'entrée ; B : sa reconstruction par le réseau.
    On fait la moyenne SUR les variables, pas sur les lignes : chaque flux reçoit
    sa propre note, ce qui est le seul moyen de le classer.
    """
    return np.mean((A - B) ** 2, axis=1)


def seuil_mu_sigma(err_opt):
    """tr* = moyenne + 1 écart-type des erreurs de reconstruction sur DSopt."""
    return float(err_opt.mean() + err_opt.std())


def alerte_par_vote(err, tr_star, ws):
    """Vote à glissement : ws flux consécutifs au-dessus du seuil = une seule alerte.

    Renvoie un tableau booléen : True quand la ligne clôt une fenêtre de ws alertes.
    """
    depasse = err > tr_star
    if ws <= 1:
        return depasse
    cumul = pd.Series(depasse.astype(int)).rolling(ws).sum().to_numpy()
    return np.nan_to_num(cumul) == ws


def mesurer(alertes, labels, temps=None):
    """Tableau de bord par label : taux de détection et délai du premier vote."""
    att = np.asarray([l != "benin" for l in labels])
    al = np.asarray(alertes, dtype=bool)
    lignes = []
    for nom in sorted(set(np.asarray(labels)[att])):
        m = np.asarray(labels) == nom
        prem_att = np.argmax(m)
        decl = np.argmax(al & m) if (al & m).any() else -1
        delai = np.nan if decl < 0 else (temps.iloc[decl] - temps.iloc[prem_att]).total_seconds() * 1000
        lignes.append(dict(attaque=nom, flux=int(m.sum()),
                           detection_pct=round(100 * al[m].mean(), 1),
                           declenchee=bool((al & m).any()),
                           delai_ms=None if np.isnan(delai) else int(delai)))
    return pd.DataFrame(lignes), round(100 * al[~att].mean(), 3)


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


# ---------------------------------------------------------------------------
# 6. Seuils, courbes de compromis
# ---------------------------------------------------------------------------
def balayage_seuils(err_benin, err_attaque, pas=60):
    """FPR et TPR pour une série de seuils, du plus clément au plus sévère.

    Sert à tracer le compromis : abaisser le seuil rampe plus d'attaques et plus de
    fausses alertes. Il n'existe pas de seuil correct, il existe un coût accepté.
    """
    lo = min(np.min(err_benin), np.min(err_attaque))
    hi = max(np.max(err_benin), np.max(err_attaque))
    seuils = np.linspace(lo, hi, pas)
    fpr = np.array([np.mean(err_benin > s) for s in seuils])
    tpr = np.array([np.mean(err_attaque > s) for s in seuils])
    return seuils, fpr, tpr


def courbe_reconstruction(ax, x_reel, x_reconstruit, indice=0):
    """Compare profil réel / profil reconstruit sur les 115 variables d'un flux."""
    ax.plot(range(len(x_reel)), x_reel, color=COULEURS["encre"], lw=1.3, label="flux réel")
    ax.plot(range(len(x_reconstruit)), x_reconstruit, color=COULEURS["ambre"], lw=1.3,
            ls="--", label="reconstruit")
    ax.set_xlabel("n° de variable (triées par famille)")
    ax.set_ylabel("valeur réduite (z)")
    ax.legend(fontsize=9)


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
