# -*- coding: utf-8 -*-
"""Génère les jeux de données du TP, entièrement en local.

Ce script ne télécharge rien et n'appelle aucun service réseau : il produit des
données **simulées** dont le format imite celui de N-BaIoT (Meidan et al., 2018,
arXiv:1805.03409) — 23 statistiques de flux relevées sur 5 fenêtres de temps,
soit 115 variables par enregistrement, pour plusieurs appareils IoT.

Ce que vous obtenez dans ``data/`` :

- ``flux_iot.csv``      : 115 variables + appareil + horodatage + part. AUCUNE
                          étiquette « attaque ». C'est le fichier de l'exercice 3
                          (clustering) : on y cherche des groupes sans rien savoir.
- ``verite_test.csv``   : les étiquettes, uniquement sur la part de test. À ne
                          charger qu'à la fin de l'exercice 3, pour comparer.
- ``ids.csv``           : connexions **étiquetées et déséquilibrées** (9 000 bénines
                          sur 12 000) pour l'exercice 1 (forêt aléatoire) et
                          l'exercice 4 (réseau de neurones), sur la même tâche.
- ``debit.csv``         : petite table plate pour l'exercice 2 (régression).
- ``semaine_incident.csv`` : 15 000 flux d'un site sur sept jours, **sans aucune
                          étiquette** — le corpus de la simulation. Les étiquettes
                          réelles ne sont jamais écrites : le corrigé les recalcule avec
                          ``generer_semaine()``, même graine, mêmes ``flux_id``.

Utilisation :  python generer_donnees.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 2026
RACINE = Path(__file__).resolve().parent
DOSSIER_DATA = RACINE / "data"
LIGNES_PAR_APPAREIL = 3000
FRACTION_ALERTE_BENIGNE = 0.004  # pics légitimes rares -> faux positifs inévitables

# 5 fenêtres de temps, comme dans Meidan et al., arXiv:1805.03409 (100 ms, 500 ms, 1,5 s, 10 s, 60 s)
FENETRES = [("100ms", 0.1), ("500ms", 0.5), ("1s5", 1.5), ("10s", 10.0), ("60s", 60.0)]

# 23 statistiques, regroupées dans les 4 familles du tableau 2 de Meidan et al. (arXiv:1805.03409).
FAMILLES = {
    "taille des paquets": [
        "entrant_taille_moy", "entrant_taille_var",
        "sortant_taille_moy", "sortant_taille_var",
        "intra_taille_moy", "intra_taille_var",
        "inter_taille_moy", "inter_taille_var",
    ],
    "nombre de paquets": ["entrant_nb", "sortant_nb", "intra_nb", "inter_nb"],
    "intervalles entre paquets": ["iat_moy", "iat_var", "iat_nb"],
    "statistiques de volume": [
        "entrant_mag", "entrant_radius", "entrant_cov", "entrant_corr",
        "sortant_mag", "sortant_radius", "sortant_cov", "sortant_corr",
    ],
}
STATS = [s for famille in FAMILLES.values() for s in famille]
assert len(STATS) == 23, len(STATS)
COLS = [f"{s}@{nom}" for s in STATS for nom, _ in FENETRES]  # 23 x 5 = 115
assert len(COLS) == 115, len(COLS)

# --- profils « normaux » : 5 débits/latents par type d'appareil ---------------
# rate_out, rate_in : paquets par seconde ; size_out, size_in : octets ;
# reg : coefficient de variation des intervalles (0 = mécaniquement régulier).
PROFILS = {
    "capteur":      dict(rate_out=0.9,  rate_in=0.7,  size_out=95,   size_in=120,  reg=0.18),
    "camera":       dict(rate_out=42.0, rate_in=11.0, size_out=430,  size_in=280,  reg=0.55),
    "imprimante":   dict(rate_out=7.0,  rate_in=9.0,  size_out=760,  size_in=520,  reg=1.20),
    "passerelle":   dict(rate_out=65.0, rate_in=85.0, size_out=320,  size_in=470,  reg=0.90),
    "refrigerateur": dict(rate_out=1.6, rate_in=2.2,  size_out=150,  size_in=170,  reg=0.35),
    "hub-usb":      dict(rate_out=0.15, rate_in=0.25, size_out=64,   size_in=64,   reg=0.10),
}
APPAREILS = [
    ("ampoule-salon", "capteur"), ("ampoule-chambre", "capteur"),
    ("thermostat", "capteur"), ("frigo-cuisine", "refrigerateur"),
    ("camera-1", "camera"), ("camera-2", "camera"),
    ("imprimante-etage", "imprimante"), ("passerelle-n1", "passerelle"),
    ("hub-usb-bureau", "hub-usb"),
]

# --- attaques du scénario (mêmes noms que dans Meidan et al.) -------------------------
# Facteurs MULTIPLICATIFS appliqués au profil normal de l'appareil : une DDoS
# n'a pas le même ordre de grandeur sur une caméra que sur un capteur.
ATTAQUES = {
    "mirai-syn":     dict(rate_out=9.0, rate_in=0.5, size_out=0.18, size_in=1.4, reg=1.6),
    "mirai-ack":     dict(rate_out=8.0, rate_in=8.0, size_out=0.20, size_in=0.5, reg=1.4),
    "mirai-udp":     dict(rate_out=6.0, rate_in=0.7, size_out=2.20, size_in=1.0, reg=2.0),
    "mirai-scan":    dict(rate_out=1.8, rate_in=1.4, size_out=0.50, size_in=0.9, reg=2.5),
    "bashlite-junk": dict(rate_out=2.2, rate_in=2.0, size_out=0.80, size_in=0.9, reg=3.0),
}
PLAN_ATTAQUES = {  # appareil -> attaques injectées dans la part de test
    "camera-1": ["mirai-syn", "mirai-ack"],
    "camera-2": ["mirai-udp", "mirai-scan"],
    "thermostat": ["mirai-syn", "bashlite-junk"],
    "imprimante-etage": ["mirai-scan", "mirai-udp"],
}
LONGUEUR_RAFALE = 90  # flux attaqués d'affilée


def bruit(rng, n, sigma):
    """Multiplicateur log-normal : garde les statistiques positives et asymétriques."""
    return np.exp(rng.normal(0.0, sigma, n))


def statiques(rng, lat, duree_fenetre, n):
    """Les 23 statistiques d'une fenêtre, calculées à partir des latents.

    lat = dict(rate_out, rate_in, size_out, size_in, reg) — tableaux de longueur n.
    On reste volontairement simple : ce sont des variables plausibles, pas des
    mesures réelles. Le but est que l'ordre de grandeur se tienne.
    """
    n_out = np.maximum(lat["rate_out"] * duree_fenetre, 0.0) * bruit(rng, n, 0.20)
    n_in = np.maximum(lat["rate_in"] * duree_fenetre, 0.0) * bruit(rng, n, 0.20)
    s_out = lat["size_out"] * bruit(rng, n, 0.16)
    s_in = lat["size_in"] * bruit(rng, n, 0.16)
    n_tot = n_in + n_out
    iat = np.where(n_tot > 1, duree_fenetre / np.maximum(n_tot, 1.0), duree_fenetre)
    cv = np.maximum(lat["reg"], 0.05) * bruit(rng, n, 0.12)
    vol_in, vol_out = n_in * s_in, n_out * s_out
    return {
        "entrant_taille_moy": s_in,
        "entrant_taille_var": (s_in * 0.35) ** 2,
        "sortant_taille_moy": s_out,
        "sortant_taille_var": (s_out * 0.35) ** 2,
        "intra_taille_moy": s_in * 0.92,
        "intra_taille_var": (s_in * 0.30) ** 2,
        "inter_taille_moy": (s_in + s_out) / 2.0,
        "inter_taille_var": ((s_in + s_out) * 0.30) ** 2,
        "entrant_nb": n_in,
        "sortant_nb": n_out,
        "intra_nb": n_in * 0.92,
        "inter_nb": n_tot,
        "iat_moy": iat,
        "iat_var": (iat * cv) ** 2,
        "iat_nb": np.maximum(n_tot - 1.0, 0.0),
        "entrant_mag": vol_in,
        "entrant_radius": vol_in * 0.28,
        "entrant_cov": vol_in * s_in * 0.05,
        "entrant_corr": np.clip((0.55 + 0.35 * cv) * bruit(rng, n, 0.06), 0.0, 1.0),
        "sortant_mag": vol_out,
        "sortant_radius": vol_out * 0.28,
        "sortant_cov": vol_out * s_out * 0.05,
        "sortant_corr": np.clip((0.50 + 0.40 * cv) * bruit(rng, n, 0.06), 0.0, 1.0),
    }


def generer_appareil(rng, nom, type_app, n, decalage_test):
    """Un appareil : son trafic normal, plus ses rafales d'attaque en fin de test."""
    base = PROFILS[type_app]
    # Chaque appareil a sa propre signature (multiplicateur fixe) + une dérive lente.
    scale = {k: base[k] * np.exp(rng.normal(0, 0.20)) for k in base}
    derive = np.exp(rng.normal(0, 0.10, n).cumsum() * 0.02)
    lat = {
        "rate_out": scale["rate_out"] * derive * bruit(rng, n, 0.30),
        "rate_in": scale["rate_in"] * derive * bruit(rng, n, 0.30),
        "size_out": scale["size_out"] * bruit(rng, n, 0.14),
        "size_in": scale["size_in"] * bruit(rng, n, 0.14),
        "reg": np.full(n, scale["reg"]) * bruit(rng, n, 0.18),
    }
    # Pics légitimes rares : la normale n'est pas parfaitement propre.
    alerts = rng.random(n) < FRACTION_ALERTE_BENIGNE
    lat["rate_out"] = lat["rate_out"] * np.where(alerts, 7.0, 1.0)
    lat["size_out"] = lat["size_out"] * np.where(alerts, 1.6, 1.0)

    etiquettes = np.array(["benin"] * n, dtype=object)
    rafale = np.array([""] * n, dtype=object)
    pas_ms = rng.uniform(1600, 2400, n)  # un enregistrement toutes les ~2 s

    attaques = PLAN_ATTAQUES.get(nom, [])
    bornes = []
    if attaques:
        debut = n - decalage_test + 40
        for i, nom_attaque in enumerate(attaques):
            a, b = debut + i * (LONGUEUR_RAFALE + 60), debut + i * (LONGUEUR_RAFALE + 60) + LONGUEUR_RAFALE
            b = min(b, n - 5)
            if b <= a:
                continue
            bornes.append((a, b, nom_attaque))
            fact = ATTAQUES[nom_attaque]
            for k in ("rate_out", "rate_in", "size_out", "size_in", "reg"):
                lat[k][a:b] = np.maximum(lat[k][a:b] * fact[k] * bruit(rng, b - a, 0.22), 0.02)
            etiquettes[a:b] = nom_attaque
            rafale[a:b] = f"{nom}-{i + 1}"
            pas_ms[a:b] = rng.uniform(300, 420, b - a)  # la DDoS comprime le temps

    t0 = pd.Timestamp("2026-02-02 08:00:00")
    horodatage = t0 + pd.to_timedelta(np.cumsum(pas_ms), unit="ms")

    lignes = {}
    for nom_fen, duree in FENETRES:
        vals = statiques(rng, lat, duree, n)
        for s in STATS:
            lignes[f"{s}@{nom_fen}"] = vals[s]
    df = pd.DataFrame(lignes)
    df.insert(0, "appareil", nom)
    df.insert(1, "type_appareil", type_app)
    df.insert(2, "horodatage", horodatage)
    n_tr, n_opt = int(n * 0.70), int(n * 0.10)
    part = np.array(["DStrn"] * n, dtype=object)
    part[n_tr:n_tr + n_opt] = "DSopt"
    part[n_tr + n_opt:] = "DStest"
    df.insert(3, "part", part)
    for c in COLS:
        df[c] = df[c].astype(float).round(4)
    vrais = pd.DataFrame({
        "ligne": range(len(df)),      # position (0-based) dans flux_iot.csv
        "appareil": nom,
        "horodatage": df["horodatage"],
        "part": part,
        "label": etiquettes,
        "rafale": rafale,
    })
    return df, vrais


def generer_flux():
    rng = np.random.default_rng(SEED)
    morceaux, verites = [], []
    decalage = 0
    for nom, type_app in APPAREILS:
        d, v = generer_appareil(rng, nom, type_app, LIGNES_PAR_APPAREIL, decalage_test=600)
        v["ligne"] = v["ligne"].to_numpy() + decalage  # position réelle dans flux_iot.csv
        morceaux.append(d)
        verites.append(v)
        decalage += len(d)
    df = pd.concat(morceaux, ignore_index=True)
    vrais = pd.concat(verites, ignore_index=True)
    return df, vrais


# --- table supervisée pour l'exercice 1 et l'exercice 4 -----------------------
# Le fichier `flux_iot.csv` ne contient volontairement AUCUNE étiquette sur la part
# d'apprentissage : les attaques n'existent que dans le test. Impossible donc d'y
# entraîner un classifieur. `ids.csv` est le pendant supervisé : mêmes familles de
# variables, mais une classe par ligne, déséquilibrée, avec une colonne inutile.
IDS_SEED = SEED + 2
IDS_EFFECTIFS = {"benin": 9000, "scan": 1200, "brute_force": 900,
                 "ddos_syn": 700, "exfiltration": 200}
# Chaque classe décale certaines variables (facteur multiplicatif) et en laisse
# d'autres telles quelles : c'est ce qui rend une classe difficile à attraper.
IDS_PROFILS = {
    "benin": {},
    "scan": {"nb_ports_distincts": 9.0, "nb_adresses_dest": 6.0, "duree_moyenne_s": 0.15,
             "octets_moyens": 0.35},
    "brute_force": {"nb_connexions_source": 7.0, "duree_moyenne_s": 0.45,
                    "intervalle_moyen_ms": 0.25, "nb_pays": 0.6},
    "ddos_syn": {"nb_connexions_source": 22.0, "ratio_syn_ack": 4.0,
                 "intervalle_moyen_ms": 0.10, "octets_moyens": 0.40},
    "exfiltration": {"octets_moyens": 6.5, "debit_sortant_kbps": 9.0,
                     "entropie_dns": 1.6, "duree_moyenne_s": 2.4},
}


def generer_ids():
    """Connexions simulées avec étiquette, pour l'exercice 1 (forêt) et 4 (réseau).

    Le déséquilibre est le sujet : 75 % de trafic bénin. Un modèle qui répond
    « benin » à tout obtient 75 % d'exactitude et ne détecte rien — c'est pour ça
    que l'exercice demande une métrique par classe.
    """
    rng = np.random.default_rng(IDS_SEED)
    base = {
        "nb_connexions_source": rng.lognormal(1.6, 0.55, sum(IDS_EFFECTIFS.values())),
        "nb_ports_distincts": rng.poisson(2.4, sum(IDS_EFFECTIFS.values())) + 1.0,
        "nb_adresses_dest": rng.poisson(1.6, sum(IDS_EFFECTIFS.values())) + 1.0,
        "duree_moyenne_s": rng.lognormal(1.9, 0.70, sum(IDS_EFFECTIFS.values())),
        "octets_moyens": rng.lognormal(7.6, 0.80, sum(IDS_EFFECTIFS.values())),
        "ratio_syn_ack": rng.gamma(1.4, 0.45, sum(IDS_EFFECTIFS.values())),
        "entropie_dns": rng.normal(2.1, 0.35, sum(IDS_EFFECTIFS.values())),
        "intervalle_moyen_ms": rng.lognormal(4.2, 0.60, sum(IDS_EFFECTIFS.values())),
        "nb_pays": rng.poisson(1.8, sum(IDS_EFFECTIFS.values())) + 1.0,
        "debit_sortant_kbps": rng.lognormal(3.1, 0.90, sum(IDS_EFFECTIFS.values())),
    }
    n = sum(IDS_EFFECTIFS.values())
    classe = np.empty(n, dtype=object)
    i = 0
    for nom, effectif in IDS_EFFECTIFS.items():
        classe[i:i + effectif] = nom
        i += effectif
    colonnes = {k: np.array(v, dtype=float) for k, v in base.items()}
    for nom, facteurs in IDS_PROFILS.items():
        m = classe == nom
        for cle, facteur in facteurs.items():
            # Le facteur s'applique à toutes les lignes de la classe, plus un bruit
            # propre : sans lui, la classe serait séparable exactement et banale.
            colonnes[cle][m] *= facteur * np.exp(rng.normal(0, 0.45, m.sum()))
    df = pd.DataFrame(colonnes)
    # Une colonne sans aucun lien avec la classe : elle recevra une importance non nulle.
    df["nb_requetes_ntp"] = rng.normal(40, 12, n).round(2)
    df["classe"] = classe
    ordre = rng.permutation(n)               # mélange le temps : les classes arrivent mêlées
    df = df.iloc[ordre].reset_index(drop=True)
    df.insert(0, "horodatage", pd.date_range("2026-04-06 00:00", periods=n, freq="4s"))
    # Part d'apprentissage stratifiée : même proportion de chaque classe des deux côtés.
    # Entier strict (x7 //10) : 0,70 en flottant donne 489,99 sur 700 lignes et une
    # découpe à 8 399 / 3 601, ce qui casse les comptes annoncés dans l'exercice 1.
    part = np.empty(n, dtype=object)
    for nom in IDS_EFFECTIFS:
        idx = np.flatnonzero(df["classe"].to_numpy() == nom)
        coup = len(idx) * 7 // 10
        part[idx[:coup]] = "APP"
        part[idx[coup:]] = "TEST"
    df.insert(1, "part", part)
    for c in df.columns:
        if df[c].dtype == float:
            df[c] = df[c].round(4)
    return df


def generer_debit():
    """Table plate pour la régression : 6 variables, dont une inutile (poids réel = 0)."""
    rng = np.random.default_rng(SEED + 1)
    n = 600
    v = {
        "nb_flux_par_min": rng.normal(42, 11, n),
        "taille_moyenne_paquet": rng.normal(760, 180, n),
        "variete_ip_dest": rng.gamma(3.0, 1.6, n),
        "ratio_sortant_entrant": rng.beta(2.4, 3.1, n),
        "regularite_intervalles": rng.uniform(0.05, 0.95, n),
        "nb_pays_dest": rng.integers(1, 12, n).astype(float),
    }
    w = np.array([2.9, 1.1, 2.2, 3.4, 2.6, 0.0])  # la 6e variable ne sert à rien
    x = np.column_stack([v["nb_flux_par_min"] / 10, v["taille_moyenne_paquet"] / 100,
                         v["variete_ip_dest"], v["ratio_sortant_entrant"],
                         v["regularite_intervalles"], v["nb_pays_dest"]])
    debit = 12.0 + x @ w + rng.normal(0, 1.1, n)
    df = pd.DataFrame(v)
    df["debit_Mb_h"] = np.maximum(debit, 0.0).round(3)
    for c in df.columns:
        df[c] = df[c].round(4) if df[c].dtype == float else df[c]
    df.insert(0, "heure", pd.date_range("2026-03-01 00:00", periods=n, freq="h"))
    return df


# --- semaine d'incident : le corpus de la simulation -------------------------
# Les lois de base sont VOLONTAIREMENT celles d'`ids.csv` (mêmes colonnes, mêmes
# distributions) : un classifieur entraîné sur le corpus historique se transpose sur la
# semaine sans retravail, et l'écart qu'on observe alors est celui du terrain, pas d'un
# changement de format. Ce qui change, c'est le contexte : des appareils nommés, un rythme
# jour/nuit, et un plan d'événements dont les étiquettes ne sont PAS dans le fichier que
# reçoivent les étudiants — elles vont dans `_verite_semaine.csv`, réservé à l'enseignant.
SEMAINE_SEED = SEED + 7
SEMAINE_JOURS = 7
SEMAINE_T0 = "2026-04-13 00:00:00"   # lundi 13 avril, sept jours de trafic
SEMAINE_LIGNES = 15000
FACTEUR_WEEKEND = 0.45

# Activité par heure, de 00:00 à 23:00 : la nuit retombe à 0,28, les pics sont à 10 h et
# à 15 h. C'est la première structure que rencontrera k-means — et elle n'a rien à voir
# avec une attaque.
PROFIL_HORAIRE = np.array([
    0.30, 0.28, 0.28, 0.30, 0.42, 0.70, 1.05, 1.35, 1.60, 1.75,
    1.85, 1.70, 1.45, 1.60, 1.80, 1.85, 1.65, 1.30, 0.95, 0.72,
    0.55, 0.45, 0.38, 0.32])

# (nom de l'appareil, zone réseau, échelles appliquées aux lois de base, poids dans
# l'échantillon). Les échelles sont des multiplicateurs d'ordre de grandeur : une caméra
# n'émet pas comme un badge.
SEMAINE_APPAREILS = [
    ("cam-parking", "vidéoprotection", dict(conn=0.7, deb=1.4, duree=1.3), 0.10),
    ("cam-entree", "vidéoprotection", dict(conn=0.8, deb=1.5, duree=1.3), 0.10),
    ("badge-hall", "controle-acces", dict(conn=1.3, ports=1.4, dest=1.5), 0.09),
    ("badge-ateliers", "controle-acces", dict(conn=1.2, ports=1.3, dest=1.4), 0.08),
    ("thermostat-cvc", "technique", dict(conn=0.5, deb=0.6, duree=0.8), 0.08),
    ("onduleur-local", "technique", dict(conn=0.4, deb=0.5), 0.06),
    ("imprimante-rdc", "bureautique", dict(conn=0.9, octets=1.4), 0.07),
    ("poste-compta", "bureautique", dict(conn=1.6, dest=1.3, deb=1.2), 0.09),
    ("poste-juridique", "bureautique", dict(conn=1.3, dest=1.2, dns=0.9), 0.08),
    ("poste-dir", "bureautique", dict(conn=1.1, deb=1.3, pays=1.8), 0.07),
    ("serveur-messagerie", "datacenter", dict(conn=2.2, dest=2.4, deb=1.8, duree=1.2), 0.10),
    ("passerelle-vlan10", "datacenter", dict(conn=1.8, dest=2.0, deb=1.5), 0.08),
]
SEMAINE_ZONES = {nom: zone for nom, zone, _, _ in SEMAINE_APPAREILS}
SEMAINE_ECHELLES = {nom: echelle for nom, _, echelle, _ in SEMAINE_APPAREILS}
SEMAINE_POIDS = np.array([poids for *_, poids in SEMAINE_APPAREILS], dtype=float)

# Les clés d'échelle (ci-dessus) et la variable qu'elles modulent.
ECHELLES = dict(conn="nb_connexions_source", ports="nb_ports_distincts",
                dest="nb_adresses_dest", duree="duree_moyenne_s", octets="octets_moyens",
                syn="ratio_syn_ack", dns="entropie_dns", iat="intervalle_moyen_ms",
                pays="nb_pays", deb="debit_sortant_kbps")
VAR_SEMAINE = [ECHELLES[k] for k in ("conn", "ports", "dest", "duree", "octets", "syn",
                                     "dns", "iat", "pays", "deb")] + ["nb_requetes_ntp"]

# Le plan d'incident. `facteurs` multiplie des colonnes — les trois premiers événements
# reprennent les profils d'`ids.csv`, donc le classifieur les reconnaît. `volume`
# multiplie la loi volumétrique SANS toucher aux colonnes : c'est ainsi qu'une fuite
# reste invisible en classification supervisée et flagrante sur les résidus.
PLAN_SEMAINE = [
    dict(etiquette="sauvegarde_legitime", libelle="sauvegarde planifiee",
         jours=[0, 1, 2, 3, 4, 5, 6], debut="03:00:00", duree_min=25, effectif=420,
         appareils=["serveur-messagerie", "passerelle-vlan10"],
         facteurs=dict(debit_sortant_kbps=1.8, duree_moyenne_s=2.0,
                       nb_connexions_source=0.9), volume=2.4),
    dict(etiquette="scan_interne", libelle="balayage de ports interne",
         jours=[4], debut="02:10:00", duree_min=40, effectif=700,
         appareils=["poste-compta"], facteurs=IDS_PROFILS["scan"], volume=0.6),
    dict(etiquette="botnet_ddos", libelle="rafale botnet sur la video",
         jours=[6], debut="08:30:00", duree_min=45, effectif=520,
         appareils=["cam-entree", "cam-parking"], facteurs=IDS_PROFILS["ddos_syn"],
         volume=1.3),
    dict(etiquette="exfiltration_dns", libelle="exfiltration par dns",
         jours=[1, 2, 3, 4, 5, 6], debut="23:00:00", duree_min=30, effectif=342,
         appareils=["poste-juridique"], facteurs=IDS_PROFILS["exfiltration"], volume=3.2),
    dict(etiquette="variante_inconnue", libelle="versement nocturne non etiquete",
         jours=[4, 5, 6], debut="03:06:00", duree_min=18, effectif=261,
         appareils=["badge-ateliers"],
         facteurs=dict(debit_sortant_kbps=1.15, nb_connexions_source=1.1), volume=2.6),
]


def _bloc_variables(rng, n, appareils, h, facteurs, facteur_volume):
    """Les onze variables d'`ids.csv` et le volume sortant, pour un bloc de n lignes.

    `appareils` et `h` sont des tableaux de longueur n : l'échelle vient de la ligne,
    pas du bloc, ce qui permet de mélanger plusieurs appareils dans un même événement.
    """
    e = {cle: np.array([SEMAINE_ECHELLES[a].get(cle, 1.0) for a in appareils])
         for cle in ECHELLES}
    a = np.maximum(PROFIL_HORAIRE[pd.DatetimeIndex(h).hour], 0.25)
    c = {
        "nb_connexions_source": rng.lognormal(1.6, 0.55, n) * e["conn"] * a,
        "nb_ports_distincts": rng.poisson(2.4 * e["ports"], n) + 1.0,
        "nb_adresses_dest": (rng.poisson(1.6 * e["dest"], n) + 1.0) * np.maximum(a, 0.6),
        "duree_moyenne_s": rng.lognormal(1.9, 0.70, n) * e["duree"],
        "octets_moyens": rng.lognormal(7.6, 0.80, n) * e["octets"],
        "ratio_syn_ack": rng.gamma(1.4, 0.45, n) * e["syn"],
        "entropie_dns": rng.normal(2.1, 0.35, n) * e["dns"],
        "intervalle_moyen_ms": rng.lognormal(4.2, 0.60, n) / a ** 0.4,
        "nb_pays": rng.poisson(1.8 * e["pays"], n) + 1.0,
        "debit_sortant_kbps": rng.lognormal(3.1, 0.90, n) * e["deb"] * a,
        "nb_requetes_ntp": rng.normal(40.0, 12.0, n),
    }
    for cle, coef in facteurs.items():
        # Comme dans `ids.csv` : le facteur s'accompagne d'un bruit propre, sinon la
        # classe serait séparée exactement et l'exercice deviendrait une formalité.
        c[cle] = c[cle] * coef * np.exp(rng.normal(0.0, 0.45, n))
    loi = (9000.0 + 210.0 * c["debit_sortant_kbps"] + 1100.0 * c["duree_moyenne_s"]
           + 2.2 * c["octets_moyens"] + 700.0 * c["nb_connexions_source"]
           + 0.0 * c["nb_requetes_ntp"] + rng.normal(0.0, 3000.0, n))
    c["octets_sortants"] = np.maximum(loi, 200.0) * facteur_volume
    return c


def _horodatages_benins(rng, n, t0):
    """Des instants tirés selon le rythme du site : peu de flux la nuit, moins le week-end."""
    jours = rng.integers(0, SEMAINE_JOURS, n)
    prof = np.repeat(PROFIL_HORAIRE[None, :].astype(float), SEMAINE_JOURS, axis=0)
    prof[5:] *= FACTEUR_WEEKEND
    heures = np.empty(n, dtype=int)
    for j in range(SEMAINE_JOURS):
        m = jours == j
        if m.any():
            heures[m] = rng.choice(24, size=int(m.sum()), p=prof[j] / prof[j].sum())
    secondes = jours * 86400 + heures * 3600 + rng.uniform(0.0, 3600.0, n)
    return t0 + pd.to_timedelta(secondes, unit="s")


def generer_semaine():
    """Une semaine de flux d'un site tertiaire, sans étiquette : le ticket à traiter."""
    rng = np.random.default_rng(SEMAINE_SEED)
    t0 = pd.Timestamp(SEMAINE_T0)
    noms = np.array([nom for nom, _, _, _ in SEMAINE_APPAREILS])
    poids = SEMAINE_POIDS / SEMAINE_POIDS.sum()
    morceaux = []

    n_benin = SEMAINE_LIGNES - sum(plan["effectif"] for plan in PLAN_SEMAINE)
    h = _horodatages_benins(rng, n_benin, t0)
    appareils = rng.choice(noms, n_benin, p=poids)
    bloc = pd.DataFrame({"horodatage": h, "appareil": appareils,
                         "etiquette": "benin", "evenement": "trafic habituel"})
    for cle, vals in _bloc_variables(rng, n_benin, appareils, h, {}, 1.0).items():
        bloc[cle] = vals
    morceaux.append(bloc)

    for plan in PLAN_SEMAINE:
        rep = np.full(len(plan["jours"]), plan["effectif"] // len(plan["jours"]))
        rep[:plan["effectif"] % len(plan["jours"])] += 1
        h = []
        for jour, nombre in zip(plan["jours"], rep):
            depart = t0 + pd.Timedelta(days=int(jour)) + pd.Timedelta(plan["debut"])
            h.append(depart + pd.to_timedelta(
                rng.uniform(0.0, plan["duree_min"] * 60.0, int(nombre)), unit="s"))
        h = pd.to_datetime(np.concatenate(h))
        appareils = rng.choice(np.array(plan["appareils"]), len(h))
        bloc = pd.DataFrame({"horodatage": h, "appareil": appareils,
                             "etiquette": plan["etiquette"], "evenement": plan["libelle"]})
        for cle, vals in _bloc_variables(rng, len(h), appareils, h,
                                         plan["facteurs"], plan["volume"]).items():
            bloc[cle] = vals
        morceaux.append(bloc)

    df = pd.concat(morceaux, ignore_index=True)
    df = df.sort_values("horodatage", kind="mergesort").reset_index(drop=True)
    df["zone"] = df["appareil"].map(SEMAINE_ZONES)
    df.insert(0, "flux_id", np.arange(len(df)))
    vrais = df[["flux_id", "horodatage", "appareil", "etiquette", "evenement"]].copy()
    df = df.drop(columns=["etiquette", "evenement"])
    df = df[["flux_id", "horodatage", "appareil", "zone"] + VAR_SEMAINE
            + ["octets_sortants"]]
    for c in VAR_SEMAINE:
        df[c] = df[c].round(4)
    df["octets_sortants"] = df["octets_sortants"].round(1)
    return df, vrais


if __name__ == "__main__":
    import sys

    # Sans argument : tous les fichiers. Avec argument : seulement ceux demandés, par
    # exemple `python generer_donnees.py ids` pour l'exercice 1 (2 s au lieu de 25).
    viser = set(sys.argv[1:]) or {"flux", "debit", "ids", "semaine"}
    DOSSIER_DATA.mkdir(exist_ok=True)

    if "flux" in viser:
        flux, vrais = generer_flux()
        flux.to_csv(DOSSIER_DATA / "flux_iot.csv", index=False)
        only = vrais[vrais["part"] == "DStest"]
        only.to_csv(DOSSIER_DATA / "verite_test.csv", index=False)
        print(f"flux_iot.csv   : {len(flux):>6} lignes x {len(flux.columns)} colonnes")
        print(f"verite_test.csv: {len(only):>6} lignes (partie de test uniquement)")
        print("\nvariables par appareil :")
        print(flux.groupby("appareil")["part"].value_counts().unstack().to_string())
    if "debit" in viser:
        debit = generer_debit()
        debit.to_csv(DOSSIER_DATA / "debit.csv", index=False)
        print(f"debit.csv      : {len(debit):>6} lignes x {len(debit.columns)} colonnes")
    if "ids" in viser:
        ids = generer_ids()
        ids.to_csv(DOSSIER_DATA / "ids.csv", index=False)
        print(f"ids.csv        : {len(ids):>6} lignes x {len(ids.columns)} colonnes")
        print("\nids.csv — classes x parts :")
        print(pd.crosstab(ids["classe"], ids["part"]).to_string())
    if "semaine" in viser:
        semaine, vrais = generer_semaine()
        semaine.to_csv(DOSSIER_DATA / "semaine_incident.csv", index=False)
        # Pas de fichier d'etiquettes sur le disque : la simulation est notee, et un
        # fichier oublie dans data/ se telecharge aussi vite qu'un notebook. Le corrige
        # recalcule `vrais` en memory (generer_donnees.generer_semaine, graine fixe).
        print(f"semaine_incident.csv : {len(semaine):>6} lignes "
              f"x {len(semaine.columns)} colonnes")
        print(f"fenêtre : {semaine.horodatage.min()} à {semaine.horodatage.max()}")
        print("\nétiquettes cachées (ne pas distribuer) :")
        print(vrais["etiquette"].value_counts().to_string())
        print("\nvolume sortant par étiquette (Mo) :")
        v = semaine.merge(vrais[["flux_id", "etiquette"]], on="flux_id")
        print((v.groupby("etiquette")["octets_sortants"].sum() / 1e6).round(1).to_string())
