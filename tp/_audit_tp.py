# -*- coding: utf-8 -*-
"""Contrôle les huit notebooks avant dépôt.

Usage :  python _audit_tp.py

Corrigé  : aucune sortie d'erreur, et un `[OK] exercice n` affiché pour chaque `O.verif`
           présent dans le code.
Étudiant : une cellule de plus que le corrigé (l'accroche `O.accroche_todo()`) et, sur
           chaque bloc à trous, au moins un `...` encore présent.
"""

import re
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent
sys.path.insert(0, str(RACINE / "_fabricant"))

import nbformat as nbf  # noqa: E402

from _construire_tp import CIBLES  # noqa: E402

VERIF = re.compile(r'O\.verif(?:_etape)?\("([\w.]+)"')
OK = re.compile(r"\[OK\] (?:exercice|étape) ([\w.]+)")


def sources(corps, mode):
    """Le texte des cellules de code d'un notebook, dans l'ordre, avec le drapeau exercice."""
    out = []
    for genre, contenu in corps:
        if genre == "code":
            out.append((False, contenu))
        elif genre == "code_e":
            if mode == "etudiant":
                out.append((False, contenu))
        elif genre == "code_c":
            if mode == "corrige":
                out.append((False, contenu))
        elif genre == "exo":
            out.append((True, contenu["corrig"] if mode == "corrige" else contenu["vide"]))
    return out


def _ordre(ident):
    """Trie `1.10` après `1.9`, et laisse passer les identifiants d'étape (`S2.1`)."""
    return [(0, int(p)) if p.isdigit() else (1, p) for p in ident.split(".")]


def attendu(corps):
    ids = set()
    for _, s in sources(corps, "corrige"):
        ids.update(VERIF.findall(s))
    return sorted(ids, key=_ordre)


def audit_corrige(chemin, attendu_ids):
    nb = nbf.read(chemin, as_version=4)
    codes = [c for c in nb.cells if c.cell_type == "code"]
    pb, vus = [], set()
    for c in codes:
        for o in c.get("outputs", []):
            if o.output_type == "error":
                pb.append(f"{o.ename}: {o.evalue[:80]}")
            else:
                vus.update(OK.findall("".join(o.get("text", ""))))
    figures = sum(1 for c in codes for o in c.get("outputs", [])
                  if "image/png" in o.get("data", {}))
    manquants = [i for i in attendu_ids if i not in vus]
    if manquants:
        pb.append("vérifs non validées : " + ", ".join(manquants))
    return len(nb.cells), len(codes), figures, sorted(vus, key=str), pb


def audit_etudiant(chemin, chemin_corrige, corps):
    """La version à trous doit coller à la description : mêmes cellules, trous préservés."""
    etu, cor = (nbf.read(p, as_version=4) for p in (chemin, chemin_corrige))
    pb = []
    # Le corrigé porte ses cellules réservées à l'enseignant (`code_c`) : elles
    # n'existent pas côté étudiants, qui ont en revanche l'accroche `O.accroche_todo()`.
    reservees = sum(1 for genre, _ in corps if genre == "code_c")
    if len(etu.cells) != len(cor.cells) + 1 - reservees:
        pb.append(f"{len(etu.cells)} cellules, attendu {len(cor.cells) + 1 - reservees}")
    codes = [c for c in etu.cells if c.cell_type == "code"]
    attends = sources(corps, "etudiant")
    if len(codes) != len(attends):
        pb.append(f"{len(codes)} cellules de code, attendu {len(attends)}")
    for i, ((est_exo, source), cell) in enumerate(zip(attends, codes), start=1):
        if cell.source.strip() != source.strip():
            pb.append(f"cellule de code {i} différente de la description")
        elif est_exo and "..." not in source:
            pb.append(f"cellule de code {i} : un bloc à trous sans « ... »")
    return len(etu.cells), len(codes), pb


if __name__ == "__main__":
    echecs = 0
    # CIBLES porte le corps ASSEMBLÉ (prologue, démarrage, exercices, rendu) : c'est lui que
    # le notebook écrit doit reproduire, pas la seule liste CELLULES du fabricant.
    for etu_spec, cor_spec in zip(CIBLES[0::2], CIBLES[1::2]):
        ids = attendu(etu_spec["corps"])
        nc, ncode, nfig, vus, pb = audit_corrige(RACINE / cor_spec["nom"], ids)
        etat = "OK " if not pb else "!! "
        echecs += bool(pb)
        print(f"{etat}{cor_spec['nom']:44s} cellules={nc:3d} figures={nfig:2d} "
              f"[OK] {len(vus)}/{len(ids)} : {', '.join(vus)}")
        for p in pb:
            print("      !!", p)
        nc, ncode, pb = audit_etudiant(RACINE / etu_spec["nom"], RACINE / cor_spec["nom"],
                                       etu_spec["corps"])
        etat = "OK " if not pb else "!! "
        echecs += bool(pb)
        print(f"{etat}{etu_spec['nom']:44s} cellules={nc:3d} codes={ncode:3d}")
        for p in pb:
            print("      !!", p)
    print("contrôles en échec :", echecs)
