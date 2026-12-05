# -*- coding: utf-8 -*-
"""Reporte le texte de _fabricant/ dans les notebooks livrés sans toucher aux sorties.

Contrairement à `_construire_tp.py`, ce script ne reconstruit pas les fichiers : il aligne
cellule par cellule, remplace le texte qui a bougé, insère ou retire ce qui est apparu ou
disparu. Les sorties, images et compteurs d'exécution des corrigés sont donc conservés.
"""

import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent
sys.path.insert(0, str(RACINE / "_fabricant"))

import nbformat as nbf  # noqa: E402

from _construire_tp import CIBLES  # noqa: E402
from _spec import assembler  # noqa: E402


def texte(cell):
    src = cell["source"]
    return "".join(src) if isinstance(src, list) else src


def cle(cell):
    return texte(cell).strip()


if __name__ == "__main__":
    from difflib import SequenceMatcher

    for cible in CIBLES:
        nom = cible["nom"]
        neuf = assembler(cible["corps"], cible["mode"], cible["titre"], cible["sous_titre"],
                         cible["avertissement"])
        if not (RACINE / nom).exists():
            nbf.write(neuf, RACINE / nom)
            print(f"{nom} : créé avec {len(neuf.cells)} cellules")
            continue

        vieux = nbf.read(RACINE / nom, as_version=4)
        garde, n_rem, n_ins, n_sup = [], 0, 0, 0
        for op, i1, i2, j1, j2 in SequenceMatcher(
                None, [cle(c) for c in vieux.cells],
                [cle(c) for c in neuf.cells]).get_opcodes():
            if op == "equal":
                garde.extend(vieux.cells[i1:i2])
                continue
            if op == "replace":
                for k in range(max(i2 - i1, j2 - j1)):
                    a, b = vieux.cells[i1 + k] if i1 + k < i2 else None, neuf.cells[j1 + k]
                    if a is None:
                        garde.append(b)
                        n_ins += 1
                    else:
                        a["cell_type"], a["source"] = b["cell_type"], texte(b)
                        if b["cell_type"] == "code":
                            a["outputs"], a["execution_count"] = [], None
                        garde.append(a)
                        n_rem += 1
                continue
            if op == "insert":
                garde.extend(neuf.cells[j1:j2])
                n_ins += j2 - j1
            elif op == "delete":
                n_sup += i2 - i1
        vieux.cells = garde
        nbf.write(vieux, RACINE / nom)
        sorties = sum(len(c.get("outputs", [])) for c in vieux.cells)
        print(f"{nom} : {len(vieux.cells)} cellules · texte changé {n_rem}, insérées "
              f"{n_ins}, supprimées {n_sup} · {sorties} sorties conservées")
