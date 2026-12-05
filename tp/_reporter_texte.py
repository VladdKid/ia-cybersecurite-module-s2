# -*- coding: utf-8 -*-
"""Reporte le texte de _fabricant/ dans les notebooks livrés sans toucher aux sorties."""

import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent
sys.path.insert(0, str(RACINE / "_fabricant"))

import nbformat as nbf  # noqa: E402

from _construire_tp import CIBLES, SOUS_TITRE, TITRE  # noqa: E402
from _spec import assembler, ecrire  # noqa: E402


def source_unique(cell):
    src = cell["source"]
    return "".join(src) if isinstance(src, list) else src


if __name__ == "__main__":
    for cible in CIBLES:
        nom = cible["nom"]
        neuf = assembler(cible["corps"], cible["mode"], TITRE, SOUS_TITRE,
                         cible["avertissement"])
        if not (RACINE / nom).exists():
            ecrire(neuf, RACINE / nom)
            print(f"{nom} : créé avec {len(neuf.cells)} cellules")
            continue
        vieux = nbf.read(RACINE / nom, as_version=4)
        if len(neuf.cells) != len(vieux.cells):
            raise SystemExit(f"{nom} : {len(neuf.cells)} cellules attendues, "
                             f"{len(vieux.cells)} dans le fichier — corrigez à la main")
        n_md = n_code = 0
        for a, b in zip(neuf.cells, vieux.cells):
            if a["cell_type"] != b["cell_type"]:
                raise SystemExit(f"{nom} : type de cellule différent ({a['cell_type']} / "
                                 f"{b['cell_type']}) — corrigez à la main")
            texte = source_unique(a)
            if texte != source_unique(b):
                b["source"] = texte
                if b["cell_type"] == "markdown":
                    n_md += 1
                else:
                    n_code += 1
        nbf.write(vieux, RACINE / nom)
        print(f"{nom} : {len(vieux.cells)} cellules, texte changé dans "
              f"{n_md} markdown et {n_code} code — sorties conservées")
