# -*- coding: utf-8 -*-
"""Exécute les notebooks corrigés et réécrit leurs sorties dans le fichier.

Usage :  python _executer_corrige.py                 # les cinq
         python _executer_corrige.py 2               # l'exercice 2 seulement
         python _executer_corrige.py simulation      # la simulation seulement

Après un `_construire_tp.py` (qui perd les sorties), c'est ce script qui les remet : les
chiffres cités dans les README viennent de là, pas d'un calcul à la main.
"""

import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent
sys.path.insert(0, str(RACINE / "_fabricant"))

import nbformat as nbf  # noqa: E402
from nbclient import NotebookClient  # noqa: E402

from _construire_tp import CIBLES  # noqa: E402

if __name__ == "__main__":
    viser = set(sys.argv[1:])
    for cible in CIBLES:
        if cible["mode"] != "corrige":
            continue
        # `4` cible l'exercice 4, `simulation` la simulation : on filtre sur le nom.
        if viser and not any(v in cible["nom"] for v in viser):
            continue
        chemin = RACINE / cible["nom"]
        nb = nbf.read(chemin, as_version=4)
        client = NotebookClient(nb, timeout=900, kernel_name="python3",
                                resources={"metadata": {"path": str(RACINE)}})
        client.execute()
        nbf.write(nb, chemin)
        sorties = sum(len(c.get("outputs", [])) for c in nb.cells)
        figures = sum(1 for c in nb.cells for o in c.get("outputs", [])
                      if "image/png" in o.get("data", {}))
        print(f"{chemin.name} : exécuté · {len(nb.cells)} cellules · {sorties} sorties "
              f"· {figures} figures")
