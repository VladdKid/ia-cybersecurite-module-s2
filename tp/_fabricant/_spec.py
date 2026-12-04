# -*- coding: utf-8 -*-
"""Langage de description des cellules du TP (réservé à l'enseignant).

Le même texte sert à fabriquer le notebook des étudiants (avec les trous) et le
corrigé (avec le code). Modifier une consigne ici change les deux fichiers.
"""


def md(texte):
    return ("md", texte.strip("\n"))


def code(texte):
    return ("code", texte.strip("\n"))


def code_etudiant(texte):
    """Cellule émise seulement dans la version à trous (accroche « à compléter »)."""
    return ("code_e", texte.strip("\n"))


def exo(numero, titre, enonce, rendu, indice, vide, corrig):
    """Une cellule d'exercice : l'énoncé en markdown, le code à trous ou complété."""
    bloc_md = (
        f"### Exercice {numero} · {titre}\n\n{enonce.strip()}\n\n"
        f"> **Indice.** {indice.strip()}\n\n*À obtenir :* {rendu.strip()}"
    )
    return ("exo", dict(md=bloc_md, vide=vide.strip("\n"), corrig=corrig.strip("\n")))


def questions(titre, items, consigne=""):
    """Un encadré de questions à traiter par écrit, dans le markdown du notebook."""
    lignes = [f"### {titre}", ""]
    lignes += [f"{i + 1}. {q}" for i, q in enumerate(items)]
    if consigne:
        lignes += ["", f"*{consigne}*"]
    return md("\n".join(lignes))


def assembler(cellules, mode, titre, sous_titre, avertissement):
    """Transforme la liste de cellules en notebook nbformat.

    mode = "etudiant" : les exercices sont laissés à trous.
    mode = "corrige"  : les exercices sont complétés.
    """
    import nbformat as nbf

    nb = nbf.v4.new_notebook()
    nb.metadata.update({
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3"},
    })
    entete = (f"{titre}\n\n{sous_titre}\n\n{avertissement}")
    nb.cells.append(nbf.v4.new_markdown_cell(entete))
    for genre, corps in cellules:
        if genre == "md":
            nb.cells.append(nbf.v4.new_markdown_cell(corps))
        elif genre == "code":
            nb.cells.append(nbf.v4.new_code_cell(corps))
        elif genre == "code_e":
            if mode != "etudiant":
                continue
            nb.cells.append(nbf.v4.new_code_cell(corps))
        else:
            nb.cells.append(nbf.v4.new_markdown_cell(corps["md"]))
            source = corps["corrig"] if mode == "corrige" else corps["vide"]
            nb.cells.append(nbf.v4.new_code_cell(source))
    return nb


def ecrire(nb, chemin):
    import nbformat as nbf

    nbf.write(nb, str(chemin))
    print(f"{chemin.name} : {len(nb.cells)} cellules")
