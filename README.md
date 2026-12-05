# Introduction à l'IA pour la cybersécurité

Supports d'un module de Master 2 Cybersécurité : diaporama + travaux pratiques sur Jupyter.

| Élément | Chemin |
| --- | --- |
| Diaporama (43 planches) | `Introduction_IA_Cybersecurite_S2.pptx` |
| Sources des figures (matplotlib) | `figures/` — `python figures/figs_a.py`, `figs_b.py`, `figs_c.py`, `figs_d.py` |
| Notebook à compléter (étudiants) | `tp/TP_Introduction_IA_Cybersecurite.ipynb` |
| Variante Google Colab (sans installation) | `tp/TP_Introduction_IA_Cybersecurite_colab.ipynb` — [ouvrir dans Colab](https://colab.research.google.com/github/VladdKid/ia-cybersecurite-module-s2/blob/main/tp/TP_Introduction_IA_Cybersecurite_colab.ipynb) |
| Corrigé exécuté (enseignant) | `tp/TP_Introduction_IA_Cybersecurite_corrige.ipynb` |
| Données, consignes et barème | `tp/README.md` |
| Figures du diaporama | `figures/` |

## Contenu

1. **Préparer le jeu** — 115 statistiques de flux, standardisation, ACP, visualisation.
2. **Régression** — ajuster une droite, lire les poids, mesurer (MAE, RMSE, R²), surajustement polynomial.
3. **Clustering non supervisé** — K-Means, choix de k, DBSCAN, silhouette, sensibilité à eps.
4. **Autoencodeur et détection d'anomalies** — reconstruction, seuil, vote glissant, FPR / rappel / délai de détection.

Le diaporama monte de sept équations vers sept modèles (régression, clustering, un neurone puis son empilement, autoencodeur) et s'arrête sur l'analyse d'un article court : Berg & Forsberg, *Identifying DNS-tunneled traffic with predictive models* ([arXiv:1906.11246](https://arxiv.org/abs/1906.11246)).

Le TP reprend le **geste** de cet article — quelques variables choisies à la main, des
métriques par classe, l'aveu des ratés — et y ajoute celui du détecteur non supervisé :
apprendre sur le **normal seul**, régler un seuil, mesurer ce que le seuil coûte. Les
données sont **simulées localement** au format des mesures IoT de flux (23 statistiques ×
5 fenêtres de temps, 9 appareils, attaques de type Mirai et Bashlite ; scénario inspiré de
Meidan et al., [arXiv:1805.03409](https://arxiv.org/abs/1805.03409)) — aucune connexion
réseau n'est nécessaire pour dérouler le TP.

## Démarrer

**Sans rien installer — Google Colab.**
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/VladdKid/ia-cybersecurite-module-s2/blob/main/tp/TP_Introduction_IA_Cybersecurite_colab.ipynb)
La première cellule récupère `outils.py` et `generer_donnees.py` depuis ce dépôt, puis
**régénère les données dans le runtime** : rien n'est importé d'un jeu publié, et le TP se
déroule tel quel. Le disque de Colab est éphémère — enregistrez une copie sur votre Drive.

**Sur votre poste.**

```bash
pip install -r tp/requirements.txt
jupyter lab tp/TP_Introduction_IA_Cybersecurite.ipynb
```

Les jeux de données sont déjà dans `tp/data/`. Pour les régénérer : `python tp/generer_donnees.py`.
