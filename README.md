# Introduction à l'IA pour la cybersécurité

Supports d'un module de Master 2 Cybersécurité : diaporama + travaux pratiques sur Jupyter.

| Élément | Chemin |
| --- | --- |
| Diaporama (43 planches) | `Introduction_IA_Cybersecurite_S2.pptx` |
| Notebook à compléter (étudiants) | `tp/TP_Introduction_IA_Cybersecurite.ipynb` |
| Corrigé exécuté (enseignant) | `tp/TP_Introduction_IA_Cybersecurite_corrige.ipynb` |
| Données, consignes et barème | `tp/README.md` |
| Figures du diaporama | `figures/` |

## Contenu

1. **Préparer le jeu** — 115 statistiques de flux, standardisation, ACP, visualisation.
2. **Régression** — ajuster une droite, lire les poids, mesurer (MAE, RMSE, R²), surajustement polynomial.
3. **Clustering non supervisé** — K-Means, choix de k, DBSCAN, silhouette, sensibilité à eps.
4. **Autoencodeur et détection d'anomalies** — reconstruction, seuil, vote glissant, FPR / rappel / délai de détection.

Le fil conducteur est l'article de Meidan et al. sur **N-BaIoT** ([arXiv:1805.03409](https://arxiv.org/abs/1805.03409)) : les données sont **simulées localement** au même format (23 statistiques × 5 fenêtres de temps, 9 appareils IoT, attaques Mirai et Bashlite) — aucune connexion réseau n'est nécessaire pour dérouler le TP.

## Démarrer

```bash
pip install -r tp/requirements.txt
jupyter lab tp/TP_Introduction_IA_Cybersecurite.ipynb
```

Les jeux de données sont déjà dans `tp/data/`. Pour les régénérer : `python tp/generer_donnees.py`.
