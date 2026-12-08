# Introduction à l'IA pour la cybersécurité

Supports d'un module de Master 2 Cybersécurité : un diaporama progressif, quatre travaux
pratiques sur Jupyter (un par modèle) et une simulation d'entreprise qui les assemble.
**Séance 2 sur 4 · 38 pages · 5 h 30 de TP · puis séance 3 · 3 h 30 de simulation.**

| Élément | Chemin |
| --- | --- |
| Diaporama (38 planches) | `Introduction_IA_Cybersecurite_S2.pptx` |
| Sources des figures (matplotlib) | `figures/` — `python figures/figs_a.py`, `figs_b.py`, `figs_c.py`, `figs_e.py` |
| Quatre notebooks à compléter (étudiants) | `tp/exercice_1_classification.ipynb`, `exercice_2_regression.ipynb`, `exercice_3_clustering.ipynb`, `exercice_4_reseau.ipynb` |
| Quatre corrigés exécutés (enseignant) | les mêmes, suffixés `_corrige.ipynb` |
| Simulation d'entreprise (séance S3) | `tp/simulation_incident.ipynb` et `tp/simulation_incident_corrige.ipynb` |
| Données, consignes, barème et notes de séance | `tp/README.md` |
| Générateur de données | `tp/generer_donnees.py` (graine `SEED = 2026`) |

## Le fil : une équation, puis une ligne de plus

Le diaporama monte de **sept équations vers sept modèles**, chacun annoncé par sa formule, puis
déployé en figures calculées — jamais dessinées à la main. Chaque module se termine par une fiche
d'exercice GitHub, et la séance s'arrête sur les arbitrages (coût des données, ce qu'une métrique
cache).

| module | équation | ce que la planche ajoute | exercice |
| --- | --- | --- | --- |
| 1 · Classification | `ŷ = mode{ h₁(x), …, h_T(x) }` | partir d'un rappel de la séance 1 : un arbre tranche, un vote se stabilise ; déséquilibre 75 %, matrice de confusion, rappel par classe | `tp/exercice_1_classification.ipynb` |
| 2 · Régression | `ŷ = w·x + b` | puis `E = (1/n) Σ (y − ŷ)²`, `w ← w − α·∂E/∂w`, `ŷ = w₁x + w₂x² + w₃x³` : perte, MSE, gradient **définis avant le premier calcul**, lecture des poids, surajustement | `tp/exercice_2_regression.ipynb` |
| 3 · Clustering | `min Σₖ Σ_{x∈Cₖ} ‖x − μₖ‖²` | k-means seul : affectation / centroïdes, coude et silhouette, choix de `k`, projection PCA · t-SNE | `tp/exercice_3_clustering.ipynb` |
| 4 · Deep learning | `a = σ(Σ wᵢxᵢ + b)` | un neurone, puis l'empilement 11 → 32 → 16 → 5 : passe avant, passe arrière, et le prix de la profondeur en données | `tp/exercice_4_reseau.ipynb` |

Les quatre exercices partagent le même geste : **la question, l'équation, la métrique, la
limite**. Deux modèles comparent sur la **même table** (`ids.csv`) pour l'exercice 1 et
l'exercice 4, afin que forêt contre réseau soit une mesure et pas une opinion.

## La simulation — séance S3

`tp/simulation_incident.ipynb` : les trois modèles du TP deviennent les trois capteurs d'un même
outil de réponse à incident. Le client laisse une semaine de journaux de flux **sans aucune
étiquette** et trois questions ; l'équipe construit `triage(df)`, exporte ses alertes et rédige un
rapport d'une page. Clustering pour structurer l'inconnu, classification entraînée sur le corpus
historique `ids.csv` puis transférée, régression en ligne de base prédictive dont le résidu
signale les fenêtres qui dépassent le hasard. Un cinquième axe du barème apparaît : la décision.

| étape | maillon | durée |
| --- | --- | --- |
| 0 · le ticket | périmètre et prise en charge | 15 min |
| 1 · structurer l'inconnu | clustering | 45 min |
| 2 · nommer ce qu'on a vu | classification | 50 min |
| 3 · chiffrer le volume | régression | 40 min |
| 4 · brancher et rédiger | l'outil et le rapport | 30 min |

Les étiquettes de la semaine ne sont jamais écrites sur le disque : elles sont recalculées à la
graine par une fonction réservée à l'enseignant, et la cellule de correction qui les croise avec
les alertes n'existe que dans le corrigé.

## Contenu des notebooks

1. **Classification** — 12 000 connexions, 5 classes, 11 variables ; plancher 0,750, matrice
   construite par comptage, importances, et une variable à démasquer.
2. **Régression** — 600 relevés de débit, cible continue ; MAE, RMSE, R² écrits avec numpy puis
   confrontés à scikit-learn, résidus, poids, polynômes de degré 1 à 14.
3. **Clustering** — 27 000 flux de 9 objets, 115 variables, **aucune étiquette en
   apprentissage** ; standardisation, ACP, coude + silhouette, groupes nommés, pureté mesurée à la
   fin seulement.
4. **Deep learning** — un neurone entraîné à la main (descente de gradient comprise), compte de
   paramètres, MLP sur la table de l'exercice 1, courbes d'apprentissage forêt / réseau.
5. **Simulation** — 15 000 flux sur sept jours, 12 appareils, aucune étiquette ; les trois
   familles de modèles croisées dans `triage(df)`, un export d'alertes et un rapport d'une page.

## Démarrer

**Sans rien installer — Google Colab.** Un seul fichier sert de version locale et de version
Colab : la cellule de démarrage détecte l'environnement, récupère `outils.py` et
`generer_donnees.py` depuis ce dépôt et **régénère les données dans le runtime**.

| exercice | ouvrir dans Colab |
| --- | --- |
| 1 · classification | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/VladdKid/ia-cybersecurite-module-s2/blob/main/tp/exercice_1_classification.ipynb) |
| 2 · régression | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/VladdKid/ia-cybersecurite-module-s2/blob/main/tp/exercice_2_regression.ipynb) |
| 3 · clustering | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/VladdKid/ia-cybersecurite-module-s2/blob/main/tp/exercice_3_clustering.ipynb) |
| 4 · réseau | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/VladdKid/ia-cybersecurite-module-s2/blob/main/tp/exercice_4_reseau.ipynb) |
| simulation (séance S3) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/VladdKid/ia-cybersecurite-module-s2/blob/main/tp/simulation_incident.ipynb) |

**Sur votre poste.**

```bash
pip install -r tp/requirements.txt
python tp/generer_donnees.py          # déjà fait : data/ est livré
jupyter lab tp/exercice_1_classification.ipynb
```

Cinq bibliothèques, aucune dépendance réseau au runtime : `numpy`, `pandas`, `matplotlib`,
`scikit-learn`, `jupyterlab`. Pas de TensorFlow, pas de PyTorch, pas d'API externe. Les jeux sont
dans `tp/data/`.

## Données et hypothèses

Tout est **simulé localement** par `tp/generer_donnees.py` (graine 2026). Le format imite celui
des mesures de flux IoT de la littérature — 23 statistiques relevées sur 5 fenêtres de temps,
découpage chronologique `DStrn` / `DSopt` / `DStest` (Meidan et al., arXiv:1805.03409) — et le
scénario reprend des rafales de type Mirai et Bashlite en fin de série. Les chiffres affichés
décrivent ce jeu simulé : ils ne reproduisent aucune mesure réelle et ne remplacent pas un jeu
publié.

La semaine d'incident (`tp/data/semaine_incident.csv`, 15 000 × 16) est le seul jeu livré **sans
fichier de vérité** : ses onze variables sont celles d'`ids.csv`, ce qui rend le transfert du
classifieur légitime, mais ses étiquettes ne sont jamais écrites sur le disque — elles sont
recalculées à la graine par une fonction réservée à l'enseignant.

## Références

Uniquement des articles, rattachés à l'équation qu'ils introduisent (page « Références » du
diaporama) : L. Breiman, *Random Forests*, Machine Learning 45(1):5–32, 2001 · J. A. Hartigan &
M. A. Wong, *Algorithm AS 136: A K-Means Clustering Algorithm*, Applied Statistics 28(1):100–108,
1979 · S. P. Lloyd, *Least Squares Quantization in PCM*, IEEE TIT 28(2):129–137, 1982 ·
D. E. Rumelhart, G. E. Hinton & R. J. Williams, *Learning Representations by Back-Propagating
Errors*, Nature 323:533–536, 1986 · J. Davis & M. Goadrich, *The Relationship Between
Precision-Recall and ROC Curves*, ICML 2006 · L. van der Maaten & G. Hinton, *Visualizing Data
using t-SNE*, JMLR 9:2579–2605, 2008 · R. Chalapathy & S. Chawla, *Deep Learning for Anomaly
Detection: A Survey*, arXiv:1901.03407, 2019 · M. Sarker, *Deep Learning: A Comprehensive
Overview…*, arXiv:1808.00845, 2021 · I. Goodfellow, J. Shlens & C. Szegedy, *Explaining and
Harnessing Adversarial Examples*, arXiv:1412.6806, 2014 · E. Meidan et al., *N-BaIoT*,
arXiv:1805.03409, 2018 · F. Pedregosa et al., *Scikit-learn: Machine Learning in Python*,
JMLR 12:2825–2830, 2011.

## Figures

`figures/figs_a.py` (couverture et modules 1–2), `figs_b.py` (module 3), `figs_c.py` (module 4),
`figs_e.py` (forêt, déséquilibre, matrice, coût des données) — 26 planches montées, toutes
calculées avec numpy, pandas et scikit-learn sur les jeux simulés. `figs_d.py` conserve les
planches de l'ancien module « analyse d'article », retiré de la séance ; `figures/check.py`
recontrôle les chiffres reportés dans le diaporama. Les valeurs chiffrées du module 4 sont dans
`figures/chiffres_forrest.json`.
