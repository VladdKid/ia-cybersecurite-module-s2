# Travaux pratiques · Introduction de l'IA en cybersécurité

**Master Cybersecurité — séance S2 · travail en binôme · 5 h 30 · un notebook par modèle**

Ce TP est le prolongement direct du diaporama
`Introduction_IA_Cybersecurite_S2.pptx`. Il en reprend l'ordre et les équations, une par
module : la forêt qui vote, la droite, les centroïdes, le neurone. **Quatre notebooks, quatre
modèles, quatre jeux de données** — chaque notebook s'ouvre seul, s'exécute de bout en bout et
se rend seul. Le barème est identique partout : **la question, l'équation, la métrique, la
limite**.

Les données sont **simulées sur votre poste** (ou dans le runtime Colab) : aucun téléchargement,
aucune API, aucun accès réseau pendant la séance.

---

## 1. Les quatre notebooks

| notebook | modèle | équation | jeu de données | durée |
| --- | --- | --- | --- | --- |
| `exercice_1_classification.ipynb` | forêt aléatoire | `ŷ = mode{ h₁(x), …, h_T(x) }` | `data/ids.csv` | 70 min |
| `exercice_2_regression.ipynb` | droite + pipeline | `ŷ = w·x + b` | `data/debit.csv` | 60 min |
| `exercice_3_clustering.ipynb` | k-means | `min Σₖ Σ_{x∈Cₖ} ‖x − μₖ‖²` | `data/flux_iot.csv` | 70 min |
| `exercice_4_reseau.ipynb` | un neurone, puis MLP | `a = σ(Σ wᵢxᵢ + b)` | `data/ids.csv` | 80 min |

Chaque exercice existe en deux versions : le fichier **à trous** (celui que vous rendez) et
`…_corrige.ipynb`, la version complétée et exécutée, réservée à l'enseignant.

L'ordre compte. L'exercice 1 pose le vocabulaire de l'évaluation (plancher, matrice de
confusion, rappel par classe) ; l'exercice 2 introduit la perte, la MSE et le gradient —
**définis avant tout calcul**, car ils reviennent dans les deux modules suivants ; l'exercice 3
retire l'étiquette ; l'exercice 4 écrit la descente de gradient à la main pour un neurone, puis
la confie à scikit-learn pour onze variables.

## 2. Ouvrir un notebook — deux voies, un seul fichier

La cellule de démarrage **détecte où elle tourne** : sur votre poste elle lit le dossier
`data/` ; sur Colab elle récupère `outils.py` et `generer_donnees.py` depuis le dépôt et
régénère les données sur place (même graine, mêmes chiffres qu'en séance).

**Sans rien installer — Google Colab.**

| exercice | ouvrir dans Colab |
| --- | --- |
| 1 · classification | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/VladdKid/ia-cybersecurite-module-s2/blob/main/tp/exercice_1_classification.ipynb) |
| 2 · régression | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/VladdKid/ia-cybersecurite-module-s2/blob/main/tp/exercice_2_regression.ipynb) |
| 3 · clustering | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/VladdKid/ia-cybersecurite-module-s2/blob/main/tp/exercice_3_clustering.ipynb) |
| 4 · réseau de neurones | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/VladdKid/ia-cybersecurite-module-s2/blob/main/tp/exercice_4_reseau.ipynb) |

Trois choses à savoir : le disque du runtime est **éphémère** (`Fichier › Enregistrer une copie
dans Drive` avant de fermer l'onglet, sinon vos réponses sont perdues) ; les données sont
**simulées dans le runtime**, elles ne viennent d'aucun jeu publié ; si le runtime refuse l'accès
réseau, revenez en local.

**Sur votre poste.**

```bash
python -m pip install -r requirements.txt   # 1. dépendances
python generer_donnees.py                   # 2. les quatre fichiers de data/ (1 min)
jupyter lab exercice_1_classification.ipynb # 3. on commence par l'exercice 1
```

`requirements.txt` liste cinq bibliothèques connues de tous : `numpy`, `pandas`, `matplotlib`,
`scikit-learn`, `jupyterlab`. Rien ne touche TensorFlow, PyTorch ou un service en ligne. VS Code
fonctionne aussi (extension Jupyter) ; si le noyau propose plusieurs environnements, prenez celui
de l'étape 1. Vous pouvez régénérer un seul jeu : `python generer_donnees.py ids` (2 s).

## 3. Les données

| fichier | forme | contenu | utilisé par |
| --- | --- | --- | --- |
| `data/ids.csv` | 12 000 × 14 | connexions étiquetées, 5 classes déséquilibrées (benin 9 000, scan 1 200, brute_force 900, ddos_syn 700, exfiltration 200), 11 variables dont **une inutile**, découpage `APP` 8 400 / `TEST` 3 600 | exercices 1 et 4 |
| `data/debit.csv` | 600 × 8 | relevés horaires d'un débit, cible continue en Mb/h, 6 variables dont **une sans effet** | exercice 2 |
| `data/flux_iot.csv` | 27 000 × 119 | 9 objets × 3 000 flux, 23 statistiques × 5 fenêtres = 115 variables, découpage chronologique `DStrn` 18 900 / `DSopt` 2 700 / `DStest` 5 400, **aucune étiquette d'attaque sur la part d'apprentissage** | exercice 3 |
| `data/verite_test.csv` | 5 400 × 6 | les vraies étiquettes de la seule part de test | exercice 3, à la fin |

C'est une **simulation locale** dont le format imite celui des jeux de flux IoT de la
littérature (Meidan et al., arXiv:1805.03409) ; le scénario est celui de rafales d'attaque en fin
de série. Les chiffres que vous obtiendrez décrivent ce jeu simulé — ils ne prétendent décrire
aucun réseau réel. `flux_iot.csv` ne permet volontairement pas d'entraîner un classifieur : les
attaques n'existent que dans le test. C'est le pendant supervisé, `ids.csv`, qui sert aux
exercices 1 et 4, et c'est voulu : les deux notebooks comparent deux modèles **sur la même
table**.

## 4. Comment travailler

| vous faites | cela veut dire |
| --- | --- |
| `### Exercice n · ...` puis du code avec `...` | remplacez les `...`, puis exécutez |
| `[OK] exercice n` s'affiche | votre réponse est structurellement correcte |
| `À COMPLÉTER` s'affiche | il reste des `...` dans la cellule |
| `VARIABLE MANQUANTE` | rejouez la cellule de l'exercice précédent |
| une section **Questions** | insérez une cellule markdown sous la question et répondez |

Exécutez **cellule par cellule, dans l'ordre** : chaque exercice réutilise les variables de la
précédente. Les indices sont dans l'énoncé — ouvrez-les après une tentative, pas avant.

L'auto-validation vérifie que le calcul est **bien formé** (tailles, intervalles, cohérence entre
deux implémentations), pas que votre phrase est joliment tournée. Les pièges réellement notés sont
dans les réponses écrites : une métrique sans protocole, un `k` choisi sans regarder la
silhouette, un modèle présenté sans sa limite.

## 5. Ce que vous rendez

Un notebook par binôme, exécuté de bout en bout, sans cellule vide, commentaires en français,
**avec ses sorties et ses figures** (rendez le fichier `.ipynb`, pas un script exporté), plus vos
réponses écrites.

| exercice | livrables |
| --- | --- |
| 1 · classification | une matrice de confusion construite par comptage · un rappel par classe, la classe rare citée avec son chiffre · la colonne inutile : importance mesurée, puis inutilité prouvée |
| 2 · régression | MAE, RMSE, R² calculés avec numpy puis confrontés à scikit-learn · prédit contre observé et résidus, axes et titres notés · la variable inutile : son poids est lu, pas deviné |
| 3 · clustering | un `k` justifié par le coude **et** la silhouette, avec l'arbitrage écrit · trois groupes nommés d'après le tableau des moyennes · une pureté commentée — vous dites ce qu'elle ne prouve pas |
| 4 · réseau | un neurone entraîné à la main, perte décroissante et frontière tracées · un compte de paramètres : votre somme = celle de la bibliothèque · l'arbitrage forêt / réseau en deux courbes selon le nombre de lignes |

## 6. Budget de temps indicatif

| séquence | durée | où l'on traîne |
| --- | --- | --- |
| exercice 1 | 70 min | le comptage de la matrice, et la colonne `nb_requetes_ntp` |
| exercice 2 | 60 min | les trois métriques écrites à la main |
| exercice 3 | 70 min | nommer les groupes — c'est là que ça coince, et c'est le but |
| exercice 4 | 80 min | la boucle de descente du neurone, puis l'entraînement du MLP |
| **total** | **5 h 30** | réponses écrites comprises : elles se font pendant que le modèle apprend |

---

## Notes pour l'enseignant

**Régénérer les notebooks.** Le texte des exercices vit dans `_fabricant/x*.py` ; les `.ipynb`
sont des fichiers générés. La chaîne complète, dans cet ordre :

```bash
python _construire_tp.py       # réécrit les huit .ipynb, SANS leurs sorties
python _executer_corrige.py    # rejoue les quatre corrigés, sorties et figures à l'appui
python _audit_tp.py            # 0 contrôle en échec = les huit fichiers sont conformes
python _reporter_texte.py      # ne reporte que le texte : sorties et figures conservées
```

`_executer_corrige.py 4` n'exécute que l'exercice 4. `_reporter_texte.py` sert quand le corrigé a
déjà été exécuté et qu'on ne veut changer qu'une phrase ; `_construire_tp.py` repart de zéro et
**perd les sorties**, donc il est toujours suivi d'un `_executer_corrige.py`. L'audit vérifie, pour
chaque corrigé, l'absence de sortie d'erreur et la présence d'un `[OK] exercice n` par
`O.verif("n"` écrit dans le code ; pour chaque version à trous, le nombre de cellules, l'identité
du code avec la description et le maintien des `...`.

**Variante Colab.** Elle n'est plus un fichier séparé : les quatre notebooks portent un prologue
qui détecte l'environnement. Le lien `colab.research.google.com/github/...` ne fonctionne qu'après
push, et la constante `DEPOT_BRUT` du prologue doit suivre si vous déplacez le dépôt ou changez de
branche.

**Corrigés : chiffres mesurés.** Les valeurs ci-dessous sortent des notebooks exécutés tels quels
sur le jeu livré (graine `SEED = 2026`, quatre corrigés rejoués, huit notebooks audités avant
livraison) ; elles changent si vous régénérez avec une autre graine. Aucun corrigé ne contient de
trace technique : les sondes de joblib et les avis de convergence sont neutralisés dans la cellule
de démarrage, et l'énoncé de l'exercice 4 dit pourquoi.

| exercice | mesure | valeur |
| --- | --- | --- |
| 1 · classification | plancher (toujours « benin ») | 0,750 |
| | exactitude de la forêt | **0,979** |
| | rappel par classe | benin 0,993 · scan 0,997 · ddos_syn 0,943 · brute_force 0,889 · **exfiltration 0,783** |
| | précision par classe | 0,990 · 0,997 · 0,925 · 0,902 · 0,922 |
| | importances | `nb_connexions_source` 0,259 · `nb_ports_distincts` 0,176 · `nb_adresses_dest` 0,147 · `intervalle_moyen_ms` 0,131 · **`nb_requetes_ntp` 0,008** |
| | forêt à une seule variable | **0,653** — sous le plancher |
| 2 · régression | MAE · RMSE · R² | 1,02 Mb/h · 1,27 Mb/h · **0,969** |
| | poids | `variete_ip_dest` 5,586 · `nb_flux_par_min` 3,416 · `taille_moyenne_paquet` 1,940 · `regularite_intervalles` 0,630 · `ratio_sortant_entrant` 0,586 · **`nb_pays_dest` −0,029** |
| | surajustement | degré 1 : erreur de test 6,496 → degré 14 : 6,729 Mb/h (erreur d'apprentissage 6,225 → 6,166) |
| 3 · clustering | variance des deux premiers axes | 61,9 % + 13,9 % = **75,9 %** |
| | coude et silhouette | k=2 (1,23 · **0,602**) · k=3 (0,71 · 0,531) · k=4 (0,59 · 0,526) · k=5 (0,51 · 0,526) · k=6 (0,46 · 0,508) · k=7 (0,41 · 0,433) |
| | pureté de la partition retenue | **0,880** contre 0,608 pour un hasard bien réparti |
| 4 · réseau | neurone à la main (2 variables, 6 790 flux) | poids [3,966 · 0,008] · biais −3,377 · perte 0,693 → **0,0357** |
| | MLP 11 → 32 → 16 → 5 | **997 paramètres** |
| | exactitude, même table | forêt **0,979** · réseau **0,973** |
| | rappel du réseau | benin 0,988 · scan 1,000 · ddos_syn 0,919 · brute_force 0,852 · exfiltration 0,850 |
| | coût des données | forêt / réseau à 100 · 400 · 1 600 · 6 300 lignes : 0,946 / 0,921 · 0,954 / 0,953 · 0,972 / 0,967 · 0,979 / 0,974 |

**Tirez trois exploitations de ces écarts, ce sont les vraies leçons du TP.**

1. **Une métrique agrégée cache la classe rare.** 0,979 d'exactitude, et exfiltration tombe à
   0,783 sur 60 connexions de test : le rappel d'une classe coûteuse se lit classe par classe,
   jamais en moyenne.
2. **L'exactitude vient du croisement des variables, pas d'une signature.** Une forêt réduite à sa
   variable la plus importante tombe à 0,653, sous le plancher de 0,750 ; la colonne
   `nb_requetes_ntp` (0,008) est inutile dans les deux cas.
3. **L'indice maximal n'est pas la partition utile, et la profondeur se paie en données.** La
   silhouette est maximale en k = 2 (0,602) alors que les étiquettes ne se séparent vraiment
   qu'autour de k = 5 — la pureté de 0,880 est mesurée après coup, pas prouvée avant. Et le réseau
   ne rattrape la forêt que dans la mesure où on lui donne de la matière : écart +0,025 à 100
   lignes, +0,005 à 6 300.

**Variantes utiles.** `SEED` change tout le jeu (régénérez alors, et rejouez les corrigés avant de
distribuer). Dans `generer_donnees.py` : `IDS_EFFECTIFS` (déséquilibre des classes de `ids.csv`),
`FRACTION_ALERTE_BENIGNE` (pics légitimes qui font des faux positifs), `LIGNES_PAR_APPAREIL`,
`LONGUEUR_RAFALE`. Dans l'exercice 3, `k_choisi` est à la main de l'étudiant : c'est la variable
du devoir, pas une constante à corriger.

**Fichiers réservés à l'enseignant.** Tout ce qui est préfixé `_` et le dossier `_fabricant/`. Les
étudiants n'ont besoin que des huit notebooks, de `outils.py`, de `generer_donnees.py`, de `data/`
et de `requirements.txt`.

**Référence citée dans les notebooks.** E. Meidan et al., *N-BaIoT: Network-based Detection of IoT
Botnet Attacks Using Deep Autoencoders*, IEEE Pervasive Computing 13(9), 2018 —
arXiv:1805.03409 : le format des données simulées (23 statistiques × 5 fenêtres), le découpage
chronologique et le scénario des rafales. Les algorithmes eux-mêmes sont cités dans le diaporama
(Breiman 2001 ; Hartigan & Wong 1979 ; Lloyd 1982 ; Rumelhart, Hinton & Williams 1986 ; Pedregosa
et al. 2011).
