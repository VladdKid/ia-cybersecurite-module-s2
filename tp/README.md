# Travaux pratiques · Introduction de l'IA en cybersécurité

**Master Cybersecurité — séance S2 · travail en binôme · 2 h 30**

Ce TP est le prolongement direct du diaporama
`Introduction_IA_Cybersecurite_S2.pptx`. Vous y retrouvez les quatre modules dans le
même ordre : régression, clustering non supervisé, réseaux de neurones, puis la chaîne de
détection. L'article analysé en cours (Berg & Forsberg, arXiv:1906.11246) fournit le geste
méthodologique — quelques variables choisies à la main, des métriques par classe, l'aveu
des ratés ; la partie 3 y ajoute celui du détecteur non supervisé, un modèle entraîné sur
le **normal seul** et un seuil. Ici, le trafic n'est plus du DNS mais des flux d'appareils
simulés.

Le fichier de travail est **`TP_Introduction_IA_Cybersecurite.ipynb`**. Ouvrez-le,
exécutez-le cellule par cellule, complétez les exercices.

---

## 1. Installer (5 min, une seule fois)

Prérequis : Python 3.10 ou plus récent, et le dossier `data/` déjà généré par le
formateur (sinon, étape 2).

```bash
python -m pip install -r requirements.txt
```

Le fichier `requirements.txt` liste seulement quatre bibliothèques connues de tous :
`numpy`, `pandas`, `matplotlib`, `scikit-learn`, plus `jupyter` pour l'interface. Rien
ne touche TensorFlow, PyTorch ou un service en ligne. **Aucun accès réseau n'est
nécessaire pendant la séance** : pas de téléchargement de données, pas d'API.

### Étape 1 à 3 remplacées par Colab (aucune installation)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/VladdKid/ia-cybersecurite-module-s2/blob/main/tp/TP_Introduction_IA_Cybersecurite_colab.ipynb)

Ouvrez **`TP_Introduction_IA_Cybersecurite_colab.ipynb`** dans Colab et lancez sa première
cellule : elle récupère `outils.py` et `generer_donnees.py` depuis le dépôt, régénère
`data/` dans le runtime (même graine, mêmes chiffres qu'en séance), et le reste du notebook
se déroule comme sur votre poste.

Trois choses à savoir :

- le disque du runtime est **éphémère** : fermez l'onglet, les données et les sorties
  disparaissent — `Fichier › Enregistrer une copie dans Drive` avant de quitter ;
- les données sont **simulées dans le runtime**, elles ne viennent d'aucun jeu publié ;
- si le runtime refuse l'accès réseau, revenez en local (étapes 1 à 3 ci-dessous).

## 2. Générer les données (1 min)

```bash
python generer_donnees.py
```

Le script écrit trois fichiers dans `data/`. C'est une **simulation locale**, pas un jeu
publié : le format suit les mesures de flux IoT de la littérature (23 statistiques × 5
fenêtres = 115 variables par flux, 9 appareils, découpage chronologique `DStrn` / `DSopt` /
`DStest` — Meidan et al., arXiv:1805.03409), le scénario est celui de rafales DDoS en fin
de série. Les chiffres que vous obtiendrez décrivent ce jeu simulé ; ils ne remplacent ni
ceux de l'article analysé en cours, ni une capture réelle.

## 3. Démarrer le notebook

```bash
jupyter lab TP_Introduction_IA_Cybersecurite.ipynb
```

VS Code fonctionne aussi (extension Jupyter). Si le noyau propose plusieurs
environnements, prenez celui où vous avez installé les bibliothèques de l'étape 1. Vous
avez ouvert la variante Colab ? passez directement à la partie 0 du notebook.

## 4. Comment travailler

| vous faites | cela veut dire |
| --- | --- |
| `### Exercice 0.1 · ...` puis du code avec `...` | remplacez les `...`, puis exécutez |
| `[OK] exercice 0.1` s'affiche | votre réponse est structurellement correcte |
| `À COMPLÉTER` s'affiche | il reste des `...` dans la cellule |
| `VARIABLE MANQUANTE` | rejouez la cellule de l'exercice précédent |
| une section **Questions** | insérez une cellule markdown sous la question et répondez |

L'auto-validation vérifie que le calcul est **bien formé** (tailles, intervalles,
cohérence entre deux implémentations), pas que votre phrase est joliment tournée. Les
pièges réellement notés sont dans les réponses écrites : une métrique sans protocole, un
seuil présenté comme un résultat, un groupe nommé sans avoir regardé les moyennes.

## 5. Ce que vous rendez

Un notebook par binôme, exécuté de bout en bout, sans cellule vide, commentaires en
français. Les sorties comptent : rendez le fichier `.ipynb` avec ses graphiques, pas un
script exporté.

| partie | livrable |
| --- | --- |
| 0 · préparer | un nuage de points et une phrase, la proportion de variation perdue |
| 1 · régression | MAE, RMSE, R² + prédit contre observé + résidus + la variable inutile |
| 2 · clustering | un k justifié, trois groupes nommés, deux valeurs d'eps comparées |
| 3 · autoencodeur | un FPR, un délai, une limite assumée |

Pour chaque modèle, la même chaîne de bout en bout : **la question, l'équation, la
métrique, la limite**. C'est aussi la structure des diapositives.

## 6. Budget de temps indicatif

| partie | durée | où l'on traîne |
| --- | --- | --- |
| 0 | 20 min | le `groupby` et le vocabulaire des parts |
| 1 | 30 min | les trois métriques écrites à la main |
| 2 | 40 min | nommer les groupes — c'est là que ça coince, et c'est le but |
| 3 | 50 min | l'entraînement (environ 3 s par appareil) et le vote |
| réponses écrites | 10 min | à faire pendant que le réseau apprend |

---

## Notes pour l'enseignant

**Régénérer les notebooks.** Le texte des exercices vit dans `_fabricant/p*.py`. La même
source produit les trois fichiers — à trous, corrigé, variante Colab :

```bash
python _construire_tp.py        # réécrit les trois .ipynb, SANS leurs sorties
python _reporter_texte.py       # ne reporte que le texte, sorties et figures conservées
```

`_reporter_texte.py` sert quand le corrigé a déjà été exécuté : il remplace le texte des
cellules sans effacer les sorties, et crée au passage un notebook manquant.
`_construire_tp.py` repart de zéro et perd les sorties.

**Variante Colab.** `TP_Introduction_IA_Cybersecurite_colab.ipynb` n'est que le notebook
à trous précédé de quatre cellules de préparation (`PROLOGUE_COLAB` dans
`_construire_tp.py`) : il télécharge `outils.py` et `generer_donnees.py` depuis la branche
`main` de ce dépôt et régénère `data/` dans le runtime. Si vous déplacez le dépôt ou
changez de branche, modifiez la constante `DEPOT` du prologue. Le lien
`colab.research.google.com/github/...` ne fonctionne qu'après push.

**Corrigé.** `TP_Introduction_IA_Cybersecurite_corrige.ipynb` est exécuté en entier,
sorties et figures comprises. Les chiffres ci-dessous sont ceux mesurés sur le jeu livré
(graine `SEED = 2026`, notebook rejoué avant livraison) :

| endroit | valeur mesurée |
| --- | --- |
| jeu de données | 27 000 flux · 119 colonnes · 9 appareils · 3 000 flux chacun |
| régression | MAE 1,02 Mb/h · RMSE 1,27 Mb/h · R² 0,969 · variable inutile `nb_pays_dest` (poids −0,029) |
| polynomial | degré 1 : erreur de test 6,50 → degré 14 : 6,73 Mb/h |
| choix de k | silhouette maximale en k = 2 (0,602) ; k = 3, 4, 5 se tiennent (0,531, 0,526, 0,526) |
| DBSCAN | eps 0,2 → 12 clusters, 20,6 % de bruit ; eps 0,6 → 3 clusters, 3,3 % |
| anomalies | 536 flux sur 5 400 au-dessus du 97ᵉ percentile de distance au centroïde |
| autoencodeur | 16 964 paramètres · `tr* = 2,84` · 167 flux sur 600 au-dessus du seuil |
| vote ws = 7 | 89 alertes · FPR 0 % après vote, 0,48 % au seuil brut |
| reconnaissance | `mirai-syn` 35,6 %, `mirai-ack` 63,3 % après vote (96,7 % et 100 % au seuil brut) · délai 2 138 ms et 4 343 ms |
| concurrent | Isolation Forest : FPR 2,38 %, reconnaissance 100 % |

Tirez trois exploitations de ces écarts, ce sont les vraies leçons du TP :

1. La **silhouette préfère k = 2** alors que les types d'appareils ne se séparent
   vraiment qu'autour de k = 5. L'indice maximal n'est pas la partition utile.
2. Le **vote ws = 7 divise par trois la reconnaissance** sur l'attaque la plus lente.
   Le calme de la salle de contrôle est payé en délais, pas en gratuit.
3. **Isolation Forest fait mieux que l'autoencodeur** sur ce jeu, avec deux fois plus de
   faux positifs. Rien ne dit qu'un réseau profond est le bon choix — c'est exactement la
   diapositive « la profondeur se paie en données ».

**Variantes utiles.** `APPAREIL` dans la partie 3 (quatre appareils attaqués :
`camera-1`, `camera-2`, `thermostat`, `imprimante-etage`), `LONGUEUR_RAFALE` et
`FRACTION_ALERTE_BENIGNE` dans `generer_donnees.py`, et `SEED` pour un jeu différent par
binôme. Si vous changez `SEED`, régénérez et rejouez le corrigé avant de distribuer.

**Fichiers de vérification.** `_sonde.py` et `_sonde2.py` recontrôlent le jeu simulé
(nombre de clusters, ordre de grandeur des erreurs de reconstruction, concurrents) après
une modification du générateur. Les fichiers préfixés `_` et le dossier `_fabricant/`
sont réservés à l'enseignant ; les étudiants n'ont besoin que des notebooks, de
`outils.py`, de `generer_donnees.py`, de `data/` et de `requirements.txt`.

**Références citées dans le TP.** Seulement des articles, vérifiés à la source :
A. Berg & D. Forsberg, *Identifying DNS-tunneled traffic with predictive models*,
arXiv:1906.11246, 2019 — l'article analysé en cours, dont le TP reprend la démarche
(quelques variables choisies à la main, des métriques par classe, l'aveu des ratés) ;
E. Meidan et al., *N-BaIoT: Network-based Detection of IoT Botnet Attacks Using Deep
Autoencoders*, IEEE Pervasive Computing 13(9), 2018 — arXiv:1805.03409 — le format des
données simulées, le scénario des rafales, et l'idée d'un autoencodeur entraîné sur le
seul trafic normal.
