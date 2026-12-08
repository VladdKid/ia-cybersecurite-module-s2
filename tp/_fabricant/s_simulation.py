# -*- coding: utf-8 -*-
"""Simulation — « Sentinelle · dossier Les Atriers ».

Cinquième notebook du module : plus un exercice par modèle, mais un dossier à traiter.
Le binôme tient une équipe de réponse à incident d'un prestataire SOC ; le client laisse
une semaine de journaux de flux et trois questions. Les trois modèles du TP deviennent
trois maillons d'un même outil : le clustering ouvre l'inconnu, la classification le
nomme, la régression le chiffre.

Le fichier reçu des étudiants ne contient AUCUNE étiquette : c'est la différence avec
l'exercice 1, et tout le scénario en découle. Les étiquettes réelles ne sont recalculées
que dans le corrigé, par `generer_donnees.generer_semaine()`.
"""

from _spec import carte, code, code_corrige, code_etudiant, etape, md, questions

CELLULES = [
    # ---------------------------------------------------------------- plateau
    md("""
## 0 · Le plateau

Vous êtes **équipe de réponse à incident** chez Sentinelle, un prestataire qui explore le
trafic réseau de clients qui n'ont pas d'équipe sécurité en interne. Votre binôme tient
deux rôles, et vous les échangez à chaque étape :

| rôle | à la manette | au carnet |
| --- | --- | --- |
| **A · analyste détection** | écrit et exécute le code des modèles | note les chiffres au fil de l'eau |
| **B · répondant à incident** | décide, formule, écrit les réponses | chronomètre les cartes événement |

Ce que vous rendez n'est pas une suite de résultats : c'est **un outil** — une fonction
`triage(df)` qui, à une table de flux, rend une liste d'alertes triée — et **un rapport**
d'une page qui répond aux trois questions du client. Un modèle sans décision ne se rend
pas ; une décision sans modèle ne se défend pas.

**Le contrat (SLA) que vous signez avec le client :**

| engagement | valeur |
| --- | --- |
| qualification automatique rendue sous | 4 h |
| alertes laissant un analyste humain perplexe, par jour, au plus | 300 |
| volumétrie fuiteuse annoncée avec | une marge, jamais un nombre sec |
| durée de conservation des journaux de flux | 12 mois maximum, finalité preuve |

**Minutage de la séance (3 h 30, pauses comprises).** Les cartes événement s'ouvrent à
l'heure dite, pas quand vous les voyez.

| étape | maillon | durée | carte à ouvrir |
| --- | --- | --- | --- |
| 0 · le ticket | prise de charge | 15 min | — |
| 1 · structurer l'inconnu | clustering | 45 min | T+35 |
| 2 · nommer ce qu'on a vu | classification | 50 min | T+85 |
| 3 · chiffrer le volume | régression | 40 min | T+120 |
| 4 · brancher et rédiger | l'outil | 30 min | T+165 |
| restitution | 4 binômes × 4 min | 10 min | — |

Le barème reste celui du module — **la question, l'équation, la métrique, la limite** — et
porte un cinquième axe, celui qui n'existait pas en TP : **la décision**. Ce que vous
écrivez au client, à quelle heure, et avec quelle incertitude.
"""),

    md("""
### 0.1 · Le ticket

> **CLIENT** Les Atriers (siège administratif et ateliers, 380 postes, 210 objets connectés)
> **SÉVÉRITÉ** en cours d'évaluation · **OUVERT** lundi 20 avril, 08:12 · **RÉFÉRENCE** SENT-0413
>
> « Depuis dimanche matin la liaison montante du site est saturée par intermittence et deux
> caméras de parking ont redémarré seules. Notre antivirus n'a rien signalé la semaine
> dernière. Vous avez la semaine du 13 au 19 avril en journaux de flux, c'est tout ce qu'on
> peut vous donner. Dites-nous **ce qui s'est passé, sur quels équipements, et combien de
> données sont sorties**. »

Ce que le ticket ne dit pas, et que vous allez devoir établir : le nombre d'incidents
réellement distincts, leur calendrier, et si le pic de dimanche est une cause ou un
symptôme. Vous ne savez pas non plus **quelles variables porteraient l'affaire** — personne
n'a étiqueté ces journaux.
"""),

    code("""
semaine, VARS = O.charger_semaine()
historique, VARS_IDS = O.charger_ids()
NOMS = sorted(historique.classe.unique())

print(f"semaine      : {len(semaine):>6} flux x {len(semaine.columns)} colonnes")
print(f"historique   : {len(historique):>6} connexions etiquetees, classes {NOMS}")
print(f"variables    : {len(VARS)} communes aux deux tables")
assert VARS == VARS_IDS, "les deux tables n'ont plus les memes variables"
"""),

    md("""
### 0.2 · Ce que contient la semaine

| colonne | rôle |
| --- | --- |
| `flux_id` | identifiant d'un flux, la seule clé stable entre deux tables |
| `horodatage` | du lundi 13 avril 00:00 au dimanche 19 avril 23:59 |
| `appareil`, `zone` | l'émetteur (12) et son segment réseau (5) |
| les 11 variables | les mêmes que `ids.csv` : un classifieur du TP s'y transpose tel quel |
| `octets_sortants` | octets émis par le flux — la cible de l'étape 3, à ne jamais mettre en variable |

Il n'y a **pas de colonne d'étiquette**. C'est la seule différence de matériau avec
l'exercice 1, et elle commandera toute la séance : on ne peut pas commencer par
« entraîner un détecteur », faute de réponse.
"""),

    etape("S0", "Prise de ticket", """
Avant tout modèle : posez le périmètre. Comptez les flux, encadrez la période, relevez le
nombre d'appareils et de zones, et vérifiez explicitement qu'aucune étiquette ne traîne
dans la table. Ce dernier point n'est pas une formalité : un analyste qui croit voir une
classe là où il n'y en a pas produit un faux rapport.
""", """
`n_flux` un entier, `premier_jour` et `dernier_jour` deux dates, `sans_etiquette` un booléen
à `True`.
""", """
`semaine.horodatage.min().normalize()` rabaisse au jour le plus ancien. Pour la vérification
d'absence, testez que la table ne porte aucune des colonnes `etiquette`, `classe`, `label`,
`attaque`.
""", """
n_flux = ...
premier_jour = ...
dernier_jour = ...
nb_appareils = ...
sans_etiquette = ...

O.verif_etape("S0", n_flux == 15000 and sans_etiquette
        and (dernier_jour - premier_jour).days == 6 and nb_appareils == 12,
        "15 000 flux sur sept jours, douze appareils, aucune colonne d'étiquette",
        f"{n_flux} flux, {nb_appareils} appareils, etiquettes absentes : {sans_etiquette}")
print(f"perimetre retenu : {n_flux} flux du {premier_jour.date()} au {dernier_jour.date()}")
print(semaine.groupby("zone").appareil.nunique().to_string())
""", """
n_flux = len(semaine)
premier_jour = semaine.horodatage.min().normalize()
dernier_jour = semaine.horodatage.max().normalize()
nb_appareils = semaine.appareil.nunique()
sans_etiquette = not any(c in semaine.columns for c in ("etiquette", "classe", "label", "attaque"))

O.verif_etape("S0", n_flux == 15000 and sans_etiquette
        and (dernier_jour - premier_jour).days == 6 and nb_appareils == 12,
        "15 000 flux sur sept jours, douze appareils, aucune colonne d'étiquette",
        f"{n_flux} flux, {nb_appareils} appareils, etiquettes absentes : {sans_etiquette}")
print(f"perimetre retenu : {n_flux} flux du {premier_jour.date()} au {dernier_jour.date()}")
print(semaine.groupby("zone").appareil.nunique().to_string())
"""),

    questions("""
Note de prise en charge (réponse écrite, trois lignes suffisent)
""", [
        "Reformulez le problème en une phrase qui ne contienne pas le mot « attaque ».",
        "Que ne pouvez-vous pas établir avec la seule table reçue, et qui vous serait "
        "indispensable ?",
        "Le client écrit « notre antivirus n'a rien signalé ». Que vaut cette phrase comme "
        "élément de preuve, et que répondriez-vous si votre outil ne trouve rien non plus ?",
    ], "Écrivez dans une cellule markdown insérée ici. C'est la première ligne du rapport."),

    # ------------------------------------------------------- etape 1 clustering
    md("""
## Étape 1 · Structurer l'inconnu (45 min) · clustering

Le matériau ne permet pas d'entraîner un détecteur : il n'a pas de `y`. Le seul geste
possible est non supervisé — chercher une structure dans les seules variables, et voir où
poser le doigt.

$$J=\\sum_{k}\\sum_{x\\in C_k}\\lVert x-\\mu_k\\rVert^2$$

C'est l'inertie de l'exercice 3, et elle reste le seul critère interne de k-means. Ce qui
change, c'est l'usage : en TP vous cherchiez une partition défendable ; ici vous cherchez
**une liste courte à lire avant les autres**. La question n'est plus « ces groupes sont-ils
beaux ? » mais « si je ne dois ouvrir que 200 flux sur 15 000, lesquels ? ».

**Sur la fuite de données.** La règle absolue de l'exercice 3 — ne jamais ajuster le
réducteur sur la part de test — protégeait une évaluation *supervisée*. Ici il n'y a pas
d'étiquette à protéger : vous pouvez ajuster sur la semaine entière, à la condition de
l'écrire. Une règle qui change de sens selon le protocole, ça se justifie, ça ne
s'oublie pas.
"""),

    etape("S1.1", "Réduire et projeter", """
Standardisez les onze variables, puis projetez le résultat dans le plan des deux premières
composantes principales. Pas de `octets_sortants` dans les variables : elle est dans
`VARS`, vérifiez.
""", """
`X` une matrice de `len(semaine)` lignes et 11 colonnes, centrées réduites ; `Y` le nuage
en deux dimensions.
""", """
`O.scaler()` puis `.fit_transform` ; `O.pca2d(X)` renvoie `(Y, proportions)`. Gardez
`reducteur` en mémoire : l'étape 4 s'en sert pour traiter une autre table sans recalculer
les moyennes.
""", """
reducteur = O.scaler().fit(semaine[VARS])
X = ...
Y, proportions = ...

O.verif_etape("S1.1", X.shape == (len(semaine), len(VARS))
        and abs(X.mean(axis=0)).max() < 1e-6 and Y.shape == (len(semaine), 2)
        and "octets_sortants" not in VARS,
        "15 000 lignes de 11 variables reduites, et un nuage en 2D",
        f"{X.shape}, {Y.shape}, moyenne max {abs(X.mean(axis=0)).max():.2e}")
print(f"variance portee par les deux axes : {proportions.sum():.1%}")
print(f"volume moyen d'un flux : {semaine.octets_sortants.mean() / 1000:.1f} ko")
""", """
reducteur = O.scaler().fit(semaine[VARS])
X = reducteur.transform(semaine[VARS])
Y, proportions = O.pca2d(X)

O.verif_etape("S1.1", X.shape == (len(semaine), len(VARS))
        and abs(X.mean(axis=0)).max() < 1e-6 and Y.shape == (len(semaine), 2)
        and "octets_sortants" not in VARS,
        "15 000 lignes de 11 variables reduites, et un nuage en 2D",
        f"{X.shape}, {Y.shape}, moyenne max {abs(X.mean(axis=0)).max():.2e}")
print(f"variance portee par les deux axes : {proportions.sum():.1%}")
print(f"volume moyen d'un flux : {semaine.octets_sortants.mean() / 1000:.1f} ko")
"""),

    code("""
# Deux lectures du même nuage : la structure déclarée (zone) et la structure subie (l'heure).
tranches = (semaine.horodatage.dt.hour // 6) * 6
fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.2))
O.nuage(axes[0], Y, semaine.zone, sous=10, taille=7)
axes[0].set_title("colorie par zone reseau")
O.nuage(axes[1], Y, tranches, sous=10, taille=7)
axes[1].set_title("colorie par tranche de six heures")
fig.suptitle("Étape 1 · la semaine vue de haut, sans aucune étiquette", y=1.03)
plt.tight_layout()
plt.show()
"""),

    md("""
### 1.2 · Combien de groupes, et qui le dit

Deux critères, deux réponses différentes, et c'est normal :

$$\\text{coude : } k \\mapsto J_k \\qquad\\qquad s(i)=\\frac{b(i)-a(i)}{\\max(a(i),\\,b(i))}$$

Le coude regarde la **quantité d'inertie** qu'un groupe de plus rachète ; la silhouette
regarde la **netteté** de la frontière. Rien dans l'un ni dans l'autre ne dit si le groupe
intéresse la sécurité. Un groupe peut être parfait et inutile — c'est même le cas général
d'une partition dominée par le rythme jour/nuit d'un site.
"""),

    etape("S1.2", "Coude et silhouette", """
Pour `k` de 2 à 8, ajustez k-means sur `X` et relevez inertie et silhouette. La silhouette
se calcule sur un échantillon : 15 000 points, c'est 225 millions de paires, et la séance
n'y passerait pas.
""", """
`inerties` et `silhouettes` : deux listes de 7 valeurs, l'inertie strictement décroissante.
""", """
`KMeans(n_clusters=k, n_init=10, random_state=0).fit(X)` puis `km.inertia_` ;
`silhouette_score(chantillon, km.predict(chantillon))` avec `chantillon = X[::5]`.
`random_state` fixed : deux binômes doivent obtenir le même chiffre, sinon le débat est vain.
""", """
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

chantillon = X[::5]
inerties, silhouettes, k_testes = [], [], range(2, 9)
for k in k_testes:
    km_k = ...
    inerties.append(...)
    silhouettes.append(...)

O.verif_etape("S1.2", len(inerties) == 7 and all(inerties[i] > inerties[i + 1] for i in range(6))
        and len(silhouettes) == 7 and max(silhouettes) > 0,
        "sept inerties decroissantes et sept silhouettes",
        f"{[round(v / 1e3, 1) for v in inerties]}")
for k, j, s in zip(k_testes, inerties, silhouettes):
    print(f"k={k}  inertie={j / len(semaine):6.3f}  silhouette={s:.3f}")
""", """
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

chantillon = X[::5]
inerties, silhouettes, k_testes = [], [], range(2, 9)
for k in k_testes:
    km_k = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X)
    inerties.append(km_k.inertia_)
    silhouettes.append(silhouette_score(chantillon, km_k.predict(chantillon)))

O.verif_etape("S1.2", len(inerties) == 7 and all(inerties[i] > inerties[i + 1] for i in range(6))
        and len(silhouettes) == 7 and max(silhouettes) > 0,
        "sept inerties decroissantes et sept silhouettes",
        f"{[round(v / 1e3, 1) for v in inerties]}")
for k, j, s in zip(k_testes, inerties, silhouettes):
    print(f"k={k}  inertie={j / len(semaine):6.3f}  silhouette={s:.3f}")
"""),

    code("""
fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9))
axes[0].plot(list(k_testes), [j / len(semaine) for j in inerties], "o-", color=O.COULEURS["bleu"])
axes[0].set_xlabel("k")
axes[0].set_ylabel("inertie moyenne par flux")
axes[0].set_title("le coude")
axes[1].plot(list(k_testes), silhouettes, "o-", color=O.COULEURS["ambre"])
axes[1].set_xlabel("k")
axes[1].set_ylabel("silhouette moyenne")
axes[1].set_title("la nettete")
plt.tight_layout()
plt.show()
"""),

    carte("T+35 min", "Appel du responsable de site", """
« On ne va pas lire quinze mille lignes. Envoyez-nous **une liste courte**, disons deux
cents flux, et dites-nous sur quel critère vous l'avez établie. »

Conséquence pour vous : le nombre de groupes importe moins que le **classement**. Notez la
question dans le carnet — un outil de triage est d'abord une façon de ordonner, et
l'ordonnancement se justifie.
"""),

    md("""
### 1.3 · Choisir, nommer, classer

Vous retenez un `k`, vous lui donnez un nom par groupe, puis vous abandonnez la partition
au profit d'un **score continu** : la distance de chaque flux à son centroïde. C'est ce
score qui deviendra une colonne de votre outil — une partition dit « dans quel groupe »,
une distance dit « à quel point il est à part », et c'est la seconde question qui se trie.
"""),

    etape("S1.3", "La liste courte", """
Ajustez k-means avec le `k` que vous retenez, nommez chaque groupe d'après le tableau des
moyennes, calculez la distance de chaque flux à son centroïde, et rangez la semaine entière
dans `suspects` : la table d'origine enrichie du groupe et de la distance.
""", """
`partition` des entiers de 0 à `k_choisi - 1` ; `moyennes` un tableau `k x 11` ;
`distance` 15 000 flottants positifs ; `suspects` la table d'origine avec deux colonnes de plus.
""", """
`km = KMeans(n_clusters=k_choisi, n_init=10, random_state=0).fit(X)` puis `km.labels_` et
`km.cluster_centers_`. La distance : `np.linalg.norm(X - km.cluster_centers_[partition], axis=1)`.
Pour les moyennes, `pd.DataFrame(X, columns=VARS).groupby(partition).mean()`.
""", """
k_choisi = ...
km = ...
partition = ...
distance = ...
moyennes = ...
suspects = semaine.assign(groupe=partition, distance=distance)

O.verif_etape("S1.3", 2 <= k_choisi <= 8 and partition.max() == k_choisi - 1
        and np.isfinite(distance).all() and distance.max() > 0
        and list(suspects.columns[-2:]) == ["groupe", "distance"],
        "un k retenu, une partition coherentente, un score pour chaque flux",
        f"k={k_choisi}, distance max {distance.max():.2f}")
print(moyennes.round(2).to_string())
print(f"\\n200 flux les plus eloignes : {suspects.nlargest(200, 'distance').appareil.value_counts().to_dict()}")
""", """
k_choisi = 3
km = KMeans(n_clusters=k_choisi, n_init=10, random_state=0).fit(X)
partition = km.labels_
distance = np.linalg.norm(X - km.cluster_centers_[partition], axis=1)
moyennes = pd.DataFrame(X, columns=VARS).groupby(partition).mean()
suspects = semaine.assign(groupe=partition, distance=distance)

O.verif_etape("S1.3", 2 <= k_choisi <= 8 and partition.max() == k_choisi - 1
        and np.isfinite(distance).all() and distance.max() > 0
        and list(suspects.columns[-2:]) == ["groupe", "distance"],
        "un k retenu, une partition coherentente, un score pour chaque flux",
        f"k={k_choisi}, distance max {distance.max():.2f}")
print(moyennes.round(2).to_string())
print(f"\\n200 flux les plus eloignes : {suspects.nlargest(200, 'distance').appareil.value_counts().to_dict()}")
"""),

    code("""
# Où est réellement l'information : la partition confrontée au contexte, pas aux étiquettes.
grille = pd.DataFrame({
    "groupe": partition,
    "nuit": semaine.horodatage.dt.hour.lt(6) | semaine.horodatage.dt.hour.ge(23),
    "zone": semaine.zone,
    "appareil": semaine.appareil,
    "volume_mo": semaine.octets_sortants / 1e6,
})
print("effectifs et part nocturne par groupe :")
print(grille.groupby("groupe").agg(n=("nuit", "size"), nuit=("nuit", "mean"),
                                   volume_mo=("volume_mo", "sum")).round(2).to_string())
print("\\nce que chaque groupe moyen (variables reduites) :")
print(grille.groupby("groupe").appareil.agg(lambda s: s.value_counts().index[0]).to_string())
"""),

    questions("""
Étape 1 · ce que le clustering établit, et ce qu'il ne peut pas établir
""", [
        "Quel `k` retenez-vous, et lequel du coude ou de la silhouette a pesé ? Une phrase, "
        "avec le chiffre.",
        "Que sépare réellement votre partition : les appareils, le rythme du site, ou le "
        "comportement réseau ? Répondez avec le tableau ci-dessus, pas avec l'allure du nuage.",
        "Vos 200 flux les plus éloignés sont-ils suspects, ou simplement minoritaires ? "
        "Quelle colonne de la table vous permet de trancher — et pouvez-vous le faire "
        "maintenant ?",
        "Un groupe entièrement composé de flux nocturnes légitimes est-il une erreur de "
        "l'algorithme ? Que faudrait-il changer dans votre protocole, pas dans k-means ?",
    ], "La troisième question est le point d'entrée de l'étape 2 : notez la réponse, même "
       "provisoire."),

    # --------------------------------------------------- etape 2 classification
    md("""
## Étape 2 · Nommer ce qu'on a vu (50 min) · classification

Vous ne pouvez pas entraîner un modèle sur la semaine : pas d'étiquette. Mais Sentinelle
tient un **corpus historique de connexions étiquetées** — c'est `ids.csv`, celui de
l'exercice 1 — et ses variables sont exactement les mêmes que celles de la semaine. Vous
allez donc faire ce que fait un SOC quand un nouveau client arrive : entraîner sur ce qu'il
connaît, et **transférer** sur ce qu'on lui donne.

$$\\hat y = \\mathrm{mode}\\{h_1(x), \\dots, h_T(x)\\}$$

Le contrat de l'exercice 1 tenait sur un point : une métrique par classe. Il tient ici sur
un second, que le TP ne pouvait pas montrer faute de terrain : **un modèle ne vaut que sur
la distribution où on l'a entraîné**, et l'écart entre les deux est le vrai sujet de
l'étape.
"""),

    etape("S2.1", "Le corpus historique, et ce qu'il vaut", """
Entraînez la forêt sur la part `APP` d'`ids.csv`, prédisez la part `TEST`, et rendez le
rappel de chaque classe **par comptage**. Ce chiffre est votre engagement : c'est lui que
vous annonçerez au client comme capacité du détecteur.
""", """
`modele` un classifieur entraîné, `rappel_test` une `Series` de 5 rappels indexée par classe.
""", """
`RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1)`, `.fit(entraine[VARS], entraine.classe)`.
Comme à l'exercice 1 : `pd.crosstab`, diagonale sur somme de ligne.
""", """
from sklearn.ensemble import RandomForestClassifier

entraine = historique[historique.part == "APP"]
test = historique[historique.part == "TEST"]
modele = ...
pred_test = ...
M_test = pd.crosstab(test.classe, pred_test).reindex(index=NOMS, columns=NOMS, fill_value=0)
rappel_test = ...

from sklearn.metrics import recall_score
O.verif_etape("S2.1", len(rappel_test) == 5
        and np.allclose(rappel_test.values,
                        recall_score(test.classe, pred_test, labels=NOMS, average=None)),
        "le même rappel que sklearn, obtenu par comptage",
        f"rappel {np.round(rappel_test.values, 3).tolist()}")
print(f"exactitude {np.mean(pred_test == test.classe):.3f} · plancher {O.exactitude_naive(test.classe):.3f}")
print(rappel_test.round(3).to_string())
""", """
from sklearn.ensemble import RandomForestClassifier

entraine = historique[historique.part == "APP"]
test = historique[historique.part == "TEST"]
modele = RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1).fit(
    entraine[VARS], entraine.classe)
pred_test = modele.predict(test[VARS])
M_test = pd.crosstab(test.classe, pred_test).reindex(index=NOMS, columns=NOMS, fill_value=0)
rappel_test = pd.Series(np.diag(M_test.to_numpy()) / M_test.sum(axis=1).to_numpy(), index=NOMS)

from sklearn.metrics import recall_score
O.verif_etape("S2.1", len(rappel_test) == 5
        and np.allclose(rappel_test.values,
                        recall_score(test.classe, pred_test, labels=NOMS, average=None)),
        "le même rappel que sklearn, obtenu par comptage",
        f"rappel {np.round(rappel_test.values, 3).tolist()}")
print(f"exactitude {np.mean(pred_test == test.classe):.3f} · plancher {O.exactitude_naive(test.classe):.3f}")
print(rappel_test.round(3).to_string())
"""),

    md("""
### 2.2 · Le transfert

Une classe absente du corpus n'a aucun sens à être prédite : le modèle rendra la classe
connue la plus proche, avec aplomb. Inversement, un flux légitime mais rare — une
sauvegarde, une mise à jour — tombera dans une classe d'attaque. Les deux erreurs viennent
de la même cause et se mesurent différemment. Vous allez les mesurer.
"""),

    etape("S2.2", "Appliquer au site", """
Prédisez la semaine entière. Convertissez les probabilités en **un seul score** :
`1 - probabilité de « benin »`. C'est la colonne que lira un analyste à 2 h du matin : une
question binaire avant la qualification.
""", """
`classes_sem` 15 000 étiquettes, `score` 15 000 flottants entre 0 et 1.
""", """
`modele.predict(semaine[VARS])`, `modele.predict_proba(semaine[VARS])`. L'indice de la colonne
`benin` : `list(modele.classes_).index("benin")` — ne le devinez pas, les colonnes sont
triées alphabétiquement, pas dans l'ordre de votre tableau.
""", """
classes_sem = ...
proba_sem = ...
i_benin = ...
score = ...

O.verif_etape("S2.2", len(score) == len(semaine) and score.min() >= 0 and score.max() <= 1
        and set(classes_sem) <= set(NOMS),
        "un score de non-benins pour chaque flux de la semaine",
        f"score entre {score.min():.3f} et {score.max():.3f}")
print(pd.Series(classes_sem).value_counts().to_string())
print(f"\\nflux annonces non benins : {int((score > 0.5).sum())} sur {len(semaine)}")
""", """
classes_sem = modele.predict(semaine[VARS])
proba_sem = modele.predict_proba(semaine[VARS])
i_benin = list(modele.classes_).index("benin")
score = 1.0 - proba_sem[:, i_benin]

O.verif_etape("S2.2", len(score) == len(semaine) and score.min() >= 0 and score.max() <= 1
        and set(classes_sem) <= set(NOMS),
        "un score de non-benins pour chaque flux de la semaine",
        f"score entre {score.min():.3f} et {score.max():.3f}")
print(pd.Series(classes_sem).value_counts().to_string())
print(f"\\nflux annonces non benins : {int((score > 0.5).sum())} sur {len(semaine)}")
"""),

    code("""
# Le distributeur du score : où placer la barre n'est pas une question de goût.
fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9))
axes[0].hist(score, bins=60, color=O.COULEURS["bleu"])
axes[0].set_yscale("log")
axes[0].set_xlabel("score de non-bénins")
axes[0].set_ylabel("nombre de flux (échelle log)")
axes[0].set_title("beaucoup de flux, très peu de doute")
axes[1].hist(score[classes_sem != "benin"], bins=60, color=O.COULEURS["ambre"])
axes[1].set_yscale("log")
axes[1].set_xlabel("score de non-bénins")
axes[1].set_title("les seuls flux déjà qualifiés d'attaque")
plt.tight_layout()
plt.show()
"""),

    carte("T+85 min", "Le client répond à votre première question", """
« Vous nous avez demandé ce qui sortait à 3 h du matin : c'est **notre sauvegarde** sur le
serveur de messagerie et la passerelle, chaque nuit, c'est contractuel. Ne la signalez plus. »

Vérifiez ce que cette réponse change : rechargez vos résultats et regardez ce que le
classifieur disait de ces flux. S'il avait raison, ce n'est pas la compétence de votre
modèle qui est en cause, mais le fait que **juste** et **utile** sont deux propriétés
différentes.
"""),

    etape("S2.3", "Où placer la barre", """
Le SLA plafonne à 300 alertes par jour laissées à un humain. Trouvez le seuil qui tient
l'engagement sur la semaine, puis mesurez ce que ce seuil coûte : combien de flux
annoncés attaque à seuil 0,50 disparaissent de la liste.
""", """
`charge` un tableau d'au moins 5 seuils avec une colonne `alertes_par_jour` ;
`seuil_retenu` un flottant qui respecte le plafond.
""", """
Pour chaque seuil : `(score > s).sum() / 7` arrondi à l'entier. Le coût : comparer
`classes_sem != "benin"` à `score > seuil_retenu`.
""", """
seuils = [0.10, 0.30, 0.50, 0.70, 0.90]
charge = pd.DataFrame({
    "seuil": seuils,
    "alertes_par_jour": ...,
    "flux_dit_attaque": [int(((score > s) & (classes_sem != "benin")).sum()) for s in seuils],
})
seuil_retenu = ...

O.verif_etape("S2.3", 0 < seuil_retenu < 1 and (score > seuil_retenu).sum() / 7 <= 300,
        "un seuil qui tient le SLA de 300 alertes par jour",
        f"seuil {seuil_retenu} : {(score > seuil_retenu).sum() / 7:.0f} alertes par jour")
print(charge.round(1).to_string(index=False))
perdus = int(((score > 0.5) & (classes_sem != "benin") & (score <= seuil_retenu)).sum())
print(f"\\nperte au seuil retenu, rapporte aux flux dits attaque a 0,50 : {perdus} sur "
      f"{int((score > 0.5).sum())}")
""", """
seuils = [0.10, 0.30, 0.50, 0.70, 0.90]
charge = pd.DataFrame({
    "seuil": seuils,
    "alertes_par_jour": [round(float((score > s).sum()) / 7, 1) for s in seuils],
    "flux_dit_attaque": [int(((score > s) & (classes_sem != "benin")).sum()) for s in seuils],
})
seuil_retenu = 0.70

O.verif_etape("S2.3", 0 < seuil_retenu < 1 and (score > seuil_retenu).sum() / 7 <= 300,
        "un seuil qui tient le SLA de 300 alertes par jour",
        f"seuil {seuil_retenu} : {(score > seuil_retenu).sum() / 7:.0f} alertes par jour")
print(charge.round(1).to_string(index=False))
perdus = int(((score > 0.5) & (classes_sem != "benin") & (score <= seuil_retenu)).sum())
print(f"\\nperte au seuil retenu, rapporte aux flux dits attaque a 0,50 : {perdus} sur "
      f"{int((score > 0.5).sum())}")
"""),

    questions("""
Étape 2 · le prix du transfert
""", [
        "Comparez le rappel de la classe `exfiltration` sur `ids.csv` TEST et ce que vous "
        "observez sur la semaine. Que pouvez-vous afficher, et que devez-vous supposer ?",
        "Combien de flux la forêt annonce-t-elle comme non bénins alors que le site n'a "
        "signalé aucun incident à ces heures-là ? Donnez le chiffre et une explication "
        "concurrente.",
        "Un flux reçoit `benin` avec une probabilité de 0,99. Est-ce une bonne nouvelle ? "
        "Répondez en distinguant « le modèle est sûr » et « le modèle a de quoi l'être ».",
        "Le SLA de 300 alertes par jour : que choisissez-vous d'y faire entrer, et assumez-"
        "vous d'y laisser sortir une exfiltration ?",
    ], "Ces réponses vont dans le rapport, section « capacité annoncée du détecteur »."),

    # ------------------------------------------------------- etape 3 regression
    md("""
## Étape 3 · Chiffrer le volume (40 min) · régression

Deux questions du ticket ne sont pas des classifications : « combien de données sont
sorties » et « depuis quand ». Y répondre avec un classifieur revient à répondre *quelle
classe* à une question *combien*. On change donc d'objet : on modélise le volume attendu,
et on lit l'écart.

$$\\hat y = w \\cdot x + b \\qquad\\qquad e_i = y_i - \\hat y_i$$

L'idée porte un nom dans l'industrie : une **ligne de base prédictive**. On apprend, sur une
période tenue pour normale, la relation entre les caractéristiques d'un flux et ce qu'il
devrait envoyer. Ensuite le résidu fait le travail : ce qui sort en plus de la loi n'est
pas expliqué par le trafic habituel.

$$\\mathbb{E}\\left[\\textstyle\\sum_{i \\in fenêtre} e_i\\right] = 0
\\qquad \\sigma_{fenêtre} = \\mathrm{RMSE}_{flux} \\times \\sqrt{n_{fenêtre}}$$

C'est la seconde équation qui permet d'écrire une marge. Elle dit qu'une fenêtre de
30 minutes, même parfaitement normale, somme un hasard : plus elle contient de flux, plus
son total a le droit d'être éloigné de zéro.
"""),

    etape("S3.1", "La loi du site", """
Choisissez une période de référence, entraînez une régression linéaire sur les onze
variables pour prédire `octets_sortants`, évaluez MAE, RMSE et R² sur cette même période,
puis prédisez la semaine entière.
""", """
`regresseur` ajusté, `prediction` de longueur 15 000, `mae_ref`, `rmse_ref`, `r2_ref` trois
flottants.
""", """
La période de référence est un choix, pas une constante : les trois premiers jours couvrent
une semaine type, jour et nuit. `root_mean_squared_error` existe depuis scikit-learn 1.4 —
sinon `np.sqrt(mean_squared_error(...))`.
""", """
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

ref = semaine[...]
regresseur = ...
prediction = ...
mae_ref = ...
rmse_ref = ...
r2_ref = ...

O.verif_etape("S3.1", len(prediction) == len(semaine) and 0 < rmse_ref < semaine.octets_sortants.std()
        and 0 < r2_ref < 1,
        "une loi ajustée, une prédiction pour chaque flux, un RMSE plus petit que l'écart-type",
        f"MAE {mae_ref:.0f} · RMSE {rmse_ref:.0f} · R2 {r2_ref:.3f}")
print(f"référence : {len(ref)} flux du {ref.horodatage.min().date()} au {ref.horodatage.max().date()}")
print(f"MAE {mae_ref:,.0f} · RMSE {rmse_ref:,.0f} · R2 {r2_ref:.3f} octets".replace(",", " "))
poids = pd.Series(regresseur.coef_, index=VARS).sort_values()
print("\\npoids appris :")
print(poids.round(1).to_string())
print(f"\\nconstante : {regresseur.intercept_:,.0f}".replace(",", " "))
""", """
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

ref = semaine[semaine.horodatage.dt.dayofweek <= 2]
regresseur = LinearRegression().fit(ref[VARS], ref.octets_sortants)
prediction = regresseur.predict(semaine[VARS])
mae_ref = mean_absolute_error(ref.octets_sortants, regresseur.predict(ref[VARS]))
rmse_ref = root_mean_squared_error(ref.octets_sortants, regresseur.predict(ref[VARS]))
r2_ref = r2_score(ref.octets_sortants, regresseur.predict(ref[VARS]))

O.verif_etape("S3.1", len(prediction) == len(semaine) and 0 < rmse_ref < semaine.octets_sortants.std()
        and 0 < r2_ref < 1,
        "une loi ajustée, une prédiction pour chaque flux, un RMSE plus petit que l'écart-type",
        f"MAE {mae_ref:.0f} · RMSE {rmse_ref:.0f} · R2 {r2_ref:.3f}")
print(f"référence : {len(ref)} flux du {ref.horodatage.min().date()} au {ref.horodatage.max().date()}")
print(f"MAE {mae_ref:,.0f} · RMSE {rmse_ref:,.0f} · R2 {r2_ref:.3f} octets".replace(",", " "))
poids = pd.Series(regresseur.coef_, index=VARS).sort_values()
print("\\npoids appris :")
print(poids.round(1).to_string())
print(f"\\nconstante : {regresseur.intercept_:,.0f}".replace(",", " "))
"""),

    md("""
Vous retrouvez `nb_requetes_ntp`. Exercice 1, son importance était mesurée à 0,008 ;
exercice 2, son poids valait $-0{,}029$. Ici encore il ne dit rien : **une variable inutile
se reconnaît au même endroit dans les deux familles de modèles**, et c'est la seule
occurrence du module où la même colonne sert trois fois de contrôle.
"""),

    etape("S3.2", "Les fenêtres qui dépassent le hasard", """
Regroupez les résidus par fenêtre de 30 minutes, comparez chaque somme à ce que le hasard
autorise, et gardez les fenêtres qui dépassent trois sigmas.
""", """
`par_fenetre` environ 336 lignes avec `n` et `somme` ; `alertes_volume` le sous-ensemble des
fenêtres dépassant le seuil.
""", """
`semaine.assign(residu=semaine.octets_sortants - prediction)`, puis
`groupby(O.periode(f.horodatage)).agg(n=..., somme=...)` avec `"size"` et `"sum"`.
Le seuil dépend de `n` : `3 * rmse_ref * np.sqrt(par_fenetre.n)`.
""", """
f = semaine.assign(residu=semaine.octets_sortants - prediction)
par_fenetre = ...
par_fenetre["seuil"] = ...
alertes_volume = ...

O.verif_etape("S3.2", 300 <= len(par_fenetre) <= 340 and par_fenetre.n.sum() == len(semaine)
        and 0 < len(alertes_volume) < len(par_fenetre) / 4,
        "une fenêtre par demi-heure, toutes les lignes comptées, une minorité signalée",
        f"{len(par_fenetre)} fenêtres, {len(alertes_volume)} signalées")
print(f"fenêtres signalées : {len(alertes_volume)} sur {len(par_fenetre)}")
print(alertes_volume.assign(Mo=lambda t: (t.somme / 1e6).round(1))
      .drop(columns="somme").head(12).to_string())
""", """
f = semaine.assign(residu=semaine.octets_sortants - prediction)
par_fenetre = f.groupby(O.periode(f.horodatage)).agg(n=("residu", "size"),
                                                     somme=("residu", "sum"))
par_fenetre["seuil"] = 3 * rmse_ref * np.sqrt(par_fenetre.n)
alertes_volume = par_fenetre[par_fenetre.somme > par_fenetre.seuil]

O.verif_etape("S3.2", 300 <= len(par_fenetre) <= 340 and par_fenetre.n.sum() == len(semaine)
        and 0 < len(alertes_volume) < len(par_fenetre) / 4,
        "une fenêtre par demi-heure, toutes les lignes comptées, une minorité signalée",
        f"{len(par_fenetre)} fenêtres, {len(alertes_volume)} signalées")
print(f"fenêtres signalées : {len(alertes_volume)} sur {len(par_fenetre)}")
print(alertes_volume.assign(Mo=lambda t: (t.somme / 1e6).round(1))
      .drop(columns="somme").head(12).to_string())
"""),

    carte("T+120 min", "Le client veut un nombre", """
« Combien de données sont parties ? Le comité de direction se réunit dans une heure. »

Vous avez deux chiffres possibles et un seul est défendable : le volume **total** des flux
que vos règles signalent, ou le **surplus** que la loi du site n'explique pas. Écrivez la
phrase que vous envoyez, avec sa marge, avant de passer à la cellule suivante.
"""),

    etape("S3.3", "Le nombre, avec sa marge", """
Convertissez le surplus des fenêtres signalées en mégaoctets, et donnez l'incertitude
associée. Trois sigmas sur l'ensemble des flux signalés, pas un arrondi optimiste.
""", """
`surplus_mo` et `incertitude_mo` deux flottants, `surplus_mo` positif.
""", """
`n_signales = int(alertes_volume.n.sum())` ; l'incertitude vaut
`3 * rmse_ref * np.sqrt(n_signales)` octets — c'est l'écart-type du total, pas de la moyenne.
1 Mo = $10^6$ octets.
""", """
n_signales = ...
surplus_mo = ...
incertitude_mo = ...

O.verif_etape("S3.3", surplus_mo > 0 and 0 < incertitude_mo < surplus_mo,
        "un surplus en mégaoctets et une marge plus petite que l'estimation",
        f"{surplus_mo:.1f} Mo +/- {incertitude_mo:.1f}")
print(f"\\nESTIMATION CLIENT : {surplus_mo:.0f} Mo +/- {incertitude_mo:.0f} Mo sur la semaine, "
      f"répandus sur {len(alertes_volume)} fenêtres de 30 min.")
print(f"rappel du total sortant : {semaine.octets_sortants.sum() / 1e6:.0f} Mo, "
      f"soit {surplus_mo / (semaine.octets_sortants.sum() / 1e6):.1%} du volume du site.")
""", """
n_signales = int(alertes_volume.n.sum())
surplus_mo = float(alertes_volume.somme.sum()) / 1e6
incertitude_mo = 3 * rmse_ref * np.sqrt(n_signales) / 1e6

O.verif_etape("S3.3", surplus_mo > 0 and 0 < incertitude_mo < surplus_mo,
        "un surplus en mégaoctets et une marge plus petite que l'estimation",
        f"{surplus_mo:.1f} Mo +/- {incertitude_mo:.1f}")
print(f"\\nESTIMATION CLIENT : {surplus_mo:.0f} Mo +/- {incertitude_mo:.0f} Mo sur la semaine, "
      f"répandus sur {len(alertes_volume)} fenêtres de 30 min.")
print(f"rappel du total sortant : {semaine.octets_sortants.sum() / 1e6:.0f} Mo, "
      f"soit {surplus_mo / (semaine.octets_sortants.sum() / 1e6):.1%} du volume du site.")
"""),

    code("""
# La figure qui ira dans le rapport : ce qui sort, et ce que la loi du site prévoyait.
courbe = f.assign(attendu=prediction).groupby(O.periode(f.horodatage)).agg(
    reel=("octets_sortants", "sum"), attendu=("attendu", "sum"))
fig, ax = plt.subplots(figsize=(11.4, 4.0))
ax.plot(courbe.index, courbe.reel / 1e6, color=O.COULEURS["bleu"], label="réellement sorti")
ax.plot(courbe.index, courbe.attendu / 1e6, "--", color=O.COULEURS["ambre"],
        label="prévu par la loi du site")
ax.set_ylabel("Mo par fenêtre de 30 min")
ax.set_title("Étape 3 · l'écart entre le prévu et le réel est le signal")
ax.legend()
fig.autofmt_xdate()
plt.tight_layout()
plt.show()
"""),

    questions("""
Étape 3 · ce qu'une ligne de base ne peut pas promettre
""", [
        "Votre période de référence contient-elle déjà une partie de l'incident ? Mesurez : "
        "réentraînez sur les sept jours et comparez le R². Le quel des deux modèles est le "
        "bon, et pourquoi celui que vous avez gardé n'est pas le plus précis ?",
        "Le poids de `nb_requetes_ntp` vaut environ 15 octets par requête. Est-ce nul ?",
        "Une fenêtre de sauvegarde légitime apparaît-elle dans vos fenêtres signalées ? Si "
        "oui, que répondez-vous au client qui vous a demandé de ne plus les signaler ?",
        "Écrivez la phrase exacte qui donne le nombre au client, avec sa marge et la méthode "
        "en six mots.",
    ], "La première question se traite en trois lignes de code : ne la laissez pas à l'état "
       "d'opinion."),

    # ------------------------------------------------------------ etape 4 outil
    md("""
## Étape 4 · Brancher les trois et rendre le dossier (30 min)

Voilà la différence entre un rendu de TP et un livrable de société : les trois modèles ne
sont plus trois réponses, ils sont **les trois capteurs d'un même instrument**. Chacun est
aveugle sur une partie de l'incident, et vous l'avez mesuré à chaque étape.

| capteur | voit | est aveugle à |
| --- | --- | --- |
| distance au centroïde (1) | ce qui n'est pas dans le décor | ce qui est courant à petite échelle |
| classifieur (2) | ce qui ressemble à une classe connue | tout ce qu'on ne lui a pas montré |
| résidu volumétrique (3) | ce qui sort en excès | ce qui sort normalement vers un mauvais destinataire |

Votre outil ne choisit pas le meilleur capteur : il **croise** les trois. C'est la seule
partie de la séance qui vous appartient, et c'est elle qui est notée le plus lourd.
"""),

    etape("S4.1", "`triage(df)`", """
Écrivez la fonction : elle prend n'importe quelle table au format de la semaine, réutilise
le réducteur, le cluster, la forêt et la loi volumétrique, et rend une table d'alertes. La
règle qui produit `priorite` est **votre** décision — écrivez-la en commentaire au-dessus,
une phrase.
""", """
Une table de `len(df)` lignes avec au moins les colonnes `flux_id`, `horodatage`, `appareil`,
`zone`, `classe`, `score`, `groupe`, `residu`, `priorite` ; `priorite` prend de une à trois
valeurs.
""", """
Tout est déjà en mémoire : `reducteur`, `km`, `modele`, `regresseur`, `i_benin`. Le troisième
capteur se recalcule à l'intérieur : `np.linalg.norm(X_df - km.cluster_centers_[groupe], axis=1)`.
Un `np.select([cond1, cond2], ["haute", "moyenne"], default="")` fait une règle à trois
niveaux sans imbrication de `if`. `ecart_seuil` est votre barre sur ce capteur, au même
titre que `seuil_retenu` sur le score.
""", """
ecart_seuil = ...


def triage(df):
    \"\"\"Une ligne par flux : ce que chaque capteur en dit, et ce qu'on en fait.\"\"\"
    # Notre règle de priorité : ...
    X_df = reducteur.transform(df[VARS])
    groupe = ...
    ecart = ...
    classe = ...
    score = ...
    residu = ...
    priorite = ...
    return pd.DataFrame({"flux_id": df.flux_id, "horodatage": df.horodatage,
                         "appareil": df.appareil, "zone": df.zone, "classe": classe,
                         "score": score, "groupe": groupe, "residu": residu,
                         "priorite": priorite})


alertes = triage(semaine)
O.verif_etape("S4.1", len(alertes) == len(semaine)
        and {"classe", "score", "groupe", "residu", "priorite"} <= set(alertes.columns)
        and 1 <= alertes.priorite.nunique() <= 3,
        "une table d'alerte complète, une priorité en trois valeurs au plus",
        f"{len(alertes)} lignes, priorités {sorted(alertes.priorite.unique())}")
print(f"haute : {int((alertes.priorite == 'haute').sum())} · "
      f"moyenne : {int((alertes.priorite == 'moyenne').sum())} · "
      f"silencieuse : {int((~alertes.priorite.isin(['haute', 'moyenne'])).sum())}")
""", """
ecart_seuil = np.quantile(distance, 0.995)   # les 0,5 % les plus éloignés de leur centroïde


def triage(df):
    \"\"\"Une ligne par flux : ce que chaque capteur en dit, et ce qu'on en fait.\"\"\"
    # Notre règle : haute si deux capteurs parlent, moyenne si un seul.
    X_df = reducteur.transform(df[VARS])
    groupe = km.predict(X_df)
    ecart = np.linalg.norm(X_df - km.cluster_centers_[groupe], axis=1)
    classe = modele.predict(df[VARS])
    score = 1.0 - modele.predict_proba(df[VARS])[:, i_benin]
    residu = df.octets_sortants - regresseur.predict(df[VARS])
    seuil_flux = 3 * rmse_ref
    priorite = np.select(
        [(score > seuil_retenu) & (residu > seuil_flux),
         (score > seuil_retenu) | (residu > seuil_flux) | (ecart > ecart_seuil)],
        ["haute", "moyenne"], default="")
    return pd.DataFrame({"flux_id": df.flux_id, "horodatage": df.horodatage,
                         "appareil": df.appareil, "zone": df.zone, "classe": classe,
                         "score": score, "groupe": groupe, "residu": residu,
                         "priorite": priorite})


alertes = triage(semaine)
O.verif_etape("S4.1", len(alertes) == len(semaine)
        and {"classe", "score", "groupe", "residu", "priorite"} <= set(alertes.columns)
        and 1 <= alertes.priorite.nunique() <= 3,
        "une table d'alerte complète, une priorité en trois valeurs au plus",
        f"{len(alertes)} lignes, priorités {sorted(alertes.priorite.unique())}")
print(f"haute : {int((alertes.priorite == 'haute').sum())} · "
      f"moyenne : {int((alertes.priorite == 'moyenne').sum())} · "
      f"silencieuse : {int((~alertes.priorite.isin(['haute', 'moyenne'])).sum())}")
"""),

    carte("T+165 min", "La conformité passe avant la publication", """
Le juriste de Sentinelle vous arrête : « ces journaux, vous les conservez où, combien de
temps, et pour quelle finalité ? » Deux points à trancher avant l'export :

1. Les flux contiennent des horodatages et des équipements : tant qu'ils ne désignent pas
   une personne, ce sont des données de trafic — mais un `poste-dir` horodaté à 23 h 40
   peut devenir une donnée personnelle. Votre outil stocke quoi, exactement ?
2. La finalité « preuve » ne vaut pas pour entraîner un modèle six mois plus tard.

Écrivez la ligne du rapport qui décrit la conservation. Ce n'est pas une formalité : c'est
la seule partie du dossier qu'un tribunal relit.
"""),

    code("""
# L'export, tel qu'il partirait chez le client.
from pathlib import Path
dossier = Path(O.SORTIES)
dossier.mkdir(exist_ok=True)
chemin_alertes = dossier / "alertes.csv"
alertes.to_csv(chemin_alertes, index=False)
print(f"export : {chemin_alertes} · {len(alertes)} lignes")
alertes.head(12)
"""),

    etape("S4.2", "Ce que l'outil n'a pas vu", """
Un outil se vend sur ce qu'il détecte et se garde sur ce qu'il manque. En séance, vous
n'avez aucun moyen de le savoir : **les étiquettes réelles ne sont pas distribuées**, le
corrigé les recalcule en mémoire. Écrivez donc à l'endroit où vous l'admettriez le plus
volontiers : qu'est-ce qui, dans votre liste, est là par prudence plutôt que par preuve ?
""", """
Deux chiffres à écrire dans le rapport : le nombre d'alertes de priorité haute, et le nom
des trois appareils qui reviennent le plus souvent dans la liste.
""", """
Cette étape s'évalue à la main, pas à la bibliothèque. Si vous voulez un contrôle interne
sans étiquette : croisez `priorite` avec `appareil` et `zone`, et demandez-vous si la
répartition vous paraît raconter un incident ou le hasard.
""", """
print("repartition des alertes hautes :")
print(...)
""", """
print("repartition des alertes hautes :")
print(pd.crosstab(alertes[alertes.priorite == "haute"].appareil,
                  alertes[alertes.priorite == "haute"].zone).to_string())
print("\\ntrois appareils les plus cites :",
      alertes[alertes.priorite != ""].appareil.value_counts().head(3).to_dict())
"""),

    md("""
## Le rapport d'une page

Rien de plus : cinq rubriques, chacune avec son chiffre et sa limite. C'est le document
que le client garde, pas votre notebook.

| rubrique | ce qu'elle doit contenir |
| --- | --- |
| **Synthèse** | trois phrases : ce qui s'est passé, sur quoi, combien est sorti |
| **Périmètre et méthode** | la table reçue, les trois capteurs, la période de référence |
| **Capacité annoncée** | rappel par classe mesuré sur le corpus, **et** ce que le transfert ajoute comme incertitude |
| **Effets de bord** | fausses alertes par jour au seuil retenu, ce qui a été laissé sortir exprès |
| **Conservation et suite** | durée de rétention, finalité, ce qu'il faudrait pour la prochaine fois |

Une règle de métier, non négociable : **aucun de ces chiffres sans son protocole.**
« 98 % » ne veut rien dire ; « rappel de la classe `ddos_syn`, 520 flux de test, seuil 0,70 »
veut tout dire.
"""),

    questions("""
Restitution (4 min par binôme, à l'oral — préparées par écrit)
""", [
        "Votre outil a-t-il trouvé le pic de dimanche ? Et s'il ne l'avait pas trouvé, "
        "l'incident serait-il pour autant inexistant ?",
        "Lequel des trois capteurs a compté le plus dans votre règle de priorité, et qu'avez-"
        "vous perdu en le privilégiant ?",
        "Quel chiffre du rapport défendriez-vous devant un client qui le conteste, et quel "
        "autre admettriez-vous d'avoir faux ?",
        "Que demanderiez-vous au client pour que la prochaine semaine se traite en une heure "
        "au lieu de trois ?",
    ], "La quatrième question est la vraie fin de la séance : c'est la définition d'un "
       "bon jeu de données, et vous ne l'avez jamais entendue d'un modèle."),

    code_corrige("""
# Correction de la simulation (cellule réservée à l'enseignant : absente du notebook
# distribué). Les étiquettes sont recalculées à la graine, elles ne sont jamais sur le disque.
vrais = O.verites_semaine()
bilan = alertes.merge(vrais[["flux_id", "etiquette"]], on="flux_id")
lignes = []
for etiquette, sous in bilan.groupby("etiquette"):
    lignes.append(dict(etiquette=etiquette, n=len(sous),
                       score_moyen=round(sous.score.mean(), 3),
                       residu_ko=round(sous.residu.mean() / 1000, 1),
                       haute=int((sous.priorite == "haute").sum()),
                       moyenne=int((sous.priorite == "moyenne").sum()),
                       vu=round(float((sous.priorite != "").mean()), 3)))
print(pd.DataFrame(lignes).to_string(index=False))
signale = bilan.priorite != ""
print(f"\\nfausses alertes sur trafic bénin : {int((signale & (bilan.etiquette == 'benin')).sum())} flux")
for etiquette in ("exfiltration_dns", "variante_inconnue", "botnet_ddos", "scan_interne"):
    m = bilan.etiquette == etiquette
    print(f"  {etiquette:20s} vu par l'outil : {int((signale & m).sum()):4d} / {int(m.sum()):4d}"
          f"  ({float((signale & m).sum()) / max(int(m.sum()), 1):.1%})")

# Le capteur qui travaille par fenêtre, et non par flux : c'est lui qui décide du reste.
dans_fenetre = bilan.horodatage.dt.floor("30min").isin(set(alertes_volume.index))
print("\\nflux tombant dans une fenêtre de 30 min signalée (capteur de l'étape 3) :")
for etiquette in ("variante_inconnue", "sauvegarde_legitime", "exfiltration_dns", "benin"):
    m = bilan.etiquette == etiquette
    print(f"  {etiquette:20s} {int((dans_fenetre & m).sum()):5d} / {int(m.sum()):5d}"
          f"  ({float((dans_fenetre & m).sum()) / max(int(m.sum()), 1):.1%})")
print("\\nCe que la correction montre : la forêt retrouve le balayage et la rafale, le résidu"
      "\\nvolumétrique retrouve l'exfiltration DNS. La variante inconnue, elle, passe sous"
      "\\ntoutes les barres flux par flux : seule la fenêtre de 30 minutes la fait sortir."
      "\\nAucun des trois capteurs ne voit tout, et c'est la granularité qui décide.")
"""),
]
