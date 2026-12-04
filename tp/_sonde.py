# -*- coding: utf-8 -*-
"""Sonde : vérifie que le jeu simulé se prête bien aux 4 parties du TP."""
import time
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import silhouette_score

df = pd.read_csv("data/flux_iot.csv", parse_dates=["horodatage"])
vrais = pd.read_csv("data/verite_test.csv", parse_dates=["horodatage"])
COLS = [c for c in df.columns if "@" in c]
print("cols", len(COLS), "rows", len(df))
print(df[COLS].describe(percentiles=[.01, .5, .99]).T.iloc[[0, 5, 20, 60, 100]].round(2).to_string())
print("\nconstantes par appareil (nb de colonnes std==0):")
print(df.groupby("appareil")[COLS].std().eq(0).sum().to_string())

# --- clustering sur DStrn normal ------------------------------------------
tr = df[df.part == "DStrn"]
sc = StandardScaler().fit(tr[COLS])
Z = sc.transform(tr[COLS])
sub = Z[::5]
km = KMeans(5, n_init=10, random_state=0).fit(Z)
print("\nsilhouette k=5 sous-échantillon:", round(silhouette_score(sub, km.labels_[::5]), 3))
p2 = PCA(2, random_state=0).fit_transform(Z)
print("variance expliquée 2 CP:", np.round(PCA(2).fit(Z).explained_variance_ratio_, 3))
print("cross-tab clusters x types d'appareils :")
print(pd.crosstab(km.labels_, tr["type_appareil"]).to_string())

# --- DBSCAN -----------------------------------------------------------------
for eps in (0.15, 0.30):
    lb = DBSCAN(eps=eps, min_samples=15).fit_predict(sub)
    print(f"DBSCAN eps={eps}: clusters={lb.max()+1} bruit={np.sum(lb == -1)}/{len(sub)}")

# --- autoencodeur sur un appareil ------------------------------------------
for nom in ("camera-1", "thermostat"):
    d = df[df.appareil == nom]
    A = d[d.part == "DStrn"][COLS].to_numpy()
    B = d[d.part == "DSopt"][COLS].to_numpy()
    C = d[d.part == "DStest"][COLS].to_numpy()
    s = StandardScaler().fit(A)
    Xa, Xb, Xc = s.transform(A), s.transform(B), s.transform(C)
    t0 = time.time()
    ae = MLPRegressor(hidden_layer_sizes=(58, 29, 58), activation="logistic", solver="adam",
                     alpha=1e-3, max_iter=60, batch_size=128, random_state=0,
                     early_stopping=False, tol=1e-5).fit(Xa, Xa)
    err_opt = ((ae.predict(Xb) - Xb) ** 2).mean(1)
    thr = err_opt.mean() + err_opt.std()
    err_test = ((ae.predict(Xc) - Xc) ** 2).mean(1)
    idx = d.index[d.part == "DStest"].to_numpy()
    lab = vrais.set_index("ligne").loc[idx, "label"].to_numpy()
    att = lab != "benin"
    alerte = err_test > thr
    print(f"\n{nom}: {len(A)} train, fit {time.time()-t0:.1f}s, iters={ae.n_iter_}")
    print(f"  seuil={thr:.3f}  FPR benign test={alerte[~att].mean():.3%}  "
          f"TPR attaque={alerte[att].mean():.1%}  n_attaque={att.sum()}")
    print("  TPR par attaque:")
    for l in sorted(set(lab[att])):
        m = lab == l
        print(f"    {l:15s} {alerte[m].mean():6.1%}  err moy {err_test[m].mean():7.2f} vs benin {err_test[~att].mean():.2f}")
