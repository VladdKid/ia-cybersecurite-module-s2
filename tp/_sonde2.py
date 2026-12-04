# -*- coding: utf-8 -*-
"""Sonde 2 : les 4 appareils attaqués + DBSCAN dans l'espace réduit."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import DBSCAN
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

df = pd.read_csv("data/flux_iot.csv", parse_dates=["horodatage"])
vrais = pd.read_csv("data/verite_test.csv", parse_dates=["horodatage"]).set_index("ligne")
COLS = [c for c in df.columns if "@" in c]

tr = df[df.part == "DStrn"]
sc = StandardScaler().fit(tr[COLS])
Z = sc.transform(tr[COLS])
P = PCA(2, random_state=0).fit(Z)
Y = P.transform(Z)
for eps in (0.2, 0.35, 0.6, 1.0):
    lb = DBSCAN(eps=eps, min_samples=15).fit_predict(Y[::4])
    print(f"DBSCAN(eps={eps}) sur PCA-2 : clusters={lb.max()+1}  bruit={np.mean(lb == -1):.1%}")
print("var cum PCA:", np.round(PCA(6).fit(Z).explained_variance_ratio_.cumsum(), 3))

tot = {}
for nom in ("camera-1", "camera-2", "thermostat", "imprimante-etage"):
    d = df[df.appareil == nom]
    A, B = d[d.part == "DStrn"], d[d.part == "DSopt"]
    C = d[d.part == "DStest"]
    s = StandardScaler().fit(A[COLS])
    Xa, Xb, Xc = s.transform(A[COLS]), s.transform(B[COLS]), s.transform(C[COLS])
    ae = MLPRegressor((58, 29, 58), activation="logistic", solver="adam", alpha=1e-3,
                      max_iter=80, batch_size=128, random_state=0, tol=1e-6).fit(Xa, Xa)
    e_opt = ((ae.predict(Xb) - Xb) ** 2).mean(1)
    thr = e_opt.mean() + e_opt.std()
    e = ((ae.predict(Xc) - Xc) ** 2).mean(1)
    lab = vrai_labels = vrais.loc[C.index.to_numpy(), "label"].to_numpy()
    att = lab != "benin"
    al = e > thr
    # vote 7 consécutifs
    v = pd.Series(al).rolling(7).sum().to_numpy() == 7
    first = np.argmax(v) if v.any() else -1
    delay = np.nan
    if first >= 0 and att[first]:
        st = np.argmax(att)
        delay = (C["horodatage"].iloc[first] - C["horodatage"].iloc[st]).total_seconds() * 1000
    print(f"\n{nom}: seuil={thr:.2f} FPR={al[~att].mean():.2%} TPR={al[att].mean():.1%} "
          f"vote7: {'déclenche' if v.any() else 'JAMAIS'} à {first}, délai {delay:.0f} ms")
    for l in sorted(set(lab[att])):
        m = lab == l
        print(f"    {l:15s} seuil brut {al[m].mean():6.1%}   vote {v[m].mean():6.1%}  "
              f"err {e[m].mean():8.2f} vs {e[~att].mean():.2f}")
    iso = IsolationForest(n_estimators=200, random_state=0).fit(Xa)
    si = -iso.score_samples(Xc)
    qi = np.quantile(-iso.score_samples(Xb), 0.99)
    print(f"    IsolationForest : FPR={np.mean(si[~att] > qi):.2%} TPR={np.mean(si[att] > qi):.1%}")
    lof = LocalOutlierFactor(n_neighbors=25, novelty=True).fit(Xa)
    sl = -lof.score_samples(Xc)
    ql = np.quantile(-lof.score_samples(Xb), 0.99)
    print(f"    LOF             : FPR={np.mean(sl[~att] > ql):.2%} TPR={np.mean(sl[att] > ql):.1%}")
