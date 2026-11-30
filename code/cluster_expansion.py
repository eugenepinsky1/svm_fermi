"""Cluster (walk) expansion of the RBF-kernel hard-margin SVM on the data of Example 2 (Section 10.5).

For an RBF kernel K_ij = exp(-|x_i - x_j|^2 / (2 sigma^2)) with K_ii = 1, and with every point a free
support vector (the dilute regime), the KKT conditions are the linear system
    Q alpha + y b = 1,   y . alpha = 0,      Q_ij = y_i y_j K_ij = I + E.
Expanding (I + E)^{-1} = I - E + E^2 - ... gives alpha as a sum over walks through chains of nearby points:
order 0 is the ideal gas (alpha_i = 1), order 1 adds the pair (second-virial) corrections, and so on.
The bias b at each order is fixed by neutrality y . alpha = 0.  Writes results_cluster.json.
"""
import json
import os
import numpy as np
from sklearn.svm import SVC

import schematics as S

HERE = os.path.dirname(os.path.abspath(__file__))


def walk_series(Q, y, order):
    n = len(y)
    E = Q - np.eye(n)
    Sm, P = np.eye(n), np.eye(n)
    for _ in range(order):
        P = -P @ E
        Sm = Sm + P
    one = np.ones(n)
    b = (y @ Sm @ one) / (y @ Sm @ y)
    return Sm @ (one - y * b), b


def main():
    X, y, names = S.X, S.y, S.NAMES
    D2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
    rows = []
    for sigma in [0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6]:
        K = np.exp(-D2 / (2 * sigma ** 2))
        Q = (y[:, None] * y[None, :]) * K
        rho = float(np.max(np.abs(np.linalg.eigvals(Q - np.eye(len(y))))))
        svc = SVC(kernel="precomputed", C=1e8, tol=1e-14).fit(K, y)
        a = np.zeros(len(y)); a[svc.support_] = np.abs(svc.dual_coef_[0])
        all_sv = bool((a > 1e-8).all())
        errs = []
        for k in range(4):
            ak, _ = walk_series(Q, y, k)
            errs.append(float(np.abs(ak - a).max()))
        rows.append(dict(sigma=sigma, spectral_radius=rho, all_support_vectors=all_sv,
                         max_err_by_order=errs, alpha=dict(zip([nm or str(i) for i, nm in enumerate(names)],
                                                               a.round(6).tolist()))))
        print(f"sigma={sigma:<5} rho(E)={rho:.3f} allSV={all_sv}  max|alpha-alpha_k| k=0..3: "
              + "  ".join(f"{e:.2e}" for e in errs))
    with open(os.path.join(HERE, "results_cluster.json"), "w") as f:
        json.dump(rows, f, indent=2)
    return rows


if __name__ == "__main__":
    rows = main()
    r = rows[1]
    print("sigma=0.2 alphas:", {k: v for k, v in r["alpha"].items() if not k.isdigit()})
