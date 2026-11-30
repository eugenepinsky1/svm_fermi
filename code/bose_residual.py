"""Bosonic residual-entropy law on Example 1 (separable data, hard margin).

The bosonic primal  1/2||w||^2 - C T sum_i ln(1 - exp((1 - m_i)/T))  is solved by a
damped Newton method for decreasing T.  The prediction is
    V_B(T) = V_hard + T * C * sum_i S_B(alpha_i^hard / C) + o(T),
with S_B(n) = (1+n) ln(1+n) - n ln n.  Writes results_bose.json.
"""
import json
import os
import numpy as np
from sklearn.svm import SVC

import schematics as S

HERE = os.path.dirname(os.path.abspath(__file__))


def S_B(n):
    n = np.asarray(n, float)
    out = np.zeros_like(n)
    m = n > 0
    out[m] = (1 + n[m]) * np.log1p(n[m]) - n[m] * np.log(n[m])
    return out


def bose_value(th, Z, C, T):
    d = Z @ th - 1.0
    if np.any(d <= 0):
        return np.inf
    return 0.5 * th[:-1] @ th[:-1] - C * T * np.log(-np.expm1(-d / T)).sum()


def solve_bose(Z, C, T, th, maxit=200):
    p = Z.shape[1] - 1
    for _ in range(maxit):
        d = Z @ th - 1.0
        nB = 1.0 / np.expm1(d / T)
        g = np.append(th[:-1], 0.0) - C * (Z.T @ nB)
        if np.abs(g).max() < 1e-12:
            break
        H = np.diag(np.append(np.ones(p), 0.0)) + (C / T) * (Z.T * (nB * (1 + nB))) @ Z
        step = np.linalg.solve(H, -g)
        v0, t = bose_value(th, Z, C, T), 1.0
        while bose_value(th + t * step, Z, C, T) > v0 + 1e-4 * t * (g @ step):
            t *= 0.5
        th = th + t * step
    d = Z @ th - 1.0
    return th, bose_value(th, Z, C, T), C / np.expm1(d / T)


def main():
    np.seterr(over="ignore")
    X, y, C = S.X1, S.y1, 1.0
    Z = np.hstack([y[:, None] * X, y[:, None]])
    hard = SVC(kernel="linear", C=1e8, tol=1e-14).fit(X, y)
    a = np.zeros(len(y))
    a[hard.support_] = np.abs(hard.dual_coef_[0])
    w = hard.coef_[0]
    V0 = 0.5 * w @ w
    pred = float(C * S_B(a / C).sum())
    th = np.r_[2 * w, 2 * hard.intercept_[0]]  # strictly feasible start
    rows = []
    for T in [0.1, 0.03, 0.01, 0.003, 0.001, 3e-4]:
        th, V, al = solve_bose(Z, C, T, th)
        rows.append(dict(T=T, slope=(V - V0) / T, max_alpha_dev=float(np.abs(al - a).max()),
                         w_dev=float(np.linalg.norm(th[:-1] - w)), sum_alpha=float(al.sum())))
        print(f"T={T:<7g} (V-V0)/T={rows[-1]['slope']:.5f}  max|alpha-alpha_hard|={rows[-1]['max_alpha_dev']:.2e}  |w-w_hard|={rows[-1]['w_dev']:.2e}  sum alpha={rows[-1]['sum_alpha']:.4f}")
    out = dict(V_hard=V0, n_sv=int((a > 1e-8).sum()), alpha_sv=a[a > 1e-8].tolist(),
               predicted_slope=pred, runs=rows)
    print("predicted slope C*sum S_B(alpha/C) =", pred)
    out["w_hard"] = w.tolist(); out["sum_alpha_hard"] = float(a.sum())
    with open(os.path.join(HERE, "results_bose.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
