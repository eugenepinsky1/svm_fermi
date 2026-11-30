"""Real-data test of the residual-entropy law on the UCI Breast Cancer
Wisconsin (Diagnostic) data set (569 samples, 30 features), as bundled with
scikit-learn. Features are standardized; linear soft-margin SVM with C = 1.

Outputs: figures/fig_breastcancer.{pdf,png} and entries in results_real.json.
"""
import json
import os

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from scipy.special import expit

from experiments import solve_T, binary_entropy, C1, C2, C3, INK, INK2

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "figures")


def run(C=1.0):
    data = load_breast_cancer()
    X = StandardScaler().fit_transform(data.data)
    y = np.where(data.target == 1, 1.0, -1.0)
    n, d = X.shape
    Z = np.hstack([y[:, None] * X, y[:, None]])

    # T = 0: exact soft-margin SVM
    svc = SVC(kernel="linear", C=C, tol=1e-12, shrinking=False, max_iter=-1).fit(X, y)
    alpha = np.zeros(n)
    alpha[svc.support_] = np.abs(svc.dual_coef_[0])
    w0, b0 = svc.coef_[0], svc.intercept_[0]
    m0 = y * (X @ w0 + b0)
    V0 = 0.5 * w0 @ w0 + C * np.maximum(0, 1 - m0).sum()
    q = alpha * y
    D0 = alpha.sum() - 0.5 * (X.T @ q) @ (X.T @ q)
    tol = 1e-6
    # --- polish: solve the KKT system exactly on the active set identified by LIBSVM
    occ0 = alpha / C
    F = np.where((occ0 > tol) & (occ0 < 1 - tol))[0]
    B = np.where(occ0 >= 1 - tol)[0]
    # unknowns: alpha_F (|F|), b ; equations: y_i (w.x_i + b) = 1 for i in F, sum alpha y = 0
    G = X @ X.T
    wB = C * (y[B][None, :] * G[np.ix_(F, B)]).sum(1)          # contribution of bound SVs
    A = np.zeros((len(F) + 1, len(F) + 1))
    rhs = np.zeros(len(F) + 1)
    A[:len(F), :len(F)] = (y[F][:, None] * y[F][None, :]) * G[np.ix_(F, F)]
    A[:len(F), -1] = y[F]
    rhs[:len(F)] = 1.0 - y[F] * wB
    A[-1, :len(F)] = y[F]
    rhs[-1] = -C * y[B].sum()
    sol = np.linalg.solve(A, rhs)
    alpha = np.zeros(n)
    alpha[B] = C
    alpha[F] = sol[:-1]
    b0 = sol[-1]
    w0 = X.T @ (alpha * y)
    m0 = y * (X @ w0 + b0)
    V0 = 0.5 * w0 @ w0 + C * np.maximum(0, 1 - m0).sum()
    q = alpha * y
    D0 = alpha.sum() - 0.5 * (X.T @ q) @ (X.T @ q)
    empty = np.setdiff1d(np.arange(n), np.r_[F, B])
    kkt_ok = bool((alpha[F] > 0).all() and (alpha[F] < C).all()
                  and (m0[B] <= 1 + 1e-9).all() and (m0[empty] >= 1 - 1e-9).all())
    occ0 = alpha / C
    free = np.zeros(n, bool)
    free[F] = True
    S_res = C * binary_entropy(occ0[free]).sum()

    # finite T by Newton continuation
    Ts = np.logspace(0, -4, 81)
    theta = np.zeros(d + 1)
    TT, VV, SS, GN = [], [], [], []
    snap = {}
    for T in Ts:
        theta, V, nocc, m, g = solve_T(Z, C, T, theta, tol=1e-11, maxit=500)
        TT.append(T); VV.append(V); SS.append(C * binary_entropy(nocc).sum()); GN.append(g)
        for Tsnap in (0.3, 0.03):
            if abs(np.log(T / Tsnap)) < 0.06 and Tsnap not in snap:
                snap[Tsnap] = (T, m.copy(), nocc.copy())
    TT, VV, SS = map(np.array, (TT, VV, SS))
    dVdT = np.gradient(VV, TT)
    rel = np.abs(dVdT[2:-2] - SS[2:-2]) / SS[2:-2]
    slope = (VV - V0) / TT

    res = dict(n=n, d=d, C=C, n_sv=int((occ0 > tol).sum()), k_free=int(free.sum()),
               n_bound=int((occ0 >= 1 - tol).sum()), S_res=S_res,
               bound_kln2=C * free.sum() * np.log(2), V0_primal=V0, V0_dual=D0,
               gap=V0 - D0, kkt_ok=kkt_ok, slope_Tmin=float(slope[-1]), T_min=float(TT[-1]),
               S_tot_Tmin=float(SS[-1]), max_rel_err_identity=float(rel.max()),
               median_rel_err_identity=float(np.median(rel)),
               max_grad=float(max(GN)), train_acc=float(np.mean(m0 > 0)))

    # ---- figure
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.8))
    ax = axs[0]
    eg = np.linspace(-2, 4, 400)
    for (Tsnap, col) in ((0.3, C1), (0.03, C2)):
        T, m, nocc = snap[Tsnap]
        ax.plot(eg, expit((1 - eg) / T), color=col, lw=1.1)
        ax.plot(m, nocc, "o", ms=2.6, color=col, mec="white", mew=0.3, label=fr"$T={T:.2f}$")
    ax.plot(m0, occ0, "s", ms=3.2, mfc="none", mec=INK, mew=0.7, label=r"$T=0$ SVM")
    ax.axvline(1, color=INK2, lw=0.8, ls="--")
    ax.set_xlim(-2, 4)
    ax.set_ylim(-0.04, 1.06)
    ax.set_xlabel(r"level energy $\varepsilon_i$")
    ax.set_ylabel(r"occupation $n_i=\alpha_i/C$")
    ax.set_title("(a) occupations", loc="left")
    ax.legend(frameon=False, loc="upper right")
    ax = axs[1]
    ax.semilogx(TT, SS, color=C1, label=r"$S_{\rm tot}(T)$")
    ax.semilogx(TT[::3], dVdT[::3], ls="none", marker="o", ms=3, mfc="none", mec=C2,
                label=r"$dV/dT$")
    ax.semilogx(TT, slope, color=C3, lw=1.3, ls="-.", label=r"$[V(T)-V(0)]/T$")
    ax.axhline(S_res, color=INK, lw=1.0, ls="--", label=r"$S_{\rm res}$ ($T=0$ SVM)")
    ax.set_yscale("log")
    lo, hi = ax.get_ylim()
    tk = [t for t in (5, 10, 20, 50, 100, 200, 500) if lo <= t <= hi]
    ax.set_yticks(tk); ax.set_yticklabels([str(t) for t in tk])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel(r"temperature $T$")
    ax.set_ylabel("entropy / slope")
    ax.set_title("(b) residual-entropy law", loc="left")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_breastcancer.pdf"))
    fig.savefig(os.path.join(FIG, "fig_breastcancer.png"))
    plt.close(fig)
    return res


if __name__ == "__main__":
    out = run()
    with open(os.path.join(HERE, "results_real.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))
