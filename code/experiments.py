"""Numerical experiments for 'Support Vector Machines as Fermi Systems'.

Experiments
-----------
E1  Finite-temperature SVM: occupations alpha_i/C versus single-particle energy
    epsilon_i = y_i f(x_i) at several temperatures (Fermi-Dirac form, T -> 0 step).
E2  Low-temperature thermodynamics: the optimal value V(T) of the smoothed primal,
    the entropy S_tot(T) = C sum_i S(n_i), the identity dV/dT = S_tot, and the
    residual-entropy law V(T) - V(0) = T * S_res + o(T).
E3  Equation of state / condensation: hard-margin (no bias) occupation
    N = sum_i alpha_i = 1/kappa^2 for random patterns versus Gardner's formula,
    and the soft-margin occupation structure through the separability transition.

All results are written to results.json and figures to ../figures.
"""
import json
import os

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm
from sklearn.svm import SVC
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "figures")
os.makedirs(FIG, exist_ok=True)

# palette (fixed categorical order) and neutral inks
C1, C2, C3, C4 = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#222222", "#6b6b6b", "#dddddd"
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.8, "savefig.dpi": 300, "font.family": "serif",
})


def binary_entropy(n):
    n = np.clip(n, 0.0, 1.0)
    out = np.zeros_like(n, dtype=float)
    m = (n > 0) & (n < 1)
    out[m] = -n[m] * np.log(n[m]) - (1 - n[m]) * np.log(1 - n[m])
    return out


# ----------------------------------------------------------------------------
# Finite-temperature primal  P_T(w,b) = 1/2|w|^2 + C sum_i T softplus((1-m_i)/T)
# ----------------------------------------------------------------------------
def primal_T(theta, Z, C, T):
    """Z has rows z_i = (y_i x_i, y_i) so that m_i = z_i . (w, b)."""
    w = theta[:-1]
    m = Z @ theta
    u = (1.0 - m) / T
    val = 0.5 * w @ w + C * T * np.logaddexp(0.0, u).sum()
    n = expit(u)                       # Fermi occupation of each site
    grad = np.append(w, 0.0) - C * (Z.T @ n)
    H = np.diag(np.append(np.ones_like(w), 0.0)) + (C / T) * (Z.T * (n * (1 - n))) @ Z
    return val, grad, H, n, m


def solve_T(Z, C, T, theta0, tol=1e-13, maxit=200):
    theta = theta0.copy()
    for _ in range(maxit):
        val, g, H, n, m = primal_T(theta, Z, C, T)
        step = np.linalg.solve(H + 1e-14 * np.eye(len(theta)), g)
        t = 1.0
        while True:
            new = theta - t * step
            if primal_T(new, Z, C, T)[0] <= val - 1e-4 * t * g @ step or t < 1e-12:
                break
            t *= 0.5
        theta = new
        if np.linalg.norm(g) < tol:
            break
    val, g, H, n, m = primal_T(theta, Z, C, T)
    return theta, val, n, m, np.linalg.norm(g)


def experiment_1_2(results):
    rng = np.random.default_rng(7)
    n_half, C = 100, 1.0
    Xp = rng.normal([1.0, 1.0], 0.9, size=(n_half, 2))
    Xm = rng.normal([-1.0, -1.0], 0.9, size=(n_half, 2))
    X = np.vstack([Xp, Xm])
    y = np.r_[np.ones(n_half), -np.ones(n_half)]
    Z = np.hstack([y[:, None] * X, y[:, None]])

    # T = 0 : exact soft-margin SVM
    svc = SVC(kernel="linear", C=C, tol=1e-12, shrinking=False).fit(X, y)
    alpha = np.zeros(len(y))
    alpha[svc.support_] = np.abs(svc.dual_coef_[0])
    w0, b0 = svc.coef_[0], svc.intercept_[0]
    m0 = y * (X @ w0 + b0)
    V0 = 0.5 * w0 @ w0 + C * np.maximum(0, 1 - m0).sum()
    q = alpha * y
    D0 = alpha.sum() - 0.5 * (X.T @ q) @ (X.T @ q)
    occ0 = alpha / C
    tol_free = 1e-6
    free = (occ0 > tol_free) & (occ0 < 1 - tol_free)
    S_res = C * binary_entropy(occ0[free]).sum()
    k_free = int(free.sum())

    # finite T, continuation from high to low temperature
    Ts = np.logspace(0, -3, 61)
    theta = np.zeros(3)
    rows = []
    for T in Ts:
        theta, V, nocc, m, gnorm = solve_T(Z, C, T, theta)
        rows.append(dict(T=T, V=V, S=C * binary_entropy(nocc).sum(), gnorm=gnorm,
                         n=nocc.copy(), eps=m.copy()))
    TT = np.array([r["T"] for r in rows])
    VV = np.array([r["V"] for r in rows])
    SS = np.array([r["S"] for r in rows])
    # numerical check of dV/dT = S_tot (central differences on log grid)
    dVdT = np.gradient(VV, TT)
    rel_err_identity = np.max(np.abs(dVdT[2:-2] - SS[2:-2]) / SS[2:-2])

    results["E12"] = dict(
        n=len(y), C=C, k_free=k_free, occ_free=occ0[free].tolist(),
        S_res=S_res, upper_bound_kln2=C * k_free * np.log(2),
        V0_primal=V0, V0_dual=D0, duality_gap=V0 - D0,
        slope_at_Tmin=(VV[-1] - V0) / TT[-1], T_min=TT[-1],
        S_tot_at_Tmin=SS[-1], max_rel_err_dVdT_vs_S=rel_err_identity,
        max_grad_norm=max(r["gnorm"] for r in rows),
        n_bound_svs=int((occ0 >= 1 - tol_free).sum()),
    )

    # ---------------- Figure 1: occupations versus energy ----------------
    fig, ax = plt.subplots(figsize=(4.6, 3.1))
    eg = np.linspace(-1.5, 3.5, 400)
    for T, col in zip([0.5, 0.15, 0.04], [C1, C2, C3]):
        r = rows[int(np.argmin(np.abs(TT - T)))]
        ax.plot(eg, expit((1 - eg) / r["T"]), color=col, lw=1.2, alpha=0.9,
                label=fr"$T={r['T']:.2f}$: $n_F(\varepsilon)$")
        ax.plot(r["eps"], r["n"], "o", ms=3.2, mfc=col, mec="white", mew=0.4,
                color=col)
    ax.plot(m0, occ0, "s", ms=4.2, mfc="none", mec=INK, mew=0.9,
            label=r"$T=0$ SVM: $\alpha_i/C$")
    ax.axvline(1.0, color=INK2, lw=0.8, ls="--")
    ax.text(1.04, 0.52, r"Fermi level $\mu=1$", color=INK2, fontsize=7.5)
    ax.set_xlim(-1.5, 3.5)
    ax.set_ylim(-0.04, 1.06)
    ax.set_xlabel(r"single-particle energy $\varepsilon_i = y_i f(\mathbf{x}_i)$")
    ax.set_ylabel(r"occupation $n_i=\alpha_i/C$")
    ax.legend(loc="upper right", frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_occupation.pdf"))
    fig.savefig(os.path.join(FIG, "fig_occupation.png"))
    plt.close(fig)

    # ---------------- Figure 2: residual entropy law ----------------
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.8))
    ax = axs[0]
    ax.semilogx(TT, SS, color=C1, label=r"$S_{\rm tot}(T)=C\sum_i S(n_i)$")
    ax.semilogx(TT, dVdT, ls="none", marker="o", ms=3, mfc="none", mec=C2,
                label=r"$dV/dT$ (finite differences)")
    ax.axhline(S_res, color=INK, lw=1.0, ls="--", label=r"$S_{\rm res}$ from $T=0$ SVM")
    ax.axhline(C * k_free * np.log(2), color=INK2, lw=0.8, ls=":",
               label=r"bound $C\,k_{\rm free}\ln 2$")
    ax.set_yscale("log")
    ax.set_yticks([2, 5, 10, 20, 40]); ax.set_yticklabels(["2", "5", "10", "20", "40"])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel(r"temperature $T$")
    ax.set_ylabel("entropy")
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("(a) thermodynamic identity", loc="left")
    ax = axs[1]
    ax.semilogx(TT, (VV - V0) / TT, color=C1, label=r"$[V(T)-V(0)]/T$")
    ax.axhline(S_res, color=INK, lw=1.0, ls="--", label=r"$S_{\rm res}$")
    ax.set_xlabel(r"temperature $T$")
    ax.set_yscale("log")
    ax.set_yticks([2, 5, 10, 20]); ax.set_yticklabels(["2", "5", "10", "20"])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylabel(r"slope")
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("(b) residual-entropy law", loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_entropy.pdf"))
    fig.savefig(os.path.join(FIG, "fig_entropy.png"))
    plt.close(fig)


# ----------------------------------------------------------------------------
# E3: hard and soft margin, no bias, random patterns
# ----------------------------------------------------------------------------
def dual_nobias(Zm, C=None):
    """max sum(a) - 1/2 |Zm^T a|^2, 0 <= a (<= C). Returns alpha, w."""
    n = Zm.shape[0]

    def f(a):
        w = Zm.T @ a
        return 0.5 * w @ w - a.sum(), Zm @ w - 1.0

    bounds = [(0, None if C is None else C)] * n
    res = minimize(f, np.full(n, 0.01), jac=True, method="L-BFGS-B", bounds=bounds,
                   options=dict(maxiter=200000, maxfun=400000, ftol=1e-15, gtol=1e-11))
    a = res.x
    return a, Zm.T @ a


def hard_margin_nobias(Zm, M=1e3):
    """Exact hard-margin SVM without bias via the min-norm point of conv{z_i}.

    The dual max_a sum(a) - |Z^T a|^2/2, a >= 0, factorises as a = t*beta with
    beta in the simplex; then t = 1/|Z^T beta|^2 and the problem reduces to the
    minimum-norm point of the convex hull of the z_i, solved exactly by NNLS
    (sum-to-one imposed by a heavily weighted extra row).
    Returns kappa (geometric margin, 0 if not separable), N = sum(alpha).
    """
    from scipy.optimize import nnls
    n, d = Zm.shape
    A = np.vstack([Zm.T, M * np.ones((1, n))])
    b = np.r_[np.zeros(d), M]
    beta, _ = nnls(A, b, maxiter=50 * n)
    kappa = np.linalg.norm(Zm.T @ beta)
    return kappa, (1.0 / kappa**2 if kappa > 1e-6 else np.inf)


def gardner_alpha(kappa):
    return 1.0 / ((1 + kappa**2) * norm.cdf(kappa) + kappa * norm.pdf(kappa))


def experiment_3(results):
    rng = np.random.default_rng(11)
    d = 100
    loads = np.round(np.arange(0.1, 1.91, 0.1), 2)
    seeds = 20
    hard = {}
    for a_load in loads:
        n = int(round(a_load * d))
        Ns, ks = [], []
        for s in range(seeds):
            X = rng.normal(size=(n, d))
            y = rng.choice([-1.0, 1.0], size=n)
            kappa, N = hard_margin_nobias(y[:, None] * X)
            Ns.append(N)
            ks.append(kappa)
        Ns = np.array(Ns)
        hard[a_load] = dict(N_median=float(np.median(Ns)), N_q25=float(np.quantile(Ns, 0.25)),
                            N_q75=float(np.quantile(Ns, 0.75)), k_median=float(np.median(ks)),
                            frac_separable=float(np.mean(np.isfinite(Ns))))
    # cross-check NNLS against the L-BFGS-B dual on one small instance
    X = rng.normal(size=(40, 100)); y = rng.choice([-1.0, 1.0], size=40)
    a_chk, _ = dual_nobias(y[:, None] * X)
    k_chk, N_chk = hard_margin_nobias(y[:, None] * X)
    results["E3_check"] = dict(N_lbfgs=float(a_chk.sum()), N_nnls=float(N_chk))

    # soft margin through the transition
    loads_s = np.round(np.arange(0.2, 4.01, 0.2), 2)
    Csoft = 1.0
    soft = {}
    for a_load in loads_s:
        n = int(round(a_load * d))
        f_fill, f_free, f_empty, occ = [], [], [], []
        for s in range(seeds):
            X = rng.normal(size=(n, d))
            y = rng.choice([-1.0, 1.0], size=n)
            alpha, w = dual_nobias(y[:, None] * X, C=Csoft)
            o = alpha / Csoft
            f_fill.append(np.mean(o > 1 - 1e-4))
            f_empty.append(np.mean(o < 1e-4))
            f_free.append(1 - f_fill[-1] - f_empty[-1])
            occ.append(o.sum() / n)
        soft[a_load] = dict(fill=float(np.mean(f_fill)), free=float(np.mean(f_free)),
                            empty=float(np.mean(f_empty)), mean_occ=float(np.mean(occ)))

    kap = np.linspace(0.0, 3.0, 600)
    ag = gardner_alpha(kap)
    results["E3"] = dict(d=d, seeds=seeds, hard={str(k): v for k, v in hard.items()},
                         soft={str(k): v for k, v in soft.items()}, C_soft=Csoft)

    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.8))
    ax = axs[0]
    L = np.array(list(hard.keys()))
    Nm = np.array([hard[k]["N_median"] for k in L])
    lo = Nm - np.array([hard[k]["N_q25"] for k in L])
    hi = np.array([hard[k]["N_q75"] for k in L]) - Nm
    fin = np.isfinite(Nm) & np.isfinite(hi)
    kk = np.linspace(0.02, 3.5, 800)
    ax.semilogy(gardner_alpha(kk), 1 / kk**2, color=INK, lw=1.2,
                label=r"Gardner: $N=1/\kappa^2$ on $\alpha_c(\kappa)$")
    ax.errorbar(L[fin], Nm[fin], yerr=[lo[fin], hi[fin]], fmt="o", ms=3.5, color=C1,
                mfc=C1, mec="white", mew=0.4, elinewidth=0.9, capsize=0,
                label=fr"simulation, $d={d}$ (median, IQR)")
    ax.axvline(2.0, color=INK2, lw=0.8, ls="--")
    ax.text(1.96, 0.13, r"$\alpha=2$", color=INK2, fontsize=7.5, ha="right")
    ax.set_xlim(0, 2.1)
    ax.set_ylim(0.08, 2e4)
    ax.set_xlabel(r"load $\alpha=n/d$")
    ax.set_ylabel(r"total occupation $N=\sum_i\alpha_i$")
    ax.set_title("(a) hard margin (bosonic)", loc="left")
    ax.legend(frameon=False, loc="upper left")
    ax = axs[1]
    Ls = np.array(list(soft.keys()))
    ax.plot(Ls, [soft[k]["fill"] for k in Ls], "-o", ms=3, color=C1, label=r"filled, $n_i=1$")
    ax.plot(Ls, [soft[k]["free"] for k in Ls], "-s", ms=3, color=C2, label=r"Fermi surface, $0<n_i<1$")
    ax.plot(Ls, [soft[k]["empty"] for k in Ls], "-^", ms=3, color=C3, label=r"empty, $n_i=0$")
    ax.axvline(2.0, color=INK2, lw=0.8, ls="--")
    ax.set_ylim(0, 1)
    ax.set_xlabel(r"load $\alpha=n/d$")
    ax.set_ylabel("fraction of sites")
    ax.set_title(fr"(b) soft margin, $C={Csoft:g}$ (fermionic)", loc="left")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_condensation.pdf"))
    fig.savefig(os.path.join(FIG, "fig_condensation.png"))
    plt.close(fig)


if __name__ == "__main__":
    res = {}
    experiment_1_2(res)
    experiment_3(res)
    with open(os.path.join(HERE, "results.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    print(json.dumps(res["E12"], indent=1, default=float))
    for k, v in res["E3"]["hard"].items():
        print("hard", k, v)
    for k, v in res["E3"]["soft"].items():
        print("soft", k, v)
