"""Section 11.5 (Decomposition by cut-sets): the SVM dual decomposes over the
connected components of the kernel graph once the bias is fixed.

Two clusters of labelled points are placed so far apart that the RBF kernel
between them is exactly zero in double precision. For a fixed bias b the dual
    max  sum_i (1 - b y_i) alpha_i - 1/2 alpha^T Q alpha,  0 <= alpha <= C
separates into one box-constrained QP per cluster. The single cut-set variable
is the charge q_k = sum_{i in k} y_i alpha_i carried by each cluster, and b is
found from the one neutrality condition q_1(b) + q_2(b) = 0. The result is
compared with the full SVM (LIBSVM, polished on its active set).
Writes results_cutset.json.
"""
import json
import numpy as np
from scipy.optimize import minimize, brentq
from sklearn.svm import SVC

rng = np.random.default_rng(7)
C, sigma = 1.0, 1.0


def cluster(center, n_pos, n_neg, shift=1.0):
    Xp = rng.normal(size=(n_pos, 2)) + center + [shift, 0]
    Xn = rng.normal(size=(n_neg, 2)) + center - [shift, 0]
    return np.vstack([Xp, Xn]), np.r_[np.ones(n_pos), -np.ones(n_neg)]


XA, yA = cluster(np.array([0.0, 0.0]), 25, 15)      # more +1 points
XB, yB = cluster(np.array([100.0, 0.0]), 12, 28)    # more -1 points
X = np.vstack([XA, XB])
y = np.r_[yA, yB]
blocks = [np.arange(len(yA)), len(yA) + np.arange(len(yB))]

D2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
K = np.exp(-D2 / (2 * sigma ** 2))
Q = (y[:, None] * y[None, :]) * K
cross = float(np.abs(K[np.ix_(blocks[0], blocks[1])]).max())


def polish(Qb, g, a, tol=1e-9):
    """Exact solution of max g.a - 1/2 a^T Q a on [0,C]^n from a near-optimal a."""
    for _ in range(20):
        grad = g - Qb @ a
        lo = (a < tol) & (grad <= 0)
        hi = (a > C - tol) & (grad >= 0)
        free = ~(lo | hi)
        a_new = np.where(hi, C, 0.0).astype(float)
        if free.any():
            rhs = g[free] - Qb[np.ix_(free, ~free)] @ a_new[~free]
            a_new[free] = np.linalg.solve(Qb[np.ix_(free, free)], rhs)
        if np.all(a_new >= -1e-12) and np.all(a_new <= C + 1e-12):
            return np.clip(a_new, 0, C)
        a = np.clip(a_new, 0, C)
    return a


def block_solution(idx, b):
    Qb = Q[np.ix_(idx, idx)]
    g = 1 - b * y[idx]
    f = lambda a: 0.5 * a @ Qb @ a - g @ a
    jac = lambda a: Qb @ a - g
    res = minimize(f, np.full(len(idx), C / 2), jac=jac, method="L-BFGS-B",
                   bounds=[(0, C)] * len(idx), options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 10000})
    return polish(Qb, g, res.x)


def charges(b):
    return [float(y[idx] @ block_solution(idx, b)) for idx in blocks]


# decomposed solution: one-dimensional root in b
b_dec = brentq(lambda b: sum(charges(b)), -1.0, 1.0, xtol=1e-14)
alpha_dec = np.zeros(len(y))
for idx in blocks:
    alpha_dec[idx] = block_solution(idx, b_dec)
q_dec = charges(b_dec)

# full SVM
svc = SVC(kernel="precomputed", C=C, tol=1e-12).fit(K, y)
alpha_full = np.zeros(len(y))
alpha_full[svc.support_] = np.abs(svc.dual_coef_[0])
b_full = float(svc.intercept_[0])
# polish full solution on its active set (free set + bias)
for _ in range(5):
    free = (alpha_full > 1e-9) & (alpha_full < C - 1e-9)
    bound = alpha_full >= C - 1e-9
    nf = free.sum()
    M = np.zeros((nf + 1, nf + 1))
    M[:nf, :nf] = Q[np.ix_(free, free)]
    M[:nf, nf] = y[free]
    M[nf, :nf] = y[free]
    rhs = np.r_[1 - Q[np.ix_(free, bound)] @ np.full(bound.sum(), C), -C * y[bound].sum()]
    sol = np.linalg.solve(M, rhs)
    alpha_full = np.where(bound, C, 0.0)
    alpha_full[free] = sol[:nf]
    b_full = float(sol[nf])

res = {
    "n_points": [len(yA), len(yB)],
    "labels_per_cluster": {"A": [int((yA > 0).sum()), int((yA < 0).sum())],
                           "B": [int((yB > 0).sum()), int((yB < 0).sum())]},
    "max_cross_kernel": cross,
    "b_decomposed": b_dec, "b_full": b_full,
    "charges_decomposed": q_dec,
    "max_alpha_difference": float(np.abs(alpha_dec - alpha_full).max()),
    "bias_difference": abs(b_dec - b_full),
    "n_support": int((alpha_full > 1e-9).sum()),
}
json.dump(res, open("results_cutset.json", "w"), indent=2)
print(json.dumps(res, indent=1))


# ----------------------------------------------------------------- figure
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "dejavuserif", "font.size": 9})
POS, NEG = "#257de0", "#f47230"


def fig_cutset(path="../figures/fig_cutset"):
    fig = plt.figure(figsize=(10.0, 3.3))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.15], wspace=0.32)
    for k, (idx, name) in enumerate(zip(blocks, ["A", "B"])):
        ax = fig.add_subplot(gs[0, k])
        Xk, yk, ak = X[idx], y[idx], alpha_dec[idx]
        lo, hi = Xk.min(0) - 1.2, Xk.max(0) + 1.2
        gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], 220), np.linspace(lo[1], hi[1], 220))
        G = np.c_[gx.ravel(), gy.ravel()]
        Kg = np.exp(-((G[:, None, :] - Xk[None, :, :]) ** 2).sum(-1) / (2 * sigma ** 2))
        f = (Kg @ (ak * yk) + b_dec).reshape(gx.shape)
        ax.contour(gx, gy, f, levels=[0], colors="k", linewidths=1.4)
        ax.contour(gx, gy, f, levels=[-1, 1], colors="k", linewidths=0.8, linestyles="--")
        for lab, col, mk in [(1, POS, "o"), (-1, NEG, "s")]:
            m = yk == lab
            ax.scatter(Xk[m, 0], Xk[m, 1], c=col, marker=mk, s=16, zorder=3,
                       label="$y=+1$" if lab > 0 else "$y=-1$")
        sv = ak > 1e-9
        free = sv & (ak < C - 1e-9)
        ax.scatter(Xk[sv & ~free, 0], Xk[sv & ~free, 1], s=70, facecolors="none", edgecolors="k", lw=0.9, zorder=4)
        ax.scatter(Xk[free, 0], Xk[free, 1], s=70, facecolors="none", edgecolors="k", lw=0.9, ls="--", zorder=4)
        q = q_dec[k]
        ax.set_title(f"({'ab'[k]}) cluster {name}: charge $q_{name}={q:+.3f}$")
        ax.set_xlabel("$x_1$")
        if k == 0:
            ax.set_ylabel("$x_2$")
            ax.legend(loc="upper left", fontsize=7.5, frameon=True, framealpha=0.85)
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
    ax = fig.add_subplot(gs[0, 2])
    bs = np.linspace(-0.6, 0.6, 61)
    qs = np.array([charges(b) for b in bs])
    ax.plot(bs, qs[:, 0], color=POS, lw=1.8, label="$q_A(b)$")
    ax.plot(bs, -qs[:, 1], color=NEG, lw=1.8, label="$-q_B(b)$")
    ax.axvline(b_dec, color="0.4", ls=":", lw=1)
    ax.plot([b_dec], [q_dec[0]], "ko", ms=5, zorder=5)
    ax.annotate(f"$b^*={b_dec:.4f}$\n$q_A=-q_B={q_dec[0]:.3f}$", (b_dec, q_dec[0]),
                xytext=(-0.58, 0.95), fontsize=8, arrowprops=dict(arrowstyle="-", color="0.4", lw=0.8))
    ax.set_xlabel("bias $b$")
    ax.set_ylabel(r"charge $q_k=\sum_{i\in k}y_i\alpha_i$")
    ax.set_title("(c) matching through the cut-set")
    ax.legend(frameon=False, fontsize=8, loc="upper center")
    ax.grid(alpha=0.3)
    fig.savefig(path + ".pdf", bbox_inches="tight")
    fig.savefig(path + ".png", dpi=200, bbox_inches="tight")
    plt.close(fig)


fig_cutset()
