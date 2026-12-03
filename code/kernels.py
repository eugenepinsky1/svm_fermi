"""Section 3.3: a kernel changes the interaction, not the statistics.

Hard-margin SVM with an RBF kernel on the data of Example 2 (not linearly
separable). For every bandwidth sigma the Gram matrix is positive definite,
so the hard-margin (Bose) SVM exists. As sigma decreases the interaction range
shrinks, every point becomes a support vector and N = sum_i alpha_i -> n
(an ideal gas); as sigma increases the kernel approaches the linear one, for
which no separating hyperplane exists, and N diverges (approach to
condensation). Writes results_kernels.json.
"""
import json
import numpy as np
from sklearn.svm import SVC
from schematics import example_data

X, y, _ = example_data(True)
D2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
out = {"n": int(len(y)), "rows": []}
for sigma in (0.1, 0.3, 0.5, 1.0, 2.0, 4.0):
    K = np.exp(-D2 / (2 * sigma ** 2))
    s = SVC(kernel="precomputed", C=1e10, tol=1e-12).fit(K, y)
    a = np.zeros(len(y))
    a[s.support_] = np.abs(s.dual_coef_[0])
    f = K @ (a * y) + s.intercept_[0]
    out["rows"].append({"sigma": sigma, "n_support": int((a > 1e-8).sum()), "N": float(a.sum()),
                        "min_margin": float((y * f).min()), "min_eig_K": float(np.linalg.eigvalsh(K).min())})
json.dump(out, open("results_kernels.json", "w"), indent=2)
for r in out["rows"]:
    print(r)


# ----------------------------------------------------------------- figure: kernels on Example 2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "dejavuserif", "font.size": 8})
PLUS, MINUS, INK2 = "#257de0", "#f47230", "#6b6b6b"


def kfun(name, A, B):
    G = A @ B.T
    if name == "linear":
        return G
    if name == "cubic":
        return (G + 1) ** 3
    sig = {"rbf1": 1.0, "rbf05": 0.5}[name]
    d2 = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * G
    return np.exp(-d2 / (2 * sig ** 2))


def fig_kernels(path="../figures/fig_kernels"):
    cases = [("linear", 1.0, "(a) linear, soft margin $C=1$"),
             ("cubic", 1e8, "(b) cubic, hard margin"),
             ("rbf1", 1e8, r"(c) RBF $\sigma=1$, hard margin"),
             ("rbf05", 1e8, r"(d) RBF $\sigma=0.5$, hard margin")]
    fig, axs = plt.subplots(2, 4, figsize=(8.2, 4.4), gridspec_kw=dict(height_ratios=[1.25, 1.0]))
    gx, gy = np.meshgrid(np.linspace(-1.0, 3.6, 230), np.linspace(-0.6, 4.6, 230))
    G = np.c_[gx.ravel(), gy.ravel()]
    res = []
    for j, (name, C, title) in enumerate(cases):
        K = kfun(name, X, X)
        s = SVC(kernel="precomputed", C=C, tol=1e-12, max_iter=10 ** 7).fit(K, y)
        a = np.zeros(len(y)); a[s.support_] = np.abs(s.dual_coef_[0])
        q = a * y; b = s.intercept_[0]
        f = K @ q + b
        fg = (kfun(name, G, X) @ q + b).reshape(gx.shape)
        ax = axs[0, j]
        ax.contourf(gx, gy, fg, levels=[-1, 1], colors=["#eeeeee"])
        ax.contour(gx, gy, fg, levels=[0], colors="k", linewidths=1.2)
        ax.contour(gx, gy, fg, levels=[-1], colors=MINUS, linewidths=0.8, linestyles="--")
        ax.contour(gx, gy, fg, levels=[1], colors=PLUS, linewidths=0.8, linestyles="--")
        for lab, c in [(1, PLUS), (-1, MINUS)]:
            m = y == lab
            ax.scatter(X[m, 0], X[m, 1], s=22, c=c, edgecolors="white", lw=0.5, zorder=3)
        sv = a > 1e-8
        capped = a >= C - 1e-6
        ax.scatter(X[sv & capped, 0], X[sv & capped, 1], s=75, facecolors="none", edgecolors="k", lw=0.9, zorder=4)
        ax.scatter(X[sv & ~capped, 0], X[sv & ~capped, 1], s=75, facecolors="none", edgecolors="k", lw=0.9,
                   ls="--", zorder=4)
        ax.set_xlim(-1.0, 3.6); ax.set_ylim(-0.6, 4.6); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(title, loc="left", fontsize=8.5)
        # bottom: projection onto w in the transformed space
        ax = axs[1, j]
        m = y * f
        ax.axvspan(-1, 1, color="#eeeeee", zorder=0)
        ax.axvline(0, color="k", lw=1.0)
        for v, c in [(-1, MINUS), (1, PLUS)]:
            ax.axvline(v, color=c, lw=0.8, ls="--")
        order = np.argsort(f)
        yy = np.empty(len(y)); yy[order] = np.arange(len(y))
        for lab, c in [(1, PLUS), (-1, MINUS)]:
            mm = y == lab
            ax.scatter(np.clip(f[mm], -4.8, 4.8), yy[mm], s=20, c=c, edgecolors="white", lw=0.5, zorder=3)
        ax.scatter(np.clip(f[sv], -4.8, 4.8), yy[sv], s=60, facecolors="none", edgecolors="k", lw=0.8, zorder=4)
        ax.set_xlim(-5, 5); ax.set_yticks([])
        ax.set_xlabel(r"score $f(\mathbf{x}_i)$: projection on $\mathbf{w}$", fontsize=8)
        inside = int(((m < 1 - 1e-6)).sum())
        N = float(a.sum())
        stat = "Fermi" if C < 1e3 else "Bose"
        ax.set_title(f"{stat}, $N={N:.3g}$", loc="left", fontsize=8)
        res.append({"kernel": name, "C": C, "N": N, "n_support": int(sv.sum()), "n_inside_band": inside,
                    "min_margin": float(m.min())})
    fig.tight_layout(h_pad=1.0, w_pad=0.6)
    fig.savefig(path + ".pdf")
    fig.savefig(path + ".png", dpi=200)
    plt.close(fig)
    return res


out["figure"] = fig_kernels()
# hard margin with the linear and quadratic kernels does not exist
for name, deg in [("linear", None), ("quadratic", 2)]:
    K = X @ X.T if deg is None else (X @ X.T + 1) ** deg
    s = SVC(kernel="precomputed", C=1e8, tol=1e-10, max_iter=10 ** 7).fit(K, y)
    a = np.zeros(len(y)); a[s.support_] = np.abs(s.dual_coef_[0])
    out["hard_" + name] = {"min_margin": float((y * (K @ (a * y) + s.intercept_[0])).min())}
json.dump(out, open("results_kernels.json", "w"), indent=2)
print(out["figure"], out["hard_linear"], out["hard_quadratic"])
