"""The Iris data as Bose and Fermi systems (Section "The Iris Data").

Figures (written to ../figures):
  fig_iris_flower      schematic flower with the four measured features (own drawing)
  fig_iris_hist        histograms of the four features by species (seaborn)
  fig_iris_scatter     all 150 flowers in the petal and sepal planes
  fig_iris_hard        hard-margin SVMs (Bose): setosa vs versicolor / virginica, petal and sepal
  fig_iris_soft        soft-margin SVM (Fermi): versicolor vs virginica, petal and sepal, C = 1
  fig_iris_thermo      residual-entropy laws and the condensation sweep
Numbers quoted in the paper are written to results_iris.json.

The features are used in their original units (cm), without standardization, so that the
figures can be read directly; all four features are lengths of comparable size.
"""
import json
import os
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.svm import SVC
from scipy.special import expit
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch
import seaborn as sns

from experiments import solve_T, binary_entropy, INK, INK2
from bose_residual import S_B, solve_bose

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "figures")
SPECIES = ["setosa", "versicolor", "virginica"]
COL = {"setosa": "#257de0", "versicolor": "#f47230", "virginica": "#00b894"}
GRID = "#e6e6e6"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                     "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def load():
    d = load_iris()
    return d.data, np.array(SPECIES)[d.target]


PETAL, SEPAL = (2, 3), (0, 1)
FNAME = ["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"]


def pair(X, sp, a, b, feats):
    m = (sp == a) | (sp == b)
    return X[m][:, feats], np.where(sp[m] == a, 1.0, -1.0)


# ------------------------------------------------------------------ exact SVMs
def merge_duplicates(Xs, ys):
    """Merge identical labelled points into one site of multiplicity k (capacity kC)."""
    key = np.c_[Xs, ys]
    uniq, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    return uniq[:, :-1], uniq[:, -1], cnt, inv.ravel()


def soft_exact(Xs, ys, C):
    """Soft-margin SVM with the KKT system solved exactly on the active set.

    Identical points are merged first, so the dual is non-degenerate; the occupation of a merged
    site is then shared equally by its copies, which is the maximum-entropy split (Corollary 1).
    """
    Xu, yu, k, inv = merge_duplicates(Xs, ys)
    cap = C * k
    # LIBSVM with per-site capacities kC (sample weights)
    svc = SVC(kernel="linear", C=C, tol=1e-12, shrinking=False, max_iter=-1)
    svc.fit(Xu, yu, sample_weight=k.astype(float))
    a = np.zeros(len(yu)); a[svc.support_] = np.abs(svc.dual_coef_[0])
    tol = 1e-6
    F = np.where((a > tol * cap) & (a < cap * (1 - tol)))[0]
    B = np.where(a >= cap * (1 - tol))[0]
    G = Xu @ Xu.T
    wB = (cap[B] * yu[B])[None, :] @ G[np.ix_(B, F)] if len(B) else np.zeros((1, len(F)))
    A = np.zeros((len(F) + 1, len(F) + 1)); r = np.zeros(len(F) + 1)
    A[:len(F), :len(F)] = (yu[F][:, None] * yu[F][None, :]) * G[np.ix_(F, F)]
    A[:len(F), -1] = yu[F]
    r[:len(F)] = 1.0 - yu[F] * wB.ravel()
    A[-1, :len(F)] = yu[F]
    r[-1] = -(cap[B] * yu[B]).sum()
    try:
        sol = np.linalg.solve(A, r)
    except np.linalg.LinAlgError:          # no or collinear free sites: keep the LIBSVM solution
        sol = np.r_[a[F], -svc.intercept_[0] if False else svc.intercept_[0]]
    au = np.zeros(len(yu)); au[B] = cap[B]; au[F] = sol[:-1]
    w = Xu.T @ (au * yu); b = sol[-1]
    alpha = au[inv] / k[inv]                       # equal split among copies
    m = ys * (Xs @ w + b)
    V0 = 0.5 * w @ w + C * np.maximum(0, 1 - m).sum()
    return dict(w=w, b=b, alpha=alpha, m=m, V0=V0, libsvm_alpha=None)


def maxent_on_face(Xs, ys, C, r, tol=1e-7):
    """Maximum-entropy occupations on the optimal face (Corollary 1).

    Points strictly inside the margin are filled (alpha = C), points beyond it are empty, and the
    points exactly on the margin share the remaining weight; among all such solutions we take the
    one of maximal fermionic entropy C * sum_i S(alpha_i / C).
    """
    from scipy.optimize import minimize
    m = r["m"]
    on = np.where(np.abs(m - 1) < tol)[0]
    inside = np.where(m < 1 - tol)[0]
    wB = Xs[inside].T @ (C * ys[inside])
    target_w, target_q = r["w"] - wB, -(C * ys[inside]).sum()
    Zon = ys[on][:, None] * Xs[on]
    cons = [{"type": "eq", "fun": lambda a: Zon.T @ a - target_w},
            {"type": "eq", "fun": lambda a: ys[on] @ a - target_q}]
    clipn = lambda a: np.clip(a / C, 1e-12, 1 - 1e-12)
    f = lambda a: -C * binary_entropy(clipn(a)).sum()
    jac = lambda a: np.log(clipn(a) / (1 - clipn(a)))
    a0 = r["alpha"][on].clip(1e-6 * C, C * (1 - 1e-6))
    sol = minimize(f, a0, jac=jac, constraints=cons, bounds=[(0, C)] * len(on), method="SLSQP",
                   options=dict(ftol=1e-15, maxiter=1000))
    best = sol.x if (f(sol.x) <= f(r["alpha"][on]) and np.abs(Zon.T @ sol.x - target_w).max() < 1e-8) \
        else r["alpha"][on]
    alpha = np.zeros(len(ys)); alpha[inside] = C; alpha[on] = best
    return alpha, on


def hard_exact(Xs, ys):
    """Hard-margin SVM: a soft margin whose cap never binds, polished on the active set."""
    r = soft_exact(Xs, ys, C=1e5)
    assert r["alpha"].max() < 1e4 and (r["m"] > 1 - 1e-9).all()
    return r


# ------------------------------------------------------------------ figures
def fig_flower():
    """Schematic iris flower: three large sepals (falls) and three narrow petals (standards)."""
    fig, ax = plt.subplots(figsize=(3.0, 3.0))
    sep_col, pet_col = "#8f86d6", "#5a4fc0"
    for k, ang in enumerate([-90, 30, 150]):
        t = np.radians(ang)
        c = 0.95 * np.array([np.cos(t), np.sin(t)])
        ax.add_patch(Ellipse(c, 1.9, 1.05, angle=ang, fc=sep_col, ec="white", lw=1.2, alpha=0.95, zorder=1))
    for ang in [90, 210, 330]:
        t = np.radians(ang)
        c = 0.62 * np.array([np.cos(t), np.sin(t)])
        ax.add_patch(Ellipse(c, 1.25, 0.42, angle=ang, fc=pet_col, ec="white", lw=1.2, zorder=2))
    ax.add_patch(Ellipse((0, 0), 0.32, 0.32, fc="#f2c94c", ec="white", lw=1, zorder=3))
    arr = dict(arrowstyle="<->", mutation_scale=7, color="white", lw=1.1)
    # sepal (bottom): length along its axis, width across
    ax.add_patch(FancyArrowPatch((0, -0.05 - 0.0), (0, -1.9), zorder=4, **arr))
    ax.add_patch(FancyArrowPatch((-0.52, -1.05), (0.52, -1.05), zorder=4, **arr))
    # petal (top): length along its axis, width across
    ax.add_patch(FancyArrowPatch((0, 0.05), (0, 1.24), zorder=4, **arr))
    ax.add_patch(FancyArrowPatch((-0.2, 0.66), (0.2, 0.66), zorder=4, **arr))
    kw = dict(fontsize=7.5, color=INK)
    ax.text(0.62, -1.62, "sepal\nlength", ha="left", va="center", **kw)
    ax.annotate("sepal width", (0.5, -1.05), (1.05, -0.62), ha="left", va="center",
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6), **kw)
    ax.text(0.25, 1.35, "petal length", ha="left", va="center", **kw)
    ax.annotate("petal width", (0.2, 0.66), (0.75, 0.95), ha="left", va="center",
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6), **kw)
    ax.set_xlim(-2.0, 2.0); ax.set_ylim(-2.05, 1.6); ax.set_aspect("equal"); ax.axis("off")
    save(fig, "fig_iris_flower")


def fig_hist():
    """Histograms of the four features by species (this is the code shown in Listing 1)."""
    iris = load_iris(as_frame=True)
    df = iris.frame.rename(columns={"target": "species"})
    df["species"] = df["species"].map(dict(enumerate(iris.target_names)))
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 4.4))
    for i, (ax, feature) in enumerate(zip(axes.ravel(), iris.feature_names)):
        sns.histplot(data=df, x=feature, hue="species", bins=20, element="step",
                     alpha=0.35, palette=COL, ax=ax, legend=(i == 0))
    fig.tight_layout()
    save(fig, "fig_iris_hist")


def scatter_species(ax, X, sp, feats, which=SPECIES, s=16):
    for name in which:
        m = sp == name
        ax.scatter(X[m, feats[0]], X[m, feats[1]], s=s, c=COL[name], edgecolors="white",
                   linewidths=0.4, alpha=0.9, label=name, zorder=3)


def fig_scatter(X, sp):
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.8))
    for ax, feats, t in [(axs[0], PETAL, "(a) petal features"), (axs[1], SEPAL, "(b) sepal features")]:
        scatter_species(ax, X, sp, feats)
        ax.set_xlabel(FNAME[feats[0]]); ax.set_ylabel(FNAME[feats[1]]); ax.set_title(t, loc="left")
        ax.grid(color=GRID, lw=0.5)
    axs[0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    save(fig, "fig_iris_scatter")


def draw_svm(ax, r, xl, yl, sv_scale=None, fermi=False, C=1.0, Xs=None, ys=None):
    w, b = r["w"], r["b"]
    xs = np.linspace(*xl, 200)
    line = lambda c: (c - b - w[0] * xs) / w[1]
    ax.fill_between(xs, line(-1), line(1), color="#f1f1f1", lw=0, zorder=0)
    ax.plot(xs, line(0), color=INK, lw=1.2, zorder=1)
    ax.plot(xs, line(1), color=INK2, lw=0.9, ls="--", zorder=1)
    ax.plot(xs, line(-1), color=INK2, lw=0.9, ls="--", zorder=1)
    a = r["alpha"]
    if fermi:
        n = a / C
        filled, free = n > 1 - 1e-6, (n > 1e-6) & (n < 1 - 1e-6)
        ax.scatter(Xs[filled, 0], Xs[filled, 1], s=60, facecolors="none", edgecolors=INK, lw=1.0, zorder=4)
        ax.scatter(Xs[free, 0], Xs[free, 1], s=80, facecolors="none", edgecolors=INK, lw=1.0,
                   linestyle=(0, (2, 1.5)), zorder=4)
    else:
        sv = a > 1e-8
        ax.scatter(Xs[sv, 0], Xs[sv, 1], s=90, facecolors="none", edgecolors=INK, lw=1.1, zorder=4)
    ax.set_xlim(*xl); ax.set_ylim(*yl)
    ax.grid(color=GRID, lw=0.5)


def fig_hard(X, sp, res):
    fig, axs = plt.subplots(2, 2, figsize=(6.6, 5.6))
    lims = {PETAL: ((0.5, 7.2), (-0.2, 2.8)), SEPAL: ((4.0, 8.2), (1.8, 4.6))}
    for row, feats, fn in [(0, PETAL, "petal"), (1, SEPAL, "sepal")]:
        for col, other in enumerate(["versicolor", "virginica"]):
            ax = axs[row, col]
            Xs, ys = pair(X, sp, "setosa", other, feats)
            r = res[f"hard_{fn}_{other}"]
            scatter_species(ax, X, sp, feats, which=["setosa", other])
            draw_svm(ax, r["_r"], *lims[feats], Xs=Xs, ys=ys)
            ax.set_xlabel(FNAME[feats[0]]); ax.set_ylabel(FNAME[feats[1]])
            ax.set_title(f"({'abcd'[2*row+col]}) {fn}: setosa vs {other}", loc="left")
            ax.text(0.98, 0.04, f"width {r['width']:.2f}\n$N=\\Sigma\\alpha_i={r['N']:.2f}$",
                    transform=ax.transAxes, ha="right", va="bottom", fontsize=7,
                    bbox=dict(fc="white", ec=GRID, pad=2))
            ax.legend(frameon=False, loc="upper left", fontsize=6.5)
    fig.tight_layout()
    save(fig, "fig_iris_hard")


def fig_soft(X, sp, res, C):
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.9))
    lims = {PETAL: ((2.8, 7.2), (0.8, 2.7)), SEPAL: ((4.7, 8.1), (1.9, 3.9))}
    for ax, feats, fn, t in [(axs[0], PETAL, "petal", "(a)"), (axs[1], SEPAL, "sepal", "(b)")]:
        Xs, ys = pair(X, sp, "versicolor", "virginica", feats)
        r = res[f"soft_{fn}"]
        scatter_species(ax, X, sp, feats, which=["versicolor", "virginica"])
        draw_svm(ax, r["_r"], *lims[feats], fermi=True, C=C, Xs=Xs, ys=ys)
        ax.set_xlabel(FNAME[feats[0]]); ax.set_ylabel(FNAME[feats[1]])
        ax.set_title(f"{t} {fn}: versicolor vs virginica, $C={C:g}$", loc="left")
        ax.text(0.98, 0.04, f"filled {r['filled']}, free {r['free']}, empty {r['empty']}",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=7,
                bbox=dict(fc="white", ec=GRID, pad=2))
    axs[0].legend(frameon=False, loc="upper left", fontsize=6.5)
    fig.tight_layout()
    save(fig, "fig_iris_soft")


# ------------------------------------------------------------------ thermodynamics
def fermi_slope(Xs, ys, C, r, temps):
    Z = np.hstack([ys[:, None] * Xs, ys[:, None]])
    th = np.r_[r["w"], r["b"]]
    out = []
    for T in sorted(temps, reverse=True):
        th, V, n, m, g = solve_T(Z, C, T, th)
        out.append((T, (V - r["V0"]) / T))
    return out


def bose_slope(Xs, ys, C, r, temps):
    Z = np.hstack([ys[:, None] * Xs, ys[:, None]])
    th = np.r_[2 * r["w"], 2 * r["b"]]
    V0 = 0.5 * r["w"] @ r["w"]
    out = []
    for T in sorted(temps, reverse=True):
        th, V, al = solve_bose(Z, C, T, th)
        out.append((T, (V - V0) / T))
    return out


def separable(Xs, ys):
    from scipy.optimize import linprog
    A = -(ys[:, None] * np.hstack([Xs, np.ones((len(ys), 1))]))
    return linprog(np.zeros(3), A_ub=A, b_ub=-np.ones(len(ys)), bounds=[(None, None)] * 3).status == 0


def hard_primal(Xs, ys):
    """Hard-margin SVM in the primal (three variables in the plane), solved by SLSQP."""
    from scipy.optimize import minimize
    Z = np.hstack([ys[:, None] * Xs, ys[:, None]])
    th0 = np.linalg.lstsq(Z, np.ones(len(ys)), rcond=None)[0] * 2
    sol = minimize(lambda t: 0.5 * t[:2] @ t[:2], th0, jac=lambda t: np.r_[t[:2], 0.0],
                   constraints=[{"type": "ineq", "fun": lambda t: Z @ t - 1, "jac": lambda t: Z}],
                   method="SLSQP", options=dict(ftol=1e-15, maxiter=2000))
    return sol.x[:2]


def condensation_sweep(X, sp, C):
    """Shift setosa towards versicolor (petal plane) and follow N for hard and soft margins.

    The shift s moves every setosa flower by s times the vector joining the class means;
    s_c, the largest shift that keeps the classes separable, is found by bisection.
    """
    Xs0, ys = pair(X, sp, "setosa", "versicolor", PETAL)
    d = Xs0[ys < 0].mean(0) - Xs0[ys > 0].mean(0)
    shifted = lambda s: Xs0 + np.where(ys[:, None] > 0, s * d, 0.0)
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if separable(shifted(mid), ys) else (lo, mid)
    sc = lo
    grid = np.r_[np.linspace(0, 0.9 * sc, 30), sc - sc * np.logspace(-1, -3, 15)]
    rows = []
    for s in grid:
        Xs = shifted(s)
        wh = hard_primal(Xs, ys)                    # N = sum alpha = ||w||^2 for the hard margin
        so = soft_exact(Xs, ys, C)
        rows.append(dict(shift=float(s), N_hard=float(wh @ wh),
                         width_hard=float(2 / np.linalg.norm(wh)), N_soft=float(so["alpha"].sum())))
    for s in np.linspace(sc, min(1.0, 1.4 * sc), 8)[1:]:
        so = soft_exact(shifted(s), ys, C)
        rows.append(dict(shift=float(s), N_hard=float("nan"), width_hard=0.0, N_soft=float(so["alpha"].sum())))
    return rows, sc


def fig_thermo(res, C):
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.7))
    ax = axs[0]
    for key, lab, c in [("soft_petal", "Fermi: versicolor/virginica (petal)", COL["virginica"]),
                        ("soft_sepal", "Fermi: versicolor/virginica (sepal)", "#8e6bd8"),
                        ("hard_petal_versicolor", "Bose: setosa/versicolor (petal)", COL["versicolor"]),
                        ("hard_petal_virginica", "Bose: setosa/virginica (petal)", COL["setosa"])]:
        r = res[key]; T, sl = np.array(r["slopes"]).T
        ax.plot(T, sl / r["S_res"], "o-", ms=3, color=c, lw=1, label=lab)
    ax.axhline(1, color=INK, lw=0.8, ls=":")
    ax.set_xscale("log"); ax.invert_xaxis()
    ax.set_xlabel("temperature $T$"); ax.set_ylabel(r"$[V(T)-V(0)]/(T\,S_{\mathrm{res}})$")
    ax.set_title("(a) residual-entropy laws", loc="left"); ax.legend(frameon=False, fontsize=6.3)
    ax.grid(color=GRID, lw=0.5)
    ax = axs[1]
    rows = res["sweep"]
    s = np.array([r["shift"] for r in rows]); Nh = np.array([r["N_hard"] for r in rows])
    Ns = np.array([r["N_soft"] for r in rows])
    ok = np.isfinite(Nh)
    ax.plot(s[ok], Nh[ok], "-", color=COL["setosa"], lw=1.4, label="hard margin (Bose)")
    ax.plot(s, Ns, "-", color=COL["versicolor"], lw=1.4, label=f"soft margin, $C={C:g}$ (Fermi)")
    if res["sweep_sc"] is not None:
        ax.axvline(res["sweep_sc"], color=INK2, lw=0.8, ls=":")
        ax.text(res["sweep_sc"] + 0.01, 1.0, "separability\nlost", ha="left", fontsize=6.5, color=INK2)
    ax.set_yscale("log"); ax.set_ylim(0.5, 1e4)
    ax.set_xlabel("shift of setosa towards versicolor (fraction of mean distance)")
    ax.set_ylabel(r"total occupation $N=\Sigma_i\alpha_i$")
    ax.set_title("(b) condensation", loc="left"); ax.legend(frameon=False, fontsize=6.5, loc="upper left")
    ax.grid(color=GRID, lw=0.5)
    fig.tight_layout()
    save(fig, "fig_iris_thermo")


def main():
    np.seterr(over="ignore")
    X, sp = load()
    C = 1.0
    res = {}
    temps = [1e-2, 3e-3, 1e-3, 3e-4, 1e-4]
    for fn, feats in [("petal", PETAL), ("sepal", SEPAL)]:
        for other in ["versicolor", "virginica"]:
            Xs, ys = pair(X, sp, "setosa", other, feats)
            r = hard_exact(Xs, ys)
            a = r["alpha"]
            e = dict(_r=r, width=float(2 / np.linalg.norm(r["w"])), N=float(a.sum()),
                     w=r["w"].tolist(), b=float(r["b"]), n_sv=int((a > 1e-8).sum()),
                     sv=[[*Xs[i].tolist(), int(ys[i]), float(a[i])] for i in np.where(a > 1e-8)[0]],
                     pressure=float(0.5 * (r["w"] @ r["w"]) / len(ys)))
            if fn == "petal":
                e["S_res"] = float(C * S_B(a / C).sum())
                e["slopes"] = bose_slope(Xs, ys, C, r, temps)
            res[f"hard_{fn}_{other}"] = e
        Xs, ys = pair(X, sp, "versicolor", "virginica", feats)
        raw = SVC(kernel="linear", C=C, tol=1e-12).fit(Xs, ys)
        a_raw = np.zeros(len(ys)); a_raw[raw.support_] = np.abs(raw.dual_coef_[0])
        n_raw = np.clip(a_raw / C, 0, 1)
        S_libsvm = float(C * binary_entropy(n_raw[(n_raw > 1e-6) & (n_raw < 1 - 1e-6)]).sum())
        r = soft_exact(Xs, ys, C)
        r["alpha"], on = maxent_on_face(Xs, ys, C, r)
        n = r["alpha"] / C
        free = (n > 1e-6) & (n < 1 - 1e-6)
        e = dict(_r=r, width=float(2 / np.linalg.norm(r["w"])), N=float(r["alpha"].sum()),
                 w=r["w"].tolist(), b=float(r["b"]),
                 filled=int((n > 1 - 1e-6).sum()), free=int(free.sum()), empty=int((n <= 1e-6).sum()),
                 misclassified=int((r["m"] < 0).sum()), on_margin=int(len(on)), S_libsvm=S_libsvm,
                 free_points=[[*Xs[i].tolist(), int(ys[i]), float(n[i])] for i in np.where(free)[0]],
                 S_res=float(C * binary_entropy(n[free]).sum()))
        e["slopes"] = fermi_slope(Xs, ys, C, r, temps)
        res[f"soft_{fn}"] = e
    # degeneracy: LIBSVM on the raw (unmerged) data versus the maximum-entropy split
    Xs, ys = pair(X, sp, "versicolor", "virginica", PETAL)
    raw = SVC(kernel="linear", C=C, tol=1e-12).fit(Xs, ys)
    a_raw = np.zeros(len(ys)); a_raw[raw.support_] = np.abs(raw.dual_coef_[0])
    dup = np.where(np.all(Xs == np.array([4.7, 1.4]), axis=1) & (ys > 0))[0]
    res["degenerate"] = dict(point=[4.7, 1.4], copies=len(dup), libsvm=a_raw[dup].tolist(),
                             maxent=res["soft_petal"]["_r"]["alpha"][dup].tolist())
    # condensation sweep
    rows, sc = condensation_sweep(X, sp, C)
    res["sweep"] = rows
    res["sweep_sc"] = sc
    near = [r for r in rows if np.isfinite(r["N_hard"]) and r["shift"] > 0.5 * sc]
    xs = np.log([sc - r["shift"] for r in near]); ys_ = np.log([r["N_hard"] for r in near])
    res["sweep_exponent"] = float(np.polyfit(xs[-10:], ys_[-10:], 1)[0])
    fig_flower(); fig_hist(); fig_scatter(X, sp)
    fig_hard(X, sp, res); fig_soft(X, sp, res, C); fig_thermo(res, C)
    out = {k: ({kk: vv for kk, vv in v.items() if kk != "_r"} if isinstance(v, dict) else v)
           for k, v in res.items()}
    with open(os.path.join(HERE, "results_iris.json"), "w") as f:
        json.dump(out, f, indent=1, default=float)
    for k, v in out.items():
        if isinstance(v, dict):
            print(k, {kk: vv for kk, vv in v.items() if kk not in ("slopes", "sv", "free_points")})
            if "slopes" in v:
                print("   slopes", [(t, round(s, 5)) for t, s in v["slopes"]], "pred", round(v["S_res"], 5))
    print("sweep_sc", res["sweep_sc"], "exponent", res["sweep_exponent"])
    return res


if __name__ == "__main__":
    main()
