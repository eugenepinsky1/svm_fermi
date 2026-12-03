"""Storyboard figures: the data of the worked Examples 1-2, each figure adds one concept.

EX1/EX2 worked examples (hard / soft margin) -> Introduction
S2 logistic sigmoid = Fermi function -> Section 2.1
S2b log-barrier = Bose function     -> Section 2.2
S3 finite temperature                -> Section 3.2
S4 zero temperature: the Fermi sea   -> Section 3.5
S7 SVM vs logistic regression        -> Section 4.3
S5 charges and the dipole w          -> Section 5.1
S8 three statistics                  -> Section 5.2
S6 hard vs soft margin               -> Section 8
"""
import os
import numpy as np
from scipy.special import expit
from sklearn.svm import SVC
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

from experiments import solve_T  # Newton solver for the smoothed primal

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "figures")

BLUE, RED = "#257de0", "#f47230"          # y = +1, y = -1 (categorical slots 1, 2)
BLUE_L, RED_L = "#e3effc", "#fde6da"      # light region tints
INK, INK2, GRID = "#222222", "#6b6b6b", "#dddddd"
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 7.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.6,
    "savefig.dpi": 300, "font.family": "serif", "mathtext.fontset": "dejavuserif",
})

# ---------------------------------------------------------------- worked examples (Introduction)
EX_POS = {"B": (1, 3), "G": (2, 1), "F": (1, 4)}  # no point named C: C is the SVM cost
EX_POS_OTHER = [(3, 2), (2, 3), (3, 0.5), (3, 3.5)]
EX_NEG = {"A": (1, 1), "E": (1, 0)}
EX_NEG_OTHER = [(0, 0), (0, 1.5), (-0.5, 2.5), (0, 1)]
EX_D = (1, 3.5)


def example_data(with_D):
    """Data of Examples 1 (with_D=False) and 2 (with_D=True), with point names."""
    pts, ys, names = [], [], []
    for nm, p in EX_POS.items():
        pts.append(p); ys.append(1); names.append(nm)
    for p in EX_POS_OTHER:
        pts.append(p); ys.append(1); names.append("")
    for nm, p in EX_NEG.items():
        pts.append(p); ys.append(-1); names.append(nm)
    for p in EX_NEG_OTHER:
        pts.append(p); ys.append(-1); names.append("")
    if with_D:
        pts.append(EX_D); ys.append(-1); names.append("D")
    return np.array(pts, float), np.array(ys, float), names



# ---------------------------------------------------------------- dataset
# The storyboard uses the data of the worked examples: Example 2 (soft margin, C = 1)
# for the Fermi figures, Example 1 (separable) for the hard-margin / condensation figure.
X, y, NAMES = example_data(True)
X1, y1, NAMES1 = example_data(False)
C = 1.0
svc = SVC(kernel="linear", C=C, tol=1e-15).fit(X, y)
w, b = svc.coef_[0], svc.intercept_[0]
alpha = np.zeros(len(y))
alpha[svc.support_] = np.abs(svc.dual_coef_[0])
occ = alpha / C
eps = y * (X @ w + b)
FILLED = occ > 1 - 1e-6
FREE = (occ > 1e-6) & ~FILLED
EMPTY = occ <= 1e-6
gamma = 1 / np.linalg.norm(w)

XL = (-1.0, 3.6)
YL = (-0.6, 4.6)


def name_points(ax, Xp, names, dx=0.13, dy=0.13, fs=7):
    """Write the point names A-F of the worked examples next to the points."""
    for i, nm in enumerate(names):
        if nm:
            ax.text(Xp[i, 0] + dx, Xp[i, 1] + dy, nm, fontsize=fs, color=INK, zorder=7,
                    bbox=dict(fc="white", ec="none", pad=0.1, alpha=0.7))


def col(yi):
    return BLUE if yi > 0 else RED


def draw_lines(ax, w, b, lw=1.4, margins=True, band=True):
    xs = np.linspace(*XL, 200)
    line = lambda c: (c - b - w[0] * xs) / w[1]
    if band:
        ax.fill_between(xs, line(-1), line(1), color="#f1f1f1", zorder=0, lw=0)
    ax.plot(xs, line(0), color=INK, lw=lw, zorder=1)
    if margins:
        ax.plot(xs, line(1), color=BLUE, lw=1.0, ls="--", zorder=1)
        ax.plot(xs, line(-1), color=RED, lw=1.0, ls="--", zorder=1)


def frame(ax):
    ax.set_xlim(*XL)
    ax.set_ylim(*YL)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG, name + ".png"), bbox_inches="tight")
    plt.close(fig)


def foot(xy):
    """Orthogonal projection of a point onto the decision boundary."""
    return xy - (w @ xy + b) / (w @ w) * w


# ---------------------------------------------------------------- S1
# ---------------------------------------------------------------- S2
def s2():
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.5))
    ax = axs[0]
    f = np.linspace(-6, 6, 400)
    ax.plot(f, expit(f), color=BLUE)
    ax.axhline(0.5, color=GRID, lw=0.8)
    ax.axvline(0, color=GRID, lw=0.8)
    ax.set_xlabel(r"score $f(\mathbf{x})$")
    ax.set_ylabel(r"$P(y=+1\mid\mathbf{x})$")
    ax.set_title(r"(a) logistic sigmoid  $\sigma(f)=1/(1+e^{-f})$", loc="left")
    ax.grid(color=GRID, lw=0.5)
    ax = axs[1]
    e = np.linspace(-1.5, 3.5, 500)
    for T, c in [(1.0, BLUE), (0.3, RED), (0.05, "#00b894")]:
        ax.plot(e, expit((1 - e) / T), color=c, label=fr"$T={T:g}$")
    ax.plot([-1.5, 1, 1, 3.5], [1, 1, 0, 0], color=INK, lw=1.0, ls=":", label=r"$T=0$")
    ax.axvline(1, color=INK2, lw=0.8, ls="--")
    ax.text(1.06, 0.85, r"$\mu$", color=INK2)
    ax.set_xlabel(r"level energy $\varepsilon$")
    ax.set_ylabel(r"occupation $n_F(\varepsilon)$")
    ax.set_title(r"(b) Fermi function  $1/(e^{(\varepsilon-\mu)/T}+1)$", loc="left")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(color=GRID, lw=0.5)
    fig.tight_layout()
    save(fig, "story2_fermi")


# ---------------------------------------------------------------- S2b
def s2b():
    """Bosonic counterpart of S2: log-barrier (ML) and Bose-Einstein occupation (physics)."""
    GRN, GRN_D = "#00b894", "#00936f"
    temps = [(1.0, BLUE), (0.3, RED), (0.05, GRN)]
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.5))
    ax = axs[0]
    ax.axvspan(-0.5, 1, color="#eeeeee", lw=0, zorder=0)
    ax.text(0.25, 2.55, "infeasible:\ninside margin", color=INK2, fontsize=7, ha="center", va="top")
    for T, c in temps:
        d = np.r_[np.logspace(-60, -2, 200), np.linspace(1.01e-2, 3, 500)]  # d = m - 1
        ax.plot(1 + d, -T * np.log(-np.expm1(-d / T)), color=c, label=fr"$T={T:g}$")
    ax.plot([1, 1, 4], [3.0, 0, 0], color=INK, lw=1.0, ls=":", label=r"$T=0$")
    ax.set_xlim(-0.5, 4); ax.set_ylim(-0.05, 3.0)
    ax.set_xlabel(r"margin $m=y f(\mathbf{x})$")
    ax.set_ylabel(r"barrier $-T\ln(1-e^{(1-m)/T})$")
    ax.set_title(r"(a) log-barrier for the constraint $m\geq 1$", loc="left")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(color=GRID, lw=0.5)
    ax = axs[1]
    ax.axvspan(-1.5, 1, color="#eeeeee", lw=0, zorder=0)
    ax.text(-0.25, 0.55, "forbidden:\n$\\varepsilon<\\mu$", color=INK2, fontsize=7, ha="center", va="top")
    for T, c in temps:
        d = np.r_[np.logspace(-6, -2, 60), np.linspace(1.01e-2, 2.5, 500)]  # d = eps - mu
        ax.plot(1 + d, 1 / np.expm1(d / T), color=c, label=fr"$T={T:g}$")
    ax.plot([1, 3.5], [0, 0], color=INK, lw=1.0, ls=":", label=r"$T=0$")
    ax.annotate("", xy=(1, 3.0), xytext=(1, 0), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.0))
    ax.text(0.92, 2.9, "condensate\nat $\\varepsilon=\\mu$", color=INK, fontsize=7, va="top", ha="right")
    ax.axhline(1, color=INK2, lw=0.7, ls=":")
    ax.text(-1.4, 1.07, "Fermi bound $n=1$", color=INK2, fontsize=7, ha="left")
    ax.set_xlim(-1.5, 3.5); ax.set_ylim(0, 3.0)
    ax.set_xlabel(r"level energy $\varepsilon$")
    ax.set_ylabel(r"occupation $n_B(\varepsilon)$")
    ax.set_title(r"(b) Bose function  $1/(e^{(\varepsilon-\mu)/T}-1)$", loc="left")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(color=GRID, lw=0.5)
    fig.tight_layout()
    save(fig, "story2b_bose")


# ---------------------------------------------------------------- S3
def s3():
    Z = np.hstack([y[:, None] * X, y[:, None]])
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 3.0))
    theta = np.zeros(3)
    sols = {}
    for T in [2.0, 1.0, 0.6, 0.3, 0.1]:
        theta, V, nocc, m, g = solve_T(Z, C, T, theta)
        sols[T] = (theta.copy(), nocc)
    gx, gy = np.meshgrid(np.linspace(*XL, 300), np.linspace(*YL, 300))
    for ax, T, tag in [(axs[0], 0.6, "(a)"), (axs[1], 0.1, "(b)")]:
        th, nocc = sols[T]
        wT, bT = th[:2], th[2]
        P = expit((wT[0] * gx + wT[1] * gy + bT) / T)
        ax.contourf(gx, gy, P, levels=np.linspace(0, 1, 21), cmap=matplotlib.colors.
                    LinearSegmentedColormap.from_list("d", [RED_L, "#f7f7f7", BLUE_L]),
                    zorder=0)
        draw_lines(ax, wT, bT, band=False)
        for i in range(len(y)):
            c = col(y[i])
            face = matplotlib.colors.to_rgba(c, alpha=float(nocc[i]))
            ax.scatter(*X[i], s=42, facecolors=[face], edgecolors=c, linewidths=1.0, zorder=3)
        ax.set_title(fr"{tag} temperature $T={T:g}$", loc="left")
        frame(ax)
    for ax in axs:
        name_points(ax, X, NAMES)
        ax.set_xlabel("fill = occupation $n_i$;  shading = $P(y=+1\\mid\\mathbf{x})$",
                      fontsize=7.5, color=INK2)
    fig.tight_layout()
    save(fig, "story3_temperature")


# ---------------------------------------------------------------- S4
def s4():
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 3.1), gridspec_kw=dict(width_ratios=[1.1, 1]))
    ax = axs[0]
    draw_lines(ax, w, b)
    for i in range(len(y)):
        c = col(y[i])
        if FILLED[i]:
            ax.scatter(*X[i], s=50, c=c, edgecolors=INK, linewidths=0.8, zorder=3)
        elif FREE[i]:
            ax.plot(*X[i], "o", ms=7.5, color=c, fillstyle="left", mec=INK, mew=0.8,
                    markerfacecoloralt="white", zorder=3)
        else:
            ax.scatter(*X[i], s=34, facecolors="white", edgecolors=c, linewidths=1.0, zorder=3)
    ax.set_title("(a) data space", loc="left")
    name_points(ax, X, NAMES)
    frame(ax)
    # level diagram
    ax = axs[1]
    order = np.argsort(eps)
    xs_pos = np.where(y > 0, 0.0, 1.0)
    jitter = np.zeros_like(eps)
    for g in (0.0, 1.0):
        idx = np.where(xs_pos == g)[0]
        idx = idx[np.argsort(eps[idx])]
        jitter[idx] = np.linspace(-0.28, 0.28, len(idx))
    ymax = 4.0
    ax.axhspan(-2, 1, color="#eef3fb", zorder=0)
    ax.axhline(1, color=INK2, lw=1.0, ls="--")
    ax.text(1.45, 1.08, r"Fermi level $\mu=1$", va="bottom", fontsize=7.5, color=INK2)
    ax.text(1.45, -0.4, "Fermi sea\n(filled levels)", va="center", fontsize=7.5, color=INK2)
    ax.text(1.45, 3.3, "empty levels", va="center", fontsize=7.5, color=INK2)
    for i in range(len(y)):
        xx = xs_pos[i] + jitter[i]
        e = min(eps[i], ymax - 0.1)
        c = col(y[i])
        ax.plot([xx - 0.09, xx + 0.09], [e, e], color=INK2, lw=0.8, zorder=1)
        if FILLED[i]:
            ax.plot(xx, e, "o", ms=6, color=c, mec=INK, mew=0.8, zorder=3)
        elif FREE[i]:
            ax.plot(xx, e, "o", ms=7, color=c, fillstyle="left", mec=INK, mew=0.8,
                    markerfacecoloralt="white", zorder=3)
        else:
            ax.plot(xx, e, "o", ms=5, mfc="white", mec=c, mew=1.0, zorder=3)
    for i in np.where(FREE)[0]:
        ax.annotate("", xy=(xs_pos[i] + jitter[i], eps[i] + 0.12), xytext=(0.5, 2.85),
                    arrowprops=dict(arrowstyle="->", color=INK2, lw=0.8))
    ax.text(0.5, 2.9, "free SVs: partly filled,\ncarry residual entropy", ha="center",
            va="bottom", fontsize=7.2, color=INK, bbox=dict(fc="white", ec="none", pad=0.6))
    ax.set_xlim(-0.45, 2.6)
    ax.set_ylim(-1.0, ymax)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([r"$y=+1$", r"$y=-1$"])
    ax.set_ylabel(r"level energy $\varepsilon_i=y_if(\mathbf{x}_i)$")
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="x", length=0)
    ax.set_title("(b) level diagram", loc="left")
    # shared legend
    h = [plt.Line2D([], [], ls="none", marker="o", ms=6, color=INK2, mec=INK, label=r"filled, $n_i=1$"),
         plt.Line2D([], [], ls="none", marker="o", ms=7, color=INK2, fillstyle="left", mec=INK,
                    markerfacecoloralt="white", label=r"Fermi surface, $0<n_i<1$"),
         plt.Line2D([], [], ls="none", marker="o", ms=5, mfc="white", mec=INK2, label=r"empty, $n_i=0$")]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "story4_fermisea")


# ---------------------------------------------------------------- charges helper
def draw_charges(ax, X, y, alpha, scale, cap=None):
    for i in range(len(y)):
        c = col(y[i])
        if alpha[i] <= 1e-6:
            ax.scatter(*X[i], s=14, facecolors="white", edgecolors=c, linewidths=0.8,
                       alpha=0.6, zorder=2)
            continue
        s = 25 + scale * alpha[i]
        ax.scatter(*X[i], s=s, c=c, alpha=0.85, edgecolors="white", linewidths=0.8, zorder=3)
        ax.text(*X[i], "+" if y[i] > 0 else "−", ha="center", va="center",
                color="white", fontsize=8 if s > 80 else 6, fontweight="bold", zorder=4)


# ---------------------------------------------------------------- S5
def s5():
    fig, ax = plt.subplots(figsize=(3.8, 3.3))
    draw_lines(ax, w, b)
    draw_charges(ax, X, y, alpha, scale=230)
    # dipole moment w = sum q_i x_i, drawn from the boundary
    p = foot(X[alpha > 1e-6].mean(0))
    u = w / np.linalg.norm(w)
    ax.add_patch(FancyArrowPatch(p, p + 1.3 * u, arrowstyle="-|>", mutation_scale=11,
                                 color=INK, lw=1.4, zorder=5))
    ax.text(*(p + 1.35 * u + np.array([0.05, 0.05])),
            r"$\mathbf{w}=\Sigma_i\, q_i\mathbf{x}_i$", fontsize=8, color=INK)
    ax.set_xlabel("charge $q_i=\\alpha_i y_i$ (area $\\propto\\alpha_i$);  neutral: $\\Sigma_i\\, q_i=0$",
                  fontsize=7.5, color=INK2)
    name_points(ax, X, NAMES, dx=0.17, dy=0.12)
    frame(ax)
    save(fig, "story5_charges")


# ---------------------------------------------------------------- S6
def s6():
    # add one nearly colliding opposite-label pair straddling the boundary
    u = w / np.linalg.norm(w)            # same boundary 2x1 + x2 = 4 in both examples
    centre = foot(np.array([0.3, 3.4]))
    d = 0.12
    X2 = np.vstack([X1, centre + d * u, centre - d * u])
    y2 = np.r_[y1, 1.0, -1.0]
    hard = SVC(kernel="linear", C=1e8, tol=1e-12).fit(X2, y2)
    soft = SVC(kernel="linear", C=1.0, tol=1e-12).fit(X2, y2)
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 3.1))
    for ax, mdl, title, capC in [(axs[0], hard, "(a) hard margin: no exclusion", None),
                                 (axs[1], soft, r"(b) soft margin: $\alpha_i\leq C$", 1.0)]:
        a = np.zeros(len(y2))
        a[mdl.support_] = np.abs(mdl.dual_coef_[0])
        wm, bm = mdl.coef_[0], mdl.intercept_[0]
        draw_lines(ax, wm, bm)
        draw_charges(ax, X2, y2, a, scale=20)
        name_points(ax, X2, NAMES1 + ["", ""], dx=0.17, dy=0.12)
        N = a.sum()
        ax.set_xlabel(fr"$N=\Sigma_i\,\alpha_i={N:.1f}$,  margin $1/\|\mathbf{{w}}\|={1/np.linalg.norm(wm):.2f}$",
                      fontsize=7.5, color=INK2)
        ax.set_title(title, loc="left")
        ax.set_xlim(*XL); ax.set_ylim(*YL); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
    fig.tight_layout()
    save(fig, "story6_condensation")
    a = np.zeros(len(y2)); a[hard.support_] = np.abs(hard.dual_coef_[0])
    return dict(hard_N=a.sum(), hard_pair=a[-2:].tolist(),
                hard_margin=1 / np.linalg.norm(hard.coef_[0]),
                soft_margin=1 / np.linalg.norm(soft.coef_[0]))


# ---------------------------------------------------------------- S7
def s7():
    from sklearn.linear_model import LogisticRegression

    def support_markers(ax, o):
        for i in range(len(y)):
            c = col(y[i])
            if o[i] > 1e-9:
                ax.scatter(*X[i], s=14 + 160 * o[i], c=c, edgecolors="white", linewidths=0.6, zorder=3)
            else:
                ax.scatter(*X[i], s=22, facecolors="white", edgecolors=c, linewidths=0.9, zorder=3)
    lr = LogisticRegression(C=C, tol=1e-12, max_iter=10000).fit(X, y)
    wl, bl = lr.coef_[0], lr.intercept_[0]
    ml = y * (X @ wl + bl)
    occ_lr = expit(-ml)                     # T = 1, mu = 0
    fig, axs = plt.subplots(1, 3, figsize=(9.6, 3.0),
                            gridspec_kw=dict(width_ratios=[1, 1, 1.15]))
    gx, gy = np.meshgrid(np.linspace(*XL, 300), np.linspace(*YL, 300))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("d", [RED_L, "#f7f7f7", BLUE_L])
    # (a) SVM
    ax = axs[0]
    draw_lines(ax, w, b)
    support_markers(ax, occ)
    ax.set_title(r"(a) SVM: $T\to0$, $\mu=1$", loc="left")
    ax.set_xlabel(f"{int((occ > 1e-6).sum())} of {len(y)} points carry support\nfilled: area $\\propto\\alpha_i$; open: $\\alpha_i=0$",
                  fontsize=7.5, color=INK2)
    name_points(ax, X, NAMES, dx=0.2)
    frame(ax)
    # (b) logistic regression
    ax = axs[1]
    P = expit(wl[0] * gx + wl[1] * gy + bl)
    ax.contourf(gx, gy, P, levels=np.linspace(0, 1, 21), cmap=cmap, zorder=0)
    draw_lines(ax, wl, bl, margins=False, band=False)
    support_markers(ax, occ_lr)
    ax.set_title(r"(b) logistic regression: $T=1$, $\mu=0$", loc="left")
    ax.set_xlabel(f"all {len(y)} points carry support\nfilled: area $\\propto\\alpha_i$; shading: $P(y=+1\\mid\\mathbf{{x}})$",
                  fontsize=7.5, color=INK2)
    name_points(ax, X, NAMES, dx=0.2)
    frame(ax)
    # (c) occupation versus level energy
    ax = axs[2]
    e = np.linspace(-3, 6, 600)
    ax.plot(e, expit(-e), color=BLUE, lw=1.6, label=r"logistic: $1/(e^{\varepsilon}+1)$")
    ax.plot([-3, 1, 1, 6], [1, 1, 0, 0], color=INK, lw=1.4, label="SVM: step at $\\varepsilon=1$")
    ax.plot(ml, occ_lr, "o", ms=3.6, color=BLUE, mec="white", mew=0.4)
    ax.plot(eps, occ, "s", ms=3.8, mfc="none", mec=INK, mew=0.8)
    for xv, lab in [(0, r"$\mu=0$"), (1, r"$\mu=1$")]:
        ax.axvline(xv, color=INK2, lw=0.7, ls="--")
    ax.text(0.05, 0.52, r"$\mu=0$", color=INK2, fontsize=7.5)
    ax.text(1.05, 0.52, r"$\mu=1$", color=INK2, fontsize=7.5)
    ax.set_xlim(-3, 6); ax.set_ylim(-0.04, 1.06)
    ax.set_xlabel(r"level energy $\varepsilon_i=y_if(\mathbf{x}_i)$")
    ax.set_ylabel(r"occupation $n_i=\alpha_i/C$")
    ax.set_title("(c) occupations", loc="left")
    ax.legend(frameon=False, loc="upper right", fontsize=7)
    ax.grid(color=GRID, lw=0.5)
    fig.tight_layout()
    save(fig, "story7_logreg")
    return dict(n_support_svm=int((occ > 1e-6).sum()), min_occ_lr=float(occ_lr.min()),
                max_occ_lr=float(occ_lr.max()))


# ---------------------------------------------------------------- S8
def s8(T=0.3):
    """Three statistics, three losses: Fermi-Dirac, Maxwell-Boltzmann, Bose-Einstein."""
    YEL = "#00b894"
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.9))
    ax = axs[0]
    m = np.linspace(-1.0, 3.0, 800)
    lf = T * np.logaddexp(0, (1 - m) / T)
    lm = T * np.exp(np.clip((1 - m) / T, None, 50))
    mb = np.r_[1 + np.logspace(-9, -3, 60), m[m > 1 + 1e-3]]
    lb = -T * np.log(-np.expm1((1 - mb) / T))
    ax.plot(m, np.maximum(0, 1 - m), color=INK, lw=1.0, ls=":", label="hinge ($T=0$)")
    ax.plot(m, lf, color=BLUE, label="Fermi–Dirac")
    ax.plot(m, lm, color=RED, label="Maxwell–Boltzmann")
    ax.plot(mb, lb, color=YEL, label="Bose–Einstein")
    ax.axvline(1, color=INK2, lw=0.7, ls="--")
    ax.set_xlim(-1, 3); ax.set_ylim(-0.05, 3.0)
    ax.set_xlabel(r"margin $m=y f(\mathbf{x})$")
    ax.set_ylabel(r"loss $\ell_T(m)$")
    ax.set_title(fr"(a) losses at $T={T:g}$", loc="left")
    ax.legend(frameon=False, loc="upper right", fontsize=7, bbox_to_anchor=(1.04, 1.0))
    ax.grid(color=GRID, lw=0.5)
    ax = axs[1]
    x = np.linspace(-3, 4, 800)
    xb = x[x > 0.02]
    ax.plot(x, 1 / (np.exp(x) + 1), color=BLUE)
    ax.plot(x, np.exp(-x), color=RED)
    ax.plot(xb, 1 / np.expm1(xb), color=YEL)
    ax.text(-2.95, 0.12, "Fermi–Dirac:\nsoft-margin SVM,\nlogistic regression", color=BLUE, fontsize=7, va="bottom")
    ax.text(-2.95, 2.1, "Maxwell–\nBoltzmann:\nboosting", color=RED, fontsize=7, va="bottom")
    ax.text(0.75, 2.0, "Bose–Einstein:\nhard-margin SVM", color="#00936f", fontsize=7, va="bottom")
    ax.axhline(1, color=INK2, lw=0.7, ls=":")
    ax.text(-2.9, 1.08, "exclusion: $n\\leq 1$", color=INK2, fontsize=7.5)
    ax.axvline(0, color=INK2, lw=0.7, ls="--")
    ax.set_xlim(-3, 4); ax.set_ylim(0, 3.0)
    ax.set_xlabel(r"$(\varepsilon-\mu)/T=(y f(\mathbf{x})-1)/T$")
    ax.set_ylabel(r"occupation $n=\alpha/C$")
    ax.set_title("(b) occupations: one curve per classifier", loc="left")
    ax.grid(color=GRID, lw=0.5)
    fig.tight_layout()
    save(fig, "story8_statistics")


def _example_fig(with_D, fname):
    Xe, ye, names = example_data(with_D)
    C = 1.0 if with_D else 1e9
    s = SVC(kernel="linear", C=C, tol=1e-15).fit(Xe, ye)
    wv, bv = s.coef_[0], s.intercept_[0]
    al = np.zeros(len(ye)); al[s.support_] = np.abs(s.dual_coef_[0])
    xl, yl = (-1.0, 3.6), (-0.6, 4.6)
    fig = plt.figure(figsize=(7.6, 3.3))
    ax = fig.add_axes([0.06, 0.13, 0.36, 0.80])
    axm = fig.add_axes([0.425, 0.13, 0.15, 0.80])
    axm.axis("off")
    xs = np.linspace(*xl, 200)
    line = lambda c: (c - bv - wv[0] * xs) / wv[1]
    ax.fill_between(xs, line(-1), line(1), color="#f1f1f1", zorder=0, lw=0)
    ax.plot(xs, line(0), color=INK, lw=1.4, zorder=1)
    ax.plot(xs, line(1), color=BLUE, lw=1.0, ls="--", zorder=1)
    ax.plot(xs, line(-1), color=RED, lw=1.0, ls="--", zorder=1)
    for yi, c in [(1, BLUE), (-1, RED)]:
        m = ye == yi
        ax.scatter(Xe[m, 0], Xe[m, 1], s=40, c=c, edgecolors="white", linewidths=0.6, zorder=3,
                   label=fr"label $y={yi:+d}$")
    sv = al > 1e-6
    ax.scatter(Xe[sv, 0], Xe[sv, 1], s=125, facecolors="none", edgecolors=INK, linewidths=1.0, zorder=4,
               label="support vectors")
    hdl, lbl = ax.get_legend_handles_labels()
    axm.legend(hdl, lbl, loc="center left", bbox_to_anchor=(0.0, 0.47), frameon=False, fontsize=7.5)
    frac = {0.25: "1/4", 0.5: "1/2", 2.5: "5/2", 1.0: "1", 2.0: "2"}
    place = {"A": (0.12, -0.3, "left"), "B": (-0.15, -0.06, "right"), "G": (0.13, -0.3, "left"),
             "D": (0.15, -0.06, "left"), "E": (0.15, -0.06, "left"), "F": (-0.15, -0.06, "right")}
    if not with_D:
        place["F"] = (0.15, -0.06, "left")
        place["G"] = (0.15, 0.1, "left")
    for i, nm in enumerate(names):
        if not nm:
            continue
        lab = nm if al[i] < 1e-6 else fr"{nm}: $\alpha={frac[round(al[i], 6)]}$"
        ox, oy, ha = place[nm]
        ax.text(Xe[i, 0] + ox, Xe[i, 1] + oy, lab, fontsize=7.5, color=INK, zorder=7, ha=ha,
                bbox=dict(fc="white", ec="none", pad=0.2, alpha=0.85))
    wtxt = r"$\mathbf{w}=(2,1),\ b=-4$" if not with_D else r"$\mathbf{w}=(1,\frac{1}{2}),\ b=-2$"
    gtxt = r"width $2/\|\mathbf{w}\|=2/\sqrt{5}$" if not with_D else r"width $2/\|\mathbf{w}\|=4/\sqrt{5}$"
    eqs = (r"boundary $2x_1+x_2=4$" + "\n" + (r"margins $2x_1+x_2=3,\ 5$" if not with_D else r"margins $2x_1+x_2=2,\ 6$"))
    axm.text(0.0, 0.98, wtxt + "\n" + gtxt + "\n" + eqs + ("" if not with_D else "\n$C=1$"), transform=axm.transAxes,
            ha="left", va="top", linespacing=1.5, fontsize=7.5, color=INK, bbox=dict(fc="white", ec=GRID, pad=2.5), zorder=8)
    ax.set_xlim(*xl); ax.set_ylim(*yl); ax.set_aspect("equal")
    ax.set_xlabel(r"$x_1$"); ax.set_ylabel(r"$x_2$")
    ax.set_xticks(range(-1, 4)); ax.set_yticks(range(0, 5))
    ax.grid(color=GRID, lw=0.4)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.set_title("(a) support vector machine", loc="left")
    # (b) logistic regression on the same data, same C = 1 (the system at T = 1)
    from sklearn.linear_model import LogisticRegression
    lr = LogisticRegression(C=1.0, tol=1e-12, max_iter=10000).fit(Xe, ye)
    fl = Xe @ lr.coef_[0] + lr.intercept_[0]
    P = expit(fl)
    ax2 = fig.add_axes([0.655, 0.13, 0.335, 0.80])
    ff = np.linspace(-4.5, 5.0, 400)
    ax2.plot(ff, expit(ff), color=INK, lw=1.4, zorder=1)
    ax2.axhline(0.5, color=INK2, lw=0.7, ls="--", zorder=0)
    ax2.axvline(0.0, color=INK2, lw=0.7, ls="--", zorder=0)
    for yi, c in [(1, BLUE), (-1, RED)]:
        m = ye == yi
        ax2.scatter(fl[m], P[m], s=40, c=c, edgecolors="white", linewidths=0.6, zorder=3)
    ax2.scatter(fl[sv], P[sv], s=125, facecolors="none", edgecolors=INK, linewidths=1.0, zorder=4)
    for i, nm in enumerate(names):
        if not nm:
            continue
        if ye[i] > 0:
            off, ha, va = (-9, 4), "right", "bottom"
        else:
            off, ha, va = (9, -4), "left", "top"
        ax2.annotate(nm, (fl[i], P[i]), xytext=off, textcoords="offset points", fontsize=7.5,
                     color=INK, ha=ha, va=va, zorder=7)
    wl, bl = lr.coef_[0], lr.intercept_[0]
    axm.text(0.0, 0.02, (r"$P(y=+1\mid\mathbf{x})=\sigma(f_{\mathrm{LR}}(\mathbf{x}))$" + "\n"
                          + fr"$\mathbf{{w}}_{{\mathrm{{LR}}}}=({wl[0]:.2f},\,{wl[1]:.2f})$"
                          + "\n" + fr"$b_{{\mathrm{{LR}}}}={bl:.2f},\ C=1$"),
             transform=axm.transAxes, ha="left", va="bottom", fontsize=7.5, linespacing=1.5, color=INK,
             bbox=dict(fc="white", ec=GRID, pad=2.5), zorder=8)
    ax2.set_xlim(-4.5, 5.0); ax2.set_ylim(-0.03, 1.03)
    ax2.set_xlabel(r"score $f_{\mathrm{LR}}(\mathbf{x})=\mathbf{w}_{\mathrm{LR}}\cdot\mathbf{x}+b_{\mathrm{LR}}$")
    ax2.set_ylabel(r"$P(y=+1\mid\mathbf{x})$")
    ax2.grid(color=GRID, lw=0.4)
    for s_ in ("top", "right"):
        ax2.spines[s_].set_visible(False)
    ax2.set_title("(b) logistic regression", loc="left")
    save(fig, fname)
    return wv, bv, al


def ex1():
    return _example_fig(False, "example1_hard")


def ex2():
    return _example_fig(True, "example2_soft")


if __name__ == "__main__":
    print("free", FREE.sum(), "filled", FILLED.sum(), "margin", gamma)
    ex1(); ex2(); s2(); s2b(); s3(); s4(); s5()
    print(s6())
    print(s7())
    s8()
