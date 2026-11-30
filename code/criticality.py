"""Criticality, universality and scaling at the separability transition (Section 8.2).

(a) Finite-size scaling of Cover's separability probability (exact):
    P_sep(n, d) = P(Binomial(n-1, 1/2) <= d-1)  ->  Phi((2 - alpha) sqrt(d/2)).
(b) Rounding by exclusion at the critical point: random Gaussian patterns, random labels,
    no bias, load alpha = n/d = 2 exactly.  The total occupation N = sum_i alpha_i of the
    soft-margin SVM with cost C is computed for several d and C.  A naive argument (about d
    support vectors, each capped at C) suggests N ~ dC; the data show that d and C enter
    through the single combination dC, with N ~ A (dC)^p and p < 1.
Writes results_criticality.json and figures/fig_scaling.(pdf|png).
"""
import json
import os
import time
import numpy as np
from scipy.stats import binom, norm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments import dual_nobias, hard_margin_nobias, INK, INK2, GRID

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "figures")
COLS = ["#257de0", "#f47230", "#00b894", "#8e6bd8"]


def cover_psep(n, d):
    return binom.cdf(d - 1, n - 1, 0.5)


def soft_at_capacity(d, C, rng, seeds):
    n = 2 * d
    Ns, free = [], []
    for _ in range(seeds):
        X = rng.normal(size=(n, d))
        y = rng.choice([-1.0, 1.0], size=n)
        a, _ = dual_nobias(y[:, None] * X, C=C)
        Ns.append(a.sum())
        free.append(((a > 1e-6 * C) & (a < C * (1 - 1e-6))).sum())
    return dict(d=d, C=C, N=float(np.mean(Ns)), N_se=float(np.std(Ns) / np.sqrt(seeds)),
                free=float(np.mean(free)))


def main():
    rng = np.random.default_rng(11)
    out = dict(cover={}, capacity=[])
    for d in (25, 50, 100, 400):
        n = np.arange(2, 5 * d)
        out["cover"][d] = dict(alpha=(n / d).tolist(), p=cover_psep(n, d).tolist())
    t0 = time.time()
    for d in (50, 100, 200, 400):
        for C in (0.25, 1.0, 4.0, 16.0):
            out["capacity"].append(soft_at_capacity(d, C, rng, 10 if d < 400 else 5))
        print(f"d={d} done  {time.time() - t0:.0f}s", flush=True)
    r = out["capacity"]
    lx = np.log([e["d"] * e["C"] for e in r]); ly = np.log([e["N"] for e in r])
    p, c = np.polyfit(lx, ly, 1)
    sep = np.linalg.lstsq(np.c_[np.log([e["d"] for e in r]), np.log([e["C"] for e in r]),
                                np.ones(len(r))], ly, rcond=None)[0]
    out["fit"] = dict(p=float(p), A=float(np.exp(c)), exp_d=float(sep[0]), exp_C=float(sep[1]),
                      max_rel_resid=float(np.exp(np.abs(ly - p * lx - c).max()) - 1),
                      free_over_d=[e["free"] / e["d"] for e in r])
    print(out["fit"])
    with open(os.path.join(HERE, "results_criticality.json"), "w") as f:
        json.dump(out, f, indent=1)
    return out


def plot(out):
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.9))
    ax = axs[0]
    for (d, v), c in zip(out["cover"].items(), COLS):
        a = np.array(v["alpha"]); p = np.array(v["p"])
        ax.plot((2 - a) * np.sqrt(int(d) / 2), p, color=c, lw=1.2, label=fr"$d={d}$")
    xx = np.linspace(-3, 3, 200)
    ax.plot(xx, norm.cdf(xx), color=INK, lw=1.0, ls=":", label=r"$\Phi$")
    ax.set_xlim(-3, 3)
    ax.set_xlabel(r"$(2-\alpha)\sqrt{d/2}$")
    ax.set_ylabel("probability of separability")
    ax.set_title("(a) finite-size scaling (exact)", loc="left")
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    ax.grid(color=GRID, lw=0.5)
    ax = axs[1]
    markers = {50: "o", 100: "s", 200: "^", 400: "D"}
    cc = {0.25: COLS[0], 1.0: COLS[1], 4.0: COLS[2], 16.0: COLS[3]}
    for r in out["capacity"]:
        ax.plot(r["d"] * r["C"], r["N"], markers[r["d"]], ms=4, mfc="none", mec=cc[r["C"]], mew=1.0)
    f = out["fit"]
    xx = np.logspace(np.log10(8), np.log10(9000), 50)
    ax.plot(xx, f["A"] * xx ** f["p"], color=INK, lw=1.0, label=fr"fit $N\propto(dC)^{{{f['p']:.2f}}}$")
    ax.plot(xx, xx, color=INK2, lw=0.9, ls=":", label=r"$N=dC$")
    for d, m in markers.items():
        ax.plot([], [], m, ms=4, mfc="none", mec=INK2, label=fr"$d={d}$")
    for C, c in cc.items():
        ax.plot([], [], "-", color=c, label=fr"$C={C:g}$")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"$dC$")
    ax.set_ylabel(r"total occupation $N$ at $\alpha=2$")
    ax.set_title("(b) rounding by exclusion at $\\alpha=2$", loc="left")
    ax.legend(frameon=False, fontsize=6.3, loc="upper left", ncol=2)
    ax.grid(color=GRID, lw=0.5)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"fig_scaling.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    plot(main())
