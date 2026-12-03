"""Section 8.3: the SVM and switching networks.

* Draws the eight interconnection networks of Pinsky and Yemini (Performance '84),
  each with one admissible configuration of transmissions (fig_switches).
* Verifies their partition functions Z = sum_i a_i rho^i by brute-force
  enumeration of admissible configurations, and locates the zeros of Z in the
  complex rho plane (all lie on the negative real axis: no transition at
  positive load, the Lee-Yang statement for fermionic systems).
* Erlang loss system as canonical Bose condensation (fig_erlang): fraction of
  idle circuits (the condensate) against rho/N, and its collapse in the
  Halfin-Whitt variable beta = (N - rho)/sqrt(rho).
Writes results_switching.json.
"""
import json
from math import comb, factorial, sqrt
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch
from scipy.stats import norm
from scipy.special import eval_legendre, eval_laguerre

ACT = "#f47230"     # active transmission
NODE = "#257de0"    # processor / agent
IDLE = "#9a9a9a"
INK2 = "#6b6b6b"
BLOCK = "#d0d0d0"

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "dejavuserif",
                     "font.size": 9, "axes.titlesize": 10})


# ----------------------------------------------------------------- enumeration
def disjoint_collections(cands):
    """All collections of pairwise-disjoint candidate resources."""
    out = [[]]

    def rec(start, used, cur):
        for k in range(start, len(cands)):
            s = cands[k]
            if used & s:
                continue
            cur.append(k)
            out.append(list(cur))
            rec(k + 1, used | s, cur)
            cur.pop()
    rec(0, frozenset(), [])
    return out


def sizes(colls, imax):
    a = [0] * (imax + 1)
    for c in colls:
        a[len(c)] += 1
    return a


def tree_path(u, v):
    pu = [u]
    while pu[-1] > 1:
        pu.append(pu[-1] // 2)
    pv = [v]
    while pv[-1] > 1:
        pv.append(pv[-1] // 2)
    s = set(pu)
    lca = next(x for x in pv if x in s)
    return frozenset(pu[:pu.index(lca) + 1] + pv[:pv.index(lca) + 1])


def enumerate_all(n=8, m=4):
    """Brute-force coefficients a_i for the eight networks."""
    res = {}
    # 1 non-blocking: n independent links
    res["nonblocking"] = sizes(disjoint_collections([frozenset([k]) for k in range(n)]), n)
    # 2 bus: every transmission uses the bus
    res["bus"] = sizes(disjoint_collections([frozenset(["bus", k]) for k in range(n)]), n)
    # 3 linear array, transmissions between neighbours
    res["array"] = sizes(disjoint_collections([frozenset([k, k + 1]) for k in range(n - 1)]), n // 2)
    # 4 circuit-switched array: path a..b occupies all nodes in between
    c4 = [frozenset(range(a, b + 1)) for a in range(n) for b in range(a + 1, n)]
    res["circuit_array"] = sizes(disjoint_collections(c4), n // 2)
    # 5 ring: arc in either direction
    c5 = []
    for a in range(n):
        for b in range(a + 1, n):
            c5.append(frozenset(range(a, b + 1)))
            c5.append(frozenset(list(range(b, n)) + list(range(0, a + 1))))
    res["ring"] = sizes(disjoint_collections(c5), n // 2)
    # 6 binary tree with n = 8 leaves (heap numbering, leaves 8..15), node-disjoint paths
    c6 = [tree_path(u, v) for u in range(8, 16) for v in range(u + 1, 16)]
    res["tree"] = sizes(disjoint_collections(c6), 4)
    # 7 m x m crossbar, each crosspoint carries at most one transmission
    c7 = [frozenset([(r, j) for j in range(c + 1)] + [(i, c) for i in range(r, m)])
          for r in range(m) for c in range(m)]
    res["crossbar"] = sizes(disjoint_collections(c7), m)
    # 8 permutation network: any partial matching of inputs to outputs
    c8 = [frozenset([("in", r), ("out", c)]) for r in range(m) for c in range(m)]
    res["permutation"] = sizes(disjoint_collections(c8), m)
    return res


def closed_forms(n=8, m=4):
    rng = range
    # Z_{k+1} = Z_k + rho Z_{k-1} as coefficient lists
    Z = [np.array([1.0]), np.array([1.0])]
    for k in range(1, n):
        a = np.zeros(max(len(Z[-1]), len(Z[-2]) + 1))
        a[:len(Z[-1])] += Z[-1]
        a[1:len(Z[-2]) + 1] += Z[-2]
        Z.append(a)
    return {
        "nonblocking": [comb(n, i) for i in rng(n + 1)],
        "bus": [1, n] + [0] * (n - 1),
        "array": [int(x) for x in Z[n]],
        "circuit_array": [comb(n, 2 * i) for i in rng(n // 2 + 1)],
        "ring": [1] + [2 * comb(n, 2 * i) for i in rng(1, n // 2 + 1)],
        "tree": [comb(8, 2 * i) for i in rng(5)],
        "crossbar": [comb(m, i) ** 2 for i in rng(m + 1)],
        "permutation": [comb(m, i) ** 2 * factorial(i) for i in rng(m + 1)],
    }


def zeros_report(N=24):
    """Zeros of Z(rho) for larger systems: max |Im| and max Re."""
    n, m = N, N // 2
    Zarr = [np.array([1.0]), np.array([1.0])]
    for k in range(1, n):
        a = np.zeros(max(len(Zarr[-1]), len(Zarr[-2]) + 1))
        a[:len(Zarr[-1])] += Zarr[-1]
        a[1:len(Zarr[-2]) + 1] += Zarr[-2]
        Zarr.append(a)
    coeffs = {
        "nonblocking": [comb(n, i) for i in range(n + 1)],
        "bus": [1, n],
        "array": list(Zarr[n]),
        "circuit_array": [comb(n, 2 * i) for i in range(n // 2 + 1)],
        "ring": [1] + [2 * comb(n, 2 * i) for i in range(1, n // 2 + 1)],
        "crossbar": [comb(m, i) ** 2 for i in range(m + 1)],
        "permutation": [comb(m, i) ** 2 * factorial(i) for i in range(m + 1)],
    }
    out = {"nonblocking": {"max_abs_imag_rel": 0.0, "max_real": -1.0,
                           "note": "Z=(1+rho)^n: single zero rho=-1 of multiplicity n"}}
    coeffs.pop("nonblocking")
    for k, c in coeffs.items():
        r = np.roots(np.array(c[::-1], dtype=float))
        out[k] = {"max_abs_imag_rel": float(np.max(np.abs(r.imag) / np.maximum(1, np.abs(r)))),
                  "max_real": float(np.max(r.real))}
    return out


def check_identities():
    rho = 0.37
    m = 7
    cross = sum(comb(m, i) ** 2 * rho ** i for i in range(m + 1))
    leg = (1 - rho) ** m * eval_legendre(m, (1 + rho) / (1 - rho))
    perm = sum(comb(m, i) ** 2 * factorial(i) * rho ** i for i in range(m + 1))
    lag = factorial(m) * rho ** m * eval_laguerre(m, -1 / rho)
    n = 9
    even = sum(comb(n, 2 * i) * rho ** i for i in range(n // 2 + 1))
    evenc = 0.5 * ((1 + sqrt(rho)) ** n + (1 - sqrt(rho)) ** n)
    return {"crossbar_legendre_relerr": abs(cross - leg) / cross,
            "permutation_laguerre_relerr": abs(perm - lag) / perm,
            "array_even_part_relerr": abs(even - evenc) / even}


# ----------------------------------------------------------------- drawings
def node(ax, x, y, active=False, blocked=False, r=0.17):
    fc = NODE if not blocked else BLOCK
    ax.add_patch(Circle((x, y), r, fc=fc, ec="k" if active else "none", lw=1.2, zorder=5))


def panel_nonblocking(ax):
    for k in range(5):
        y = 4 - k
        on = k in (0, 2, 3)
        ax.plot([0, 3], [y, y], color=ACT if on else IDLE, lw=3 if on else 1.2, zorder=1)
        node(ax, 0, y, on)
        node(ax, 3, y, on)
    ax.set_xlim(-0.8, 3.8)
    ax.set_ylim(-0.8, 4.8)


def panel_bus(ax):
    n = 6
    ax.plot([-0.3, n - 0.7], [0, 0], color="k", lw=2.5)
    for k in range(n):
        on = k in (1, 4)
        ax.plot([k, k], [0, 1.2], color=ACT if on else IDLE, lw=3 if on else 1.2)
        node(ax, k, 1.4, on)
    ax.plot([1, 4], [0, 0], color=ACT, lw=4, zorder=3)
    ax.text((n - 1) / 2, -0.55, "shared bus", ha="center", fontsize=8)
    ax.set_xlim(-0.8, n - 0.2)
    ax.set_ylim(-1.2, 2.4)


def panel_array(ax):
    n = 8
    act = [(0, 1), (3, 4), (6, 7)]
    for k in range(n - 1):
        on = (k, k + 1) in act
        ax.plot([k, k + 1], [0, 0], color=ACT if on else IDLE, lw=3.5 if on else 1.2, zorder=1)
    for k in range(n):
        node(ax, k, 0, any(k in e for e in act))
    ax.set_xlim(-0.6, n - 0.4)
    ax.set_ylim(-1.6, 1.6)


def arc(ax, a, b, h, color=ACT, lw=2.5):
    t = np.linspace(0, np.pi, 60)
    ax.plot((a + b) / 2 + (b - a) / 2 * np.cos(t), h * np.sin(t), color=color, lw=lw)


def panel_circuit_array(ax):
    n = 8
    for k in range(n - 1):
        ax.plot([k, k + 1], [0, 0], color=IDLE, lw=1.2, zorder=1)
    for a, b in [(0, 2), (4, 7)]:
        ax.plot([a, b], [0, 0], color=ACT, lw=3.5, zorder=2)
        arc(ax, a, b, 0.5 + 0.12 * (b - a))
    for k in range(n):
        node(ax, k, 0, k in (0, 2, 4, 7), blocked=k in (1, 5, 6))
    ax.set_xlim(-0.6, n - 0.4)
    ax.set_ylim(-1.2, 2.0)


def panel_ring(ax):
    n = 8
    ang = np.pi / 2 - 2 * np.pi * np.arange(n) / n
    xy = np.c_[np.cos(ang), np.sin(ang)] * 1.6
    t = np.linspace(0, 2 * np.pi, 200)
    ax.plot(1.6 * np.cos(t), 1.6 * np.sin(t), color=IDLE, lw=1.2, zorder=1)
    for a, b in [(0, 2), (4, 7)]:
        th = np.linspace(ang[a], ang[b], 50)
        ax.plot(1.6 * np.cos(th), 1.6 * np.sin(th), color=ACT, lw=3.5, zorder=2)
    for k in range(n):
        node(ax, *xy[k], k in (0, 2, 4, 7), blocked=k in (1, 5, 6), r=0.2)
    ax.set_xlim(-2.2, 2.2)
    ax.set_ylim(-2.2, 2.2)


def panel_tree(ax):
    pos = {}
    for lvl in range(4):
        cnt = 2 ** lvl
        for j in range(cnt):
            idx = cnt + j
            pos[idx] = ((j + 0.5) * 8 / cnt - 0.5, 3 - lvl)
    used = tree_path(9, 10) | tree_path(12, 15)
    for v in range(2, 16):
        p = v // 2
        on = (v in tree_path(9, 10) and p in tree_path(9, 10)) or (v in tree_path(12, 15) and p in tree_path(12, 15))
        ax.plot([pos[v][0], pos[p][0]], [pos[v][1], pos[p][1]],
                color=ACT if on else IDLE, lw=3 if on else 1.2, zorder=1)
    for v in range(1, 8):
        ax.add_patch(FancyBboxPatch((pos[v][0] - 0.18, pos[v][1] - 0.18), 0.36, 0.36,
                                    boxstyle="round,pad=0.02", fc="white",
                                    ec=ACT if v in used else "k", lw=1.0, zorder=4))
    for v in range(8, 16):
        node(ax, *pos[v], v in (9, 10, 12, 15), r=0.2)
    ax.set_xlim(-1, 8)
    ax.set_ylim(-0.6, 3.6)


def crossbar(ax, conns, m=4):
    for r in range(m):
        ax.plot([0, m], [m - 1 - r, m - 1 - r], color=IDLE, lw=1.2)
        node(ax, -0.5, m - 1 - r, any(c[0] == r for c in conns))
    for c in range(m):
        ax.plot([c + 0.5, c + 0.5], [-1, m - 0.5], color=IDLE, lw=1.2)
        node(ax, c + 0.5, -1.4, any(k[1] == c for k in conns))
        for r in range(m):
            ax.plot(c + 0.5, m - 1 - r, "s", ms=3, color="k")
    for r, c in conns:
        y = m - 1 - r
        ax.plot([-0.3, c + 0.5], [y, y], color=ACT, lw=3, zorder=3)
        ax.plot([c + 0.5, c + 0.5], [y, -1.2], color=ACT, lw=3, zorder=3)
    ax.text(-1.15, (m - 1) / 2, "inputs", rotation=90, ha="center", va="center", fontsize=8)
    ax.text((m) / 2, -2.15, "outputs", ha="center", fontsize=8)
    ax.set_xlim(-1.5, m + 0.3)
    ax.set_ylim(-2.5, m)


def fig_switches(path="../figures/fig_switches"):
    fig, axes = plt.subplots(2, 4, figsize=(8.2, 4.3))
    panels = [(panel_nonblocking, "(a) non-blocking network"),
              (panel_bus, "(b) bus"),
              (panel_array, "(c) linear array"),
              (panel_circuit_array, "(d) circuit-switched array"),
              (panel_ring, "(e) ring"),
              (panel_tree, "(f) binary tree"),
              (lambda ax: crossbar(ax, [(0, 3), (2, 1)]), "(g) crossbar"),
              (lambda ax: crossbar(ax, [(0, 1), (2, 3)]), "(h) permutation network")]
    for ax, (f, title) in zip(axes.ravel(), panels):
        f(ax)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title)
    fig.tight_layout(w_pad=1.0, h_pad=1.5)
    fig.savefig(path + ".pdf")
    fig.savefig(path + ".png", dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------- Erlang
def erlang_B(N, rho):
    b = 1.0
    for k in range(1, N + 1):
        b = rho * b / (k + rho * b)
    return b


def idle_fraction(N, rho):
    """Mean number of idle circuits divided by N: (N - rho (1 - B)) / N."""
    return (N - rho * (1 - erlang_B(N, rho))) / N


def fig_erlang(path="../figures/fig_erlang"):
    Ns = [100, 1000, 10000]
    cols = ["#257de0", "#f47230", "#00b894"]
    fig, axes2 = plt.subplots(2, 2, figsize=(9.2, 7.0))
    axes = axes2[0]
    x = np.linspace(0.6, 1.4, 161)
    data = {}
    for N, c in zip(Ns, cols):
        y = [idle_fraction(N, xx * N) for xx in x]
        axes[0].plot(x, y, color=c, lw=1.8, label=f"$N={N}$")
        data[N] = {"x": x.tolist(), "idle": y}
    axes[0].plot(x, np.maximum(0, 1 - x), "k--", lw=1.2, label=r"$N\to\infty$: $\max(0,1-\rho/N)$")
    axes[0].axvline(1, color="0.5", ls=":", lw=1)
    axes[0].set_xlabel(r"load per circuit $\rho/N$")
    axes[0].set_ylabel("fraction of idle circuits (condensate)")
    axes[0].set_title("(a) condensation of idle circuits")
    axes[0].legend(frameon=False, fontsize=8)
    beta = np.linspace(-3, 3, 121)
    for N, c, mk in zip(Ns, cols, ["o", "s", "^"]):
        bb = beta[::6]
        vals = []
        for b_ in bb:
            # solve N = rho + b sqrt(rho) for rho
            s = (-b_ + np.sqrt(b_ ** 2 + 4 * N)) / 2
            r = s * s
            vals.append(idle_fraction(N, r) * N / np.sqrt(r))
        axes[1].plot(bb, vals, mk, color=c, ms=4, label=f"$N={N}$")
    lim = beta + norm.pdf(beta) / norm.cdf(beta)
    axes[1].plot(beta, lim, "k-", lw=1.4, label=r"$\beta+\varphi(\beta)/\Phi(\beta)$")
    axes[1].set_xlabel(r"$\beta=(N-\rho)/\sqrt{\rho}$")
    axes[1].set_ylabel(r"idle circuits$\,/\sqrt{\rho}$")
    axes[1].set_title(r"(b) scaling window of width $\sqrt{N}$")
    axes[1].legend(frameon=False, fontsize=8)
    # (c), (d): the SVM counterpart -- Cover's separability transition (hard margin exists iff separable)
    from scipy.stats import binom
    ds = [10, 100, 1000]
    al = np.linspace(1.0, 3.0, 401)
    for d, c in zip(ds, cols):
        n = np.maximum(np.round(al * d).astype(int), 1)
        P = binom.cdf(d - 1, n - 1, 0.5)
        axes2[1, 0].plot(n / d, P, color=c, lw=1.8, label=f"$d={d}$")
        data["cover_%d" % d] = {"alpha": (n / d).tolist(), "p_sep": P.tolist()}
    axes2[1, 0].plot([1, 2, 2, 3], [1, 1, 0, 0], "k--", lw=1.2, label=r"$d\to\infty$: step at $\alpha=2$")
    axes2[1, 0].axvline(2, color="0.5", ls=":", lw=1)
    axes2[1, 0].set_xlabel(r"load $\alpha=n/d$ (training points per dimension)")
    axes2[1, 0].set_ylabel("probability that a hard-margin SVM exists")
    axes2[1, 0].set_title("(c) the SVM: separability of random data")
    axes2[1, 0].legend(frameon=False, fontsize=8)
    zz = np.linspace(-3, 3, 121)
    for d, c, mk in zip(ds, cols, ["o", "s", "^"]):
        zb = zz[::6]
        alpha_z = 2 - zb / np.sqrt(d / 2)
        n = np.maximum(np.round(alpha_z * d).astype(int), 1)
        P = binom.cdf(d - 1, n - 1, 0.5)
        axes2[1, 1].plot((2 - n / d) * np.sqrt(d / 2), P, mk, color=c, ms=4, label=f"$d={d}$")
    axes2[1, 1].plot(zz, norm.cdf(zz), "k-", lw=1.4, label=r"$\Phi((2-\alpha)\sqrt{d/2})$")
    axes2[1, 1].set_xlabel(r"$(2-\alpha)\sqrt{d/2}$")
    axes2[1, 1].set_ylabel("probability that a hard-margin SVM exists")
    axes2[1, 1].set_title(r"(d) scaling window of width $1/\sqrt{d}$")
    axes2[1, 1].legend(frameon=False, fontsize=8)
    for ax in axes2.ravel():
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path + ".pdf")
    fig.savefig(path + ".png", dpi=200)
    plt.close(fig)
    return data


def saddle(N, rho):
    """Pinsky (1992), eq. (3): s/(1-s) + rho s = N."""
    return ((N + rho + 1) - np.sqrt((N + rho + 1) ** 2 - 4 * rho * N)) / (2 * rho)


def large_limits(sizes=(50, 500, 5000), rho=0.5, c=1.0):
    """Throughput per node of large networks: exact sums vs closed-form limits."""
    from scipy.special import gammaln

    def mean_i(logs):
        logs = np.array(logs)
        w = np.exp(logs - logs.max())
        i = np.arange(len(logs))
        return float((w * i).sum() / w.sum())

    lc = lambda m, i: gammaln(m + 1) - gammaln(i + 1) - gammaln(m - i + 1)
    lr = np.log(rho)
    out = {"rho": rho, "c": c, "exact": {}, "limit": {}}
    for m in sizes:
        n = m
        # linear array: matchings of a path, coefficients via log-recursion over i
        la = [lc(n - i, i) + i * lr for i in range(n // 2 + 1)]   # a_i = C(n-i, i)
        out["exact"][str(m)] = {
            "nonblocking": mean_i([lc(n, i) + i * lr for i in range(n + 1)]) / n,
            "bus": (n * rho / (1 + n * rho)) / n,
            "array": mean_i(la) / n,
            "circuit_array": mean_i([lc(n, 2 * i) + i * lr for i in range(n // 2 + 1)]) / n,
            "crossbar": mean_i([2 * lc(m, i) + i * lr for i in range(m + 1)]) / m,
            "permutation_fixed_rho": mean_i([2 * lc(m, i) + gammaln(i + 1) + i * lr for i in range(m + 1)]) / m,
            "permutation_rho_c_over_m": mean_i([2 * lc(m, i) + gammaln(i + 1) + i * np.log(c / m) for i in range(m + 1)]) / m,
            "erlang_busy_fraction_at_rho_over_N_0.8": 0.8 * (1 - erlang_B(m, 0.8 * m)),
        }
    q = sqrt(1 + 4 * rho)
    out["limit"] = {
        "nonblocking": rho / (1 + rho),
        "bus": 0.0,
        "array": 2 * rho / (q * (1 + q)),
        "circuit_array": sqrt(rho) / (2 * (1 + sqrt(rho))),
        "crossbar": sqrt(rho) / (1 + sqrt(rho)),
        "permutation_rho_c_over_m": ((2 * c + 1) - sqrt(4 * c + 1)) / (2 * c),   # root of x = c(1-x)^2 in (0,1)
        "erlang_busy_fraction_at_rho_over_N_0.8": 0.8,
    }
    return out


# ----------------------------------------------------------------- Erlang model figure
def fig_erlang_model(path="../figures/fig_erlang_model", N=20, loads=(14.0, 26.0)):
    """(a) The Erlang loss system. (b) Its occupancy distribution P(n) = (rho^n/n!)/Z(N)."""
    from matplotlib.patches import Rectangle, FancyArrowPatch
    fig = plt.figure(figsize=(7.2, 6.0))
    ax = fig.add_axes([0.01, 0.53, 0.47, 0.43])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.6)
    ax.axis("off")
    ax.set_title("(a) the Erlang loss system", loc="left")
    # switch with N = 8 circuits drawn
    nb = 8
    busy = [1, 1, 0, 1, 1, 0, 1, 1]
    x0, y0, wbox, hbox = 4.0, 0.8, 2.2, 0.55
    ax.add_patch(Rectangle((x0 - 0.3, y0 - 0.3), wbox + 0.6, nb * 0.62 + 0.4, fc="none", ec=IDLE, lw=1.0, ls="--"))
    for k in range(nb):
        yy = y0 + k * 0.62
        ax.add_patch(Rectangle((x0, yy), wbox, hbox, fc="#00a37a" if busy[k] else "white", ec="k", lw=0.8))
        ax.text(x0 + wbox / 2, yy + hbox / 2, "busy" if busy[k] else "idle", ha="center", va="center",
                fontsize=7.5, color="white" if busy[k] else "k")
    ax.text(x0 + wbox / 2, y0 + nb * 0.62 + 0.25, f"$N$ circuits", ha="center", fontsize=8.5)
    arr = dict(arrowstyle="-|>", mutation_scale=11, lw=1.2, color="k")
    ax.add_patch(FancyArrowPatch((0.3, 3.3), (x0 - 0.35, 3.3), **arr))
    ax.text(0.3, 3.55, "calls arrive\n(Poisson, rate $\\lambda$)", fontsize=8, va="bottom")
    ax.add_patch(FancyArrowPatch((x0 + wbox + 0.35, 3.3), (9.7, 3.3), **arr))
    ax.text(x0 + wbox + 0.45, 3.55, "calls end\n(mean holding\ntime $1/\\nu$)", fontsize=8, va="bottom")
    ax.add_patch(FancyArrowPatch((2.0, 3.3), (2.0, 1.3), arrowstyle="-|>", mutation_scale=11, lw=1.2,
                                 color=INK2, connectionstyle="arc3,rad=0"))
    ax.text(0.3, 1.15, "lost if all $N$\ncircuits are busy", fontsize=8, color=INK2, va="top")
    ax.text(0.3, 6.2, "offered load $\\rho=\\lambda/\\nu$", fontsize=8.5)
    # (b) occupancy distribution
    ax2 = fig.add_axes([0.58, 0.585, 0.40, 0.36])
    from math import lgamma, log, exp
    n = np.arange(N + 1)
    cols = ["#257de0", "#00b894"]
    w = 0.42
    out = {}
    for j, (rho, c) in enumerate(zip(loads, cols)):
        logp = n * log(rho) - np.array([lgamma(k + 1) for k in n])
        p = np.exp(logp - logp.max())
        p /= p.sum()
        B = p[-1]
        ax2.bar(n + (j - 0.5) * w, p, width=w, color=c, alpha=0.85,
                label=fr"$\rho={rho:.0f}$: blocking $B={B:.3f}$")
        out[rho] = {"B": float(B), "mean_busy": float((n * p).sum())}
    ax2.axvline(N + 0.5, color=INK2 if "INK2" in globals() else "0.4", ls=":", lw=1)
    ax2.set_xlabel(f"number of busy circuits $n$ (of $N={N}$)")
    ax2.set_ylabel("$P(n)=\\rho^n/n!\\,/\\,Z(N)$")
    ax2.set_title("(b) occupancy distribution", loc="left")
    ax2.legend(frameon=False, fontsize=7.5, loc="upper left")
    ax2.set_xlim(-0.8, N + 1.2)
    ax2.set_xticks(range(0, N + 1, 5))
    ax2.annotate("$P(N)=B$", (N + 0.2, out[loads[1]]["B"]), xytext=(N - 6.5, out[loads[1]]["B"] * 0.93),
                 fontsize=8, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax2.grid(alpha=0.3, axis="y")
    # (c), (d): the hard-margin SVM as the gap closes (data of Example 1)
    from sklearn.svm import SVC
    PLUS, MINUS = "#257de0", "#f47230"
    Xpos = np.array([(1, 3), (2, 1), (1, 4), (3, 2), (2, 3), (3, 0.5), (3, 3.5)], float)
    Xneg = np.array([(1, 1), (1, 0), (0, 0), (0, 1.5), (-0.5, 2.5), (0, 1)], float)
    u = np.array([2.0, 1.0]) / np.sqrt(5)
    for k, (shift, lab) in enumerate([(0.0, "(c) wide margin"), (np.sqrt(5) / 5, "(d) the classes moved closer")]):
        Xp = Xpos - shift * u
        X = np.vstack([Xp, Xneg]); y = np.r_[np.ones(len(Xp)), -np.ones(len(Xneg))]
        sv = SVC(kernel="linear", C=1e9, tol=1e-12).fit(X, y)
        wv, bv = sv.coef_[0], sv.intercept_[0]
        al = np.zeros(len(y)); al[sv.support_] = np.abs(sv.dual_coef_[0])
        axc = fig.add_axes([0.03 + 0.5 * k, 0.06, 0.42, 0.40])
        xl, yl = (-1.0, 3.6), (-0.6, 4.4)
        xx = np.linspace(*xl, 100)
        line = lambda c: (c - bv - wv[0] * xx) / wv[1]
        axc.fill_between(xx, line(-1), line(1), color="#f1f1f1", lw=0, zorder=0)
        axc.plot(xx, line(0), color="k", lw=1.3, zorder=1)
        axc.plot(xx, line(1), color=PLUS, lw=0.9, ls="--", zorder=1)
        axc.plot(xx, line(-1), color=MINUS, lw=0.9, ls="--", zorder=1)
        axc.scatter(Xp[:, 0], Xp[:, 1], s=30, c=PLUS, edgecolors="white", lw=0.5, zorder=3)
        axc.scatter(Xneg[:, 0], Xneg[:, 1], s=30, c=MINUS, edgecolors="white", lw=0.5, zorder=3)
        sup = al > 1e-6
        axc.scatter(X[sup, 0], X[sup, 1], s=95, facecolors="none", edgecolors="k", lw=0.9, zorder=4)
        width, Ntot = 2 / np.linalg.norm(wv), al.sum()
        axc.set_xlabel(f"width $={width:.2f}$,   total weight $\\sum_i\\alpha_i={Ntot:.1f}$", fontsize=8.5)
        axc.set_xlim(*xl); axc.set_ylim(*yl); axc.set_aspect("equal")
        axc.set_xticks([]); axc.set_yticks([])
        for sp in axc.spines.values():
            sp.set_color("#dddddd")
        axc.set_title(lab, loc="left")
        out["svm_shift_%d" % k] = {"width": float(width), "N": float(Ntot), "n_support": int(sup.sum())}
    fig.savefig(path + ".pdf", bbox_inches="tight")
    fig.savefig(path + ".png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


# ----------------------------------------------------------------- switch / SVM pairs (Figure 12)
def fig_switch_svm(path="../figures/fig_switch_svm", T=0.3):
    """Four small switches, each next to the SVM it corresponds to."""
    from matplotlib.patches import Rectangle
    GRN = "#00a37a"                       # busy link / active connection
    PLUS, MINUS = "#257de0", "#f47230"    # class +1, class -1 (as in the rest of the paper)
    fig = plt.figure(figsize=(7.4, 5.3))
    W, H = 0.215, 0.36
    xs = [0.01, 0.255, 0.515, 0.76]
    ys = [0.555, 0.06]
    axs = [fig.add_axes([x, y, W, H]) for y in ys for x in xs]
    occ = lambda m: 1.0 / (np.exp((m - 1.0) / T) + 1.0)

    def svm_frame(ax, xl, yl, lines=True, w=(1.0, 0.0), b=0.0):
        ax.set_xlim(*xl); ax.set_ylim(*yl); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#dddddd")
        if lines:
            t = np.linspace(-10, 10, 2)
            if abs(w[1]) < 1e-12:
                for c, st, lw in [(0, "-", 1.3), (1, "--", 0.9), (-1, "--", 0.9)]:
                    ax.plot([(c - b) / w[0]] * 2, yl, color="k", ls=st, lw=lw, zorder=1)
                ax.axvspan(-1, 1, color="#f1f1f1", zorder=0)
            else:
                xx = np.linspace(*xl, 50)
                for c, st, lw in [(0, "-", 1.3), (1, "--", 0.9), (-1, "--", 0.9)]:
                    ax.plot(xx, (c - b - w[0] * xx) / w[1], color="k", ls=st, lw=lw, zorder=1)
                ax.fill_between(xx, (-1 - b - w[0] * xx) / w[1], (1 - b - w[0] * xx) / w[1],
                                color="#f1f1f1", zorder=0)

    def sw_frame(ax, xl, yl):
        ax.set_xlim(*xl); ax.set_ylim(*yl); ax.set_aspect("equal"); ax.axis("off")

    def proc(ax, x, y, c=NODE, r=0.2, ec="none"):
        ax.add_patch(Circle((x, y), r, fc=c, ec=ec, lw=1.0, zorder=5))

    # ---------------- (a) single link
    ax = axs[0]; sw_frame(ax, (-0.8, 3.8), (-2.2, 2.2))
    rho = 3.0
    ax.plot([0, 3], [0, 0], color=GRN, lw=5, alpha=rho / (1 + rho), solid_capstyle="butt")
    proc(ax, 0, 0); proc(ax, 3, 0)
    ax.text(1.5, 0.45, r"load $\rho=3$", ha="center", fontsize=8)
    ax.text(1.5, -0.75, r"busy with probability" + "\n" + r"$\rho/(1+\rho)=0.75$", ha="center", va="top", fontsize=8)
    ax.set_title("(a) one link", loc="left")
    # ---------------- (b) one training point
    ax = axs[1]; svm_frame(ax, (-1.6, 2.0), (-1.7, 1.9))
    m1 = 1 - T * np.log(rho)
    ax.scatter([m1], [0.2], s=60, c=PLUS, edgecolors="k", linewidths=0.8, zorder=4)
    ax.annotate("", xy=(m1, -0.5), xytext=(0, -0.5), arrowprops=dict(arrowstyle="<->", lw=0.9))
    ax.text(m1 / 2, -0.7, rf"$\varepsilon=m={m1:.2f}$", ha="center", va="top", fontsize=7.5, bbox=dict(fc="white", ec="none", pad=0.1, alpha=0.9), zorder=6)
    ax.text(m1 + 0.12, 0.45, rf"$n=\alpha/C=0.75$", fontsize=7.5)
    ax.text(1.03, 1.65, r"$\mu=1$", fontsize=7.5, color=INK2)
    ax.set_title("(b) one training point", loc="left")
    # ---------------- (c) non-blocking network
    ms = np.array([0.4, 0.8, 1.0, 1.3, 2.0])
    ps = occ(ms)
    ax = axs[2]; sw_frame(ax, (-0.8, 3.8), (-0.8, 4.6))
    for k, pk in enumerate(ps):
        yk = 4 - k
        ax.plot([0, 3], [yk, yk], color=GRN, lw=5, alpha=max(pk, 0.04), solid_capstyle="butt")
        ax.plot([0, 3], [yk, yk], color=IDLE, lw=0.6, zorder=0)
        proc(ax, 0, yk, r=0.17); proc(ax, 3, yk, r=0.17)
        ax.text(1.5, yk + 0.18, f"{pk:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_title("(c) independent links", loc="left")
    # ---------------- (d) points at fixed weights
    ax = axs[3]; svm_frame(ax, (-1.4, 2.4), (-0.8, 4.6))
    for k, (mk, pk) in enumerate(zip(ms, ps)):
        yk = 4 - k
        ax.scatter([mk], [yk], s=55, c=PLUS, alpha=0.25 + 0.75 * pk, edgecolors="k", linewidths=0.6, zorder=4)
        ax.text(mk + 0.17, yk, f"{pk:.2f}", va="center", fontsize=7.5)
    ax.set_title("(d) points at fixed weights", loc="left")
    # ---------------- (e) 2 x 2 crossbar
    ax = axs[4]; sw_frame(ax, (-1.6, 2.6), (-2.3, 2.3))
    m = 2
    for r in range(m):
        ax.plot([0, m], [m - 1 - r, m - 1 - r], color=IDLE, lw=1.0)
        proc(ax, -0.45, m - 1 - r, c=PLUS)
    for c in range(m):
        ax.plot([c + 0.5, c + 0.5], [-1, m - 0.5], color=IDLE, lw=1.0)
        proc(ax, c + 0.5, -1.4, c=MINUS)
        for r in range(m):
            ax.plot(c + 0.5, m - 1 - r, "s", ms=3, color="k")
    r0, c0 = 0, 1
    ax.plot([-0.25, c0 + 0.5], [m - 1 - r0] * 2, color=GRN, lw=3, zorder=3)
    ax.plot([c0 + 0.5] * 2, [m - 1 - r0, -1.2], color=GRN, lw=3, zorder=3)
    ax.text(-1.05, 0.5, "inputs\n(class $+1$)", rotation=90, ha="center", va="center", fontsize=7.5)
    ax.text(1.0, -2.05, "outputs (class $-1$)", ha="center", fontsize=7.5)
    ax.set_title("(e) $2\\times2$ crossbar", loc="left")
    # ---------------- (f) four-point SVM
    ax = axs[5]
    Xp = np.array([[2, 2], [3, 3]]); Xn = np.array([[0, 0], [1, 1]])
    svm_frame(ax, (-0.7, 3.7), (-0.7, 3.7), w=(1.0, 1.0), b=-3.0)
    ax.plot([1, 2], [1, 2], color=GRN, lw=3, zorder=2)
    ax.scatter(Xp[:, 0], Xp[:, 1], s=55, c=PLUS, edgecolors="white", zorder=4)
    ax.scatter(Xn[:, 0], Xn[:, 1], s=55, c=MINUS, edgecolors="white", zorder=4)
    for (x, y) in [(1, 1), (2, 2)]:
        ax.scatter([x], [y], s=150, facecolors="none", edgecolors="k", lw=0.9, zorder=5)
    ax.text(2.25, 1.75, r"$\alpha=1$", fontsize=7.5, bbox=dict(fc="white", ec="none", pad=0.1, alpha=0.9), zorder=6)
    ax.text(1.25, 0.6, r"$\alpha=1$", fontsize=7.5, bbox=dict(fc="white", ec="none", pad=0.1, alpha=0.9), zorder=6)
    ax.text(3.6, -0.3, r"$\sum_i\alpha_iy_i=0$", ha="right", fontsize=7.5, bbox=dict(fc="white", ec="none", pad=0.1, alpha=0.9), zorder=6)
    ax.set_title("(f) four-point SVM", loc="left")
    # ---------------- (g) bus
    ax = axs[6]; sw_frame(ax, (-0.8, 3.8), (-2.0, 2.6))
    ax.plot([-0.4, 3.4], [0, 0], color="k", lw=2.5)
    for k in range(4):
        on = k in (0, 2)
        ax.plot([k, k], [0, 1.2], color=GRN if on else IDLE, lw=3 if on else 1.0)
        proc(ax, k, 1.4)
    ax.plot([0, 2], [0, 0], color=GRN, lw=4, zorder=3)
    ax.text(1.5, -0.45, "one shared bus:\nat most one call", ha="center", va="top", fontsize=7.5)
    ax.set_title("(g) bus", loc="left")
    # ---------------- (h) coincident points share a budget
    ax = axs[7]; svm_frame(ax, (-2.4, 2.4), (-0.9, 3.0))
    jit = [(-0.07, 0.07), (0.07, 0.07), (0.0, -0.07)]
    for dx, dy in jit:
        ax.scatter([1 + dx], [1.2 + dy], s=40, c=PLUS, edgecolors="white", lw=0.5, zorder=4)
    ax.scatter([1], [1.2], s=230, facecolors="none", edgecolors="k", lw=0.9, zorder=5)
    ax.scatter([2.0, 1.8], [0.2, 2.3], s=45, c=PLUS, edgecolors="white", zorder=4)
    ax.scatter([-1], [1.2], s=45, c=MINUS, edgecolors="white", zorder=4)
    ax.scatter([-1], [1.2], s=150, facecolors="none", edgecolors="k", lw=0.9, zorder=5)
    ax.scatter([-1.9, -1.7], [0.1, 2.5], s=45, c=MINUS, edgecolors="white", zorder=4)
    ax.text(1.25, 1.55, r"$\times3$", fontsize=7.5)
    ax.text(0.0, -0.6, r"$\alpha_1+\alpha_2+\alpha_3=1/2$", ha="center", fontsize=7.5, bbox=dict(fc="white", ec="none", pad=0.1, alpha=0.9), zorder=6)
    ax.set_title("(h) coincident points", loc="left")
    fig.savefig(path + ".pdf", bbox_inches="tight")
    fig.savefig(path + ".png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    # checks: the four-point SVM and the coincident-point SVM
    from sklearn.svm import SVC
    X4 = np.vstack([Xp, Xn]); y4 = np.array([1, 1, -1, -1.0])
    s4 = SVC(kernel="linear", C=1e6, tol=1e-12).fit(X4, y4)
    Xh = np.array([[1, 1.2]] * 3 + [[2.0, 0.2], [1.8, 2.3], [-1, 1.2], [-1.9, 0.1], [-1.7, 2.5]])
    yh = np.array([1, 1, 1, 1, 1, -1, -1, -1.0])
    sh = SVC(kernel="linear", C=1e6, tol=1e-12).fit(Xh, yh)
    ah = np.zeros(len(yh)); ah[sh.support_] = np.abs(sh.dual_coef_[0])
    return {"single_point_margin": float(m1), "levels_m": ms.tolist(), "occupations": ps.tolist(),
            "four_point_w": s4.coef_[0].tolist(), "four_point_b": float(s4.intercept_[0]),
            "four_point_alpha": np.abs(s4.dual_coef_[0]).tolist(),
            "coincident_w": sh.coef_[0].tolist(), "coincident_b": float(sh.intercept_[0]),
            "coincident_group_alpha_sum": float(ah[:3].sum()), "coincident_minus_alpha": float(ah[5])}


def tree_kernel_check(depth=3):
    """Ancestor kernel on the leaves of a binary tree: K(i,j) = number of common ancestors."""
    L = 2 ** depth
    leaves = range(L, 2 * L)
    anc = lambda v: {v >> k for k in range(depth + 1)}
    K = np.array([[len(anc(u) & anc(v)) for v in leaves] for u in leaves], float)
    D = np.array([[len(tree_path(u, v)) - 1 for v in leaves] for u in leaves], float)
    min_eig = float(np.linalg.eigvalsh(K).min())
    exp_min = {str(t): float(np.linalg.eigvalsh(np.exp(-t * D)).min()) for t in (0.1, 0.5, 1.0, 3.0)}
    return {"K_row0": K[0].tolist(), "identity_K_eq_4_minus_d_over_2": bool(np.allclose(K, depth + 1 - D / 2)),
            "min_eig_K": min_eig, "min_eig_exp_minus_t_d": exp_min}


def fig_tree_kernel(path="../figures/fig_tree_kernel", depth=3, C=1.0):
    """(a) binary tree with shared ancestors, (b) ancestor kernel matrix, (c) SVM node weights."""
    from sklearn.svm import SVC
    PLUS, MINUS, GRN = "#257de0", "#f47230", "#00a37a"
    L = 2 ** depth
    leaves = list(range(L, 2 * L))
    anc = lambda v: {v >> k for k in range(depth + 1)}
    K = np.array([[len(anc(u) & anc(v)) for v in leaves] for u in leaves], float)
    y = np.array([1, 1, 1, -1, -1, -1, -1, 1], float)
    sv = SVC(kernel="precomputed", C=C, tol=1e-12).fit(K, y)
    a = np.zeros(L); a[sv.support_] = np.abs(sv.dual_coef_[0])
    q = a * y
    b = float(sv.intercept_[0])
    wnode = {v: float(sum(q[i] for i, l in enumerate(leaves) if v in anc(l))) for v in range(1, 2 * L)}
    f = K @ q + b
    pos = {}
    for lvl in range(depth + 1):
        cnt = 2 ** lvl
        for j in range(cnt):
            pos[cnt + j] = ((j + 0.5) * L / cnt - 0.5, 1.1 * (depth - lvl))
    fig = plt.figure(figsize=(8.4, 3.0))
    axA = fig.add_axes([0.0, 0.04, 0.37, 0.86])
    axB = fig.add_axes([0.405, 0.10, 0.21, 0.76])
    axC = fig.add_axes([0.635, 0.04, 0.37, 0.86])

    def draw_tree(ax, hl=None):
        for v in range(2, 2 * L):
            pv = v // 2
            on = hl is not None and any(v in h and pv in h for h in hl)
            col = hl[[v in h and pv in h for h in hl].index(True)].col if on else IDLE
            ax.plot([pos[v][0], pos[pv][0]], [pos[v][1], pos[pv][1]], color=IDLE, lw=1.0, zorder=1)
        ax.set_xlim(-0.8, L - 0.2); ax.set_ylim(-0.75, 1.1 * depth + 1.0); ax.set_aspect("equal"); ax.axis("off")

    # (a) shared ancestors
    ax = axA
    draw_tree(ax)
    pairs = [((8, 9), GRN, "siblings: $K=3$"), ((9, 13), "#9b59b6", "opposite halves: $K=1$")]
    for (u, v), col, lab in pairs:
        shared = anc(u) & anc(v)
        for path_leaf in (u, v):
            nodes = sorted(anc(path_leaf))
            for x in nodes[1:]:
                px = x // 2
                if px in shared and x in shared:
                    ax.plot([pos[x][0], pos[px][0]], [pos[x][1], pos[px][1]], color=col, lw=3.0, zorder=2)
        for n in shared:
            ax.add_patch(Circle(pos[n], 0.24, fc=col, ec="none", alpha=0.45, zorder=3))
        for lf in (u, v):
            for x in sorted(anc(lf))[1:]:
                px = x // 2
                if not (px in shared and x in shared):
                    ax.plot([pos[x][0], pos[px][0]], [pos[x][1], pos[px][1]], color=col, lw=1.4, ls="--", zorder=2)
    for v in range(1, L):
        ax.add_patch(Circle(pos[v], 0.13, fc="white", ec="k", lw=0.8, zorder=4))
    for i, l in enumerate(leaves):
        ax.add_patch(Circle(pos[l], 0.17, fc="0.35", ec="none", zorder=4))
        ax.text(pos[l][0], pos[l][1] - 0.38, str(i + 1), ha="center", va="top", fontsize=7.5)
    ax.text(-0.7, 4.3, "leaves 1, 2: share\n3 nodes, $K=3$", color=GRN, fontsize=7.5, va="top")
    ax.text(4.4, 4.3, "leaves 2, 6: share\nonly the root, $K=1$", color="#9b59b6", fontsize=7.5, va="top")
    ax.set_title("(a) shared ancestors", loc="left")
    # (b) kernel matrix
    ax = axB
    ax.imshow(K, cmap="Greys", vmin=0, vmax=5.5)
    for i in range(L):
        for j in range(L):
            ax.text(j, i, f"{int(K[i, j])}", ha="center", va="center", fontsize=7.5,
                    color="white" if K[i, j] >= 4 else "k")
    ax.set_xticks(range(L)); ax.set_yticks(range(L))
    ax.set_xticklabels(range(1, L + 1), fontsize=7.5); ax.set_yticklabels(range(1, L + 1), fontsize=7.5)
    ax.tick_params(length=0)
    ax.set_title(r"(b) kernel $K(i,j)$", loc="left")
    # (c) SVM node weights
    ax = axC
    draw_tree(ax)
    for v in range(1, L):
        wv = wnode[v]
        ax.add_patch(Circle(pos[v], 0.13, fc="white", ec="k", lw=0.8, zorder=4))
        ax.text(pos[v][0] + 0.2, pos[v][1] + 0.12, f"{wv:+.2f}" if abs(wv) > 5e-3 else "0", fontsize=7, zorder=6,
                bbox=dict(fc="white", ec="none", pad=0.05, alpha=0.9))
    for i, l in enumerate(leaves):
        c = PLUS if y[i] > 0 else MINUS
        ax.add_patch(Circle(pos[l], 0.17, fc=c, ec="none", zorder=4))
        if a[i] >= C - 1e-6:
            ax.add_patch(Circle(pos[l], 0.3, fc="none", ec="k", lw=0.9, zorder=5))
        elif a[i] > 1e-6:
            ax.add_patch(Circle(pos[l], 0.3, fc="none", ec="k", lw=0.9, ls="--", zorder=5))
        ax.text(pos[l][0], pos[l][1] - 0.4, f"{wnode[l]:+.2f}", ha="center", va="top", fontsize=6.5)
    ax.set_title(r"(c) SVM: weights on the nodes", loc="left")
    fig.savefig(path + ".pdf", bbox_inches="tight")
    fig.savefig(path + ".png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return {"labels": y.tolist(), "alpha": a.tolist(), "b": b, "scores": f.tolist(),
            "node_weights": {str(k): v for k, v in wnode.items()},
            "score_equals_path_sum": bool(np.allclose(f, [sum(wnode[v] for v in anc(l)) + b for l in leaves]))}


if __name__ == "__main__":
    enum = enumerate_all()
    closed = closed_forms()
    match = {k: enum[k][:len(closed[k])] == closed[k][:len(enum[k])] or
             [x for x in enum[k] if x] == [x for x in closed[k] if x] for k in enum}
    zr = zeros_report()
    ident = check_identities()
    fig_switches()
    fig_erlang()
    er = {}
    for N in (100, 1000, 10000):
        er[str(N)] = {"idle_at_0.8": idle_fraction(N, 0.8 * N),
                      "idle_at_1.0": idle_fraction(N, 1.0 * N),
                      "idle_at_1.2": idle_fraction(N, 1.2 * N),
                      "sqrtN_idle_at_1.0": idle_fraction(N, N) * sqrt(N),
                      "saddle_at_1.0": saddle(N, N)}
    res = {"enumeration_n8_m4": enum, "closed_forms": closed, "match": match,
           "zeros_n24": zr, "identities": ident, "erlang": er,
           "halfin_whitt_limit_at_beta0": float(norm.pdf(0) / norm.cdf(0)),
           "large_limits": large_limits(),
           "switch_svm_pairs": fig_switch_svm(),
           "tree_kernel": tree_kernel_check(),
           "tree_kernel_svm": fig_tree_kernel(),
           "erlang_model_N20": {str(k): v for k, v in fig_erlang_model().items()}}
    json.dump(res, open("results_switching.json", "w"), indent=2)
    print(json.dumps({k: res[k] for k in ("match", "zeros_n24", "identities", "erlang",
                                          "halfin_whitt_limit_at_beta0", "large_limits")}, indent=1))

