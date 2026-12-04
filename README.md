# Support Vector Machines as Degenerate Fermi and Bose Systems — code

Code that reproduces every figure and numerical value in

> E. Pinsky, *Support Vector Machines as Degenerate Fermi and Bose Systems: Exclusion, Residual Entropy and Condensation in Margin Classifiers* (submitted to *Entropy*).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd code
```

## Reproducing the paper

Run the scripts from the `code/` directory. They write PDF and PNG figures to `figures/` and JSON files with the numerical values next to the scripts; each runs in under a minute on a laptop. The folder `results/` holds the JSON outputs used in the paper, for comparison.

| Script | Paper figures | What it does |
|---|---|---|
| `schematics.py` | Figs. 1–4, 6–11 | Worked Examples 1–2 (hard and soft margin), whose data are reused in all schematic figures: Fermi function, Bose function and log-barrier, finite temperature, Fermi sea, SVM vs logistic regression, charges/dipole, three statistics (Fermi–Dirac, Maxwell–Boltzmann, Bose–Einstein), hard vs soft margin |
| `kernels.py` | Section 3.3, Fig. 5 | Hard-margin SVM with an RBF kernel on the data of Example 2: the kernel makes the data separable for every bandwidth; small σ gives an ideal gas (all points support vectors, N = n), large σ the approach to condensation (N grows to thousands). Fig. 5: the same data with linear, cubic and RBF kernels, in the plane and projected on w, from a Fermi system to a dilute Bose gas. Writes `results_kernels.json` |
| `experiments.py` | Figs. 25, 26, 28 | Synthetic 2D data: occupations vs. level energy; residual-entropy law and the identity dV/dT = S_tot; hard-margin condensation vs. Gardner's equation of state; soft-margin occupation fractions. Writes `results.json` |
| `realdata.py` | Fig. 27 | Residual-entropy law on the Wisconsin diagnostic breast-cancer data (bundled with scikit-learn). Writes `results_real.json` |
| `bose_residual.py` | Section 6.3 | Bosonic residual-entropy law on Example 1: bosonic (barrier) SVM solved by Newton's method as T → 0, compared with C Σ S_B(α_hard/C). Writes `results_bose.json` |
| `pauli_check.py` | Section 3.6 | Bias susceptibility (Pauli paramagnetism) on Example 2: T·|χ| → 0.375 from the free support vectors E and F |
| `cluster_expansion.py` | Section 12.5 | Walk (cluster) expansion of the RBF-kernel hard-margin SVM on Example 2 for several kernel widths. Writes `results_cluster.json` |
| `intercept_fugacity.py` | Section 7.2 | For fixed weights, the maximum-likelihood intercept of logistic regression equals the log-fugacity of ensemble averaging with loads exp(w·x_i) (breast-cancer data). Writes `results_intercept_fugacity.json` |
| `criticality.py` | Section 8.2, Fig. 12 | Exact finite-size scaling of Cover's separability probability; total soft-margin occupation at the critical load α = 2 versus dC. Writes `results_criticality.json` |
| `feature_correlation.py` | Section 12.6 (Feature correlations) | Iris versicolor vs virginica: shared eigenvalues of X Xᵀ and Xᵀ X; the least-squares SVM / ridge solution as a series in powers of the feature covariance, eq. (45); angle between the class-mean difference and the fully corrected direction. Writes `results_feature_correlation.json` |
| `cutset.py` | Section 12.7 (Decomposition by cut-sets), Fig. 29 | Two non-interacting clusters (RBF kernel exactly zero between them): the SVM dual solved cluster by cluster for fixed bias, with the bias fixed by the single neutrality condition, reproduces the full SVM to machine precision. Writes `results_cutset.json` |
| `switching.py` | Sections 9.2–9.5, Figs. 13–17, Tables 12–13 | Fig. 13: four small switches, each next to the SVM it corresponds to (single link, non-blocking network, 2×2 crossbar, bus). The eight interconnection networks of Pinsky & Yemini (1984): drawings of all eight (`figures/fig_switches`), brute-force verification of every partition-function coefficient, zeros of Z on the negative real axis, large-network limits of the throughput; the ancestor kernel on a binary tree, eq. (36), checked positive definite, and an SVM trained with it (Fig. 14); Erlang loss system: model, occupancy distribution, the equivalence of ensembles behind eqs. (39)–(41) (carried load ρs, blocking ≈ 1 − s against the exact Erlang B, fluctuation of the random size ξ); canonical vs grand-canonical descriptions of the Erlang system and of the SVM (C-SVM vs ν-SVM on Example 2, the zero-energy cluster B, D, F; Fig. 16) and its hard-margin SVM counterpart (Fig. 15), and Bose condensation, with the SVM counterpart (Cover's separability probability and its 1/√d scaling window, Fig. 17) (idle-circuit fraction and its √N scaling window). Writes `results_switching.json` |
| `iris.py` | Section 10, Figs. 19–24, Listing 1 | Fisher's Iris data: flower schematic, histograms by species (seaborn), petal and sepal scatter plots; hard-margin (Bose) SVMs separating setosa from versicolor and virginica; soft-margin (Fermi) SVMs for versicolor vs virginica; fermionic and bosonic residual-entropy laws, including the maximum-entropy resolution of degenerate (tied) solutions; condensation as setosa is moved towards versicolor. Writes `results_iris.json` |

```bash
python experiments.py
python realdata.py
python bose_residual.py
python pauli_check.py
python cluster_expansion.py
python intercept_fugacity.py
python criticality.py
python switching.py
python iris.py
python feature_correlation.py
python cutset.py
python schematics.py
python kernels.py
```

## Notes on numerics

* Finite-temperature SVMs are solved by Newton's method with the exact Hessian, continued from high to low temperature.
* The zero-temperature SVM is solved with LIBSVM (via scikit-learn). In `realdata.py` the solution is refined by solving the KKT system exactly on the active set; this lowers the primal–dual gap to about 1e-14, which is needed because the residual-entropy law is a statement about differences of order T in the optimal value.
* The hard-margin SVM without bias is solved exactly as the minimum-norm point of the convex hull of {y_i x_i}, using non-negative least squares.
* In `iris.py` duplicated flowers are merged (with sample weights) before calling LIBSVM, and where the optimal solution is not unique the maximum-entropy solution on the optimal face is computed explicitly (SLSQP); this is the solution selected by the T → 0 limit.
* All random seeds are fixed.

## Data

The Breast Cancer Wisconsin (Diagnostic) data set (Wolberg, Mangasarian, Street & Street, UCI Machine Learning Repository, https://doi.org/10.24432/C5DW2B) is loaded through `sklearn.datasets.load_breast_cancer`; no download is required.

Fisher's Iris data (R.A. Fisher, *Ann. Eugen.* 7, 179–188, 1936, https://doi.org/10.1111/j.1469-1809.1936.tb02137.x; measurements by E. Anderson) are loaded through `sklearn.datasets.load_iris`. The features are kept in centimetres, unscaled, as in the paper.

The photographs in Figure 18 of the paper are not part of this repository.

## License

MIT (see `LICENSE`).

## Repository layout

```
code/       scripts that reproduce the paper
figures/    figures as they appear in the paper (regenerated by the scripts)
results/    numerical outputs quoted in the paper (JSON)
```

## Citation

If you use this code, please cite the paper (see `CITATION.cff`).
