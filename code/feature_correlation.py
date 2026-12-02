"""Section 11.5 (Feature correlations): the walk expansion of the linear SVM
as an expansion in feature correlations, on Fisher's Iris data
(versicolor against virginica, all four features, in cm).

Checks
  * the point-point matrix X X^T and the feature covariance X^T X share
    their non-zero eigenvalues;
  * the least-squares SVM / ridge solution w = (X^T X + lam I)^{-1} X^T y
    equals the series lam^{-1} sum_m (-X^T X / lam)^m X^T y, whose leading
    term is the difference of the class means;
  * the angle between the mean difference and the fully corrected direction.
Writes results_feature_correlation.json.
"""
import json
import numpy as np
from sklearn.datasets import load_iris

X, y = load_iris(return_X_y=True)
keep = y > 0
X = X[keep]
y = np.where(y[keep] == 2, 1.0, -1.0)          # +1 virginica, -1 versicolor
Xc = X - X.mean(axis=0)                         # centring replaces the bias

G = Xc @ Xc.T
S = Xc.T @ Xc
eig_S = np.sort(np.linalg.eigvalsh(S))[::-1]
eig_G = np.sort(np.linalg.eigvalsh(G))[::-1][:4]
corr = np.corrcoef(Xc.T)

lam = 200.0
field = Xc.T @ y                                # n/2 * (mean_virginica - mean_versicolor)
w = np.linalg.solve(S + lam * np.eye(4), field)
term = field / lam
partial = term.copy()
errors = {}
for m in range(0, 61):
    if m > 0:
        term = -S @ term / lam
        partial = partial + term
    errors[m] = float(np.linalg.norm(partial - w) / np.linalg.norm(w))

w0 = np.linalg.solve(S, field)                  # lam -> 0: fully corrected direction
cos = float(field @ w0 / np.linalg.norm(field) / np.linalg.norm(w0))

res = {
    "eig_cov": eig_S.tolist(),
    "eig_gram_top4": eig_G.tolist(),
    "max_eig_difference": float(np.max(np.abs(eig_S - eig_G))),
    "correlation_matrix": corr.round(4).tolist(),
    "lambda": lam,
    "spectral_ratio": float(eig_S[0] / lam),
    "relative_error_after_terms": {str(m + 1): errors[m] for m in (0, 1, 2, 4, 9, 29, 60)},
    "cos_mean_difference_vs_full": cos,
    "angle_deg": float(np.degrees(np.arccos(cos))),
}
json.dump(res, open("results_feature_correlation.json", "w"), indent=2)
for k, v in res.items():
    print(k, v)
