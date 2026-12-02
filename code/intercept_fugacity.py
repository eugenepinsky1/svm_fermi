"""Section 7.2: fitting the intercept of logistic regression is computing a fugacity.

With the weights w fixed, give training point i the load rho_i = exp(w . x_i).
The grand partition function of these non-interfering two-state agents is
G(t) = prod_i (1 + rho_i t), and the fugacity s fixed by E_s[xi] = N with
N = number of positive labels coincides with exp(b), where b is the
maximum-likelihood intercept. Checked on the breast-cancer data (standardized).
Writes results_intercept_fugacity.json.
"""
import json
import numpy as np
from scipy.optimize import brentq
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

X, y = load_breast_cancer(return_X_y=True)
X = StandardScaler().fit_transform(X)
clf = LogisticRegression(C=1.0, solver="newton-cholesky", tol=1e-14, max_iter=1000).fit(X, y)
w, b = clf.coef_[0], clf.intercept_[0]
rho = np.exp(X @ w)
N = int(y.sum())
mean_xi = lambda s: float(np.sum(rho * s / (1 + rho * s)))     # t dlogG/dt
s = brentq(lambda s: mean_xi(s) - N, 1e-12, 1e12, xtol=1e-15, rtol=1e-15)
res = {"n": int(len(y)), "N_positive": N, "intercept_b": float(b),
       "log_fugacity": float(np.log(s)), "difference": float(abs(np.log(s) - b))}
json.dump(res, open("results_intercept_fugacity.json", "w"), indent=2)
print(res)
