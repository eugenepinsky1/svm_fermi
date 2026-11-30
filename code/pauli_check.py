"""Pauli-paramagnetism check (Section 3.6): bias susceptibility on Example 2.

chi = dM/db at fixed w, with M = sum_i alpha_i y_i, equals -(C/T) sum_i n_i (1 - n_i).
At low T only the free support vectors E and F (n = 1/4) contribute: T|chi| -> 2*(1/4)*(3/4)*C = 0.375.
"""
import numpy as np
import schematics as S
from experiments import solve_T

X, y, C = S.X, S.y, 1.0
Z = np.hstack([y[:, None] * X, y[:, None]])
th = np.zeros(3)
for T in [1.0, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001]:
    th, V, n, m, g = solve_T(Z, C, T, th)
    print(f"T={T:<6g} T*|chi|={(n * (1 - n)).sum() * C:.4f}")
print("prediction:", 2 * 0.25 * 0.75 * C)
