from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from .case import decision_to_arrays


def forward_sweep(decision: np.ndarray, case: Dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pg, qg = decision_to_arrays(decision, case)
    loads_p = case["loads_p"]
    loads_q = case["loads_q"]
    r = case["branch_r"]
    x = case["branch_x"]

    n_bus = case["n_bus"]
    n_br = case["n_branch"]
    U = np.zeros(n_bus, dtype=float)
    Pbr = np.zeros(n_br, dtype=float)
    Qbr = np.zeros(n_br, dtype=float)
    I2 = np.zeros(n_br, dtype=float)

    U[0] = 1.0
    Pbr[0] = pg[0] - loads_p[0]
    Qbr[0] = qg[0] - loads_q[0]
    I2[0] = (Pbr[0] ** 2 + Qbr[0] ** 2) / max(U[0] ** 2, 1e-8)
    U_sq = U[0] ** 2 - 2.0 * (r[0] * Pbr[0] + x[0] * Qbr[0]) + (r[0] ** 2 + x[0] ** 2) * I2[0]
    U[1] = np.sqrt(max(U_sq, 1e-8))

    for i in range(1, n_br):
        Pbr[i] = Pbr[i - 1] + pg[i] - loads_p[i] - I2[i - 1] * r[i - 1]
        Qbr[i] = Qbr[i - 1] + qg[i] - loads_q[i] - I2[i - 1] * x[i - 1]
        I2[i] = (Pbr[i] ** 2 + Qbr[i] ** 2) / max(U[i] ** 2, 1e-8)
        U_sq = U[i] ** 2 - 2.0 * (r[i] * Pbr[i] + x[i] * Qbr[i]) + (r[i] ** 2 + x[i] ** 2) * I2[i]
        U[i + 1] = np.sqrt(max(U_sq, 1e-8))

    return U, Pbr, Qbr, I2
