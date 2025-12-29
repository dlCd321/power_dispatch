from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from .case import decision_to_arrays


def cost(decision: np.ndarray, case: Dict) -> float:
    pg, _ = decision_to_arrays(decision, case)
    pg_kw = pg * case["base_kva"]
    return float(np.sum(pg_kw * case["bids_cost"]))


def _bound_violation(values: np.ndarray, lower: float, upper: float) -> float:
    return float(np.sum(np.maximum(lower - values, 0.0) + np.maximum(values - upper, 0.0)))


def violations(
    decision: np.ndarray,
    flows: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    case: Dict,
) -> Dict[str, float]:
    U, Pbr, Qbr, I2 = flows
    pg, qg = decision_to_arrays(decision, case)
    bounds = case["bounds"]

    pg_idx = [bus - 1 for bus in case["pg_buses"]]
    qg_idx = [bus - 1 for bus in case["qg_buses"]]

    pg_viol = _bound_violation(pg[pg_idx], bounds["pg_min"], bounds["pg_max"])
    qg_viol = _bound_violation(qg[qg_idx], bounds["qg_min"], bounds["qg_max"])
    pbr_viol = _bound_violation(Pbr, bounds["p_br_min"], bounds["p_br_max"])
    qbr_viol = _bound_violation(Qbr, bounds["q_br_min"], bounds["q_br_max"])
    u_viol = _bound_violation(U, bounds["u_min"], bounds["u_max"])

    last = case["n_bus"] - 1
    res_p = Pbr[-1] + pg[last] - case["loads_p"][last] - I2[-1] * case["branch_r"][-1]
    res_q = Qbr[-1] + qg[last] - case["loads_q"][last] - I2[-1] * case["branch_x"][-1]
    balance_viol = float(abs(res_p) + abs(res_q))

    total = pg_viol + qg_viol + pbr_viol + qbr_viol + u_viol + balance_viol
    return {
        "pg": pg_viol,
        "qg": qg_viol,
        "p_br": pbr_viol,
        "q_br": qbr_viol,
        "u": u_viol,
        "balance": balance_viol,
        "total": total,
    }


def penalized_objective(
    decision: np.ndarray,
    case: Dict,
    penalty_weight: float = 1e4,
) -> Tuple[float, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], Dict[str, float]]:
    from .distflow import forward_sweep

    flows = forward_sweep(decision, case)
    penalty = violations(decision, flows, case)
    obj = cost(decision, case) + penalty_weight * penalty["total"]
    return float(obj), flows, penalty
