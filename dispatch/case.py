from __future__ import annotations

import copy
from typing import Dict, List, Tuple

import numpy as np


def build_case() -> Dict:
    base_kva = 10.0
    base_v = 380.0
    loads_p_kw = np.array([2.8, 4.7, 4.2, 5.6, 2.8, 2.8, 9.3, 9.3, 2.8], dtype=float)
    loads_q_kvar = np.array([0.9, 2.8, 1.9, 3.7, 1.4, 0.9, 4.7, 4.7, 0.9], dtype=float)
    branch_r_ohm = np.array([1.03, 0.0922, 0.493, 0.366, 0.3811, 0.819, 0.1872, 0.7114], dtype=float)
    branch_x_ohm = np.array([0.00074, 0.00047, 0.0002511, 0.0001864, 0.0001941, 0.000707, 0.0006188, 0.0002351], dtype=float)

    bids_cost_kw = np.array([11.0, 0.0, 18.0, 0.0, 15.0, 20.0, 0.0, 14.0, 17.0], dtype=float)

    case = {
        "n_bus": 9,
        "n_branch": 8,
        "base_kva": base_kva,
        "base_v": base_v,
        "loads_p_kw": loads_p_kw,
        "loads_q_kvar": loads_q_kvar,
        "branch_r_ohm": branch_r_ohm,
        "branch_x_ohm": branch_x_ohm,
        "bids_cost_kw": bids_cost_kw,
        "pg_buses": [1, 3, 5, 6, 8],
        "qg_buses": [1, 9],
        "decision_order": [
            ("Pg", 1),
            ("Pg", 3),
            ("Pg", 5),
            ("Pg", 6),
            ("Pg", 8),
            ("Qg", 1),
            ("Qg", 9),
        ],
        "bounds": {
            "pg_min_kw": 0.0,
            "pg_max_kw": 30.0,
            "qg_min_kvar": 0.0,
            "qg_max_kvar": 30.0,
            "p_br_min_kw": -1.1,
            "p_br_max_kw": 1.1,
            "q_br_min_kvar": -1.1,
            "q_br_max_kvar": 1.1,
            "u_min_v": 361.0,
            "u_max_v": 380.0,
        },
    }
    return case


def to_pu(case: Dict) -> Dict:
    case_pu = copy.deepcopy(case)
    base_kva = case_pu["base_kva"]
    base_v = case_pu["base_v"]
    base_va = base_kva * 1000.0
    base_z = base_v**2 / base_va

    case_pu["base_z_ohm"] = base_z
    case_pu["loads_p"] = case_pu.pop("loads_p_kw") / base_kva
    case_pu["loads_q"] = case_pu.pop("loads_q_kvar") / base_kva
    case_pu["branch_r"] = case_pu.pop("branch_r_ohm") / base_z
    case_pu["branch_x"] = case_pu.pop("branch_x_ohm") / base_z
    case_pu["bids_cost"] = case_pu.pop("bids_cost_kw")

    bounds = case_pu["bounds"]
    case_pu["bounds"] = {
        "pg_min": bounds["pg_min_kw"] / base_kva,
        "pg_max": bounds["pg_max_kw"] / base_kva,
        "qg_min": bounds["qg_min_kvar"] / base_kva,
        "qg_max": bounds["qg_max_kvar"] / base_kva,
        "p_br_min": bounds["p_br_min_kw"] / base_kva,
        "p_br_max": bounds["p_br_max_kw"] / base_kva,
        "q_br_min": bounds["q_br_min_kvar"] / base_kva,
        "q_br_max": bounds["q_br_max_kvar"] / base_kva,
        "u_min": bounds["u_min_v"] / base_v,
        "u_max": bounds["u_max_v"] / base_v,
    }
    return case_pu


def decision_to_arrays(decision: np.ndarray, case: Dict) -> Tuple[np.ndarray, np.ndarray]:
    decision = np.asarray(decision, dtype=float)
    order = case["decision_order"]
    if decision.shape[0] != len(order):
        raise ValueError(f"Expected decision length {len(order)}, got {decision.shape[0]}")

    pg = np.zeros(case["n_bus"], dtype=float)
    qg = np.zeros(case["n_bus"], dtype=float)
    for idx, (kind, bus) in enumerate(order):
        bus_idx = bus - 1
        if kind == "Pg":
            pg[bus_idx] = decision[idx]
        elif kind == "Qg":
            qg[bus_idx] = decision[idx]
        else:
            raise ValueError(f"Unknown decision type: {kind}")
    return pg, qg


def decision_bounds(case: Dict) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    bounds = case["bounds"]
    labels: List[str] = []
    mins: List[float] = []
    maxs: List[float] = []
    for kind, bus in case["decision_order"]:
        if kind == "Pg":
            mins.append(bounds["pg_min"])
            maxs.append(bounds["pg_max"])
        elif kind == "Qg":
            mins.append(bounds["qg_min"])
            maxs.append(bounds["qg_max"])
        labels.append(f"{kind}{bus}")
    return np.array(mins, dtype=float), np.array(maxs, dtype=float), labels
