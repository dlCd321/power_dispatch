from __future__ import annotations

from typing import Callable, Tuple

import numpy as np


def pso_optimize(
    objective: Callable[[np.ndarray], float],
    bounds: Tuple[np.ndarray, np.ndarray],
    n_particles: int = 30,
    n_iters: int = 100,
    seed: int = 7,
    w: float = 0.7,
    c1: float = 1.6,
    c2: float = 1.6,
    v_max: float | None = None,
) -> Tuple[np.ndarray, float, np.ndarray]:
    rng = np.random.default_rng(seed)
    lower, upper = bounds
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    dim = lower.size
    span = upper - lower

    pos = lower + rng.random((n_particles, dim)) * span
    vel = (rng.random((n_particles, dim)) - 0.5) * span

    pbest = pos.copy()
    pbest_val = np.array([objective(x) for x in pbest], dtype=float)
    gbest_idx = int(np.argmin(pbest_val))
    gbest = pbest[gbest_idx].copy()
    gbest_val = float(pbest_val[gbest_idx])

    history = np.zeros(n_iters, dtype=float)
    for it in range(n_iters):
        r1 = rng.random((n_particles, dim))
        r2 = rng.random((n_particles, dim))
        vel = w * vel + c1 * r1 * (pbest - pos) + c2 * r2 * (gbest - pos)
        if v_max is not None:
            vel = np.clip(vel, -v_max, v_max)
        pos = pos + vel
        pos = np.clip(pos, lower, upper)

        vals = np.array([objective(x) for x in pos], dtype=float)
        improved = vals < pbest_val
        pbest[improved] = pos[improved]
        pbest_val[improved] = vals[improved]

        gbest_idx = int(np.argmin(pbest_val))
        if pbest_val[gbest_idx] < gbest_val:
            gbest_val = float(pbest_val[gbest_idx])
            gbest = pbest[gbest_idx].copy()

        history[it] = gbest_val

    return gbest, gbest_val, history
