"""Evaluation metrics, always computed with the exact capacity C(x)."""
import numpy as np


def evaluate(probs, decode, cap_feas, c_opt):
    """probs over the simulator basis; decode[b] = feasible index or -1.

    Returns feasible probability, expected capacity over all shots (invalid
    outcomes count as 0), post-selected expected capacity, approximation
    ratio, and probability of an optimal subset.
    """
    valid = decode >= 0
    p_feas = float(probs[valid].sum())
    caps = np.where(valid, cap_feas[np.where(valid, decode, 0)], 0.0)
    e_all = float(probs @ caps)
    opt = valid & (np.abs(caps - c_opt) < 1e-9)
    return {
        "p_feasible": p_feas,
        "E_cap": e_all,
        "E_cap_post": e_all / p_feas if p_feas > 0 else float("nan"),
        "approx_ratio": e_all / c_opt,
        "p_optimal": float(probs[opt].sum()),
    }


def feasible_distribution(probs, decode, M):
    out = np.zeros(M)
    v = decode >= 0
    np.add.at(out, decode[v], probs[v])
    return out


def tvd(p, q):
    return 0.5 * float(np.abs(p - q).sum())
