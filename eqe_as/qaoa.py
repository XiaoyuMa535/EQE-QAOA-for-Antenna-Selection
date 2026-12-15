"""State-vector simulators for the three variants.

  FullQAOA   : N qubits, XY mixer, Dicke initial state (reference).
  EQEQAOA    : m qubits, H~_C = V^dag H_C V, H~_M = V^dag H_M V, initial
               state V^dag |D_L^N> = uniform over the M valid codes. Exact.
  EQEQAOA_RX : m qubits, same H~_C on valid codes, mixer sum_j X_j,
               initial state |+>^m. Not equivalent; invalid codes handled by
               `invalid` = 'penalty' (low cost) or 'remap' (code r -> r mod M).

All simulators expose probs(params) -> distribution over their own basis and
decode() -> feasible-state index (or -1 for invalid) of each basis state, so
metrics are computed identically.
H_C = -f / scale, so phases are exp(+i gamma f / scale).
"""
import numpy as np
import scipy.sparse.linalg as spla

from .channel import int_to_bits
from .mixer import full_xy_mixer, dicke_state_full
from .subspace import feasible_states, reduced_xy_mixer, n_reduced_qubits


class _Base:
    def expectation(self, params):
        p = self.probs(params)
        return float(p @ self.f_basis)

    def _layers(self, params):
        params = np.asarray(params)
        P = len(params) // 2
        return params[:P], params[P:]


class FullQAOA(_Base):
    def __init__(self, N, L, edges, f_full, scale):
        self.N, self.L = N, L
        self.HM = full_xy_mixer(N, edges).tocsr()
        self.f_basis = f_full
        self.phase = f_full / scale
        self.psi0 = dicke_state_full(N, L)
        self.z_feas = feasible_states(N, L)
        dec = -np.ones(1 << N, dtype=np.int64)
        dec[self.z_feas] = np.arange(len(self.z_feas))
        self.decode = dec

    def state(self, params):
        g, b = self._layers(params)
        psi = self.psi0.copy()
        for gp, bp in zip(g, b):
            psi = psi * np.exp(1j * gp * self.phase)
            psi = spla.expm_multiply(-1j * bp * self.HM, psi)
        return psi

    def probs(self, params):
        return np.abs(self.state(params)) ** 2


class EQEQAOA(_Base):
    def __init__(self, N, L, edges, f_feas, scale, mixer_method="eigh"):
        self.N, self.L = N, L
        self.z_feas = feasible_states(N, L)
        self.M = len(self.z_feas)
        self.m = n_reduced_qubits(N, L)
        dim = 1 << self.m
        self.HM = reduced_xy_mixer(self.z_feas, edges, pad_to=dim)
        f = np.zeros(dim)
        f[: self.M] = f_feas
        self.f_basis = f
        self.phase = f / scale
        self.psi0 = np.zeros(dim, complex)
        self.psi0[: self.M] = 1 / np.sqrt(self.M)
        self.decode = np.where(np.arange(dim) < self.M, np.arange(dim), -1)
        self.mixer_method = mixer_method
        if mixer_method == "eigh":
            self.w, self.U = np.linalg.eigh(self.HM.toarray())

    def _mix(self, psi, b):
        if self.mixer_method == "eigh":
            return self.U @ (np.exp(-1j * b * self.w) * (self.U.conj().T @ psi))
        return spla.expm_multiply(-1j * b * self.HM, psi)

    def state(self, params):
        g, b = self._layers(params)
        psi = self.psi0.copy()
        for gp, bp in zip(g, b):
            psi = psi * np.exp(1j * gp * self.phase)
            psi = self._mix(psi, bp)
        return psi

    def probs(self, params):
        return np.abs(self.state(params)) ** 2

    def embed(self, psi_red):
        """V |psi~> in the full 2^N space (for equivalence checks)."""
        out = np.zeros(1 << self.N, complex)
        out[self.z_feas] = psi_red[: self.M]
        return out


class EQEQAOA_RX(_Base):
    def __init__(self, N, L, f_feas, scale, invalid="penalty", penalty=1.0):
        self.N, self.L = N, L
        self.z_feas = feasible_states(N, L)
        self.M = len(self.z_feas)
        self.m = n_reduced_qubits(N, L)
        dim = 1 << self.m
        codes = np.arange(dim)
        if invalid == "remap":
            self.decode = codes % self.M
            f = np.asarray(f_feas)[self.decode]
        elif invalid == "penalty":
            self.decode = np.where(codes < self.M, codes, -1)
            lo, hi = np.min(f_feas), np.max(f_feas)
            f = np.full(dim, lo - penalty * (hi - lo + 1e-12))
            f[: self.M] = f_feas
        else:
            raise ValueError(invalid)
        self.f_basis = np.where(self.decode >= 0, f, 0.0)  # invalid -> 0 in metrics
        self.phase = f / scale
        self.psi0 = np.full(dim, 1 / np.sqrt(dim), complex)

    def _rx_all(self, psi, b):
        c, s = np.cos(b), -1j * np.sin(b)
        T = psi.reshape([2] * self.m)
        for ax in range(self.m):
            T0, T1 = np.take(T, 0, ax), np.take(T, 1, ax)
            T = np.stack([c * T0 + s * T1, s * T0 + c * T1], axis=ax)
        return T.reshape(-1)

    def state(self, params):
        g, b = self._layers(params)
        psi = self.psi0.copy()
        for gp, bp in zip(g, b):
            psi = psi * np.exp(1j * gp * self.phase)
            psi = self._rx_all(psi, bp)
        return psi

    def probs(self, params):
        return np.abs(self.state(params)) ** 2

    def expectation(self, params):
        # optimise the cost actually encoded (includes penalty on invalid codes)
        return float(self.probs(params) @ (self.phase))


def cost_scale(f_sample):
    """Phase normalisation from a sample of feasible costs (no exhaustive search).

    Returns (shift, scale) so that (f - shift)/scale has zero mean, unit std.
    """
    f_sample = np.asarray(f_sample, float)
    return float(f_sample.mean()), float(f_sample.std() + 1e-12)


def _interp(params, P):
    """INTERP initialisation (Zhou et al., PRX 2020): p -> p+1 layers."""
    g, b = params[:P], params[P:]
    def up(v):
        out = np.zeros(P + 1)
        for i in range(P + 1):
            left = v[i - 1] if i - 1 >= 0 else 0.0
            right = v[i] if i < P else 0.0
            out[i] = (i / P) * left + ((P - i) / P) * right
        return out
    return np.concatenate([up(g), up(b)])


def optimize_layerwise(sim, P_max, rng, restarts=5, maxiter=400):
    """Optimise p = 1..P_max, warm-starting each depth from the previous one.

    Returns {p: (params, value)}.
    """
    out = {}
    th, val = optimize(sim, 1, rng, restarts=restarts, maxiter=maxiter)
    out[1] = (th, val)
    for P in range(2, P_max + 1):
        th, val = optimize(sim, P, rng, restarts=restarts, maxiter=maxiter,
                           init=_interp(out[P - 1][0], P - 1))
        out[P] = (th, val)
    return out


def optimize(sim, P, rng, restarts=5, maxiter=400, init=None):
    """Maximise <f> with COBYLA from random starts; returns (best params, value)."""
    from scipy.optimize import minimize
    best = (None, -np.inf)
    for r in range(restarts):
        x0 = init if (init is not None and r == 0) else np.concatenate(
            [rng.uniform(0, np.pi, P), rng.uniform(0, np.pi / 2, P)])
        res = minimize(lambda t: -sim.expectation(t), x0, method="COBYLA",
                       options={"maxiter": maxiter, "rhobeg": 0.3})
        if -res.fun > best[1]:
            best = (res.x, -res.fun)
    return best
