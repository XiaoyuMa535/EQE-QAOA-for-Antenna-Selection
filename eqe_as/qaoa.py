"""State-vector simulators for the three variants.

  FullQAOA   : N qubits, XY mixer, Dicke initial state (reference).
  EQEQAOA    : m qubits, H~_C = V^dag H_C V, mixer V^dag U_M V, initial state
               V^dag |D_L^N> = uniform over the M valid codes. Exact.
  EQEQAOA_RX : m qubits, same cost on valid codes, mixer prod_j RX(2 beta),
               initial state H^{(x)m}|0>. Not equivalent. Invalid codes
               (r >= M): 'remap' decodes r -> r mod M (default),
               'penalty' gives them a low cost.

XY mixer modes (FullQAOA and EQEQAOA):
  'exact'   : exp(-i beta H_M), H_M = sum_e (XX+YY)/2.
  'trotter' : prod over brickwork layers prod_e exp(-i beta (XX+YY)_e/2),
              i.e. exactly what the circuit implements. Every factor commutes
              with Q, so FullQAOA and EQEQAOA stay exactly equivalent.

Each layer applies exp(+i gamma s) with s = f/scale (H_C = -s), then the
mixer factors. All simulators share one adjoint-gradient routine.
"""
import numpy as np
import scipy.sparse.linalg as spla

from .mixer import full_xy_mixer, dicke_state_full, brickwork_layers
from .subspace import feasible_states, reduced_xy_mixer, n_reduced_qubits


# ------------------------------------------------------------ mixer factors
class _PairLayer:
    """prod_e exp(-i beta (|a><b| + |b><a|)) over commuting edges e."""

    def __init__(self, pairs):
        self.pairs = pairs                      # list of (a, b) index arrays

    def apply(self, psi, beta):
        c, s = np.cos(beta), -1j * np.sin(beta)
        out = psi.copy()
        for a, b in self.pairs:
            pa, pb = out[a].copy(), out[b].copy()
            out[a] = c * pa + s * pb
            out[b] = c * pb + s * pa
        return out

    def gen(self, psi):
        out = np.zeros_like(psi)
        for a, b in self.pairs:
            out[a] += psi[b]
            out[b] += psi[a]
        return out


class _SparseExp:
    def __init__(self, H):
        self.H = H.tocsr()

    def apply(self, psi, beta):
        return spla.expm_multiply(-1j * beta * self.H, psi)

    def gen(self, psi):
        return self.H @ psi


class _Eigh:
    def __init__(self, H_dense):
        self.H = H_dense
        self.w, self.U = np.linalg.eigh(H_dense)

    def apply(self, psi, beta):
        return self.U @ (np.exp(-1j * beta * self.w) * (self.U.conj().T @ psi))

    def gen(self, psi):
        return self.H @ psi


class _RX:
    """exp(-i beta sum_j X_j) on m qubits."""

    def __init__(self, m):
        idx = np.arange(1 << m)
        self.flips = [idx ^ (1 << j) for j in range(m)]

    def apply(self, psi, beta):
        c, s = np.cos(beta), -1j * np.sin(beta)
        for f in self.flips:
            psi = c * psi + s * psi[f]
        return psi

    def gen(self, psi):
        return sum(psi[f] for f in self.flips)


def _edge_pairs_full(N, e):
    i, j = e
    z = np.arange(1 << N, dtype=np.int64)
    a = z[(((z >> i) & 1) == 1) & (((z >> j) & 1) == 0)]
    return a, a ^ ((1 << i) | (1 << j))


def _edge_pairs_reduced(z_feas, e):
    i, j = e
    lookup = {int(z): r for r, z in enumerate(z_feas)}
    a, b = [], []
    for r, z in enumerate(z_feas):
        z = int(z)
        if ((z >> i) & 1) and not ((z >> j) & 1):
            a.append(r)
            b.append(lookup[z ^ ((1 << i) | (1 << j))])
    return np.array(a, dtype=np.int64), np.array(b, dtype=np.int64)


# ------------------------------------------------------------- simulators
class _Base:
    """Needs: self.score (phase vector), self.psi0, self.factors,
    self.f_basis (cost used by metrics), self.decode."""

    @staticmethod
    def _split(params):
        params = np.asarray(params, float)
        P = len(params) // 2
        return params[:P], params[P:]

    def state(self, params):
        g, b = self._split(params)
        psi = self.psi0.astype(complex)
        for gp, bp in zip(g, b):
            psi = psi * np.exp(1j * gp * self.score)
            for F in self.factors:
                psi = F.apply(psi, bp)
        return psi

    def probs(self, params):
        return np.abs(self.state(params)) ** 2

    def expectation(self, params):
        """<s> = <f>/scale, the quantity the optimiser maximises."""
        return float(self.probs(params) @ self.score)

    def value_and_grad(self, params):
        g, b = self._split(params)
        P = len(g)
        psi = self.psi0.astype(complex)
        costed = []
        for gp, bp in zip(g, b):
            phase = np.exp(1j * gp * self.score)
            psi = phase * psi
            costed.append(psi)
            for F in self.factors:
                psi = F.apply(psi, bp)
        lam = self.score * psi
        val = float(np.vdot(psi, lam).real)
        grad = np.zeros(2 * P)
        m = psi
        for k in reversed(range(P)):
            for F in reversed(self.factors):
                grad[P + k] += 2 * np.vdot(lam, F.gen(m)).imag
                lam = F.apply(lam, -b[k])
                m = F.apply(m, -b[k])
            grad[k] = -2 * np.vdot(lam, self.score * costed[k]).imag
            lam = np.exp(-1j * g[k] * self.score) * lam
            m = np.exp(-1j * g[k] * self.score) * m
        return val, grad


class FullQAOA(_Base):
    def __init__(self, N, L, edges, f_full, scale, mixer_mode="trotter"):
        self.N, self.L = N, L
        self.f_basis = np.asarray(f_full, float)
        self.score = self.f_basis / scale
        self.psi0 = dicke_state_full(N, L)
        self.z_feas = feasible_states(N, L)
        dec = -np.ones(1 << N, dtype=np.int64)
        dec[self.z_feas] = np.arange(len(self.z_feas))
        self.decode = dec
        if mixer_mode == "exact":
            self.factors = [_SparseExp(full_xy_mixer(N, edges))]
        else:
            self.factors = [_PairLayer([_edge_pairs_full(N, e) for e in lay])
                            for lay in brickwork_layers(edges)]


class EQEQAOA(_Base):
    def __init__(self, N, L, edges, f_feas, scale, mixer_mode="trotter"):
        self.N, self.L = N, L
        self.z_feas = feasible_states(N, L)
        self.M = len(self.z_feas)
        self.m = n_reduced_qubits(N, L)
        dim = 1 << self.m
        f = np.zeros(dim)
        f[: self.M] = f_feas
        self.f_basis = f
        self.score = f / scale
        self.psi0 = np.zeros(dim, complex)
        self.psi0[: self.M] = 1 / np.sqrt(self.M)
        self.decode = np.where(np.arange(dim) < self.M, np.arange(dim), -1)
        self.mixer_mode = mixer_mode
        if mixer_mode == "exact":
            self.factors = [_Eigh(reduced_xy_mixer(self.z_feas, edges, pad_to=dim).toarray())]
        else:
            self.factors = [_PairLayer([_edge_pairs_reduced(self.z_feas, e) for e in lay])
                            for lay in brickwork_layers(edges)]

    def mixer_unitary(self, beta):
        """Dense 2^m x 2^m mixer unitary (identity on invalid codes), for circuits."""
        dim = 1 << self.m
        U = np.eye(dim, dtype=complex)
        for F in self.factors:
            U = np.stack([F.apply(U[:, c], beta) for c in range(dim)], axis=1)
        return U

    def embed(self, psi_red):
        out = np.zeros(1 << self.N, complex)
        out[self.z_feas] = psi_red[: self.M]
        return out


class EQEQAOA_RX(_Base):
    def __init__(self, N, L, f_feas, scale, invalid="remap", penalty=1.0):
        self.N, self.L = N, L
        self.z_feas = feasible_states(N, L)
        self.M = len(self.z_feas)
        self.m = n_reduced_qubits(N, L)
        self.invalid = invalid
        dim = 1 << self.m
        codes = np.arange(dim)
        f_feas = np.asarray(f_feas, float)
        if invalid == "remap":
            self.decode = codes % self.M
            f = f_feas[self.decode]
        elif invalid == "penalty":
            self.decode = np.where(codes < self.M, codes, -1)
            lo, hi = f_feas.min(), f_feas.max()
            f = np.full(dim, lo - penalty * (hi - lo + 1e-12))
            f[: self.M] = f_feas
        else:
            raise ValueError(invalid)
        self.f_encoded = f                                  # cost in the circuit
        self.f_basis = np.where(self.decode >= 0, f, 0.0)   # invalid -> 0 in metrics
        self.score = f / scale
        self.psi0 = np.full(dim, 1 / np.sqrt(dim), complex)
        self.factors = [_RX(self.m)]


# ------------------------------------------------------------- optimiser
def cost_scale(f_sample):
    """(mean, std) of a sample of feasible costs; std normalises the phases."""
    f_sample = np.asarray(f_sample, float)
    return float(f_sample.mean()), float(f_sample.std() + 1e-12)


def optimize(sim, P, rng, restarts=4, maxiter=300, init=None):
    """Maximise <s> with L-BFGS-B and adjoint gradients.

    Starts: `init` (if given), a fixed small-angle start, then random starts.
    Returns (best params, best <s>).
    """
    from scipy.optimize import minimize
    guesses = []
    if init is not None:
        guesses.append(np.asarray(init, float))
    guesses.append(np.r_[np.full(P, 0.3), np.full(P, 0.3)])
    while len(guesses) < restarts:
        guesses.append(np.r_[rng.uniform(-np.pi, np.pi, P), rng.uniform(-np.pi / 2, np.pi / 2, P)])

    def fun(t):
        v, g = sim.value_and_grad(t)
        return -v, -g

    best = (None, -np.inf)
    for x0 in guesses[:max(restarts, 1)]:
        res = minimize(fun, x0, jac=True, method="L-BFGS-B",
                       options={"maxiter": maxiter, "ftol": 1e-12, "gtol": 1e-8})
        if np.isfinite(res.fun) and -res.fun > best[1]:
            best = (res.x, -res.fun)
    return best


def _interp(params, P):
    """Depth continuation p -> p+1 by linear interpolation on a uniform grid."""
    g, b = np.asarray(params[:P]), np.asarray(params[P:])
    old = (np.arange(P) + 0.5) / P
    new = (np.arange(P + 1) + 0.5) / (P + 1)
    return np.r_[np.interp(new, old, g), np.interp(new, old, b)]


def optimize_layerwise(sim, P_max, rng, restarts=4, maxiter=300):
    """Optimise p = 1..P_max with depth continuation. Returns {p: (params, value)}."""
    out = {1: optimize(sim, 1, rng, restarts, maxiter)}
    for P in range(2, P_max + 1):
        out[P] = optimize(sim, P, rng, restarts, maxiter, init=_interp(out[P - 1][0], P - 1))
    return out
