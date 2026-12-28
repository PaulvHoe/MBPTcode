"""The finite-basis Matsubara backend of the Hedin cycles.

Everything lives in the orbitals of the start line (its levels e on the diagonal), spin orbitals or, for a
closed shell, spatial orbitals with a factor ctx.spin = 2 on every closed fermion loop (systems.py), on the
Matsubara axis at the inverse temperature beta (grids.py). The operations of algebra.py take their
imaginary-time forms here, each with its own signs, and the cycle loop holds none:

    G^-1(i nu) = i nu + mu - h - Sigma(i nu)
    P(1,2) = G(1,3) G(4,1) Gamma(3,4;2)               P is negative at Omega = 0
    W = v + v P W
    Sigma_xc(1,2) = -G(1,3) W(4,1) Gamma(3,2;4)       or W(1,4), the option w_order (algebra.py)
    Gamma = 1 + K G G Gamma         L = G G + G G K L         Sigma = Sigma_HF - v G K L (I/L)

with K = delta Sigma / delta G. The Coulomb interaction is factorized, v = sum_P B^P B^P, so a boson is
a matrix over the factors: P_PQ(Omega) = (1/beta) sum_nu Tr[B^P G(nu + Omega) Gamma^Q(nu; Omega) G(nu)],
M = (1 - P)^-1 and W = sum_PQ B^P M_PQ B^Q. A three-point object X^Q(nu; Omega) (a vertex, the
response of a self-energy, a kernel applied to L) has its pair end at nu + Omega (out) and nu (in), and
its density end contracted with B^Q: it is the response to the source B^Q at the frequency Omega. It is
stored as the bare vertex B^Q (vertices only), a part independent of nu on every transfer of the boson
grid, and a part on the vertex box. The self-energy of a three-point object is

    Sigma(nu) = -(1/beta) sum_Omega sum_PQ M_QP(Omega) [B^P G(nu + Omega) Gamma^Q(nu; Omega)]

for W(4,1), with M_PQ(-Omega) in place of M_QP(Omega) for W(1,4), and with M = 1 for the bare
interaction of the I/L closure. Sums over all fermionic frequencies subtract the
model line (the static part of a line's inverse), whose sums are exact: densities, and the pair sums
(1/beta) sum_nu G(nu + Omega) X G(nu) of static X.

A static kernel (Hartree and exchange, the start's) makes the BSE a pair-space solve at every bosonic
frequency. A kernel at fixed form depends on frequency: it acts on a direction as the tangent of its level
functional at a leaf copy of the line (Kernel.apply), and its BSE is solved by GMRES.

A run of up to two cycles sums its boson sums over every integer transfer where it can (the closed boson sums, cost
lever 2, MatsubaraBackend.closed_sums and dlr.py): the final self-energy sums' tail beyond the boson grid, and the
self-energy tangent's S1 tail and step B's S2 and S3 on the start line, all three or none. A start past an instability
has response poles off the real axis, which step B holds as columns of their own (start_off_axis_poles). The named
flags:
- 'hedin_closed_sums_grid': the grid cannot take them (step B's grid check, or too few transfers beyond the vertex box
  for the DLR tail), and the backend sums over the boson grid with today's tails throughout.
- 'hedin_dlr_tail_fit': a final sum's held-out residual (dlr.TailResidual) above HEDIN_DLR_TAIL_FIT_TOL, a summand
  that is not a pole sum in the window beyond the vertex box (a fermion grid that ends below the boson grid, for one).
- 'hedin_closed_sums_mixed': a self-energy tangent on a line that the closed sums do not cover, in a run whose final
  sums take them (tangents.Tangents._sigma_terms).

On a system with irreps (System.irreps, cost lever 4, 2026-12-18) the start's orbitals carry one irrep each
(starts.eigh_by_irrep), the factors in the start's orbitals sit on one pair irrep each, and the factor cut keeps them
so (leading_factors with their irreps). The static kernel is then exactly block diagonal over the pair irreps of the
start's orbitals (Context.pair_blocks), every element between two blocks a sum of products that each hold an exact
zero, and the vertex solve runs block by block (tangents.PAIR_BLOCKS).

One run can be split over MPI ranks, one a node, inside mpi_grid.distributed(comm) (docs/parallel.md, 2026-12-22). Every
rank runs the whole cycle loop on rank 0's settings, system and start line (MatsubaraBackend.__init__), and the ranks
share the two parts that carry the cost: the tangent engine's transfers (tangents.Tangents._sigma_terms) and the start's
static vertex in a run with targets (_pair_vertex), each rank over its own forked workers. The sums are the same for any
number of ranks and workers, bitwise at one BLAS thread on one type of CPU, and each cycle's self-energy ends as rank 0's
on every rank (agreed). A run with targets also holds its large objects once and small: the start's vertex as its pair
density on the pairs that carry weight (PairVertex, with Numerics.hedin.weighted_pairs), the vertex-box part of cycle
2's X already met by the self-energy's line (BoxSum), and the final sums on the diagonal start line without a four-index
map (_diagonal_sigma).
"""
import collections
import contextlib
import itertools
import os
import warnings

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres
from scipy.special import expit, psi

from src.Base.numerical_flags import collecting, flag, gathered
from src.Base.numerics.constants import (HEDIN_BSE_RESTART, HEDIN_CONFLUENT, HEDIN_CONFLUENT_PAIR,
                                         HEDIN_DIAGNOSTICS_MAX_N, HEDIN_DLR_TAIL_FIT_TOL, HEDIN_MAX_MEMORY_MB,
                                         HEDIN_MEMORY_ARRAYS, HEDIN_OFF_AXIS_POLE, HEDIN_PAIR_WEIGHT_CUT,
                                         HEDIN_RANKS_TOL, HEDIN_SPIN_SYMMETRY_TOL, HEDIN_TARGET_VERTEX_COPIES,
                                         HEDIN_THERMAL_FACTOR, HEDIN_THERMAL_TOL)
from src.Base.numerics.numerics import Numerics
from src.Base.utils.parallel.mpi_grid import (agreement, allgather_ranges, broadcast, contiguous_block, current_comm,
                                               distributed, lockstep, n_ranks)
from src.Base.utils.parallel.threads import resolve_workers
from src.SingleReference.HedinCycles.matsubara import dlr
from src.SingleReference.HedinCycles.matsubara.grids import Grids
from src.SingleReference.HedinCycles.matsubara.starts import start_line
from src.SingleReference.HedinCycles.matsubara.systems import (SPIN_IRREP_BIT, Reference, System, factor_irreps,
                                                                 pair_irreps)


def trigamma(z):
    """psi_1(z) = sum_k 1/(z + k)^2 for complex z off the poles: the recurrence up to Re z >= 20, then the
    asymptotic series 1/z + 1/(2 z^2) + sum_k B_2k / z^(2k+1), whose terms beyond z^-11 are below 1e-16."""
    z = np.asarray(z, dtype=complex)
    out = np.zeros_like(z)
    shift = np.maximum(0, np.ceil(20 - z.real)).astype(int)
    for k in range(int(shift.max()) if shift.size else 0):
        mask = shift > k
        out[mask] += 1.0 / (z[mask] + k) ** 2
    w = z + shift
    inv = 1.0 / w
    inv2 = inv * inv
    series = inv + 0.5 * inv2 + inv * inv2 * (1 / 6 + inv2 * (-1 / 30 + inv2 * (1 / 42 + inv2 * (-1 / 30 + inv2 * 5 / 66))))
    return out + series


def real_product(A, Z):
    """A @ Z for a real matrix A and a complex one Z, as one real matrix product over Z's interleaved real and imaginary
    parts: half the work of the complex product (numpy promotes A), and through BLAS, which numpy does not call for a
    product with Z.real or Z.imag (strided views)."""
    Z = np.ascontiguousarray(Z)
    return (A @ Z.view(np.float64).reshape(len(Z), -1)).view(complex)


def sandwich(L, R):
    """X[p, r, s, q] = sum_Q L[Q, p, r] R[Q, s, q] for L (Q, N, N) and R (Q, N, n_q): sum_Q L^Q (.) R^Q as a
    four-index map (apply_sandwich), one matrix product over Q. R holds every column (n_q = N) or the target columns of
    a run with targets alone (ThreePoint.cols), and the map's last index then runs over them."""
    Q = L.shape[0]
    return (L.reshape(Q, -1).T @ R.reshape(Q, -1)).reshape(L.shape[1:] + R.shape[1:])


def apply_sandwich(X, T):
    """sum_Q L^Q T R^Q = sum_rs X[p, r, s, q] T[..., r, s] for X = sandwich(L, R) and T (..., N, N), one matrix
    product over the pair (r, s): N^3 n_q per T in place of N^2 n_q per T and Q (n_q the columns of X's last index)."""
    Np, Nr, Ns, Nq = X.shape
    lead = T.shape[:-2]
    return (T.reshape(-1, Nr * Ns) @ X.transpose(1, 2, 0, 3).reshape(Nr * Ns, Np * Nq)).reshape(lead + (Np, Nq))


def leading_factors(B, cut, irreps=None):
    """The Coulomb factors B (N_aux, N, N) cut at `cut` (None keeps them as they are): rotated to the eigenvectors
    of their Gram matrix tr(B^P B^Q), whose eigenvalues are the nonzero eigenvalues of the (pq),(rs) matrix of the
    integrals they make, and kept where the eigenvalue is above cut times the largest. The kept factors make the
    best approximation of that rank to the integrals. Factors that all pass are returned unchanged.

    irreps, the factors' pair irreps (systems.factor_irreps) or None: the Gram matrix is then block diagonal over them
    (factors on different pair irreps have no pair in common, so their products are exact zeros), and each block is
    diagonalized on its own, with the same cut against the largest eigenvalue of all, so that every kept factor stays
    on one pair irrep. One eigh would mix the factors inside degenerate sets that span several pair irreps. The kept
    factors come in descending order of their eigenvalues, as without irreps."""
    if cut is None:
        return B
    naux = B.shape[0]
    flat = B.reshape(naux, -1)
    gram = flat @ flat.conj().T
    if irreps is None:
        w, U = np.linalg.eigh(gram)
        keep = w > cut * w.max()
        if keep.all():
            return B
        return (U[:, keep][:, ::-1].T @ flat).reshape((-1,) + B.shape[1:])
    irreps = np.asarray(irreps)
    blocks = []
    for g in np.unique(irreps):
        idx = np.flatnonzero(irreps == g)
        w, U = np.linalg.eigh(gram[np.ix_(idx, idx)])
        blocks.append((idx, w, U))
    w_max = max(float(w.max()) for _, w, _ in blocks)
    if all(np.all(w > cut * w_max) for _, w, _ in blocks):
        return B
    kept = [(w[w > cut * w_max], U[:, w > cut * w_max].T @ flat[idx]) for idx, w, U in blocks]
    w_kept = np.concatenate([w for w, _ in kept])
    rows = np.concatenate([r for _, r in kept])
    return rows[np.argsort(-w_kept, kind='stable')].reshape((-1,) + B.shape[1:])


class HedinBSEWarning(UserWarning):
    """The BSE of a kernel at fixed form stopped above its tolerance."""


class HedinThermalWarning(UserWarning):
    """A cycle's line has a level close enough to the chemical potential to be occupied at the run's beta."""


class HedinClosedSumsWarning(UserWarning):
    """The closed boson sums (cost lever 2) are off for a backend, or one of their checks failed in a run."""


#: the readings of Sigma_xc = -G W Gamma: '4,1' meets W at the vertex's density end first, '1,4' at the
#: external point first (the printed form)
W_ORDERS = ('4,1', '1,4')

_ids = itertools.count()


#: the fixed ranges in which a final sum adds its transfers (MatsubaraBackend._sum_transfers), each a task of the
#: workers: more of them than workers in use hold more partial sums, 2 n_fermion N^2 complex numbers each
FINAL_SUM_CHUNKS = 16

#: the arrays of N_aux 2 n_vertex N n_t complex numbers that a transfer of a run with targets holds for its part of the
#: self-energy tangent on the vertex box: its sums, its tails and a product being added to them (the line meets the part
#: in blocks of the box's frequencies, Tangents._sigma_terms)
TARGET_BOX_ARRAYS = 3

#: the arrays of N_aux 2 n_vertex N^2 complex numbers that a transfer of a run with targets holds for the tails of its
#: sums over the boson grid, where no closed boson sums replace them: the perturbed line's tail on the box's frequencies,
#: and the static vertex times the line's tail at both ends of the grid with one copy in the order of the product
#: (Tangents._sigma_terms). They reach over all N^2 pairs, whatever the target columns
TARGET_TAIL_ARRAYS = 4

#: the arrays of 2 n_fermion N^2 complex numbers of cycle 1 that a run with targets keeps through cycle 2: Sigma^(1), the
#: two partial sums that its recipe holds, and the Dyson line G^(1)
TARGET_CYCLE1_ARRAYS = 4

#: the tangent arrays (N_aux^2 N n_t complex numbers per boson position) of one block that a transfer of a run with
#: targets holds: the vertex tangent made, the one kept from the block before it (PerTransfer) and the copy that the
#: sums over the vertex box reorder, and one more for the margin. H2O/6-31G's measured peak grows by 3.7 blocks per
#: block of the tile (triangle and sums included, tiles 0.05 and 0.2 GB, 2026-12-22), where a run without targets counts
#: HEDIN_MEMORY_ARRAYS
TARGET_TANGENT_ARRAYS = 4


def fermi_difference(x, beta):
    """d[a, b] = f(x_b) - f(x_a), with f(x) = 1 / (exp(beta x) + 1), to full relative precision for every pair.

    The plain difference of two Fermi functions loses its digits where both are near 1 or near each other. For two
    occupied levels split by delta, f is near 1 and the exact difference beta f (1 - f) delta falls below the rounding
    of 1 once delta is below about 1e-10 Ha at beta gap / 2 = 15, so that the pair's weight, and with it the confluent
    term at Omega = 0, was lost (measured 2026-12-07: a root moved by 3.9e-7 Ha on Ne/6-31G at beta = 11.6/Ha and by
    5.7e-6 Ha at beta = 2/Ha, one 2p level split by 1e-12 Ha). Here a near pair, |beta (x_a - x_b)| < 1, takes
    (1 - f_b) f_a expm1(beta (x_a - x_b)), with 1 - f_b and f_a each a logistic function of full relative
    precision. A pair further apart takes the difference from the side where f is small (as tangents._fdiff), so that
    it keeps its relative precision too."""
    x = np.asarray(x, dtype=float)
    f, g = expit(-beta * x), expit(beta * x)                      # f and 1 - f
    arg = beta * (x[:, None] - x[None, :])
    near = np.abs(arg) < 1.0
    occupied = (x[:, None] < 0) & (x[None, :] < 0)
    far = np.where(occupied, g[:, None] - g[None, :], f[None, :] - f[:, None])
    return np.where(near, g[None, :] * f[:, None] * np.expm1(np.where(near, arg, 0.0)), far)


def fermi_slope(x, beta):
    """df/dx = -beta f (1 - f) at the levels x, with f and 1 - f each a logistic function of full relative
    precision (the confluent limit of fermi_difference(x, beta)[a, b] / (x_b - x_a))."""
    x = np.asarray(x, dtype=float)
    return -beta * expit(-beta * x) * expit(beta * x)


def _rank0_arrays(*arrays):
    """Rank 0's arrays on every rank of the current distribution (mpi_grid.lockstep), None where rank 0 has none, for
    arrays whose shape or presence a threshold decides: written into this rank's own array where that has rank 0's
    shape, else into a new one. lockstep alone refuses ranks with arrays of different shapes. A number at a threshold
    falls on either side of it by rounding, which differs between two types of CPU: the ranks of ADA job 1007732 held
    1477 and 1476 Coulomb factors of N2/aug-cc-pVTZ (HEDIN_FACTOR_TOL, 2026-12-24)."""
    shapes = broadcast([None if a is None else (a.shape, a.dtype.str) for a in arrays], current_comm())
    return lockstep([None if s is None else a if a is not None and (a.shape, a.dtype.str) == s else np.zeros(*s)
                     for a, s in zip(arrays, shapes)])


def _rank0_system(system):
    """The system with rank 0's arrays on every rank of the current distribution, as a system of its own: the caller's
    stays as it was. The ranks may hold different numbers of Coulomb factors, and irreps or none (_rank0_arrays), but
    not systems of different numbers of orbitals, which mpi_grid.lockstep refuses on every rank."""
    ref = system.reference
    h, density, levels, rest = lockstep([
        np.array(system.h), None if ref is None else np.array(ref.density),
        None if ref is None or ref.levels is None else np.array(ref.levels), (system.nelec, system.name, system.spin)])
    B, irreps = _rank0_arrays(np.array(system.B), None if system.irreps is None else np.array(system.irreps))
    nelec, name, spin = rest
    return System(h, B, nelec, name, spin, None if ref is None else Reference(density, levels), irreps)


def _rank0_start(start):
    """Rank 0's start line on every rank, in place: its levels, orbitals and Fock matrix, the numbers they give, and the
    record of its SCF."""
    start.e, start.C, start.F = lockstep([np.array(start.e), np.array(start.C), np.array(start.F)])
    start.irreps, = _rank0_arrays(None if start.irreps is None else np.array(start.irreps))
    start.gap, start.mu, start.iterations, start.commutator, start.irreps_dropped = broadcast(
        (start.gap, start.mu, start.iterations, start.commutator, start.irreps_dropped), current_comm())


def _apart(mine, x):
    """The largest difference of two arrays relative to x's largest element, with the elements that are NaN in both left
    out (the columns that a run with targets does not make), and infinite where one of them alone is NaN or a number is
    infinite."""
    held = ~np.isnan(x)
    if not np.array_equal(held, ~np.isnan(mine)) or not (np.isfinite(x[held]).all() and np.isfinite(mine[held]).all()):
        return float('inf')
    off = float(np.abs(mine[held] - x[held]).max(initial=0.0))
    return 0.0 if off == 0 else off / max(float(np.abs(x[held]).max()), np.finfo(float).tiny)


class Context:
    """What every object of one run shares: the grids, mu, the factors in the start's orbitals, and spin, the
    factor of a closed fermion loop (1 in spin orbitals, 2 for a closed shell in spatial orbitals). B holds the
    factors of every response (the kernels, the polarizabilities and the screening, the vertex's sources and every
    tangent), B_hf those of the values of the Hartree and exchange self-energies, the same factors unless
    Numerics.hedin.factor_cut cuts B (leading_factors).

    irreps are the start's orbitals' irreps (StartLine.irreps) or None, and pair_blocks the orbital pairs (a, b) of
    each pair irrep, as index arrays into the row-major pair index a N + b in ascending order of their label, where
    there are at least two (else None): the blocks of the static kernel (tangents.PAIR_BLOCKS). In spin orbitals the
    pairs of opposite spins split by their order, (a up, b down) and (a down, b up), the latter labelled with
    2 SPIN_IRREP_BIT on top of the pair irrep: the kernel never couples them, since its Hartree part couples only
    pairs of one spin and its exchange part keeps the spins of a and c and of b and d."""

    def __init__(self, grids, mu, B, spin=1, B_hf=None, irreps=None):
        self.grids, self.mu, self.B, self.spin = grids, mu, B, spin
        self.B_hf = B if B_hf is None else B_hf
        self.N, self.naux = B.shape[1], B.shape[0]
        self._exchange_map = None
        self.irreps, self.pair_blocks = irreps, None
        if irreps is not None:
            spin = np.asarray(irreps) & SPIN_IRREP_BIT
            label = (pair_irreps(irreps) + 2 * SPIN_IRREP_BIT * (spin[:, None] > spin[None, :])).ravel()
            blocks = [np.flatnonzero(label == g) for g in np.unique(label)]
            self.pair_blocks = blocks if len(blocks) > 1 else None

    @property
    def exchange_map(self):
        """sum_P B^P (.) B^P as a four-index map (sandwich), made once: the exchange kernel of a response."""
        if self._exchange_map is None:
            self._exchange_map = sandwich(self.B, self.B)
        return self._exchange_map


# ---------------------------------------------------------------------------------- one-particle
class Line:
    """G(i nu) = [i nu + mu - h - dyn(i nu)]^-1, dyn on the fermion grid (None for a model line)."""

    def __init__(self, ctx, h, dyn=None, recipe=('line',)):
        self.ctx, self.h, self.dyn, self.recipe = ctx, np.asarray(h), dyn, recipe
        self.uid = next(_ids)
        hh = 0.5 * (self.h + self.h.conj().T)
        self.w, self.V = np.linalg.eigh(hh)
        self.G = None
        self._pair_maps = {}
        self._dyn_pairs = {}
        if dyn is not None:
            g = ctx.grids
            iv = 1j * g.nu(g.fermion_n) + ctx.mu
            A = iv[:, None, None] * np.eye(ctx.N) - self.h[None] - dyn
            self.G = np.linalg.inv(A)

    @property
    def x(self):
        """Model levels relative to mu."""
        return self.w - self.ctx.mu

    def model(self, n):
        iv = 1j * self.ctx.grids.nu(np.asarray(n))
        d = 1.0 / (iv[:, None] - self.x[None, :])
        return (self.V[None] * d[:, None, :]) @ self.V.conj().T

    def at(self, n):
        n = np.asarray(n)
        out = self.model(n)
        if self.G is not None:
            nf = self.ctx.grids.n_fermion
            inside = (n >= -nf) & (n < nf)
            out[inside] = self.G[n[inside] + nf]
        return out

    def fermi(self):
        return expit(-self.ctx.grids.beta * self.x)

    def density(self):
        """rho_rs = <c_s^dag c_r>: the model's exactly, the rest summed on the grid."""
        rho = (self.V * self.fermi()) @ self.V.conj().T
        if self.G is not None:
            g = self.ctx.grids
            rho = rho + (self.G - self.model(g.fermion_n)).sum(axis=0) / g.beta
        return 0.5 * (rho + rho.conj().T)

    def model_pair_weights(self, m):
        """F_ab(Omega_m) = (1/beta) sum_nu 1/((i nu + i Omega - x_a)(i nu - x_b)) for the model levels: the
        difference f_b - f_a (fermi_difference, full relative precision for near and occupied pairs) over
        i Omega + x_b - x_a, and its confluent limit -beta f (1 - f) (fermi_slope) where that is below
        HEDIN_CONFLUENT_PAIR."""
        g = self.ctx.grids
        x = self.x
        iw = 1j * g.omega(m)
        den = iw + x[None, :] - x[:, None]
        num = fermi_difference(x, g.beta)
        with np.errstate(divide='ignore', invalid='ignore'):
            F = num / den
        tiny = np.abs(den) < HEDIN_CONFLUENT_PAIR
        F[tiny] = np.broadcast_to(fermi_slope(x, g.beta), F.shape)[tiny]
        return F

    def pair_sum(self, X, m):
        """(1/beta) sum over all nu of G(nu + Omega_m) X G(nu) for static X (..., N, N): the model line's sum
        exactly in its eigenbasis, and the rest through the map of _dynamic_pairs."""
        F = self.model_pair_weights(m)
        V = self.V
        out = V @ ((V.conj().T @ X @ V) * F) @ V.conj().T
        if self.G is not None:
            N = self.ctx.N
            lead = np.shape(X)[:-2]
            out = out + (np.reshape(X, (-1, N * N)) @ self._dynamic_pairs(m)).reshape(lead + (N, N))
        return out

    def _dynamic_pairs(self, m):
        """K[(c, d), (a, b)] = (1/beta) sum_nu [G(nu + Omega_m)_ac G(nu)_db minus the same of the model line], over
        the frequencies where either differs from its model: the part of the pair sum the model's exact sum leaves,
        as one matrix product, kept per transfer."""
        m = int(m)
        K = self._dyn_pairs.get(m)
        if K is None:
            g, N = self.ctx.grids, self.ctx.N
            n = np.arange(-g.n_fermion - abs(m), g.n_fermion + abs(m))
            lhs = np.concatenate([self.at(n + m), -self.model(n + m)]).reshape(-1, N * N).T      # [(a, c), nu]
            rhs = np.concatenate([self.at(n), self.model(n)]).reshape(-1, N * N)                 # [nu, (d, b)]
            K = (lhs @ rhs / g.beta).reshape(N, N, N, N).transpose(1, 2, 0, 3).reshape(N * N, N * N)
            self._dyn_pairs[m] = K
        return K

    def pair_map(self, m):
        """The pair sum as a matrix: S_ab = sum_cd chi[a, b, c, d] X_cd (kept per transfer)."""
        m = int(m)
        if m not in self._pair_maps:
            N = self.ctx.N
            E = np.eye(N * N).reshape(N * N, N, N)
            S = self.pair_sum(E, m)                       # (N*N cd, N, N ab)
            self._pair_maps[m] = S.reshape(N * N, N * N).T.reshape(N, N, N, N)
        return self._pair_maps[m]

    def box_sum(self, Y, m):
        """(1/beta) sum over the vertex box of G(nu + Omega_m) Y(nu) G(nu), Y (..., 2 n_vertex, N, N)."""
        g = self.ctx.grids
        n = g.vertex_n
        return ((self.at(n + m) @ Y) @ self.at(n)).sum(axis=-3) / g.beta


class LinearizedLine:
    """The density of the linearized line G^(0) + G^(0) dSigma G^(0): the start's density plus its first-order
    response to dSigma = Sigma^(n) - Sigma^(0), summed over every fermionic frequency (the static part of dSigma
    exactly on the model line, the rest on the grid). It has no Green's function, only density(), and serves as
    the source of a Hartree term (run_cycles' hartree='linearized'). The Dyson line of a cycle keeps the
    start's chemical potential and need not hold the electron count, and this density does, up to the cut of
    the fermion grid: its frequency-dependent part is summed on the grid without a tail, so its count moves as
    nu_max^-3 (from 'HF' at 20 Ha by -1.4e-5 on H2/6-31G and -6.0e-5 on He/cc-pVDZ, at the default 80 Ha by
    -2.1e-7 and -8.2e-7, at 320 Ha by -3.3e-9 on H2/6-31G), where the cycle-1 line's count, converged, is
    +1.8e-4 and +1.3e-4 (H2/STO-3G from 'H': 1e-11 against +0.019 at beta = 80). The line's own density has a cut of the
    same kind (He/cc-pVDZ: +6.6e-5 at 20 Ha). The tangent engine has no rule for it yet (a later cycle that
    differentiates it raises NotImplementedError)."""

    def __init__(self, backend, d_sigma):
        self.ctx, self.recipe = backend.ctx, ('linearized', d_sigma)
        self.uid = next(_ids)
        G0, g = backend.line0, backend.ctx.grids
        rho = G0.density() + G0.pair_sum(d_sigma.static, 0)
        if d_sigma.dyn is not None:
            G = G0.at(g.fermion_n)
            rho = rho + (G @ d_sigma.dyn @ G).sum(axis=0) / g.beta
        self.rho = 0.5 * (rho + rho.conj().T)

    def density(self):
        return self.rho


class SelfEnergy:
    """static (N, N) plus dyn (2 n_fermion, N, N) or None."""

    def __init__(self, ctx, static, dyn=None, recipe=('sigma',)):
        self.ctx, self.static, self.dyn, self.recipe = ctx, np.asarray(static, dtype=complex), dyn, recipe
        self.uid = next(_ids)

    def _combine(self, other, sign, op):
        dyn = self.dyn
        if other.dyn is not None:
            dyn = sign * other.dyn if dyn is None else dyn + sign * other.dyn
        return SelfEnergy(self.ctx, self.static + sign * other.static, dyn, (op, self, other))

    def __add__(self, other):
        return self._combine(other, 1, 'add')

    def __sub__(self, other):
        return self._combine(other, -1, 'sub')

    def __neg__(self):
        return SelfEnergy(self.ctx, -self.static, None if self.dyn is None else -self.dyn, ('neg', self))

    def at_grid(self):
        """The whole self-energy on the fermion grid."""
        n = 2 * self.ctx.grids.n_fermion
        out = np.broadcast_to(self.static, (n,) + self.static.shape).copy()
        return out if self.dyn is None else out + self.dyn


# ------------------------------------------------------------------------------------- bosons
class Boson:
    """A matrix over the factors on the boson grid: data (2 m_boson + 1, N_aux, N_aux). kind 'P' is
    a polarizability, kind 'M' the screened interaction W = sum_PQ B^P M_PQ B^Q, kind 'chi' a cycle's density
    response (MatsubaraBackend.density_response) and kind 'chi_spin' its spin-density response (spin_response)."""

    def __init__(self, ctx, kind, data, recipe):
        self.ctx, self.kind, self.data, self.recipe = ctx, kind, data, recipe
        self.uid = next(_ids)

    def at(self, m):
        return self.data[self.ctx.grids.boson_index(m)]


# ------------------------------------------------------------------------------ three-point
class ThreePoint:
    """X^Q(nu; Omega_m): bare B^Q (vertices only), static (2 m_boson + 1, N_aux, N, N) independent of
    nu, and dyn (2 m_vertex + 1, N_aux, 2 n_vertex, N, N) on the vertex box, each None when absent.

    cols: None, or the target columns of a run with targets (run_cycles' targets): the start orbitals q of the pairs
    (p, q) that its arrays then hold alone, their last axis n_t = len(cols) long, as the tangent engine makes them
    (tangents.Tangents with cols) and the final sums read them (MatsubaraBackend.sigma_il).

    box_sum: None, or a BoxSum that stands for its part on the vertex box (dyn None) in the one sum that reads it."""

    def __init__(self, ctx, bare, static=None, dyn=None, recipe=('three-point',), cols=None):
        self.ctx, self.bare, self.static, self.dyn, self.recipe = ctx, bare, static, dyn, recipe
        self.cols = None if cols is None else np.asarray(cols)
        self.box_sum = None
        self.uid = next(_ids)

    def _shape(self):
        """The shape at one transfer: (N_aux, N, N), or (N_aux, N, n_t) in the target columns."""
        ctx = self.ctx
        return (ctx.naux, ctx.N, ctx.N if self.cols is None else len(self.cols))

    def static_at(self, m):
        """bare + static part at the transfer m, (N_aux, N, N), or (N_aux, N, n_t) in the target columns."""
        ctx = self.ctx
        out = np.zeros(self._shape(), dtype=complex)
        if self.bare:
            out = out + (ctx.B if self.cols is None else ctx.B[..., self.cols])
        if self.static is not None:
            out = out + self.static[ctx.grids.boson_index(m)]
        return out

    def correction_at(self, m):
        """static part without the bare vertex, (N_aux, N, N), or (N_aux, N, n_t) in the target columns."""
        ctx = self.ctx
        if self.static is None:
            return np.zeros(self._shape(), dtype=complex)
        return self.static[ctx.grids.boson_index(m)]

    def dyn_at(self, m):
        """The part on the vertex box at the transfer m, (N_aux, 2 n_vertex, N, N), or None beyond the box and where
        there is none. Refused where a BoxSum stands for it."""
        g = self.ctx.grids
        if self.box_sum is not None:
            raise ValueError('the part of this three-point on the vertex box was met by the line and the bare '
                             'interaction as it was made (BoxSum), so it is not held')
        if self.dyn is None or abs(m) > g.m_vertex:
            return None
        return self.dyn[m + g.m_vertex]


class BoxSum:
    """The part on the vertex box of an X in target columns, already met by the bare interaction and the line G (line)
    of the self-energy -v G X that reads it: rows[m + m_vertex] = sum_P B^P G(nu + Omega_m) X^P(nu; Omega_m) over the
    box's frequencies nu, (2 m_vertex + 1, 2 n_vertex, N, n_t), and ends, the same at Omega_m = +Omega_m_vertex and
    -Omega_m_vertex with G replaced by the line's sum beyond the box (tail_weights), (2, 2 n_vertex, N, n_t). The
    tangent engine makes it transfer by transfer (tangents.Tangents with closing), so that a run with targets never
    holds X^P on the whole box, N_aux times as many numbers, and _three_point_sigma adds the rows in the order of m."""

    def __init__(self, line, rows, ends):
        self.line, self.rows, self.ends = line, rows, ends


class PairVertex:
    """The static correction c^Q(Omega) = K S^Q(Omega) of the start's vertex on the boson grid, held as the pair density
    S^Q(Omega) = chi(Omega) (B^Q + c^Q(Omega)) on the orbital pairs P that carry weight and at Omega_m >= 0 (S(-Omega) =
    conj S(Omega), since the factors and the kernel are real), with K's columns on P (K): (m_boson + 1) N_aux |P|
    complex numbers in place of the (2 m_boson + 1) N_aux N^2 of c, 36 GB in place of 308 GB for CH4 in aug-cc-pVTZ. It
    reads as the array c, (2 m_boson + 1, N_aux, N, N): indexed on the boson axis (an integer, a slice or an index
    array) it makes c there, one product of K's columns with S, 2 N^2 |P| N_aux real multiply-adds per frequency.

    bare: None, or the bare vertex B^Q (N_aux, N, N) that every item then holds beside c (the seed of the derivative
    along the map)."""

    dtype = np.dtype(complex)
    ndim = 4

    def __init__(self, K, P, S, shape, bare=None):
        self.K, self.P, self.S, self.shape, self.bare = K, P, S, tuple(shape), bare

    def __len__(self):
        return self.shape[0]

    def with_bare(self, B):
        """The same correction with the bare vertex B in every item, on the same arrays."""
        return PairVertex(self.K, self.P, self.S, self.shape, B)

    def pairs(self, i):
        """S at the item i of the boson grid, (|P|, N_aux)."""
        w = i - (self.shape[0] - 1) // 2
        return self.S[w] if w >= 0 else self.S[-w].conj()

    def _at(self, i, rows=slice(None), K=None):
        """c (+ B) at the item i for the factors `rows`, K's rows `K` (all of them for None): (len(rows), n) with n
        pairs."""
        return real_product(self.K if K is None else K, self.pairs(i)[:, rows]).T

    def __getitem__(self, key):
        if isinstance(key, tuple):
            item = self[key[0]]
            return item[(slice(None),) * (item.ndim - 3) + key[1:]]
        N = self.shape[2]
        items = np.arange(self.shape[0])[key]
        out = np.stack([self._at(int(i)).reshape(-1, N, N) for i in np.atleast_1d(items)])
        if self.bare is not None:
            out += self.bare[None]
        return out if np.ndim(items) else out[0]

    def block(self, items, rows):
        """c (+ B) at the items for the factors rows: (len(items), len(rows), N, N)."""
        N = self.shape[2]
        out = np.stack([self._at(int(i), rows).reshape(-1, N, N) for i in items])
        return out if self.bare is None else out + self.bare[rows][None]

    def columns(self, cols):
        """c (+ B) in the columns q of cols alone, (2 m_boson + 1, N_aux, N, len(cols))."""
        N = self.shape[2]
        cols = np.asarray(cols)
        K = self.K[(np.arange(N)[:, None] * N + cols[None, :]).ravel()]
        out = np.stack([self._at(i, K=K).reshape(-1, N, len(cols)) for i in range(self.shape[0])])
        return out if self.bare is None else out + self.bare[..., cols][None]


class Legs:
    """G Gamma G: the vertex Gamma with the line G on each leg (also L = G Gamma_red G)."""

    def __init__(self, line, vertex, recipe=('legs',)):
        self.line, self.vertex, self.recipe = line, vertex, recipe
        self.uid = next(_ids)

    def pair_density(self, m):
        """(1/beta) sum_nu G(nu + Omega_m) Gamma^Q(nu; Omega_m) G(nu), (N_aux, N, N)."""
        out = self.line.pair_sum(self.vertex.static_at(m), m)
        d = self.vertex.dyn_at(m)
        if d is not None:
            out = out + self.line.box_sum(d, m)
        return out


# --------------------------------------------------------------------------------- kernels
def static_coefficients(obj, leaf):
    """(a_H, a_x) with obj = a_H Sigma_H[leaf] + a_x Sigma_x[leaf] + (terms without the leaf), or None
    when obj depends on the leaf in any other way."""
    op = obj.recipe[0]
    if op in ('sigma_h', 'sigma_x'):
        if obj.recipe[1] is leaf:
            return (1.0, 0.0) if op == 'sigma_h' else (0.0, 1.0)
        return None if depends_on(obj.recipe[1], leaf) else (0.0, 0.0)
    if op == 'zero':
        return (0.0, 0.0)
    if op in ('add', 'sub'):
        a, b = static_coefficients(obj.recipe[1], leaf), static_coefficients(obj.recipe[2], leaf)
        if a is None or b is None:
            return None
        s = 1 if op == 'add' else -1
        return (a[0] + s * b[0], a[1] + s * b[1])
    if op == 'neg':
        a = static_coefficients(obj.recipe[1], leaf)
        return None if a is None else (-a[0], -a[1])
    return None if depends_on(obj, leaf) else (0.0, 0.0)


def depends_on(obj, leaf, _seen=None):
    if obj is leaf:
        return True
    if _seen is None:
        _seen = set()
    if id(obj) in _seen:
        return False
    _seen.add(id(obj))
    return any(depends_on(a, leaf, _seen) for a in getattr(obj, 'recipe', ())[1:]
               if hasattr(a, 'recipe'))


class Kernel:
    """K = delta S[G] / delta G at G, from the level functional S evaluated at a leaf copy of G."""

    def __init__(self, backend, S, G):
        self.backend, self.line, self.recipe = backend, G, ('kernel', G)
        self.leaf = Line(G.ctx, G.h, G.dyn, recipe=('leaf',))
        self.out = S(self.leaf)
        self.coefficients = static_coefficients(self.out, self.leaf)

    def apply(self, Y):
        """K G Y G for an amputated direction Y (a ThreePoint over the directions R, its static part with
        any bare vertex included): the tangent of S at the leaf, a ThreePoint without a bare vertex,
        static on the boson grid and frequency dependent on the vertex box, or None where S does not
        depend on the line."""
        from src.SingleReference.HedinCycles.matsubara.tangents import Seed, Tangents
        engine = Tangents(self.backend, Seed(self.leaf, Y))
        out = engine(self.out)
        engine.release()
        return out

    @property
    def is_static(self):
        return self.coefficients is not None

    def static_apply(self, rho, triplet=False):
        """K applied to a pair field whose sum over nu is rho (..., N, N): a_H Sigma_H[rho] + a_x Sigma_x[rho].
        triplet=True drops the Hartree term (the triplet channel of a closed shell, where the loop over both
        spins cancels)."""
        a_h, a_x = self.coefficients
        if triplet:
            a_h = 0.0
        ctx = self.line.ctx
        B, N = ctx.B, ctx.N
        rho = np.asarray(rho)
        out = np.zeros(rho.shape, dtype=complex)
        if a_h:
            s = ctx.spin                                 # the Hartree term closes a loop over both spins
            coeff = rho.reshape(-1, N * N) @ B.transpose(0, 2, 1).reshape(-1, N * N).T      # sum_rs B^P_sr rho_rs
            out = out + a_h * s * (coeff @ B.reshape(-1, N * N)).reshape(rho.shape)
        if a_x:
            out = out - a_x * apply_sandwich(ctx.exchange_map, rho)
        return out

    def static_matrix(self, triplet=False):
        """K as an (N*N, N*N) matrix on vec(rho) (row-major), the triplet channel with triplet=True: K[(a, b), (c, d)] =
        a_H s sum_P B^P_ab B^P_dc - a_x sum_P B^P_ac B^P_db. The matrices the backend asked for last, one per
        coefficients and channel, are kept (read-only) for its next kernels with the same ones: SG-I/L solves the
        start's BSE for L^(1) and once more in cycle 1."""
        ctx, kept = self.line.ctx, self.backend._static_matrices
        a_h, a_x = self.coefficients
        key = (0.0 if triplet else a_h, a_x, id(ctx))
        if key not in kept:
            B, N = ctx.B, ctx.N
            K = np.zeros((N * N, N * N))
            if key[0]:
                Bt = B.transpose(0, 2, 1).reshape(-1, N * N)
                K += a_h * ctx.spin * (B.reshape(-1, N * N).T @ Bt)
            if a_x:
                K -= a_x * ctx.exchange_map.transpose(0, 3, 1, 2).reshape(N * N, N * N)
            K.flags.writeable = False
            for old in list(kept)[:-1]:                                       # two of them, the start's two BSEs
                del kept[old]
            kept[key] = K
        return kept[key]


# --------------------------------------------------------------------------------- backend
class MatsubaraBackend:
    """The operations of algebra.Backend on the Matsubara axis for one system, start and grids.

    w_order chooses how sigma_gw reads Sigma_xc(1,2) = -G(1,3) W Gamma(3,2;4) once W is not symmetric,
    which a truncated cycle allows (its P^(n) carries the vertex at one end). '4,1', the default, takes
    W(4,1), the order Hedin's derivation gives before the symmetry of W is used. It keeps the Gamma/W
    route an exact rewriting of the I/L route when the vertex is a response of the line, so SG-Gamma/W
    without its lag equals SG-I/L and the two cycle-based schemes coincide. '1,4' takes the printed form
    W(1,4). The two hold mirror-image diagrams with the same counts and agree wherever P is symmetric
    (zero dimensions, cycle 1, the particle-hole symmetric half-filled Hubbard dimer). A molecule has no
    such symmetry: H2/STO-3G, though half filled, has an asymmetric P^(2).

    numerics: a Numerics, whose hedin section gives the temperature, the grids, the BSE of a kernel at fixed
    form and the start line's SCF (Numerics() if None). A Grids is read as a hedin section with those grids
    and every other setting at its default, the shorthand of the tests.

    numerical_flags holds the named flags raised while the backend was built (the start line's), which
    run_cycles adds to every history it runs on this backend.

    Numerics.hedin.factor_cut cuts the Coulomb factors of every response (leading_factors), while the start line
    and the values of the Hartree and exchange self-energies keep all of them (Context.B_hf), so that the cut
    leaves the mean field exact.

    n_workers: workers over the transfers of the vertex box, which the tangent engine computes independently
    (transfer_workers), forked processes where the platform forks and threads elsewhere: None takes
    OMP_NUM_THREADS, and 1 where it is unset, so a run that sets neither is serial. Every number is the same bitwise
    at any count where BLAS runs at one thread: the workers hold it, and a serial run keeps the BLAS threads it is
    given, whose products may split differently and move the last bit."""

    #: run_cycles may ask this backend for a run with targets (SG-I/L's cycle 2 in target columns, along_map's targets)
    takes_targets = True

    def __init__(self, system, start, numerics=None, w_order='4,1', n_workers=None):
        if w_order not in W_ORDERS:
            raise ValueError(f"w_order must be one of {W_ORDERS}, got {w_order!r}")
        if n_workers is not None and (isinstance(n_workers, bool) or not isinstance(n_workers, (int, np.integer))
                                      or n_workers < 1):
            raise ValueError(f'n_workers must be None or a positive integer, got {n_workers!r}')
        self.n_workers, self._transfer_workers = n_workers, None
        # the most cycles a run on this backend has passed check_memory for, and whether a cycle-based run of three did
        self._cycles, self._fixed_form3 = 2, False
        # the target columns of the run in flight, as their count, where it has them (run_cycles' targets), else None
        self._model_targets = None
        # the static kernels kept by coefficients (Kernel.static_matrix), and the start's static vertex of a run with
        # targets with the kernel it solves and the line it sits on (_pair_vertex)
        self._static_matrices, self._pair_vertices = {}, []
        if isinstance(numerics, Grids):
            numerics = Numerics(hedin=numerics.section())
        self.numerics = Numerics() if numerics is None else numerics
        self.w_order = w_order
        # the ranks this backend is built on, which hold rank 0's numbers below: the only ones that may share its runs
        self._ranks = n_ranks()
        if n_ranks() > 1:
            # one Hamiltonian and one set of grids for one run: each rank's own SCF ends in orbitals of other signs, or
            # rotated among degenerate levels, and a beta taken from its gap differs in the last digits, while the
            # ranks' transfers must be parts of one calculation (docs/parallel.md)
            self.numerics, system = lockstep(self.numerics), _rank0_system(system)
        self.system = system
        flags = []
        with collecting(flags):
            self.start = start_line(system, start, self.numerics.hedin)
        if n_ranks() > 1:
            _rank0_start(self.start)
        self.numerical_flags = gathered(flags)
        self.start_name = start
        self.grids = grids = Grids.from_section(self.numerics.hedin, self.start.gap,
                                                float(np.max(self.start.e) - np.min(self.start.e)))
        C = self.start.C
        B = lockstep(np.ascontiguousarray(C.T @ system.B @ C))
        irreps = self.start.irreps
        labels = None if irreps is None else factor_irreps(B, irreps)
        if irreps is not None and labels is None:
            raise RuntimeError('a Coulomb factor in the start\'s orbitals spans two pair irreps, though the system\'s '
                               'factors and the start\'s orbitals each keep one: an inconsistent start line')
        # rank 0's factors: the eigenvectors that leading_factors rotates to are free up to signs and to rotations
        # among degenerate ones, and one at the cut may be kept on some ranks alone
        cut, = _rank0_arrays(np.ascontiguousarray(leading_factors(B, self.numerics.hedin.factor_cut, labels)))
        self.ctx = Context(grids, self.start.mu, cut, system.spin, B, irreps)
        # the vertex solves set up in the point group's blocks and densely on a context with them (tangents.PAIR_BLOCKS),
        # counted where each solve is set up (in the parent for the schemes' runs of up to two cycles)
        self.pair_blocks_info = collections.Counter()
        self.e = self.start.e
        self.line0 = Line(self.ctx, np.diag(self.e), recipe=('line0',))
        # the closed boson sums (cost lever 2): built here, with the start's poles off the real axis and the grid check,
        # and taken by a run of up to two cycles (closed_sums)
        self._closed, self._run_cycles = None, None
        self.closed_sums_info = {'paths': collections.Counter(), 'tail_residual': None}
        if self.numerics.hedin.closed_boson_sums:
            closed_flags = []
            with collecting(closed_flags):
                self._closed = self._build_closed_sums()
            # one set of nodes, or none: elsewhere pivoted QR may break near ties another way, and the grid's check may
            # fall on the other side of its bar
            self._closed = broadcast(self._closed, current_comm())
            self.numerical_flags = gathered(flags + closed_flags)

    def run_comm(self):
        """(communicator, ranks, this rank) of the ranks that share the work of a run on this backend: those of the
        enclosing mpi_grid.distributed, and (None, 1, 0) outside one. Refused where several ranks share a run on a
        backend that was built on another number of them, as one built before the block was entered: each rank then holds
        the orbitals and grids of its own SCF, and the ranks' parts are not parts of one calculation."""
        comm = current_comm()
        if comm is None or comm.Get_size() == 1:
            return None, 1, 0
        if comm.Get_size() != self._ranks:
            raise ValueError(f'{comm.Get_size()} ranks share a run on a backend that was built on {self._ranks}: build '
                             f'it inside mpi_grid.distributed(comm) too, where every rank takes rank 0\'s system and '
                             f'start line (docs/parallel.md)')
        return comm, comm.Get_size(), comm.Get_rank()

    def agreed(self, sigma):
        """The self-energy sigma of a cycle with rank 0's numbers on every rank that shares the run, written into sigma,
        which it returns (run_cycles, other_hartree). Every rank makes the final sums, their tails and the Hartree and
        exchange terms on its own, and CPUs of two types round them differently, so without this the ranks would end
        with other last digits, which a quasiparticle energy's continuation amplifies. Raises a RuntimeError on every
        rank where the static or the frequency-dependent part of one differs from rank 0's by more than
        HEDIN_RANKS_TOL of its largest element: more than rounding, so that the ranks did not make one calculation."""
        comm, size, _ = self.run_comm()
        parts = [part for part in (sigma.static, sigma.dyn) if part is not None]
        if size == 1 or agreement(parts, comm):
            return sigma
        mine = [part.copy() for part in parts]
        lockstep(parts, comm)
        apart = np.array(comm.allgather(max(_apart(a, b) for a, b in zip(mine, parts))))
        if apart.max() > HEDIN_RANKS_TOL:
            raise RuntimeError(f'the ranks of this run disagree: the self-energy of rank {int(apart.argmax())} differs '
                               f'from rank 0\'s by {apart.max():.1e} of its largest element, above HEDIN_RANKS_TOL = '
                               f'{HEDIN_RANKS_TOL:g}, so they did not make parts of one calculation')
        return sigma

    def _build_closed_sums(self):
        """The closed boson sums of this backend (dlr.ClosedSums), or None where it sums over the boson grid with
        today's tails throughout: w_order '1,4' (step B's sum S2 is written for W(4,1)), or a grid that fails step B's
        check or leaves the DLR tail too few transfers beyond the vertex box ('hedin_closed_sums_grid'). The window is
        set by the start line's levels (from 'H' its Hartree levels), and the start's response poles off the real axis
        (start_off_axis_poles, kept in closed_sums_info['off_axis_poles']) are columns of step B's bases."""
        info = self.closed_sums_info
        if self.w_order != '4,1':
            info['off'] = "w_order '1,4'"
            return None
        g = self.grids
        info['off_axis_poles'] = poles = self.start_off_axis_poles()
        closed = dlr.ClosedSums(g, self.line0.x, float(np.ptp(self.e)), g.vertex_n, poles)
        info.update(closed.info)
        reasons = closed.reasons()
        if reasons:
            info['off'] = ' and '.join(reasons)
            flag('hedin_closed_sums_grid', 'the closed boson sums are off for this backend, which sums over the boson '
                 'grid with today\'s tails throughout: ' + ' and '.join(reasons), HedinClosedSumsWarning)
            return None
        return closed

    def start_off_axis_poles(self):
        """The poles off the real axis of the start's response, complex (Hartree) and none for a stable start: those of
        its two BSEs, I/L (the TDHF excitation energies from 'HF') and Gamma/W (the exchange ladder, whose poles are the
        triplet channel's for a closed shell in spatial orbitals), further than HEDIN_OFF_AXIS_POLE boson spacings
        2 pi / beta from the axis. SG-Gamma/W's step B holds both kinds, each of its sums S2 and S3 the ladder's, which
        cancel in their sum alone.

        The response to a pair source at the boson frequency z = i Omega is (z - H)^-1 W with H = D + W K, W the
        diagonal of the pairs' weights w_ab = f_b - f_a, D that of their energies x_a - x_b and K the BSE's static
        kernel. Its poles are H's eigenvalues, taken on the pairs that carry weight (|w_ab| above
        HEDIN_PAIR_WEIGHT_CUT) from the similar matrix D + sign(W) |W|^(1/2) K |W|^(1/2)."""
        from src.SingleReference.HedinCycles.schemes import start_level
        S0 = start_level(self, self.start_name)
        x, beta = self.line0.x, self.grids.beta
        w = fermi_difference(x, beta).ravel()
        pairs = np.flatnonzero(np.abs(w) > HEDIN_PAIR_WEIGHT_CUT)
        energy = np.subtract.outer(x, x).ravel()[pairs]
        root = np.sqrt(np.abs(w[pairs]))
        unit = np.zeros((len(pairs), len(w)))                                      # one unit source per pair
        unit[np.arange(len(pairs)), pairs] = 1.0
        found = [np.zeros(0, dtype=complex)]
        for S in (lambda G: self.sigma_h(G) + S0(G), S0):
            K = self.kernel(S, self.line0)
            if K.coefficients != (0.0, 0.0) and len(pairs):
                Kp = K.static_apply(unit.reshape(-1, len(x), len(x))).reshape(unit.shape)[:, pairs].T
                H = (np.sign(w[pairs]) * root)[:, None] * Kp * root
                H[np.diag_indices(len(pairs))] += energy
                lam = np.linalg.eigvals(H)
                found.append(lam[np.abs(lam.imag) > HEDIN_OFF_AXIS_POLE * 2 * np.pi / beta])
        return np.concatenate(found)

    def closed_sums(self):
        """The closed boson sums of the run in flight (dlr.ClosedSums), or None where it sums over the boson grid with
        today's tails throughout: Numerics.hedin.closed_boson_sums off, a backend that cannot take them
        (_build_closed_sums), or a run of three cycles (check_cycles), whose tangents on the Dyson lines of cycle 2 the
        closed sums do not cover. The final sums take the DLR tail where this is not None, and the self-energy
        tangent S1's tail and step B on the start line (tangents.Tangents._sigma_terms)."""
        if self._closed is None or (self._run_cycles is not None and self._run_cycles > 2):
            return None
        return self._closed

    def _memory_parts(self, cycles=None, fixed_form3=None):
        """The memory model of a run of two or more cycles, in MB: (per transfer, pair maps, box, allowed). From cycle 2
        on the tangent engine builds a transfer's tangents one block of boson frequencies at a time
        (tangents.transfer_block_size: the most positions whose array of N_aux^2 N^2 complex numbers per position fits
        Numerics.layout.tile_gb, one position at least) and holds per transfer up to HEDIN_MEMORY_ARRAYS such arrays of
        one block, plus the working arrays of its self-energy sums on the vertex box (tangents.sigma_working_bytes: two
        maps of 2 n_vertex N^4 complex numbers and the products of one block of boson frequencies). The lines' pair maps
        hold N^4 for every boson frequency, three of them (the start line's, and the map and the part beyond its model
        of a line with a frequency-dependent self-energy), counted with the self-energy tangent's partial fractions on
        the start line, which every transfer reads (tangents.fraction_bytes: (4 n_vertex + 2 m_vertex) N^4 complex
        numbers, and n_b N^2 for each pair of start levels that keeps the direct product, tangents.fraction_pairs, with
        'fractions' in tangents.REORDERINGS, and one block of their build, tangents.fraction_build_bytes, at most the
        tile), and a tangent's part on the vertex box, (2 m_vertex + 1)
        N_aux 2 n_vertex N^2 complex numbers, is held twice (its sums and the result, 10 GB each on MgO/6-31G at a box
        of twice its level span). A run of three cycles (the most asked of this backend, check_memory) adds to each
        transfer the arrays of the second-order tangents (second_order.second_order_bytes: (2 m_vertex + 1)
        (2 m_boson + 1) N_aux^3 N^2 complex numbers three times and N_aux^4 twice, among others), which a smaller tile
        does not shrink. A run that takes the closed boson sums (closed_sums) adds their arrays (_closed_bytes): step B
        meets its nodes in the engine's blocks, so that only its node weights add to a transfer. The allowance is this
        job's share of a SLURM allocation, else HEDIN_MAX_MEMORY_MB."""
        from src.Base.utils.parallel.memory import allocation_max_memory_mb
        from src.SingleReference.HedinCycles.matsubara import tangents
        if cycles is None and self._model_targets is not None:
            return self._target_memory_parts(self._model_targets)
        g, N, naux = self.grids, self.ctx.N, self.ctx.naux
        bosons = 2 * g.m_boson + 1
        position = naux ** 2 * N ** 2 * 16                     # bytes of one tangent array per boson position
        closed_transfer, closed_fixed = self._closed_bytes()
        per_transfer = (HEDIN_MEMORY_ARRAYS * self._tangent_block() * position
                        + tangents.sigma_working_bytes(self.numerics, N, naux, 2 * g.n_vertex, bosons)
                        + self._second_order_bytes(cycles) + self._inner_gmres_bytes(cycles, fixed_form3)
                        + closed_transfer) / 1e6
        pair_maps = (3 * bosons * N ** 4 * 16 + self._fraction_bytes() + closed_fixed) / 1e6
        box = 2 * (2 * g.m_vertex + 1) * naux * 2 * g.n_vertex * N ** 2 * 16 / 1e6    # a tangent's box part, twice
        return per_transfer, pair_maps, box, float(allocation_max_memory_mb(default=HEDIN_MAX_MEMORY_MB))

    def _target_memory_parts(self, nt):
        """The memory model of a run with nt target columns (SG-I/L's cycle 2, run_cycles' targets), in MB, as (per
        transfer, fixed, box, allowed), the parts of _memory_parts. Per transfer: TARGET_TANGENT_ARRAYS tangent arrays
        of one block of boson frequencies at N_aux^2 N n_t complex numbers per position (a block the most positions that
        fit Numerics.layout.tile_gb, as Tangents._chain_blocks), the triangle of one block of Coulomb factors three
        times (the block, the copy shared with the next call, and its build, each at most the tile,
        Tangents._factor_chunks), the static vertex at the block's positions (N_aux N^2 each), the rows of A^-1 K there
        (N n_t N^2 each), the dense solve's matrices (three of N^4: 1 - chi K and its LU in the engine, or cycle 1's 1 -
        K chi, K chi and its LU, or with Numerics.hedin.weighted_pairs three of |P|^2 and K's rows on P, |P| the pairs
        that carry weight at some boson frequency), the transfer's part of the self-energy tangent in n_t columns on the
        vertex box, N_aux n_box N n_t complex numbers TARGET_BOX_ARRAYS times (its sums, its tails, itself, its mirror
        image and what the closing line makes of them), the self-energy tangent's working arrays in n_t columns
        (tangents.sigma_working_bytes, its static map in blocks of the box's frequencies) and the closed sums'
        (_closed_bytes) or, without them, the arrays of the tails beyond the boson grid (TARGET_TAIL_ARRAYS of N_aux
        n_box N^2), or the static direction's pass over the row orbitals after the transfers where that holds more
        (tangents.row_pass_bytes: this rank's m_vertex + 1 transfers, or its share of them). Fixed, for the whole run:
        no pair maps (the start line's solves take its pair weights), the static kernel and the exchange map (N^4 real
        numbers each, and once more while the kernel is made), cycle 1's static vertex, with weighted_pairs as its pair
        density on the |P| pairs at half the boson frequencies, once (PairVertex: 16 N_aux |P| bytes a frequency and 8
        N^2 |P| for the kernel's columns), without them n_b N_aux N^2 for the n_b boson frequencies
        HEDIN_TARGET_VERTEX_COPIES times (the start's L^(1), cycle 1's own solve of it and its X^(1), which Sigma^(1)
        keeps, and the seed that along_maps stacks), and cycle 1's self-energies and Dyson line on the fermion grid
        (TARGET_CYCLE1_ARRAYS of 2 n_fermion N^2). With them the larger of two phases that never meet: the engine's
        transfers (the static vertex and the static tangents in n_t columns, five of n_b N_aux N n_t, the pass's own
        arrays and the closed sums' summand at the tail's nodes), and a final sum (cycle 1's parts, FINAL_SUM_CHUNKS of
        2 n_fermion N^2, or cycle 2's in n_t columns with the closed sums' node weights, _final_weight_bytes, and two
        static tangents, and what one worker holds) less the one transfer's arrays that a run always has room for. Box:
        the result met by the closing line, (2 m_vertex + 1) n_box N n_t, three times."""
        from src.Base.utils.parallel.memory import allocation_max_memory_mb
        from src.SingleReference.HedinCycles.matsubara import tangents
        g, N, naux = self.grids, self.ctx.N, self.ctx.naux
        bosons = 2 * g.m_boson + 1
        n_box = 2 * g.n_vertex
        position = 16 * naux ** 2 * N * nt
        block = min(bosons, tangents.transfer_block_size(self.numerics, position))
        chunk = min(naux, tangents.transfer_block_size(self.numerics, 16 * block * naux * N ** 2))
        triangle = 3 * 16 * block * naux * chunk * N ** 2
        rows = 16 * block * N * nt * N ** 2
        P = self._weighted_pair_count() if self.numerics.hedin.weighted_pairs else None
        solve = 3 * 16 * N ** 4 if P is None else 16 * (3 * P ** 2 + P * N ** 2 + N * nt * P)
        split = 'fractions' in tangents.REORDERINGS
        nus = tangents.static_map_frequencies(self.numerics, N, n_box, nt) if split else n_box
        closed_transfer, closed_fixed = self._closed_bytes(nt, nus)
        if self.closed_sums() is None:
            closed_transfer = TARGET_TAIL_ARRAYS * 16 * naux * n_box * N ** 2
        per_transfer = (TARGET_TANGENT_ARRAYS * block * position + triangle + rows + solve
                        + 16 * naux * N * (block * N + TARGET_BOX_ARRAYS * n_box * nt)
                        + tangents.sigma_working_bytes(self.numerics, N, naux, n_box, bosons, nq=nt, blocked=split)
                        + closed_transfer) / 1e6
        pass_fixed = 0
        if split:
            pairs = int(tangents.fraction_pairs(self.line0.x, g.beta).sum())
            transfers = -(-(g.m_vertex + 1) // n_ranks())
            pass_worker, pass_fixed = tangents.row_pass_bytes(self.numerics, N, naux, n_box, g.m_vertex, transfers,
                                                              pairs, bosons, nt)
            per_transfer = max(per_transfer, pass_worker / 1e6)
        vertex = (HEDIN_TARGET_VERTEX_COPIES * 16 * bosons * naux * N ** 2 if P is None
                  else (16 * (g.m_boson + 1) * naux + 8 * N ** 2) * P)
        columns, lines, weights = 16 * bosons * naux * N * nt, 16 * 2 * g.n_fermion * N, self._final_weight_bytes()
        engine = 5 * columns + pass_fixed + closed_fixed - weights
        final = (max(FINAL_SUM_CHUNKS * lines * N, FINAL_SUM_CHUNKS * lines * nt + weights + 2 * columns)
                 + 2 * (16 * N ** 3 * nt + lines * N))
        fixed = (3 * 8 * N ** 4 + vertex + TARGET_CYCLE1_ARRAYS * lines * N
                 + max(engine, final - 1e6 * per_transfer)) / 1e6
        box = 3 * (2 * g.m_vertex + 1) * n_box * N * nt * 16 / 1e6
        return per_transfer, fixed, box, float(allocation_max_memory_mb(default=HEDIN_MAX_MEMORY_MB))

    def _weighted_pair_count(self):
        """The orbital pairs that carry weight at some boson frequency on the start line (tangents.weighted_pairs), the
        |P| of the start's vertex in a run with targets (_pair_vertex)."""
        from src.SingleReference.HedinCycles.matsubara.tangents import weighted_pairs
        keep = np.zeros(self.ctx.N ** 2, dtype=bool)
        for m in range(self.grids.m_boson + 1):                    # |F_ab(-Omega)| = |F_ab(Omega)|
            keep[weighted_pairs(self.line0.model_pair_weights(m))] = True
        return int(keep.sum())

    def _final_weight_bytes(self):
        """The bytes of a final sum's node weights and line sums with the closed boson sums (dlr.final_weights: p tail
        nodes and rank frequencies times 2 n_fermion N^2 complex numbers), 0 where the run in flight takes none."""
        closed = self.closed_sums()
        if closed is None:
            return 0
        return 16 * (closed.info['tail_nodes'] + closed.info['tail_rank']) * 2 * self.grids.n_fermion * self.ctx.N ** 2

    def _closed_bytes(self, nq=None, nus=None):
        """The bytes the closed boson sums add (0, 0 where the run in flight takes none, closed_sums), as (per transfer,
        fixed), for a result in nq columns (N for None, the n_t target columns of a run with targets). Per transfer:
        step B's node weights and their column sums, three arrays of r N n_box complex numbers (r the most columns of a
        transfer's basis, n_box = 2 n_vertex), and S1's tail, its node weights W1 (p nus N^2, p the tail's nodes and nus
        the box's frequencies in one block of the static map, n_box for None), its pair sums (rank nus N^2) and the
        products of its grid part in chunks of the tile (at most nus (2 m_boson + 1) N^2). The map that S1's tail adds
        to the static map is one of the two maps of tangents.sigma_working_bytes. Fixed: the summand at the tail's nodes
        (p N^3 nq, read by every transfer) and a final sum's node weights and line sums (_final_weight_bytes). Step B's
        tangents at the nodes are built in the engine's blocks (HEDIN_MEMORY_ARRAYS of _tangent_block), as the sums on
        the grid are."""
        closed = self.closed_sums()
        if closed is None:
            return 0, 0
        from src.SingleReference.HedinCycles.matsubara.tangents import transfer_block_size
        g, N = self.grids, self.ctx.N
        n_box, info = 2 * g.n_vertex, closed.info
        r, p, rank = info['stepb_columns'], info['tail_nodes'], info['tail_rank']
        nus = n_box if nus is None else nus
        grid_part = 16 * nus * (2 * g.m_boson + 1) * N ** 2
        per_row = 16 * (2 * g.m_boson + 1) * N ** 2
        chunk = min(grid_part, per_row * transfer_block_size(self.numerics, per_row))
        per_transfer = 16 * (3 * r * N * n_box + (p + rank) * nus * N ** 2) + chunk
        nq = N if nq is None else nq
        return per_transfer, 16 * p * N ** 3 * nq + self._final_weight_bytes()

    def _fraction_bytes(self):
        """The bytes of the self-energy tangent's partial fractions on the start line (tangents.fraction_bytes, for the
        pairs of start levels that keep the direct product, tangents.fraction_pairs), with one block of their build
        (tangents.fraction_build_bytes, freed before the transfers but held while the fractions fill), 0 without
        'fractions' in tangents.REORDERINGS."""
        from src.SingleReference.HedinCycles.matsubara import tangents
        if 'fractions' not in tangents.REORDERINGS:
            return 0
        g, N, bosons = self.grids, self.ctx.N, 2 * self.grids.m_boson + 1
        pairs = int(tangents.fraction_pairs(self.line0.x, g.beta).sum())
        return (tangents.fraction_bytes(N, 2 * g.n_vertex, g.m_vertex, pairs, bosons)
                + tangents.fraction_build_bytes(self.numerics, N, bosons))

    def _second_order_bytes(self, cycles=None):
        """The second-order tangents' bytes per transfer (second_order.second_order_bytes) for a run of `cycles` cycles
        (the most this backend has passed check_memory for, where None), 0 below three."""
        if (self._cycles if cycles is None else cycles) < 3:
            return 0
        from src.SingleReference.HedinCycles.matsubara.second_order import second_order_bytes
        g = self.grids
        return second_order_bytes(self.ctx.N, self.ctx.naux, 2 * g.m_boson + 1, 2 * g.m_vertex + 1, 2 * g.n_vertex)

    def _inner_gmres_bytes(self, cycles=None, fixed_form3=None):
        """The bytes per transfer of the cycle-based schemes' inner BSE at cycle 3 (Tangents._kernel_solve), 0
        otherwise: scipy's Krylov basis, HEDIN_BSE_RESTART + 1 vectors of (2 m_boson + 1 + (2 m_vertex + 1) 2 n_vertex)
        N_aux^2 N^2 complex numbers (the seed's sources times the vertex's), and the nested K.apply engine's
        HEDIN_MEMORY_ARRAYS tangent arrays of one of its blocks, N_aux^3 N^2 complex numbers per position (N_aux^2
        sources), its blocks the most positions that fit the tile (tangents.transfer_block_size, as the engine's own
        _chain_blocks). fixed_form3 None takes what this backend has passed check_memory for."""
        from src.SingleReference.HedinCycles.matsubara.tangents import transfer_block_size
        cycles = self._cycles if cycles is None else cycles
        fixed_form3 = self._fixed_form3 if fixed_form3 is None else fixed_form3
        if cycles < 3 or not fixed_form3:
            return 0
        g, N, naux = self.grids, self.ctx.N, self.ctx.naux
        vector = (2 * g.m_boson + 1 + (2 * g.m_vertex + 1) * 2 * g.n_vertex) * naux ** 2 * N ** 2 * 16
        position = naux ** 3 * N ** 2 * 16
        block = min(2 * g.m_boson + 1, transfer_block_size(self.numerics, position))
        return (HEDIN_BSE_RESTART + 1) * vector + HEDIN_MEMORY_ARRAYS * block * position

    def _tangent_block(self):
        """The boson positions of one block of the tangent engine's arrays, as the memory model counts them: the
        most positions whose array of N_aux^2 N^2 complex numbers per position fits Numerics.layout.tile_gb, one at
        least and the whole boson grid at most (the engine's own blocks, Tangents._chain_blocks, for a seed of one
        source per factor, the derivative along the map's)."""
        from src.SingleReference.HedinCycles.matsubara.tangents import transfer_block_size
        position = self.ctx.naux ** 2 * self.ctx.N ** 2 * 16
        return min(2 * self.grids.m_boson + 1, transfer_block_size(self.numerics, position))

    def _memory_mb(self):
        """(per transfer, fixed, allowed), in MB: _memory_parts with the pair maps and the box held twice as the
        fixed part."""
        per_transfer, pair_maps, box, allowed = self._memory_parts()
        return per_transfer, pair_maps + box, allowed

    @property
    def transfer_workers(self):
        """Workers over the transfers of the vertex box (Tangents._each_transfer, forked processes where the
        platform forks): n_workers, else OMP_NUM_THREADS, else 1, never more than this thread's CPUs or the
        transfers (threads.resolve_workers), nor than the memory holds at one transfer per worker (_memory_mb). A
        count that the memory lowers below the request warns (RuntimeWarning)."""
        if self._transfer_workers is None:
            requested = self.n_workers
            if requested is None:
                env = os.environ.get('OMP_NUM_THREADS', '').strip()
                requested = int(env) if env.isdigit() and int(env) > 0 else 1
            workers = resolve_workers(requested, len(self.grids.vertex_m))
            per_transfer, fixed, allowed = self._memory_mb()
            fit = int((allowed - fixed) // per_transfer) if per_transfer > 0 else workers
            self._transfer_workers = max(1, min(workers, fit))
            if self._transfer_workers < workers:
                warnings.warn(f'{workers} workers asked for over the transfers of the vertex box, but this job\'s '
                              f'memory ({allowed / 1e3:.3g} GB, {fixed / 1e3:.3g} GB of it fixed) holds '
                              f'{self._transfer_workers} at {per_transfer / 1e3:.3g} GB a transfer: using '
                              f'{self._transfer_workers}', RuntimeWarning, stacklevel=2)
        return self._transfer_workers

    def check_memory(self, cycles, scheme=None, targets=None):
        """Refuse, before any work, a run of `cycles` cycles whose tangent engine would not fit this job's memory
        at one transfer at a time (_memory_parts), naming the three parts. A smaller Numerics.layout.tile_gb is
        suggested only where it can bring the run under the allowance (the fixed parts below it, and one transfer at
        blocks of one boson frequency fitting beside them). More workers (transfer_workers) are taken only as far as
        the memory holds them. A run of three cycles adds the second-order tangents' arrays to the model, and a
        cycle-based scheme's (scheme, None for an SG scheme) the inner BSE's (_inner_gmres_bytes). Once a run has
        passed, the model keeps them for this backend's later runs and the workers are counted again. A refusal leaves
        the model as it was. targets: the target columns of a run with targets (run_cycles' targets), whose model is
        _target_memory_parts, kept for that run alone: the next run without targets counts the whole model again. Ranks
        that share a run (run_comm) pass or refuse it together, by the least of their allowances: on nodes of unlike
        memory one rank would otherwise refuse alone, and the others would wait for it where a caller goes on after the
        refusal. Each rank still counts its workers from its own (transfer_workers)."""
        if cycles < 2:
            return
        comm, size, _ = self.run_comm()

        def least(allowed):
            return allowed if size == 1 else min(comm.allgather(allowed))

        this_job = 'this job may use' if size == 1 else f'every one of the {size} ranks may use'
        if targets is not None:
            per_transfer, fixed, box, allowed = self._target_memory_parts(len(targets))
            total, allowed = per_transfer + fixed + box, least(allowed)
            if total > allowed:
                raise ValueError(f'{cycles} cycles of {self.system.name!r} in the target columns {list(targets)} would '
                                 f'hold about {total / 1e3:.3g} GB, above the {allowed / 1e3:.3g} GB {this_job}: '
                                 f'{per_transfer / 1e3:.3g} GB for one transfer (the vertex tangent in '
                                 f'{len(targets)} columns, its triangle and solve, and its sums), {fixed / 1e3:.3g} GB '
                                 f'fixed (the static kernel and exchange map, {self.ctx.N}^4 each, cycle 1\'s static '
                                 f'vertex, {2 * self.grids.m_boson + 1} boson frequencies x {self.ctx.naux} factors x '
                                 f'{self.ctx.N}^2 orbital pairs {HEDIN_TARGET_VERTEX_COPIES} times, or with '
                                 f'Numerics.hedin.weighted_pairs once on the pairs that carry weight, and the static '
                                 f'directions of this rank\'s transfers) and {box / 1e3:.3g} GB of the vertex-box '
                                 f'result met by the line: use smaller grids, fewer Coulomb factors, '
                                 f'Numerics.hedin.weighted_pairs, more memory, or more ranks (docs/parallel.md)')
            if self._model_targets != len(targets):
                self._model_targets, self._transfer_workers = len(targets), None
            return
        if self._model_targets is not None:
            self._model_targets, self._transfer_workers = None, None
        from src.SingleReference.HedinCycles.matsubara.tangents import sigma_working_bytes
        g, N, naux = self.grids, self.ctx.N, self.ctx.naux
        bosons = 2 * g.m_boson + 1
        model_cycles = max(cycles, self._cycles)
        fixed_form3 = self._fixed_form3 or (cycles >= 3 and scheme in ('cb_gw', 'cb_il'))
        per_transfer, pair_maps, box, allowed = self._memory_parts(model_cycles, fixed_form3)
        total, allowed = per_transfer + pair_maps + box, least(allowed)
        if total > allowed:
            second = (self._second_order_bytes(model_cycles) + self._inner_gmres_bytes(model_cycles, fixed_form3)) / 1e6
            smallest = (HEDIN_MEMORY_ARRAYS * naux ** 2 * N ** 2 * 16
                        + sigma_working_bytes(Numerics(layout=dict(tile_gb=1e-12)), N, naux, 2 * g.n_vertex, 1)) / 1e6
            tile = ' a smaller Numerics.layout.tile_gb,' if pair_maps + box + smallest + second <= allowed else ''
            third = (f', and {second / 1e3:.3g} GB of the second-order tangents of cycle 3 and, at fixed form, its '
                     'inner BSE' if second else '')
            raise ValueError(f'{cycles} cycles of {self.system.name!r} would hold about {total / 1e3:.3g} GB, above the '
                             f'{allowed / 1e3:.3g} GB {this_job}: {per_transfer / 1e3:.3g} GB for one transfer '
                             f'({HEDIN_MEMORY_ARRAYS} tangent arrays of one block of boson frequencies x {naux}^2 '
                             f'Coulomb factors x {N}^2 orbitals, and its sums on the vertex box{third}), '
                             f'{pair_maps / 1e3:.3g} '
                             f'GB of the lines\' pair maps ({bosons} boson frequencies x {N}^4, three of them, with '
                             f'the self-energy tangent\'s partial fractions) and {box / 1e3:.3g} GB '
                             f'of the vertex-box result held twice ({2 * g.m_vertex + 1} transfers x {naux} factors x '
                             f'{2 * g.n_vertex} frequencies x {N}^2): use smaller grids (a lower beta, smaller cutoffs '
                             f'or a smaller vertex box), fewer Coulomb factors,{tile} or more memory')
        if (model_cycles, fixed_form3) != (self._cycles, self._fixed_form3):
            self._cycles, self._fixed_form3, self._transfer_workers = model_cycles, fixed_form3, None

    def check_cycles(self, scheme, cycles):
        """Refuse, before any work, the cycles whose tangents the engine does not have: every scheme runs up to cycle 3.
        Cycle 4 differentiates cycle 3's objects: along the map (the SG schemes) a third order with second-order
        tangents of objects on G^(1), at fixed form (the cycle-based schemes) the kernel of a kernel of a kernel. The
        run's cycles decide whether it takes the closed boson sums (closed_sums). Ranks that share the run must share
        its backend's build too (run_comm)."""
        self.run_comm()
        if cycles > 3:
            raise NotImplementedError(f'the Matsubara backend runs {scheme!r} up to cycle 3: cycle 4 differentiates '
                                      'the objects of cycle 3 (along-map results, or kernels of kernels at fixed form), '
                                      'whose tangents are not written')
        self._run_cycles = cycles                # the closed boson sums cover runs of up to two cycles (closed_sums)
        self.closed_sums_info['tail_residual'] = None

    # ------------------------------------------------------------------ one-particle
    def zero_self_energy(self):
        N = self.ctx.N
        return SelfEnergy(self.ctx, np.zeros((N, N)), None, ('zero',))

    def sigma_h(self, G):
        """The Hartree self-energy of G's density, on the factors of the values (ctx.B_hf, all of them)."""
        rho = G.density()
        B = self.ctx.B_hf
        static = self.ctx.spin * np.einsum('Ppq,P->pq', B, np.einsum('Psr,rs->P', B, rho))
        return SelfEnergy(self.ctx, static, None, ('sigma_h', G))

    def sigma_x(self, G):
        """The exchange self-energy of G's density, on the factors of the values (ctx.B_hf, all of them)."""
        rho = G.density()
        B = self.ctx.B_hf
        static = -(B @ rho @ B).sum(axis=0)
        return SelfEnergy(self.ctx, static, None, ('sigma_x', G))

    def dyson(self, d_sigma):
        """The line [i nu + mu - diag(e) - d_sigma]^-1. A level of its model nearer the chemical potential than
        the start's, occupied at beta by more than HEDIN_THERMAL_TOL and HEDIN_THERMAL_FACTOR times the start's
        nearest level, raises 'hedin_line_near_mu' (HedinThermalWarning)."""
        h = np.diag(self.e).astype(complex) + d_sigma.static
        line = Line(self.ctx, h, d_sigma.dyn, ('dyson', d_sigma))
        beta = self.grids.beta
        x, x0 = np.abs(line.x).min(), np.abs(self.line0.x).min()
        occupied, start = np.exp(-beta * x), np.exp(-beta * x0)
        if occupied > HEDIN_THERMAL_TOL and occupied > HEDIN_THERMAL_FACTOR * start:
            flag('hedin_line_near_mu', f'a line of the cycles has a level {x:.4f} Ha from the chemical potential '
                 f'(the start\'s nearest: {x0:.4f} Ha), occupied by {occupied:.1e} at beta = {beta:.2f} where the '
                 f'start\'s holds {start:.1e}: a larger Numerics.hedin.beta keeps the cycles at T = 0',
                 HedinThermalWarning)
        return line

    def linearized_line(self, d_sigma):
        """The start's density plus its first-order response to d_sigma (LinearizedLine), the source of the
        Hartree term with run_cycles' hartree='linearized'."""
        return LinearizedLine(self, d_sigma)

    # ------------------------------------------------------------------------ kernels
    def kernel(self, S, G):
        return Kernel(self, S, G)

    def solve_vertex(self, G, K, source=None):
        """Gamma = 1 + K G G Gamma. For a static K: Gamma^Q(Omega) = B^Q + c^Q(Omega) with
        (1 - K chi(Omega)) c = K chi(Omega) B, solved in pair space at every boson frequency. For a kernel
        that depends on frequency, _solve_vertex_dynamic. source, (N_aux, N, N), replaces the density's bare vertex
        B^Q (spin_response passes the spin density's): that vertex comes back with its source in its static part
        (bare False) and the recipe ('spin_vertex', G, K), which no tangent differentiates."""
        if not K.is_static:
            return self._solve_vertex_dynamic(G, K, source)
        ctx = self.ctx
        N, naux = ctx.N, ctx.naux
        recipe = ('solve_vertex', G, K) if source is None else ('spin_vertex', G, K)
        if K.coefficients == (0.0, 0.0):
            if source is None:
                return ThreePoint(ctx, True, None, None, recipe)
            static = np.repeat(np.asarray(source, dtype=complex)[None], len(ctx.grids.boson_m), axis=0)
            return ThreePoint(ctx, False, static, None, recipe)
        diagonal = G.dyn is None and np.array_equal(G.V, np.eye(N))
        weighted = diagonal and self.numerics.hedin.weighted_pairs
        if weighted and source is None and self._model_targets is not None and np.isrealobj(ctx.B):
            # a run with targets: the correction on the pairs that carry weight alone, one copy for its two solves
            return ThreePoint(ctx, True, self._pair_vertex(G, K), None, recipe)
        Kmat = K.static_matrix()
        Bvec = (ctx.B if source is None else source).reshape(naux, N * N).T
        static = np.empty((len(ctx.grids.boson_m), naux, N, N), dtype=complex)
        # on a line whose pair propagator is diagonal (the start line in the start's orbitals: no self-energy, its
        # model's eigenvectors the identity) K chi is K's columns scaled by the pair weights F_ab(Omega), the dense
        # product with its zeros left out, and the line keeps no pair map of N^4 for each boson frequency
        # (Line.pair_map, 5.6 GB a frequency for CH4 in aug-cc-pVTZ)
        if weighted:
            from src.SingleReference.HedinCycles.matsubara.tangents import weighted_pairs as tangents_weighted
        for i, m in enumerate(ctx.grids.boson_m):
            if weighted:
                # the pairs P that carry weight alone (Numerics.hedin.weighted_pairs), by the Woodbury identity:
                # (1 - K F)^-1 K F B = K[:, P] (1 - F_P K_PP)^-1 F_P B[P], |P|^3 in place of N^6
                f = G.model_pair_weights(m).reshape(N * N)
                P = tangents_weighted(f)
                fP = f[P]
                M = -fP[:, None] * Kmat[np.ix_(P, P)]
                M[np.diag_indices(len(P))] += 1
                c = Kmat[:, P] @ np.linalg.solve(M, fP[:, None] * Bvec[P]) if len(P) else np.zeros_like(Bvec, complex)
                static[i] = c.T.reshape(naux, N, N)
                continue
            if diagonal:
                KX = Kmat * G.model_pair_weights(m).reshape(1, N * N)
            else:
                KX = Kmat @ G.pair_map(m).reshape(N * N, N * N)
            c = np.linalg.solve(np.eye(N * N) - KX, KX @ Bvec)
            static[i] = c.T.reshape(naux, N, N)
        if source is None:
            return ThreePoint(ctx, True, static, None, recipe)
        return ThreePoint(ctx, False, static + source[None], None, recipe)

    def _pair_vertex(self, G, K):
        """The start's static vertex correction for the static kernel K on the diagonal line G as a PairVertex, by the
        Woodbury identity on the pairs P that carry weight at some boson frequency (tangents.weighted_pairs, the union
        over the grid, so that S is one array): S(Omega) = (1 - F_P K_PP)^-1 F_P B_P at Omega_m >= 0, one LU of |P|^2
        per frequency (of each pair irrep's part of P where the start's orbitals carry irreps, whose pairs K never
        mixes). The frequencies run over the transfer workers (tangents.run_ranges) and, inside mpi_grid.distributed,
        over the ranks, each a contiguous share, every rank ending with every rank's S verbatim. One kernel and line are
        kept, so that cycle 1's solve of the BSE that L^(1) solved reads the same one."""
        from src.SingleReference.HedinCycles.matsubara.tangents import run_ranges, shared_or_private, weighted_pairs
        for kept_G, coefficients, vertex in self._pair_vertices:
            if kept_G is G and coefficients == K.coefficients:
                return vertex
        ctx = self.ctx
        g, N, naux = ctx.grids, ctx.N, ctx.naux
        F = np.stack([G.model_pair_weights(m).reshape(N * N) for m in range(g.m_boson + 1)])
        keep = np.zeros(N * N, dtype=bool)
        for f in F:
            keep[weighted_pairs(f)] = True
        P = np.flatnonzero(lockstep(keep))                     # the pairs of rank 0: the shapes of S follow from them
        parts = [np.arange(len(P))]
        if ctx.pair_blocks is not None:
            where = np.zeros(N * N, dtype=bool)
            parts = []
            for block in ctx.pair_blocks:
                where[:] = False
                where[block] = True
                parts.append(np.flatnonzero(where[P]))
            parts = [p for p in parts if len(p)]
        KP = np.ascontiguousarray(K.static_matrix()[:, P])
        blocks = [(p, KP[np.ix_(P[p], p)]) for p in parts]
        rhs = ctx.B.reshape(naux, N * N)[:, P].T
        F = F[:, P]
        comm, size, rank = self.run_comm()
        shares = [contiguous_block(len(F), r, size) for r in range(size)]
        first, end = shares[rank]
        S = shared_or_private(self, end - first)((len(F), len(P), naux), dtype=complex)

        def solve(i0, i1):
            for i in range(first + i0, first + i1):
                f = F[i]
                for p, Kp in blocks:
                    M = -f[p][:, None] * Kp
                    M[np.diag_indices(len(p))] += 1
                    S[i][p] = np.linalg.solve(M, f[p][:, None] * rhs[p])

        with distributed(None) if size > 1 else contextlib.nullcontext():
            run_ranges(self, solve, end - first, lambda i: f'the start\'s vertex at boson frequency {first + i}')
        if size > 1:
            allgather_ranges(S.view(np.float64), [[(a, b)] if b > a else [] for a, b in shares], comm)
        vertex = PairVertex(KP, P, S, (2 * g.m_boson + 1, naux, N, N))
        self._pair_vertices = [(G, K.coefficients, vertex)]
        return vertex

    def _solve_vertex_dynamic(self, G, K, source=None):
        """Gamma^Q = B^Q + x^Q with x = K G (B + x) G (Kernel.apply), solved by GMRES for every source and
        transfer at once. x has a static part on the boson grid and a part on the vertex box, so beyond the
        transfer box the vertex is static. A solve above Numerics.hedin.bse_tol after its bse_max_iter
        iterations keeps its result and raises the flag 'hedin_bse_not_converged'. source as in solve_vertex."""
        ctx, g = self.ctx, self.grids
        N, naux = ctx.N, ctx.naux
        s_shape = (len(g.boson_m), naux, N, N)
        d_shape = (len(g.vertex_m), naux, 2 * g.n_vertex, N, N)
        ns = int(np.prod(s_shape))
        bare_vertex = ctx.B if source is None else source

        def three_point(v, bare):
            static = v[:ns].reshape(s_shape) + (bare_vertex[None] if bare else 0)
            return ThreePoint(ctx, False, static, v[ns:].reshape(d_shape))

        def flat(t):
            out = np.zeros(ns + int(np.prod(d_shape)), dtype=complex)
            if t is not None and t.static is not None:
                out[:ns] = t.static.ravel()
            if t is not None and t.dyn is not None:
                out[ns:] = t.dyn.ravel()
            return out

        size = ns + int(np.prod(d_shape))
        rhs = flat(K.apply(three_point(np.zeros(size, dtype=complex), bare=True)))
        x = self.bse_gmres(lambda v: v - flat(K.apply(three_point(v, bare=False))), rhs,
                           'the BSE of a kernel at fixed form')
        if source is not None:
            sol = three_point(x, bare=True)
            return ThreePoint(ctx, False, sol.static, sol.dyn, ('spin_vertex', G, K))
        sol = three_point(x, bare=False)
        return ThreePoint(ctx, True, sol.static, sol.dyn, ('solve_vertex', G, K))

    def bse_gmres(self, matvec, rhs, what):
        """The solution of matvec(x) = rhs by GMRES to the relative residual Numerics.hedin.bse_tol in at most its
        bse_max_iter iterations, restarted every HEDIN_BSE_RESTART. A solve that stops short keeps its result and
        raises the flag 'hedin_bse_not_converged', naming `what` was solved (the BSE of a kernel at fixed form, and
        from cycle 3 on its tangent, Tangents._kernel_solve)."""
        hedin = self.numerics.hedin
        size = len(rhs)
        A = LinearOperator((size, size), dtype=complex, matvec=matvec)
        # scipy counts maxiter in restart cycles: bse_max_iter counts the inner iterations, so whole
        # cycles of HEDIN_BSE_RESTART first and the remainder as one shorter cycle from where they stopped
        restart = min(HEDIN_BSE_RESTART, hedin.bse_max_iter)
        cycles, rest = divmod(hedin.bse_max_iter, restart)
        x, info = gmres(A, rhs, rtol=hedin.bse_tol, atol=0.0, restart=restart, maxiter=cycles)
        if info != 0 and rest:
            x, info = gmres(A, rhs, x0=x, rtol=hedin.bse_tol, atol=0.0, restart=rest, maxiter=1)
        if info != 0:
            residual = np.linalg.norm(A.matvec(x) - rhs) / np.linalg.norm(rhs)
            flag('hedin_bse_not_converged',
                 f'{what} stopped at the relative residual {residual:.1e} (tolerance {hedin.bse_tol:.0e})',
                 HedinBSEWarning)
        return x

    def solve_l(self, G, K):
        vertex = self.solve_vertex(G, K)
        return Legs(G, vertex, ('solve_l', G, K))

    def vertex_legs(self, G, vertex):
        return Legs(G, vertex, ('vertex_legs', G, vertex))

    def apply_kernel(self, K, L):
        if not K.is_static:
            ctx, g = self.ctx, self.grids
            v = L.vertex
            Y = ThreePoint(ctx, False, np.stack([v.static_at(m) for m in g.boson_m]), v.dyn)
            X = K.apply(Y)
            if X is None:
                X = ThreePoint(ctx, False, np.zeros((len(g.boson_m), ctx.naux, ctx.N, ctx.N), dtype=complex))
            return ThreePoint(ctx, False, X.static, X.dyn, ('apply_kernel', K, L))
        ctx, v = self.ctx, L.vertex
        if (isinstance(v.static, PairVertex) and v.static.bare is None and v.recipe[0] == 'solve_vertex'
                and v.recipe[1] is L.line and v.recipe[2] is K):
            # K L at the fixed point of the BSE that made L's vertex with this K is the vertex's own correction
            return ThreePoint(ctx, False, v.static, None, ('apply_kernel', K, L))
        static = np.stack([K.static_apply(L.pair_density(m)) for m in ctx.grids.boson_m])
        return ThreePoint(ctx, False, static, None, ('apply_kernel', K, L))

    # ------------------------------------------------------------------------- bosons
    def polarizability(self, G, vertex, factors=None):
        """P_PQ(Omega_m) = s (1/beta) sum_nu Tr[F^P G(nu + Omega_m) Gamma^Q(nu; Omega_m) G(nu)], s = ctx.spin, with F
        the Coulomb factors B, or `factors` (N_aux, N, N) at the density end (spin_response closes with the spin's)."""
        ctx = self.ctx
        legs = Legs(G, vertex)
        F = ctx.B if factors is None else factors
        Bt = F.transpose(0, 2, 1).reshape(ctx.naux, -1)                           # F^P_ba over the pair (a, b)
        data = ctx.spin * np.stack([Bt @ legs.pair_density(m).reshape(ctx.naux, -1).T for m in ctx.grids.boson_m])
        return Boson(ctx, 'P', data, ('polarizability', G, vertex))

    def linearized_pair_density(self, vertex, d_sigma, legs, m):
        """For each source Q, (N_aux, N, N): the density response at Omega_m of the linearized line
        G_lin = G^(0) + G^(0) dSigma G^(0) (the line whose density hartree='linearized' takes), with dSigma =
        Sigma^(n-1) - Sigma^(0), to the potential an SG-Gamma/W vertex refers to,

            (1/beta) sum_nu [G^(0)(nu+Omega) Gamma^Q(nu; Omega) G^(0)(nu)
                             + sum_R (A(nu+Omega) X^R G^(0)(nu) + G^(0)(nu+Omega) X^R A(nu)) [(1 + D)^-1]_RQ],

        with A = G^(0) dSigma G^(0), X^R the start's vertex of the legs (G^(0) X G^(0) is the start line's response
        to the start's potential), and (1 + D)^-1 the lag factor of the vertex (sg_vertex). Since Gamma^(n) is
        X + the tangent of dSigma along the map, taken through the same factor, this is the derivative of
        rho_lin = rho^(0) + (1/beta) sum_nu G^(0) dSigma G^(0) with respect to that potential. The static part of
        dSigma is summed over every frequency exactly (triangle_weights on the start's levels), its
        frequency-dependent part over the fermion grid."""
        from src.SingleReference.HedinCycles.matsubara.tangents import triangle_weights
        ctx, g, G0 = self.ctx, self.grids, self.line0
        out = Legs(G0, vertex).pair_density(m)
        V, x = G0.V, G0.x
        Xe = np.einsum('ia,Rij,jb->Rab', V.conj(), legs.vertex.static_at(m), V)
        S = V.conj().T @ np.asarray(d_sigma.static) @ V
        one, zero = np.array([m]), np.array([0])
        K1 = S[:, :, None] * triangle_weights(G0, (one, one, zero))[0]      # G_a(nu+O) S_ac G_c(nu+O) . G_b(nu)
        K2 = triangle_weights(G0, (one, zero, zero))[0] * S[None, :, :]     # G_a(nu+O) . G_c(nu) S_cb G_b(nu)
        if d_sigma.dyn is not None:
            n = g.fermion_n

            def line(k):
                return 1.0 / (1j * g.nu(k)[:, None] - x[None, :])
            Sd = np.einsum('ia,nij,jb->nab', V.conj(), d_sigma.dyn, V)
            A = line(n)[:, :, None] * Sd * line(n)[:, None, :]
            K1 = K1 + np.einsum('nac,nb->acb', A, line(n - m)) / g.beta
            K2 = K2 + np.einsum('na,ncb->acb', line(n + m), A) / g.beta
        T = np.einsum('acb,Rcb->Rab', K1, Xe) + np.einsum('acb,Rac->Rab', K2, Xe)
        T = np.einsum('ia,Rab,jb->Rij', V, T, V.conj())
        if vertex.recipe[0] == 'sg_vertex':
            D = np.swapaxes(vertex.recipe[2].coeff, 1, 2)[g.boson_index(m)]
            T = np.einsum('Rpq,RQ->Qpq', T, np.linalg.inv(np.eye(ctx.naux) + D))
        return out + T

    def linearized_polarizability(self, vertex, d_sigma, legs):
        """P_lin^(n): the polarizability of the linearized line G^(0) + G^(0) dSigma G^(0), the response of its
        density to the potential the SG-Gamma/W vertex refers to (linearized_pair_density), in the Coulomb
        factors as polarizability gives P^(n). It equals P^(n) through first order in dSigma, and it conserves
        charge where dSigma is Phi-derivable in G^(0) (cycle 2 from 'H'). run_cycles' screening='linearized'."""
        ctx = self.ctx
        Bt = ctx.B.transpose(0, 2, 1).reshape(ctx.naux, -1)                       # B^P_ba over the pair (a, b)
        data = ctx.spin * np.stack([Bt @ self.linearized_pair_density(vertex, d_sigma, legs, m).reshape(ctx.naux, -1).T
                                    for m in ctx.grids.boson_m])
        return Boson(ctx, 'P', data, ('linearized_polarizability', vertex, d_sigma, legs))

    def screen(self, P):
        naux = self.ctx.naux
        data = np.linalg.inv(np.eye(naux)[None] - P.data)
        return Boson(self.ctx, 'M', data, ('screen', P))

    def density_response(self, hist, n):
        """chi^(n)(i Omega_m), the density response of cycle n of a run in the Coulomb factors: the response that
        screens Sigma^(n), a Boson of kind 'chi', (2 m_boson + 1, N_aux, N_aux), indexed [P, Q] with P the density
        end and Q the source, in the convention of the polarizability (W = v + v chi v, so chi = M - 1 in the
        whitened factors, negative at Omega = 0). For a closed shell it is the singlet channel. It is read from what
        cycle n built, with nothing solved again:

        - the Gamma/W route: chi^(n) = P^(n) (1 - P^(n))^-1 = M - 1, from the W^(n) its self-energy holds, computed as
          M P^(n) (M = (1 - P^(n))^-1 the screening W^(n) holds, P^(n) the polarizability it screens). M - 1 equals it
          but cancels the identity, which leaves rounding of order 1e-15 of M in every element: a relative error up
          to 5e-6 in the weakest diagonal elements (MgO/6-31G from (HF), whose weakest lies at 1.8e-11 of the
          largest), which the excitations' AAA fit, scaling each element to its own size, chases as structure.
        - the I/L route: L^(n) closed with the factors as polarizability closes legs, the legs cycle n solved for
          cycle 1 and the cycle-based schemes, and for SG-I/L from cycle 2 on L^(n) = (delta G^(n-1) / delta G^(0))
          L^(1) = G^(n-1) [Gamma^(1) + delta Sigma^(n-1) - delta Sigma^(0)] G^(n-1), the line's tangent along the map
          seeded with the start's L^(1) (delta Sigma^(n-1) is the tangent along the map that cycle n took, and
          delta Sigma^(0) the start's, a static one). Where G^(n-1) is not the Dyson line of exactly
          Sigma^(n-1) - Sigma^(0) the tangent engine takes that line's tangent itself.

        Every route reads the closure term of Sigma^(n) (sigma_gw or sigma_il), the one such term among its sums,
        so it serves other_hartree's histories too, whose cycle 2 shares its screening with the run they come
        from. Refused: n outside 1 .. the run's cycles, a self-energy without one closure term, a Gamma/W closure
        term whose screening was not built by screen, and the last cycle of a run with targets, whose tangent along the
        map holds the target columns alone (its cycle 1 is that of the run without them)."""
        closure = self._closure(hist, n, 'density_response')
        ctx = self.ctx
        if closure.recipe[0] == 'sigma_gw':
            W = closure.recipe[2]
            if W.recipe[0] != 'screen':
                raise ValueError(f'density_response: the screening of cycle {n} was not built by screen, so its '
                                 f'polarizability is not at hand')
            return Boson(ctx, 'chi', W.data @ W.recipe[1].data, ('density_response', hist, n))
        G, X = closure.recipe[1], closure.recipe[2]
        if X.recipe[0] == 'apply_kernel':
            legs = X.recipe[2]
            P = self.polarizability(legs.line, legs.vertex)
            return Boson(ctx, 'chi', P.data, ('density_response', hist, n))
        if X.cols is not None:
            raise ValueError(f'density_response: cycle {n} of this run holds its tangent along the map in the target '
                             f'columns {[int(q) for q in X.cols]} alone, and the response reads every column: run the '
                             f'cycles without targets')
        vertex = self._map_vertex(hist, G, X.recipe[1], X, X.recipe[2])
        P = self.polarizability(G, vertex)
        return Boson(ctx, 'chi', P.data, ('density_response', hist, n))

    def spin_response(self, hist, n):
        """chi_s^(n)(i Omega_m), the spin-density response of cycle n of a run in spin orbitals, a Boson of kind
        'chi_spin' (2 m_boson + 1, N_aux, N_aux), indexed [P, Q] as density_response: the response of the spin density
        s^P = sum_pq F^P_pq rho_pq to a source coupled to s^Q, with F the spin_factors. For a closed shell it is the
        triplet channel. On both routes chi_s^(n) is the vertex of cycle n solved again with the source F^Q in place
        of B^Q, with the kernels and tangents that cycle n used, on cycle n's legs and closed with F at the density end
        (polarizability):

        - a solved vertex (cycle 1 of every scheme, every cycle of the cycle-based schemes): the same kernel at the
          same line.
        - SG-Gamma/W from cycle 2 on: F^Q + sum_R Lambda_s^R [(1 + D_s)^-1]_RQ (sg_vertex), with Lambda_s and
          Lambda_H,s the tangents of its two pieces along the start's spin legs G^(0) Gamma_s^(1) G^(0), and D_s
          their Hartree coefficients.
        - SG-I/L from cycle 2 on: L_s^(n) = (delta G^(n-1) / delta G^(0)) L_s^(1), as density_response with the
          start's spin legs L_s^(1) in place of L^(1).

        The I/L route solves with the whole kernel, its Hartree term included, so the coupling of the spin and
        charge densities through the Coulomb interaction v is in its response. The Gamma/W route's vertex holds
        Hedin's kernel, without the Hartree term, and W screens the charge channel alone, so this route gives the
        proper part P_ss of the spin response. That is chi_s^(n) for a spin-symmetric start (its Fock matrix the same
        in both spin blocks, as for every closed shell): v couples to the total density alone, the total density does
        not respond to a spin source, and every Hartree term (D_s too) vanishes on a direction odd in the spin. A
        spin-polarized start (an open shell from (HF)) couples the channels, chi_s = P_ss + P_sc v (1 - P_cc v)^-1 P_cs
        with P_ss, P_sc, P_cs and P_cc the spin (s) and charge (c) blocks of the proper response, so the Gamma/W
        route refuses it.

        Refused: a closed shell in spatial orbitals (spin_factors), n outside 1 .. the run's cycles, a self-energy
        without one closure term, a run on the Gamma/W route from a start whose Fock matrix F has an element of
        F_uu - F_dd or F_ud above HEDIN_SPIN_SYMMETRY_TOL (u the up block, d the down block), and an SG-Gamma/W run
        with screening='linearized'."""
        F = self.spin_factors()
        closure = self._closure(hist, n, 'spin_response')
        ctx, recipe = self.ctx, ('spin_response', hist, n)
        if closure.recipe[0] == 'sigma_gw':
            asymmetry = self._spin_asymmetry()
            if asymmetry > HEDIN_SPIN_SYMMETRY_TOL:
                raise ValueError(f'spin_response on the Gamma/W route needs a spin-symmetric start: the up and down '
                                 f'blocks of this start\'s Fock matrix differ by up to {asymmetry:.2e} Ha, so its spin '
                                 f'and charge responses couple through the Coulomb interaction, which this route\'s '
                                 f'vertex leaves out (an I/L scheme holds it)')
            G, vertex = closure.recipe[1], closure.recipe[3]
            if vertex.recipe[0] == 'solve_vertex':
                spin = self.solve_vertex(vertex.recipe[1], vertex.recipe[2], source=F)
            else:                                                  # SG-Gamma/W from cycle 2 on
                if getattr(hist, 'screening', 'line') != 'line':
                    raise ValueError("spin_response takes SG-Gamma/W runs with screening='line'")
                lam, lam_h = vertex.recipe[1], vertex.recipe[2]
                legs = self._spin_legs(lam.recipe[2], F)
                lam_s, lam_h_s = self.along_maps([lam.recipe[1], lam_h.recipe[1]], legs)
                spin = self.sg_vertex(lam_s, lam_h_s, source=F)
            return Boson(ctx, 'chi_spin', self.polarizability(G, spin, F).data, recipe)
        G, X = closure.recipe[1], closure.recipe[2]
        if X.recipe[0] == 'apply_kernel':
            legs = X.recipe[2]
            spin = self.solve_vertex(legs.line, legs.vertex.recipe[2], source=F)
            return Boson(ctx, 'chi_spin', self.polarizability(legs.line, spin, F).data, recipe)
        legs = self._spin_legs(X.recipe[2], F)
        spin = self._map_vertex(hist, G, X.recipe[1], self.along_map(X.recipe[1], legs), legs)
        return Boson(ctx, 'chi_spin', self.polarizability(G, spin, F).data, recipe)

    def spin_factors(self):
        """The factors of the spin density in the start's orbitals, F^P = S B^P (N_aux, N, N), with S = C^T sigma C,
        sigma the spin of the system's orbitals (+1 on the up block, -1 on the down block, systems.py) and C the
        start's orbitals, so that sum_pq F^P_pq rho_pq is the spin density sum_pq B^P_pq (rho_up - rho_down)_pq of
        the system's factors. sigma commutes with every B^P (the same factors in both blocks), so S B^P = B^P S,
        also for factors that Numerics.hedin.factor_cut rotated. Refused for a closed shell in spatial orbitals
        (spin = 2), whose objects hold the singlet channel alone."""
        if self.ctx.spin != 1:
            raise ValueError('the spin response needs spin orbitals (a System with spin = 1): a closed shell in '
                             'spatial orbitals holds the singlet channel alone')
        half = self.system.h.shape[0] // 2
        sigma = np.r_[np.ones(half), -np.ones(half)]
        C = self.start.C
        S = C.conj().T @ (sigma[:, None] * C)
        return np.einsum('pr,Prq->Ppq', S, self.ctx.B)

    def _spin_asymmetry(self):
        """max(|F_uu - F_dd|, |F_ud|) (Ha) of the start's Fock matrix F in the system's spin orbitals, with u the up
        and d the down block (systems.py): zero for a spin-symmetric start, the exchange splitting of the two blocks
        for a spin-polarized one (an open shell from (HF))."""
        F = self.start.F
        half = F.shape[0] // 2
        return float(max(np.abs(F[:half, :half] - F[half:, half:]).max(), np.abs(F[:half, half:]).max()))

    def _spin_legs(self, legs, F):
        """The start's legs G^(0) Gamma^(1) G^(0) with their vertex solved again for the spin source F: the same
        kernel at the start line."""
        v = legs.vertex
        if v.recipe[0] != 'solve_vertex':
            raise ValueError(f"the start's legs hold a vertex of {v.recipe[0]!r}, where spin_response solves one again")
        return Legs(legs.line, self.solve_vertex(v.recipe[1], v.recipe[2], source=F), ('spin_legs', legs))

    def _closure(self, hist, n, what):
        """The closure term of Sigma^(n) (sigma_gw or sigma_il), the one such term among its sums."""
        cycles = len(hist.sigmas) - 1
        if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or not 1 <= n <= cycles:
            raise ValueError(f'{what} takes a cycle 1 .. {cycles} of this run, got {n!r}')
        closures, todo = [], [hist.sigmas[n]]
        while todo:
            obj = todo.pop()
            op = obj.recipe[0]
            if op in ('add', 'sub', 'neg'):
                todo.extend(obj.recipe[1:])
            elif op in ('sigma_gw', 'sigma_il'):
                closures.append(obj)
        if len(closures) != 1:
            raise ValueError(f'Sigma^({n}) of this run holds {len(closures)} closure terms (sigma_gw or sigma_il), '
                             f'where {what} reads one')
        closure = closures[0]
        if closure.recipe[0] == 'sigma_il' and closure.recipe[2].recipe[0] not in ('apply_kernel', 'along_map'):
            raise ValueError(f'the I/L closure of Sigma^({n}) holds {closure.recipe[2].recipe[0]!r}, where {what} '
                             f'reads solved legs or a tangent along the map')
        return closure

    def _map_vertex(self, hist, G, sigma, tangent, legs):
        """The vertex of SG-I/L's L^(n) = (delta G^(n-1) / delta G^(0)) . legs on the line G = G^(n-1):
        Gamma^(1) + delta Sigma^(n-1) - delta Sigma^(0), with Gamma^(1) the legs' vertex, delta Sigma^(n-1) =
        tangent (sigma's tangent along the legs) and delta Sigma^(0) the start's, where G is the Dyson line of
        exactly sigma - Sigma^(0), and the tangent engine's own tangent of G otherwise."""
        ctx, g = self.ctx, self.grids
        v1 = legs.vertex
        Y = ThreePoint(ctx, False, np.stack([v1.static_at(m) for m in g.boson_m]), v1.dyn)
        d_sigma = G.recipe[1] if G.recipe[0] == 'dyson' else None
        if (d_sigma is not None and d_sigma.recipe[0] == 'sub' and d_sigma.recipe[1] is sigma
                and d_sigma.recipe[2] is hist.sigmas[0]):
            X0 = self.along_map(hist.sigmas[0], legs)
            static = Y.static.copy()
            for part, sign in ((tangent, 1.0), (X0, -1.0)):
                if part.static is not None:
                    static += sign * part.static
            dyn = tangent.dyn
            if X0.dyn is not None:
                dyn = -X0.dyn if dyn is None else dyn - X0.dyn
            if Y.dyn is not None:
                dyn = Y.dyn if dyn is None else Y.dyn + dyn
            return ThreePoint(ctx, False, static, dyn)
        from src.SingleReference.HedinCycles.matsubara.tangents import Seed, Tangents
        engine = Tangents(self, Seed(self.line0, Y))
        t = engine(G)
        engine.release()
        return t.Y

    # -------------------------------------------------------------------- self-energies
    def tail_weights(self, G, n, M, M_lo=None, sides=(True, True)):
        """T(nu)_rs = (1/beta) sum over m > M and m < -M_lo (M_lo = M by default) of
        G(nu + Omega_m)_rs / (i Omega_m) at the fermionic indices n, with G replaced by its model line and
        the sums done exactly: for a model level x, z = i nu - x and c = beta z / (2 pi i),

            (1/beta) sum_{m > M} 1 / ((i Omega_m + z) i Omega_m) = [psi(M + 1 + c) - psi(M + 1)] / (2 pi i z),
            (1/beta) sum_{m < -M'} 1 / ((i Omega_m + z) i Omega_m) = [psi(M' + 1) - psi(M' + 1 - c)] / (2 pi i z).

        sides (upper, lower) keeps the sum over m > M, the sum over m < -M_lo, or both (tangents.end_tails)."""
        g = self.ctx.grids
        M_lo = M if M_lo is None else M_lo
        z = 1j * g.nu(np.asarray(n))[:, None] - G.x[None, :]
        c = g.beta * z / (2j * np.pi)
        if sides == (True, True):
            t = (psi(M + 1 + c) - psi(M + 1) + psi(M_lo + 1) - psi(M_lo + 1 - c)) / (2j * np.pi * z)
        else:
            t = (((psi(M + 1 + c) - psi(M + 1)) if sides[0] else 0)
                 + ((psi(M_lo + 1) - psi(M_lo + 1 - c)) if sides[1] else 0)) / (2j * np.pi * z)
        return (G.V[None] * t[:, None, :]) @ G.V.conj().T

    def tail_pair_weights(self, G, n, m, M):
        """D[n, a, b] = (1/beta) sum over |w| > M of 1 / ((i nu_n + i Omega_m + i w - x_a)(i nu_n + i w - x_b) i w)
        for the model levels x of G: the tail of a line perturbed at the transfer Omega_m, in the model's
        eigenbasis. By partial fractions it is minus the divided difference of the one-line weight
        t(z) = (1/beta) sum_{|w| > M} 1 / ((i w + z) i w) at z_a = i (nu + Omega) - x_a and z_b = i nu - x_b,
        with t'(z) where they meet."""
        g = self.ctx.grids
        nu = g.nu(np.asarray(n))
        za = 1j * (nu + g.omega(m))[:, None, None] - G.x[None, :, None]
        zb = 1j * nu[:, None, None] - G.x[None, None, :]

        def t(z):
            c = g.beta * z / (2j * np.pi)
            return (psi(M + 1 + c) - psi(M + 1 - c)) / (2j * np.pi * z)

        def dt(z):
            c = g.beta * z / (2j * np.pi)
            dpsi = (trigamma(M + 1 + c) + trigamma(M + 1 - c)) * g.beta / (2j * np.pi)
            return dpsi / (2j * np.pi * z) - t(z) / z

        za, zb = np.broadcast_arrays(za, zb)
        near = np.abs(za - zb) < HEDIN_CONFLUENT
        with np.errstate(divide='ignore', invalid='ignore'):
            out = -(t(za) - t(zb)) / (za - zb)
        out[near] = -dt(za[near])
        return out

    def _three_point_sigma(self, G, coupling, vertex):
        """-(1/beta) sum_Omega sum_Q [C^Q(Omega) G(nu + Omega) X^Q(nu; Omega)] on the fermion grid, for the
        coupling C^Q(Omega) = coupling(m) and the three-point X (its static part with or without the bare
        vertex as it is stored).

        The static part is summed over the boson grid and the frequency-dependent part over the transfer
        box, and each sum is completed by its tail. In a run that takes the closed boson sums (closed_sums) the static
        part's tail is the DLR tail: its summand fitted at nodes beyond the vertex box and summed over every transfer
        beyond the grid (dlr.final_weights), with the fit's held-out residual checked (dlr.TailResidual,
        'hedin_dlr_tail_fit'). Otherwise: The coupling and X side by side,
        Z(nu; Omega) = sum_Q C^Q(Omega) (x) X^Q(nu; Omega), with G(nu + Omega) to go between them, decays
        as Z_1(nu) / (i Omega). Z_1 is taken from the two ends, (i Omega Z(Omega) + i Omega' Z(Omega')) / 2
        at m = +-M, where the next order cancels, and the rest of the sum is tail_weights. The tail is
        linear in the summand at the two ends, so two routes whose summands agree at every transfer (the
        Gamma/W and I/L forms of one self-energy) agree with their tails too."""
        ctx, g = self.ctx, self.ctx.grids
        n = g.fermion_n
        box = slice(g.n_fermion - g.n_vertex, g.n_fermion + g.n_vertex)
        cols = vertex.cols               # an X in target columns gives the sums in those columns alone

        def static(m):
            return vertex.static_at(m) if vertex.bare else vertex.correction_at(m)

        has_static = vertex.bare or vertex.static is not None
        if has_static and vertex.dyn is None and vertex.box_sum is None and cols is None:
            from src.SingleReference.HedinCycles.matsubara.tangents import identity_basis
            if G.dyn is None and identity_basis(G):
                return self._diagonal_sigma(G, coupling, vertex, static)
        closed = self.closed_sums() if has_static else None
        W, at_node, check = None, {}, None
        if closed is not None:
            # the DLR tail: the line's sums beyond the grid as node weights, met by the summand at the tail's nodes
            W = dlr.final_weights(G, n, closed.tail)
            at_node = {int(v): p for p, v in enumerate(closed.tail.nodes)}
            check = dlr.TailResidual(closed.tail, ctx.N)
        if has_static:
            self.closed_sums_info['paths']['final sum: ' + ("today's tail" if closed is None else 'DLR tail')] += 1
        probes = None if check is None else self._task_zeros((len(g.boson_m), len(check.probes)))

        def add(i, out):
            m = int(g.boson_m[i])
            C, Gm, X = coupling(m), G.at(n + m), static(m)
            p = at_node.get(m)
            out -= apply_sandwich(sandwich(C, X), Gm if p is None else Gm + W[p])     # sum_Q C^Q G(nu + Omega) X^Q
            if probes is not None:
                probes[i] = check.probe(C, X, cols)
            d = None if vertex.box_sum is not None else vertex.dyn_at(m)
            if d is not None:
                out[box] -= ((C[:, None] @ Gm[box][None]) @ d).sum(axis=0)

        out = self._sum_transfers(len(g.boson_m), (len(n), ctx.N, ctx.N if cols is None else len(cols)), add)
        if vertex.box_sum is not None:         # the box part of an X that its line and the bare interaction already met
            if vertex.box_sum.line is not G:
                raise ValueError('the box part of this X was met by another line than the self-energy\'s')
            for row in vertex.box_sum.rows:
                out[box] -= row
        out = out / g.beta
        if check is not None:
            check.keep(probes, g.m_boson)
            self._check_tail(check)
        elif has_static:
            M = g.m_boson
            T = self.tail_weights(G, n, M)
            for s in (M, -M):
                out -= 0.5j * g.omega(s) * apply_sandwich(sandwich(coupling(s), static(s)), T)
        if vertex.dyn is not None:
            M = g.m_vertex
            T = self.tail_weights(G, g.vertex_n, M)
            for s in (M, -M):
                out[box] -= 0.5j * g.omega(s) * ((coupling(s)[:, None] @ T[None]) @ vertex.dyn_at(s)).sum(axis=0)
        if vertex.box_sum is not None:
            for s, end in zip((g.m_vertex, -g.m_vertex), vertex.box_sum.ends):
                out[box] -= 0.5j * g.omega(s) * end
        return out

    def _task_zeros(self, shape):
        """A zero array that the tasks of a final sum write (_sum_transfers), in shared memory where they are forked."""
        from src.SingleReference.HedinCycles.matsubara.tangents import shared_or_private
        return shared_or_private(self, FINAL_SUM_CHUNKS)(shape, dtype=complex)

    def _sum_transfers(self, count, shape, add):
        """The sum of `count` tasks' parts of a final sum, add(i, out) adding task i's to out (an array of `shape`): in
        FINAL_SUM_CHUNKS fixed ranges over the workers (tangents.run_ranges), each summed on its own and then added in
        order, so that the sum has the same bits for any number of workers. Every rank makes it, and the self-energy of
        the cycle then takes rank 0's numbers (agreed)."""
        from src.SingleReference.HedinCycles.matsubara.tangents import run_ranges
        chunks = min(FINAL_SUM_CHUNKS, count)
        ranges = np.linspace(0, count, chunks + 1).round().astype(int)
        parts = self._task_zeros((FINAL_SUM_CHUNKS,) + shape)

        def chunk(c0, c1):
            for c in range(c0, c1):
                for i in range(ranges[c], ranges[c + 1]):
                    add(i, parts[c])

        run_ranges(self, chunk, chunks, lambda c: f'parts {ranges[c]} to {ranges[c + 1] - 1} of a final sum')
        out = np.zeros(shape, dtype=complex)
        for part in parts[:chunks]:
            out += part
        return out

    def _check_tail(self, check):
        """Record the held-out residual of a final sum's DLR tail (dlr.TailResidual) and flag one above its bar."""
        g = self.grids
        residual = check.value(g.beta)
        info = self.closed_sums_info
        info['tail_residual'] = max(residual, info['tail_residual'] or 0.0)
        if residual > HEDIN_DLR_TAIL_FIT_TOL:
            flag('hedin_dlr_tail_fit', f'a final self-energy sum\'s DLR tail misses its held-out transfers by '
                 f'{residual:.2g} (HEDIN_DLR_TAIL_FIT_TOL = {HEDIN_DLR_TAIL_FIT_TOL:g}): its summand beyond the '
                 f'vertex box is not a pole sum in the window there (a fermion grid that ends below the boson '
                 f'grid, nu_max {g.nu(g.n_fermion - 1):.3g} Ha against omega_M {g.omega(g.m_boson):.3g} Ha, or a '
                 f'pole outside the window or off the real axis)', HedinClosedSumsWarning)

    def _diagonal_sigma(self, G, coupling, vertex, static):
        """_three_point_sigma for a static X on a line whose model is diagonal in the backend's basis and that has no
        self-energy (the start line): with G(nu)_rs = delta_rs g_r(nu) the summand meets the line through Z[r, p, q] =
        sum_Q C^Q_pr X^Q_rq alone, N_aux N^3 + n_f N^3 multiply-adds per transfer (n_f = 2 n_fermion) in place of (N_aux
        + n_f) N^4, with the same tails. A task is one |m| (_sum_transfers), and a PairVertex is read at m >= 0 alone,
        its other half by conjugation."""
        ctx, g = self.ctx, self.grids
        n, N, x, M = g.fermion_n, ctx.N, G.x, g.m_boson
        closed = self.closed_sums()
        W, at_node, check = None, {}, None
        if closed is not None:
            W = dlr.final_weights_diagonal(G, n, closed.tail)                         # (nodes, n_f, N)
            at_node = {int(v): p for p, v in enumerate(closed.tail.nodes)}
            check = dlr.TailResidual(closed.tail, N)
        self.closed_sums_info['paths']['final sum: ' + ("today's tail" if closed is None else 'DLR tail')] += 1
        half = isinstance(vertex.static, PairVertex)
        probes = None if check is None else self._task_zeros((2 * M + 1, len(check.probes)))
        T = None if closed is not None else self.tail_weights(G, n, M)[:, np.arange(N), np.arange(N)]      # (n_f, N)

        def meet(m, X, out):
            C = coupling(m)
            Z = np.matmul(C.transpose(2, 1, 0), X.transpose(1, 0, 2))                  # [r, p, q]
            line = 1.0 / (1j * g.nu(n + m)[:, None] - x[None, :])                       # (n_f, r)
            p = at_node.get(int(m))
            if p is not None:
                line = line + W[p]
            out -= (line @ Z.reshape(N, N * N)).reshape(out.shape) / g.beta
            if T is not None and abs(m) == M:
                out -= 0.5j * g.omega(m) * (T @ Z.reshape(N, N * N)).reshape(out.shape)
            if probes is not None:
                probes[m + M] = check.probe(C, X)

        def add(m, out):
            X = static(m)
            meet(m, X, out)
            if m > 0:
                meet(-m, X.conj() if half else static(-m), out)

        out = self._sum_transfers(M + 1, (len(n), N, N), add)
        if check is not None:
            check.keep(probes, M)
            self._check_tail(check)
        return out

    def screened_coupling(self, W, m):
        """C^Q(Omega_m) = sum_P (M - 1)(...) B^P, the screened part of W met by the vertex end Q, for the
        reading w_order: M_QP(Omega) for W(4,1) (the boson's outgoing end Q at the vertex, its incoming end
        P at the external point), M_PQ(-Omega) for W(1,4)."""
        eye = np.eye(self.ctx.naux)
        if self.w_order == '4,1':
            return np.einsum('QP,Ppq->Qpq', W.at(m) - eye, self.ctx.B)
        return np.einsum('PQ,Ppq->Qpq', W.at(-m) - eye, self.ctx.B)

    def sigma_gw(self, G, W, vertex):
        """-G W Gamma = Sigma_x[G] - G (W - v) Gamma - G v (Gamma - 1), with W read as w_order says."""
        ctx, B = self.ctx, self.ctx.B
        if vertex.box_sum is not None:
            raise ValueError('a vertex whose box part the bare interaction already met has none to give -G W Gamma')
        correlation = self._three_point_sigma(G, lambda m: self.screened_coupling(W, m), vertex)
        if vertex.static is not None or vertex.dyn is not None:
            bare_part = ThreePoint(ctx, False, vertex.static, vertex.dyn)
            correlation = correlation + self._three_point_sigma(G, lambda m: B, bare_part)
        x = self.sigma_x(G)
        return SelfEnergy(ctx, x.static, correlation, ('sigma_gw', G, W, vertex))

    def sigma_il(self, G, X):
        """-v G X: the I/L closure without its Hartree-Fock part. An X in target columns (ThreePoint.cols, the
        along-map result of a run with targets) gives the self-energy in those columns, with NaN in every other
        column, so that no later step can read them as numbers (run_cycles builds no Dyson line on it)."""
        dyn = self._three_point_sigma(G, lambda m: self.ctx.B, X)
        N = self.ctx.N
        if X.cols is not None:
            full = np.full(dyn.shape[:2] + (N,), np.nan, dtype=complex)
            full[..., X.cols] = dyn
            dyn = full
        return SelfEnergy(self.ctx, np.zeros((N, N)), dyn, ('sigma_il', G, X))

    # ------------------------------------------------------------------ along the map
    def along_map(self, X, legs, targets=None, line=None):
        """(delta X / delta G^(0)) . legs: the tangent of X with the start line perturbed along the legs' vertex
        (amputated: delta G^(0) = G^(0) Gamma_legs G^(0)), one source per Coulomb factor. targets: None, or the target
        columns (start orbitals) of a run with targets, in which alone the result is then made (tangents.Tangents with
        cols). line: with targets, None or the line G of the self-energy sigma_il(G, X) that reads the result X, which
        then meets X's part on the vertex box as it is made (BoxSum), so that it is never held."""
        return self.along_maps([X], legs, targets, line)[0]

    def along_maps(self, Xs, legs, targets=None, line=None):
        """along_map of each X in Xs with one tangent engine, which computes what they share once (SG-Gamma/W's Lambda
        and Lambda_H, both on Sigma^(2)'s tangent at cycle 3 without the lag), released when it is done. targets and
        line as in along_map."""
        from src.SingleReference.HedinCycles.matsubara.tangents import LineTangent, Seed, Tangents
        if legs.line is not self.line0:
            raise ValueError('the legs of the derivative along the map must sit on the start line')
        g = self.grids
        v = legs.vertex
        if isinstance(v.static, PairVertex) and v.static.bare is None:       # the start's vertex of a run with targets
            static = v.static.with_bare(self.ctx.B) if v.bare else v.static
        else:
            static = np.stack([v.static_at(m) for m in g.boson_m])
        Y = ThreePoint(self.ctx, False, static, v.dyn)
        engine = Tangents(self, Seed(self.line0, Y), cols=targets, closing=line)
        nt = None if engine.cols is None else len(engine.cols)
        if nt != self._model_targets:
            # the memory model follows the engine's columns, so that transfer_workers sizes its workers by them
            self._model_targets, self._transfer_workers = nt, None
        out = []
        for X in Xs:
            t = engine(X)
            if not isinstance(t, LineTangent):
                if t is None:
                    N, naux = self.ctx.N, self.ctx.naux
                    nq = N if engine.cols is None else len(engine.cols)
                    t = ThreePoint(self.ctx, False, np.zeros((len(g.boson_m), naux, N, nq), dtype=complex),
                                   cols=engine.cols)
                    t.coeff = np.zeros((len(g.boson_m), naux, naux), dtype=complex)
                # differentiated at cycle 3 through Tangents._along_map (R6), and not beyond
                t.recipe = ('along_map', X, legs)
            out.append(t)
        engine.release()
        return out

    # ---------------------------------------------------------------------- diagnostics
    def cycle_diagnostics(self, hist, n):
        """TEST_PLAN's per-cycle diagnostics of cycle n of a run (section 8, reported and not asserted): a dict
        of named numbers, each the worst over its grid, read from the run without changing it.

        excess_charge   tr rho(G^(n)) minus the electron count. The Dyson lines keep the start's mu and need
                        not conserve the particle number (H2/STO-3G from 'H': +0.019 at cycle 1).
        mu_distance     the distance (Ha) of the line's model level nearest the chemical potential, the
                        start's for n = 0 ('hedin_line_near_mu' when a cycle's comes too near).
        hartree_charge  the same for the density that cycle n's Hartree term is built on (n >= 1): the
                        excess charge of G^(n-1), or with hartree='linearized' that of its linearized density.
        sigma_change    max |Sigma^(n) - Sigma^(n-1)| over the fermion grid (n >= 1).
        dyson_min       the smallest singular value of 1 - G^(0) (Sigma^(n) - Sigma^(0)) over the fermion grid
                        (n >= 1), the distance of the cycle's Dyson equation from singular.
        screening_min   the smallest |eigenvalue| of 1 - P^(n)(Omega) over the boson grid, where the run keeps
                        W^(n) (SG-Gamma/W from cycle 2).
        hartree_feedback_min  the smallest |eigenvalue| of 1 + Lambda_H over the boson grid, the Hartree-feedback
                        factor that SG-Gamma/W's vertex inverts (from cycle 2, and 1 at cycle 2 with the lag,
                        where Lambda_H vanishes). TEST_PLAN's chain-rule factor, the smallest eigenvalue of
                        dG^(n-1)/dG^(0), which vanishes where the map from G^(0) to G^(n-1) folds, is not logged.
        bubble_charge   the largest charge tr(G^(n-1) Gamma^Q G^(n-1)) that a source Q induces at Omega_m,
                        m = 1, 2, 4, 8 (inside the boson grid), where the run keeps Gamma^(n) (SG-Gamma/W from
                        cycle 2), and with screening='linearized' the charge of the linearized line's response
                        that builds its screening. A bubble that conserves charge has none.
        start_bse_min   (n = 0) the smallest |eigenvalue| of 1 - K chi(0) for the start's two BSEs, as the pair
                        (I/L with the Hartree term and the start's exchange, Gamma/W with the start's exchange
                        alone, 1 from 'H'),
                        dense in pair space and None above HEDIN_DIAGNOSTICS_MAX_N orbitals. In spin orbitals
                        it holds every spin channel, for a closed shell in spatial orbitals the singlet.
        start_bse_min_triplet  (n = 0, spatial orbitals) the same in the triplet channel, where the Hartree
                        term drops out: the minimum of the two is the spin-orbital start_bse_min.
        start_bse_lowest, start_bse_lowest_triplet  (n = 0) the smallest real part of the same eigenvalues, as the
                        pair: 1 without interaction, and negative where the start's static response has passed an
                        instability (the eigenvalue crossed 0), which start_bse_min, a modulus, cannot show. The
                        Hubbard dimer's RHF triplet: +0.50 at U = t and -0.50 at U = 3t (beta = 10/t), where
                        start_bse_min_triplet reads 0.50 both times. MgO/6-31G from 'HF' (the IP benchmark's
                        active space, whose singlet TDHF Casida problem has omega^2 = -4.0e-4 Ha^2 in the FCI
                        split): -0.032 for the I/L BSE and -0.66 in the triplet channel, against +0.30 to +0.48 on
                        NaCl and H2O in 6-31G.
        closed_sums, stepb_fit, dlr_tail_residual  (n = 0, only where Numerics.hedin.closed_boson_sums is on, so that a
                        run with the switch off reports today's keys) whether the run took the closed boson sums
                        (closed_sums), step B's grid check on this backend's grid (the largest relative error of its
                        test columns, dlr.stepb_fit, None where the sums were not built), and the largest held-out
                        residual of the run's final sums' DLR tail (dlr.TailResidual, None without them).
        pair_blocks, pair_work_ratio, irreps_dropped  (n = 0, only where the start's orbitals carry irreps, so that a
                        system without them reports today's keys) the number of orbital pairs in each pair irrep
                        (Context.pair_blocks, None for one block), the vertex solve's work ratio N^4 / sum_G n_G^2
                        over them, and the largest element of the start's Fock matrix between irreps that its
                        eigh by irrep left out, relative to its largest.

        targets         (a cycle with targets, run_cycles' targets, which has no Dyson line) the target columns, with
                        sigma_change over those columns alone and hartree_charge: the other keys need G^(n) or every
                        column of Sigma^(n).

        The BSE of a kernel at fixed form (the cycle-based schemes) is solved by GMRES, and its spectrum is not
        formed."""
        from src.SingleReference.HedinCycles.schemes import start_level
        ctx, g = self.ctx, self.grids
        G = hist.lines[n]
        s = ctx.spin
        targets = getattr(hist, 'targets', None)
        if targets is not None and G is None:
            # a cycle with targets (run_cycles' targets): no Dyson line, and its self-energy in the target columns alone
            cols = list(targets)
            out = {'targets': cols,
                   'sigma_change': float(np.abs((hist.sigmas[n].at_grid() - hist.sigmas[n - 1].at_grid())[..., cols])
                                         .max())}
            if n < len(hist.hartree_lines):
                out['hartree_charge'] = float(s * np.trace(hist.hartree_lines[n].density()).real - self.system.nelec)
            return out
        out = {'excess_charge': float(s * np.trace(G.density()).real - self.system.nelec),
               'mu_distance': float(np.abs(G.x).min())}
        if n == 0:
            S0 = start_level(self, self.start_name)
            out['start_bse_min'], out['start_bse_lowest'] = self._start_bse_spectrum(S0)
            if s == 2:
                out['start_bse_min_triplet'], out['start_bse_lowest_triplet'] = self._start_bse_spectrum(S0, True)
            if self.numerics.hedin.closed_boson_sums:
                info = self.closed_sums_info
                out['closed_sums'] = self.closed_sums() is not None
                out['stepb_fit'], out['dlr_tail_residual'] = info.get('stepb_fit'), info['tail_residual']
            if ctx.irreps is not None:
                sizes = None if ctx.pair_blocks is None else [len(p) for p in ctx.pair_blocks]
                out['pair_blocks'] = sizes
                out['pair_work_ratio'] = 1.0 if sizes is None else float(ctx.N ** 4 / sum(n * n for n in sizes))
                out['irreps_dropped'] = self.start.irreps_dropped
            return out
        out['sigma_change'] = float(np.abs(hist.sigmas[n].at_grid() - hist.sigmas[n - 1].at_grid()).max())
        if n < len(hist.hartree_lines):
            out['hartree_charge'] = float(s * np.trace(hist.hartree_lines[n].density()).real - self.system.nelec)
        d_sigma = (hist.sigmas[n] - hist.sigmas[0]).at_grid()
        D = np.eye(ctx.N)[None] - self.line0.at(g.fermion_n) @ d_sigma
        out['dyson_min'] = float(np.linalg.svd(D, compute_uv=False).min())
        W = hist.screened[n] if n < len(hist.screened) else None
        if W is not None:
            out['screening_min'] = float(min(np.abs(np.linalg.eigvals(np.linalg.inv(M))).min() for M in W.data))
        vertex = hist.vertices[n] if n < len(hist.vertices) else None
        if vertex is not None:
            lam_h = vertex.recipe[2] if vertex.recipe[0] == 'sg_vertex' else None
            if lam_h is not None and hasattr(lam_h, 'coeff'):
                factor = np.eye(ctx.naux)[None] + np.swapaxes(lam_h.coeff, 1, 2)
                out['hartree_feedback_min'] = float(min(np.abs(np.linalg.eigvals(F)).min() for F in factor))
            ms = [m for m in (1, 2, 4, 8) if m <= g.m_boson]
            if getattr(hist, 'screening', 'line') == 'linearized':
                d_line = hist.sigmas[n - 1] - hist.sigmas[0]

                def density(m):
                    return self.linearized_pair_density(vertex, d_line, hist.legs, m)
            else:
                density = Legs(hist.lines[n - 1], vertex).pair_density
            out['bubble_charge'] = float(s * max(np.abs(np.trace(density(m), axis1=-2, axis2=-1)).max()
                                             for m in ms))
        return out

    def _start_bse_spectrum(self, S0, triplet=False):
        """For the start's I/L and Gamma/W BSEs, as two pairs: the smallest |eigenvalue| of 1 - K chi(0), and the
        smallest real part of its eigenvalues ((None, None) twice above HEDIN_DIAGNOSTICS_MAX_N orbitals), in the
        triplet channel with triplet=True."""
        N = self.ctx.N
        if N > HEDIN_DIAGNOSTICS_MAX_N:
            return (None, None), (None, None)
        chi = self.line0.pair_map(0).reshape(N * N, N * N)
        smallest, lowest = [], []
        for S in (lambda G: self.sigma_h(G) + S0(G), S0):
            K = self.kernel(S, self.line0)
            if K.coefficients == (0.0, 0.0) or (triplet and K.coefficients[1] == 0.0):
                smallest.append(1.0)
                lowest.append(1.0)
                continue
            eig = np.linalg.eigvals(np.eye(N * N) - K.static_matrix(triplet) @ chi)
            smallest.append(float(np.abs(eig).min()))
            lowest.append(float(eig.real.min()))
        return tuple(smallest), tuple(lowest)

    def sg_vertex(self, lam, lam_h, source=None):
        """Gamma^Q = B^Q + sum_R Lambda^R [(1 + D)^-1]_RQ, with D_PR the Hartree coefficients of Lambda_H
        (the response to the source R of a difference of Hartree self-energies is sum_P B^P D_PR). source as in
        solve_vertex, which spin_response passes with the tangents along the start's spin legs."""
        ctx, g = self.ctx, self.grids
        if not hasattr(lam_h, 'coeff'):
            raise ValueError('the second piece of the SG vertex must be the tangent of Hartree self-energies')
        D = np.swapaxes(lam_h.coeff, 1, 2)                                       # (w, P, R)
        inv = np.linalg.inv(np.eye(ctx.naux)[None] + D)                         # (w, R, Q)
        static = None
        if lam.static is not None:
            shape = lam.static.shape
            static = (np.swapaxes(inv, 1, 2) @ lam.static.reshape(shape[0], shape[1], -1)).reshape(shape)
        dyn = None
        if lam.dyn is not None:
            iw = g.boson_index(g.vertex_m)
            shape = lam.dyn.shape
            dyn = (np.swapaxes(inv[iw], 1, 2) @ lam.dyn.reshape(shape[0], shape[1], -1)).reshape(shape)
        if source is None:
            return ThreePoint(ctx, True, static, dyn, ('sg_vertex', lam, lam_h))
        static = source[None] + (0 if static is None else static)
        if static.shape[0] != len(g.boson_m):
            static = np.repeat(static, len(g.boson_m), axis=0)
        return ThreePoint(ctx, False, static.astype(complex), dyn, ('spin_vertex', lam, lam_h))
