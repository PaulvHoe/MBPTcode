"""First-order tangents of the Matsubara backend: the derivative along the map.

A tangent is the response of an object of a cycle's history to a perturbation of a leaf line, one
transfer frequency Omega at a time, for a set of directions R. Frequencies follow backend.py: a
perturbed two-point object has nu + Omega at its outgoing end and nu at its incoming end, and a perturbed
boson is stored at its incoming frequency omega (outgoing omega + Omega). A perturbed line is kept
amputated, delta G(nu; Omega) = G(nu + Omega) Y(nu; Omega) G(nu), with Y a three-point object over the
directions. A Dyson line then has Y = Y_0 + delta(Sigma - Sigma^(0)), where Y_0 is the start line's.

The derivative along the map seeds the start line with the legs' vertex, Y_0 = Gamma_legs (the start's
vertex for SG-Gamma/W, the reducible vertex of L^(1) for SG-I/L). Every object of cycle 1 is built on the
start line, a model line, so the sums of three propagators are exact: with z_k = x_k - i Omega_k the
pole of the k-th propagator,

    (1/beta) sum_nu prod_k 1/(i nu + i Omega_k - x_k) = f[z_1, z_2, z_3],

the second divided difference of the Fermi function f (f(z_k) = f(x_k), since Omega_k is bosonic).
The parts of a tangent that do not depend on nu (Hartree and exchange of the perturbed density) are kept
on every transfer of the boson grid, the parts that do on the vertex box for the transfers of the vertex
box. Internal boson sums run over the boson grid, dropping the frequencies whose shifted partner leaves it,
and are completed beyond it by the tails of backend._three_point_sigma (the line term with the sum of two
model lines over 1/(i w), backend.tail_pair_weights). At Omega = 0 a tangent is then the derivative of the
discrete self-energy, tails included (finite differences to 1e-9). At Omega != 0 it is the same
construction, whose shifted sums lose the frequencies near the grid's edge.

Memory: the vertex and boson tangents are built one transfer at a time (PerTransfer), and within a transfer one
block of internal boson frequencies at a time (transfer_block_size: the most frequencies whose array fits
Numerics.layout.tile_gb, HEDIN_TILE_GB when None). Every step of a transfer works frequency by frequency (the
screening at w + O, the coupling at w - O), so _sigma_terms asks each tangent for one block, sums it into the
result and drops it before the next, and a transfer holds its tangents for one block, not for the whole boson grid.
In target columns with the line that reads the result (Tangents with cols and closing), that line meets each transfer's
part on the vertex box before it is dropped (backend.BoxSum), the static direction's partial fractions are made a few
row orbitals at a time after the transfers (Tangents._row_pass), and its map in blocks of the box's frequencies
(Tangents._nu_blocks).

Time: every sum is a matrix product with a long inner dimension. A sum over the factors Q of L^Q T R^Q is a
four-index map (backend.sandwich), and the self-energy tangent's term of the perturbed line first sums its two
ends over w and Q into one N^2 x N^2 map per nu (_pair_operator). The transfers are independent of each other,
and run in parallel over the backend's transfer_workers (Tangents._each_transfer: forked processes where the
platform forks, else threads), each worker over a contiguous range of them in order, so a tangent built one
transfer at a time keeps one transfer per worker. Inside mpi_grid.distributed(comm) each rank computes a contiguous
share of the transfers over its own workers, and every rank ends with every rank's rows verbatim
(Tangents._sigma_terms, docs/parallel.md). Where
time reversal holds (a real Hamiltonian, and a direction from it, Tangents._mirrored), the transfers -m follow from
+m, X(nu_n; Omega_-m) = conj X(nu_{-n-1}; Omega_m), and only m >= 0 is computed. On a line whose model has the
identity for eigenvectors (the start line, in the start's orbitals) the transforms to its eigenbasis are skipped.

Five exact reorderings (cost lever 1, 2026-12-11, REORDERINGS) cut the work where their premise holds. On the start
line, which is diagonal (g_b(nu) = 1/(i nu - x_b)), the self-energy tangent's sums with a perturbed coupling or a vertex
tangent contract the Coulomb factors once per boson frequency before the line meets them, and its static direction's
map splits the product of its two lines into partial fractions, so that its sums over w run once per call and not once
per transfer (Tangents._sigma_terms, _static_fractions), in blocks of boson frequencies sized by their own arrays
(fraction_block_bytes) so that each block is one matrix product. A static vertex's tangent solves A^-1 K first where the
triangles bring more right-hand sides (Tangents._solve_vertex), a static kernel applied to the pair propagator of the
vertex it solves is read as that vertex's tangent (the BSE's fixed point, Tangents._apply_kernel), and a triangle asked
for twice in a row is computed once (Tangents.triangle). Each keeps the code before it where its premise fails.

On a system with irreps (cost lever 4, 2026-12-18, PAIR_BLOCKS) the static kernel is exactly block diagonal over the
pair irreps of the start's orbitals (backend.Context.pair_blocks), and so are A = 1 - K chi and A^-1 K where chi is
diagonal. The vertex solve of 'solve' then takes K's diagonal blocks, each from K applied to the unit fields of its
pairs, and solves and multiplies block by block: R N_aux sum_G n_G^2 multiply-adds per frequency in place of
R N_aux N^4, and LUs of sum_G n_G^3 in place of N^6 (n_G the pairs of the pair irrep G).

On a line with a frequency-dependent self-energy, or along a direction with a part on the vertex box, a
triangle is the model line's exact sum with the static part of the direction plus the rest, summed where
it lives: where a line differs from its model (the fermion grid) or the direction depends on nu (the vertex
box). The vertices inside a functional differentiated at cycle 2 are static (those of cycle 1, the level that the
kernels at fixed form of cycle 2 differentiate). From cycle 3 on (the SG schemes, milestone 5) they have a part on the
vertex box (cycle 2's along-map results and SG-Gamma/W's Gamma^(2)), and their tangents are second order along the map
(_along_map through second_order.SecondTangents, _sg_vertex), vertex tangents with a part on the box of their own
(BoxVertexTangent), which the self-energy's and the polarizability's tangents meet on the box. At fixed form (the
cycle-based schemes' cycle 3, stage D) a vertex solved with a frequency-dependent kernel, and such a kernel applied to
L, have tangents through an inner GMRES and the second derivative of the kernel's level functional
(_solve_vertex_dynamic, _apply_kernel_dynamic, second_order.GeneralSecondTangents), and a process forked over the
transfers runs the engines nested in its own in order (_IN_WORKER).
"""
import contextlib
import math
import threading

import numpy as np
from scipy.special import expit

from src.Base.numerical_flags import flag
from src.SingleReference.HedinCycles.matsubara import dlr
from src.SingleReference.HedinCycles.matsubara.backend import (BoxSum, HedinClosedSumsWarning, PairVertex, ThreePoint,
                                                             apply_sandwich, depends_on, real_product, sandwich,
                                                             static_coefficients)
from src.SingleReference.HedinCycles.matsubara.systems import HedinIrrepsWarning

from src.Base.numerics.constants import HEDIN_CONFLUENT as _CONFLUENT
from src.Base.numerics.constants import HEDIN_CONFLUENT_BETA
from src.Base.numerics.constants import HEDIN_PARTIAL_FRACTION_GAP, HEDIN_TILE_GB, HEDIN_TRANSFER_SYMMETRY_TOL
from src.Base.numerics.constants import HEDIN_PAIR_WEIGHT_CUT
from src.Base.utils.parallel.mpi_grid import allgather_ranges, contiguous_block, distributed, lockstep
from src.Base.utils.parallel.processes import fork_available, fork_ranges, shared_zeros
from src.Base.utils.parallel.threads import blas_single_threaded, row_map

#: Fill the transfers -m of the vertex box from +m where time reversal allows it (Tangents._mirrored). A switch for
#: the tests, which compare the filled box with the computed one.
USE_TRANSFER_SYMMETRY = True

#: Step B's two sums meet the vertex tangent once per node where both run (SG-Gamma/W, Tangents._sigma_terms): S2's
#: coupling computes it at S2's nodes on its way (the polarizability's tangent inside W's), and S3 reads those rows
#: (PerTransfer.kept) and computes it at its other nodes alone. A switch for the tests, which compare with each sum
#: computing its own.
SHARED_STEPB_NODES = True

#: The exact reorderings of the engine's work that it takes where their premise holds (cost lever 1, 2026-12-11, the
#: module's docstring): 'box_sums' and 'fractions', the self-energy tangent's sums on the start line with the factors
#: contracted first and its static map by partial fractions (_sigma_terms), 'solve', A^-1 K solved first and K chi as a
#: column scaling (_solve_vertex), 'fixed_point', a kernel applied to the pair propagator of the vertex it solves read
#: as that vertex's tangent (_apply_kernel), and 'shared_triangle', a triangle asked for twice in a row computed once
#: (triangle). A switch for the tests, which take them away one by one or all together (an empty set) and compare with
#: the code before them.
REORDERINGS = frozenset({'box_sums', 'fractions', 'solve', 'fixed_point', 'shared_triangle'})

#: The vertex solve in the point group's pair blocks (cost lever 4, 2026-12-18, the module's docstring): where 'solve'
#: takes A^-1 K first on a diagonal chi and the run's context carries the start orbitals' pair irreps
#: (backend.Context.pair_blocks), Tangents._solve_vertex solves and multiplies one pair irrep at a time, the dense
#: solve with the exact zeros between the blocks left out. A switch for the tests, which compare with the dense solve.
PAIR_BLOCKS = True

#: True in a process forked by Tangents._each_transfer: its own transfers then run in order there, never forked again
#: (the tangents of cycle 3 nest engines, whose transfers a worker would otherwise fork once more)
_IN_WORKER = False

#: The rules that an engine in target columns (Tangents with cols, a run with targets) refuses, with the reason: each
#: needs a tangent in every orbital pair, which that engine does not make. SG-I/L's cycle 2 meets none of them.
REFUSED_IN_TARGET_COLUMNS = {
    'dyson': "a Dyson line's direction holds the self-energy's tangent in every pair",
    'sigma_gw': "SG-Gamma/W's screened coupling has a tangent that sums the vertex tangent over every pair",
    'screen': 'the screening has a tangent that sums the vertex tangent over every pair',
    'polarizability': 'the polarizability has a tangent that sums the vertex tangent over every pair',
    'along_map': 'the tangents of cycle 3 are not written in target columns',
    'sg_vertex': 'the tangents of cycle 3 are not written in target columns',
}


def transfer_block_size(numerics, bytes_per_position):
    """The largest number of boson positions whose array of bytes_per_position fits Numerics.layout.tile_gb
    (HEDIN_TILE_GB when it is None), at least 1: the blocks in which the engine builds and sums a transfer's
    tangents, and in which the backend's memory model counts them (MatsubaraBackend._memory_mb)."""
    cap = numerics.layout.tile_gb
    cap = HEDIN_TILE_GB if cap is None else cap
    return max(1, int(cap * 2 ** 30 // max(1, bytes_per_position)))


#: the arrays per boson frequency, each of 2 n_vertex N_aux N^2 complex numbers, for which the self-energy tangent's
#: sums on the vertex box (Tangents._sigma_terms) size their blocks of boson frequencies
SIGMA_PRODUCT_ARRAYS = 8


def static_map_frequencies(numerics, N, n_box, nq):
    """The fermion frequencies of the vertex box (n_box) in the largest block of a transfer's static map on the start
    line (Tangents._nu_blocks): two at least (a frequency and its mirror image), n_box at most."""
    size = transfer_block_size(numerics, 2 * STATIC_MAP_ARRAYS * 16 * N ** 3 * nq)
    return n_box if size >= n_box // 2 else 2 * size


def sigma_working_bytes(numerics, N, naux, n_box, bosons, nq=None, blocked=False):
    """The bytes one transfer of the self-energy tangent (Tangents._sigma_terms) holds beside its tangent blocks: the
    static direction's map and one pair operator being added to it, n_box N^4 complex numbers each (n_box = 2 n_vertex
    the fermion frequencies of the vertex box, one map alone on the start line, where the map comes from the partial
    fractions of fraction_bytes), and the products of one block of boson frequencies, SIGMA_PRODUCT_ARRAYS arrays of
    n_box N_aux N^2 complex numbers per frequency in blocks that fit Numerics.layout.tile_gb (one frequency at least,
    all `bosons` at most). The backend's memory model adds it to each transfer (MatsubaraBackend._memory_mb). nq: the
    result's columns, N (None) or the n_t target columns of a run with targets, which hold N^3 n_t in place of each N^4
    and N n_t in place of each N^2. blocked: the map in blocks of the box's frequencies (static_map_frequencies),
    STATIC_MAP_ARRAYS arrays of N^3 nq complex numbers for each frequency of a block, as on the start line with
    'fractions' in REORDERINGS (a run with targets), in place of the two whole maps, and the sums of 'box_sums' in place
    of the products."""
    nq = N if nq is None else nq
    per_w = 16 * N * nq * n_box * naux * SIGMA_PRODUCT_ARRAYS
    positions = min(bosons, transfer_block_size(numerics, per_w))
    if blocked:
        # the sums with the vertex tangent on the start line contract the factors first: two arrays of N^2 N_aux nq
        # per boson position (E of _sigma_terms and its rows in the order of the product)
        return (STATIC_MAP_ARRAYS * 16 * static_map_frequencies(numerics, N, n_box, nq) * N ** 3 * nq
                + 2 * 16 * positions * N ** 2 * naux * nq)
    return 2 * 16 * n_box * N ** 3 * nq + per_w * positions


def fraction_gap(beta):
    """The smallest denominator |i Omega + x_c - x_b| (Hartree) at which the self-energy tangent's static map on the
    start line takes partial fractions (Tangents._static_fractions): HEDIN_PARTIAL_FRACTION_GAP times the boson
    spacing 2 pi / beta."""
    return HEDIN_PARTIAL_FRACTION_GAP * 2 * np.pi / beta


def fraction_pairs(x, beta):
    """The pairs (b, c) of the start line's levels x whose levels lie closer than fraction_gap(beta), the diagonal among
    them, as a boolean (N, N) mask: their denominator i Omega + x_c - x_b falls below the gap at Omega = 0, where they
    keep the direct product, and a bosonic Omega != 0 (at least 2 pi / beta) lifts every pair above it."""
    x = np.asarray(x)
    return np.abs(x[None, :] - x[:, None]) < fraction_gap(beta)


def fraction_bytes(N, n_box, m_vertex, pairs, bosons, nq=None):
    """The bytes the self-energy tangent's partial fractions on the start line hold for one call
    (Tangents._static_fractions), built before the transfers and read by every one of them (forked workers share
    them): J_c on the box, n_box N^4 complex numbers, J_b on the box shifted by the transfers, (n_box + 2 m_vertex) N^4
    (n_box + m_vertex where the transfers -m are mirrored, which the model does not assume), and the rows of H kept
    for the `pairs` pairs of fraction_pairs, pairs n_b N^2 for the n_b = `bosons` boson frequencies. The backend's
    memory model adds them to the fixed part (MatsubaraBackend._memory_parts). nq: their last index's columns, N (None)
    or the n_t target columns of a run with targets (N^3 n_t in place of N^4, N n_t in place of N^2)."""
    nq = N if nq is None else nq
    return 16 * ((2 * n_box + 2 * m_vertex) * N ** 3 * nq + pairs * bosons * N * nq)


#: the arrays per fermion frequency of the vertex box, each of N^3 n_q complex numbers, for which a transfer's static
#: map on the start line sizes its blocks of frequencies (Tangents._nu_blocks): the map, the rows of J_b taken out for
#: it, S1's tail and the product being formed
STATIC_MAP_ARRAYS = 4

#: the fixed ranges of the row orbital over the workers in the static direction's pass of a run with targets
#: (Tangents._row_pass): each holds its own sums of the transfers' parts met by the closing line, so more ranges than
#: workers hold memory for nothing
STATIC_PASS_CHUNKS = 16


#: the arrays per boson frequency, each of N^4 complex numbers, for which the static map's build on the start line
#: (Tangents._static_fractions) sizes its blocks of boson frequencies: H_w and the bare part's product added to it
FRACTION_BUILD_ARRAYS = 2


def fraction_block_bytes(N, nq=None):
    """The bytes per boson frequency of the static map's build on the start line (Tangents._static_fractions):
    FRACTION_BUILD_ARRAYS arrays of N^4 complex numbers (H_w and the bare part's product added to it) and one level's
    copy of H_w, N^3. _sigma_terms gives the build blocks of the most frequencies whose arrays fit
    Numerics.layout.tile_gb (transfer_block_size), so that each block adds into J_c and J_b in one matrix product.
    Blocks sized by a transfer's products (SIGMA_PRODUCT_ARRAYS, until 2026-12-17) held one frequency at the IP
    panel's tier B grids, where every frequency streamed the whole of J_c and J_b through memory: 12.3 s at Ar's grid
    and 239 s at NH3's, against 1.4 s and 16.6 s at 64 frequencies per block, with J_c and J_b the same to 3e-15
    relative. nq: the columns of H_w's last index, N (None) or the n_t target columns of a run with targets."""
    nq = N if nq is None else nq
    return 16 * (FRACTION_BUILD_ARRAYS * N ** 3 * nq + N ** 2 * nq)


def fraction_build_bytes(numerics, N, bosons, nq=None):
    """The bytes of one block of the static map's build (Tangents._static_fractions): fraction_block_bytes(N) per
    boson frequency, for the most frequencies that fit Numerics.layout.tile_gb (one at least, all `bosons` at most).
    The block lives while J_c and J_b fill, before the transfers, and the backend's memory model counts it with them
    (MatsubaraBackend._fraction_bytes). nq as in fraction_block_bytes."""
    per_w = fraction_block_bytes(N, nq)
    return per_w * min(bosons, transfer_block_size(numerics, per_w))


#: the arrays of N_aux N n_q complex numbers per fermion frequency of the box that a transfer's part met by the closing
#: line and the bare interaction takes (the line times it, and that with its axes in order for the product with B)
MET_ARRAYS = 2


def _row_bytes(N, R, n_box, shift, nq):
    """The bytes per row orbital of the static direction's pass (Tangents._row_pass): J_c, J_b on the box shifted by up
    to `shift`, the map's STATIC_MAP_ARRAYS on the box (each N^2 n_q complex numbers per frequency) and the part they
    make, R n_box n_q."""
    return 16 * nq * (N ** 2 * (n_box + (n_box + shift) + STATIC_MAP_ARRAYS * n_box) + R * n_box)


def row_pass_orbitals(numerics, N, R, n_box, shift, nq):
    """The row orbitals that the static direction's pass takes at a time: the most whose arrays (_row_bytes) fit the
    tile, one at least."""
    return min(N, transfer_block_size(numerics, _row_bytes(N, R, n_box, shift, nq)))


def row_pass_bytes(numerics, N, R, n_box, m_vertex, transfers, pairs, bosons, nq):
    """The bytes of the static direction's pass over the row orbitals (Tangents._row_pass, a run with nq target columns)
    for `transfers` transfers of one rank, as (per worker, fixed). Per worker: the arrays of the row orbitals taken at a
    time (_row_bytes), their rows of H for the `pairs` pairs that keep the direct product, one block of the fractions'
    build (at most the tile) and what the closing line makes of a part (MET_ARRAYS, at most the tile). Fixed: the
    transfers' static directions (R N^2 complex numbers each), the ranges' own sums of the parts met by the closing line
    (STATIC_PASS_CHUNKS times two of n_box N nq per transfer) and that line on the box and its shifts."""
    na = row_pass_orbitals(numerics, N, R, n_box, m_vertex, nq)
    met = MET_ARRAYS * 16 * R * N * nq
    worker = (na * _row_bytes(N, R, n_box, m_vertex, nq) + 16 * pairs * bosons * na * nq
              + fraction_build_bytes(numerics, N, bosons, nq) + met * min(n_box, transfer_block_size(numerics, met)))
    fixed = 16 * (transfers * R * N ** 2 + STATIC_PASS_CHUNKS * transfers * 2 * n_box * N * nq
                  + (n_box + 2 * m_vertex) * N ** 2)
    return worker, fixed


class LineTangent:
    """delta G(nu; Omega) = G(nu + Omega) Y G(nu); Y None for a line the seed does not reach."""

    def __init__(self, line, Y):
        self.line, self.Y = line, Y


class PerTransfer:
    """A tangent built one transfer of the vertex box at a time, and within a transfer for the boson positions
    asked: at(k, pos) computes transfer k at the positions pos of the boson grid (all of them for None) on demand
    and keeps only the last one asked, one per thread, so that no tangent is held for every transfer, nor for every
    boson frequency of a transfer, at once. Its consumers run over the transfers in order, each thread over its own
    range (Tangents._each_transfer), and within a transfer over blocks of positions (Tangents._sigma_terms)."""

    def __init__(self, fn):
        self.fn = fn
        self._last = threading.local()

    def at(self, k, pos=None):
        # the positions as int64, so that the same positions give the same key whatever their integer type
        key = (k, None if pos is None else np.asarray(pos, dtype=np.int64).tobytes())
        last = self._last
        if getattr(last, 'key', None) != key:
            last.key, last.value = None, None        # the previous block goes before the next one is made
            last.value = self.fn(k, pos)
            last.key = key
        return last.value

    def kept(self, k):
        """The last block computed on this thread as (positions, values) where it belongs to the transfer k, else
        None: step B's S3 reads from it the rows that S2's coupling computed (Tangents._sigma_terms). The values are
        the kept block itself, to be read and not changed, and a later at() replaces it."""
        last = self._last
        key = getattr(last, 'key', None)
        if key is None or key[0] != k:
            return None
        pos = np.arange(len(last.value)) if key[1] is None else np.frombuffer(key[1], dtype=np.int64)
        return pos, last.value


class BosonTangent(PerTransfer):
    """at(k, pos)[i, R, P, Q]: delta X_PQ(omega; Omega_k) at the incoming omega of the boson positions pos."""


class VertexTangent(PerTransfer):
    """at(k, pos)[i, R, Q, N, N]: the tangent of a vertex (or of K L) that does not depend on nu, at the boson
    positions pos. box_at(k): its part on the vertex box, or None (a static vertex's tangent has none)."""

    def box_at(self, k):
        return None


class BoxVertexTangent(VertexTangent):
    """The tangent of a vertex with a part on the vertex box (cycle 2's along-map results and SG-Gamma/W's Gamma^(2),
    differentiated from cycle 3 on), computed a whole transfer at a time: whole(k) gives (static, box), the static part
    (2 m_boson + 1, R, Q, N, N) over the boson grid and the part on the vertex box (2 m_vertex + 1, R, Q, 2 n_vertex,
    N, N) over the box's transfers, each None where there is none. The last transfer asked is kept, one per thread.
    at(k, pos) reads the static part at the boson positions pos (zeros where there is none), box_at(k) the box part.
    shape is (R, Q, N, N), the static part's shape at one position."""

    def __init__(self, whole, nb, shape):
        self._whole, self._nb, self._shape = whole, nb, shape
        self._kept = threading.local()
        super().__init__(self._static)

    def whole(self, k):
        kept = self._kept
        if getattr(kept, 'k', None) != k:
            kept.k, kept.value = None, None          # the previous transfer goes before the next one is made
            kept.value = self._whole(k)
            kept.k = k
        return kept.value

    def _static(self, k, pos):
        static = self.whole(k)[0]
        pos = np.arange(self._nb) if pos is None else np.asarray(pos)
        if static is None:
            return np.zeros((len(pos),) + self._shape, dtype=complex)
        return static[pos]

    def box_at(self, k):
        return self.whole(k)[1]


class LegsTangent:
    def __init__(self, line_tangent, vertex_tangent, legs):
        self.line_tangent, self.vertex_tangent, self.legs = line_tangent, vertex_tangent, legs


class Seed:
    """The leaf line perturbed and its amputated direction Y (a ThreePoint over the directions R)."""

    def __init__(self, leaf, Y):
        self.leaf, self.Y = leaf, Y
        self.nsrc = (Y.static if Y.static is not None else Y.dyn).shape[1]


# ------------------------------------------------------------------------------ Fermi sums
def _f(x, beta):
    return expit(-beta * x)


#: The derivatives of the logistic function sigma = expit in q = sigma (1 - sigma) and s = 1 - 2 sigma (sigma' = q,
#: q' = q s, s' = -2 q and s^2 = 1 - 4 q): sigma^(n) = q P_n(q) for odd n and q s P_n(q) for even n, with the
#: coefficients of P_n here from the constant term up.
_LOGISTIC = {1: (1.0,), 2: (1.0,), 3: (1.0, -6.0), 4: (1.0, -12.0), 5: (1.0, -30.0, 120.0), 6: (1.0, -60.0, 360.0),
             7: (1.0, -126.0, 1680.0, -5040.0)}


def _fn(n, q, s, beta):
    """f^(n) for 1 <= n <= 7 of the Fermi function f(x) = sigma(-beta x), (-beta)^n sigma^(n)(-beta x) (_LOGISTIC),
    from q = f (1 - f) and s = 1 - 2 f at the point, with f and 1 - f = expit(beta x) each taken to full relative
    precision by the caller (deep levels)."""
    coefficients = _LOGISTIC[n]
    poly = coefficients[-1]
    for c in coefficients[-2::-1]:                       # Horner's rule (polyval's checks cost more on small arrays)
        poly = poly * q + c
    value = q * poly
    if n % 2 == 0:
        value = value * s
    return (-beta) ** n * value


def cluster_width(beta):
    """The distance below which two poles are one cluster in a divided difference: HEDIN_CONFLUENT_BETA / beta (poles
    with the same shift and nearly equal levels, as poles of different shifts lie at least 2 pi / beta apart), at
    least HEDIN_CONFLUENT."""
    return max(_CONFLUENT, HEDIN_CONFLUENT_BETA / beta)


def fermi_cluster_dd(xs, beta):
    """f[x_0, ..., x_k] (k = len(xs) - 1, at most 3, arrays broadcast) as if the levels xs formed one cluster: the
    Taylor series about their mean m through the seventh derivative, sum_{j=0}^{7-k} f^(k+j)(m) / (k+j)! h_j(x - m),
    with h_j the complete homogeneous symmetric polynomial of degree j of the offsets x_i - m (from their power sums
    by Newton's identities). It depends on the levels alone, so the callers take it on the level arrays, before they
    are broadcast over the shifts, and keep it where the poles lie within the cluster width (cluster_width: three or
    four points when all lie within the width of the first, so they can span twice the width). There it misses the
    60-digit
    differences by at most 1.1e-15 beta (pairs), 3.9e-14 beta^2 (three points) and 5.8e-13 beta^3 (four points) over
    3000 sampled configurations, and its truncation reaches 2.4e-13 beta^2 and 6.2e-12 beta^3 at its worst geometry
    (the first point in the middle, the others near the width on either side, beta m near +-0.5), see
    HEDIN_CONFLUENT_BETA."""
    k = len(xs) - 1
    m = sum(xs) / len(xs)
    f, g = _f(m, beta), expit(beta * m)
    q, s = f * g, g - f
    if k == 1:                                  # two points at m -/+ u: h_j = u^j for even j and 0 for odd j
        u2 = (0.25 * (xs[0] - xs[1]) ** 2)
        return (_fn(1, q, s, beta) + u2 * (_fn(3, q, s, beta) / 6 + u2 * (_fn(5, q, s, beta) / 120
                                                                         + u2 * _fn(7, q, s, beta) / 5040)))
    offsets = [x - m for x in xs]
    top = 7 - k
    power = [None] + [sum(d ** i for d in offsets) for i in range(1, top + 1)]
    h = [1.0]
    for j in range(1, top + 1):
        h.append(sum(power[i] * h[j - i] for i in range(1, j + 1)) / j)
    return sum(_fn(k + j, q, s, beta) / math.factorial(k + j) * h[j] for j in range(top + 1))


def _fdiff(xa, xb, beta):
    """f(xa) - f(xb), taken from the side where f is small: for two occupied levels (x < 0) as (1 - f(xb)) - (1 - f(xa))
    with 1 - f = expit(beta x), so that the difference keeps its relative precision where both are near 1."""
    occupied = (np.real(xa) < 0) & (np.real(xb) < 0)
    return np.where(occupied, expit(beta * xb) - expit(beta * xa), _f(xa, beta) - _f(xb, beta))


def fermi_dd2(xa, za, xb, zb, beta):
    """f[za, zb], arrays broadcast: the cluster's Taylor series (fermi_cluster_dd) where the two poles lie within the
    cluster width (cluster_width), the difference (_fdiff) over the gap otherwise."""
    d = za - zb
    near = np.abs(d) < cluster_width(beta)
    with np.errstate(divide='ignore', invalid='ignore'):
        regular = _fdiff(xa, xb, beta) / d
    if not np.any(near):
        return regular
    return np.where(near, fermi_cluster_dd([xa, xb], beta), regular)


def fermi_pair_dds(points, beta):
    """pair(u, v) = f[z_u, z_v] of points (a list of (x, z), arrays broadcast) by fermi_dd2, each pair computed
    once: the recursions of fermi_dd3_points and second_order._dd4 meet every pair several times, and
    f[z_u, z_v] = f[z_v, z_u] holds to the bit (numerator and denominator both change sign)."""
    memo = {}

    def pair(u, v):
        key = (u, v) if u < v else (v, u)
        if key not in memo:
            (xu, zu), (xv, zv) = points[key[0]], points[key[1]]
            memo[key] = fermi_dd2(xu, zu, xv, zv, beta)
        return memo[key]
    return pair


def fermi_dd3_points(points, i, j, k, pair, beta):
    """f[z_i, z_j, z_k] of points (a list of (x, z), arrays broadcast): the recursion over the first pair, (i, k) or
    else (i, j), that lies the cluster width (cluster_width) apart, its two-point differences from pair
    (fermi_pair_dds), and the cluster's Taylor series (fermi_cluster_dd) where all three lie within the width of i."""
    (xa, za), (xb, zb), (xc, zc) = points[i], points[j], points[k]
    ac, ab = np.abs(za - zc), np.abs(za - zb)
    width = cluster_width(beta)
    with np.errstate(divide='ignore', invalid='ignore'):
        r1 = (pair(i, j) - pair(j, k)) / (za - zc)
        r2 = (pair(i, k) - pair(k, j)) / (za - zb)
    inside = (ac < width) & (ab < width)
    r3 = fermi_cluster_dd([xa, xb, xc], beta) if np.any(inside) else 0.0
    return np.where(ac >= width, r1, np.where(ab >= width, r2, r3))


def _dd3(xa, za, xb, zb, xc, zc, beta):
    """f[za, zb, zc], arrays broadcast (fermi_dd3_points)."""
    points = [(xa, za), (xb, zb), (xc, zc)]
    return fermi_dd3_points(points, 0, 1, 2, fermi_pair_dds(points, beta), beta)


def triangle_weights(line, shifts):
    """D[w, a, b, c] = (1/beta) sum_nu G_a(nu + i s_a) G_b(nu + i s_b) G_c(nu + i s_c) for the model
    levels of line, shifts = (s_a, s_b, s_c) bosonic indices (arrays over w broadcast together)."""
    g = line.ctx.grids
    x = line.x
    sa, sb, sc = (np.asarray(s)[:, None, None, None] for s in shifts)
    za = x[None, :, None, None] - 1j * g.omega(sa)
    zb = x[None, None, :, None] - 1j * g.omega(sb)
    zc = x[None, None, None, :] - 1j * g.omega(sc)
    xa, xb, xc = x[None, :, None, None], x[None, None, :, None], x[None, None, None, :]
    return _dd3(xa, za, xb, zb, xc, zc, g.beta)


def pair_weights(line, ms):
    """F[w, a, b] = (1/beta) sum_nu G_a(nu + Omega_w) G_b(nu) for the model levels, ms bosonic indices."""
    g = line.ctx.grids
    x = line.x
    om = g.omega(np.asarray(ms))[:, None, None]
    xa, xb = x[None, :, None], x[None, None, :]
    return fermi_dd2(xa, xa - 1j * om, xb, xb + 0j * om, g.beta)


def end_tails(hi, lo, weights):
    """The tails of a perturbed coupling C beyond its known range [lo, hi], as (end e, tail weights, share) for
    tail -= share i Omega_e C(e) (weights) Gamma(e) at each end: C continued as A / (i Omega_w) beyond the range.
    Where the range holds w = 0 inside, both ends with the tail weights of both sides (weights(True, True)) and share
    1/2, A averaged over the two ends' i Omega_e C(e). Where an end lies at w = 0 (a transfer at the boson grid's edge,
    or SecondTangents._cyz_range clamped there) that end is no estimate of A (Omega_0 = 0): its side gets no tail, and
    the other side its own tail (that side's weights alone) with its own end's full share. weights(upper, lower) gives
    the weights over m > hi (upper) and m < lo (lower). Within the box's half of the boson grid both ends stay away
    from w = 0, and the result is bitwise the shared form."""
    if lo < 0 < hi:
        T = weights(True, True)
        return [(hi, T, 0.5), (lo, T, 0.5)]
    out = []
    if hi > 0:
        out.append((hi, weights(True, False), 1.0))
    if lo < 0:
        out.append((lo, weights(False, True), 1.0))
    return out


def weighted_pairs(F):
    """The orbital pairs that carry weight at one boson frequency: the row-major pair indices a N + b whose pair weight
    |F_ab| (F (N, N) or (N^2,), the diagonal of the start line's pair propagator) lies above HEDIN_PAIR_WEIGHT_CUT
    times the largest (Numerics.hedin.weighted_pairs), none where every weight is 0."""
    a = np.abs(np.ravel(F))
    top = a.max(initial=0.0)
    return np.flatnonzero(a > HEDIN_PAIR_WEIGHT_CUT * top) if top > 0 else np.zeros(0, dtype=np.int64)


def weighted_rows(K, f, rows, P):
    """The rows `rows` of X = (1 - K diag(f))^-1 K with diag(f) kept on the pairs P alone (weighted_pairs), by the
    Woodbury identity: X[rows] = K[rows] + Z K[P, :] with Z (1 - K_PP diag(f_P)) = K[rows, P] diag(f_P), a solve of
    |P| unknowns with len(rows) right-hand sides in place of N^2 unknowns. K (n, n) the static kernel or one of its
    pair blocks, f (n,) the pair weights in its order, rows an index array or a slice."""
    Kr = K[rows]
    if not len(P):
        return Kr + 0j
    fP = f[P]
    M = -K[np.ix_(P, P)] * fP[None, :]
    M[np.diag_indices(len(P))] += 1
    Z = np.linalg.solve(M.T, (Kr[:, P] * fP[None, :]).T).T
    return Kr + Z @ K[P]


def weighted_solve(K, f, rhs, P):
    """(1 - K diag(f))^-1 rhs with diag(f) kept on the pairs P alone (weighted_pairs), by the Woodbury identity:
    rhs + K[:, P] diag(f_P) (1 - K_PP diag(f_P))^-1 rhs[P], a solve of |P| unknowns in place of N^2. rhs (n, k)."""
    if not len(P):
        return rhs + 0j
    fP = f[P]
    M = -K[np.ix_(P, P)] * fP[None, :]
    M[np.diag_indices(len(P))] += 1
    return rhs + (K[:, P] * fP[None, :]) @ np.linalg.solve(M, rhs[P])


def identity_basis(line):
    """True where the eigenvectors of the line's model are exactly the identity: the start line in the start's
    orbitals, the basis the backend works in. Kept on the line once known."""
    flag = getattr(line, '_identity_basis', None)
    if flag is None:
        V = line.V
        flag = bool(np.array_equal(V, np.eye(V.shape[0])))
        line._identity_basis = flag
    return flag


def to_eig(line, X):
    """X in the eigenbasis of the line's model, or X itself where that basis is the identity (the callers only
    read it): every tangent of the SG schemes sits on the start line, where these products were 11 % of a run."""
    if identity_basis(line):
        return X
    return line.V.conj().T @ X @ line.V


def from_eig(line, X):
    if identity_basis(line):
        return X
    return line.V @ X @ line.V.conj().T


# ---------------------------------------------------------------------------------- engine
class Tangents:
    """tangent(obj) for one seed, memoized over the history.

    cols: None, or the target columns of a run with targets (run_cycles' targets, the method page's section on target
    rows): start orbitals q, as a sorted array. Every tangent with an orbital pair (a, b) is then made in the pairs
    (p, q) of those columns alone, its last axis n_t = len(cols) long (a ThreePoint's cols, a VertexTangent's arrays):
    the Hartree and exchange tangents, the vertex tangent (_solve_vertex_targets) and the self-energy tangent
    (_sigma_terms). That is exact where every consumer reads those columns alone, as SG-I/L's cycle 2 does (its
    self-energy -v G X reads the column q of X^Q, and X's tangent the column q of the vertex tangent, since its coupling
    is bare). The rules in REFUSED_IN_TARGET_COLUMNS, a dynamic kernel and a kernel applied to L away from its fixed
    point need a tangent in every pair, and are refused.

    closing: None, or in target columns the line G that the result's one reader, the self-energy -v G X, puts between
    the bare interaction and X. The self-energy tangent's part on the vertex box is then met by v and G transfer by
    transfer (BoxSum, _sigma_terms) and never held: (2 m_vertex + 1) 2 n_vertex N n_t numbers in place of N_aux times as
    many."""

    def __init__(self, backend, seed, cols=None, closing=None):
        self.backend, self.seed, self.ctx = backend, seed, backend.ctx
        if closing is not None and cols is None:
            raise ValueError('a closing line belongs to an engine in target columns')
        self.closing = closing
        self.g = self.ctx.grids
        self.memo = {}
        self.transfers = self.g.vertex_m
        self.bosons = self.g.boson_m
        self._triangle_parts = threading.local()
        self.mirrored = None
        self._seconds = {}                    # the second-order engines of the along-map results, per legs
        if cols is not None:
            cols = np.asarray(cols)
            N = self.ctx.N
            if (cols.ndim != 1 or not len(cols) or not np.issubdtype(cols.dtype, np.integer)
                    or len(np.unique(cols)) != len(cols) or cols.min() < 0 or cols.max() >= N):
                raise ValueError(f'target columns {cols.tolist()!r}: distinct start orbitals in 0 .. {N - 1}')
            cols = np.sort(cols).astype(np.int64)
        self.cols = cols
        self.nq = self.ctx.N if cols is None else len(cols)      # the columns of every pair-indexed tangent
        self._exchange_cols = None

    def release(self):
        """Drop what this engine keeps (its tangents, the second-order engines and the kept triangle), once its
        top-level call has returned: the engines and their tangents' closures refer to each other, so they would
        otherwise wait for the cyclic collector with their caches."""
        self.memo.clear()
        self._seconds.clear()
        self._triangle_parts = threading.local()

    def __call__(self, obj):
        key = id(obj)
        if key not in self.memo:
            self.memo[key] = self._tangent(obj)
        return self.memo[key]

    # ---------------------------------------------------------------------- dispatch
    def _tangent(self, obj):
        op = obj.recipe[0]
        if self.cols is not None and op in REFUSED_IN_TARGET_COLUMNS:
            raise NotImplementedError(f'no tangent of {op!r} in target columns: {REFUSED_IN_TARGET_COLUMNS[op]} '
                                      '(a run with targets is SG-I/L\'s cycle 2)')
        if op in ('line0', 'leaf', 'line'):
            return LineTangent(obj, self.seed.Y if obj is self.seed.leaf else None)
        if op == 'dyson':
            y0 = self(self.backend.line0).Y
            return LineTangent(obj, _add(y0, self(obj.recipe[1])))
        if op == 'zero':
            return None
        if op in ('add', 'sub'):
            a, b = self(obj.recipe[1]), self(obj.recipe[2])
            return _add(a, b) if op == 'add' else _add(a, _neg(b))
        if op == 'neg':
            return _neg(self(obj.recipe[1]))
        if op == 'sigma_h':
            return self._hartree(self(obj.recipe[1]))
        if op == 'sigma_x':
            return self._exchange(self(obj.recipe[1]))
        if op == 'sigma_gw':
            return self._sigma_gw(*obj.recipe[1:])
        if op == 'sigma_il':
            return self._sigma_il(*obj.recipe[1:])
        if op == 'screen':
            return self._screen(obj)
        if op == 'polarizability':
            return self._polarizability(*obj.recipe[1:])
        if op == 'solve_vertex':
            return self._solve_vertex(obj, *obj.recipe[1:])
        if op in ('solve_l', 'vertex_legs'):
            return LegsTangent(self(obj.line), self(obj.vertex), obj)
        if op == 'apply_kernel':
            return self._apply_kernel(*obj.recipe[1:])
        if not depends_on(obj, self.seed.leaf):
            return None
        if op == 'along_map':
            return self._along_map(*obj.recipe[1:])
        if op == 'sg_vertex':
            return self._sg_vertex(*obj.recipe[1:])
        raise NotImplementedError(f'no tangent rule for {op!r} yet')

    # ------------------------------------------------------------------ densities
    def _density(self, t):
        """delta rho(Omega) = (1/beta) sum over all nu of delta G(nu; Omega): (2 m_boson + 1, R, N, N)."""
        line, Y = t.line, t.Y
        out = np.zeros((len(self.bosons), self.seed.nsrc, self.ctx.N, self.ctx.N), dtype=complex)
        for i, m in enumerate(self.bosons):
            if Y.static is not None:
                out[i] = line.pair_sum(Y.static[i], m)
            d = Y.dyn_at(m)
            if d is not None:
                out[i] = out[i] + line.box_sum(d, m)
        return out

    def _hartree(self, t):
        if t is None or t.Y is None:
            return None
        ctx = self.ctx
        B, N = ctx.B, ctx.N
        Bt = B.transpose(0, 2, 1).reshape(-1, N * N)                                  # B^P_ba over the pairs (a, b)
        if self._on_pairs(t):                 # the pair density on the pairs that carry weight (PairVertex)
            pv = t.Y.static
            shape = (len(self.bosons), self.seed.nsrc, N, N)
            coeff = ctx.spin * np.stack([pv.pairs(i).T @ Bt[:, pv.P].T for i in range(len(self.bosons))])
        else:
            rho = self._density(t)                                                   # (w, R, N, N)
            shape = rho.shape
            coeff = ctx.spin * (rho.reshape(-1, N * N) @ Bt.T)                        # both spins
            coeff = coeff.reshape(shape[:2] + (-1,))                                 # (w, R, P)
        if self.cols is None:
            out = ThreePoint(ctx, False, (coeff @ B.reshape(-1, N * N)).reshape(shape))
        else:                                                                        # its target columns alone
            out = ThreePoint(ctx, False, (coeff @ B[..., self.cols].reshape(len(B), -1)).reshape(
                shape[:3] + (self.nq,)), cols=self.cols)
        out.coeff = coeff
        return out

    def _exchange(self, t):
        if t is None or t.Y is None:
            return None
        if self.cols is None:
            return ThreePoint(self.ctx, False, -apply_sandwich(self.ctx.exchange_map, self._density(t)))
        if self._exchange_cols is None:          # the exchange map in the target columns, sum_P B^P (.) B^P[:, cols]
            self._exchange_cols = sandwich(self.ctx.B, self.ctx.B[..., self.cols])
        if self._on_pairs(t):                 # the pair density on the pairs that carry weight (PairVertex)
            N, pv = self.ctx.N, t.Y.static
            X = self._exchange_cols.transpose(1, 2, 0, 3).reshape(N * N, N * self.nq)[pv.P]
            static = -np.stack([pv.pairs(i).T @ X for i in range(len(self.bosons))])
            return ThreePoint(self.ctx, False, static.reshape(static.shape[:2] + (N, self.nq)), cols=self.cols)
        return ThreePoint(self.ctx, False, -apply_sandwich(self._exchange_cols, self._density(t)), cols=self.cols)

    def _on_pairs(self, t):
        """Whether the line tangent t is the start line's along the start's vertex kept on the pairs that carry weight
        (PairVertex): its pair density at every transfer is then that vertex's S, on those pairs."""
        return (isinstance(t.Y.static, PairVertex) and t.Y.dyn is None and t.line is self.backend.line0
                and t.Y.static.bare is not None and self.seed.nsrc == self.ctx.naux)

    # ------------------------------------------------------------------- triangles
    def _direction(self, t, m):
        """The direction of a line tangent at the transfer m: its static part (R, N, N) and its part on the
        vertex box (R, 2 n_vertex, N, N) or None."""
        Y = t.Y
        R, N = self.seed.nsrc, self.ctx.N
        Ys = Y.static[self.g.boson_index(m)] if Y.static is not None else np.zeros((R, N, N), dtype=complex)
        return Ys, Y.dyn_at(m)

    def _shifted_direction(self, Ys, Yd, n):
        """Y(nu_n) = Y_s + Y_d(nu_n) at the fermionic indices n (any shape), Y_d zero off the vertex box:
        (*n.shape, R, N, N)."""
        n = np.asarray(n)
        Y = np.broadcast_to(Ys, n.shape + Ys.shape).copy()
        if Yd is not None:
            idx = n + self.g.n_vertex
            inside = (idx >= 0) & (idx < 2 * self.g.n_vertex)
            Y[inside] += np.moveaxis(Yd[:, idx[inside]], 0, 1)
        return Y

    def _perturbed(self, line, Ys, Yd, m, n, model=False):
        """D(nu) = G(nu + O) Y(nu) G(nu) at the fermionic indices n (1-D), O = m: (n, R, N, N). With
        model=True the model line and the static part of the direction alone."""
        at = line.model if model else line.at
        Y = np.broadcast_to(Ys, (len(n),) + Ys.shape) if model else self._shifted_direction(Ys, Yd, n)
        return (at(n + m)[:, None] @ Y) @ at(n)[:, None]

    def triangle(self, t, vertex_static, m, pos=None, at_pos=False):
        """_triangle, computed once for two calls in a row on this engine and thread that ask for the same line
        tangent (by identity), transfer, boson positions and static vertex (by value): SG-Gamma/W's polarizability
        and vertex tangents ask for the same triangle one after the other (_polarizability, _solve_vertex). The result
        is kept read-only, so that a caller that would change it in place fails, beside the triangle's own kept parts
        (_triangle_parts, which release() drops), with the line tangent itself, so that no later engine or tangent can
        pass for them, and it serves one more call. The static vertex is held by reference and compared by value: a
        copy would cost n_b N_aux N^2 numbers a triangle, and no caller changes it in place. Without 'shared_triangle'
        in REORDERINGS every call computes its own. at_pos: vertex_static holds the static vertex at the positions pos
        alone, (len(pos), Q, N, N), in place of the whole boson grid (_solve_vertex_targets, a block of the factors)."""
        def compute():
            # at_pos only where it is set, so that _triangle's callers and wrappers without it keep their calls
            return (self._triangle(t, vertex_static, m, pos, at_pos=True) if at_pos
                    else self._triangle(t, vertex_static, m, pos))

        if 'shared_triangle' not in REORDERINGS:
            return compute()
        key = (int(m), np.asarray(self._positions(pos), dtype=np.int64).tobytes(), bool(at_pos))
        parts = self._triangle_parts
        kept = getattr(parts, 'shared', None)
        parts.shared = None                   # a kept result serves one more call, a miss replaces it
        if (kept is not None and kept[0] is t and kept[1] == key and kept[2].shape == vertex_static.shape
                and np.array_equal(kept[2], vertex_static)):
            return kept[3]
        kept = None                           # dropped before the next one is built, so that two are never held
        out = compute()
        out.flags.writeable = False
        parts.shared = (t, key, vertex_static, out)
        return out

    def _triangle(self, t, vertex_static, m, pos=None, at_pos=False):
        """T[w, R, Q] = (1/beta) sum_nu [G(nu+w+O) Y(nu+w) G(nu+w) Gamma(w) G(nu) + G(nu+w+O) Gamma(w) G(nu+O) Y(nu) G(nu)]
        over the boson positions pos (the whole boson grid for None), for the transfer O = m: (len(pos), R, Q, N, N).
        vertex_static holds the static vertex on the whole boson grid, or at the positions pos alone (at_pos). The
        vertex Gamma(w) is static.
        With D(nu) = G(nu + O) Y(nu) G(nu) the perturbed line, the two terms are
        sum_nu' D(nu') Gamma(w) G(nu' - w) and sum_nu G(nu + w + O) Gamma(w) D(nu): the model line's exact
        sums with the static direction, plus D G - D_m G_m = (D - D_m) G + D_m (G - G_m) (and its mirror)
        summed where it lives. The vertex sits between the two lines of each sum, so the sum over nu runs first,
        into one N^2 x N^2 map per w over the line's pair and the direction's (E[w][(R, a, b), (c, d)] =
        sum_nu D(nu)_{R ab} G(nu - w)_{cd} and its mirror), one matrix product over nu per block of w, and the map
        then meets Gamma(w) once over the pair (b, c): R N^4 (n + Q) products per w in place of R Q n N^3.
        The parts that do not depend on w are kept, one per thread, for the last (t, m) (a transfer asks for its
        blocks of w in turn)."""
        line = t.line
        Ys, Yd = self._direction(t, m)
        pos = self._positions(pos)
        w = self.bosons[pos]
        if not at_pos:
            vertex_static = vertex_static[pos]
        out = self._triangle_model(line, Ys, vertex_static, w, m)
        if line.dyn is None and Yd is None:
            return out
        g = self.g
        nf = g.n_fermion
        N, R, Q = self.ctx.N, self.seed.nsrc, vertex_static.shape[1]
        nD = np.arange(-nf - abs(m), nf + abs(m))
        dynamic = line.dyn is not None
        span = nf + g.m_boson + abs(m) + 1
        last = self._triangle_parts
        # the parts of the last (t, m), kept with t itself, so that a later tangent cannot pass for it
        if getattr(last, 't', None) is not t or last.m != m:
            last.t, last.m, last.value = None, None, None
            # the perturbed line minus its model, where they differ
            Dd = self._perturbed(line, Ys, Yd, m, nD) - self._perturbed(line, Ys, Yd, m, nD, model=True)
            # the model's perturbed line wherever it meets a line that differs from its model
            Dm = self._perturbed(line, Ys, None, m, np.arange(-span, span), model=True) if dynamic else None
            last.value, last.t, last.m = (Dd, Dm), t, m
        Dd, Dm = last.value
        if dynamic:
            dG = line.G - line.model(g.fermion_n)                                          # (ng, N, N)
        acc = np.zeros_like(out)
        NN, RNN = N * N, R * N * N
        Dd_left = np.moveaxis(Dd, 0, -1).reshape(RNN, -1)                                   # [(R a b), nu]
        Dd_right = Dd.reshape(len(nD), RNN)                                                 # [nu, (R c d)]
        if dynamic:
            dG_pairs = dG.reshape(len(dG), NN)                                              # [nu, (c d)]
        gam = np.swapaxes(vertex_static.reshape(len(w), Q, NN), 1, 2)                     # [w, (b c), Q]
        # blocks of w sized once for every transfer: blocks that grew by one frequency per transfer made the macOS
        # allocator keep each freed block (1.7 GB resident for H2/STO-3G at milestone 2's grids, 0.35 GB alive)
        nD_max = 2 * (nf + max(abs(m), g.m_vertex))
        per_w = 16 * (4 * R * N ** 4 + 2 * nD_max * NN + (4 * nf * RNN if dynamic else 0))
        for sl in self._wblocks(per_w, len(w)):
            ww = w[sl]
            b = len(ww)
            # E[w][(R a b), (c d)] = sum_nu (D - D_m)(nu)_{R ab} G(nu - w)_{cd}, and for a line that differs from its
            # model sum_ng D_m(ng + w)_{R ab} dG(ng)_{cd}
            E = Dd_left[None] @ line_at(line, nD[None, :] - ww[:, None]).reshape(b, len(nD), NN)   # (b, R N^2, N^2)
            if dynamic:
                Dl = np.stack([Dm[span + x - nf:span + x + nf] for x in ww])                # (b, ng, R, N, N)
                E += np.moveaxis(Dl, 1, -1).reshape(b, RNN, -1) @ dG_pairs[None]
            # the mirror, [(a b), (R c d)]: sum_nu G(nu + w + O)_{ab} (D - D_m)(nu)_{R cd} and sum_ng dG(ng)_{ab}
            # D_m(ng - w - O)_{R cd}
            Gr = line_at(line, nD[None, :] + ww[:, None] + m).reshape(b, len(nD), NN)
            F = np.swapaxes(Gr, 1, 2) @ Dd_right[None]                                     # (b, N^2, R N^2)
            if dynamic:
                Dr = np.stack([Dm[span - x - m - nf:span - x - m + nf] for x in ww]).reshape(b, -1, RNN)
                F += dG_pairs.T[None] @ Dr
            E = E.reshape(b, R, N, N, N, N) + F.reshape(b, N, N, R, N, N).transpose(0, 3, 1, 2, 4, 5)   # [R a b c d]
            # the vertex between the lines, over its pair (b c): out[w, R, Q, a, d]
            E = E.transpose(0, 1, 2, 5, 3, 4).reshape(b, RNN, NN) @ gam[sl]               # (b, (R a d), Q)
            acc[sl] += E.reshape(b, R, N, N, Q).transpose(0, 1, 4, 2, 3)
        return out + acc / g.beta

    def _wblocks(self, bytes_per_w, count=None):
        """Slices of count consecutive boson frequencies (the whole boson grid for None) whose arrays of
        bytes_per_w each fit Numerics.layout.tile_gb (HEDIN_TILE_GB when it is None)."""
        size = transfer_block_size(self.backend.numerics, bytes_per_w)
        nw = len(self.bosons) if count is None else count
        return [slice(s, min(s + size, nw)) for s in range(0, nw, size)]

    def _positions(self, pos):
        """The boson positions pos, or every position of the boson grid for None."""
        return np.arange(len(self.bosons)) if pos is None else np.asarray(pos)

    def _chain_blocks(self):
        """The boson positions in consecutive blocks whose tangent arrays, R N_aux N^2 complex numbers per position
        (R N_aux N n_t in n_t target columns), each fit the tile: a transfer builds and sums its tangents one block at a
        time (_sigma_terms)."""
        per = 16 * self.seed.nsrc * self.ctx.naux * self.ctx.N * self.nq
        return [np.arange(sl.start, sl.stop) for sl in self._wblocks(per)]

    def _nu_blocks(self, nn, bytes_per_nu):
        """The nn fermion frequencies of the vertex box in blocks whose arrays of bytes_per_nu each fit
        Numerics.layout.tile_gb: [None] for one block of all of them, else index arrays that each hold their own mirror
        images, nu_n = -nu_{-n-1}, in reversed order (one frequency and its image at least), so that a sum taken block
        by block keeps time reversal as the whole box's does (dlr.symmetric_grid, which dlr.pair_tail asks of its
        frequencies)."""
        half = nn // 2
        size = transfer_block_size(self.backend.numerics, 2 * bytes_per_nu)          # frequencies with their images
        if size >= half:
            return [None]
        return [np.concatenate([np.arange(half - j1, half - j0), np.arange(half + j0, half + j1)])
                for j0, j1 in ((j, min(j + size, half)) for j in range(0, half, size))]

    def _factor_chunks(self, count):
        """Slices of the vertex's Coulomb factors in blocks whose triangle, count positions x R x the block x N^2 complex
        numbers, fits Numerics.layout.tile_gb, one factor at least (_solve_vertex_targets)."""
        naux = self.ctx.naux
        size = min(naux, transfer_block_size(self.backend.numerics, 16 * count * self.seed.nsrc * self.ctx.N ** 2))
        return [slice(s0, min(s0 + size, naux)) for s0 in range(0, naux, size)]

    def _triangle_model(self, line, Ys, vertex_static, w, m):
        """The triangle on the model line with the static direction Y_s, summed exactly (triangle_weights), at the
        boson frequencies w (vertex_static there), in blocks of w: sum_b DA[w, a, b, c] Y[R, a, b] Gam[w, Q, b, c]
        as one product over b for each a, and sum_b DB[w, a, b, c] Gam[w, Q, a, b] Y[R, b, c] as one product over b
        for each c."""
        Y = to_eig(line, Ys)                                                       # (R, N, N)
        Gam = to_eig(line, vertex_static)                                          # (w, Q, N, N)
        N, R, Q = self.ctx.N, Y.shape[0], Gam.shape[1]
        DA = triangle_weights(line, (w + m, w, np.zeros_like(w)))                    # (w, a, b, c)
        DB = triangle_weights(line, (w + m, np.full_like(w, m), np.zeros_like(w)))
        out = np.empty((len(w), R, Q, N, N), dtype=complex)
        for sl in self._wblocks(16 * Q * N ** 3 * 4, len(w)):
            nb = len(w[sl])
            H = DA[sl, None] * Gam[sl, :, None]                                       # (b, Q, a, b', c)
            part = Y.transpose(1, 0, 2) @ H.transpose(2, 3, 0, 1, 4).reshape(N, N, -1)  # (a, R, b Q c)
            out[sl] = part.reshape(N, R, nb, Q, N).transpose(2, 1, 3, 0, 4)
            H = DB[sl, None] * Gam[sl, ..., None]                                     # (b, Q, a, b', c)
            part = H.transpose(4, 0, 1, 2, 3).reshape(N, -1, N) @ Y.transpose(2, 1, 0)  # (c, b Q a, R)
            out[sl] += part.reshape(N, nb, Q, N, R).transpose(1, 4, 2, 3, 0)
        return from_eig(line, out)

    def _vertex_static_all(self, vertex):
        return np.stack([vertex.static_at(m) for m in self.bosons])                 # (w, Q, N, N)

    def _vertex_static_block(self, vertex, pos, factors=slice(None)):
        """The static vertex at the boson positions pos for the Coulomb factors `factors`, (len(pos), n_f, N, N): the
        rows of _vertex_static_all there, to the bit (bare + static, added in static_at's order), built without the
        whole boson grid, which a run with targets never holds (n_b N_aux N^2 complex numbers, 120 GB for CH4 in
        aug-cc-pVTZ)."""
        ctx = self.ctx
        if vertex.cols is not None:
            raise ValueError('the static vertex of a vertex in target columns has no full pairs to give')
        rows = np.arange(ctx.naux)[factors]
        out = np.zeros((len(pos), len(rows), ctx.N, ctx.N), dtype=complex)
        if vertex.bare:
            out = out + ctx.B[rows][None]
        if isinstance(vertex.static, PairVertex):
            out = out + vertex.static.block(ctx.grids.boson_index(self.bosons[pos]), rows)
        elif vertex.static is not None:
            out = out + vertex.static[ctx.grids.boson_index(self.bosons[pos])][:, rows]
        return out

    def _vertex_static_columns(self, vertex):
        """The static vertex on the whole boson grid in the target columns alone, (n_b, N_aux, N, n_t): the columns
        cols of _vertex_static_all, to the bit, one boson frequency at a time (a PairVertex makes them alone)."""
        if isinstance(vertex.static, PairVertex):
            out = vertex.static.columns(self.cols)
            return out + self.ctx.B[..., self.cols][None] if vertex.bare else out
        return np.stack([vertex.static_at(m)[..., self.cols] for m in self.bosons])

    # ----------------------------------------------------------------------- bosons
    def _polarizability(self, G, vertex):
        tG, tV = self(G), self(vertex)
        if (tG is None or tG.Y is None) and tV is None:
            return None
        B, N = self.ctx.B, self.ctx.N
        gam = self._vertex_static_all(vertex)
        Xd = vertex.dyn                       # a part on the vertex box (cycle 2's vertices), or None
        Bt = B.transpose(0, 2, 1).reshape(B.shape[0], -1)                            # B^P_ba over (a, b)

        def at(k, pos):
            m = self.transfers[k]
            pos = self._positions(pos)
            S = np.zeros((len(pos), self.seed.nsrc, self.ctx.naux, self.ctx.N, self.ctx.N), dtype=complex)
            if tG is not None and tG.Y is not None:
                S += self.triangle(tG, gam, m, pos)
                if Xd is not None:
                    S += self._box_triangle(G, tG, Xd, m, pos)
            if tV is not None:
                S += self._chi_shifted(G, tV.at(k, pos), m, self.bosons[pos])
                box = tV.box_at(k)
                if box is not None:
                    S += self._box_chi_shifted(G, box, m, pos)
            out = (S.reshape(-1, N * N) @ Bt.T).reshape(S.shape[:3] + (-1,))          # (w, R, Q, P)
            return self.ctx.spin * np.swapaxes(out, 2, 3)                             # a loop over both spins
        return BosonTangent(at)

    def _chi_shifted(self, line, X, m, w):
        """(1/beta) sum_nu G(nu + w + O) X(w) G(nu) for X (len(w), R, Q, N, N) at the boson frequencies w, O = m."""
        if line.dyn is not None:
            N = self.ctx.N
            return np.stack([(X[i].reshape(-1, N * N) @ line.pair_map(wi + m).reshape(N * N, N * N).T).reshape(X[i].shape)
                             for i, wi in enumerate(w)])
        F = pair_weights(line, w + m)                                               # (w, N, N)
        Xt = to_eig(line, X)
        return from_eig(line, Xt * F[:, None, None])

    def _box_chi_shifted(self, line, Xd, m, pos):
        """(1/beta) sum_{nu in the box} G(nu + w + O) X_d(nu; w) G(nu) for a vertex tangent's part on the vertex box,
        X_d (2 m_vertex + 1, R, Q, 2 n_vertex, N, N), at the boson positions pos that lie in the box (zero at the
        others), O = m: the tangent of the pair density's box part, which the backend sums over the box alone
        (Line.box_sum, no tail). (len(pos), R, Q, N, N)."""
        g = self.g
        out = np.zeros((len(pos),) + Xd.shape[1:3] + Xd.shape[-2:], dtype=complex)
        for i, p in enumerate(np.asarray(pos)):
            w = int(self.bosons[p])
            if abs(w) <= g.m_vertex:
                out[i] = line.box_sum(Xd[w + g.m_vertex], w + m)
        return out

    def _box_triangle(self, line, t, Xd, m, pos):
        """T[w, R, Q] = (1/beta) sum_nu [G(nu+w+O) Y(nu+w) G(nu+w) X_d(nu; w) G(nu)
        + G(nu+w+O) X_d(nu+O; w) G(nu+O) Y(nu) G(nu)] for the vertex's part on the box, X_d (2 m_vertex + 1, Q,
        2 n_vertex, N, N), at the boson positions pos that lie in the vertex box (zero at the others), O = m: the
        tangent of the pair density's box part, which the backend sums over the box alone (Line.box_sum, no tail).
        (len(pos), R, Q, N, N)."""
        g = self.g
        Ys, Yd = self._direction(t, m)
        n = g.vertex_n
        out = np.zeros((len(pos), self.seed.nsrc, Xd.shape[1], self.ctx.N, self.ctx.N), dtype=complex)
        Dn = self._perturbed(line, Ys, Yd, m, n - m)                 # D(nu) = G(nu + O) Y(nu) G(nu) at nu = n - O
        Gn = line.at(n)
        for i, p in enumerate(np.asarray(pos)):
            w = int(self.bosons[p])
            if abs(w) > g.m_vertex:
                continue
            X = Xd[w + g.m_vertex][:, :, None]                         # (Q, n, 1, N, N)
            D = self._perturbed(line, Ys, Yd, m, n + w)                # (n, R, N, N): G(n+w+O) Y(n+w) G(n+w)
            first = ((D[None] @ X) @ Gn[None, :, None]).sum(axis=1)                    # (Q, R, N, N)
            second = ((line.at(n + w)[None, :, None] @ X) @ Dn[None]).sum(axis=1)
            out[i] = np.swapaxes(first + second, 0, 1) / g.beta
        return out

    def _screen(self, M):
        tP = self(M.recipe[1])
        if tP is None:
            return None

        def at(k, pos):
            m = self.transfers[k]
            pos = self._positions(pos)
            dP = tP.at(k, pos)
            out = np.zeros_like(dP)
            j = self.g.boson_index(self.bosons[pos] + m)
            ok = (j >= 0) & (j < len(self.bosons))
            out[ok] = (M.data[j[ok]][:, None] @ dP[ok]) @ M.data[pos[ok]][:, None]
            return out
        return BosonTangent(at)

    # ---------------------------------------------------------------------- vertices
    def _solve_vertex(self, vertex, G, K):
        """The tangent of a vertex solved with a static kernel K at the line G, dGam = A^-1 K Theta at each boson
        frequency w, with A = 1 - K chi(w + O), chi the line's pair propagator and Theta the triangle. With 'solve' in
        REORDERINGS, where the triangles bring more right-hand sides than K (R N_aux > N^2), X = A^-1 K is solved
        first, N^2 right-hand sides, and then Theta X^T formed: N_aux^2 N^4 fewer multiply-adds per frequency for the
        derivative along the map (R = N_aux). Where chi is diagonal (the start line in the start's orbitals, its pair
        sum the weights F), K chi is K's columns scaled by F, the dense product with its zeros left out (bitwise the
        dense product on H2/6-31G, test_hedin_cycles_speedups). There, on a context with the start orbitals' pair
        irreps (PAIR_BLOCKS), the solve and the product run one pair irrep at a time (_solve_vertex_blocks). In target
        columns (cols) the rows of A^-1 K that they need alone (_solve_vertex_targets)."""
        if not K.is_static:
            if self.cols is not None:
                raise NotImplementedError('no vertex tangent in target columns for a kernel at fixed form: its inner '
                                          'GMRES needs the tangent in every pair')
            return self._solve_vertex_dynamic(vertex, G, K)
        tG = self(G)
        if K.coefficients == (0.0, 0.0) or tG is None or tG.Y is None:
            return None
        N, naux, R = self.ctx.N, self.ctx.naux, self.seed.nsrc
        if self.cols is not None:
            diagonal = G.dyn is None and identity_basis(G)
            blocks = self.ctx.pair_blocks if PAIR_BLOCKS and diagonal else None
            return self._solve_vertex_targets(vertex, G, tG, K, diagonal, blocks)
        first = 'solve' in REORDERINGS and R * naux > N * N
        diagonal = 'solve' in REORDERINGS and G.dyn is None and identity_basis(G)
        blocks = self.ctx.pair_blocks if PAIR_BLOCKS and first and diagonal else None
        if blocks is not None:
            K_blocks = self._kernel_blocks(K, blocks)
            self.backend.pair_blocks_info['blocked' if K_blocks is not None else 'dense'] += 1
            if K_blocks is not None:
                return self._solve_vertex_blocks(vertex, G, tG, blocks, K_blocks)
        Kmat = K.static_matrix()
        gam = self._vertex_static_all(vertex)
        eye = np.eye(N * N)
        weighted = diagonal and self.backend.numerics.hedin.weighted_pairs

        def at(k, pos):
            m = self.transfers[k]
            pos = self._positions(pos)
            w = self.bosons[pos]
            T = self.triangle(tG, gam, m, pos)                                           # (w, R, Q, N, N)
            F = pair_weights(G, w + m) if G.dyn is None else None                        # (w, N, N)
            out = np.empty((len(pos), R, naux, N, N), dtype=complex)
            for i, wi in enumerate(w):
                if weighted:                   # the BSE in the pairs that carry weight (weighted_pairs)
                    f = F[i].reshape(N * N)
                    P = weighted_pairs(f)
                    if first:
                        X = weighted_rows(Kmat, f, slice(None), P)
                        out[i] = (T[i].reshape(R * naux, N * N) @ X.T).reshape(R, naux, N, N)
                    else:
                        rhs = Kmat @ T[i].reshape(R * naux, N * N).T
                        out[i] = weighted_solve(Kmat, f, rhs, P).T.reshape(R, naux, N, N)
                    continue
                if diagonal:
                    A = eye - Kmat * F[i].reshape(1, N * N)        # chi = diag(F) in the (a, b) pair order
                else:
                    chi = _pair_matrix(G, F[i]) if F is not None else G.pair_map(wi + m).reshape(N * N, N * N)
                    A = eye - Kmat @ chi
                if first:
                    out[i] = (T[i].reshape(R * naux, N * N) @ np.linalg.solve(A, Kmat).T).reshape(R, naux, N, N)
                else:
                    rhs = Kmat @ T[i].reshape(R * naux, N * N).T
                    out[i] = np.linalg.solve(A, rhs).T.reshape(R, naux, N, N)
            return out
        return VertexTangent(at)

    def _kernel_blocks(self, K, blocks):
        """The static kernel's diagonal blocks over the pair irreps (each n_G x n_G, from K applied to the unit fields
        of the block's pairs, the columns of K on them), or None with the flag 'hedin_pair_blocks_broken' where the
        blocks do not partition the N^2 orbital pairs (the blocked solve would leave the missing pairs' columns
        unset) or a column has an element outside its block: a context whose irreps the factors or the start's
        orbitals do not keep exactly, which the system and the start line rule out, or whose blocks were changed by
        hand. The solve is then dense."""
        N = self.ctx.N
        if not np.array_equal(np.sort(np.concatenate(blocks)), np.arange(N * N)):
            flag('hedin_pair_blocks_broken', 'the pair blocks do not partition the orbital pairs: the vertex solve '
                 'runs dense', HedinIrrepsWarning)
            return None
        out, outside, worst = [], np.ones(N * N, dtype=bool), 0.0
        for p in blocks:
            unit = np.zeros((len(p), N * N))
            unit[np.arange(len(p)), p] = 1.0
            columns = K.static_apply(unit.reshape(len(p), N, N)).reshape(len(p), N * N).T       # K[:, p]
            outside[p] = False
            if outside.any():
                worst = max(worst, float(np.abs(columns[outside]).max()))
            outside[p] = True
            out.append(columns[p])
        if worst > 0.0:
            flag('hedin_pair_blocks_broken', f'the static kernel couples two pair irreps of the start\'s orbitals '
                 f'(an element of {worst:.1e}), so its blocks are not exact: the vertex solve runs dense',
                 HedinIrrepsWarning)
            return None
        return out

    def _solve_vertex_blocks(self, vertex, G, tG, blocks, K_blocks):
        """_solve_vertex where 'solve' takes X = A^-1 K first with chi = diag(F) and K is block diagonal over the
        pair irreps (PAIR_BLOCKS): at each boson frequency, block by block, A_G = 1 - K_G diag(F_G) and
        dGam[..., G] = Theta[..., G] X_G^T with X_G = A_G^-1 K_G, the dense product with the exact zeros between the
        blocks left out."""
        N, naux, R = self.ctx.N, self.ctx.naux, self.seed.nsrc
        gam = self._vertex_static_all(vertex)
        eyes = [np.eye(len(p)) for p in blocks]
        weighted = self.backend.numerics.hedin.weighted_pairs

        def at(k, pos):
            m = self.transfers[k]
            pos = self._positions(pos)
            w = self.bosons[pos]
            T = self.triangle(tG, gam, m, pos)                                           # (w, R, Q, N, N)
            F = pair_weights(G, w + m).reshape(len(pos), N * N)
            out = np.empty((len(pos), R, naux, N, N), dtype=complex)
            for i in range(len(pos)):
                Ti, oi = T[i].reshape(R * naux, N * N), out[i].reshape(R * naux, N * N)
                keep = np.zeros(N * N, dtype=bool)
                if weighted:                   # the pairs that carry weight, against the largest weight of all blocks
                    keep[weighted_pairs(F[i])] = True
                for p, Kp, eye in zip(blocks, K_blocks, eyes):
                    if weighted:
                        X = weighted_rows(Kp, F[i, p], slice(None), np.flatnonzero(keep[p]))
                        oi[:, p] = Ti[:, p] @ X.T
                        continue
                    oi[:, p] = Ti[:, p] @ np.linalg.solve(eye - Kp * F[i, p][None, :], Kp).T
            return out
        return VertexTangent(at)

    def _target_rows(self):
        """The orbital pairs (s, q) of the target columns q as row-major pair indices s N + q: (N, n_t)."""
        N = self.ctx.N
        return np.arange(N)[:, None] * N + self.cols[None, :]

    def _solve_vertex_targets(self, vertex, G, tG, K, diagonal, blocks):
        """_solve_vertex in the target columns alone (cols): dGam^{RQ}_sq = sum_cd X_(s,q),(c,d) Theta^{RQ}_cd for the
        target columns q, with X = A^-1 K and A = 1 - K chi(w + O). Since (1 - K chi)^-1 K = K (1 - chi K)^-1, the rows
        (s, q) of X are K's rows (s, q) times (1 - chi K)^-1: one solve with N n_t right-hand sides at each boson
        frequency, where 'first' solves N^2, and their product with the triangle forms N n_t columns where 'first' forms
        N^2, R N_aux N^3 n_t multiply-adds per frequency in place of R N_aux N^4. The triangle is still needed in every
        pair. It is made one block of the vertex's Coulomb factors at a time (_factor_chunks), so that a transfer holds a
        block of it that fits Numerics.layout.tile_gb beside the result's n_t columns, from the static vertex at those
        positions and factors alone (_vertex_static_block): the run never holds it on the whole boson grid. With
        Numerics.hedin.weighted_pairs on a diagonal chi, the rows come from the Woodbury identity in the pairs that carry
        weight (weighted_rows), a solve of |P| unknowns in place of N^2. Where chi is diagonal (diagonal,
        the start line: chi K is K's rows scaled by the pair weights F) and blocks gives the context's pair blocks
        (PAIR_BLOCKS), K and chi K are block diagonal over them, and each block's rows come from that block's own solve
        and meet the triangle in that block's pairs alone."""
        N, naux, R = self.ctx.N, self.ctx.naux, self.seed.nsrc
        nq = self.nq
        rows = self._target_rows().ravel()                       # (N n_t,) in the order (s, q)
        K_blocks = None
        if blocks is not None:
            K_blocks = self._kernel_blocks(K, blocks)
            self.backend.pair_blocks_info['blocked' if K_blocks is not None else 'dense'] += 1
        if K_blocks is not None:
            where = np.full(N * N, -1)
            where[rows] = np.arange(N * nq)
            # per block with target pairs: its pairs, the target pairs' places in it and in the result, its K block
            parts = [(p, np.flatnonzero(where[p] >= 0), where[p][where[p] >= 0], Kp)
                     for p, Kp in zip(blocks, K_blocks) if (where[p] >= 0).any()]
        else:
            Kmat = K.static_matrix()
            K_rows = Kmat[rows]                                  # (N n_t, N^2)
            diag = np.diag_indices(N * N)

        weighted = diagonal and self.backend.numerics.hedin.weighted_pairs

        def at(k, pos):
            m = self.transfers[k]
            pos = self._positions(pos)
            w = self.bosons[pos]
            F = pair_weights(G, w + m) if G.dyn is None else None                       # (w, N, N)
            xs = []                     # the rows (s, q) of X at each position, dense or per block
            for i, wi in enumerate(w):
                f = None if F is None else F[i].reshape(N * N)
                if weighted:                   # the pairs that carry weight (weighted_pairs), Woodbury
                    keep = np.zeros(N * N, dtype=bool)
                    keep[weighted_pairs(f)] = True
                    if K_blocks is not None:
                        xs.append([(p, o, weighted_rows(Kp, f[p], loc, np.flatnonzero(keep[p])))
                                   for p, loc, o, Kp in parts])
                    else:
                        xs.append(weighted_rows(Kmat, f, rows, np.flatnonzero(keep)))
                    continue
                if K_blocks is not None:
                    xs.append([(p, o, np.linalg.solve((np.eye(len(p)) - f[p][:, None] * Kp).T, Kp[loc].T).T)
                               for p, loc, o, Kp in parts])
                    continue
                if diagonal:
                    M = F[i].reshape(N * N, 1) * Kmat                # chi K, chi = diag(F) in the (a, b) order
                else:
                    chi = _pair_matrix(G, F[i]) if F is not None else G.pair_map(wi + m).reshape(N * N, N * N)
                    M = chi @ Kmat
                M *= -1
                M[diag] += 1                                         # 1 - chi K, without an identity of N^4
                xs.append(np.linalg.solve(M.T, K_rows.T).T)
                del M
            out = np.empty((len(pos), R, naux, N, nq), dtype=complex)
            gam = self._vertex_static_block(vertex, pos)             # the static vertex at these positions alone
            for qs in self._factor_chunks(len(pos)):
                # the triangle of a block of factors
                T = self.triangle(tG, gam[:, qs], m, pos, at_pos=True)
                width = qs.stop - qs.start
                for i in range(len(pos)):
                    Ti = T[i].reshape(R * width, N * N)
                    if K_blocks is None:
                        res = Ti @ xs[i].T
                    else:
                        res = np.zeros((R * width, N * nq), dtype=complex)
                        for p, o, Xp in xs[i]:
                            res[:, o] = Ti[:, p] @ Xp.T
                    out[i][:, qs] = res.reshape(R, width, N, nq)
                del T
            return out
        return VertexTangent(at)

    def _apply_kernel(self, K, L):
        """The tangent of K L for a static kernel K and L = G Gam G: K applied to the triangle and to the pair sum of
        the vertex's tangent. With 'fixed_point' in REORDERINGS, where Gam was solved with this K at this line
        (Gam = B + K L, the BSE's fixed point), K L is the vertex's own correction and its tangent the vertex's,
        K (Theta + chi dGam) = dGam since (1 - K chi) dGam = K Theta, as _apply_kernel_dynamic has it for a dynamic
        kernel: SG-I/L's second triangle and the kernel's application drop. A kernel with no coefficients keeps the
        code below, whose zeros _solve_vertex does not give (it gives None)."""
        if not K.is_static:
            if self.cols is not None:
                raise NotImplementedError('no tangent of a kernel at fixed form applied to L in target columns: it '
                                          'needs the vertex tangent in every pair')
            return self._apply_kernel_dynamic(K, L)
        v = L.vertex
        if ('fixed_point' in REORDERINGS and v.recipe[0] == 'solve_vertex' and v.recipe[1] is L.line
                and v.recipe[2] is K and K.coefficients != (0.0, 0.0)):
            return self(v)
        if self.cols is not None:
            raise NotImplementedError('no tangent of K L in target columns away from the fixed point of its vertex\'s '
                                      'BSE (\'fixed_point\' in REORDERINGS): K meets the vertex tangent in every pair')
        tL = self(L)
        tG, tV = tL.line_tangent, tL.vertex_tangent
        if (tG is None or tG.Y is None) and tV is None:
            return None
        gam = self._vertex_static_all(L.vertex)

        def at(k, pos):
            m = self.transfers[k]
            pos = self._positions(pos)
            S = np.zeros((len(pos), self.seed.nsrc, self.ctx.naux, self.ctx.N, self.ctx.N), dtype=complex)
            if tG is not None and tG.Y is not None:
                S += self.triangle(tG, gam, m, pos)
            if tV is not None:
                S += self._chi_shifted(L.line, tV.at(k, pos), m, self.bosons[pos])
            return K.static_apply(S)
        return VertexTangent(at)

    # ------------------------------------------------------------------ self-energies
    def _sigma_terms(self, G, coupling, vertex, dcoupling, t_vertex, bare_with_correction):
        """The part of the self-energy tangent that depends on nu, on the vertex box for the transfers of
        the vertex box: -(1/beta) sum_w [ C(w) dG(nu+w; O) Gam(w) + dC(w; O) G(nu+w) Gam(w)
        + C(w) G(nu+w+O) dGam(w; O) ], where C^Q(w) = coupling(w) (the bare interaction B^Q for None, and with
        it added to its vertex correction when bare_with_correction) and dC comes from dcoupling(k, O, positions)
        (_coupling_block), block by block.

        The first term, dG = G(nu+w+O) Y G(nu+w), splits by the parts of the direction Y: its static part meets
        sum_{w, Q} [C^Q(w) G(nu+w+O)] (x) [G(nu+w) Gam^Q(w)], summed into one N^2 x N^2 map per nu before it meets
        Y (_pair_operator), and its part on the vertex box meets the same pairs only where nu + w lies in the box.

        dC and dGam decay as 1/(i w) (a triangle whose third line carries w), so the last two terms
        are completed beyond the summed range as in backend._three_point_sigma: the two factors side by
        side decay as Z_1 / (i w), Z_1 is taken from the two ends of the range, and the line between them
        is summed exactly (backend.tail_weights). At Omega = 0 this is the derivative of the self-energy's
        own tail. Without it the tangent of H2's Sigma^(1) from (HF) misses its finite differences by
        1.2e-3 at m_boson = 128, falling as 1/m_boson (on the dimer the coefficient vanishes).

        A vertex with a part on the vertex box, Gam_d(nu; w) for the transfers w of the box (cycle 2's vertices, met
        from cycle 3 on), adds the first two terms with Gam_d in place of Gam where nu and w lie in the box,
        -(1/beta) sum_{w in the box} [C_d(w) dG(nu+w; O) Gam_d(nu; w) + dC(w; O) G(nu+w) Gam_d(nu; w)], with
        C_d = C + v where the bare interaction meets the vertex's correction (bare_with_correction), and the tangents
        of their tail beyond the box, which backend._three_point_sigma sums from the box's ends +-m_vertex: the
        perturbed line's, which carries the static direction alone there (tail_pair_weights), and dC's at the ends.
        A vertex that depends on the leaf there (cycle 3: the tangents of cycle 2's along-map results and of
        Gamma^(2), BoxVertexTangent) adds its tangent's box part, -(1/beta) sum_{w in the box} C_d(w) G(nu+w+O)
        dGam_d(nu; w; O), and that term's tail beyond the box from its ends, with the line summed exactly at nu + O.

        Within a transfer, dC and dGam are built for one block of boson positions at a time (_chain_blocks: the
        positions of W's tangent for dC, which reaches the coupling at w + O, and those of dGam), each block summed
        into the result before the next is made, so that a transfer holds its tangents for one block of boson
        frequencies and not for the whole grid. The ends of the range, which the tails need, are kept as their
        blocks pass. The transfers are independent and run over _each_transfer, each writing its own row of the
        result. Where time reversal holds (_mirrored), only the transfers m >= 0 are computed, and the others
        follow from X(nu_n; Omega_-m) = conj X(nu_{-n-1}; Omega_m).

        Inside mpi_grid.distributed(comm) each rank computes a contiguous share of those transfers over its own workers,
        and every rank ends with every rank's rows, moved verbatim (allgather_ranges): one run over several nodes, one
        rank a node, the same bits for any number of ranks where their inputs are (the backend locksteps the start, and
        run_comm refuses one that was built outside the ranks' block).
        With a closing line (the engine's, in target columns) a transfer's part is met by that line and the bare
        interaction before it is dropped, and the result is that sum (BoxSum) in place of the part itself.

        On the start line (no self-energy part, its model's eigenvectors the identity), G(nu) = diag g(nu) with
        g_b(nu) = 1/(i nu - x_b), and the sums take two exact reorderings (REORDERINGS). The static direction's map
        comes from partial fractions whose sums over w run once per call ('fractions', _static_fractions, in blocks of
        their own, fraction_block_bytes), n_box N^4 per transfer to assemble it where the direct product costs
        n_box n_b N_aux N^4. The sums with dC and dGam
        contract the factors first ('box_sums'), E[w, b, (R a), d] = sum_Q dC^{RQ}_ab(w) Gam^Q_bd(w) (and
        E'[w, s, a, (R q)] = sum_Q full^Q_as(w) dGam^{RQ}_sq(w)), which the line then meets over (w, b),
        N_aux^2 N^3 + n_box N_aux N^3 per boson frequency in place of n_box N_aux^2 N^3.

        A run that takes the closed boson sums (MatsubaraBackend.closed_sums) adds S1's DLR tail beyond the boson grid
        to the static map on the start line (dlr.pair_tail), and step B sums S2 and S3 there over every integer w from
        their summands at the nodes of the transfer's two bases (dlr.StepBBasis), the node weights in place of the
        line's weights, the nodes in blocks that fit the tile as the chain's. Where both sums run (SG-Gamma/W), the
        blocks hold the union of their nodes (SHARED_STEPB_NODES): S2's coupling computes the vertex tangent at S2's
        nodes on its way (the polarizability's tangent inside W's), and S3 reads those rows (PerTransfer.kept) and calls
        the vertex tangent at its other nodes alone, so that each node meets the vertex tangent and its triangle once
        (He/cc-pVDZ at m_boson 56: 751 positions over the transfers in place of 1220, W's tangent at S2's 628).

        In target columns (cols) the result's last index d runs over them alone: the static vertex meets the perturbed
        line in its columns d (gam_q, corr_q), and the vertex tangent arrives in them (_solve_vertex_targets). A
        perturbed coupling and a vertex with a part on the box need the vertex tangent in every pair, and are refused."""
        ctx, g = self.ctx, self.g
        B, N, R = ctx.B, ctx.N, self.seed.nsrc
        n = g.vertex_n
        nn = len(n)
        bare_part = bare_with_correction and (vertex.static is not None or not vertex.bare)
        tG = self(G)
        nq = self.nq                                     # the result's columns: N, or the n_t target columns
        if self.cols is None:
            gam = self._vertex_static_all(vertex)                                      # (w, Q, N, N)
            corr = gam - (B[None] if vertex.bare else 0)
            gam_q, corr_q = gam, corr
        else:
            if dcoupling is not None or vertex.dyn is not None or isinstance(t_vertex, BoxVertexTangent):
                raise NotImplementedError('no self-energy tangent in target columns with a perturbed coupling or a '
                                          'vertex with a part on the vertex box: they need the vertex tangent in every '
                                          'pair')
            # the static vertex in the target columns alone, never on the whole grid in every pair (the rest of this
            # method reads it in every pair only on dcoupling's paths, refused here)
            gam = None
            gam_q = self._vertex_static_columns(vertex)                                # (w, Q, N, n_t)
            corr_q = gam_q - (B[None][..., self.cols] if vertex.bare else 0) if bare_part else None
        if coupling is None:                  # the bare interaction, one copy for every boson frequency
            C = np.broadcast_to(B[None], (len(self.bosons),) + B.shape)
        else:
            C = np.stack([coupling(w) for w in self.bosons])                           # (w, Q, N, N)
        Q = C.shape[1]
        Xd = vertex.dyn                       # the vertex's part on the vertex box (cycle 2's vertices), or None
        if Xd is not None or isinstance(t_vertex, BoxVertexTangent):
            vb = g.vertex_m
            ivb = g.boson_index(vb)
            Cd = C[ivb] + (B[None] if bare_with_correction else 0)                    # (box transfers, Q, N, N)
            ends = {int(e): j for j, e in enumerate(vb) if abs(e) == g.m_vertex}       # the box's ends, for the tails
        if Xd is not None:
            Td = self.backend.tail_weights(G, n, g.m_vertex)                           # the line's tail beyond the box
            nd = np.arange(-g.n_vertex - g.m_vertex, g.n_vertex + g.m_vertex)          # nu + w over the box
        mb = g.m_boson
        per_w = 16 * N * nq * nn * Q * SIGMA_PRODUCT_ARRAYS  # the products' arrays per boson frequency
        blocks = self._wblocks(per_w)
        chain = self._chain_blocks() if (dcoupling is not None or t_vertex is not None) else []
        seeded = tG is not None and tG.Y is not None
        full = None if t_vertex is None else (C + B[None] if bare_with_correction else C)

        def lines(pos, shift=0):
            """G(nu + w + shift) for the box's nu and the boson positions pos: (len(pos), n, N, N)."""
            return line_at(G, n[None, :] + self.bosons[pos][:, None] + shift)

        def node_blocks(count):
            """Slices of count nodes in blocks whose tangent arrays fit the tile, as the chain's (_chain_blocks)."""
            size = transfer_block_size(self.backend.numerics, 16 * R * ctx.naux * N * nq)
            return [slice(s0, min(s0 + size, count)) for s0 in range(0, count, size)]

        # the start line, diagonal: its sums take the reordered forms (the docstring's last paragraph)
        start = G.dyn is None and identity_basis(G)
        box_sums, use_fractions = start and 'box_sums' in REORDERINGS, start and 'fractions' in REORDERINGS
        x = G.x                                                                        # its levels relative to mu

        def weights(nf, pos):
            """g_b(nu + w) on the start line for the fermionic indices nf (1-D) and the boson positions pos:
            (len(pos), N, len(nf)), as Line.model computes it."""
            iv = 1j * g.nu(nf[None, :] + self.bosons[pos][:, None])
            return 1.0 / (iv[:, None, :] - x[None, :, None])

        self.mirrored = self._mirrored(G, None if coupling is None else C, gam, tG, Xd, vertex)
        comm, size, rank = self.backend.run_comm()
        if size > 1:                          # the ranks' shares follow from it: every rank takes rank 0's verdict
            self.mirrored = lockstep(self.mirrored)
        ks = [k for k, m in enumerate(self.transfers) if m >= 0] if self.mirrored else list(range(len(self.transfers)))
        shares = [contiguous_block(len(ks), r, size) for r in range(size)]
        own = ks[slice(*shares[rank])]                                                 # this rank's transfers
        last = len(self.transfers) - 1                   # the transfers run from -m_vertex to m_vertex
        # the result, transfer by transfer (in shared memory where the transfers run in forked processes), or, with a
        # closing line, its sums with it: rows (transfer, itself and its mirror image) and the tail's at the box's ends
        zeros = shared_zeros if self._forking(len(own)) else np.zeros
        closing = self.closing
        if closing is None:
            result = zeros((len(self.transfers), R, nn, N, nq), dtype=complex)
        else:
            if R != len(B):
                raise ValueError(f'a closing line meets one source per Coulomb factor, {len(B)}, not {R}')
            met, met_ends = zeros((len(ks), 2, nn, N, nq), dtype=complex), zeros((2, nn, N, nq), dtype=complex)
            Bt = B.transpose(1, 0, 2).reshape(N, -1)                                   # [p, (P, r)]
            T_end = self.backend.tail_weights(closing, n, g.m_vertex)                  # the line beyond the box
            closing_even = self.mirrored and dlr.line_even(closing)
            # the line at every nu + Omega of the box, made once: values[Omega + m_vertex:][:nn] at the transfer Omega
            closing_values = closing.at(np.arange(n[0] - g.m_vertex, n[-1] + g.m_vertex + 1))
            Y_own = shared_or_private(self.backend, len(own))((len(own), R, N, N), dtype=complex)

            per_nu = MET_ARRAYS * 16 * len(B) * N * nq

            def meet(values, d, mirror=False):
                """sum_P B^P line(nu) d^P(nu) for the line's values (n, N, N) and d (P, n, N, n_q): (n, N, n_q), the
                line first, N_aux n N^2 n_q multiply-adds, where the bare interaction first takes N_aux n N^3, in blocks
                of nu that fit the tile. mirror: for d's mirror image conj d(-nu) in place of d, without making it."""
                out = np.empty((nn, N, nq), dtype=complex)
                size = transfer_block_size(self.backend.numerics, per_nu)
                for i0 in range(0, nn, size):
                    v, di = values[i0:i0 + size], d[:, i0:i0 + size]
                    if mirror:                                                          # conj d(-nu) line(nu)
                        di = d[:, nn - i0 - len(v):nn - i0][:, ::-1]
                        v = v.conj()
                    Gd = np.matmul(v[None], di)                                         # (P, b, N, n_q)
                    part = real_product(Bt, Gd.transpose(0, 2, 1, 3).reshape(len(B) * N, -1)).reshape(
                        N, len(v), nq).transpose(1, 0, 2)
                    out[i0:i0 + size] = part.conj() if mirror else part
                return out
        fractions = None
        # the closed boson sums (cost lever 2, MatsubaraBackend.closed_sums): in a run that takes them, S1's tail beyond
        # the boson grid (dlr.pair_tail) and step B's S2 and S3 (dlr.StepBBasis) on the start line, as its final sums
        # take the DLR tail, so that the tangent at the transfer 0 stays their derivative
        closed = self.backend.closed_sums()
        s1_tail = stepb = False
        if closed is not None:
            paths = self.backend.closed_sums_info['paths']
            if start and Xd is None and not isinstance(t_vertex, BoxVertexTangent):
                s1_tail, stepb = seeded, dcoupling is not None or t_vertex is not None
                paths['tangent: closed sums' + (' with step B' if stepb else '')] += 1
                if stepb:
                    for k in own:               # built here, before the workers fork, so that every worker reads them
                        for kind in ('S2', 'S3'):
                            closed.stepb(int(self.transfers[k]), kind)
            else:
                paths["tangent: today's sums in a run with closed sums"] += 1
                flag('hedin_closed_sums_mixed', 'a self-energy tangent on a line that the closed boson sums do not '
                     'cover (a self-energy on the line, its model not in its own basis, or a vertex with a part on the '
                     'vertex box) in a run whose final sums take them: this tangent sums over the boson grid with '
                     'today\'s tails, and at the transfer 0 it is the derivative of the final sums to about 1e-4 only',
                     HedinClosedSumsWarning)
        if seeded:
            if s1_tail:
                # the summand at the tail's nodes, Zt[(b, c), p, (a, d)] = sum_Q C^Q_ab Gam^Q_cd (+ B^Q_ab corr^Q_cd)
                idx = np.atleast_1d(g.boson_index(closed.tail.nodes))
                Zt = np.stack([sandwich(C[i], gam_q[i]) + (sandwich(B, corr_q[i]) if bare_part else 0) for i in idx])
                Zt = Zt.transpose(2, 3, 0, 1, 4).reshape(N * N, len(idx), N * nq)
                chunk = min(nn, transfer_block_size(self.backend.numerics, 16 * (2 * mb + 1) * N * N))

                def s1_op(m, nus):
                    """S1's DLR tail beyond the boson grid at the transfer m and the box's frequencies nus as a map in
                    the layout of the partial fractions, [b, c, nu, a, d] (dlr.pair_tail: the perturbed line's sums
                    beyond the grid at the tail's nodes, met by the summand there)."""
                    W1 = dlr.pair_tail(G, nus, int(m), closed.tail, chunk)                 # (p, nu, b, c)
                    return (W1.transpose(2, 3, 1, 0).reshape(N * N, len(nus), -1) @ Zt).reshape(N, N, len(nus), N, nq)
            else:
                # the edges of the boson grid, sum_Q C^Q(e) (.) Gam^Q(e) and the bare part's, as four-index maps
                edges = {e: sandwich(C[g.boson_index(e)], gam_q[g.boson_index(e)])
                         + (sandwich(B, corr_q[g.boson_index(e)]) if bare_part else 0) for e in (mb, -mb)}
            # for each nu of the box, the box's frequencies j = nu + w whose w lies on the boson grid
            in_box = [(n[np.abs(n - xx) <= mb], g.boson_index(n[np.abs(n - xx) <= mb] - xx)) for xx in n]
            split_rows = use_fractions and closing is not None
            if split_rows:                 # the fractions made and met later, a few row orbitals at a time (below)
                nu_blocks = self._nu_blocks(nn, STATIC_MAP_ARRAYS * 16 * N ** 3 * nq)
            elif use_fractions:
                # the build's own blocks (fraction_block_bytes), tens of frequencies where the products' hold one
                fractions = self._static_fractions(G, C, gam_q, corr_q, bare_part,
                                                   self._wblocks(fraction_block_bytes(N, nq)),
                                                   [int(self.transfers[k]) for k in ks], weights)
                nu_blocks = self._nu_blocks(nn, STATIC_MAP_ARRAYS * 16 * N ** 3 * nq)

        def fraction_sums(parts, m, Ys, out, nu_blocks, with_tail=False):
            """out[R, nu, a, d] -= sum_bc Y[R, b, c] S[b, c, nu, a, d] for the static part Ys of the direction on the
            start line, with the map from the partial fractions `parts` (_static_fractions, a over every row orbital or
            a slice of them), S[b, c, nu, a, d] = [J_c(nu) - J_b(nu + O)] / (i Omega + x_c - x_b), and the direct
            product for the pairs whose denominator lies below the gap (at Omega = 0 alone), from their kept rows of H,
            plus S1's DLR tail (with_tail). The map is made and met block by block of the box's frequencies (nu_blocks),
            n_box N^2 n_a n_q complex numbers otherwise (51 GB for CH4 in aug-cc-pVTZ with two target columns and every
            a)."""
            Jc, Jb, first, pairs, Hp = parts
            na = Jc.shape[3]
            den = 1j * g.omega(m) + x[None, :] - x[:, None]                             # [b, c]
            small = np.abs(den) < fraction_gap(g.beta)
            everywhere = np.arange(len(self.bosons))
            row = {(int(b), int(c)): j for j, (b, c) in enumerate(pairs)}
            s = n[0] + m - first
            for sel in nu_blocks:
                if sel is None:
                    sel = slice(0, nn)
                    S = Jc - Jb[:, :, s:s + nn]                                         # (N, N, n, n_a, n_q)
                else:
                    S = Jc[:, :, sel]
                    S -= Jb[:, :, s + sel]
                nus = n[sel]
                S /= np.where(small, 1.0, den)[:, :, None, None, None]
                if small.any():
                    W1, W0 = weights(nus + m, everywhere), weights(nus, everywhere)            # (w, N, n)
                    for b, c in np.argwhere(small):
                        S[b, c] = ((W1[:, b] * W0[:, c]).T @ Hp[row[(int(b), int(c))]]).reshape(len(nus), na, nq)
                if with_tail:
                    S += s1_op(m, nus)
                out[:, sel] -= (Ys.reshape(R, N * N) @ S.reshape(N * N, -1)).reshape(R, len(nus), na, nq)
                del S

        def close(i, m, d, met, ends, cols=slice(None)):
            """This transfer's part d (P, n, a in cols, n_q) met by the closing line and the bare interaction, added to
            met[i] (itself and its mirror image) and at the box's ends to ends. The mirror image is the first one's
            where the line is its own mirror image (line_even), else met on its own."""
            part = meet(closing_values[g.m_vertex + m:][:nn, :, cols], d)
            met[i, 0] += part
            at_end = abs(m) == g.m_vertex
            if at_end:
                tail_part = meet(T_end[:, :, cols], d)
                ends[0 if m > 0 else 1] += tail_part
            if not (self.mirrored and m > 0):
                return
            if closing_even:
                met[i, 1] += part[::-1].conj()
                if at_end:
                    ends[1] += tail_part[::-1].conj()
                return
            met[i, 1] += meet(closing_values[g.m_vertex - m:][:nn, :, cols], d, mirror=True)
            if at_end:
                ends[1] += meet(T_end[:, :, cols], d, mirror=True)

        def transfer(k):
            m = self.transfers[k]
            out = np.zeros((R, nn, N, nq), dtype=complex)                              # the sums
            tail = np.zeros_like(out)                                                   # their tails
            if seeded:
                Ys, Yd = self._direction(tG, m)
                if fractions is not None:
                    fraction_sums(fractions, m, Ys, out, nu_blocks, s1_tail)
                elif split_rows:
                    Y_own[k - own[0]] = Ys              # for the pass over the row orbitals, after the transfers
                    if s1_tail:                        # S1's DLR tail alone, block by block of nu
                        for sel in nu_blocks:
                            sel = slice(0, nn) if sel is None else sel
                            St = s1_op(m, n[sel])
                            out[:, sel] -= (Ys.reshape(R, N * N) @ St.reshape(N * N, -1)).reshape(R, -1, N, nq)
                else:
                    # the static part of the direction: one map per nu, summed over w and Q
                    S = np.zeros((nn, N * N, N * nq), dtype=complex)
                    for sl in blocks:
                        p = np.arange(sl.start, sl.stop)
                        Gw, Gwm = lines(p), lines(p, m)
                        S += _pair_operator(C[sl, None] @ Gwm[:, :, None], Gw[:, :, None] @ gam_q[sl, None])
                        if bare_part:
                            S += _pair_operator(B[None, None] @ Gwm[:, :, None], Gw[:, :, None] @ corr_q[sl, None])
                    if s1_tail:
                        S += s1_op(m, n).transpose(2, 3, 0, 1, 4).reshape(nn, N * N, N * nq)
                    out -= _apply_pair_operator(S, Ys)
                # the part on the vertex box, where nu + w = j lies in the box: one map per j
                if Yd is not None:
                    for i, (j, iw) in enumerate(in_box):
                        Gj, Gjm = G.at(j)[:, None], G.at(j + m)[:, None]                 # (nj, 1, N, N)
                        U = _pair_operator((C[iw] @ Gjm)[None], (Gj @ gam_q[iw])[None])  # (nj, N*N, N*n_q)
                        if bare_part:
                            U += _pair_operator((B[None] @ Gjm)[None], (Gj @ corr_q[iw])[None])
                        lhs = U.reshape(-1, N, N, N, nq).transpose(1, 4, 0, 2, 3).reshape(N * nq, -1)  # (a d, j b c)
                        rhs = Yd[:, j + g.n_vertex].reshape(R, -1).T                                # (j b c, R)
                        out[:, i] -= (lhs @ rhs).reshape(N, nq, R).transpose(2, 0, 1)
                # beyond the grid the perturbed line carries the static direction alone (today's tail, where the closed
                # sums do not add S1's tail to the map)
                Yt = to_eig(G, Ys)                                                     # (R, N, N)
                if not s1_tail:
                    D = self.backend.tail_pair_weights(G, n, m, mb)                     # (n, N, N)
                    T2 = from_eig(G, Yt[:, None] * D[None])                            # (R, n, N, N)
                    for e in (mb, -mb):
                        tail -= 0.5j * g.omega(e) * apply_sandwich(edges[e], T2)
                if Xd is not None:
                    # the perturbed line meets the vertex's box part where nu and w lie in the box
                    Dl = self._perturbed(G, Ys, Yd, m, nd)                                 # (nu + w, R, N, N)
                    for j, w in enumerate(vb):
                        part = (Cd[j][:, None, None] @ Dl[n + w - nd[0]][None]) @ Xd[j][:, :, None]   # (Q, n, R, N, N)
                        out -= np.swapaxes(part.sum(axis=0), 0, 1)
                    # and its tail beyond the box, where the line carries the static direction alone
                    T2d = from_eig(G, Yt[:, None] * self.backend.tail_pair_weights(G, n, m, g.m_vertex)[None])
                    for e, j in ends.items():
                        part = (Cd[j][:, None, None] @ T2d[None]) @ Xd[j][:, None]           # (Q, R, n, N, N)
                        tail -= 0.5j * g.omega(e) * part.sum(axis=0)
            hi, lo = min(mb, mb + m), max(-mb, -mb + m)          # the range where dC is known
            edge_c, edge_v, edge_d = {}, {}, {}
            if stepb:
                # step B: S2 and S3 over every integer w from their summands at the nodes (dlr.StepBBasis), the node
                # weights U in place of the line's weights of the box sums, the nodes in blocks that fit the tile. At
                # every node of S2, w = u + O lies on the grid (its rows), so dcoupling returns every node.
                kinds = [kind for kind, active in (('S2', dcoupling is not None), ('S3', t_vertex is not None))
                         if active]
                bases = {kind: closed.stepb(int(m), kind) for kind in kinds}
                U = {kind: bases[kind].weights(g.beta, x, n + m) for kind in kinds}      # (nodes, N, n)

                def s2_sums(src, Ub):
                    """S2 at the nodes src (the positions of u = w - O) with their weights Ub."""
                    dst, dC = dcoupling(k, m, src)
                    for sl in self._wblocks(per_w, len(dst)):
                        q = dst[sl]
                        E = np.matmul(dC[sl].transpose(0, 4, 1, 3, 2).reshape(len(q), N, R * N, Q),
                                      gam[q].transpose(0, 2, 1, 3))
                        lhs = E.transpose(2, 3, 0, 1).reshape(R * N * N, -1)                      # ((R a d), (u b))
                        out[...] -= (lhs @ Ub[sl].reshape(-1, nn)).reshape(R, N, N, nn).transpose(0, 3, 1, 2)

                def s3_sums(dV, src, Ub, rows=None):
                    """S3 at the nodes src with their weights Ub, the vertex tangent there dV (b, R, Q, N, N), or the
                    rows `rows` of dV where it holds more."""
                    for sl in self._wblocks(per_w, len(src)):
                        p = src[sl]
                        part = dV[sl] if rows is None else dV[rows[sl]]
                        E = np.matmul(full[p].transpose(0, 3, 2, 1),
                                      part.transpose(0, 3, 2, 1, 4).reshape(len(p), N, Q, R * nq))
                        lhs = E.transpose(2, 3, 0, 1).reshape(N * R * nq, -1)                     # ((a R q), (w s))
                        out[...] -= (lhs @ Ub[sl].reshape(-1, nn)).reshape(N, R, nq, nn).transpose(1, 3, 0, 2)

                if len(kinds) == 2 and SHARED_STEPB_NODES:
                    # both sums (SG-Gamma/W): blocks of the union of their nodes (sorted, as each basis's are), S2
                    # first, whose coupling computes the vertex tangent at S2's nodes of the block (the polarizability
                    # inside W's tangent), then S3 from those rows where its nodes are S2's and from its own call at
                    # the others, so that each position meets the vertex tangent and its triangle once
                    n2, n3 = bases['S2'].nodes, bases['S3'].nodes
                    union = np.union1d(n2, n3)
                    for sl0 in node_blocks(len(union)):
                        block = union[sl0]
                        src = block[np.isin(block, n2)]
                        if len(src):
                            s2_sums(src, U['S2'][np.searchsorted(n2, src)])
                        src = block[np.isin(block, n3)]
                        if not len(src):
                            continue
                        Ub = U['S3'][np.searchsorted(n3, src)]
                        hit = np.zeros(len(src), dtype=bool)
                        kept = t_vertex.kept(k)
                        if kept is not None:
                            have, dV = kept
                            hit = np.isin(src, have)
                            if hit.any():
                                order = np.argsort(have)
                                s3_sums(dV, src[hit], Ub[hit], order[np.searchsorted(have, src[hit], sorter=order)])
                            del kept, have, dV           # so that the call below may free the kept block first
                        if not hit.all():
                            s3_sums(t_vertex.at(k, src[~hit]), src[~hit], Ub[~hit])
                else:
                    for kind in kinds:
                        sb = bases[kind]
                        for sl0 in node_blocks(len(sb.nodes)):
                            src, Ub = sb.nodes[sl0], U[kind][sl0]
                            if kind == 'S2':
                                s2_sums(src, Ub)
                            else:
                                s3_sums(t_vertex.at(k, src), src, Ub)
            for src in ([] if stepb else chain):
                if dcoupling is not None:
                    dst, dC = dcoupling(k, m, src)                                      # dC at the positions dst
                    for e in (hi, lo):
                        hit = np.flatnonzero(dst == g.boson_index(e))
                        if len(hit):
                            edge_c[e] = dC[hit[0]].copy()
                    if Xd is not None:
                        # the perturbed coupling meets the vertex's box part (the box's ends kept for its tail)
                        for i in np.flatnonzero((dst >= ivb[0]) & (dst <= ivb[-1])):
                            j = dst[i] - ivb[0]
                            w = int(vb[j])
                            part = (dC[i][:, :, None] @ G.at(n + w)[None, None]) @ Xd[j][None]      # (R, Q, n, N, N)
                            out -= part.sum(axis=1)
                            if w in ends:
                                edge_d[w] = dC[i].copy()
                    # the sums over w, Q and the inner index as one matrix product per block of w
                    for sl in self._wblocks(per_w, len(dst)):
                        q = dst[sl]
                        if box_sums:
                            # E[w, b, (R a), d] = sum_Q dC^{RQ}_ab(w) Gam^Q_bd(w), then sum_{w, b} g_b(nu + w) E
                            E = np.matmul(dC[sl].transpose(0, 4, 1, 3, 2).reshape(len(q), N, R * N, Q),
                                          gam[q].transpose(0, 2, 1, 3))
                            lhs = E.transpose(2, 3, 0, 1).reshape(R * N * N, -1)                  # ((R a d), (w b))
                            out -= (lhs @ weights(n, q).reshape(-1, nn)).reshape(R, N, N, nn).transpose(0, 3, 1, 2)
                            continue
                        GG = lines(q)[:, :, None] @ gam[q][:, None]                     # (b, n, Q, N, N)
                        lhs = dC[sl].transpose(1, 3, 0, 2, 4).reshape(R * N, -1)       # (R a, w Q b)
                        rhs = GG.transpose(0, 2, 3, 1, 4).reshape(-1, nn * N)          # (w Q b, n d)
                        out -= (lhs @ rhs).reshape(R, N, nn, N).transpose(0, 2, 1, 3)
                if t_vertex is not None:
                    dV = t_vertex.at(k, src)                                            # (b, R, Q, N, N)
                    for e in (mb, -mb):
                        hit = np.flatnonzero(src == g.boson_index(e))
                        if len(hit):
                            edge_v[e] = dV[hit[0]].copy()
                    for sl in self._wblocks(per_w, len(src)):
                        p = src[sl]
                        if box_sums:
                            # E'[w, s, a, (R q)] = sum_Q full^Q_as(w) dGam^{RQ}_sq(w), then
                            # sum_{w, s} g_s(nu + w + O) E'
                            E = np.matmul(full[p].transpose(0, 3, 2, 1),
                                          dV[sl].transpose(0, 3, 2, 1, 4).reshape(len(p), N, Q, R * nq))
                            lhs = E.transpose(2, 3, 0, 1).reshape(N * R * nq, -1)                 # ((a R q), (w s))
                            out -= (lhs @ weights(n + m, p).reshape(-1, nn)).reshape(N, R, nq, nn).transpose(1, 3, 0, 2)
                            continue
                        FG = full[p][:, None] @ lines(p, m)[:, :, None]                 # (b, n, Q, N, N)
                        lhs = FG.transpose(1, 3, 0, 2, 4).reshape(nn * N, -1)          # (n a, w Q s)
                        rhs = dV[sl].transpose(0, 2, 3, 1, 4).reshape(-1, R * nq)      # (w Q s, R q)
                        out -= (lhs @ rhs).reshape(nn, N, R, nq).transpose(2, 0, 1, 3)
            if dcoupling is not None and not stepb:
                for e, T, share in end_tails(hi, lo, lambda up, down: self.backend.tail_weights(
                        G, n, hi, -lo, sides=(up, down))):
                    i = g.boson_index(e)
                    Z = T[None] @ gam[i][:, None]                                       # (Q, n, N, N): T Gam^Q
                    lhs = edge_c[e].transpose(0, 2, 1, 3).reshape(R * N, -1)            # (R p, Q r)
                    rhs = Z.transpose(0, 2, 1, 3).reshape(-1, nn * N)                   # (Q r, n q)
                    tail -= share * 1j * g.omega(e) * (lhs @ rhs).reshape(R, N, nn, N).transpose(0, 2, 1, 3)
            if Xd is not None:
                for e, j in ends.items():
                    if e in edge_d:                          # the perturbed coupling's tail beyond the box
                        part = (edge_d[e][:, :, None] @ Td[None, None]) @ Xd[j][None]             # (R, Q, n, N, N)
                        tail -= 0.5j * g.omega(e) * part.sum(axis=1)
            if t_vertex is not None and not stepb:
                T = self.backend.tail_weights(G, n + m, mb)
                for e in (mb, -mb):
                    i = g.boson_index(e)
                    Z = full[i][:, None] @ T[None]                                      # (Q, n, N, N): full^Q T
                    lhs = Z.transpose(1, 2, 0, 3).reshape(nn * N, -1)                   # (n p, Q s)
                    rhs = edge_v[e].transpose(1, 2, 0, 3).reshape(-1, R * nq)           # (Q s, R q)
                    tail -= 0.5j * g.omega(e) * (lhs @ rhs).reshape(nn, N, R, nq).transpose(2, 0, 1, 3)
                box = t_vertex.box_at(k)
                if box is not None:
                    # the vertex's tangent on the vertex box meets the line at nu + w + O, and its tail beyond the box
                    for j, w in enumerate(vb):
                        out -= ((Cd[j][None, :, None] @ G.at(n + w + m)[None, None]) @ box[j]).sum(axis=1)
                    Tb = self.backend.tail_weights(G, n + m, g.m_vertex)
                    for e, j in ends.items():
                        part = ((Cd[j][None, :, None] @ Tb[None, None]) @ box[j]).sum(axis=1)       # (R, n, N, N)
                        tail -= 0.5j * g.omega(e) * part
            out /= g.beta
            out += tail
            if closing is None:
                result[k] = out
                return
            close(k - ks[0], m, out, met, met_ends)

        # each rank its own transfers over its own workers, in a serial region: the engines nested in a transfer (cycle
        # 3) must not communicate, since the ranks call them on different transfers
        with distributed(None) if size > 1 else contextlib.nullcontext():
            self._each_transfer(transfer, own)
            if seeded and split_rows and own:
                self._row_pass(ks, shares[rank], Y_own, met, met_ends, fraction_sums, close,
                               (G, C, gam_q, corr_q, bare_part), weights)
        if size > 1:                       # every rank's rows verbatim, so the same bits for any number of ranks
            blocks_of = [[(a, b)] if b > a else [] for a, b in shares]
            if closing is None:
                allgather_ranges(_as_floats(result), [[(ks[0] + a, ks[0] + b) for a, b in r] for r in blocks_of], comm)
            else:
                allgather_ranges(_as_floats(met), blocks_of, comm)
                # the row of the end +m_vertex from the rank of the last transfer, that of -m_vertex from the same rank
                # where it is its mirror image, else from the rank of the first
                holds = [[a <= i < b for a, b in shares] for i in (len(ks) - 1, len(ks) - 1 if self.mirrored else 0)]
                allgather_ranges(_as_floats(met_ends), [[(e, e + 1) for e in (0, 1) if holds[e][r]]
                                                        for r in range(size)], comm)
        if closing is not None:
            rows = np.empty((len(self.transfers), nn, N, nq), dtype=complex)
            for i, k in enumerate(ks):
                rows[k] = met[i, 0]
                if self.mirrored and self.transfers[k] > 0:
                    rows[last - k] = met[i, 1]
            out = ThreePoint(ctx, False, None, None, cols=self.cols)
            out.box_sum = BoxSum(closing, rows, np.array(met_ends))
            return out
        if self.mirrored:
            for k, m in enumerate(self.transfers):
                if m < 0:
                    result[k] = result[last - k][:, ::-1].conj()
        return ThreePoint(ctx, False, None, np.array(result), cols=self.cols)

    def _row_pass(self, ks, share, Y_own, met, met_ends, fraction_sums, close, inputs, weights):
        """The static direction's part of the self-energy tangent on the start line, met by the closing line, for this
        rank's `share` [i0, i1) of the transfers ks (the rows i0 to i1 - 1 of met): J_c and J_b (_static_fractions) hold
        N^3 n_q numbers per frequency of the box and its shifts, 160 GB for CH4 in aug-cc-pVTZ, but are linear in their
        row orbital a, so they are made for a few row orbitals at a time (na, the most whose arrays fit the tile, one at
        least), met with every own transfer's static direction (Y_own), and dropped. The row orbitals run in
        STATIC_PASS_CHUNKS fixed ranges over the workers, each adding to sums of its own, which are added in order, and
        na and J_b's frequencies follow from every rank's transfers and not from this rank's alone, so that the result
        has the same bits for any number of workers and ranks."""
        g, N, nq = self.g, self.ctx.N, self.nq
        n = g.vertex_n
        nn, R = len(n), self.seed.nsrc
        i0, i1 = share
        ms = [int(self.transfers[k]) for k in ks]
        na = row_pass_orbitals(self.backend.numerics, N, R, nn, max(ms) - min(ms), nq)
        chunks = min(STATIC_PASS_CHUNKS, N)
        bounds = np.linspace(0, N, chunks + 1).round().astype(int)
        zeros = shared_or_private(self.backend, chunks)
        parts_met = zeros((chunks, i1 - i0) + met.shape[1:], dtype=complex)
        parts_ends = zeros((chunks,) + met_ends.shape, dtype=complex)

        def rows_pass(c0, c1):
            for c in range(c0, c1):
                for a0 in range(bounds[c], bounds[c + 1], na):
                    rows = slice(a0, min(a0 + na, bounds[c + 1]))
                    width = rows.stop - rows.start
                    build = self._wblocks(max(1, fraction_block_bytes(N, nq) * width // N))
                    parts = self._static_fractions(*inputs, build, ms, weights, rows=rows)
                    nu_blocks = self._nu_blocks(nn, STATIC_MAP_ARRAYS * 16 * N ** 2 * width * nq)
                    for i, m in enumerate(ms[i0:i1]):
                        d = np.zeros((R, nn, width, nq), dtype=complex)
                        fraction_sums(parts, m, Y_own[i], d, nu_blocks)
                        d /= g.beta
                        close(i, m, d, parts_met[c], parts_ends[c], rows)
                    del parts

        run_ranges(self.backend, rows_pass, chunks,
                   lambda c: f'row orbitals {bounds[c]} to {bounds[c + 1] - 1} of the static direction')
        for c in range(chunks):
            met[i0:i1] += parts_met[c]
            met_ends += parts_ends[c]

    def _static_fractions(self, G, C, gam, corr, bare_part, blocks, ms, weights, rows=None):
        """The parts of the self-energy tangent's static map on the start line that do not depend on the transfer
        (_sigma_terms). With g_b(nu) = 1/(i nu - x_b) the start line and H_w[a, b, c, d] = sum_Q C^Q_ab(w) Gam^Q_cd(w)
        (+ B^Q_ab corr^Q_cd(w) where the bare part meets the vertex's correction), the map at the transfer O is
        S[b, c, nu, a, d] = sum_w H_w[a, b, c, d] g_b(nu + w + O) g_c(nu + w), and since g_b(y + O) g_c(y) =
        [g_c(y) - g_b(y + O)] / (i Omega + x_c - x_b) for every fermionic y (O bosonic),
        S = [J_c(nu) - J_b(nu + O)] / (i Omega + x_c - x_b), with J_c[b, c, nu, a, d] =
        sum_w H_w[a, b, c, d] g_c(nu + w) on the box and J_b[b, c, nu', a, d] = sum_w H_w[a, b, c, d] g_b(nu' + w) on
        the box shifted by the transfers ms.
        In target columns gam and corr hold them alone (Tangents with cols), and so do H, J_c and J_b in d.
        Their sums over w run here once (n_b N_aux N^4 for H and 2 n_box n_b N^4 for J_c and J_b, n_box = 2 n_vertex),
        where the direct product sums over w at every transfer (n_box n_b N_aux N^4). The pairs whose denominator can
        fall below fraction_gap(beta) (fraction_pairs: the diagonal and levels closer than the gap, at Omega = 0) keep
        the direct product there, from their rows of H, kept here. J_c and J_b are built in the layout the transfers
        read, for the row orbitals a in `rows` (a slice, every one for None, Tangents._row_pass takes a few at a time),
        one block of boson frequencies (blocks) at a time, so that no copy of them is made, and each block adds
        into them in one matrix product (_sigma_terms sizes the blocks by fraction_block_bytes). weights(nf, pos) gives
        g_b(nu + w) at the fermionic indices nf and the boson positions pos, (len(pos), N, len(nf)). Returns J_c, J_b,
        the first fermionic index of J_b, the kept pairs (b, c) in row-major order and their rows of H,
        [pair, w, (a, d)].
        The rounding of a fraction is about (|x| + |nu|) / |i Omega + x_c - x_b| times the direct product's
        (HEDIN_PARTIAL_FRACTION_GAP)."""
        ctx, g = self.ctx, self.g
        B, N = ctx.B, ctx.N
        n = g.vertex_n
        nn, nb = len(n), len(self.bosons)
        first = int(n[0] + min(ms))
        shifted = np.arange(first, int(n[-1] + max(ms)) + 1)                           # J_b's fermionic indices
        pairs = np.argwhere(fraction_pairs(G.x, g.beta))
        nq = gam.shape[-1]                             # N, or the n_t target columns
        rows = slice(0, N) if rows is None else rows                                    # the row orbitals a
        na = rows.stop - rows.start
        Jc = np.zeros((N, N, nn, na, nq), dtype=complex)                                # [b, c, nu, a, d]
        Jb = np.zeros((N, N, len(shifted), na, nq), dtype=complex)                      # [b, c, nu', a, d]
        Hp = np.empty((len(pairs), nb, na * nq), dtype=complex)                         # [pair, w, (a, d)]
        for sl in blocks:
            p = np.arange(sl.start, sl.stop)
            nw = len(p)
            H = np.matmul(C[sl][:, :, rows].reshape(nw, -1, na * N).transpose(0, 2, 1), gam[sl].reshape(nw, -1, N * nq))
            if bare_part:
                H += np.matmul(B[:, rows].reshape(len(B), na * N).T[None], corr[sl].reshape(nw, -1, N * nq))
            H = H.reshape(nw, na, N, N, nq)                                             # [w, a, b, c, d]
            W0, W1 = weights(n, p), weights(shifted, p)                                 # (w, N, nu), (w, N, nu')
            for c in range(N):                         # [nu, (a, b, d)] = sum_w g_c(nu + w) H[w, a, b, c, d]
                Jc[:, c] += (W0[:, c].T @ H[:, :, :, c].reshape(nw, -1)).reshape(nn, na, N, nq).transpose(2, 0, 1, 3)
            for b in range(N):                         # [nu', (a, c, d)] = sum_w g_b(nu' + w) H[w, a, b, c, d]
                Jb[b] += (W1[:, b].T @ H[:, :, b].reshape(nw, -1)).reshape(len(shifted), na, N, nq).transpose(
                    2, 0, 1, 3)
            for j, (b, c) in enumerate(pairs):
                Hp[j, sl] = H[:, :, b, c].reshape(nw, na * nq)
        return Jc, Jb, first, pairs, Hp

    def _mirrored(self, G, C, gam, tG, Xd=None, vertex=None):
        """Whether time reversal relates the transfers -m and +m: the factors and the line's one-body part real,
        and the line's self-energy, the coupling, the static vertex, the vertex's part on the vertex box (Xd) and the
        direction of the perturbed line (its static part and its part on the box) each equal to the complex conjugate
        of their mirror (X(-w) = conj X(w) on the boson grid, X(nu_{-n-1}) = conj X(nu_n) on the fermion grid, and on
        the vertex box X(nu_n; Omega_-m) = conj X(nu_{-n-1}; Omega_m)) to HEDIN_TRANSFER_SYMMETRY_TOL of their largest
        element. A real Hamiltonian and a direction from it hold this (the start's vertex, the legs of the derivative
        along the map). The tangents built from these inputs (of the vertices, the couplings and the lines) are taken
        to inherit the relation, as every operation on them commutes with time reversal, and are not checked here:
        the tests' mirror checks compare the filled transfers with those computed in full. False where
        USE_TRANSFER_SYMMETRY is off. gam None with a `vertex` (a run with targets, which never holds the static vertex
        on the whole grid): the static vertex is read from `vertex` one boson frequency at a time, with the same verdict.
        gam None without one: no static vertex to check."""
        if not USE_TRANSFER_SYMMETRY or tG is None or tG.Y is None:
            return False

        def even(X, mirror):
            if X is None:
                return True
            top = np.abs(X).max()
            return top == 0 or np.abs(mirror(X) - X.conj()).max() <= HEDIN_TRANSFER_SYMMETRY_TOL * top

        # a vertex on the pairs that carry weight is its own mirror image's conjugate as it is held (PairVertex)
        if gam is None and vertex is not None and not isinstance(vertex.static, PairVertex):
            ws = self.bosons
            top = max(float(np.abs(vertex.static_at(w)).max()) for w in ws)
            worst = 0.0 if top == 0 else max(float(np.abs(vertex.static_at(ws[len(ws) - 1 - i])
                                                          - vertex.static_at(ws[i]).conj()).max())
                                             for i in range(len(ws)))
            if not (top == 0 or worst <= HEDIN_TRANSFER_SYMMETRY_TOL * top):
                return False

        Y = tG.Y
        # the factors and the one-body part are real: each its own conjugate (their mirror is the identity), and with
        # them the bare interaction (C None)
        return bool(even(self.ctx.B, lambda X: X) and even(np.asarray(G.h), lambda X: X)
                and even(G.dyn, lambda X: X[::-1]) and even(C, lambda X: X[::-1]) and even(gam, lambda X: X[::-1])
                and (isinstance(Y.static, PairVertex) or even(Y.static, lambda X: X[::-1]))
                and even(Y.dyn, lambda X: X[::-1][:, :, ::-1])
                and even(Xd, lambda X: X[::-1][:, :, ::-1]))

    def _forking(self, count):
        """Whether _each_transfer runs `count` transfers in forked processes: more than one worker
        (transfer_workers), the main thread, a platform that forks, and not inside a forked worker (_IN_WORKER)."""
        return _forks(self.backend, count)

    def _each_transfer(self, fn, ks=None):
        """fn(k) for the transfers ks of the vertex box (all of them for None): in order on this thread, or, with
        transfer_workers > 1 on the main thread, over that many workers, each on a contiguous range in order, with
        BLAS at one thread under them (blas_single_threaded): forked processes where the platform forks
        (processes.fork_ranges, fn writing into an array from shared_zeros, a failure raised as a RuntimeError that
        carries the child's traceback and names the transfers of its range), else threads (threads.row_map). The
        threads stop gaining at about two (Ne/6-31G: 181, 112, 89, 114 s on 1, 2, 4, 8, ADA job 1261145), the
        processes share nothing but what the parent built and scale with the cores. Each fn(k) is the same
        arithmetic either way, so the workers give the serial numbers bitwise where the serial loop, which runs at
        whatever BLAS threads it is given, also runs BLAS at one thread (a run at more BLAS threads may split its
        products differently and move the last bit). A forked worker runs the transfers of the engines nested in its
        own (cycle 3) in order, never forking again (_IN_WORKER)."""
        ks = list(range(len(self.transfers))) if ks is None else list(ks)
        count = len(ks)
        workers = min(self.backend.transfer_workers, count)
        if workers > 1 and not _IN_WORKER and threading.current_thread() is threading.main_thread():
            run = (lambda i0, i1: [fn(ks[i]) for i in range(i0, i1)])
            with blas_single_threaded(min_threads=1):
                if fork_available():
                    fork_ranges(_as_worker(run), count, workers,
                                name=lambda i: f'transfer m = {self.transfers[ks[i]]}')
                else:
                    row_map(run, count, workers)
            return
        for k in ks:
            fn(k)

    def _sigma_gw(self, G, W, vertex):
        tG = self(G)
        x = self._exchange(tG)
        tW = self(W)
        dcoupling = None if tW is None else (lambda k, m, src: self._coupling_block(tW, k, m, src))
        corr = self._sigma_terms(G, lambda w: self.backend.screened_coupling(W, w), vertex, dcoupling,
                                 self(vertex), bare_with_correction=True)
        return _add(x, corr)

    def _coupling_block(self, tW, k, m, src):
        """The screened coupling's tangent for the transfer O = m (index k) from the block src of boson positions
        of W's tangent: (dst, dC) with dC^Q(w; O) (len(dst), R, Q, N, N) at the positions dst of w. The perturbed
        boson of W(4,1) leaves the external point P at w - O and reaches the vertex end Q at w, dC^Q(w) = sum_P
        dM_QP(w - O; O) B^P, so src holds the positions of w - O and dst those of w, dropped where w leaves the boson
        grid. That of W(1,4) is dC^Q(w) = sum_P dM_PQ(-w; O) B^P, src the positions of -w. The two agree wherever the
        perturbed W is symmetric (every cycle-1 level)."""
        g, B, N = self.g, self.ctx.B, self.ctx.N
        src = np.asarray(src)
        dW = tW.at(k, src)                                                                         # (b, R, Q, P)
        if self.backend.w_order == '4,1':
            dst = g.boson_index(self.bosons[src] + m)
            ok = (dst >= 0) & (dst < len(self.bosons))
            dM, dst = dW[ok], dst[ok]
        else:
            dM, dst = np.swapaxes(dW, 2, 3), g.boson_index(-self.bosons[src])
        return dst, (dM.reshape(-1, dM.shape[-1]) @ B.reshape(B.shape[0], N * N)).reshape(dM.shape[:3] + (N, N))

    def _sigma_il(self, G, X):
        """-v G X: the coupling is the bare interaction, and X carries no bare vertex."""
        return self._sigma_terms(G, None, X, None, self(X), bare_with_correction=False)

    # --------------------------------------------------------- along the map (cycle 3)
    def _second_tangents(self, legs):
        """The second-order engine (second_order.SecondTangents) for the legs, with this engine's seed as its outer
        direction and this engine as its first-order engine along that direction, one per legs (kept with them)."""
        from src.SingleReference.HedinCycles.matsubara.second_order import SecondTangents
        if self.seed.leaf is not self.backend.line0 or self.seed.Y.static is None or self.seed.Y.dyn is not None:
            raise NotImplementedError('the tangent of an along_map result is written along a static direction of the '
                                      'start line (the derivative along the map from cycle 3 on), not along the '
                                      'leaf of a kernel at fixed form')
        key = id(legs)
        if key not in self._seconds:
            self._seconds[key] = (legs, SecondTangents(self.backend, legs, self.seed.Y, tz=self))
        return self._seconds[key][1]

    def _along_map(self, X, legs):
        """R6: the tangent of along_map(X, legs) (SG-I/L's X^(2) and SG-Gamma/W's Lambda^(1), met at cycle 3), the
        second-order tangent along the map (SecondTangents.along_map) with this engine's seed, the start line along a
        static direction, as the outer one: a BoxVertexTangent whose R are the seed's sources and Q the legs' factors,
        a whole transfer at a time."""
        st = self._second_tangents(legs)
        return BoxVertexTangent(lambda k: st.along_map(X, [k])[k], len(self.bosons),
                                (self.seed.nsrc, self.ctx.naux, self.ctx.N, self.ctx.N))

    def _sg_vertex(self, lam, lam_h):
        """R7: the tangent of SG-Gamma/W's vertex Gamma^Q(nu; Omega) = B^Q + sum_R Lambda^R(nu; Omega) M_RQ(Omega),
        M = (1 + D)^-1 with D_PR(Omega) the Hartree coefficients of Lambda_H = along_map(Sigma_H[G'] - Sigma_H[G^(0)],
        legs) (backend.sg_vertex), G' = G^(n-2) with the lag and G' = G^(n-1) without it:

                delta Gamma^Q(nu; Omega | O) = sum_R delta Lambda^R(nu; Omega | O) M_RQ(Omega)
                - sum_R Lambda^R(nu; Omega + O) [M(Omega + O) delta D(Omega | O) M(Omega)]_RQ,

        delta D(Omega | O) the Hartree coefficients of Lambda_H's second-order tangent (SecondTangents.
        hartree_coefficients), stored at its incoming Omega (the potential at Omega + O), as the screening's tangent
        is. Lambda at Omega + O is dropped where Omega + O leaves the boson grid, and its part on the vertex box where
        Omega or Omega + O leaves the box. With the lag D's self-energy holds no term of the start line at cycle 2
        (G^(n-2) = G^(0), so the terms of Sigma_H[G^(0)] cancel, static_coefficients), and delta D is not computed."""
        line0, g = self.backend.line0, self.g
        if lam_h.recipe[0] != 'along_map':
            raise NotImplementedError('the tangent of an SG-Gamma/W vertex takes its Lambda_H from along_map')
        X_h, legs_h = lam_h.recipe[1:]
        lagged = static_coefficients(X_h, line0) == (0.0, 0.0)
        tl = self(lam)
        if tl is None and lagged:
            return None
        naux, N, nb = self.ctx.naux, self.ctx.N, len(self.bosons)
        D = np.swapaxes(lam_h.coeff, 1, 2)                                              # (w, P, R)
        inv = np.linalg.inv(np.eye(naux)[None] + D)                                     # (w, R, Q)
        ivb = g.boson_index(g.vertex_m)
        st_h = None if lagged else self._second_tangents(legs_h)

        def whole(k):
            if tl is None:
                static = box = None
            else:
                static, box = tl.whole(k) if isinstance(tl, BoxVertexTangent) else (tl.at(k, None), tl.box_at(k))
            static = None if static is None else np.einsum('wrq,wzrab->wzqab', inv, static)
            box = None if box is None else np.einsum('jrq,jzrnab->jzqnab', inv[ivb], box)
            if lagged:
                return static, box
            c = st_h.hartree_coefficients(X_h, k)                                       # (w, z, R', P')
            if c is None:
                return static, box
            O = g.vertex_m[k]
            R = c.shape[1]
            static = np.zeros((nb, R, naux, N, N), dtype=complex) if static is None else static
            # dM(Omega | O)_RQ = -[M(Omega + O) dD(Omega | O) M(Omega)]_RQ, dD_P'R' = c[R', P'], per outer source z
            up = g.boson_index(self.bosons + O)
            ok = np.flatnonzero((up >= 0) & (up < nb))
            dM = np.zeros((nb, R, naux, naux), dtype=complex)
            dM[ok] = -inv[up[ok]][:, None] @ np.swapaxes(c[ok], 2, 3) @ inv[ok][:, None]
            if lam.static is not None:
                static[ok] += np.einsum('wzrq,wrab->wzqab', dM[ok], lam.static[up[ok]])
            if lam.dyn is not None:
                box = np.zeros((len(ivb), R, naux, 2 * g.n_vertex, N, N), dtype=complex) if box is None else box
                for j, w in enumerate(g.vertex_m):
                    if abs(w + O) <= g.m_vertex:
                        box[j] += np.einsum('zrq,rnab->zqnab', dM[ivb[j]], lam.dyn[w + O + g.m_vertex])
            return static, box
        return BoxVertexTangent(whole, nb, (self.seed.nsrc, naux, N, N))

    # ------------------------------------------- kernels at fixed form that depend on frequency (cycle 3)
    def _fixed_form_check(self, obj, K):
        """Whether obj (a vertex solved with K, or K applied to L) needs a tangent here: False where it does not
        depend on the seed, True where it does along the kernel's own line, and a NotImplementedError where the seed's
        leaf is any other line."""
        if not depends_on(obj, self.seed.leaf):
            return False
        if self.seed.leaf is not K.line:
            raise NotImplementedError('the tangent of a frequency-dependent kernel is written at fixed form, along '
                                      'its own line (the cycle-based schemes\' kernels of a kernel)')
        return True

    def _kernel_second(self, K, vertex):
        """The second-order engine (second_order.GeneralSecondTangents) at K's leaf, with the vertex K meets (its bare
        part included) as the inner direction and this engine's seed as the outer one, one per (K, vertex), kept with
        them."""
        from src.SingleReference.HedinCycles.matsubara.second_order import GeneralSecondTangents
        key = ('kernel', id(K), id(vertex))
        if key not in self._seconds:
            inner = ThreePoint(self.ctx, False, np.stack([vertex.static_at(m) for m in self.bosons]), vertex.dyn)
            self._seconds[key] = (K, vertex, GeneralSecondTangents(self.backend, K.leaf, inner, self.seed.Y))
        return self._seconds[key][2]

    def _seed_zero(self, k):
        """Whether the seed's direction vanishes at the transfer k of the vertex box (static and box part), where
        every tangent of a kernel at fixed form vanishes too."""
        Ys, Yd = self._direction(LineTangent(self.seed.leaf, self.seed.Y), self.transfers[k])
        return not np.any(Ys) and (Yd is None or not np.any(Yd))

    def _shifted_apply(self, K, Xs, Xd, O):
        """K G X G for a vertex tangent X(nu; w | O) at the outer transfer O, whose pair G(nu + w + O) X G(nu) has
        the fermion transfer T = w + O: K.apply on the direction at T, read back at w = T - O. Xs (2 m_boson + 1, R, N,
        N) over the w of the boson grid and Xd (2 m_vertex + 1, R, 2 n_vertex, N, N) over those of the vertex box (or
        None), the result in the same shapes. Where w + O leaves the boson grid the result is zero. Where it leaves the
        vertex box, X's box part still enters K's static response, the Hartree and exchange of its pair density
        (1/beta) sum over the box of G(nu + T) X_d G(nu) (Line.box_sum, _kernel_static_part), as K.apply takes it inside
        the box, while K's response there that depends on nu is dropped: an object is static beyond the box."""
        g, nb, mv = self.g, len(self.bosons), self.g.m_vertex
        up = g.boson_index(self.bosons + O)
        ok = np.flatnonzero((up >= 0) & (up < nb))
        Ts = np.zeros_like(Xs)
        Ts[up[ok]] = Xs[ok]
        Td = np.zeros((len(self.transfers),) + Xs.shape[1:2] + (2 * g.n_vertex,) + Xs.shape[2:], dtype=complex)
        boxed = [(j, int(w + O)) for j, w in enumerate(self.transfers) if abs(w + O) <= mv]
        if Xd is not None:
            for j, T in boxed:
                Td[T + mv] = Xd[j]
        res = K.apply(ThreePoint(self.ctx, False, Ts, Td))
        out_s, out_d = np.zeros_like(Xs), np.zeros_like(Td)
        if res is not None and res.static is not None:
            out_s[ok] = res.static[up[ok]]
        if res is not None and res.dyn is not None:
            for j, T in boxed:
                out_d[j] = res.dyn[T + mv]
        if Xd is not None:
            # a box part met beyond the box: its pair density's static response (the box's transfers w = vbox[j])
            for j, w in enumerate(self.transfers):
                T = int(w + O)
                if abs(T) > mv and abs(T) <= g.m_boson:
                    out_s[g.boson_index(w)] += _kernel_static_part(K, K.line.box_sum(Xd[j], T))
        return out_s, out_d

    def _kernel_solve(self, K, rs, rd, k):
        """R4's inner BSE at the outer transfer k: x - K G x G = r (_shifted_apply), by GMRES (backend.bse_gmres) over
        the sources (R, Q) of this engine's seed and the vertex. rs (2 m_boson + 1, R, Q, N, N), rd (2 m_vertex + 1, R,
        Q, 2 n_vertex, N, N) or None, the solution in the same shapes."""
        g, N = self.g, self.ctx.N
        O = self.transfers[k]
        nb, nvb, nn = len(self.bosons), len(self.transfers), 2 * g.n_vertex
        R, Q = rs.shape[1:3]
        s_shape, d_shape = (nb, R * Q, N, N), (nvb, R * Q, nn, N, N)
        ns, nd = int(np.prod(s_shape)), int(np.prod(d_shape))

        def split(v):
            return v[:ns].reshape(s_shape), v[ns:].reshape(d_shape)

        def flat(xs, xd):
            return np.concatenate([xs.ravel(), xd.ravel()])
        rhs = flat(rs.reshape(s_shape), np.zeros(d_shape, dtype=complex) if rd is None else rd.reshape(d_shape))
        x = self.backend.bse_gmres(lambda v: v - flat(*self._shifted_apply(K, *split(v), O)), rhs,
                                   'the tangent of the BSE of a kernel at fixed form')
        xs, xd = split(x)
        return xs.reshape(nb, R, Q, N, N), xd.reshape(nvb, R, Q, nn, N, N)

    def _solve_vertex_dynamic(self, vertex, G, K):
        """R4: the tangent of Gamma = B + x, x = K G Gamma G, with K = delta S / delta G at fixed form depending on
        frequency (the cycle-based schemes' cycle-2 vertex inside a kernel of cycle 3). Along the seed Z at the outer
        transfer O,

            (1 - K G G) delta x = delta_Z (K G Gamma G) with Gamma held fixed,

        the right-hand side the second-order engine's (_kernel_second, R5 without the vertex's own change) and the
        left the inner BSE (_kernel_solve), one GMRES per outer transfer, its K G G read at w + O (_shifted_apply)."""
        if not self._fixed_form_check(vertex, K):
            return None
        st = self._kernel_second(K, vertex)
        nb, naux, N = len(self.bosons), self.ctx.naux, self.ctx.N

        def whole(k):
            R = self.seed.nsrc
            if self._seed_zero(k):
                return None, None
            rs, rd = st.along_map(K.out, [k])[k]
            if rs is None:
                rs = np.zeros((nb, R, naux, N, N), dtype=complex)
            return self._kernel_solve(K, rs, rd, k)
        return BoxVertexTangent(whole, nb, (self.seed.nsrc, naux, N, N))

    def _apply_kernel_dynamic(self, K, L):
        """R5: the tangent of K G Gamma G for K = delta S / delta G at fixed form depending on frequency and L = G Gamma
        G (the I/L route's X = K L inside a kernel of cycle 3): the second-order engine's delta_Z (K G Gamma G) with
        Gamma fixed (_kernel_second), plus K G (delta Gamma) G for the vertex's own tangent (R4 where L comes from
        solve_l), read at w + O (_shifted_apply)."""
        if not self._fixed_form_check(L, K) and not depends_on(K, self.seed.leaf):
            return None
        if self.seed.leaf is not L.line:
            raise NotImplementedError('the tangent of a frequency-dependent kernel applied to L is written at fixed '
                                      'form, along the line of L')
        v = L.vertex
        if v.recipe[0] == 'solve_vertex' and v.recipe[1] is L.line and v.recipe[2] is K:
            # K L for L = G Gamma G with Gamma = B + x solved with this K is x itself (the BSE's fixed point), and its
            # tangent is R4's
            return self(v)
        st = self._kernel_second(K, L.vertex)
        tV = self(L).vertex_tangent
        nb, naux, N = len(self.bosons), self.ctx.naux, self.ctx.N

        def whole(k):
            R = self.seed.nsrc
            if self._seed_zero(k):
                return None, None
            rs, rd = st.along_map(K.out, [k])[k]
            rs = np.zeros((nb, R, naux, N, N), dtype=complex) if rs is None else rs
            if tV is not None:
                vs, vd = tV.whole(k) if isinstance(tV, BoxVertexTangent) else (tV.at(k, None), tV.box_at(k))
                if vs is not None or vd is not None:
                    vs = np.zeros_like(rs) if vs is None else vs
                    shape = vs.shape
                    ys, yd = self._shifted_apply(K, vs.reshape(nb, -1, N, N),
                                                 None if vd is None else vd.reshape(vd.shape[0], -1, *vd.shape[3:]),
                                                 self.transfers[k])
                    rs = rs + ys.reshape(shape)
                    yd = yd.reshape((yd.shape[0],) + shape[1:3] + yd.shape[2:])
                    rd = yd if rd is None else rd + yd
            return rs, rd
        return BoxVertexTangent(whole, nb, (self.seed.nsrc, naux, N, N))


# --------------------------------------------------------------------------------- helpers
def _kernel_static_part(K, rho):
    """The static part of K's response to a pair field whose sum over nu is rho (..., N, N): a_H Sigma_H[rho] +
    a_x Sigma_x[rho] (as Kernel.static_apply), with (a_H, a_x) the Hartree and exchange coefficients of the static part
    of K's level at its leaf. The static part of a level's tangent is the Hartree and exchange of the perturbed
    density (sigma_h, and the exchange of sigma_x and sigma_gw, Tangents._hartree and _exchange), so a frequency-
    dependent kernel has these coefficients too."""
    def walk(obj):
        op = obj.recipe[0]
        if op in ('add', 'sub'):
            a, b = walk(obj.recipe[1]), walk(obj.recipe[2])
            sign = 1 if op == 'add' else -1
            return a[0] + sign * b[0], a[1] + sign * b[1]
        if op == 'neg':
            a = walk(obj.recipe[1])
            return -a[0], -a[1]
        if op == 'sigma_h':
            return (1.0, 0.0) if obj.recipe[1] is K.leaf else (0.0, 0.0)
        if op in ('sigma_x', 'sigma_gw'):
            return (0.0, 1.0) if obj.recipe[1] is K.leaf else (0.0, 0.0)
        if op in ('sigma_il', 'zero') or not depends_on(obj, K.leaf):
            return 0.0, 0.0
        raise NotImplementedError(f'no static part known for {op!r} in a kernel at fixed form')
    a_h, a_x = walk(K.out)
    ctx = K.line.ctx
    B, N = ctx.B, ctx.N
    rho = np.asarray(rho)
    out = np.zeros(rho.shape, dtype=complex)
    if a_h:
        coeff = rho.reshape(-1, N * N) @ B.transpose(0, 2, 1).reshape(-1, N * N).T
        out = out + a_h * ctx.spin * (coeff @ B.reshape(-1, N * N)).reshape(rho.shape)
    if a_x:
        out = out - a_x * apply_sandwich(ctx.exchange_map, rho)
    return out


def _as_worker(run):
    """run(i0, i1) marked as a forked worker's (_IN_WORKER), for fork_ranges: set in the child alone."""
    def worker(i0, i1):
        global _IN_WORKER
        _IN_WORKER = True
        return run(i0, i1)
    return worker


def _pair_contract(L, R):
    """out[..., X, Y, a, d] = sum over n and b of L[..., n, X, a, b] R[..., n, Y, b, d], one batched matrix
    product over the leading axes (which broadcast)."""
    n, X, a, b = L.shape[-4:]
    Y, d = R.shape[-3], R.shape[-1]
    Lm = np.moveaxis(L, -4, -2).reshape(L.shape[:-4] + (X * a, n * b))
    Rm = np.moveaxis(R, -3, -2).reshape(R.shape[:-4] + (n * b, Y * d))
    out = (Lm @ Rm).reshape(np.broadcast_shapes(L.shape[:-4], R.shape[:-4]) + (X, a, Y, d))
    return np.moveaxis(out, -2, -3)


def _forks(backend, count):
    """Whether `count` independent tasks of a run on this backend are run in forked processes: more than one worker
    (transfer_workers), the main thread, a platform that forks, and not inside a forked worker (_IN_WORKER)."""
    return (min(backend.transfer_workers, count) > 1 and fork_available() and not _IN_WORKER
            and threading.current_thread() is threading.main_thread())


def shared_or_private(backend, count):
    """The function that makes the zero array which run_ranges's tasks write: shared_zeros where they run in forked
    processes (_forks), np.zeros where they run in this one."""
    return shared_zeros if _forks(backend, count) else np.zeros


def run_ranges(backend, fn, count, name):
    """fn(i0, i1) over contiguous ranges of range(count): in forked processes on the backend's transfer workers with
    BLAS at one thread (_forks, as Tangents._each_transfer), or the whole range in this process. Each task is the
    same arithmetic either way, so a run at one BLAS thread gives the same bits for any number of workers. name(i)
    names task i in an error."""
    if count < 1:
        return
    if _forks(backend, count):
        with blas_single_threaded(min_threads=1):
            fork_ranges(_as_worker(fn), count, min(backend.transfer_workers, count), name=name)
    else:
        fn(0, count)


def line_at(line, n):
    """line.at for a 2-D array of fermionic indices: (*n.shape, N, N)."""
    return line.at(n.ravel()).reshape(n.shape + (line.ctx.N, line.ctx.N))


def _pair_matrix(line, F):
    """The pair sum with weights F (N, N) in the line's orbitals as an (N*N, N*N) matrix: with
    A[(a, c), i] = V_ai V*_ci, chi[a, b, c, d] = (A F A^T)[(a, c), (d, b)]."""
    N = F.shape[0]
    V = line.V
    A = (V[:, None, :] * V.conj()[None, :, :]).reshape(N * N, N)
    return (A @ F @ A.T).reshape(N, N, N, N).transpose(0, 3, 1, 2).reshape(N * N, N * N)


def _pair_operator(left, right):
    """S[n] = sum over w and Q of left[w, n, Q] (x) right[w, n, Q] for left (w, n, Q, N, N) and right (w, n, Q, N,
    n_q), as (n, N*N, N*n_q) matrices S[n][(a, b), (c, d)] = sum left_ab right_cd: the map Y -> sum_{w, Q} left Y right
    at each n, one matrix product over (w, Q) per n (n_q = N, or the target columns of right's last index)."""
    w, nn, Q, N = left.shape[:4]
    lhs = left.transpose(1, 3, 4, 0, 2).reshape(nn, N * N, w * Q)
    rhs = right.transpose(1, 0, 2, 3, 4).reshape(nn, w * Q, -1)
    return lhs @ rhs


def _apply_pair_operator(S, Y):
    """sum_bc S[n][(a, b), (c, d)] Y[R, b, c] for S (n, N*N, N*n_q) and Y (R, N, N): (R, n, N, n_q)."""
    nn, N = S.shape[0], Y.shape[-1]
    nq = S.shape[2] // N
    S5 = S.reshape(nn, N, N, N, nq).transpose(0, 1, 4, 2, 3).reshape(nn * N * nq, N * N)    # [(n, a, d), (b, c)]
    return (S5 @ Y.reshape(-1, N * N).T).reshape(nn, N, nq, -1).transpose(3, 0, 1, 2)


def _as_floats(a):
    """The contiguous complex array a as float64 with its last axis twice as long, in place (mpi_grid's gathers move
    float64)."""
    return a.view(np.float64)


def _neg(t):
    if t is None:
        return None
    out = ThreePoint(t.ctx, False, None if t.static is None else -t.static, None if t.dyn is None else -t.dyn,
                     cols=t.cols)
    if t.box_sum is not None:
        out.box_sum = BoxSum(t.box_sum.line, -t.box_sum.rows, -t.box_sum.ends)
    if hasattr(t, 'coeff'):
        out.coeff = -t.coeff
    return out


def _add(a, b):
    if a is None:
        return b
    if b is None:
        return a
    if (a.cols is None) != (b.cols is None) or (a.cols is not None and not np.array_equal(a.cols, b.cols)):
        raise ValueError('two tangents in different columns (target columns against every column) cannot be added')
    static = a.static if b.static is None else (b.static if a.static is None else a.static + b.static)
    dyn = a.dyn if b.dyn is None else (b.dyn if a.dyn is None else a.dyn + b.dyn)
    out = ThreePoint(a.ctx, False, static, dyn, cols=a.cols)
    sums = [t.box_sum for t in (a, b) if t.box_sum is not None]
    if len(sums) == 2:
        if sums[0].line is not sums[1].line:
            raise ValueError('two tangents met by different closing lines cannot be added')
        sums = [BoxSum(sums[0].line, sums[0].rows + sums[1].rows, sums[0].ends + sums[1].ends)]
    out.box_sum = sums[0] if sums else None
    if hasattr(a, 'coeff') and hasattr(b, 'coeff'):
        out.coeff = a.coeff + b.coeff
    return out
