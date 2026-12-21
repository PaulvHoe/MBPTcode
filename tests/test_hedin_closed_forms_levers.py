"""Closed forms of the Hedin cycles: the exact cost levers of SG-I/L's cycle 2 (`closed_forms.SGILCycle2`) and of
route C (`closed_forms.sg_gw_cycle2.SGGWContour`), each against the code path it replaces or the serial run. They
change the order of the sums and nothing else.

L1: `Blocks.left` takes the term of the boson block (one matrix per side, occupied or virtual satellite orbital) as
one matrix product per end and side, and `Blocks.left_sum(W)` = sum_x W[:, x]^T H_x takes each end x with its own
column of W alone. L2: the pole list's 2 n_S unit poles (in CLOSED_FORMS_FORK_BLOCKS blocks) and route C's nodes run
on SGILCycle2.workers processes forked from the caller (`sg_il_cycle2.each_task` over processes.fork_ranges), each
writing its results into shared memory. L3: the blocks of the vertex H are built a chunk of ends at a time and its left
products L^T H taken a chunk of poles m of G^(1) at a time (SGILCycle2.chunk_mb MB), and the start's part of the pole
list sums over the poles first, W = L diag(-f) R_n^T. L5: chi^(2)(w) takes the sandwich L^T H R only between occupied
and empty poles of G^(1), where the bubble factor f_n - f_m is nonzero, and closes each chunk at once with that factor
and the orbital rows of R and L. The pairs of near-confluent poles E_m - w_nu = D_k (within
CLOSED_FORMS_CONFLUENT_GAP), which the pole list keeps whole as pair terms, are found on the satellites D_k sorted
(`sg_il_cycle2.near_pairs`). Symbols as in sg_il_cycle2's docstring: R and L the right and left eigenvectors of cycle
1's upfolded matrix, E_m its eigenvalues (the poles of G^(1)) with occupations f_m, D_k the satellite levels, w_nu =
+-Omega_S the TDHF poles. The checks (measured on the workstation at one BLAS thread, 2026-12-21):

| check | measured | tolerance |
|---|---|---|
| 1. L1: left = L^T H.dense() and left_sum = sum_x W_x^T H_x, H's blocks at w = 0.7i (H2O/STO-3G) | 3e-16, 8e-16 | 1e-13 |
| 2. near_pairs = the dense test at every w_nu of H4/STO-3G, gap 0.02 Ha | equal, 13 pairs | equal |
| 3. L5: chi_at = the bubble form with the whole sandwich (H2O/STO-3G, w = 0.7i and 0.05i) | 4e-16 | 1e-13 |
| 4. L3: chunks of 1e-3 MB (one end and one pole a chunk) = the default ones: the HOMO's pole list with its 13 pair terms (H4/STO-3G, gap 0.02 Ha) and chi_at (H2O/STO-3G), and at 0.02 MB route C's HOMO element at five points (H2O/STO-3G) | 5e-17, 6e-16, 1e-16 | 1e-13 |
| 5. L2: two forked workers = one, bitwise: the pole list with its pair terms (H4) and route C's element (H2O) | equal | equal |

20 s on the workstation at one BLAS thread.
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
warnings.simplefilter('ignore')

import numpy as np  # noqa: E402
from test_hedin_closed_forms_cycle2 import H2O, H4, rhf, start_from_mf  # noqa: E402
from test_hedin_cycles_matsubara import check  # noqa: E402
from src.Base.utils.parallel.processes import fork_available  # noqa: E402
from src.Base.utils.parallel.threads import blas_single_threaded  # noqa: E402
from src.SingleReference.HedinCycles.closed_forms import SGILCycle2  # noqa: E402
from src.SingleReference.HedinCycles.closed_forms import sg_il_cycle2 as cycle2_module  # noqa: E402
from src.SingleReference.HedinCycles.closed_forms.sg_gw_cycle2 import SGGWContour  # noqa: E402

LEVER_TOL = 1e-13                           # the levers change the order of the sums only
PAIR_GAP = 0.02                             # Ha, the gap of test_hedin_closed_forms_cycle2's pair terms on H4
TINY_CHUNK_MB = 1e-3                        # one end and one pole a chunk on these molecules
ROUTE_C_CHUNK_MB = 0.02                     # route C: one end and about 11 poles a chunk (H2O/STO-3G)


def rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-300))


def cycles():
    return {name: SGILCycle2(start_from_mf(rhf(*geometry), name)) for name, geometry in
            (('H4/STO-3G', H4), ('H2O/STO-3G', H2O))}


def with_gap(gap, fn):
    """fn() with the module's CLOSED_FORMS_CONFLUENT_GAP at gap."""
    saved = cycle2_module.CLOSED_FORMS_CONFLUENT_GAP
    cycle2_module.CLOSED_FORMS_CONFLUENT_GAP = gap
    try:
        return fn()
    finally:
        cycle2_module.CLOSED_FORMS_CONFLUENT_GAP = saved


def pole_list(c2, chunk_mb=None, workers=1):
    """The HOMO's pole list (poles, residues, (a, b, A)) at the pair gap PAIR_GAP, with chunk_mb and workers."""
    saved = c2.chunk_mb, c2.workers
    c2.chunk_mb, c2.workers = (chunk_mb or saved[0]), workers
    try:
        with blas_single_threaded(min_threads=1):
            return with_gap(PAIR_GAP, lambda: c2.sigma_c_diagonal(c2.nocc - 1))
    finally:
        c2.chunk_mb, c2.workers = saved


def route_c(c2, chunk_mb=None, workers=1):
    """Route C's HOMO element at five points, built with chunk_mb and workers."""
    saved = c2.chunk_mb, c2.workers
    c2.chunk_mb, c2.workers = (chunk_mb or saved[0]), workers
    try:
        with blas_single_threaded(min_threads=1):
            gw = SGGWContour.from_cycle(c2)
            p = c2.nocc - 1
            return np.array([gw.sigma_c_at(p, z) for z in c2.e[p] + np.array([0.1j, 0.5 + 0.05j, -0.5 + 0.05j, 1j,
                                                                                -2 + 0.2j])])
    finally:
        c2.chunk_mb, c2.workers = saved


def chi_whole(c2, w):
    """chi^(2)(w) by the bubble form with the whole sandwich L^T H R (the code before lever L5)."""
    n, F, R, L, E, f = c2.n, c2.F, c2.R, c2.L, c2.E, c2.f
    dens = np.einsum('Pba,am,bn->Pmn', F, R[:n], L[:n], optimize=True)
    occ = f[None, :] - f[:, None]
    M = c2.blocks_at(F, w).sandwich(L, R)
    den = w - E[:, None] + E[None, :]
    fac = np.divide(occ, den, out=np.zeros_like(den), where=occ != 0)
    return c2.s * np.einsum('Pmn,mn,Qmn->PQ', dens, fac, M, optimize=True)


def check_left(c2, name):
    H = c2.blocks_at(c2.F, 0.7j)
    dense = H.dense()
    err = rel(H.left(c2.L), np.einsum('ba,xbc->xac', c2.L, dense))
    W = np.random.default_rng(7).standard_normal((c2.N1, len(c2.F))) * (1 + 0.5j)
    err2 = rel(H.left_sum(W), np.einsum('bx,xbc->c', W, dense))
    return check(err < LEVER_TOL and err2 < LEVER_TOL, f'{name}: L1, left = L^T H and left_sum = sum_x W_x^T H_x',
                 f'{err:.1e}, {err2:.1e}')


def check_near_pairs(c2, name):
    E, D, f = c2.E, c2.D, c2.f
    same, count = True, 0
    for w in np.concatenate([c2.Om, -c2.Om]):
        c = f - float(w.real < 0)
        Em = E[(c != 0) & c2.bright]
        i, k = cycle2_module.near_pairs(Em, D, w, PAIR_GAP)
        i0, k0 = np.nonzero(np.abs(D[None, :] - Em[:, None] + w) < PAIR_GAP)
        same &= np.array_equal(i, i0) and np.array_equal(k, k0)
        count += len(i0)
    return check(same and count > 0, f'{name}: near_pairs = the dense test at every w_nu, gap {PAIR_GAP} Ha',
                 f'{count} pairs')


def check_chi(c2, name):
    err = max(rel(c2.chi_at(w), chi_whole(c2, w)) for w in (0.7j, 0.05j))
    return check(err < LEVER_TOL, f'{name}: L5, chi_at = the bubble form with the whole sandwich', f'{err:.1e}')


def check_chunks(il_pairs, il_c):
    (name_p, c2p), (name_c, c2c) = il_pairs, il_c
    a, b = pole_list(c2p, TINY_CHUNK_MB), pole_list(c2p)
    same_poles = np.array_equal(a[0], b[0]) and np.array_equal(a[2][0], b[2][0]) and np.array_equal(a[2][1], b[2][1])
    err_list = max(rel(a[1], b[1]), rel(a[2][2], b[2][2]))
    saved = c2c.chunk_mb
    c2c.chunk_mb = TINY_CHUNK_MB
    try:
        chi_tiny = c2c.chi_at(0.7j)
    finally:
        c2c.chunk_mb = saved
    err_chi = rel(chi_tiny, c2c.chi_at(0.7j))
    err_c = rel(route_c(c2c, ROUTE_C_CHUNK_MB), route_c(c2c))
    return check(same_poles and len(b[2][0]) > 0 and max(err_list, err_chi, err_c) < LEVER_TOL,
                 f'L3, chunks of {TINY_CHUNK_MB} MB ({ROUTE_C_CHUNK_MB} MB in route C) = the default ones: '
                 f'{name_p}\'s pole list with its {len(b[2][0])} pair terms, {name_c}\'s chi_at and route C',
                 f'{err_list:.1e}, {err_chi:.1e}, '
                 f'{err_c:.1e}')


def check_forks(il_pairs, il_c):
    (name_p, c2p), (name_c, c2c) = il_pairs, il_c
    if not fork_available():
        return check(True, 'L2: no fork on this platform, the workers run in turn')
    a, b = pole_list(c2p, workers=2), pole_list(c2p, workers=1)
    same = (np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
            and all(np.array_equal(x, y) for x, y in zip(a[2], b[2])))
    same_c = np.array_equal(route_c(c2c, workers=2), route_c(c2c, workers=1))
    return check(same and same_c, f'L2, two forked workers = one, bitwise: {name_p}\'s pole list with its pair terms '
                 f'and {name_c}\'s route C')


def run():
    cs = cycles()
    ok = True
    ok &= check_left(cs['H2O/STO-3G'], 'H2O/STO-3G')
    ok &= check_near_pairs(cs['H4/STO-3G'], 'H4/STO-3G')
    ok &= check_chi(cs['H2O/STO-3G'], 'H2O/STO-3G')
    ok &= check_chunks(('H4/STO-3G', cs['H4/STO-3G']), ('H2O/STO-3G', cs['H2O/STO-3G']))
    ok &= check_forks(('H4/STO-3G', cs['H4/STO-3G']), ('H2O/STO-3G', cs['H2O/STO-3G']))
    return ok


def test_hedin_closed_forms_levers():
    assert run()


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
