"""Closed forms of the Hedin cycles: the exact cost levers of SG-I/L's cycle 2 (`closed_forms.SGILCycle2`) and of
route C (`closed_forms.sg_gw_cycle2.SGGWContour`). They change the order of the sums and nothing else. L1 and L5 are
checked here against the code they replace, L2 and L3 against other settings of the new code (one worker, chunks of
one end and one pole, fewer fork blocks). The checks of the pole list and of route C against paths without the chunks
and the forks are test_hedin_closed_forms_cycle2's check_diagonal (the one-orbital path against the whole pole list's
element) and test_hedin_closed_forms_sggw's check_route_c (route C against route A).

L1: `Blocks.left` takes the term of the boson block (one matrix per side, occupied or virtual satellite orbital) as
one matrix product per end and side, and `Blocks.left_sum(W)` = sum_x W[:, x]^T H_x takes each end x with its own
column of W alone. L2: the pole list's 2 n_S unit poles (in CLOSED_FORMS_FORK_BLOCKS blocks) and route C's nodes run
on SGILCycle2.workers processes forked from the caller (`sg_il_cycle2.each_task` over processes.fork_ranges), each
writing its results into shared memory. L3: the blocks of the vertex H are built a chunk of ends at a time and its left
products L^T H taken a chunk of poles m of G^(1) at a time (SGILCycle2.chunk_mb MB), and the start's part of the pole
list sums over the poles first, W = L diag(-f) R_n^T. L5: chi^(2)(w) takes the sandwich L^T H R only between occupied
and empty poles of G^(1), where the bubble factor f_n - f_m is nonzero, and closes each chunk at once with that factor
and the orbital rows of R and L. The occupied and the empty poles are slices of R and L where the occupied come first,
as cycle 1 sorts them, and index arrays otherwise. The pairs of near-confluent poles E_m - w_nu = D_k (within
CLOSED_FORMS_CONFLUENT_GAP), which the pole list keeps whole as pair terms, are found on the satellites D_k sorted
(`sg_il_cycle2.near_pairs`). Symbols as in sg_il_cycle2's docstring: R and L the right and left eigenvectors of cycle
1's upfolded matrix, E_m its eigenvalues (the poles of G^(1)) with occupations f_m, D_k the satellite levels, w_nu =
+-Omega_S the TDHF poles, which the pole list takes one at a time as its unit poles. The checks (measured on the
workstation at one BLAS thread, 2026-12-21):

| check | measured | tolerance |
|---|---|---|
| 1. L1: left = L^T H.dense() and left_sum = sum_x W_x^T H_x, H's blocks at w = 0.7i (H2O/STO-3G) | 3e-16, 8e-16 | 1e-13 |
| 2. near_pairs = the dense test at every w_nu of H4/STO-3G: at the gap 0.02 Ha, at the gap equal to w_nu's smallest distance between a D_k and an E_m - w_nu (the pair there is out) and one ulp above it (the pair is in) | equal, 13 pairs, 8 on the edge | equal |
| 3. L5: chi_at = the bubble form with the whole sandwich (H2O/STO-3G, w = 0.7i and 0.05i), and chi_at with the occupied and empty poles as index arrays = as slices (w = 0.7i) | 3.5e-16, 0 | 1e-13 |
| 4. L3: chunks of 1e-3 MB (one end and one pole a chunk) = the default ones: the HOMO's pole list with its pair terms at the gap 0.02 Ha (H4/STO-3G, 13 pairs of unit poles, and LiH/STO-3G, 137 pairs of which 24 two-boson ones) and chi_at (H2O/STO-3G), and at 0.02 MB (one end and about 11 poles a chunk) route C's HOMO element at five points (H2O/STO-3G) | 5e-17, 2e-18, 5e-16, 3e-16 | 1e-13 |
| 5. L3 within a fork block: the HOMO's pole list in 3 fork blocks (several unit poles a block and a piece) = in CLOSED_FORMS_FORK_BLOCKS = 64 (one a block on these molecules, which have 8 and 16 unit poles), H4/STO-3G and LiH/STO-3G | 1.9e-16, 1.3e-16 | 1e-13 |
| 6. L2: two forked workers = one, bitwise: the pole list with its pair terms (H4) and route C's element (H2O), and each_task's two tasks on two workers ran in two child processes | equal | equal |

23 s on the workstation at one BLAS thread, 0.14 GB.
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
FEW_BLOCKS = 3                              # fork blocks of several unit poles each (H4 has 8, LiH 16)
LIH = ('Li 0 0 0; H 0 0 1.6', 'sto-3g')     # as test_hedin_closed_forms_cycle2: two-boson pair terms at PAIR_GAP
LISTS = ('H4/STO-3G', 'LiH/STO-3G')         # the pole lists' molecules: pairs of unit poles (H4), two-boson ones (LiH)


def rel(a, b):
    """max |a - b| / max |b|: 0 for two empty arrays, inf for arrays of different shapes."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return np.inf
    if not a.size:
        return 0.0
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-300))


def cycles():
    return {name: SGILCycle2(start_from_mf(rhf(*geometry), name)) for name, geometry in
            (('H4/STO-3G', H4), ('H2O/STO-3G', H2O), ('LiH/STO-3G', LIH))}


def with_module(name, value, fn):
    """fn() with sg_il_cycle2's module constant `name` at value (the module reads it at the call)."""
    saved = getattr(cycle2_module, name)
    setattr(cycle2_module, name, value)
    try:
        return fn()
    finally:
        setattr(cycle2_module, name, saved)


def pole_list(c2, chunk_mb=None, workers=1):
    """The HOMO's pole list (poles, residues, (a, b, A)) at the pair gap PAIR_GAP, with chunk_mb and workers."""
    saved = c2.chunk_mb, c2.workers
    c2.chunk_mb, c2.workers = (chunk_mb or saved[0]), workers
    try:
        with blas_single_threaded(min_threads=1):
            return with_module('CLOSED_FORMS_CONFLUENT_GAP', PAIR_GAP, lambda: c2.sigma_c_diagonal(c2.nocc - 1))
    finally:
        c2.chunk_mb, c2.workers = saved


def same_list(a, b):
    """Whether two pole lists have the same poles and pair poles bitwise, and the largest relative difference of their
    residues and pair weights."""
    same = np.array_equal(a[0], b[0]) and np.array_equal(a[2][0], b[2][0]) and np.array_equal(a[2][1], b[2][1])
    return same, max(rel(a[1], b[1]), rel(a[2][2], b[2][2]))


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
    """1. L1 against the dense blocks."""
    H = c2.blocks_at(c2.F, 0.7j)
    dense = H.dense()
    err = rel(H.left(c2.L), np.einsum('ba,xbc->xac', c2.L, dense))
    W = np.random.default_rng(7).standard_normal((c2.N1, len(c2.F))) * (1 + 0.5j)
    err2 = rel(H.left_sum(W), np.einsum('bx,xbc->c', W, dense))
    return check(err < LEVER_TOL and err2 < LEVER_TOL, f'{name}: L1, left = L^T H and left_sum = sum_x W_x^T H_x',
                 f'{err:.1e}, {err2:.1e}')


def check_near_pairs(c2, name):
    """2. near_pairs against the dense test at every w_nu: at PAIR_GAP, and with the gap at w_nu's smallest distance
    (the dense test's own number, so that the boundary decides and the pair there is out) and one ulp above it."""
    E, D, f = c2.E, c2.D, c2.f
    same, count, edge = True, 0, 0
    for w in np.concatenate([c2.Om, -c2.Om]):
        c = f - float(w.real < 0)
        Em = E[(c != 0) & c2.bright]
        dist = np.abs(D[None, :] - Em[:, None] + w)
        least = dist.min()
        for gap in (PAIR_GAP, least, np.nextafter(least, np.inf)):
            i, k = cycle2_module.near_pairs(Em, D, w, gap)
            i0, k0 = np.nonzero(dist < gap)
            same &= np.array_equal(i, i0) and np.array_equal(k, k0)
        count += int(np.count_nonzero(dist < PAIR_GAP))
        edge += int(np.count_nonzero(dist == least))
    return check(same and count > 0 and edge > 0, f'{name}: near_pairs = the dense test at every w_nu, at the gap '
                 f'{PAIR_GAP} Ha and at the gap equal to its smallest distance and one ulp above',
                 f'{count} pairs, {edge} on the edge')


def check_chi(c2, name):
    """3. L5: chi_at against the bubble form with the whole sandwich, and chi_at with the occupied and empty poles as
    index arrays (the form for poles in any order) against the slices it takes here."""
    err = max(rel(c2.chi_at(w), chi_whole(c2, w)) for w in (0.7j, 0.05j))
    blocks = c2.bubble_blocks()
    as_arrays = tuple(tuple(np.arange(len(c2.f))[s] for s in pair) for pair in blocks)
    c2.bubble_blocks = lambda: as_arrays
    try:
        chi_arrays = c2.chi_at(0.7j)
    finally:
        del c2.bubble_blocks
    err_arrays = rel(chi_arrays, c2.chi_at(0.7j))
    slices = all(isinstance(s, slice) for pair in blocks for s in pair)
    return check(slices and max(err, err_arrays) < LEVER_TOL, f'{name}: L5, chi_at = the bubble form with the whole '
                 'sandwich, and with the poles as index arrays = as slices', f'{err:.1e}, {err_arrays:.1e}')


def check_chunks(cs, lists, route_default, name_c):
    """4. L3: chunks of TINY_CHUNK_MB (ROUTE_C_CHUNK_MB in route C) against the default ones."""
    same, errs, counts = True, [], []
    for name in LISTS:
        s, err = same_list(pole_list(cs[name], TINY_CHUNK_MB), lists[name])
        same &= s and len(lists[name][2][0]) > 0
        errs.append(err)
        counts.append(f'{len(lists[name][2][0])} on {name}')
    c2c = cs[name_c]
    saved = c2c.chunk_mb
    c2c.chunk_mb = TINY_CHUNK_MB
    try:
        chi_tiny = c2c.chi_at(0.7j)
    finally:
        c2c.chunk_mb = saved
    errs.append(rel(chi_tiny, c2c.chi_at(0.7j)))
    errs.append(rel(route_c(c2c, ROUTE_C_CHUNK_MB), route_default))
    return check(same and max(errs) < LEVER_TOL,
                 f'L3, chunks of {TINY_CHUNK_MB} MB ({ROUTE_C_CHUNK_MB} MB in route C) = the default ones: the HOMO\'s '
                 f'pole list with its pair terms ({", ".join(counts)}), {name_c}\'s chi_at and route C',
                 ', '.join(f'{e:.1e}' for e in errs))


def check_blocks(cs, lists):
    """5. L3 within a fork block: the pole list in FEW_BLOCKS blocks, several unit poles a block and a piece, against
    the default CLOSED_FORMS_FORK_BLOCKS, which holds one unit pole a block on these molecules."""
    same, errs, sizes = True, [], []
    for name in LISTS:
        c2 = cs[name]
        s, err = same_list(with_module('CLOSED_FORMS_FORK_BLOCKS', FEW_BLOCKS, lambda: pole_list(c2)), lists[name])
        same &= s and FEW_BLOCKS < 2 * c2.nS <= cycle2_module.CLOSED_FORMS_FORK_BLOCKS
        errs.append(err)
        sizes.append(f'{2 * c2.nS} unit poles on {name}')
    return check(same and max(errs) < LEVER_TOL,
                 f'L3 within a fork block: the HOMO\'s pole list in {FEW_BLOCKS} blocks = in '
                 f'{cycle2_module.CLOSED_FORMS_FORK_BLOCKS} ({", ".join(sizes)})', ', '.join(f'{e:.1e}' for e in errs))


def check_forks(cs, lists, route_default, name_c):
    """6. L2: two forked workers against one, bitwise, and each_task's two tasks on two workers in child processes."""
    if not fork_available():
        return check(True, 'L2: no fork on this platform, the workers run in turn')
    forked = cycle2_module.forking(2, 2)
    pids = cycle2_module.task_array(forked, 2, dtype=float)

    def note(i):
        pids[i] = os.getpid()

    cycle2_module.each_task(note, 2, workers=2)
    children = forked and len(set(pids.tolist())) == 2 and float(os.getpid()) not in pids.tolist()
    name_p = LISTS[0]
    a, b = pole_list(cs[name_p], workers=2), lists[name_p]
    same = (np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
            and all(np.array_equal(x, y) for x, y in zip(a[2], b[2])))
    same_c = np.array_equal(route_c(cs[name_c], workers=2), route_default)
    return check(children and same and same_c, f'L2, two forked workers = one, bitwise: {name_p}\'s pole list with its '
                 f'pair terms and {name_c}\'s route C, and each_task\'s two tasks ran in two child processes')


def run():
    cs = cycles()
    lists = {name: pole_list(cs[name]) for name in LISTS}
    route_default = route_c(cs['H2O/STO-3G'])
    ok = True
    ok &= check_left(cs['H2O/STO-3G'], 'H2O/STO-3G')
    ok &= check_near_pairs(cs['H4/STO-3G'], 'H4/STO-3G')
    ok &= check_chi(cs['H2O/STO-3G'], 'H2O/STO-3G')
    ok &= check_chunks(cs, lists, route_default, 'H2O/STO-3G')
    ok &= check_blocks(cs, lists)
    ok &= check_forks(cs, lists, route_default, 'H2O/STO-3G')
    return ok


def test_hedin_closed_forms_levers():
    assert run()


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
