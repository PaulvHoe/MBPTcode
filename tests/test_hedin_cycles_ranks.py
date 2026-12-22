"""One run of the Hedin cycles' Matsubara backend split over ranks, forked workers and blocks of memory (fast,
2026-12-22). Inside mpi_grid.distributed(comm) every rank runs the same cycles, and the transfers of the vertex box,
which the tangent engine computes independently, are shared among the ranks (tangents.Tangents._sigma_terms,
docs/parallel.md). A run with targets (SG-I/L's cycle 2 in target columns) also keeps its memory small: the start's
vertex on the pairs that carry weight (backend.PairVertex), the vertex box met by the self-energy's line transfer by
transfer (backend.BoxSum) and the static direction's partial fractions a few row orbitals at a time
(Tangents._row_pass). The ranks here are threads (simulated_comm.run_simulated), tests/test_hedin_cycles_ranks_mpi.py
runs them on MPI. H2O/STO-3G runs without symmetry, N2/STO-3G in D2h, at the grids of
tests/test_hedin_cycles_targets.py, everything at one BLAS thread.

1. Ranks: SG-I/L with a target, weighted pairs and the closed boson sums on H2O over 2, 3 and 9 ranks (9 are more than
   the 7 transfers, so that some ranks hold none), the same on N2 without the closed sums over 2 ranks, and SG-Gamma/W
   in every column on H2O over 2 ranks, each bitwise the run on one rank, on every rank. Each rank gets a system of its
   own, its orbitals with other signs, and a beta that differs in the last digits, as separate SCF runs would give, so
   that the check fails where a rank keeps its own.
2. Forked workers: the same three runs with two workers a rank, bitwise the runs with one.
3. Small blocks: the runs with targets at a tile of SMALL_TILE GB, where the static map takes several blocks of the
   box's frequencies and the pass one row orbital at a time (both counted), against the default tile to SPLIT_TOL, and
   over 2 ranks bitwise the run on one rank at that tile. The same on H2O at a tile that lets the pass take two row
   orbitals at a time, where the transfers of one rank alone would let it take three.
4. The start's vertex on its pairs: PairVertex against the dense solve's array of a run without weighted pairs, read by
   an integer, a slice, an index array and a tuple, in blocks of factors (block), in target columns (columns) and with
   the bare vertex (with_bare), to VERTEX_TOL, its half at negative frequencies the conjugate to the bit, the solve made
   once for both of a run's BSEs, and real_product against numpy's promoted product.
5. The kernel's matrix: Kernel.static_matrix against static_apply on every unit pair, singlet and triplet, and
   read-only.
6. The final sums on the diagonal start line (_diagonal_sigma) against the general ones (_three_point_sigma), SG-I/L's
   and SG-Gamma/W's cycle 1 with and without the closed sums, to SPLIT_TOL, with the same path counters and held-out
   residuals of rounding size in both.
7. The vertex box met by the line: Sigma^(2)'s target column from along_map with the self-energy's line against the one
   that holds the box part, and the same with the transfers -m computed (USE_TRANSFER_SYMMETRY off) and with the mirror
   images met on their own (a line taken as not its own mirror image), each to SPLIT_TOL.
8. The refusals: a closing line without target columns, sources that are not the Coulomb factors, a box part met by
   another line than the self-energy's, and one in SG-Gamma/W's self-energy.

Run: python tests/test_hedin_cycles_ranks.py (about 25 s on one BLAS thread, two forked workers for a second, 1.5 GB
peak footprint), or under pytest.
"""
import contextlib
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import numpy as np

from test_hedin_cycles_matsubara import check
from test_hedin_cycles_point_group import backend, mean_field, refused
from test_hedin_cycles_targets import CLOSED_COUNTS, SYMMETRY, homo
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.Base.utils.parallel.threads import blas_single_threaded
from src.SingleReference.HedinCycles import run_cycles
from src.SingleReference.HedinCycles.matsubara import dlr, tangents
from src.SingleReference.HedinCycles.matsubara.backend import PairVertex, ThreePoint, real_product
from src.SingleReference.HedinCycles.matsubara.systems import Reference, System, from_pyscf
from src.SingleReference.HedinCycles.schemes import start_level

#: two orders of the same sums, relative to the largest element (measured up to 5e-16 on these runs, 2026-12-22)
SPLIT_TOL = 1e-13
#: the vertex from its pair density against the dense solve, relative (measured up to 5e-16): the pairs left out carry
#: weights below HEDIN_PAIR_WEIGHT_CUT of the largest
VERTEX_TOL = 1e-11
#: the tile (GB) of check 3: the static map's blocks hold two frequencies of the box and the pass one row orbital
SMALL_TILE = 2e-5
#: the held-out residual of a final sum's DLR tail where it is rounding
RESIDUAL_BAR = 1e-9


def rank_system(label, rank, ncore=0):
    """The system of label as this rank's own SCF might give it: every (rank + 1)-th orbital with the other sign."""
    s = from_pyscf(mean_field(label, SYMMETRY[label]), label, spin_adapted=True, ncore=ncore)
    d = np.where(np.arange(s.norb) % (rank + 1) == 0, -1.0, 1.0) if rank else np.ones(s.norb)
    ref = Reference(d[:, None] * s.reference.density * d, s.reference.levels)
    return System(d[:, None] * s.h * d, d[:, None] * s.B * d, s.nelec, s.name, s.spin, ref, s.irreps)


def beta_of(label):
    mf = mean_field(label, SYMMETRY[label])
    nocc = mf.mol.nelectron // 2
    return 30.0 / (mf.mo_energy[nocc] - mf.mo_energy[nocc - 1])


@contextlib.contextmanager
def setting(module, name, value):
    """module.name set to value inside the block, restored after it."""
    saved = getattr(module, name)
    setattr(module, name, value)
    try:
        yield
    finally:
        setattr(module, name, saved)


#: the three runs of checks 1 to 3: label, scheme, targets, hedin arguments
def runs():
    return {'H2O, SG-I/L with a target and the closed sums': ('H2O-sto', 'sg_il', (homo('H2O-sto') - 1,), dict(
                weighted_pairs=True, closed_boson_sums=True, **CLOSED_COUNTS)),       # the HOMO without the frozen 1s
            'N2, SG-I/L with a target': ('N2-sto', 'sg_il', (homo('N2-sto'),), dict(weighted_pairs=True)),
            'H2O, SG-Gamma/W': ('H2O-sto', 'sg_gw', None, {})}


_ONE = {}


def sigma2(name, ranks=1, workers=1):
    """Sigma^(2) of one of the runs on every rank, as a list."""
    label, scheme, targets, hedin = runs()[name]
    hedin = dict(hedin)
    ncore = hedin.pop('ncore', 0)

    def one(comm):
        rank = 0 if comm is None else comm.Get_rank()
        alg = backend(label, symmetry=SYMMETRY[label], n_workers=workers, system=rank_system(label, rank, ncore),
                      beta=beta_of(label) * (1 + 1e-13 * rank), **hedin)
        return run_cycles(alg, scheme, 'HF', 2, targets=targets).sigmas[2].at_grid()

    return [one(None)] if ranks == 1 else run_simulated(one, ranks)


def one_rank(name):
    if name not in _ONE:
        _ONE[name] = sigma2(name)[0]
    return _ONE[name]


def same(a, b):
    return np.array_equal(a, b, equal_nan=True)


def rel(a, b):
    """The largest difference relative to b's largest element, the columns outside the targets (NaN in both) left
    out."""
    if not np.array_equal(np.isnan(a), np.isnan(b)):
        return np.inf
    return float(np.nanmax(np.abs(a - b)) / np.nanmax(np.abs(b)))


def check_ranks():
    ok = True
    for name, counts in zip(runs(), ((2, 3, 9), (2,), (2,))):
        for ranks in counts:
            every = sigma2(name, ranks=ranks)
            ok &= check(len(every) == ranks and all(same(s, one_rank(name)) for s in every),
                        f'{name}: {ranks} ranks, bitwise one rank on every rank')
    return ok


def check_workers():
    ok = True
    for name in runs():
        ok &= check(same(sigma2(name, workers=2)[0], one_rank(name)), f'{name}: two forked workers, bitwise one')
    return ok


def check_small_blocks():
    ok = True
    orbitals, blocks = [], []
    saved_orbitals, saved_blocks = tangents.row_pass_orbitals, tangents.Tangents._nu_blocks

    def row_pass_orbitals(*args):
        orbitals.append(saved_orbitals(*args))
        return orbitals[-1]

    def nu_blocks(self, *args):
        out = saved_blocks(self, *args)
        blocks.append(len(out))
        return out

    for name in list(runs())[:2]:
        big = one_rank(name)
        with setting(tangents, 'HEDIN_TILE_GB', SMALL_TILE):
            orbitals.clear()
            blocks.clear()
            with setting(tangents, 'row_pass_orbitals', row_pass_orbitals), \
                    setting(tangents.Tangents, '_nu_blocks', nu_blocks):
                small = sigma2(name)[0]
            two = sigma2(name, ranks=2)
        err = rel(small, big)
        ok &= check(err <= SPLIT_TOL and set(orbitals) == {1} and max(blocks) > 1 and all(same(s, small) for s in two),
                    f'{name}: a tile of {SMALL_TILE:g} GB against the default, and over 2 ranks bitwise',
                    f'{err:.1e}, {set(orbitals)} row orbital at a time, up to {max(blocks)} blocks of frequencies')

    # ranges of the row orbital that hold several of them, as a larger molecule's do, at a tile where the frequencies of
    # one rank's transfers alone would let the pass take three at a time and those of every rank's let it take two
    name = list(runs())[0]
    alg = backend('H2O-sto', **runs()[name][3])
    g, N, Q = alg.grids, alg.ctx.N, alg.ctx.naux
    tile = 3 * tangents._row_bytes(N, Q, 2 * g.n_vertex, g.m_vertex // 2, 1) / 2 ** 30
    with setting(tangents, 'HEDIN_TILE_GB', tile), setting(tangents, 'STATIC_PASS_CHUNKS', 2):
        orbitals.clear()
        with setting(tangents, 'row_pass_orbitals', row_pass_orbitals):
            one, two = sigma2(name)[0], sigma2(name, ranks=2)
    err = rel(one, one_rank(name))
    return ok & check(err <= SPLIT_TOL and set(orbitals) == {2} and all(same(s, one) for s in two),
                      f'{name}: the pass takes as many row orbitals at a time on every rank, bitwise one rank',
                      f'{err:.1e}, {set(orbitals)} at a time')


def start_kernel(alg):
    S0 = start_level(alg, 'HF')
    return alg.kernel(lambda G: alg.sigma_h(G) + S0(G), alg.line0)


def check_pair_vertex():
    ok = True
    for label in ('H2O-sto', 'N2-sto'):
        dense = backend(label, symmetry=SYMMETRY[label])
        c = dense.solve_vertex(dense.line0, start_kernel(dense)).static
        alg = backend(label, symmetry=SYMMETRY[label], weighted_pairs=True)
        alg.check_memory(2, 'sg_il', targets=(homo(label),))                       # a run with targets
        vertex = alg.solve_vertex(alg.line0, start_kernel(alg))
        X, B, M, N = vertex.static, alg.ctx.B, alg.grids.m_boson, alg.ctx.N
        # the factors and orbitals of the two backends are those of one mean field, made twice the same way
        assert np.array_equal(B, dense.ctx.B)
        some, rows, cols = np.array([0, M, 2 * M]), slice(1, 4), np.array([0, N - 1])
        reads = {'an integer': (X[M + 2], c[M + 2]), 'a slice': (X[M - 2:M + 3], c[M - 2:M + 3]),
                 'an index array': (X[some], c[some]), 'a tuple': (X[some, rows], c[some, rows]),
                 'a tuple with an integer': (X[M + 1, 2, 1:3], c[M + 1, 2, 1:3]),
                 'block': (X.block(some, rows), c[some, rows]), 'columns': (X.columns(cols), c[..., cols]),
                 'with_bare': (X.with_bare(B)[some], c[some] + B[None]),
                 'with_bare, block': (X.with_bare(B).block(some, rows), (c + B[None])[some, rows]),
                 'with_bare, columns': (X.with_bare(B).columns(cols), (c + B[None])[..., cols])}
        errors = {k: rel(a, b) if a.shape == b.shape else np.inf for k, (a, b) in reads.items()}
        again = alg.solve_vertex(alg.line0, start_kernel(alg))
        ok &= check(isinstance(X, PairVertex) and X.shape == c.shape and len(X) == len(c)
                    and max(errors.values()) <= VERTEX_TOL
                    and all(np.array_equal(X[M - m], X[M + m].conj()) for m in (1, M)) and again.static.S is X.S,
                    f'{label}: the vertex on its {len(X.P)} of {N * N} pairs against the dense solve, solved once',
                    f'{max(errors.values()):.1e} ({max(errors, key=errors.get)})')
    rng = np.random.default_rng(5)
    A, Z = rng.normal(size=(7, 5)), rng.normal(size=(5, 9)) + 1j * rng.normal(size=(5, 9))
    err = max(rel(real_product(A, Z), A @ Z), rel(real_product(A, Z[:, 1::2]), A @ Z[:, 1::2]))
    return ok & check(err <= 1e-14, 'real_product against the promoted product, also of a strided matrix', f'{err:.1e}')


def check_kernel_matrix():
    alg = backend('H2O-sto', symmetry=False)
    K = start_kernel(alg)
    N = alg.ctx.N
    unit = np.eye(N * N).reshape(N * N, N, N)
    worst = max(rel(K.static_matrix(t), K.static_apply(unit, t).reshape(N * N, N * N).T.real) for t in (False, True))
    return check(worst <= 1e-14 and not K.static_matrix().flags.writeable
                 and start_kernel(alg).static_matrix() is K.static_matrix(),
                 'Kernel.static_matrix against static_apply on every unit pair, one read-only matrix for equal kernels',
                 f'{worst:.1e}')


def check_diagonal_sums():
    ok = True
    for scheme in ('sg_il', 'sg_gw'):
        for closed in (False, True):
            hedin = dict(closed_boson_sums=True, **CLOSED_COUNTS) if closed else {}
            out = []
            for identity in (tangents.identity_basis, lambda line: False):        # the diagonal line taken as general
                with setting(tangents, 'identity_basis', identity):
                    alg = backend('H2O-sto', symmetry=False, **hedin)
                    out.append((run_cycles(alg, scheme, 'HF', 1).sigmas[1].at_grid(),
                                {k: v for k, v in alg.closed_sums_info['paths'].items() if 'final sum' in k},
                                alg.closed_sums_info['tail_residual']))
            (a, paths_a, res_a), (b, paths_b, res_b) = out
            err = rel(a, b)
            residuals = (res_a is None and res_b is None) if not closed else max(res_a, res_b) <= RESIDUAL_BAR
            ok &= check(err <= SPLIT_TOL and paths_a == paths_b and residuals,
                        f'{scheme}, cycle 1{" with the closed sums" if closed else ""}: the sums on the diagonal line '
                        f'against the general ones', f'{err:.1e}, {paths_a}, residuals {res_a}, {res_b}')
    return ok


def cycle2_column(closing=True, **hedin):
    """SG-I/L's -v G^(1) X^(2) in the HOMO's column on H2O, with X's box part met as it is made or held, and X."""
    alg = backend('H2O-sto', symmetry=False, weighted_pairs=True, **hedin)
    h = (homo('H2O-sto') - alg.system.B.shape[1] + 7,)                             # one lower with the 1s frozen
    alg.check_memory(2, 'sg_il', targets=h)
    hist = run_cycles(alg, 'sg_il', 'HF', 1)
    G = alg.dyson(hist.sigmas[1])
    alg.check_memory(2, 'sg_il', targets=h)
    X = alg.along_map(hist.sigmas[1], hist.l1, targets=h, line=G if closing else None)
    return alg.sigma_il(G, X).at_grid(), X, alg, G


def check_box_sum():
    ok = True
    for hedin in ({}, dict(closed_boson_sums=True, **CLOSED_COUNTS)):
        held, X, _, _ = cycle2_column(closing=False, **hedin)
        met, Xm, _, _ = cycle2_column(**hedin)
        with setting(tangents, 'USE_TRANSFER_SYMMETRY', False):
            every, _, _, _ = cycle2_column(**hedin)
        with setting(dlr, 'line_even', lambda line: False):
            own, _, _, _ = cycle2_column(**hedin)
        errors = [rel(x, held) for x in (met, every, own)]
        ok &= check(max(errors) <= SPLIT_TOL and X.dyn is not None and X.box_sum is None and Xm.dyn is None
                    and Xm.box_sum is not None,
                    f'the vertex box met by the line as it is made{" with the closed sums" if hedin else ""}, with the '
                    f'transfers -m computed, and with their images met on their own, against the box held',
                    ', '.join(f'{e:.1e}' for e in errors))
    return ok


def check_refusals():
    _, X, alg, G = cycle2_column()
    Y = ThreePoint(alg.ctx, False, np.zeros((len(alg.grids.boson_m), 1, alg.ctx.N, alg.ctx.N), dtype=complex))
    ok = check(refused(lambda: tangents.Tangents(alg, tangents.Seed(alg.line0, Y), closing=G), 'target columns'),
               'a closing line without target columns is refused')
    hist = run_cycles(alg, 'sg_il', 'HF', 1)
    engine = tangents.Tangents(alg, tangents.Seed(alg.line0, Y), cols=[0], closing=G)
    ok &= check(refused(lambda: engine(hist.sigmas[1]), 'one source per Coulomb factor'),
                'a closing line with one source in place of the Coulomb factors is refused')
    engine.release()
    ok &= check(refused(lambda: alg.sigma_il(alg.dyson(hist.sigmas[1]), X), 'another line'),
                'a box part met by another line than the self-energy\'s is refused')
    return ok & check(refused(lambda: alg.sigma_gw(G, None, X), 'box'), 'and so is one in SG-Gamma/W\'s self-energy')


def run():
    warnings.simplefilter('ignore')
    ok = True
    with blas_single_threaded(min_threads=1):
        for i, (title, fn) in enumerate((('ranks', check_ranks), ('forked workers', check_workers),
                                         ('small blocks', check_small_blocks),
                                         ('the start\'s vertex on its pairs', check_pair_vertex),
                                         ('the kernel\'s matrix', check_kernel_matrix),
                                         ('the final sums on the diagonal line', check_diagonal_sums),
                                         ('the vertex box met by the line', check_box_sum),
                                         ('the refusals', check_refusals)), 1):
            print(f'{chr(10) if i > 1 else ""}-- {i}. {title}')
            ok &= fn()
    print('\nALL PASSED' if ok else '\nFAILURES DETECTED')
    return ok


def test_hedin_cycles_ranks():
    assert run()


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
