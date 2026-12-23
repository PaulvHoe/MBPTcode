"""Target rows in the Hedin cycles' Matsubara backend (cost lever for aug-cc-pVTZ, 2026-12-21, fast): SG-I/L's cycle 2
in the target columns alone (run_cycles' targets, tangents.Tangents with cols) and the static vertex BSE in the pairs
that carry weight (Numerics.hedin.weighted_pairs). The IPs need the diagonal elements Sigma^(2)_pp of the target
orbitals p alone, and SG-I/L's Sigma^(2) = -v G X reads the column p of X^Q, whose tangent reads the column p of the
vertex tangent, its coupling being bare: so the run makes every pair-indexed tangent in the target columns alone, and
the vertex tangent from the rows (s, p) of A^-1 K. H2O/STO-3G runs without symmetry (the dense solves, SYMMETRY),
N2/STO-3G in D2h (the pair blocks), at beta = 30 / gap and the counts 100,6,24,6 unless a check says otherwise. Each run
without targets is made once and shared by the checks that compare with it.

1. Target columns: SG-I/L's cycles 1 and 2 on H2O with the targets (HOMO,) and (HOMO - 1, HOMO, LUMO), and on N2 with
   (HOMO,) through the pair blocks (pair_blocks_info counts blocked solves), against the run without targets: Sigma^(1)
   bitwise, Sigma^(2) in the target columns to TARGET_TOL of their largest element, NaN in the other columns, no Dyson
   line G^(2) (lines[2] None) and hist.targets the sorted targets.
2. The engine's paths: the same with tangents.REORDERINGS reduced to 'fixed_point' (the pair operators and the chain
   without the box sums or the partial fractions), with PAIR_BLOCKS off on N2 (the dense rows), and with the closed
   boson sums (step B and S1's tail in target columns), each against the run without targets under the same switch.
   Without 'fixed_point' a run with targets is refused (NotImplementedError): K L's tangent away from the fixed point
   of its vertex's BSE meets the vertex tangent in every pair.
3. The quasiparticle: the HOMO's cycle-2 quasiparticle (quasiparticles.quasiparticle) from the run with targets against
   the run without, its energy to QP_TOL Ha and its weight to QP_TOL, and the refusal of an orbital outside the targets,
   also as cycle -1. The continuation takes QP_POINTS Matsubara points, where noise on Sigma^(2) hardly moves the root.
4. Weighted pairs: weighted_rows and weighted_solve against dense solves where the weights outside the kept pairs are
   exact zeros (to WOODBURY_TOL), weighted_pairs' cut, and SG-I/L's cycles 1 and 2 with weighted_pairs against
   without, to WEIGHTED_TOL, through each branch that takes the weights (weighted_calls): on H2O the dense rows of
   A^-1 K without targets and the dense target rows, on N2 the blocks without and with targets, and on H2O a vertex
   tangent along one direction, whose R N_aux <= N^2 takes the solve with the right-hand sides (weighted_solve). The
   kept pairs' share of N^2 is printed. The Numerics field is left out of the identity at its default.
5. Cycle 1's vertex on the start line: backend.solve_vertex takes the pair weights where the line's pair propagator is
   diagonal, bitwise the product with the line's pair map, and an SG-I/L run keeps no pair map but the diagnostics'
   (Omega = 0).
6. The refusals: targets with SG-Gamma/W, the cycle-based schemes, one or three cycles, orbitals out of range,
   repeated, none, a bool or a float (ValueError), the zero-dimensional backend (TypeError), other_hartree on a run
   with targets, the engine in target columns on a Dyson line (NotImplementedError) and two tangents in different
   columns added (ValueError). One orbital may be given as a Python or numpy integer.
7. The memory model: a run with targets counts less per transfer, fixed and on the box than the whole model, the model
   kept for that run alone (a later run without targets counts the whole one again, as does along_maps without
   targets), the refusal naming its parts, and the copies of cycle 1's static vertex that a run with targets holds
   while cycle 2's engine works, counted over every object the garbage collector tracks: HEDIN_TARGET_VERTEX_COPIES
   of them, and with weighted_pairs none but one pair density on the kept pairs (backend.PairVertex), as the model
   counts in both. The peak that tracemalloc measures over a run on one worker lies between PEAK_BARS of the model, at
   the default tile (where the triangle is most of it) and at a tile of 1e-4 GB with weighted pairs, with every pair and
   with the closed boson sums.
8. Diagnostics: the cycle with targets reports targets, sigma_change over the target columns (the run without targets'
   there, to TARGET_TOL) and hartree_charge (bitwise).
9. The responses: a history with one, two or all orbitals as targets has no density response of cycle 2 (its tangent
   along the map holds the target columns alone, and the response reads every column), so density_response, excitations
   and static_ratio_of refuse it, as does ThreePoint.dyn_at the box part that a BoxSum stands for. Cycle 1's response is
   that of the run without targets, bitwise, and in spin orbitals so is cycle 2's spin response, which is solved anew.

Run: python tests/test_hedin_cycles_targets.py (about 30 s on one BLAS thread), or under pytest.
"""
import collections
import contextlib
import gc
import os
import sys
import tracemalloc
import types
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import numpy as np

from test_hedin_cycles_matsubara import check
from test_hedin_cycles_point_group import backend, mean_field, pair_blocks, refused
from test_hedin_cycles_closed_sums import DEFAULT_IDENTITY
from src.Base.numerics.constants import HEDIN_PAIR_WEIGHT_CUT, HEDIN_TARGET_VERTEX_COPIES
from src.Base.numerics.numerics import Numerics
from src.SingleReference.HedinCycles import run_cycles
from src.SingleReference.HedinCycles.matsubara import tangents
from src.SingleReference.HedinCycles.matsubara.backend import Kernel, ThreePoint
from src.SingleReference.HedinCycles.matsubara.excitations import excitations, static_ratio_of
from src.SingleReference.HedinCycles.matsubara.quasiparticles import quasiparticle
from src.SingleReference.HedinCycles.schemes import _targets, other_hartree, start_level
from src.SingleReference.HedinCycles.zero_d import ZeroDBackend

#: Sigma^(2) in the target columns against the run without targets, relative to the column's largest element of
#: Sigma^(2) - Sigma^(0) (measured 8e-17 to 9e-16 on H2O/STO-3G and N2/6-31G at the masking test's grids, 2026-12-21,
#: and 4.9e-16 with the closed boson sums). The two runs must start from the same bits (system_of): the closed boson sums
#: amplify rounding about 1e4 times on this test's small grid, and factors changed in their last digit move the run
#: without targets itself by 1.3e-12 in that column
TARGET_TOL = 1e-12
#: the Matsubara points of the continuation in the quasiparticle's check. At the default 64 rounding alone decides the
#: HOMO's cycle-2 root on H2O/STO-3G: relative noise of 1e-16 on Sigma^(2) moves its weight by more than 1e-4 in a quarter
#: of 300 draws and its energy by up to 3e-3 Ha (2026-12-23, after a bar of 1e-4 failed on GitHub). At 12 points noise of
#: 1e-13 moves the weight by 5e-12 and the energy not at all
QP_POINTS = 12
#: the quasiparticle energies (Ha) and weights of the two runs at QP_POINTS, which differ by 0 and 2e-14
QP_TOL = 1e-9
#: the Woodbury forms against dense solves where the weights outside the kept pairs are exact zeros
WOODBURY_TOL = 1e-12
#: Sigma^(2) with weighted_pairs against without, relative (measured 1.8e-14 on H2O/STO-3G and 6.1e-14 on N2/6-31G at
#: the masking test's grids): the pairs left out carry weights below HEDIN_PAIR_WEIGHT_CUT of the largest
WEIGHTED_TOL = 1e-10
#: the closed boson sums need a boson grid that holds step B's nodes, 2 m_vertex + beta 2 span / pi and a margin (the
#: masking test's rule): H2O/STO-3G with its O 1s frozen (a span of 2.0 Ha) at m_boson 64
CLOSED_COUNTS = dict(m_boson=64, ncore=1)
#: the measured peak of a run with targets relative to the memory model (measured 0.91 to 1.01, 2026-12-22, and 1.16 to
#: 1.53 before the model counted the tails and the engine dropped a triangle before it built the next)
PEAK_BARS = 0.75, 1.1
#: whether pyscf runs each molecule with symmetry: H2O/STO-3G and H2/STO-3G without (the dense solves), N2/STO-3G in D2h
#: (the blocks)
SYMMETRY = {'H2O-sto': False, 'H2-sto': False, 'N2-sto': True}


@contextlib.contextmanager
def reorderings(names):
    """tangents.REORDERINGS set to `names` inside the block, restored after it."""
    saved = tangents.REORDERINGS
    tangents.REORDERINGS = frozenset(names)
    try:
        yield
    finally:
        tangents.REORDERINGS = saved


def make(label, **hedin):
    """The backend of label at the test's grids (hedin: backend's arguments), with or without symmetry by SYMMETRY."""
    return backend(label, symmetry=SYMMETRY[label], **hedin)


def homo(label):
    return mean_field(label).mol.nelectron // 2 - 1


def method_of(code):
    """The name of the method of tangents.Tangents that `code` belongs to, its own or that of a function defined inside
    it, and the code's own name outside them (co_qualname would say so, but only from Python 3.11 on)."""
    def holds(outer):
        return outer is code or any(holds(c) for c in outer.co_consts if isinstance(c, types.CodeType))
    methods = {k: f for k, f in vars(tangents.Tangents).items() if isinstance(f, types.FunctionType)}
    return next((k for k, f in methods.items() if holds(f.__code__)), code.co_name)


@contextlib.contextmanager
def weighted_calls():
    """Inside the block, tangents.weighted_rows and weighted_solve counted by the engine's method that calls them:
    {(name, method): count}."""
    calls = collections.Counter()
    saved = tangents.weighted_rows, tangents.weighted_solve

    def spy(fn):
        def counted(*args, **kwargs):
            calls[fn.__name__, method_of(sys._getframe(1).f_code)] += 1
            return fn(*args, **kwargs)
        return counted

    tangents.weighted_rows, tangents.weighted_solve = spy(saved[0]), spy(saved[1])
    try:
        yield calls
    finally:
        tangents.weighted_rows, tangents.weighted_solve = saved


def column_error(hist_t, hist, cols):
    """The largest relative difference of Sigma^(2) in each target column, each against its column's largest
    element of Sigma^(2) - Sigma^(0) in the run without targets."""
    s0, s2, t2 = hist.sigmas[0].at_grid(), hist.sigmas[2].at_grid(), hist_t.sigmas[2].at_grid()
    return max(float(np.abs(t2[..., q] - s2[..., q]).max() / np.abs(s2[..., q] - s0[..., q]).max()) for q in cols)


def matches(hist_t, hist, cols):
    """Whether a run with targets cols matches the run without them: (ok, worst relative difference)."""
    N = hist.sigmas[0].static.shape[0]
    rest = [q for q in range(N) if q not in cols]
    t2 = hist_t.sigmas[2].at_grid()
    err = column_error(hist_t, hist, cols)
    ok = (np.array_equal(hist_t.sigmas[1].at_grid(), hist.sigmas[1].at_grid()) and err <= TARGET_TOL
          and (not rest or np.isnan(t2[..., rest]).all()) and not np.isnan(t2[..., list(cols)]).any()
          and hist_t.lines[2] is None and hist.lines[2] is not None and hist_t.targets == tuple(sorted(cols)))
    return ok, err


_FULL = {}


def full_run(label, **hedin):
    """SG-I/L's cycles 1 and 2 without targets (hedin: backend's arguments), made once for each label, arguments,
    tangents.REORDERINGS and PAIR_BLOCKS."""
    key = (label, tuple(sorted(hedin.items())), tuple(sorted(tangents.REORDERINGS)), tangents.PAIR_BLOCKS)
    if key not in _FULL:
        _FULL[key] = run_cycles(make(label, **hedin), 'sg_il', 'HF', 2)
    return _FULL[key]


def pair(label, targets, **hedin):
    """SG-I/L's cycles 1 and 2 without and with the targets, each on its own backend (hedin: backend's arguments)."""
    full = full_run(label, **hedin)
    alg = make(label, **hedin)
    return full, run_cycles(alg, 'sg_il', 'HF', 2, targets=targets), alg


def check_target_columns():
    ok = True
    h = homo('H2O-sto')
    for targets in ((h,), (h + 1, h - 1, h)):
        full, part, _ = pair('H2O-sto', targets)
        good, err = matches(part, full, targets)
        ok &= check(good, f'H2O/STO-3G, targets {targets}: Sigma^(1) bitwise, Sigma^(2) in the target columns to '
                          f'TARGET_TOL, NaN elsewhere, no G^(2)', f'{err:.1e}')
    full, part, alg = pair('N2-sto', (homo('N2-sto'),))
    good, err = matches(part, full, (homo('N2-sto'),))
    ok &= check(good and alg.pair_blocks_info['blocked'] > 0,
                'N2/STO-3G in D2h, target the HOMO through the pair blocks', f'{err:.1e}, {dict(alg.pair_blocks_info)}')
    return ok


def check_paths():
    ok = True
    h = homo('H2O-sto')
    with reorderings({'fixed_point'}):
        full, part, _ = pair('H2O-sto', (h,))
    good, err = matches(part, full, (h,))
    ok &= check(good, "REORDERINGS 'fixed_point' alone: the pair operators and the chain without box sums or fractions",
                f'{err:.1e}')
    with reorderings(set()):
        alg = make('H2O-sto')
        try:
            run_cycles(alg, 'sg_il', 'HF', 2, targets=(h,))
            away = False
        except NotImplementedError as exc:
            away = 'fixed point' in str(exc)
    ok &= check(away, "without 'fixed_point' a run with targets is refused (K L's tangent away from its fixed point)")
    with pair_blocks(False):
        full, part, alg = pair('N2-sto', (homo('N2-sto'),))
    good, err = matches(part, full, (homo('N2-sto'),))
    ok &= check(good and alg.pair_blocks_info['blocked'] == 0, 'PAIR_BLOCKS off on N2: the dense rows', f'{err:.1e}')
    full, part, alg = pair('H2O-sto', (h - 1,), closed_boson_sums=True, **CLOSED_COUNTS)   # HOMO without the 1s
    good, err = matches(part, full, (h - 1,))
    paths = dict(alg.closed_sums_info['paths'])
    ok &= check(good and any('step B' in k for k in paths), 'the closed boson sums: step B and S1\'s tail in target '
                'columns', f'{err:.1e}, {paths}')
    return ok


def check_quasiparticle():
    h = homo('H2O-sto')
    full, part, alg = pair('H2O-sto', (h,), qp_pade_points=QP_POINTS)
    a, b = quasiparticle(alg, full, 2, h), quasiparticle(alg, part, 2, h)
    ok = check(b.quasiparticle and abs(a.energy - b.energy) <= QP_TOL and abs(a.weight - b.weight) <= QP_TOL,
               "the HOMO's cycle-2 quasiparticle from the run with targets",
               f'{abs(a.energy - b.energy):.1e} Ha, Z = {b.weight:.4f} {abs(a.weight - b.weight):.1e} apart')
    return ok & check(refused(lambda: quasiparticle(alg, part, 2, h + 1), 'target columns')
                      and refused(lambda: quasiparticle(alg, part, -1, h + 1), 'target columns'),
                      'an orbital outside the targets is refused, also as cycle -1')


def check_weighted():
    rng = np.random.default_rng(7)
    n = 30
    K = rng.normal(size=(n, n)) * 0.1
    f = rng.normal(size=n) + 1j * rng.normal(size=n)
    f[rng.permutation(n)[:12]] = 0.0                    # the pairs without weight: exact zeros
    P = tangents.weighted_pairs(f)
    dense = np.linalg.solve(np.eye(n) - K * f[None, :], K)
    rows = np.array([3, 7, 11])
    rhs = rng.normal(size=(n, 4)) + 0j
    e1 = np.abs(tangents.weighted_rows(K, f, rows, P) - dense[rows]).max()
    e2 = np.abs(tangents.weighted_rows(K, f, slice(None), P) - dense).max()
    e3 = np.abs(tangents.weighted_solve(K, f, rhs, P) - np.linalg.solve(np.eye(n) - K * f[None, :], rhs)).max()
    g = np.abs(f).max() * np.array([1.0, 2 * HEDIN_PAIR_WEIGHT_CUT, 0.5 * HEDIN_PAIR_WEIGHT_CUT, 0.0])
    ok = check(len(P) == n - 12 and max(e1, e2, e3) <= WOODBURY_TOL
               and list(tangents.weighted_pairs(g)) == [0, 1] and len(tangents.weighted_pairs(np.zeros(4))) == 0,
               'weighted_rows and weighted_solve against dense solves, weighted_pairs\' cut',
               f'{max(e1, e2, e3):.1e}')
    for label in ('H2O-sto', 'N2-sto'):
        h = homo(label)
        full = full_run(label)
        s0, s2 = full.sigmas[0].at_grid(), full.sigmas[2].at_grid()
        with weighted_calls() as calls:
            alg = make(label, weighted_pairs=True)
            weighted = run_cycles(alg, 'sg_il', 'HF', 2)
        e_full = float(np.abs(weighted.sigmas[2].at_grid() - s2).max() / np.abs(s2 - s0).max())
        e_one = float(np.abs(weighted.sigmas[1].at_grid() - full.sigmas[1].at_grid()).max()
                      / np.abs(full.sigmas[1].at_grid() - s0).max())
        where = '_solve_vertex' if not SYMMETRY[label] else '_solve_vertex_blocks'
        with weighted_calls() as calls_t:
            alg_t = make(label, weighted_pairs=True)
            both = run_cycles(alg_t, 'sg_il', 'HF', 2, targets=(h,))
        e_both = column_error(both, full, (h,))
        N = alg.ctx.N
        kept = max(len(tangents.weighted_pairs(alg.line0.model_pair_weights(int(m)))) for m in alg.grids.boson_m)
        blocked = (alg.pair_blocks_info['blocked'] > 0, alg_t.pair_blocks_info['blocked'] > 0)
        ok &= check(max(e_full, e_one, e_both) <= WEIGHTED_TOL and calls['weighted_rows', where]
                    and calls_t['weighted_rows', '_solve_vertex_targets'] and blocked == (SYMMETRY[label],) * 2,
                    f'{label} with weighted_pairs against without, with and without targets, '
                    f'{"through the blocks" if SYMMETRY[label] else "the dense rows"}',
                    f'{e_one:.1e} (Sigma^(1)), {e_full:.1e}, {e_both:.1e}, kept pairs {kept} of {N * N}, '
                    f'{sorted(set(calls) | set(calls_t))}')
    # the solve with the right-hand sides (R N_aux <= N^2): the TDHF vertex's tangent along one direction on H2O
    rng = np.random.default_rng(3)
    tvs = []
    for flag in (False, True):
        alg = make('H2O-sto', weighted_pairs=flag)
        S0 = start_level(alg, 'HF')
        vertex = alg.solve_vertex(alg.line0, alg.kernel(lambda g: alg.sigma_h(g) + S0(g), alg.line0))
        N, nb = alg.ctx.N, len(alg.grids.boson_m)
        if not tvs:
            Y = rng.standard_normal((nb, 1, N, N)) + 1j * rng.standard_normal((nb, 1, N, N))
        engine = tangents.Tangents(alg, tangents.Seed(alg.line0, ThreePoint(alg.ctx, False, Y)))
        with weighted_calls() as calls:
            t = engine(vertex)
            tvs.append(np.stack([t.at(k).copy() for k in range(len(alg.grids.vertex_m))]))
        engine.release()
    e_tv = float(np.abs(tvs[1] - tvs[0]).max() / np.abs(tvs[0]).max())
    ok &= check(e_tv <= WEIGHTED_TOL and calls['weighted_solve', '_solve_vertex'] and alg.ctx.naux <= N * N,
                'H2O/STO-3G, a vertex tangent along one direction: the weighted solve with the right-hand sides',
                f'{e_tv:.1e}, {sorted(calls)}')
    default = Numerics()
    return ok & check(default.hedin.weighted_pairs is False and default.identity() == DEFAULT_IDENTITY
                      == Numerics(hedin=dict(weighted_pairs=False)).identity()
                      != Numerics(hedin=dict(weighted_pairs=True)).identity()
                      and refused(lambda: Numerics(hedin=dict(weighted_pairs=1)), 'True or False'),
                      'the field is left out of the identity at its default, and only a bool is taken')


def check_cycle1_vertex():
    alg = make('H2O-sto')
    S0 = start_level(alg, 'HF')
    K = Kernel(alg, S0, alg.line0)
    vertex = alg.solve_vertex(alg.line0, K)
    N, naux = alg.ctx.N, alg.ctx.naux
    Kmat = K.static_matrix()
    Bvec = alg.ctx.B.reshape(naux, N * N).T
    same = True
    for i, m in enumerate(alg.grids.boson_m):
        KX = Kmat @ alg.line0.pair_map(m).reshape(N * N, N * N)
        c = np.linalg.solve(np.eye(N * N) - KX, KX @ Bvec)
        same &= np.array_equal(vertex.static[i], c.T.reshape(naux, N, N))
    ok = check(same, "cycle 1's vertex from the pair weights, bitwise the product with the line's pair map")
    alg = make('H2O-sto')
    run_cycles(alg, 'sg_il', 'HF', 2)
    return ok & check(set(alg.line0._pair_maps) <= {0}, 'an SG-I/L run keeps no pair map but the diagnostics\'',
                      f'{sorted(alg.line0._pair_maps)}')


def check_refusals():
    alg = make('H2O-sto')
    h = homo('H2O-sto')
    ok = True
    for scheme, cycles in (('sg_gw', 2), ('cb_il', 2), ('cb_gw', 2), ('sg_il', 1), ('sg_il', 3)):
        ok &= check(refused(lambda: run_cycles(alg, scheme, 'HF', cycles, targets=(h,)), 'targets restrict'),
                    f'{scheme} with {cycles} cycles and targets is refused')
    N = alg.ctx.N
    for bad in ((N,), (-1,), (h, h), (), (True,), (1.0,)):
        ok &= check(refused(lambda: run_cycles(alg, 'sg_il', 'HF', 2, targets=bad), 'distinct start orbitals'),
                    f'targets {bad!r} are refused')
    try:
        run_cycles(ZeroDBackend(1.0, 1.0, 2, 1), 'sg_il', 'HF', 2, targets=(0,))
        zero_d = False
    except TypeError as exc:
        zero_d = 'targets' in str(exc)
    ok &= check(zero_d, 'the zero-dimensional backend refuses targets (TypeError)')
    ok &= check(_targets(alg, 'sg_il', 2, np.int64(h)) == _targets(alg, 'sg_il', 2, h) == (h,)
                == _targets(alg, 'sg_il', 2, np.array([h])), 'one orbital as a Python or numpy integer')
    part = run_cycles(alg, 'sg_il', 'HF', 2, targets=(h,))
    ok &= check(refused(lambda: other_hartree(alg, part), 'target columns'), 'other_hartree refuses a run with targets')
    engine = tangents.Tangents(alg, tangents.Seed(alg.line0, ThreePoint(alg.ctx, False, np.zeros(
        (len(alg.grids.boson_m), alg.ctx.naux, N, N), dtype=complex))), cols=[h])
    try:
        engine(part.lines[1])
        dyson = False
    except NotImplementedError as exc:
        dyson = 'target columns' in str(exc)
    ok &= check(dyson, 'the engine in target columns refuses a Dyson line (NotImplementedError)')
    a = ThreePoint(alg.ctx, False, np.zeros((1, alg.ctx.naux, N, 1)), cols=[h])
    b = ThreePoint(alg.ctx, False, np.zeros((1, alg.ctx.naux, N, N)))
    return ok & check(refused(lambda: tangents._add(a, b), 'different columns'),
                      'two tangents in different columns cannot be added')


def vertex_copies(alg, targets):
    """A run with targets on alg, and the distinct arrays of the shape of cycle 1's static vertex, (2 m_boson + 1,
    N_aux, N, N), and of its pair density on the pairs that carry weight, (m_boson + 1, |P|, N_aux), that the run holds
    as cycle 2's engine is built: every such array that an object the garbage collector tracks refers to after a
    collection, less those alive before the run (the other checks' cached runs). Up to Python 3.10 an object refers to its
    attributes through a dict, which the collector does not track while it holds arrays and numbers alone (the pair
    density's object, PairVertex), so such a dict is looked into. Returns the run, the two counts and the two sizes in
    MB."""
    g, N, naux = alg.grids, alg.ctx.N, alg.ctx.naux
    shapes = (2 * g.m_boson + 1, naux, N, N), (g.m_boson + 1, alg._weighted_pair_count(), naux)

    def alive(skip=()):
        gc.collect()
        out = []
        for obj in gc.get_objects():
            for ref in gc.get_referents(obj):
                for a in ref.values() if isinstance(ref, dict) and not gc.is_tracked(ref) else (ref,):
                    if (isinstance(a, np.ndarray) and a.shape in shapes
                            and not any(np.shares_memory(a, b) for b in [*skip, *out])):
                        out.append(a)
        return out

    before, found, init = alive(), [], tangents.Tangents.__init__

    def counting(self, backend, seed, cols=None, closing=None):
        init(self, backend, seed, cols, closing)
        if cols is not None and not found:
            found.append(alive(before))

    tangents.Tangents.__init__ = counting
    try:
        hist = run_cycles(alg, 'sg_il', 'HF', 2, targets=targets)
    finally:
        tangents.Tangents.__init__ = init
    held = [a.shape for a in found[0]] if found else []
    return hist, [held.count(shape) for shape in shapes], [16 * np.prod(shape) / 1e6 for shape in shapes]


def measured_peak(targets, tile, **hedin):
    """(the peak in MB that tracemalloc sees over SG-I/L's cycles 1 and 2 with targets on H2O, the model's MB), at a tile
    of the engine's (GB, None for the default)."""
    saved = tangents.HEDIN_TILE_GB
    tangents.HEDIN_TILE_GB = saved if tile is None else tile
    try:
        alg = make('H2O-sto', **hedin)
        gc.collect()
        tracemalloc.start()
        run_cycles(alg, 'sg_il', 'HF', 2, targets=targets)
        peak = tracemalloc.get_traced_memory()[1] / 1e6
        return peak, sum(alg._target_memory_parts(len(targets))[:3])
    finally:
        tracemalloc.stop()
        tangents.HEDIN_TILE_GB = saved


def check_peak():
    h, ok = homo('H2O-sto'), True
    closed = dict(weighted_pairs=True, closed_boson_sums=True, **CLOSED_COUNTS)
    for text, targets, tile, hedin in (('the default tile', (h,), None, dict(weighted_pairs=True)),
                                       ('a small tile', (h,), 1e-4, dict(weighted_pairs=True)),
                                       ('a small tile and every pair', (h,), 1e-4, {}),
                                       ('a small tile and the closed sums', (h - 2, h - 1), 1e-4, closed)):
        peak, model = measured_peak(targets, tile, **hedin)
        ok &= check(PEAK_BARS[0] <= peak / model <= PEAK_BARS[1], f'the measured peak against the model at {text}',
                    f'{peak:.2f} of {model:.2f} MB, {peak / model:.2f}')
    return ok


def check_memory_model():
    alg = make('H2O-sto')
    h = homo('H2O-sto')
    whole = alg._memory_parts(2)
    target = alg._target_memory_parts(1)
    ok = check(all(t < w for t, w in zip(target[:3], whole[:3])), 'per transfer, fixed and box below the whole model',
               f'{[round(t, 2) for t in target[:3]]} MB against {[round(w, 2) for w in whole[:3]]} MB')
    alg.check_memory(2, 'sg_il', targets=(h,))
    kept = alg._model_targets == 1 and alg._memory_mb()[0] == target[0]
    alg.check_memory(2, 'sg_il')
    ok &= check(kept and alg._model_targets is None and alg._memory_mb()[0] == whole[0],
                'the model with targets is kept for that run alone')
    for weighted, expected in ((False, [HEDIN_TARGET_VERTEX_COPIES, 0]), (True, [0, 1])):
        alg = make('H2O-sto', weighted_pairs=weighted)
        hist, copies, sizes = vertex_copies(alg, (h,))
        followed = alg._model_targets == 1
        alg.along_maps([], hist.l1)                   # no X: the engine is built and released, nothing computed
        ok &= check(copies == expected and alg._target_memory_parts(1)[1] >= np.dot(copies, sizes)
                    and followed and alg._model_targets is None,
                    f"the copies of cycle 1's vertex with targets{' and weighted_pairs' if weighted else ''}, "
                    f"as the model counts them, and along_maps without targets counts the whole model again",
                    f'{copies[0]} of {sizes[0]:.2f} MB in every pair, {copies[1]} of {sizes[1]:.2f} MB on the kept')
    alg = make('H2O-sto')
    alg._target_memory_parts = lambda nt: (3000.0, 2000.0, 100.0, 4000.0)
    try:
        alg.check_memory(2, 'sg_il', targets=(h,))
        message = ''
    except ValueError as exc:
        message = str(exc)
    ok &= check(all(w in message for w in ('target columns', 'one transfer', 'fixed', 'vertex-box', 'weighted_pairs')),
                'the refusal names its parts and weighted_pairs')
    return ok & check_peak()


def check_diagnostics():
    h = homo('H2O-sto')
    full, part, alg = pair('H2O-sto', (h,))
    d, f = part.diagnostics[2], full.diagnostics[2]
    expected = float(np.abs((full.sigmas[2].at_grid() - full.sigmas[1].at_grid())[..., [h]]).max())
    return check(set(d) == {'targets', 'sigma_change', 'hartree_charge'} and d['targets'] == [h]
                 and abs(d['sigma_change'] - expected) <= TARGET_TOL * expected
                 and d['hartree_charge'] == f['hartree_charge'],
                 'the cycle with targets reports targets, sigma_change over them and hartree_charge', f'{d}')


def check_responses():
    ok, h = True, homo('H2O-sto')
    full = full_run('H2O-sto')
    for targets in ((h,), (h - 1, h), tuple(range(make('H2O-sto').ctx.N))):
        alg = make('H2O-sto', weighted_pairs=len(targets) == 2)
        part = run_cycles(alg, 'sg_il', 'HF', 2, targets=targets)
        readings = (lambda: alg.density_response(part, 2), lambda: excitations(alg, part, 2),
                    lambda: static_ratio_of(alg, part, 2))
        ok &= check(all(refused(call, 'in the target columns') for call in readings),
                    'the density response, the excitations and the static ratio of cycle 2 are refused with targets '
                    f'{targets}')
        if len(targets) == 2:
            continue                                                  # its cycle 1 solves on the pairs that carry weight
        ok &= check(np.array_equal(alg.density_response(part, 1).data, make('H2O-sto').density_response(full, 1).data),
                    "cycle 1's response is that of the run without targets, bitwise")
    X = ThreePoint(alg.ctx, False, None, None, cols=[h])
    X.box_sum = object()
    ok &= check(refused(lambda: X.dyn_at(0), 'BoxSum'), 'the box part that a BoxSum stands for is not read')
    algs = [make('H2-sto', spin_adapted=False) for _ in range(2)]
    whole, part = (run_cycles(a, 'sg_il', 'HF', 2, targets=c) for a, c in zip(algs, (None, (1,))))
    return ok & check(all(np.array_equal(algs[0].spin_response(whole, n).data, algs[1].spin_response(part, n).data)
                          for n in (1, 2)),
                      'the spin responses of both cycles are those of the run without targets, bitwise')


def run():
    warnings.simplefilter('ignore')
    print('-- 1. target columns')
    ok = check_target_columns()
    print('\n-- 2. the engine\'s paths')
    ok &= check_paths()
    print('\n-- 3. the quasiparticle')
    ok &= check_quasiparticle()
    print('\n-- 4. weighted pairs')
    ok &= check_weighted()
    print('\n-- 5. cycle 1\'s vertex on the start line')
    ok &= check_cycle1_vertex()
    print('\n-- 6. the refusals')
    ok &= check_refusals()
    print('\n-- 7. the memory model')
    ok &= check_memory_model()
    print('\n-- 8. diagnostics')
    ok &= check_diagnostics()
    print('\n-- 9. the responses')
    ok &= check_responses()
    print('\nALL PASSED' if ok else '\nFAILURES DETECTED')
    return ok


def test_hedin_cycles_targets():
    assert run()


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
