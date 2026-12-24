"""SG-I/L's quasiparticle root from the poles near its level alone (`sg_il_cycle2`): `paired_root`'s search of a long
list (branch 'near') and the list that is never held whole (`SGILCycle2.sigma_near`, a NearPoleSum: the poles within
2 HEDIN_QP_WINDOW = 2 Ha of the level, and the sum of all others as a Chebyshev interpolant).

1. Constructed lists: 240 lists of 90 to 150 poles with residues of both signs, complex conjugate pairs on the axis
   (1e-9 Ha off it) and beside it, pair terms A / ((w - a)(w - b)) down to a = b, poles right at 1 and 2 Ha from the
   level, and strong poles beyond, half of the lists built to have several good roots. The reference takes the real
   eigenvalues of the upfolded matrix [[e, u^T], [v, M]], a simple pole on the diagonal of M and a pair term as its
   block [[a, 1], [0, b]], and shares no code with the search. The root kept, its weight Z, the other roots listed and
   the flags are the rule's (the good root nearest the level, good meaning Z in [QP_WINDOW_Z_MIN, CLOSED_FORMS_Z_MAX],
   else the largest Z in (0, 1], all within 1 Ha), from the whole list and from a NearPoleSum of it. The search over the
   whole axis (compress=False) keeps the same root where there is a good one. A pair term near the root that the whole
   list splits into two poles, since a far pole has a larger residue, is split near the level too, and one that it
   refuses is refused. Where no root lies within 1 Ha of the level, the whole list is searched, and the short one has no
   root.
2. Wide lists: 166 lists without a real pole within 0.7 Ha of the level, and with one to three complex pairs 0.008 to
   0.4 Ha off the axis, beside which the self-energy changes within that distance. Before `_split` the search passed
   over the root in 16 of them, and the scan of the house rule (z_max = 1) over that in ten more. The root and Z of all
   searches against the upfolded matrix.
3. Molecules: sigma_near against sigma_diagonal for every orbital of N2 and CO in STO-3G (D2h and C2v, with complex
   pairs among the empty poles of G^(1) and among the occupied ones), of LiH/STO-3G, and of H2O/6-31G without a point
   group: the number of poles, Sigma_pp on the real axis within 1 Ha of the level and 0.05 Ha above it, the root, Z,
   the other roots and the flags. The whole list keeps every residue here: the ones below 1e-12 of its largest, which
   it drops elsewhere, move the root of H2O's second empty level by 9e-12 Ha, and the short list has them in its sum.
   Again with near-confluent pairs up to 0.02 Ha apart kept whole as pair terms, near the level and far from it. Two
   forked workers give the same bits as one, and chunks of one pole m the same sums.
4. SGILCycle2.quasiparticle takes the short list by itself above CLOSED_FORMS_LIST_MAX poles, and the whole one where
   the house rule, the scan or compress=False need it. paired_root refuses a NearPoleSum there.

Measured on one thread (25 s, 0.66 GB, 2026-12-23):
| check | measured | bar |
|---|---|---|
| 1. 240 lists: root, Z and other roots against the upfolded matrix (173 with a quasiparticle, 32 at Z above one, 40 with several good roots, 4 refused for a pair term at the root) | 1.2e-12, none wrong | 1e-10, none |
| 1. the pair term beside the root, the largest residue far away and not | split in two and refused, in both lists | as said |
| 2. 166 wide lists (115 with a quasiparticle), and ten by the house rule: root and Z against the upfolded matrix | 5.2e-15 | 1e-10 |
| 3. Sigma_pp near the level, relative to max(1 Ha, its size) | below 1.6e-13 | 1e-11 |
| 3. root, Z and the other roots, 34 orbitals | below 1.6e-13 | 1e-10 |
| 3. the same with 98 to 192804 pair terms up to 0.02 Ha apart | below 1.6e-13 | as above |
| 3. two forked workers against one | bitwise | bitwise |

Outside this test 4000 more random lists as in 1. (3754 good roots) gave no wrong root, with differences up to 1.1e-12,
nor did 67327 more wide lists as in 2.

Run: python tests/test_hedin_closed_forms_near.py, or under pytest.
"""
import os
import sys
import time
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
import numpy as np  # noqa: E402
from pyscf import gto, scf  # noqa: E402
from test_hedin_closed_forms_irreps import start_of  # noqa: E402
from test_hedin_closed_forms_levers import with_module  # noqa: E402
from test_hedin_cycles_matsubara import check  # noqa: E402
from src.Base.numerics.constants import CLOSED_FORMS_Z_MAX, HEDIN_QP_WINDOW, QP_WINDOW_Z_MIN  # noqa: E402
from src.Base.numerics.numerics import Numerics  # noqa: E402
from src.Base.utils.parallel.threads import blas_single_threaded  # noqa: E402
from src.SingleReference.HedinCycles.closed_forms import SGILCycle2, Start, realaxis  # noqa: E402
from src.SingleReference.HedinCycles.closed_forms import sg_il_cycle2 as module  # noqa: E402
from src.SingleReference.HedinCycles.matsubara.systems import from_pyscf  # noqa: E402

ROOT_TOL = 1e-10
SUM_TOL = 1e-11
WIDE_GAP = 0.02
# seeds of `wide_list` whose root the search missed without `_split` (the last one also with a split at x alone), and
# those that the scan of the house rule missed, where the real poles' residues are taken positive
MISSED = (100716, 101044, 101248, 200308, 200791, 201165, 300126, 300145, 300203, 400165, 400726, 400979, 500092,
          500288, 500683, 448247)
MISSED_BY_SCAN = (10133, 10153, 10957, 10958, 600199, 600639, 601175, 700805, 700975, 700987)
NONE = np.zeros(0, dtype=complex)


def upfolded_roots(e_p, z, r, pairs, reach=HEDIN_QP_WINDOW):
    """(w, Z): the roots of F(w) = w - e_p - sum_k r_k / (w - z_k) - sum_j A_j / ((w - a_j)(w - b_j)) within reach of
    e_p, ascending, from the real eigenvalues of the upfolded matrix, polished by Newton's method."""
    a, b, A = pairs
    N, m = len(z), len(a)
    M = np.zeros((1 + N + 2 * m,) * 2, dtype=complex)
    M[np.diag_indices(len(M))] = np.concatenate([[e_p], z, a, b])
    M[0, 1:1 + N] = M[1:1 + N, 0] = np.sqrt(np.asarray(r, dtype=complex))
    at_a, at_b = 1 + N + np.arange(m), 1 + N + m + np.arange(m)
    M[at_a, at_b] = 1.0
    M[0, at_a] = M[at_b, 0] = np.sqrt(np.asarray(A, dtype=complex))
    w = np.linalg.eigvals(M)
    w = w.real[(np.abs(w.imag) < 1e-7) & (np.abs(w.real - e_p) < reach + 1e-6)]
    with np.errstate(all='ignore'):
        for _ in range(6):
            d, da, db = 1.0 / (w[:, None] - z), 1.0 / (w[:, None] - a), 1.0 / (w[:, None] - b)
            pair = A * da * db
            F = (w - e_p - (r * d).sum(1) - pair.sum(1)).real
            dF = 1.0 + ((r * d * d).sum(1) + (pair * (da + db)).sum(1)).real
            w = w - F / dF
        ok = (np.abs(F) < 1e-12 * np.maximum(1.0, np.abs(dF))) & (np.abs(w - e_p) < reach)
    w, Z = w[ok], 1.0 / dF[ok]
    order = np.argsort(w)
    w, Z = w[order], Z[order]
    new = np.diff(w, prepend=-np.inf) > 1e-11
    return w[new], Z[new]


def rule(w, Z, e_p):
    """(kept, others, good): the index of the root that paired_root keeps of a long list for z_max = CLOSED_FORMS_Z_MAX,
    those of the roots it lists beside it, nearest the level first, and whether the kept root is a good one."""
    good = [k for k in range(len(w)) if QP_WINDOW_Z_MIN <= Z[k] <= CLOSED_FORMS_Z_MAX]
    valid = [k for k in range(len(w)) if 0.0 < Z[k] <= 1.0]
    distance = lambda k: abs(w[k] - e_p)                                                # noqa: E731
    house = max(valid, key=lambda k: Z[k]) if valid else min(range(len(w)), key=distance)
    kept = min(good, key=distance) if good else house
    return kept, sorted({*good, house} - {kept}, key=distance), bool(good)


def near_sum(z, r, pairs, level):
    """The NearPoleSum of a list about the level."""
    far, reach = module._FarSum(level, HEDIN_QP_WINDOW), 2.0 * HEDIN_QP_WINDOW
    near = np.abs(z.real - level) <= reach
    far.add(z[~near], r[~near])
    a, b, A = pairs
    close = np.minimum(np.abs(a - level), np.abs(b - level)) <= reach
    far.values += module._pair_sums(far.nodes, a[~close], b[~close], A[~close])
    return module.NearPoleSum(np.zeros((1, 1)), z[near], r[near][:, None, None], (a[close], b[close], A[close]), far,
                              len(z))


def random_list(rng, e_p, strong):
    """A list as in check 1: (poles, residues, pair terms). Where strong, a pole of positive residue at the level, which
    alone gives two roots of weight 1/2, and one of negative residue on each side of it, which raise both weights."""
    n = rng.integers(40, 80)
    size = lambda k, top: 10.0 ** rng.uniform(-9, top, k) * rng.choice([-1.0, 1.0], k, p=[0.3, 0.7])     # noqa: E731
    real = np.concatenate([e_p + rng.uniform(-2.5, 2.5, n),
                           e_p + rng.choice([-1.0, 1.0], 40) * rng.uniform(2.0, 9.0, 40),
                           e_p + np.array([-2.0, -1.0, 1.0, 2.0]) * (1.0 + rng.choice([-1e-6, 1e-6], 4))])
    r_real = np.concatenate([size(n, rng.choice([-1.0, -2.0, -3.0])), size(40, 0.0), size(4, -2.0)])
    if strong:
        width = 10.0 ** rng.uniform(-1.5, -0.7)                     # half the distance of the two roots
        apart = np.array([rng.uniform(-0.2, 0.2), -rng.uniform(3, 5), rng.uniform(3, 5)])
        real = np.concatenate([real, e_p + width * apart])
        r_real = np.concatenate([1e-3 * r_real, width ** 2 * np.array([1.0, -rng.uniform(1, 5), -rng.uniform(1, 5)])])
    k = rng.integers(1, 8)
    half = e_p + rng.uniform(-3.0, 3.0, k) + 1j * rng.choice([1e-9, 1e-3, 2e-2, 0.2], k)
    r_half = size(k, -2.0) + 1j * size(k, -3.0)
    m = rng.integers(1, 6)
    a = e_p + rng.uniform(-3.0, 3.0, m) + 0j
    pairs = a, a + rng.choice([0.0, 1e-9, 1e-7], m), size(m, -5.0) + 0j
    return (np.concatenate([real, half, half.conj()]), np.concatenate([r_real, r_half, r_half.conj()]), pairs)


def wide_list(rng):
    """A list about the level 0 (check 2): no real pole within 0.7 Ha of it, and one to three complex pairs 0.008 to 0.4
    Ha off the axis whose residues are about the square of that distance: (poles, residues)."""
    n, c = rng.integers(1, 5), rng.integers(1, 4)
    lo, hi = rng.uniform(0.7, 1.3, 2)
    real = np.concatenate([-lo - rng.uniform(0, 1, n), hi + rng.uniform(0, 1, n)])
    r_real = 10.0 ** rng.uniform(-5, -2, 2 * n) * rng.choice([1, 1, 1, -1], 2 * n)
    off = 10.0 ** rng.uniform(np.log10(0.008), np.log10(0.4), c)
    half = rng.uniform(-0.5, 0.5, c) + 1j * off
    r_half = rng.uniform(0.1, 3.0, c) * off ** 2 * np.exp(2j * np.pi * rng.uniform(size=c))
    return np.concatenate([real, half, half.conj()]), np.concatenate([r_real, r_half, r_half.conj()])


def check_constructed():
    rng, err, wrong, kinds, refused = np.random.default_rng(23), 0.0, 0, [0, 0, 0, 0], 0
    for k in range(240):
        e_p = rng.uniform(-0.5, 0.5)
        z, r, pairs = random_list(rng, e_p, k % 2)
        w, Z = upfolded_roots(e_p, z, r, pairs)
        kept, others, good = rule(w, Z, e_p)
        whole = module.PairedPoleSum(np.zeros((1, 1)), z, r[:, None, None], pairs)
        for sigma, options in ((whole, dict(compress=True)), (near_sum(z, r, pairs, e_p), {})):
            out = {}
            try:
                root = module.paired_root(0, e_p, sigma, out=out, z_max=CLOSED_FORMS_Z_MAX, **options)
            except module.ConfluentPoles:                           # only for a pair term near the root
                a, b, A = pairs
                close = np.minimum(np.abs(a - w[kept]), np.abs(b - w[kept])) < module.CLOSED_FORMS_PAIR_DISTANCE
                refused += 1
                wrong += not close.any()
                continue
            listed = np.array(out['others']).reshape(-1, 2)
            wrong += (out['quasiparticle'], out['z_above_one'], out['branch'], len(listed)) != (
                good, bool(Z[kept] > 1.0), 'near', len(others))
            err = max(err, abs(root.energy - w[kept]), abs(root.weight - Z[kept]))
            if len(listed) == len(others):
                err = max(err, np.abs(listed - np.column_stack([w[others], Z[others]])).max(initial=0.0))
        if good:                                                    # the search over the whole axis keeps it too
            root = module.paired_root(0, e_p, whole, compress=False, z_max=CLOSED_FORMS_Z_MAX)
            err = max(err, abs(root.energy - w[kept]), abs(root.weight - Z[kept]))
        several = sum(QP_WINDOW_Z_MIN <= x <= CLOSED_FORMS_Z_MAX for x in Z) > 1
        kinds = [kinds[0] + good, kinds[1] + (Z[kept] > 1.0), kinds[2] + several, kinds[3] + (len(others) > 1)]
    ok = check(err < ROOT_TOL and wrong == 0 and min(kinds) >= 4 and kinds[0] < 230 and refused % 2 == 0,
               '240 constructed lists, whole and near the level alone: the root kept, Z and the other roots = those of '
               'the upfolded matrix', f'{err:.1e}, {wrong} wrong, {kinds[0]} with a quasiparticle, {kinds[1]} at Z '
               f'above one, {kinds[2]} with several good roots, {kinds[3]} with more than one other listed, '
               f'{refused // 2} refused for a pair term at the root')
    # a root at zero and a pair term 2 mHa from it, split into two poles where the list's largest residue allows it
    z, r = np.array([-0.4, 0.5, 5.0]) + 0j, np.array([2e-3, 1e-3, 0.5]) + 0j
    pairs = np.array([2e-3 + 0j]), np.array([2e-3 + 1e-9 + 0j]), np.array([1e-10 + 0j])
    told = []
    for last in (0.5, 1e-3):                                        # |A / (a - b)| = 0.1 against it
        r[-1] = last
        e_p = float((r / z).sum().real - (pairs[2] / (pairs[0] * pairs[1])).sum().real)
        whole = module.PairedPoleSum(np.zeros((1, 1)), z, r[:, None, None], pairs)
        for sigma, options in ((whole, dict(compress=True)), (near_sum(z, r, pairs, e_p), {})):
            try:
                told.append(module.paired_root(0, e_p, sigma, z_max=CLOSED_FORMS_Z_MAX, **options).energy)
            except module.ConfluentPoles:
                told.append(None)
    ok &= check(None not in told[:2] and max(map(abs, told[:2])) < ROOT_TOL and told[2:] == [None, None],
                'a pair term 2 mHa beside the root: two poles where a far pole has the larger '
                'residue, else refused, near the level as in the whole list', f'{told}')
    # w = 10 / (w - 3) has its roots at -2 and 5, none within 1 Ha of the level
    z, r, notes, found = np.array([3.0 + 0j]), np.array([10.0 + 0j]), ({}, {}), []
    for sigma, options, out in ((module.PairedPoleSum(np.zeros((1, 1)), z, r[:, None, None], (NONE,) * 3),
                                 dict(compress=True), notes[0]), (near_sum(z, r, (NONE,) * 3, 0.0), {}, notes[1])):
        found.append(module.paired_root(0, 0.0, sigma, out=out, z_max=CLOSED_FORMS_Z_MAX, **options).energy)
    return ok & check(abs(found[0] + 2.0) < ROOT_TOL and np.isnan(found[1]) and notes[0]['branch'] != 'near'
                      and (notes[1]['branch'], notes[1]['quasiparticle']) == ('near', False),
                      'no root within 1 Ha of the level: the search over the whole list, and no root near the level',
                      f'{found}')


def check_wide():
    """2. The search beside narrow complex pairs in a wide interval, by the rule and by the house rule (z_max = 1)."""
    err, count, none = 0.0, 0, (NONE,) * 3
    for seed in (*MISSED, *range(150)):
        z, r = wide_list(np.random.default_rng(seed))
        w, Z = upfolded_roots(0.0, z, r, none)
        kept, _, good = rule(w, Z, 0.0) if len(w) else (0, None, False)
        if good:
            count += 1
            whole = module.PairedPoleSum(np.zeros((1, 1)), z, r[:, None, None], none)
            for sigma, options in ((whole, dict(compress=True)), (near_sum(z, r, none, 0.0), {}),
                                   (whole, dict(compress=False))):
                root = module.paired_root(0, 0.0, sigma, z_max=CLOSED_FORMS_Z_MAX, **options)
                err = max(err, abs(root.energy - w[kept]), abs(root.weight - Z[kept]))
    for seed in MISSED_BY_SCAN:
        z, r = wide_list(np.random.default_rng(seed))
        r = np.where(z.imag == 0.0, np.abs(r), r)
        w, Z = upfolded_roots(0.0, z, r, none)
        house = int(np.argmax(np.where((Z > 0.0) & (Z <= 1.0), Z, 0.0)))
        root = module.paired_root(0, 0.0, module.PairedPoleSum(np.zeros((1, 1)), z, r[:, None, None], none))
        err = max(err, abs(root.energy - w[house]), abs(root.weight - Z[house]))
    return check(err < ROOT_TOL and count > 100, f'{len(MISSED) + 150} lists with one to three complex pairs in an '
                 f'interval at least 1.4 Ha wide, and {len(MISSED_BY_SCAN)} by the house rule: the root kept and Z = '
                 'those of the upfolded matrix', f'{err:.1e}, {count} with a quasiparticle')


def cases():
    """{name: SGILCycle2}"""
    out = {name: SGILCycle2(start_of(name)) for name in ('N2/STO-3G', 'CO/STO-3G', 'LiH/STO-3G')}
    mf = scf.RHF(gto.M(atom='O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692', basis='6-31g', verbose=0))
    mf.conv_tol, mf.conv_tol_grad = 1e-13, 1e-10
    system = from_pyscf(mf.run(), 'H2O/6-31G', spin_adapted=True, ncore=1)
    out['H2O/6-31G'] = SGILCycle2(Start.from_system(system, 'HF', Numerics(hedin=dict(factor_cut=1e-4))))
    return out


def same_bits(a, b):
    return (np.array_equal(a.poles, b.poles) and np.array_equal(a.residues, b.residues)
            and np.array_equal(a.far.values, b.far.values) and a.far.largest == b.far.largest
            and all(np.array_equal(x, y) for x, y in zip(a.pairs, b.pairs)))


def compared(c2, p):
    """The differences of one orbital's short list from the whole one: (Sigma_pp, root and Z and other roots), whether
    the counts and flags agree, and the numbers of pair terms (near the level, in all)."""
    whole, short, out, got = c2.sigma_diagonal(p), c2.sigma_near(p), {}, {}
    level = short.far.mid
    x = level + np.linspace(-1.0, 1.0, 81)
    x = x[np.abs(x[:, None] - whole.poles.real).min(axis=1) > 1e-3]
    points = np.concatenate([x, level + np.linspace(-1.0, 1.0, 9) + 0.05j])
    a, b = whole(points)[:, 0, 0], short(points)[:, 0, 0]
    d_sum = (np.abs(a - b) / np.maximum(1.0, np.abs(a))).max()
    saved, realaxis.CLOSED_FORMS_RESIDUE_TOL = realaxis.CLOSED_FORMS_RESIDUE_TOL, 1e-20
    try:
        ref = module.paired_root(p, float(c2.e[p]), whole, out=out, compress=True, z_max=CLOSED_FORMS_Z_MAX)
    finally:
        realaxis.CLOSED_FORMS_RESIDUE_TOL = saved
    root = module.paired_root(p, float(c2.e[p]), short, out=got, z_max=CLOSED_FORMS_Z_MAX)
    told = (short.count == len(whole.poles) == c2.pole_count(p) and len(out['others']) == len(got['others'])
            and all(out[k] == got[k] for k in ('quasiparticle', 'z_above_one', 'branch')))
    d_root = max([abs(root.energy - ref.energy), abs(root.weight - ref.weight)]
                 + [abs(x - y) for s, t in zip(out['others'], got['others']) for x, y in zip(s, t)])
    largest = max(short.far.largest, np.abs(short.residues).max(initial=0.0)) / np.abs(whole.residues).max()
    return d_sum, d_root, told and abs(largest - 1.0) < SUM_TOL, len(short.pairs[0]), len(whole.pairs[0])


def rows_of(c2):
    """`compared` for every orbital, and whether two forked workers give one worker's list bitwise, with one BLAS thread
    in both (a forked worker has one, and products on several threads differ in their last digit)."""
    rows = [compared(c2, p) for p in range(c2.n)]
    with blas_single_threaded(min_threads=1):
        short, c2.workers = c2.sigma_near(c2.nocc - 1), 2
        try:
            return rows, same_bits(short, c2.sigma_near(c2.nocc - 1))
        finally:
            c2.workers = 1


def check_molecules(cycles):
    ok = True
    for gap in (module.CLOSED_FORMS_CONFLUENT_GAP, WIDE_GAP):
        for name, c2 in cycles.items():
            rows, bits = with_module('CLOSED_FORMS_CONFLUENT_GAP', gap, lambda: rows_of(c2))
            d_sum, d_root = (max(row[k] for row in rows) for k in (0, 1))
            near, pairs = (sum(row[k] for row in rows) for k in (3, 4))
            what = '' if gap < WIDE_GAP else f', {pairs} pair terms up to {gap} Ha apart, {near} of them near the level'
            ok &= check(d_sum < SUM_TOL and d_root < ROOT_TOL and all(row[2] for row in rows) and bits
                        and (gap < WIDE_GAP or 0 < near < pairs),
                        f'{name}, {c2.n} orbitals, {c2.n_complex} complex poles of G^(1): the list near the level = '
                        f'the whole one, two workers bitwise one{what}',
                        f'Sigma {d_sum:.1e}, root, Z and others {d_root:.1e}')
    c2 = cycles['CO/STO-3G']
    before, c2.chunk_mb = c2.chunk_mb, 1e-6
    try:
        d_sum, d_root, told, *_ = compared(c2, 0)
    finally:
        c2.chunk_mb = before
    return ok & check(d_sum < SUM_TOL and d_root < ROOT_TOL and told, 'CO/STO-3G in chunks of one pole m: the same '
                      'list', f'{d_sum:.1e}, {d_root:.1e}')


def check_choice(c2):
    """4. Which list quasiparticle takes, and the refusals."""
    p = c2.nocc - 1
    kind = lambda **options: type(c2.quasiparticle(p, **options)[1]).__name__          # noqa: E731
    kinds = with_module('CLOSED_FORMS_LIST_MAX', c2.pole_count(p) - 1, lambda: [
        kind(**x) for x in ({}, dict(near=False), dict(z_max=1.0), dict(scan=True), dict(compress=False))]) + [kind()]
    short, refused = c2.sigma_near(p), 0
    for options in (dict(z_max=1.0), dict(z_max=2.0, scan=True), dict(z_max=2.0, compress=False)):
        try:
            module.paired_root(p, float(c2.e[p]), short, **options)
        except ValueError:
            refused += 1
    return check(kinds == ['NearPoleSum'] + ['PairedPoleSum'] * 5 and refused == 3,
                 'quasiparticle holds the poles near the level alone above CLOSED_FORMS_LIST_MAX, unless the house '
                 'rule, the scan or compress=False ask for the whole list, for which paired_root refuses it',
                 f'{kinds}, {refused} of 3 refused')


def run():
    warnings.simplefilter('ignore')
    t0 = time.time()
    ok = check_constructed()
    ok &= check_wide()
    cycles = cases()
    ok &= check_molecules(cycles)
    ok &= check_choice(cycles['H2O/6-31G'])
    print(f'{time.time() - t0:.1f} s')
    print('ALL PASSED' if ok else 'FAILURES DETECTED')
    return ok


def test_hedin_closed_forms_near():
    assert run()


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
