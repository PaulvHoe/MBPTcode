"""Sums over the poles of G^(1) without its eigenvectors, in the closed forms of the Hedin cycles: the resolvent of
cycle 1's upfolded matrix H1 (`closed_forms.resolvent`), SG-I/L's chi^(2) from the occupied poles alone
(`SGILCycle2.chi_at`) and SG-Gamma/W's diagonal elements by route C (`sg_gw_cycle2.SGGWContour`: `_grid_at`, `_window`).
Symbols as in sg_il_cycle2's docstring: E_m the poles of G^(1), the eigenvalues of H1, R and L its right and left
eigenvectors, D_k the satellites, i nu the nodes of route C's imaginary grid. test_hedin_closed_forms_irreps compares
chi^(2) and the closures with the dense paths at ordinary frequencies. This test takes the ones where digits are lost.

1. The resolvent on MATRICES random matrices H1 with complex pairs of eigenvalues, also transposed, against the sum over
   the eigenpairs, whose terms at the poles left out are simply not added: at a pole left out (real or complex) and
   1e-12 to 1e-3 beside it, with every pole within NEAR of the frequency left out. With no pole left out against a dense
   linear solve: on a satellite and 1e-12 to 1e-3 beside it, and at ordinary points. In a fifth of the matrices one
   orbital has no couplings, so that its level is a pole exactly and the linear system on it singular.
2. chi^(2)(w) against the bubble form with the whole sandwich L^T H R (H4, LiH and H2O in STO-3G, and CO/STO-3G in its
   point group, whose occupied poles have complex pairs): at w = 0, 1e-7 i and 1e-4 i, on differences E_m - E_n of two
   occupied poles, and where a resolvent's frequency E_m - w or E_n + w is a satellite, each of these also 1e-10 and
   1e-6 beside and 1e-7 above the axis, away from the true poles of chi^(2).
3. The gap CLOSED_FORMS_OCCUPIED_GAP is what gives check 2 its digits: without it chi^(2)(1e-4 i) is wrong.
4. The imaginary grid's part of route C's element at single points (`_grid_at`) against the sum over all poles with the
   dense vertex at +i nu and -i nu, each built on its own (N2 and CO/STO-3G).
5. The same part from one pass around a level (`_window`, a GridPart) against `_grid_at`, on the default grid with nodes
   down to 1e-4 Ha: across the window and on its ends, on the axis, 1e-7 above it and at the farthest point off it, at
   1e-9 and 1e-5 Ha from satellites and from poles E_m of G^(1), for the lowest level, the HOMO and the LUMO (LiH, H2O
   and CO). The window about a satellite itself. The poles of this part are the E_m -+ i nu, and within BESIDE_POLE of
   one, beside a real E_m or a complex one whose imaginary part is close to a node, the rounding error of E_m counts
   divided by the distance. Two forked workers give the same bits as one, and chunks of one end the same
   numbers.
6. The passes over the nodes: a root search takes one, a point elsewhere in the window none, a point beyond it and one
   far off the axis one each.

Measured on one thread (13 s, 0.33 GB, 2026-12-23):
| check | measured | bar |
|---|---|---|
| 1. poles left out, satellites (relative) | 4e-11, 9e-11 | 1e-9 |
| 2. chi^(2) at 172 frequencies (relative) | 6e-11 | 1e-9 |
| 3. chi^(2)(1e-4 i) of H2O with the gap and without | 2e-13, 4.3e-5 | below 1e-9, above 1e-6 |
| 4. the grid's part at points on and off the axis (relative) | 1e-13 | 1e-9 |
| 5. one pass against a pass a point, 888 points (Ha, relative above 1 Ha), and beside a pole E_m -+ i nu | 7e-13, 8e-10 | 1e-10, 1e-8 |
| 5. two forked workers against one, chunks of one end | bitwise, 4e-16 | bitwise, 1e-9 |
| 6. the passes | as said | as said |

Run: python tests/test_hedin_closed_forms_resolvent.py, or under pytest.
"""
import os
import sys
import time
import warnings
from functools import partial
from unittest import mock

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
import numpy as np  # noqa: E402
from test_hedin_closed_forms_cycle2 import H2O, H4, rhf, start_from_mf  # noqa: E402
from test_hedin_closed_forms_irreps import GRID, dense_rows, start_of  # noqa: E402
from test_hedin_closed_forms_levers import chi_whole, rel, with_module  # noqa: E402
from test_hedin_cycles_matsubara import check  # noqa: E402
from src.Base.numerics.constants import CLOSED_FORMS_CD_WINDOW  # noqa: E402
from src.Base.utils.parallel.processes import fork_available  # noqa: E402
from src.Base.utils.parallel.threads import blas_single_threaded  # noqa: E402
from src.SingleReference.HedinCycles.closed_forms import SGILCycle2  # noqa: E402
from src.SingleReference.HedinCycles.closed_forms.resolvent import Resolvent  # noqa: E402
from src.SingleReference.HedinCycles.closed_forms.sg_gw_cycle2 import SGGWContour  # noqa: E402

SUM_TOL = 1e-9
WINDOW_TOL = 1e-10
BESIDE_POLE = 3e-4                          # Ha
POLE_TOL = 1e-8                             # there: the error of the pole's energy over the distance
MATRICES = 40
NEAR = 0.05
BESIDE = (0.0, 1e-12, 1e-9, 1e-6j, 1e-5, 1e-3j)


def upfolded(rng, n=4, sats=36):
    """The blocks (e, B, A, D) of a random H1 = [[e, B], [A, D]]. A third of the satellites couple with products B_ik
    A_ki below zero, which gives complex pairs of eigenvalues."""
    B = 0.15 * rng.normal(size=(n, sats))
    A = (B * np.where(rng.random(sats) < 1 / 3, -1.0, 1.0) + 0.02 * rng.normal(size=B.shape)).T
    return np.sort(rng.uniform(-1, 1, n)), B, A, np.sort(rng.uniform(-2, 2, sats))


def columns(E, V, ms):
    """The columns ms of the eigenvectors V, real where their eigenvalues are."""
    return V[:, ms] if E[ms].imag.any() else V[:, ms].real


@mock.patch.object(Resolvent, 'PART', 4)
def check_resolvent():
    """1. The resolvent against the sum over eigenpairs and a dense solve, its matrices built in two or more parts."""
    rng, errs, seen = np.random.default_rng(23), {'poles left out': [], 'satellites': []}, [0, 0]
    for trial in range(MATRICES):
        e, B, A, D = upfolded(rng)
        if trial % 5 == 0:                                                      # an orbital without couplings, whose
            B[0], A[:, 0] = 0.0, 0.0                                            # level is a pole exactly
        if trial % 2:                                                           # H1^T
            B, A = A.T, B.T
        n, H1 = len(e), np.block([[np.diag(e), B], [A, np.diag(D)]])
        E, R = np.linalg.eig(H1)
        L = np.linalg.inv(R).T
        U = rng.normal(size=(2, len(H1), 1)) + (1j * rng.normal(size=(2, len(H1), 1)) if trial % 3 else 0)
        for k in np.append(rng.choice(len(E), 6, replace=False), np.abs(E - e[0]).argmin()):
            z = (e[0] if trial % 5 == 0 and abs(E[k] - e[0]) < 1e-14 else E[k]) + np.array(BESIDE)
            if trial % 4 == 0:
                z = z.real                                                      # a complex pair left out on the axis
            near = [np.flatnonzero(np.abs(x - E) < max(NEAR, 1.01 * abs(E[k].imag))) for x in z]
            seen[0] += int(E[k].imag != 0)
            line = Resolvent(e, B, A, D, z, near, E, *(partial(columns, E, V) for V in (R, L)))
            got = line(np.repeat(U, len(z), axis=2))
            for a, x in enumerate(z):
                far = np.delete(np.arange(len(E)), near[a])
                whole = (R[:n, far] / (x - E[far]) @ (L[:, far].T @ U[:, :, 0].T)).T
                errs['poles left out'].append(rel(got[:, :, a], whole))
        for k in rng.choice(len(D), 3, replace=False):
            z = np.concatenate([D[k] + np.array(BESIDE), [0.3 + 0.2j, 4.0]])
            got = Resolvent(e, B, A, D, z)(np.repeat(U, len(z), axis=2))
            for a, x in enumerate(z):
                if np.abs(x - E).min() < 1e-2:
                    continue                                                    # the result itself is large there
                seen[1] += 1
                whole = np.linalg.solve(x * np.eye(len(H1)) - H1, U[:, :, 0].T)[:n].T
                errs['satellites'].append(rel(got[:, :, a], whole))
    return check(max(max(x) for x in errs.values()) < SUM_TOL and min(seen) > 10,
                 f'the resolvent of {MATRICES} random upfolded matrices, on poles left out and on satellites and '
                 'beside them = the sum over the other eigenpairs and a dense solve',
                 ', '.join(f'{k} {max(x):.1e}' for k, x in errs.items()) + f', {seen[0]} complex poles')


def cases():
    cs = {f'{name}/STO-3G': SGILCycle2(start_from_mf(rhf(*mol), name))
          for name, mol in (('H4', H4), ('LiH', ('Li 0 0 0; H 0 0 3.0', 'sto-3g')), ('H2O', H2O))}
    return cs | {'CO/STO-3G': SGILCycle2(start_of('CO/STO-3G'))}


def hard_frequencies(c2, rng, count=5, tries=200):
    """w where chi_at takes special care (check 2), away from the poles of the vertex and of the bubble."""
    E, occ, Om = c2.E, c2.f > 0, c2.Om
    two, bubble = (Om[:, None] + Om).ravel(), (E[~occ][:, None] - E[occ]).ravel()
    poles = np.concatenate([Om, -Om, two, -two, bubble, -bubble])
    pairs = (E[occ][:, None] - E[occ]).ravel()
    sats = np.concatenate([(E[occ][:, None] - c2.D).ravel(), (c2.D[:, None] - E[occ]).ravel()])
    out = [0.0, 1e-7j, 1e-4j]
    for w in (pairs[(np.abs(pairs) > 1e-6) & (np.abs(pairs) < 1.5)], sats[np.abs(sats) < 1.5]):
        w = rng.permutation(w)[:tries]
        for x in w[np.abs(w[:, None] - poles).min(axis=1) > 0.02][:count]:
            out += [x, x + 1e-10, x + 1e-6, x + 1e-7j]
    return out


def check_chi(cs):
    """2. chi^(2) at its hard frequencies."""
    rng, errs, count = np.random.default_rng(7), {}, 0
    for name, c2 in cs.items():
        ws = hard_frequencies(c2, rng)
        errs[name] = max(rel(c2.chi_at(w), chi_whole(c2, w)) for w in ws)
        count += len(ws)
    return check(max(errs.values()) < SUM_TOL and count > 100,
                 f'chi^(2) from the occupied poles alone = the bubble form at {count} frequencies, on 0, on '
                 'differences of occupied poles, on satellites and beside them',
                 ', '.join(f'{k} {x:.1e}' for k, x in errs.items()))


def check_gap(c2, name):
    """3. The same without the gap."""
    whole = chi_whole(c2, 1e-4j)
    cured = rel(c2.chi_at(1e-4j), whole)
    bare = rel(with_module('CLOSED_FORMS_OCCUPIED_GAP', 0.0, lambda: c2.chi_at(1e-4j)), whole)
    return check(cured < SUM_TOL and bare > 1e3 * SUM_TOL,
                 f'{name}: chi^(2)(1e-4 i) needs the pairs of occupied poles near w left out of its two sums',
                 f'{cured:.1e} with the gap, {bare:.1e} without')


def levels(c2):
    return 0, c2.nocc - 1, c2.nocc


def check_points():
    """4. The grid's part at single points against the dense vertex and all poles."""
    errs = []
    for name in ('N2/STO-3G', 'CO/STO-3G'):
        c2 = SGILCycle2(start_of(name))
        gw = SGGWContour.from_cycle(c2, grid=GRID)
        for p in levels(c2):
            z = c2.e[p] + np.array([0.0, 0.03 + 1e-7j, -0.4 + 0.1j, 0.3 - 0.6j])
            whole = np.zeros(len(z), dtype=complex)
            for nu, wt, M in zip(gw.nu, gw.wt, gw.M_nodes):
                for w, M_w in ((1j * nu, M), (-1j * nu, M.conj())):
                    P = dense_rows(c2, M_w, w, p)
                    whole -= wt / (2 * np.pi) * np.array([np.sum(P @ c2.J(x)[:, p] / (x + w - c2.E)) for x in z])
            errs.append(rel(gw._grid_at(p, z), whole))
    return check(max(errs) < SUM_TOL, 'the imaginary grid\'s part of route C at points on and off the axis = the sum '
                 'over all poles with the dense vertex at +i nu and -i nu (N2/STO-3G, CO/STO-3G)', f'{max(errs):.1e}')


def window_points(gw, p, part):
    """The points of check 5 for the window `part` of the orbital p, those within BESIDE_POLE of a pole E_m - i nu or
    E_m + i nu of the grid's part, and the number of satellites met."""
    il, half = gw.il, part.half
    D, E = gw._columns(p)[2], il.E.real[il.bright]
    D, E = (x[np.abs(x - part.mid) < 0.9 * half] for x in (D, E))
    across = part.mid + half * np.array([-1, -0.63, -0.2, 0.0, 0.41, 0.8, 1])
    near = np.concatenate([(x[:3, None] + np.array([1e-9, 1e-5, -1e-5])).ravel() for x in (D, E)])
    z = np.concatenate([across, across + 1e-7j, across + 0.01j * half, near, near + 1e-7j])
    away = np.abs(z[:, None, None] - il.E[il.bright][:, None] - 1j * np.concatenate([gw.nu, -gw.nu])).min(axis=(1, 2))
    return z, away < BESIDE_POLE, len(D)


def check_window(routes):
    """5. One pass around a level against a pass at each point."""
    errs, met, count = {}, 0, 0
    for name, gw in routes.items():
        errs[name] = [0.0, 0.0]
        for p in levels(gw.il):
            mids = [float(gw.il.e[p])]
            mids += list(gw._columns(p)[2][np.abs(gw._columns(p)[2] - mids[0]) < 1.0][:1])   # a satellite as the middle
            for mid in mids:
                part = gw._window(p, mid)
                z, beside, near = window_points(gw, p, part)
                ok = abs(part.mid - mid) < 0.01 * part.half and part.half == CLOSED_FORMS_CD_WINDOW
                whole = gw._grid_at(p, z)
                err = np.abs(np.array([part(x) for x in z]) - whole) / np.maximum(1.0, np.abs(whole))
                for k, some in enumerate((~beside, beside)):
                    errs[name][k] = max(errs[name][k], err[some].max(initial=0.0) if ok else np.inf)
                met, count = met + near, count + len(z)
    worst = [max(x[k] for x in errs.values()) for k in (0, 1)]
    return check(worst[0] < WINDOW_TOL and worst[1] < POLE_TOL and met > 0,
                 f'one pass around a level = a pass at each of {count} points, across the window, on its ends, beside '
                 f'satellites, and within {BESIDE_POLE} Ha of a pole E_m -+ i nu',
                 ', '.join(f'{k} {x[0]:.1e} and {x[1]:.1e}' for k, x in errs.items()) + f', {met} satellites met')


def check_same(gw, name):
    """5. The window with two forked workers and with chunks of one end."""
    il, p, got = gw.il, gw.il.nocc - 1, []
    saved = il.workers, il.chunk_mb
    try:
        with blas_single_threaded(min_threads=1):
            for il.workers, il.chunk_mb in ((1, saved[1]), (2, saved[1]), (1, 1e-3)):
                part = gw._window(p, float(il.e[p]))
                got.append([part.poles, part.residues, part.coef])
    finally:
        il.workers, il.chunk_mb = saved
    same = all(np.array_equal(a, b) for a, b in zip(got[0], got[1]))
    err = max(rel(a, b) for a, b in zip(got[2], got[0]))
    fork = '' if fork_available() else ' (no fork here)'
    return check(same and err < SUM_TOL, f'{name}: two forked workers = one, bitwise{fork}, and chunks of one end = '
                 'the default ones', f'{err:.1e}')


def check_passes(gw, name):
    """6. The passes over the nodes."""
    p, nodes, passes = gw.il.nocc - 1, gw._nodes, []
    gw._windows.clear()
    gw._nodes = lambda *args: passes.append(args[0]) or nodes(*args)
    try:
        root, count = gw.quasiparticle(p)
        seen = [len(passes)]
        for z in (root.energy - 0.2, root.energy + 0.1 + 1e-7j, root.energy - 0.4, root.energy + 0.1j):
            gw.sigma_c_at(p, z)
            seen.append(len(passes))
    finally:
        del gw._nodes
        gw._windows.clear()
    return check(count > 1 and seen == [1, 1, 1, 2, 3],
                 f'{name}: a root search takes one pass over the nodes, a point in its window none, one beyond it and '
                 'one off the axis one each', f'{count} evaluations, passes {seen}')


def run():
    warnings.simplefilter('ignore')
    t0 = time.time()
    ok = check_resolvent()
    cs = cases()
    ok &= check_chi(cs)
    ok &= check_gap(cs['H2O/STO-3G'], 'H2O/STO-3G')
    ok &= check_points()
    routes = {name: SGGWContour.from_cycle(cs[name]) for name in ('LiH/STO-3G', 'H2O/STO-3G', 'CO/STO-3G')}
    ok &= check_window(routes)
    ok &= check_same(routes['CO/STO-3G'], 'CO/STO-3G')
    ok &= check_passes(routes['H2O/STO-3G'], 'H2O/STO-3G')
    print(f'{time.time() - t0:.1f} s')
    print('ALL PASSED' if ok else 'FAILURES DETECTED')
    return ok


def test_hedin_closed_forms_resolvent():
    assert run()


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
