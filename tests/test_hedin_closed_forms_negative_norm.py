"""The closed forms of the Hedin cycles from an (HF) start whose TDHF has excitations of negative norm, as those of C2
and BN have (`closed_forms.casida.signed_casida`, casida's docstring). Symbols: A and B the TDHF matrices, Omega_S and
X, Y the energy and the amplitudes of an excitation S, X^T X - Y^T Y its norm, 1 for a stable start and here also -1.
Those of norm -1 get imaginary amplitudes, with which the norm is 1 without a complex conjugate.

The model: a closed shell of 4 orbitals with the levels LEVELS, two of them occupied, and random Coulomb factors around
one constant factor (`model`). Its one excitation of norm -1 lies above one of norm 1. The Hartree-Fock solution is not
the lowest one, so its density and levels are given to the backend.

1. The solver on PROBLEMS random problems with a known solution, one to three excitations of norm -1 below, between and
   above the others, some degenerate: the energies, the Casida equations, X^T X - Y^T Y = 1 for all pairs, and
   imaginary amplitudes for just those of norm -1, also where the eigensolver gives the vectors of a degenerate pair as
   complex conjugates. A stable problem takes the path it took before, bit by bit.
2. What is refused, and with which reason: energies that are imaginary or complex, two coupled excitations of opposite
   norm at one energy, a start on its instability, two-level starts with an imaginary energy, and CB-B2, which has not
   taken up such starts.
3. The model through every route of the closed forms: the density response against the linear response equations, which
   hold no amplitudes, cycle 1 from the amplitudes against its pair-space form, SG-I/L's pole forms against each other
   and against route C without re-screening, and SG-Gamma/W's routes A and C.
4. The model against the Matsubara backend, which knows no norm: Sigma^(2) - Sigma^(0) of both schemes at three
   Matsubara points, falling with the vertex box as box^-3. SG-I/L with real amplitudes (the sign left out) misses it by
   more than its own size.
5. C2/STO-3G, whose excitation of norm -1 is a degenerate pi pair, in its point group and without it (the pair in one
   block): every level's pole list, the short list against the whole one, chi^(2) from the occupied poles against all
   pairs, route C without re-screening against the list (the root and Z), one pass of route C over its nodes against a
   pass a point, and two forked workers against one.
6. The warnings of an unstable screening, some poles of W^(2) having crossed the imaginary axis
   (`sg_gw_cycle2.crossed_poles`), and of a grid of route C too coarse for a pole beside the axis. Routes A and C on six
   four-level starts (SCREENINGS) with none, one or two such poles, crossed to either side, also where the largest
   eigenvalue of dchi(0) says the opposite. The coarse grid on just the four of them that have such a pole, on a finer
   grid only for the one closest to the axis, and routes A and C agree wherever it is not raised. Two blocks of dchi
   with a pole crossed each way count as two, with the larger turn of the two, whatever the order of the blocks and of
   the frequencies. C2 in STO-3G, in its point group and without it, where the first node alone tells too, and no
   warning without the re-summation.
A NumPy warning about a lost imaginary part is an error throughout.

Measured on one thread (16 s, 0.17 GB, 2026-12-23):
| check | measured | bar |
|---|---|---|
| 1. energies, equations and norms of 300 random problems, relative or in Ha | 7.6e-14 | SOLVER_TOL |
| 3. density response, cycle 1, chi^(2), Sigma^(2)'s body form, one orbital, relative | 3.7e-13 | PATH_TOL |
| 3. routes A and C, and route C without re-screening against SG-I/L, relative | 1.6e-11 | PATH_TOL |
| 4. the backend, SG-I/L, vertex boxes 24 and 36, relative | 2.8e-3, 8.3e-4, box^-2.96 | 3e-3, RATE |
| 4. the backend, SG-Gamma/W, the same | 4.6e-3, 1.5e-3, box^-2.75 | 3e-3, RATE |
| 4. SG-I/L with real amplitudes against the backend, relative | 2.0 | above 1 |
| 5. lists with and without the point group, chi^(2), relative, roots and Z | 2.3e-13 | PATH_TOL |
| 5. route C without re-screening against the list, root (Ha) and Z | 1.3e-13, 2.0e-12 | PATH_TOL, Z_TOL |
| 5. one pass over the nodes against a pass a point (Ha) | 7.4e-15 | PATH_TOL |
| 6. routes A and C on the grids without the warning, Sigma^(2)_pp (Ha) | 1.1e-8 | GRID_TOL |

Run: python tests/test_hedin_closed_forms_negative_norm.py, or under pytest.
"""
import os
import sys
import time
import warnings
from unittest import mock

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
import numpy as np  # noqa: E402
from pyscf import gto, scf  # noqa: E402
from scipy.linalg import expm  # noqa: E402
from test_hedin_closed_forms_levers import chi_whole, rel  # noqa: E402
from test_hedin_cycles_matsubara import check  # noqa: E402
from src.Base.numerical_flags import collecting  # noqa: E402
from src.Base.numerics.numerics import Numerics  # noqa: E402
from src.Base.utils.parallel.processes import fork_available  # noqa: E402
from src.Base.utils.parallel.threads import blas_single_threaded  # noqa: E402
from src.SingleReference.HedinCycles.closed_forms import (Cycle1, SGGWContour, SGGWCycle2, SGILCycle2,  # noqa: E402
                                                          Start, UnstableStart, casida_t0, sg_il_cycle2)
from src.SingleReference.HedinCycles.closed_forms.casida import signed_casida  # noqa: E402
from src.SingleReference.HedinCycles.closed_forms.cb_b2_cycle2 import CBB2Cycle2  # noqa: E402
from src.SingleReference.HedinCycles.closed_forms.compare import backend_delta_sigma, fermion_points  # noqa: E402
from src.SingleReference.HedinCycles.closed_forms.sg_gw_cycle2 import crossed_poles, imaginary_grid  # noqa: E402
from src.SingleReference.HedinCycles.closed_forms.sg_il_cycle2 import casida_from_matrices  # noqa: E402
from src.SingleReference.HedinCycles.matsubara.backend import MatsubaraBackend  # noqa: E402
from src.SingleReference.HedinCycles.matsubara.systems import Reference, System, from_pyscf  # noqa: E402
from src.SingleReference.HedinCycles.schemes import run_cycles  # noqa: E402

SOLVER_TOL = 1e-10
PATH_TOL = 1e-10
Z_TOL = 1e-7                                # route C's Z stops at 1e-8
GRID_TOL = 1e-6                             # Ha, route C's grid where it does not warn (CLOSED_FORMS_CD_PHASE_STEP)
PROBLEMS, DOUBLE_POLES = 300, np.linspace(0.05, 1.0, 20)
LEVELS = (-1.1, -0.45, 0.45, 1.2)           # Ha
BETA, BOXES, RATE = 40.0, (24, 36), (2.6, 3.2)
POINTS = np.array([0.3 + 0.2j, -0.7 + 0.1j, 1.3 - 0.4j])
C2 = 'C 0 0 0.62402126; C 0 0 -0.62402126'
# seed and scale of the factors, the poles of W^(2) that crossed into the right half plane less those that left it,
# whether an eigenvalue of dchi(0) lies above 1, whether the default grid is too coarse
SCREENINGS = ((244, 0.3, 0, False, False), (312, 0.15, -1, True, True), (258, 0.22, 1, True, True),
              (1009, 0.3, 2, False, True), (78, 0.22, 0, True, False), (1649, 0.3, -1, True, True))
UNSTABLE, COARSE = 'hedin_screening_unstable', 'hedin_contour_grid_coarse'
EIG = np.linalg.eig


def problem(rng, energies, signs):
    """(A, B) of a random Casida problem with the energies (Ha) and the signs of the norms given."""
    n, S = len(energies), np.sort(np.asarray(signs, dtype=float))
    order, Z = np.argsort(signs, kind='stable'), rng.normal(size=(n, n))
    y = expm(0.15 * S[:, None] * (Z - Z.T))                                     # y^T S y = S
    K = (S[:, None] * y) * (S * np.asarray(energies)[order] ** 2) @ (S[:, None] * y).T
    U, R = np.linalg.qr(rng.normal(size=(n, n)))
    size = rng.uniform(0.5, 2.0, n)
    minus, inverse = (U * size * S) @ (U * size).T, (U / size).T                # A - B = Q S Q^T, Q = U size
    plus = inverse.T @ K @ inverse                                              # A + B = Q^-T K Q^-1
    return tuple((M + M.T) / 4 for M in (plus + minus, plus - minus))


def conjugate_pairs(M):
    """np.linalg.eig, but with the vectors of each degenerate pair as complex conjugates, as rounding can give them."""
    w, y = EIG(M)
    order = np.argsort(w.real)
    w, y = w.real[order], y[:, order].astype(complex)
    for k in np.flatnonzero(np.diff(w) < 1e-9):
        a, b = np.linalg.svd(np.hstack([y[:, k:k + 2].real, y[:, k:k + 2].imag]))[0][:, :2].T
        y[:, k] = 1j * np.cos(0.3) * a - np.sin(0.3) * b
        y[:, k + 1] = y[:, k].conj()
    return w, y


def refused(fn, why):
    """Whether fn() raises UnstableStart with the words `why` in its message."""
    try:
        fn()
        return False
    except UnstableStart as err:
        return why in str(err)


def imaginary(amplitudes):
    """Which of the columns are imaginary. The others must be real."""
    re, im = (np.abs(x).max(axis=0) > 0 for x in (amplitudes.real, amplitudes.imag))
    if np.any(re & im):
        raise AssertionError('amplitudes with a real and an imaginary part')
    return im


def check_solver():
    """1. Random problems with a known solution."""
    rng, errs, right = np.random.default_rng(7), [], []
    for trial in range(PROBLEMS):
        n, count = 12, 1 + trial % 3
        om = np.sort(rng.uniform(0.2, 3.0, n))
        signs = np.ones(n)
        signs[rng.choice(n, count, replace=False) if trial % 2 else np.arange(count)] = -1.0
        for sign in (1.0, -1.0):                                                # degenerate pairs of one norm
            of = np.flatnonzero(signs == sign)
            if trial % 4 < 2 and len(of) > 1:
                om[of[1]] = om[of[0]]
        A, B = problem(rng, om, signs)
        order = np.argsort(om, kind='stable')
        for eig in (EIG, conjugate_pairs):
            with mock.patch.object(np.linalg, 'eig', eig):
                got, P, M = casida_from_matrices(A, B, negative_norm=True)
            errs.append(max(rel(got, om[order]), np.abs((A + B) @ P - M * got).max(),
                            np.abs((A - B) @ M - P * got).max(), np.abs(P.T @ M - np.eye(n)).max()))
            right += [np.array_equal(imaginary(x), signs[order] < 0) for x in (P, M)]
    A, B = problem(rng, np.linspace(0.3, 2.0, 12), np.ones(12))
    same = all(np.array_equal(a, b) for a, b in zip(casida_from_matrices(A, B, negative_norm=True),
                                                    casida_from_matrices(A, B)))
    return check(max(errs) < SOLVER_TOL and all(right) and same,
                 f'the solver on {PROBLEMS} random problems with one to three excitations of norm -1 gives their '
                 'energies and imaginary amplitudes for just those, and a stable problem the path without them',
                 f'{max(errs):.1e}')


def two_levels(b):
    B = np.array([[[1.0, b], [b, 1.0]]])
    return Start('HF', [-0.05, 0.05], 0.0, 1, B, B, 2, 'two levels')


def check_refusals(c2_start):
    """2. What stays refused, each for its own reason."""
    A, B = problem(np.random.default_rng(3), np.linspace(0.3, 2.0, 6), np.r_[-1.0, np.ones(5)])
    plus, minus = A + B, A - B
    ev, U = np.linalg.eigh(plus)
    lifted = plus + 2 * abs(ev[0]) * np.outer(U[:, 0], U[:, 0])                 # A + B positive, A - B not
    # one energy with both norms, coupled so that it is a complex pair or, for any coupling c, a double pole
    J, coupled = np.diag([-1.0, 1.0]), np.array([[-1.0, 0.3], [0.3, 1.0]])
    squared, unasked = 'squared excitation energy -', 'A - B has the eigenvalue'
    cases = {'an imaginary energy': [(lifted, minus, squared)], 'a complex pair': [(coupled, J, '3.000e-01j')],
             'double poles': [(J + c, J, 'excitation') for c in DOUBLE_POLES],
             'the instability itself': [(np.eye(3), np.diag([-1.0, 0.0, 1.0]), 'at its instability')]}
    out = {what: all([refused(lambda: signed_casida((p + m) / 2, (p - m) / 2), why) for p, m, why in found])
           for what, found in cases.items()}
    out['norm -1 where it is not asked for'] = refused(lambda: casida_from_matrices(A, B), unasked)
    for b in (0.55, 0.6):
        st = two_levels(b)
        out[f'two levels, b = {b}'] = (refused(lambda: casida_t0(st), squared)
                                       and refused(lambda: SGILCycle2(st), squared)
                                       and refused(lambda: Cycle1(st, None).sigma(), 'off the real axis'))
    out['CB-B2 with TDHF bosons'] = refused(lambda: CBB2Cycle2(c2_start, kernel='L1', response='L0'), unasked)
    out['CB-B2 with the TDHF response'] = refused(lambda: CBB2Cycle2(c2_start, response='TDHF'), unasked)
    return check(all(out.values()), 'refused with UnstableStart for the right reason: ' + ', '.join(out),
                 ', '.join(k for k, v in out.items() if not v) or 'all')


def model():
    """The model (module docstring) as a backend System."""
    e, B = np.array(LEVELS), np.random.default_rng(5).normal(size=(4, 4, 4))
    B = 0.07 * (B + B.transpose(0, 2, 1))
    B[0] += np.sqrt(1.3) * np.eye(4)
    eri = np.einsum('Ppq,Prs->pqrs', B, B)
    field = 2 * np.einsum('pqii->pq', eri[:, :, :2, :2]) - np.einsum('piiq->pq', eri[:, :2, :2, :])
    return System(np.diag(e) - field, B, 4, 'model', 2, Reference(np.diag([1.0, 1.0, 0.0, 0.0]), e))


def norms(il):
    """The sign of the norm of every excitation of a cycle."""
    return np.where(imaginary(il.X.reshape(il.nS, -1).T), -1, 1) if np.iscomplexobj(il.X) else np.ones(il.nS, dtype=int)


def check_model(st, il, gw):
    """3. The routes of the closed forms on the model."""
    rng = np.random.default_rng(1)
    g, zs = rng.normal(size=(3, 4, 4)), POINTS
    errs = {'density response': max(rel(il.drho(g, w), il.drho_eom(g, w)) for w in POINTS)}
    c1 = Cycle1(st, None)
    errs['cycle 1'] = max(rel(c1.notes_sigma()(zs), c1.sigma()(zs)), rel(il.sigma1()(zs), c1.sigma()(zs)))
    chi = il.chi()
    errs['chi^(2)'] = max(rel(il.chi_at(w), chi(w)) for w in POINTS)
    whole, none = il.sigma(), SGGWContour.from_cycle(il, rescreening='none')
    body = il.sigma_c_at(zs) + il.sigma_hf_change()
    errs['Sigma^(2), body form'] = rel(whole(zs), body)
    errs['one orbital'] = max(rel(il.sigma_diagonal(p)(zs)[:, 0, 0], body[:, p, p]) for p in range(il.n))
    errs['route C, no re-screening'] = max(rel(np.array([none.sigma_at(p, z) for z in zs]), body[:, p, p])
                                           for p in range(il.n))
    contour, closed = SGGWContour.from_cycle(il), gw.sigma()(zs)
    errs['routes A and C'] = max(rel(np.array([contour.sigma_at(p, z) for z in zs]), closed[:, p, p])
                                 for p in range(il.n))
    sign = norms(il)
    return check(max(errs.values()) < PATH_TOL and sign.tolist() == [1, -1, 1, 1],
                 f'the model, energies {np.round(il.Om, 3)} Ha of norm {sign}: every route gives the same',
                 ', '.join(f'{k} {v:.1e}' for k, v in errs.items()))


def without_sign(st):
    """SG-I/L's cycle on the start with real amplitudes for every excitation, which is wrong."""
    def real(A, B, what=''):
        om, P, M = signed_casida(A, B, what)
        c = np.where(imaginary(P), -1j, 1.0)
        return om, (P * c).real, (M * c).real
    with mock.patch.object(sg_il_cycle2, 'signed_casida', real):
        return SGILCycle2(st)


def check_backend(system, st, il, gw):
    """4. The Matsubara backend."""
    ok, wrong = True, without_sign(st).sigma()
    for scheme, name, closed in (('sg_il', 'SG-I/L', il.sigma()), ('sg_gw', 'SG-Gamma/W', gw.sigma())):
        errs = []
        for box in BOXES:
            alg = MatsubaraBackend(system, 'HF', Numerics(hedin=dict(beta=BETA, n_vertex=box, m_vertex=box)))
            hist, at = run_cycles(alg, scheme, 'HF', 2), [0, 1, 3]
            z, got = fermion_points(alg, at), backend_delta_sigma(hist, alg, 2, at)
            errs.append(rel(got, closed(z)))
        fall = np.log(errs[0] / errs[1]) / np.log(BOXES[1] / BOXES[0])
        blind = rel(got, wrong(z)) if scheme == 'sg_il' else None
        ok &= check(errs[1] < 3e-3 and RATE[0] < fall < RATE[1] and (blind is None or blind > 1.0),
                    f'the model, {name}: the backend\'s Sigma^(2) - Sigma^(0) at beta {BETA:g}, falling with the box',
                    f'{errs[0]:.1e} -> {errs[1]:.1e}, rate {fall:.2f}'
                    + ('' if blind is None else f', {blind:.1f} with the sign left out'))
    return ok


def c2_starts():
    mf = scf.RHF(gto.M(atom=C2, basis='sto-3g', symmetry=True, verbose=0)).run(conv_tol=1e-12)
    return [Start.from_system(from_pyscf(mf, 'C2', spin_adapted=True, ncore=2, irreps=irreps), 'HF',
                              Numerics(hedin=dict(factor_cut=1e-12))) for irreps in (True, False)]


def check_c2(starts):
    """5. C2/STO-3G in its point group and without it."""
    il, plain = (SGILCycle2(st) for st in starts)
    sign, pair = norms(il), np.flatnonzero(norms(plain) < 0)
    ok = check(np.flatnonzero(sign < 0).tolist() == [0, 1] and pair.tolist() == [0, 1]
               and abs(il.Om[1] - il.Om[0]) < 1e-10 and len(set(il.exc[:2])) == 2,
               'C2/STO-3G: its lowest excitation is a degenerate pair of norm -1, in two irreps of its point group',
               f'{27.211386245988 * il.Om[0]:.4f} eV')
    errs, roots, weights = {}, [], []
    P, M = ((plain.X + s * plain.Y).reshape(plain.nS, -1).T for s in (1, -1))
    errs['orthogonality in one block'] = np.abs(P.T @ M - np.eye(plain.nS)).max()
    errs['lists'] = max(rel(il.sigma_diagonal(p)(POINTS), plain.sigma_diagonal(p)(POINTS)) for p in range(il.n))
    errs['chi^(2)'] = max(rel(c.chi_at(w), chi_whole(c, w)) for c in (il, plain) for w in (1e-3j, 0.35j, 0.2 + 0.1j))
    for p in range(il.n):
        a, b = (il.quasiparticle(p, near=near)[0] for near in (True, False))
        roots.append(abs(a.energy - b.energy))
        weights.append(abs(a.weight - b.weight))
    ok &= check(max(errs.values()) < PATH_TOL and max(roots) < PATH_TOL and max(weights) < PATH_TOL,
                'C2/STO-3G: every level\'s list with the point group = without it, and the root of the short list = of '
                'the whole one', ', '.join(f'{k} {v:.1e}' for k, v in errs.items())
                + f', roots {max(roots):.1e} Ha, Z {max(weights):.1e}')
    lumo = il.nocc
    list_root = il.quasiparticle(lumo)[0]
    none = SGGWContour.from_cycle(il, rescreening='none')
    got, _ = none.quasiparticle(lumo, guess=list_root.energy + 0.01)
    d, dz = abs(got.energy - list_root.energy), abs(got.weight - list_root.weight)
    gw, _ = warned(lambda: SGGWContour.from_cycle(il))
    x = float(il.e[lumo]) + np.array([0.0, 0.11, -0.2])
    part = gw._window(lumo, float(il.e[lumo]))
    single = np.abs(np.array([part(z) for z in x]) - gw._grid_at(lumo, x)).max()
    ok &= check(d < PATH_TOL and dz < Z_TOL and single < PATH_TOL,
                'C2/STO-3G, the lowest empty level: route C without re-screening = the list\'s root and Z, and one '
                'pass over its nodes = a pass a point', f'{d:.1e} Ha, {dz:.1e}, {single:.1e} Ha')
    if fork_available():
        two = SGILCycle2(starts[0], workers=2)
        a, b = il.sigma_near(lumo), two.sigma_near(lumo)
        same = (np.array_equal(il.E, two.E) and np.array_equal(a.poles, b.poles)
                and np.array_equal(a.residues, b.residues) and np.array_equal(il.chi_at(0.35j), two.chi_at(0.35j)))
        ok &= check(same, 'C2/STO-3G: two forked workers give the same bits as one')
    return ok


def warned(build):
    """(build(), the named flags of the screening that it raised). Any other flag or warning is an error."""
    flags = []
    with warnings.catch_warnings(record=True) as got, collecting(flags):
        warnings.simplefilter('always')
        out = build()
    names = {x['flag'] for x in flags}
    if len(got) != len(flags) or names - {UNSTABLE, COARSE}:
        raise AssertionError([str(x.message) for x in got])
    return out, names


def check_screening(starts):
    """6. The warnings of an unstable screening and of a grid too coarse for a pole beside the axis."""
    ok, silent, turns, kept = True, 0.0, [], {}
    for seed, scale, net, above, coarse in SCREENINGS:
        B = np.random.default_rng(seed).normal(size=(4, 4, 4))
        B = scale * (B + B.transpose(0, 2, 1))
        B[0] += np.eye(4)
        il = SGILCycle2(Start('HF', list(LEVELS), 0.0, 2, B, B, 2, f'random {seed}'))
        grid = imaginary_grid(0.005, 2 * np.ptp(il.E.real), panel=0.5)
        a, said = warned(lambda: SGGWCycle2.from_cycle(il))
        routes = [warned(lambda: SGGWContour.from_cycle(il, grid=g)) for g in (None, grid)]
        expected = {UNSTABLE} if net else set()
        ok &= said == expected and all(x.crossed == abs(net) for x in (a, *(c for c, _ in routes)))
        ok &= np.count_nonzero(a.Omega.real > 0) - np.count_nonzero(a.d.real > 0) == net
        ok &= (np.linalg.eigvals(a.dchi_factored(0.0)).real.max() > 1) == above
        exact = a.sigma_diagonals([1, 2])
        for (c, said), rough in zip(routes, (coarse, seed == 1649)):            # its pole is 0.001 Ha off the axis
            ok &= said == expected | ({COARSE} if rough else set())
            if not rough:
                silent = float(np.max([silent] + [abs(c.sigma_at(p, w) - x(w)[0, 0]) for p, x in zip((1, 2), exact)
                                                  for w in (LEVELS[p] - 0.03, LEVELS[p] + 0.02)]))
        turns.append(routes[0][0].phase_step)
        kept.setdefault(net, a)
    ok = check(ok and silent < GRID_TOL, 'an unstable screening: routes A and C count the crossed poles of W^(2) and '
               'warn for just the starts with some. Route C warns of a coarse grid too, and agrees with A elsewhere',
               'turns of ' + ', '.join(f'{x:.3f}' for x in turns) + f' pi, {silent:.1e} Ha')
    nu, half = imaginary_grid(0.005, 20.0, panel=0.5)[0], [np.arange(4), np.arange(4, 8)]
    both = np.zeros((len(nu), 8, 8), dtype=complex)
    for qs, net in zip(half, (-1, 1)):
        both[np.ix_(range(len(nu)), qs, qs)] = [kept[net].dchi_factored(1j * x) for x in nu]
    counts = [crossed_poles(nu, both, blocks)[0] for blocks in (half, [np.arange(8)])]
    each, mixed = [crossed_poles(nu, both, [qs])[1] for qs in half], np.random.default_rng(6).permutation(len(nu))
    got = [crossed_poles(nu, both, half), crossed_poles(nu, both, half[::-1]),
           crossed_poles(nu[mixed], both[mixed], half)]
    ok &= check(counts == [2, 0] and each[0] != each[1] and got == 3 * [(2, max(each))],
                'two blocks with a pole crossed each way: two, and none as one block, with the larger turn of the two '
                'in any order of the blocks and the frequencies', f'{counts}, turns of {each[0]:.3f}, {each[1]:.3f} pi')
    for start in starts:
        il = SGILCycle2(start)
        gw, said = warned(lambda: SGGWContour.from_cycle(il))
        first = crossed_poles(gw.nu[:1], gw.dchi_nodes[:1], il.factors.values())[0]
        others = [warned(lambda: gw.with_rescreening(kind))[1] for kind in ('linear', 'none')]
        ok &= check(gw.crossed == first == 1 and UNSTABLE in said and not any(others),
                    f'C2/STO-3G, {len(il.factors)} irreps: route C counts one crossed pole, also at its first node '
                    f'alone, and does not warn without the re-summation', f'{gw.crossed}, {first}')
    return ok


def run():
    ok = True
    with warnings.catch_warnings(), blas_single_threaded(min_threads=1):
        warnings.simplefilter('error', getattr(np, 'exceptions', np).ComplexWarning)
        system, starts = model(), c2_starts()
        st = Start.from_system(system, 'HF', Numerics())
        il = SGILCycle2(st)
        gw = SGGWCycle2.from_cycle(il)
        for step in (check_solver, lambda: check_refusals(starts[0]), lambda: check_model(st, il, gw),
                     lambda: check_backend(system, st, il, gw), lambda: check_c2(starts),
                     lambda: check_screening(starts)):
            t = time.perf_counter()
            ok &= step()
            print(f'    {time.perf_counter() - t:.1f} s', flush=True)
    return ok


def test_hedin_closed_forms_negative_norm():
    assert run()


if __name__ == '__main__':
    good = run()
    print('ALL PASSED' if good else 'FAILED')
    sys.exit(0 if good else 1)
