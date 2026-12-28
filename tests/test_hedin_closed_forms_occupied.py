"""The closed forms of the Hedin cycles on the occupied poles of G^(1) alone, without the eigenproblem of cycle 1's
upfolded matrix H1: the poles (`closed_forms.occupied_poles.OccupiedCycle`) and route C on them
(`closed_forms.occupied_contour.OccupiedContour`), against SG-I/L's cycle with all poles (`SGILCycle2`) and its exact
pole lists, and against route C with all poles (`SGGWContour`). Symbols as in sg_il_cycle2's docstring: E_m the poles of
G^(1) with their right and left vectors R_m and L_m, mu the chemical potential, Omega_S the TDHF energies, D_k the
satellites.

1. The poles below mu, all of them and those above a floor, in each irrep: their number and energies, the projector
   sum_m R_m L_m^T, G^(1)'s density, the change of the Hartree-Fock self-energy and the resolvent of H1 with every pole
   near its frequency left out. A floor just below mu leaves some irreps a single pole.
2. chi^(2) from these poles, on the imaginary axis and off it.
3. What is refused: a chemical potential that a pole of G^(1) has crossed, chi^(2) under a floor, everything that sums
   over all poles, and such a cycle by the route C that needs all of them (SGGWContour). A line whose count of poles is
   wrong is not taken (without the count the vectors fail).
4. The places of the poles of (Sigma^(2)_c)_pp (`sigma_poles`): every pole of the exact list that has a residue is
   among them, and few of them are not in the list.
5. Route C at points below mu, on the axis and off it, with SG-Gamma/W's re-screening and without one (CO, H2O and C2,
   whose W^(2) has a pole beside the imaginary axis), and for CO with its linearization and on a grid of its own.
6. The window rule on Li2, whose first empty pole lies within the base class's window: right with it, wrong without.
   Points whose poles are not held are refused, and the first ones above a floor are right.
7. The search for SG-I/L's quasiparticle without a pole list on LISTS random sums of poles (positive residues,
   residues of either sign, and close pairs of nearly opposite ones, as Sigma^(2) has them), half of them without a
   start for Newton's method, against the eigenvalues of their arrowhead matrices. On a sum with two good roots, also
   where the search has to say that it is not certain, and on sums that need one part of its rule each (RULES).
8. The quasiparticles of the occupied levels against the exact pole lists' (SG-I/L), also where there is none within
   reach, and of the highest level against route C with all poles (SG-Gamma/W). O 1s of H2O, 0.33 Ha from its level, by
   both with a longer reach. One pass over the nodes serves a whole search.
9. Passes shared through files (`RowFiles`): two processes, one of which has a pole more or less for bright, a run that
   goes on after a stop, a cycle with a floor, rows on forked workers, and files and rows of another calculation, which
   are refused.
10. Two forked workers against one, bitwise.

Measured on one thread (48 s, 0.19 GB, 2026-12-28):
| check | measured | bar |
|---|---|---|
| 1. poles, projectors, density, change of the Hartree-Fock self-energy (Ha), resolvent (relative) | 1.1e-13, 3.1e-14, 6.9e-15, 1.9e-14, 1.4e-13 | 1e-10 |
| 2. chi^(2) (relative) | 3.8e-11 | 1e-9 |
| 3. the poles left of a line 1e-3 Ha beside one | 1.5e-13 off | 1e-8 |
| 4. the places of 13,141 poles of Sigma^(2)_pp (Ha) | 5.7e-14, none missed | 1e-8 |
| 5. Sigma^(2)_pp below mu (relative) | 1.6e-10 | 1e-9 |
| 6. Li2's highest level with the window rule and without (Ha) | 1.2e-14, 2.8e-4 | below 1e-9, above 1e-5 |
| 6. Sigma^(2)_pp close to a floor (relative) | 4.4e-14 | 1e-9 |
| 7. the search on 3,000 random sums: wrong where certain, not certain | none, at most 0.1 % | none, 5 % |
| 8. 22 quasiparticles (Ha), their Z | 1.4e-11, 3.7e-10 | 1e-9, 1e-7 |
| 9. shared passes, 10. two forked workers against one | bitwise | bitwise |

Run: python tests/test_hedin_closed_forms_occupied.py, or under pytest.
"""
import copy
import os
import sys
import tempfile
import threading
import time
import warnings
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
import numpy as np  # noqa: E402
from pyscf import gto, scf  # noqa: E402
from test_hedin_closed_forms_cycle2 import H2O, rhf, start_from_mf  # noqa: E402
from test_hedin_closed_forms_levers import rel  # noqa: E402
from test_hedin_cycles_matsubara import check  # noqa: E402
from src.Base.numerics.numerics import Numerics  # noqa: E402
from src.Base.utils.parallel.processes import fork_available  # noqa: E402
from src.Base.utils.parallel.threads import blas_single_threaded  # noqa: E402
from src.SingleReference.HedinCycles.closed_forms import (OccupiedContour, OccupiedCycle, RowFiles,  # noqa: E402
                                                          SGGWContour, SGILCycle2, Start)
from src.SingleReference.HedinCycles.closed_forms import occupied_contour, occupied_poles  # noqa: E402
from src.SingleReference.HedinCycles.closed_forms.sg_gw_cycle2 import newton_root  # noqa: E402
from src.SingleReference.HedinCycles.closed_forms.sg_il_cycle2 import each_task, task_array  # noqa: E402
from src.SingleReference.HedinCycles.matsubara.systems import from_pyscf  # noqa: E402

VECTOR_TOL = 1e-10
SUM_TOL = 1e-9
ROOT_TOL = 1e-9                             # Ha
Z_TOL = 1e-7                                # Newton's stop at 1e-8 and the slope's noise
RESIDUE = 1e-9                              # Ha^2, a pole of the exact list with a residue above it counts as one
FLOORS = (0.03, 0.3, 0.8, 1.6)              # Ha below mu
LISTS = 3000
MOLECULES = {'CO/STO-3G': ('C 0 0 0; O 0 0 1.128', 'sto-3g', 2),
             'N2/STO-3G': ('N 0 0 -0.549; N 0 0 0.549', 'sto-3g', 2),
             'C2/STO-3G': ('C 0 0 0; C 0 0 1.2425', 'sto-3g', 2),
             'BF/6-31G': ('B 0 0 0; F 0 0 1.2669', '6-31g', 2),
             'Li2/STO-3G': ('Li 0 0 0; Li 0 0 2.673', 'sto-3g', 0)}
#: the first level whose quasiparticle is searched, since the deeper ones have up to 451 poles about them and none (of
#: C2 one level of the degenerate pair, which has none)
FIRST = {'H2O/STO-3G': 0, 'CO/STO-3G': 1, 'N2/STO-3G': 1, 'C2/STO-3G': 3, 'BF/6-31G': 1, 'Li2/STO-3G': 2}
#: poles s_j and residues r_j of sums F(w) = w - sum_j r_j / (w - s_j) on which the search is wrong, and certain,
#: without one part of its rule for a pair of points, by the part that they need
RULES = {'slopes above those at the ends': ((-0.005, 0.045, 3.0), (-4.5e-5, -4.5e-5, -0.0596)),
         'slopes below them, the distance of a pole': ((-0.00505, -0.0458, 0.0445, 0.08, -3.0, 3.0),
                                                       (1.45e-3, -0.0128, 9.11e-4, -0.0177, 0.2, 0.449)),
         'three times the bound, at both ends': ((-0.00231, -0.0188, 0.0464, 0.0847, -3.0, 3.0),
                                                 (2.47e-4, -7.03e-3, 3.09e-4, -0.0145, 0.547, 0.2)),
         'a weak pole at a zero of a flat F': ((-0.1283, -0.1274, -3.0, 3.0), (2.399e-8, -1.444e-7, -2.852, -2.705)),
         'a second good root on the right': ((-0.139, -3.0, 3.0), (6.4e-8, -2.23, -2.01)),
         'and on the left': ((0.147, -3.0, 3.0), (6.98e-7, -0.367, -0.752)),
         'a good root behind another one': ((0.0828, 0.0838, -3.0, 3.0), (1.15e-6, 1.26e-7, -0.258, -0.487))}


def start_of(name, irreps=True):
    atom, basis, core = MOLECULES[name]
    mf = scf.RHF(gto.M(atom=atom, basis=basis, symmetry=True, verbose=0))
    mf.conv_tol, mf.conv_tol_grad = 1e-13, 1e-10
    system = from_pyscf(mf.run(), name, spin_adapted=True, ncore=core, irreps=irreps)
    return Start.from_system(system, 'HF', Numerics(hedin=dict(factor_cut=1e-10)))


def refused(fn, kind=ValueError, why=''):
    try:
        fn()
    except kind as err:
        return why in str(err)
    return False


def ordered(E):
    """The order of the poles E by real part, that of a conjugate pair by imaginary part."""
    return np.lexsort((E.imag, np.round(E.real, 9)))


def projector(x, ms):
    """sum_m R_m L_m^T over the poles ms of an irrep."""
    return x.right_columns(ms) @ x.left_rows(ms)


def check_poles(starts, full):
    """1. The poles, their projectors, the density and the resolvent."""
    names = ('poles', 'projectors', 'density', 'Hartree-Fock change', 'resolvent')
    errs, ok, single = {name: [] for name in names}, True, 0
    for name, start in starts.items():
        whole = full[name]
        for depth in (np.inf, *FLOORS):
            il = OccupiedCycle(start, floor=whole.mu - depth)
            ok &= il.held_from <= whole.mu - depth and sum(m for _, m, _ in il.counts.values()) == len(il.E)
            single = max(single, sum(m == 1 for _, m, _ in il.counts.values()))
            above = 0
            for h in il.sym.coupled:
                x, a = il.poles[h], whole.poles[h]
                low = np.flatnonzero(a.f > 0)
                low = low[ordered(a.E[low])]
                count, m, _ = il.counts[h]
                ok &= count == len(low) and m == len(x.E) and (depth < np.inf or m == count)
                top, above = low[len(low) - m:], above + np.count_nonzero(a.E.real[low] > il.held_from)
                mine = ordered(x.E)
                size = np.abs(a.Rn).max(axis=0)
                ok &= np.array_equal(x.bright[mine], size[top] > 1e-6 * size.max())
                ok &= np.all(np.diff(x.E.real[x.occupied]) >= 0)
                ok &= np.array_equal(il.bright[x.at], x.bright) and np.array_equal(il.E[x.at], x.E)
                errs['poles'].append(np.abs(x.E[mine] - a.E[top]).max())
                errs['projectors'].append(np.abs(projector(x, mine) - projector(a, top)).max())
                z = whole.mu + np.array([-0.1 + 0.05j, 0.4j, -0.3])
                near = [np.flatnonzero(np.abs(v - x.E) < 0.2) for v in z]
                same = [np.flatnonzero((np.abs(v - a.E) < 0.2) & (a.f > 0)) for v in z]
                ok &= depth < 0.6 or all(len(i) == len(j) for i, j in zip(near, same))
                if depth > 0.6:
                    v = np.random.default_rng(3).normal(size=(2, il.sym.rows[h].size, len(z)))
                    errs['resolvent'].append(rel(il.resolvent(h, z, near)(v), whole.resolvent(h, z, same)(v)))
            ok &= np.count_nonzero(il.E.real > il.held_from) == above
            for hermitian in (True, False):
                errs['density'].append(np.abs(il.density1(hermitian) - whole.density1(hermitian)).max())
                errs['Hartree-Fock change'].append(np.abs(il.sigma_hf_change(hermitian)
                                                          - whole.sigma_hf_change(hermitian)).max())
    worst = {k: np.max(x) for k, x in errs.items()}
    return check(ok and np.max(list(worst.values())) < VECTOR_TOL and single > 0,
                 f'the occupied poles of G^(1) with their vectors, all of them and above {len(FLOORS)} floors '
                 f'({", ".join(starts)})', ', '.join(f'{k} {x:.1e}' for k, x in worst.items())
                 + f', up to {single} irreps with a single pole')


def check_chi(cycles, full):
    """2. chi^(2)."""
    ws = (0.0, 1e-3j, 0.35j, 5j, 0.2 + 0.1j)
    errs = {name: np.max([rel(il.chi_at(w), full[name].chi_at(w)) for w in ws]) for name, il in cycles.items()
            if name != 'BF/6-31G'}
    return check(np.max(list(errs.values())) < SUM_TOL, f'chi^(2) from these poles at {len(ws)} frequencies',
                 ', '.join(f'{k} {x:.1e}' for k, x in errs.items()))


def check_refusals(starts, cycles):
    """3. What is refused."""
    start, il, whole = starts['CO/STO-3G'], OccupiedCycle(starts['CO/STO-3G'], floor=-1.0), cycles['CO/STO-3G']
    homo = whole.e[whole.nocc - 1]
    pole = whole.E.real[np.argmin(np.abs(whole.E.real - homo - 0.05))]
    crossed = Start(start.kind, start.e, (homo + pole) / 2, start.nocc, start.B, start.B_hf, start.spin, 'CO',
                    start.irreps)
    out = {'a pole that crossed mu': pole > homo and refused(lambda: OccupiedCycle(crossed),
                                                             why='below the chemical potential'),
           'chi^(2) under a floor': refused(lambda: il.chi_at(0.1j), NotImplementedError, 'floor'),
           'SG-Gamma/W under a floor': refused(lambda: OccupiedContour(start, floor=-1.0), NotImplementedError)}
    for what in ('chi', 'line1', 'sigma_c', 'sigma'):
        out[what] = refused(getattr(whole, what), NotImplementedError)
    for what in ('sigma_diagonal', 'sigma_near', 'pole_count', 'quasiparticle'):
        out[what] = refused(lambda what=what: getattr(whole, what)(0), NotImplementedError)
    out['R'], out['L'] = (refused(lambda x=x: getattr(whole, x), NotImplementedError) for x in 'RL')
    for name, cycle in (('all occupied poles', whole), ('the poles above a floor', il)):
        out[f'SGGWContour on {name}'] = all(refused(lambda kind=kind: SGGWContour.from_cycle(cycle, kind),
                                                    why=f'holds {len(cycle.E)} of the {cycle.N1} poles')
                                            for kind in SGGWContour.RESCREENINGS)
    out['sigma_poles out of range'] = (refused(lambda: il.sigma_poles(0, il.held_from - 0.1, il.mu))
                                       and refused(lambda: il.sigma_poles(0, -0.9, il.mu + 0.1)))
    return check(all(out.values()), 'refused for the right reason: ' + ', '.join(out),
                 ', '.join(k for k, x in out.items() if not x)
                 or f'all, the HOMO at {homo:.3f} and its pole at {pole:.3f} Ha')


def check_lines(starts, cycles, full):
    """3. The count of the poles left of a line decides whether the line is taken, and a line close to a pole counts
    them right."""
    wrong, met, count = 0, 0, 0
    for name in ('C2/STO-3G', 'BF/6-31G', 'Li2/STO-3G'):
        for depth in (0.2, 0.4, 0.8, 1.2, 1.7, 2.2):
            start = starts[name]
            count, wrong = count + 1, wrong + refused(lambda: OccupiedCycle(start, floor=start.mu - depth))
            with mock.patch.object(occupied_poles, 'CLOSED_FORMS_COUNT_TOL', 100.0):
                met += refused(lambda: OccupiedCycle(start, floor=start.mu - depth), why='the vectors of the occupied')
    ok = check(not wrong and met > 0, f'the lines under {count} floors: none with a wrong count of poles is taken',
               f'{wrong} floors refused, {met} without the count')
    il, whole, errs, near = cycles['CO/STO-3G'], full['CO/STO-3G'], [], []
    for h in il.sym.coupled:
        block, E = occupied_poles._Block(il, h), whole.poles[h].E.real
        gaps = np.abs(block.y[:, None] - E).min(axis=1)
        pairs = E[np.abs(whole.poles[h].E.imag) > 1e-6]                     # none beside a complex pair, where the
        gaps[away(block.y, np.sort(np.append(pairs, [-9, 9]))) < 0.02] = 1  # quadrature fails and no line is taken
        for x in block.y[np.argsort(gaps)[:4]] + 1e-3:                      # beside the poles that have moved least
            line = block.line(x, 30.0)
            line.trace = np.array([block.green(z)[1] for z in line.z])
            errs.append(abs(block.count(line) - np.count_nonzero(E < x)))
            near.append(np.abs(E - x).min())
    return ok & check(np.max(errs) < 1e-8, f'the poles left of {len(errs)} lines, the nearest {min(near):.0e} to '
                      f'{max(near):.0e} Ha away, counted right (CO/STO-3G)', f'{np.max(errs):.1e}')


def away(x, z):
    """The distance of each x from the nearest of the ascending z."""
    at = np.clip(np.searchsorted(z, x), 1, len(z) - 1)
    return np.minimum(np.abs(x - z[at - 1]), np.abs(x - z[at]))


def check_places(cycles, full):
    """4. The poles of Sigma^(2)_pp by their places."""
    missed, extra, count, worst = 0, 0, 0, 0.0
    for name, il in cycles.items():
        lo, hi = il.e[0] - 0.8, il.mu
        for p in range(il.nocc):
            got, sig = il.sigma_poles(p, lo, hi), full[name].sigma_diagonal(p)
            r = np.abs(sig.residues[:, 0, 0])
            a, b, A = (np.asarray(x).ravel() for x in sig.pairs)
            z = np.concatenate([sig.poles.real[r > RESIDUE], a.real[np.abs(A) > RESIDUE], b.real[np.abs(A) > RESIDUE]])
            z = z[(z > lo + 1e-6) & (z < hi - 1e-6)]
            every = np.sort(np.concatenate([sig.poles.real, a.real, b.real]))
            off = away(z, got)
            missed, extra, count = missed + np.sum(off > 1e-8), extra + np.sum(away(got, every) > 1e-8), count + len(z)
            worst = np.maximum(worst, off.max())
    return check(not missed and extra < 0.01 * count and count > 1000,
                 f'the places of the {count} poles of Sigma^(2)_pp between the lowest level and mu, for every occupied '
                 'orbital', f'{worst:.1e} Ha, {missed} missed, {extra} without a pole (N2, dark by its full symmetry)')


def check_route(routes):
    """5. Route C at points below mu."""
    errs = {}
    for name, (near, far) in routes.items():
        for kind in SGGWContour.RESCREENINGS:
            if kind == 'linear' and name != 'CO/STO-3G':
                continue
            a, b, p = near.with_rescreening(kind), far.with_rescreening(kind), near.il.nocc - 1
            zs = [(p, a.level(p) + x) for x in (0.0, 0.02 + 0.01j, 0.3j - 0.9, -0.06 + 1e-7j)]
            zs = zs if kind == 'none' else zs[:2] + [(0, a.level(0))] * (kind == 'resummed')
            errs[f'{name} {kind}'] = np.max([rel(a.sigma_at(p, z), b.sigma_at(p, z)) for p, z in zs])
    near, far = routes['CO/STO-3G']
    own, p = OccupiedContour.from_cycle(near.il), near.il.nocc - 1
    errs['CO/STO-3G on a grid of its own'] = rel(own.sigma_at(p, own.level(p)), far.sigma_at(p, own.level(p)))
    return check(np.max(list(errs.values())) < SUM_TOL,
                 'Sigma^(2)_pp below mu by route C on the occupied poles = on all poles, on one grid',
                 ', '.join(f'{k} {x:.1e}' for k, x in errs.items()))


def check_window(starts, full, routes):
    """6. The window rule and the points refused."""
    il, whole = OccupiedCycle(starts['Li2/STO-3G']), full['Li2/STO-3G']
    p, first = il.nocc - 1, whole.E.real[whole.f == 0].min()
    exact, off = whole.quasiparticle(p)[0].energy, []
    for room in (occupied_contour.CLOSED_FORMS_CD_WINDOW_ROOM, 1e-2):
        with mock.patch.object(occupied_contour, 'CLOSED_FORMS_CD_WINDOW_ROOM', room):
            route = OccupiedContour.from_cycle(il, 'none')
            off.append(abs(route.quasiparticle(p)[0].energy - exact))
            half = route._windows[p][0].half
    ok = check(off[0] < ROOT_TOL and off[1] > 1e-5 and first < route.level(p) + half,
               f'Li2/STO-3G: its first empty pole at {first:.3f} Ha lies {first - route.level(p):.3f} Ha above the '
               'HOMO\'s level, and the window that keeps it outside gives the exact root',
               f'{off[0]:.1e} Ha, {off[1]:.1e} with a window of {half:.3f} Ha')
    part = OccupiedContour(starts['CO/STO-3G'], rescreening='none', floor=-1.0)
    (lo, hi), q = part.limits(), part.il.nocc - 1
    out = [refused(lambda z=z: part.sigma_c_at(q, z), why='not held')
           for z in (hi + 1e-6, lo - 1e-6, part.il.mu + 0.5, part.il.held_from - 0.3, hi - 0.01 + 0.05j)]
    fine = [np.isfinite(part.sigma_c_at(q, z)) for z in (hi, lo, hi - 0.01 + 0.005j)]
    ok &= check(all(out) and all(fine), 'points that need poles above mu or below a floor are refused, and the last '
                'ones that do not are taken', f'{out}, {fine}')
    far, off = routes['CO/STO-3G'][1].with_rescreening('none'), []
    for x in (0.0, 0.01, 0.03, 0.1):                                        # each in a window of its own
        route = OccupiedContour.from_cycle(part.il, 'none')
        off.append(rel(route.sigma_c_at(q, lo + x), far.sigma_c_at(q, lo + x)))
    return ok & check(np.max(off) < SUM_TOL, 'Sigma^(2)_pp from the lowest point above a floor to 0.1 Ha above it = '
                      'with all poles', f'{np.max(off):.1e}')


class Sum:
    """An OccupiedContour whose self-energy is sum_j r_j / (z - s_j), the places s known."""
    near = 0.02

    def __init__(self, s, r):
        self.s, self.r, self.count = s, r, 0
        self.il = SimpleNamespace(sigma_poles=lambda p, lo, hi: np.sort(s[(s > lo) & (s < hi)]))

    @classmethod
    def made(cls, roots, poles):
        """The one whose equation w = sum_j r_j / (w - s_j) has these roots, one more than the poles s and of the same
        sum: w - sum_j r_j / (w - s_j) = prod_k (w - w_k) / prod_j (w - s_j)."""
        s, w = np.array(poles), np.array(roots)
        return cls(s, np.array([-np.prod(x - w) / np.prod(np.delete(x - s, j)) for j, x in enumerate(s)]))

    def level(self, p, hermitian=True):
        return 0.0

    def limits(self, height=0.0):
        return -10.0, 10.0

    def window(self, p, mid=None):
        pass

    def sigma_c_at(self, p, z):
        self.count += 1
        return np.sum(self.r / (z - self.s))

    def roots(self):
        """The real roots of w = sum_j r_j / (w - s_j) and their weights, by the eigenvalues of the matrix whose
        Schur complement the equation is."""
        H = np.diag(np.append(0.0, self.s))
        H[0, 1:], H[1:, 0] = 1.0, self.r
        E = np.linalg.eigvals(H)
        E = E[np.abs(E.imag) < 1e-12].real
        with np.errstate(all='ignore'):
            return E, 1.0 / (1.0 + np.sum(self.r / (E[:, None] - self.s) ** 2, axis=1))

    def nearest(self):
        """(w, number): the good root nearest the level 0 within 0.25, NaN for none, and the number of good ones."""
        E, weight = self.roots()
        good = E[(weight >= 0.5) & (weight <= 2.0) & (np.abs(E) <= 0.25)]
        return good[np.argmin(np.abs(good))] if len(good) else np.nan, len(good)


def random_sum(rng, kind):
    """Up to 60 poles with residues over seven orders of magnitude, and two far ones for the smooth part."""
    n = int(rng.integers(3, 40 if kind == 'pairs' else 60))
    s, r = rng.uniform(-0.6, 0.6, n), 10 ** rng.uniform(-9, -2, n)
    if kind == 'either sign':
        r *= rng.choice([-1.0, 1.0], n)
    if kind == 'pairs':
        m = int(rng.integers(1, 12))
        t, u, d = rng.uniform(-0.6, 0.6, m), 10 ** rng.uniform(-5, -1.1, m), 10 ** rng.uniform(-4, -1.7, m)
        s, r = np.concatenate([s, t, t + d]), np.concatenate([r, u, -u * (1 - 10 ** rng.uniform(-3, -0.3, m))])
    shift = rng.uniform(-0.6, 0.6)
    return Sum(np.append(s, [-3.0, 3.0]), np.append(r, 0.2 + np.maximum([shift, -shift], 0)))


def early_end():
    """newton_root with its first end 3e-5 Ha off, as the last term of its cubic can leave it."""
    ends = []

    def out(sigma, level, x):
        ends.append(x)
        w, Z, count = newton_root(sigma, level, x)
        return w + 3e-5 * (len(ends) == 1), Z, count
    return out


def check_search():
    """7. The search on random sums of poles, half of them without a start for Newton's method, and on one with the good
    roots -0.06 and 0.05."""
    rng, wrong, unsure, evals, found, more = np.random.default_rng(11), 0, [], [], 0, 0
    for kind in ('positive', 'either sign', 'pairs'):
        n = 0
        for i in range(LISTS // 3):
            x, out = random_sum(rng, kind), {}
            w, Z = occupied_contour._LevelSearch(x, 0).run(rng.uniform(-0.1, 0.1) if i % 2 else np.nan, out)
            best, good = x.nearest()
            same = np.isnan(w) and np.isnan(best) or abs(w - best) < 1e-7
            wrong += out['certain'] and not same
            n += not out['certain']
            found, more = found + bool(same and np.isfinite(w)), more + (good > 1)
            evals.append(x.count)
        unsure.append(3 * n / LISTS)
    ok = check(not wrong and max(unsure) < 0.05 and found > LISTS / 2 and more > 5,
               f'the root search on {LISTS} random sums of poles: the good root nearest the level, or that there is '
               'none', f'{found} roots, {more} lists with several, {wrong} wrong where it is certain, not certain in '
               + ', '.join(f'{100 * x:.1f} %' for x in unsure) + f', {np.median(evals):.0f} evaluations')

    def search(guess, lo=-10.0, **bars):
        x, out = Sum.made((-0.06, 0.04, 0.05), (0.01, 0.02)), {}
        x.limits = lambda height=0.0: (lo, 10.0)
        with mock.patch.multiple(occupied_contour, **{'newton_root': newton_root, **bars}):
            w = occupied_contour._LevelSearch(x, 0).run(guess, out)[0]
        far = [w for w, _ in out['others']]
        return abs(w - 0.05) < 1e-9 and out['certain'] and len(far) == 1 and abs(far[0] + 0.06) < 1e-9, out['certain']

    out = {'from the farther one': search(-0.06)[0], 'without a start': search(np.nan)[0],
           'from an end of Newton\'s method 3e-5 Ha off': search(0.05, newton_root=early_end())[0]}
    for name, args, bars in (('the limits', (0.05, -0.03), {}), ('the evaluations', (0.05,), dict(ROOT_POINTS=7)),
                             ('the shortest pair', (0.05,), dict(ROOT_LEAST=0.05))):
        certain = search(*args, **{'CLOSED_FORMS_' + k: x for k, x in bars.items()})[1]
        out[f'not certain where {name} end{"s" * (name[-1] != "s")} it'] = not certain
    x, note = Sum.made((-0.06, 0.04, 0.05), (0.01, 0.02)), {}
    w = occupied_contour._LevelSearch(x, 0, stop=lambda: x.count >= 7).run(0.05, note)[0]
    out['told to stop, the root found but not certain'] = abs(w - 0.05) < 1e-9 and not note['certain'] and x.count == 7
    w = occupied_contour._LevelSearch(x, 0, stop=lambda: True).run(0.05, note)[0]
    out['told to stop at once, none found and not certain'] = np.isnan(w) and not note['certain']
    ok &= check(all(out.values()), 'the root search on a sum with two good roots: ' + ', '.join(out),
                ', '.join(k for k, x in out.items() if not x) or 'all')
    out = {}
    for name, (s, r) in RULES.items():
        x, note = Sum(np.array(s), np.array(r)), {}
        w = occupied_contour._LevelSearch(x, 0).run(np.nan, note)[0]
        out[name] = abs(w - x.nearest()[0]) < 1e-9 and note['certain']
    wave, note = Sum(np.zeros(0), np.zeros(0)), {}                          # rises at 0 and 0.04 and falls between them
    wave.sigma_c_at = lambda p, z: 0.02 + 0.01 * np.sin(50 * np.pi * (z - 0.02))
    w = occupied_contour._LevelSearch(wave, 0).run(np.nan, note)[0]
    out['a falling root where F seems to rise'] = abs(w - 0.01) < 1e-9 and note['certain']
    return ok & check(all(out.values()), f'the root search on {len(out)} sums that need a part of its rule each: '
                      + ', '.join(out), ', '.join(k for k, x in out.items() if not x) or 'all')


def check_roots(starts, full, routes):
    """8. The quasiparticles."""
    off, off_z, none, wrong, evals, homo = [], [], 0, 0, [], {}
    for name, lowest in FIRST.items():
        whole = full[name]
        route = OccupiedContour(starts[name], rescreening='none', floor=whole.e[0] - 0.7)
        for p in range(lowest, whole.nocc):
            note, out = {}, {}
            exact, x = whole.quasiparticle(p, out=note)[0], whole.poles[int(whole.sym.orb[p])]
            at = np.searchsorted(whole.sym.orbs[x.irrep], p)
            first = x.E.real[np.argmax((x.Rn[at] * x.Ln[:, at]).real)]
            wrong += abs(occupied_contour._LevelSearch(route, p).cycle1() - first) > ROOT_TOL
            homo[name] = first
            got, count = route.quasiparticle(p, out=out)
            evals.append(count)
            if note['quasiparticle'] and abs(exact.energy - route.level(p)) < 0.25:
                off.append(abs(got.energy - exact.energy))
                off_z.append(abs(got.weight - exact.weight))
                wrong += not out['certain']
            else:
                none, wrong = none + 1, wrong + np.isfinite(got.energy)
            wrong += route.il.mu - route.level(p) > 0.4 and len(route._windows[p]) > 1      # one pass, away from mu
        if name == 'H2O/STO-3G':                                            # O 1s, 0.33 Ha from its level
            got, exact = route.quasiparticle(0, reach=0.4, out=out)[0], whole.quasiparticle(0)[0]
            off.append(abs(got.energy - exact.energy))
            wrong += not out['certain'] or np.isfinite(route.quasiparticle(0)[0].energy)
    got, count = route.quasiparticle(p, out=out, stop=lambda: True)         # told to stop at once
    wrong += np.isfinite(got.energy) or out['certain'] or count > 0
    for name, (near, far) in routes.items():                                # from SG-I/L's root (the default) in CO
        p, guess = near.il.nocc - 1, homo[name]                             # and from cycle 1's
        a = near.quasiparticle(p, None if name == 'CO/STO-3G' else guess)[0]
        b = far.quasiparticle(p, guess)[0]
        off.append(abs(a.energy - b.energy))
        off_z.append(abs(a.weight - b.weight))
        if name == 'CO/STO-3G':
            with mock.patch.object(occupied_contour, 'newton_root', early_end()):
                again = abs(near.quasiparticle(p, a.energy)[0].energy - b.energy)
    (near, far), out, looks = routes['H2O/STO-3G'], {}, []                  # O 1s by SG-Gamma/W, its start from SG-I/L
    a = near.quasiparticle(0, reach=0.4, out=out)[0]
    b = far.quasiparticle(0, a.energy + 1e-3)[0]
    off.append(abs(a.energy - b.energy))
    off_z.append(abs(a.weight - b.weight))
    wrong += not out['certain'] or np.isfinite(near.quasiparticle(0)[0].energy)
    got, count = near.quasiparticle(0, a.energy, stop=lambda: looks.append(1) or len(looks) > 1)
    wrong += np.isfinite(got.energy) or len(looks) != 2                     # told to stop at its second evaluation
    wrong += np.isfinite(near.quasiparticle(0, reach=0.4, out=out, stop=lambda: True)[0].energy) or out['certain']
    wrong += np.isfinite(near.quasiparticle(0, near.il.mu + 0.1)[0].energy)     # from a point whose poles are not held
    return check(np.max([*off, again]) < ROOT_TOL and np.max(off_z) < Z_TOL and not wrong and none > 1,
                 f'{len(off)} quasiparticles, those of SG-I/L certain, = those with all poles, and none at the {none} '
                 'levels that have none within reach', f'{np.max([*off, again]):.1e} Ha, Z {np.max(off_z):.1e}, '
                 f'{np.median(evals):.0f} evaluations, {wrong} wrong')


def check_files(starts, cycles):
    """9. Passes shared through files."""
    start, il = starts['CO/STO-3G'], cycles['CO/STO-3G']
    alone, p, out = OccupiedContour.from_cycle(il, 'none'), il.nocc - 1, {}

    def values(route):
        """The numbers of the orbital's window, taken now."""
        route.window(p)
        part = route._windows[p][0]
        return np.concatenate([part.residues, part.coef])

    def share(folder, rank=0, size=1, workers=1, il=il, change=None, **kw):
        """values() of a new route C on il whose files lie in folder, changed by `change` before."""
        route = OccupiedContour.from_cycle(il, **{'rescreening': 'none', **kw})
        route.files = RowFiles(folder, rank, size, wait=0.05)
        if change is not None:
            change(route)
        saved, il.workers = il.workers, workers
        try:
            return values(route)
        finally:
            il.workers = saved

    def other_choice(route):
        """A cycle in which rounding has made one pole bright or dark that is not so in the other processes."""
        route.il = copy.copy(il)
        route.il.bright = il.bright.copy()
        at = np.argmin(np.abs(il.E.real - route.level(p)))
        route.il.bright[at] = not il.bright[at]

    def refuses(folder, **kw):
        return refused(lambda: share(folder, **kw), why='belong to another calculation')
    whole, count = values(alone), len(alone.nu)
    with tempfile.TemporaryDirectory() as folder, blas_single_threaded(min_threads=1):
        if fork_available():
            got = task_array(True, (2, len(whole)))

            def process(rank):                                              # process 0 decides, though it is late
                got[rank] = share(folder, rank, 2, change=other_choice if rank else lambda route: time.sleep(0.3))
            each_task(process, 2, 2)
            out['two processes'] = all(np.array_equal(x, whole) for x in got)
        else:
            share(folder)
        files, places = sorted(os.listdir(folder)), []
        for name in files[5:12]:
            os.remove(os.path.join(folder, name))
        before = {name: os.stat(os.path.join(folder, name)).st_mtime_ns for name in os.listdir(folder)}
        out['a run that goes on'] = np.array_equal(share(folder, workers=3), whole)
        alone.files = RowFiles(folder)
        out['its files handed on'] = alone.with_rescreening('none').files is alone.files
        after = {name: os.stat(os.path.join(folder, name)).st_mtime_ns for name in os.listdir(folder)}
        out['only the missing rows'] = (sorted(after) == files and len(files) == count + 1 and 'window' in files[-1]
                                        and all(after[name] == t for name, t in before.items()))
        out['one more or less bright pole'] = np.array_equal(share(folder, change=other_choice), whole)
        lower = OccupiedCycle(start, floor=-1.5)
        out['a cycle with a floor'] = len(lower.E) < len(il.E) and rel(
            share(folder, il=lower, grid=(alone.nu, alone.wt)), whole) < SUM_TOL
        near = Start(start.kind, start.e, start.mu, start.nocc, 1.0001 * start.B, start.B_hf, start.spin, 'CO',
                     start.irreps)
        changes = {'another grid': dict(grid=(1.01 * alone.nu, alone.wt)),
                   'other Coulomb factors': dict(il=OccupiedCycle(near), grid=(alone.nu, alone.wt))}
        for name, kw in changes.items():
            out[f'files of {name} refused'] = refuses(folder, **kw)
            os.remove(os.path.join(folder, files[-1]))                      # without the choice of the window the rows
            out[f'rows of {name} refused'] = refuses(folder, **kw)          # themselves show it
            os.remove(os.path.join(folder, files[-1]))
            share(folder)

        def save(file, x, save=np.save):
            places.append(os.path.basename(file.name))
            save(file, x)
        for name in files[3:5]:
            os.remove(os.path.join(folder, name))
        with mock.patch.object(np, 'save', save):
            share(folder)
        out['no row under its name before it is whole'] = len(places) == 2 and not set(places) & set(files)
        np.save(os.path.join(folder, files[3]), np.zeros(7))
        out['a row of another length refused'] = refused(lambda: share(folder), why='different lengths')
        held, late = set(os.listdir(folder)), os.path.join(folder, 'late')
        timer = threading.Timer(0.3, lambda: open(late, 'w').close())
        timer.start()
        there = os.path.exists(RowFiles.wait_for(late, wait=0.05))
        timer.join()
        out['one that comes late is waited for'] = there and set(os.listdir(folder)) == held | {'late'}
    with tempfile.TemporaryDirectory() as folder:
        share(folder, rescreening='resummed')
        for what in ('files', 'rows'):
            out[f'{what} of another dchi refused'] = refuses(
                folder, rescreening='resummed', change=lambda x: setattr(x, 'M_nodes', 1.0001 * x.M_nodes))
            os.remove(os.path.join(folder, sorted(os.listdir(folder))[-1]))
    return check(all(out.values()), f'a pass over {count} nodes through files (CO/STO-3G): ' + ', '.join(out),
                 ', '.join(k for k, x in out.items() if not x) or 'all')


def check_workers(starts):
    """10. Forked workers."""
    start, got = starts['BF/6-31G'], []
    with blas_single_threaded(min_threads=1):
        for workers in (1, 2):
            route = OccupiedContour(start, rescreening='none', floor=-1.5, workers=workers)
            route.window(route.il.nocc - 1)
            part = route._windows[route.il.nocc - 1][0]
            got.append([part.poles, part.residues, part.coef, route.il.density1(), route.il.E]
                       + [y for x in route.il.poles if x is not None for y in (x.R, x.LT, x.R_im, x.LT_im)])
    same = len(got[0]) == len(got[1]) and all(np.array_equal(a, b) for a, b in zip(*got))
    fork = '' if fork_available() else ' (no fork here)'
    return check(same, f'BF/6-31G: two forked workers = one, bitwise{fork}, for the poles, their vectors and a window',
                 f'{len(got[0])} arrays')


def run():
    warnings.simplefilter('ignore')
    warnings.simplefilter('error', np.exceptions.ComplexWarning)
    t0 = time.time()
    starts = {'H2O/STO-3G': start_from_mf(rhf(*H2O), 'H2O')} | {name: start_of(name) for name in MOLECULES}
    starts['C2/STO-3G, one block'] = start_of('C2/STO-3G', irreps=False)
    full = {name: SGILCycle2(start) for name, start in starts.items()}
    cycles = {name: OccupiedCycle(start) for name, start in starts.items()}
    routes = {}
    for name in ('CO/STO-3G', 'H2O/STO-3G', 'C2/STO-3G'):
        far = SGGWContour.from_cycle(full[name])
        routes[name] = OccupiedContour.from_cycle(cycles[name], grid=(far.nu, far.wt)), far
    print(f'    the cycles {time.time() - t0:.1f} s')
    ok = True
    for part in ((check_poles, starts, full), (check_chi, cycles, full), (check_refusals, starts, cycles),
                 (check_lines, starts, cycles, full), (check_places, cycles, full), (check_route, routes),
                 (check_window, starts, full, routes), (check_search,), (check_roots, starts, full, routes),
                 (check_files, starts, cycles), (check_workers, starts)):
        t = time.time()
        ok &= part[0](*part[1:])
        print(f'    {part[0].__name__} {time.time() - t:.1f} s')
    print(f'{time.time() - t0:.1f} s')
    print('ALL PASSED' if ok else 'FAILURES DETECTED')
    return ok


def test_hedin_closed_forms_occupied():
    assert run()


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
