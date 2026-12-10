"""Closed forms of the Hedin cycles, milestone 3, step 5: the value of a self-energy diagram on the start line, at the
inverse temperature beta by divided differences of the exponential (`closed_forms.diagrams.evaluator`) and at T = 0 by
time orderings (`closed_forms.diagrams.orderings`).

Symbols. Sigma_pq(z) is a diagram's matrix in the start's orbitals p, q at the complex frequency z (an absolute
energy), eps_p and f_p are the start's levels and occupations, mu its chemical potential (mid-gap), gap its HOMO-LUMO
gap, nu_n = (2n + 1) pi / beta the Matsubara frequencies, (pq|rs) the integrals of the interaction v, e(x) =
exp(-beta x) and e[x_0..x_k] its divided differences. i, j are occupied orbitals and a, b empty ones at T = 0. The
diagrams are those of the exact self-energy (`exact.sigma_diagrams`) from the (HF) and (H) starts. H2/STO-3G and linear
H4/STO-3G have their atoms 1.4 bohr apart and N2/STO-3G its atoms 2.074 bohr apart (1.098 angstrom), each on pyscf's
RHF at conv_tol 1e-13, as in the other closed-forms tests. The checks:

1. e[x_0..x_k] (`evaluator.exp_dd`) against the explicit sum sum_i e(x_i) / prod_(j != i) (x_i - x_j) in mpmath at
   250 digits (coincident points split by 1e-40), over 1 to 5 points in clusters whose spreads lie on both sides of the
   switch from the recurrence to the Taylor series (CLOSED_FORMS_EXP_CLUSTER / beta), at beta = 1, 50 and 1000.
2. Known self-energies. The Fock diagram from (H) is -sum_i (pi|iq). The two diagrams at v^2 from (HF) sum to the
   textbook second-order self-energy sum_iab (pa|ib)[2(qa|ib) - (qb|ia)] / (z + eps_i - eps_a - eps_b) + sum_ija
   (pi|ja)[2(qi|ja) - (qj|ia)] / (z + eps_a - eps_i - eps_j) by both paths (the evaluator at beta gap = 200) on H2,
   H4 and N2/STO-3G (degenerate pi and pi* levels), and at beta = 3 to its finite-temperature form sum_abc
   (pa|cb)[2(qa|cb) - (qb|ca)] [(1 - f_a)(1 - f_b) f_c + f_a f_b (1 - f_c)] / (z - eps_a - eps_b + eps_c), the sum over
   every orbital, at points off the imaginary axis on H2 and H4.
3. The two paths diagram by diagram, the evaluator at beta gap = 200 and the orderings at T = 0, every diagram through
   v^4 on H2 and H4 and through v^3 on N2, from both starts, at three Matsubara points and three points off the axis
   (TEST_PLAN's Tier 1 row, 1e-12). They share only the reading of the graph (`evaluator.Structure`), which check 2
   pins at v^1 and v^2.
4. Brute-force quadrature over the imaginary times (Gauss-Legendre rules of 48 points on the pieces between the times
   already fixed) against the evaluator at small beta, every diagram through v^3 from both starts, on H2 at beta = 3
   (beta gap 3.7 from (HF)) and on the Hubbard dimer (t = 1, U = 2, site energies 0 and 0.3) at beta = 5.
5. Symmetries on H4: the reversal of a diagram (`graph.reverse`) transposes Sigma, Sigma_rev(d),pq = Sigma_d,qp, and
   Sigma(z*) = Sigma(z)*, through v^4 at T = 0 and through v^3 at beta gap = 200.
6. Large beta: the evaluator against the orderings at beta gap = 1e3 and 1e5 through v^3 on H4 (HF), with overflow,
   invalid values and division by zero raised.
7. sigma_sum on a graph.Sum with coefficients, and the refusals (three slots, a probe line, a point with the wrong
   lines, a point without an interaction line, beta <= 0, frequencies of two dimensions).

The step's scripts (hedin_closed_forms_2026-12/m3_dev/step5) hold the same checks with more point sets (1386 sets of
1 to 7 points in check 1, 7 points at 1.3e-13) and the scan over beta gap from 20 to 1e5, where the paths differ by
about 2 beta exp(-beta gap / 2) below beta gap = 100 (the finite temperature's terms where a cut energy vanishes).

Measured on one thread (16 s with the imports, 0.18 GB):

| check | measured | bar |
|---|---|---|
| 1. e[x_0..x_k] against mpmath | 540 sets of 1 to 5 points, below 2.3e-14 | 1e-13 |
| 2. Fock, textbook Sigma^(2), its finite-temperature form | 7.1e-16, 1.9e-15, 8.3e-16 | 1e-13 |
| 3. the paths through v^4 on H2 and H4, through v^3 on N2 | 2.0e-14, 6.2e-14, 3.0e-15 | 1e-12 |
| 4. quadrature on H2 at beta = 3 and the dimer at beta = 5 | 5.9e-14, 3.1e-14 | 1e-12 |
| 5. reversal and reality on H4 | 1.1e-13, 0 | 1e-12 |
| 6. beta gap = 1e3 and 1e5 | 3.5e-15 | 1e-12 |
| 7. sigma_sum, refusals | 8.9e-17, all refused | 1e-12 |
"""
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import mpmath
import numpy as np
from numpy.polynomial.legendre import leggauss
from pyscf import gto, scf
from scipy.special import expit

from test_hedin_cycles_matsubara import check
from src.SingleReference.HedinCycles.closed_forms.diagrams import evaluator, orderings
from src.SingleReference.HedinCycles.closed_forms.diagrams.evaluator import Structure, exp_dd
from src.SingleReference.HedinCycles.closed_forms.diagrams.exact import sigma_diagrams
from src.SingleReference.HedinCycles.closed_forms.diagrams.graph import PROBE, Sum, reverse
from src.SingleReference.HedinCycles.closed_forms.start import Start
from src.SingleReference.HedinCycles.matsubara.systems import from_pyscf, hubbard_dimer

#: the bars of the checks
DD_TOL = 1e-13
KNOWN_TOL = 1e-13
PATHS_TOL = 1e-12
QUADRATURE_TOL = 1e-12
SYMMETRY_TOL = 1e-12
#: beta gap of the evaluator where it stands for T = 0 (its thermal terms below 1e-40)
BETA_GAP = 200.0
#: Gauss-Legendre points per piece in check 4
NODES = 48


def molecule(atom, basis):
    """pyscf's RHF of a geometry in bohr, converged tightly, as a System."""
    mf = scf.RHF(gto.M(atom=atom, basis=basis, unit='Bohr', verbose=0))
    mf.conv_tol, mf.conv_tol_grad = 1e-13, 1e-10
    return from_pyscf(mf.run(), name=atom, spin_adapted=True)


def systems():
    return {'H2/STO-3G': molecule('H 0 0 0; H 0 0 1.4', 'sto-3g'),
            'H4/STO-3G': molecule('H 0 0 0; H 0 0 1.4; H 0 0 2.8; H 0 0 4.2', 'sto-3g'),
            'N2/STO-3G': molecule('N 0 0 0; N 0 0 2.074', 'sto-3g')}


def points(start, beta):
    """Three Matsubara points and three off the axis, as absolute energies."""
    nu = (2 * np.arange(3) + 1) * np.pi / beta
    return np.concatenate([start.mu + 1j * nu, start.mu + np.array([0.3 + 0.2j, -0.4 + 0.05j, 1.1 + 0.5j])])


def diagrams(order, kind):
    return list(sigma_diagrams(order, kind).terms)


def relative(a, b):
    return np.abs(a - b).max() / max(np.abs(b).max(), 1e-300)


def check_divided_differences():
    mpmath.mp.dps = 250
    rng = np.random.default_rng(5)
    worst, count = 0.0, 0
    for beta in (1.0, 50.0, 1000.0):
        for npts in range(1, 6):
            for spread in (0.0, 1e-14, 1e-9, 1e-5, 1e-2, 0.5, 1.9, 2.1, 3.0):
                for _ in range(4):
                    ncl = rng.integers(1, 4)
                    centres = rng.uniform(0, 30 / beta, ncl)
                    x = np.array([centres[rng.integers(ncl)] + spread / beta * rng.uniform(-1, 1) for _ in range(npts)])
                    x = x - min(0.0, x.min())
                    if rng.uniform() < 0.3:
                        x[rng.integers(npts)] = x[rng.integers(npts)]
                    split, seen = [], {}
                    for p in x:
                        split.append(mpmath.mpf(float(p)) + seen.get(p, 0) * mpmath.mpf('1e-40'))
                        seen[p] = seen.get(p, 0) + 1
                    ref = mpmath.fsum(mpmath.exp(-beta * p) / mpmath.fprod(p - q for j, q in enumerate(split) if j != i)
                                      for i, p in enumerate(split))
                    worst = max(worst, float(abs(mpmath.mpf(float(exp_dd(list(x), beta))) - ref) / abs(ref)))
                    count += 1
    return check(worst < DD_TOL, '1. e[x_0..x_k] against mpmath at 250 digits',
                 f'{count} sets of 1 to 5 points, worst {worst:.1e} relative')


def textbook(start, z):
    e, no = start.e, start.nocc
    g = start.eri(hf=True)
    o, v = slice(0, no), slice(no, len(e))
    gp, gh = g[:, v, o, v], g[:, o, o, v]
    out = np.zeros((len(z), len(e), len(e)), dtype=complex)
    for k, w in enumerate(z):
        d1 = 1 / (w + e[o][:, None, None] - e[v][None, :, None] - e[v][None, None, :])
        d2 = 1 / (w + e[v][:, None, None] - e[o][None, :, None] - e[o][None, None, :])
        out[k] = (2 * np.einsum('paib,qaib,iab->pq', gp, gp, d1) - np.einsum('paib,qbia,iab->pq', gp, gp, d1)
                  + 2 * np.einsum('pija,qija,aij->pq', gh, gh, d2) - np.einsum('pija,qjia,aij->pq', gh, gh, d2))
    return out


def thermal_second_order(start, z, beta):
    e, f, g = start.e, start.occupations(beta), start.eri(hf=True)
    occ = ((1 - f)[:, None, None] * (1 - f)[None, :, None] * f[None, None, :]
           + f[:, None, None] * f[None, :, None] * (1 - f)[None, None, :])
    out = np.zeros((len(z), len(e), len(e)), dtype=complex)
    for k, w in enumerate(z):
        den = occ / (w - e[:, None, None] - e[None, :, None] + e[None, None, :])
        out[k] = 2 * np.einsum('pacb,qacb,abc->pq', g, g, den) - np.einsum('pacb,qbca,abc->pq', g, g, den)
    return out


def check_known(mols):
    worst = {'fock': 0.0, 'textbook': 0.0, 'thermal': 0.0}
    for name, system in mols.items():
        hf = Start.from_system(system, 'HF')
        beta = BETA_GAP / hf.gap
        z = points(hf, beta)
        ref = textbook(hf, z)
        second = diagrams(2, 'HF')
        worst['textbook'] = max(worst['textbook'], relative(orderings.sigma_sum(second, hf, z), ref),
                                relative(evaluator.sigma_sum(second, hf, z, beta), ref))
        h = Start.from_system(system, 'H')
        (d,) = diagrams(1, 'H')
        zh = points(h, BETA_GAP / h.gap)
        fock = np.broadcast_to(-np.einsum('piiq->pq', h.eri(hf=True)[:, :h.nocc, :h.nocc, :]), (len(zh), h.N, h.N))
        worst['fock'] = max(worst['fock'], relative(orderings.sigma(d, h, zh), fock),
                            relative(evaluator.sigma(d, h, zh, BETA_GAP / h.gap), fock))
        if name != 'N2/STO-3G':
            zt = hf.mu + np.array([0.3 + 0.2j, -0.4 + 0.05j, 1.1 + 0.5j, 0.05 + 2j])
            worst['thermal'] = max(worst['thermal'], relative(evaluator.sigma_sum(second, hf, zt, 3.0),
                                                              thermal_second_order(hf, zt, 3.0)))
    ok = check(worst['fock'] < KNOWN_TOL, '2. the Fock diagram from (H) = -sum_i (pi|iq), both paths',
               f"{worst['fock']:.1e} relative")
    ok &= check(worst['textbook'] < KNOWN_TOL, '2. v^2 from (HF) = the textbook Sigma^(2) on H2, H4 and N2, both paths',
                f"{worst['textbook']:.1e} relative")
    ok &= check(worst['thermal'] < KNOWN_TOL, '2. v^2 from (HF) at beta = 3 = its finite-temperature form off the axis',
                f"{worst['thermal']:.1e} relative")
    return ok


def check_paths(mols):
    ok = True
    for name, system in mols.items():
        top = 3 if name == 'N2/STO-3G' else 4
        for kind in ('HF', 'H'):
            start = Start.from_system(system, kind)
            beta = BETA_GAP / start.gap
            z = points(start, beta)
            worst, count = 0.0, 0
            for order in range(1, top + 1):
                for d in diagrams(order, kind):
                    worst = max(worst, relative(evaluator.sigma(d, start, z, beta), orderings.sigma(d, start, z)))
                    count += 1
            ok &= check(worst < PATHS_TOL, f'3. {name} ({kind}): evaluator at beta gap = 200 = orderings at T = 0, '
                        f'every diagram through v^{top}', f'{count} diagrams, worst {worst:.1e} relative')
    return ok


def quadrature(d, start, beta, nus):
    """Sigma_d at i nu_n + mu by Gauss-Legendre rules over the free times, each split at the times already fixed."""
    S = Structure(d)
    x = np.asarray(start.x)
    free = [v for v in range(S.order) if v != S.v2]
    nodes, weights = leggauss(NODES)
    grid = [((), 1.0)]
    for _ in free:
        grid = [(ts + (lo + (hi - lo) * (u + 1) / 2,), wt * w * (hi - lo) / 2)
                for ts, wt in grid
                for lo, hi in zip(sorted(set((0.0, beta) + ts))[:-1], sorted(set((0.0, beta) + ts))[1:])
                for u, w in zip(nodes, weights)]
    times = np.zeros((len(grid), S.order))
    for k, (ts, _) in enumerate(grid):
        times[k, free] = ts
    wts = np.array([wt for _, wt in grid])
    phase = np.ones((len(nus), len(grid))) if S.v1 == S.v2 else np.exp(1j * np.outer(nus, times[:, S.v1]))
    factors = []
    for head, tail in S.lines:
        if head == tail:
            factors.append(np.broadcast_to(expit(-beta * x), (len(grid), len(x))))
            continue
        t = (times[:, head] - times[:, tail])[:, None]
        factors.append(np.where(t > 0, -expit(beta * x), expit(-beta * x)) * np.exp(-x * t))
    letters = 'abcdefghijklm'[:len(S.lines)]
    T = np.einsum('zk,' + ','.join('k' + c for c in letters) + '->z' + letters, phase * wts, *factors, optimize=True)
    return S.prefactor(start.spin) * S.contract(T, [start.eri(hf=True)] * S.order)


def check_quadrature(mols):
    ok = True
    for name, system, beta in (('H2/STO-3G', mols['H2/STO-3G'], 3.0),
                               ('the dimer', hubbard_dimer(1.0, 2.0, eps=(0.0, 0.3), spin_adapted=True), 5.0)):
        worst, count = 0.0, 0
        for kind in ('HF', 'H'):
            start = Start.from_system(system, kind)
            nus = (2 * np.arange(3) + 1) * np.pi / beta
            for order in (1, 2, 3):
                for d in diagrams(order, kind):
                    worst = max(worst, relative(evaluator.sigma(d, start, start.mu + 1j * nus, beta),
                                                quadrature(d, start, beta, nus)))
                    count += 1
        ok &= check(worst < QUADRATURE_TOL, f'4. {name} at beta = {beta:g}: the evaluator = quadrature over the times',
                    f'{count} diagrams through v^3 from both starts, worst {worst:.1e} relative')
    return ok


def check_symmetries(mols):
    worst = {'reversal': 0.0, 'reality': 0.0}
    for kind in ('HF', 'H'):
        start = Start.from_system(mols['H4/STO-3G'], kind)
        beta = BETA_GAP / start.gap
        z = points(start, beta)
        for order in (1, 2, 3, 4):
            paths = [lambda d, w: orderings.sigma(d, start, w)]
            if order <= 3:
                paths.append(lambda d, w: evaluator.sigma(d, start, w, beta))
            for d in diagrams(order, kind):
                for path in paths:
                    s = path(d, z)
                    worst['reversal'] = max(worst['reversal'], relative(path(reverse(d), z), s.transpose(0, 2, 1)))
                    worst['reality'] = max(worst['reality'], relative(path(d, z.conj()), s.conj()))
    ok = check(worst['reversal'] < SYMMETRY_TOL, '5. H4: Sigma of the reversed diagram = the transpose',
               f"{worst['reversal']:.1e} relative")
    ok &= check(worst['reality'] < SYMMETRY_TOL, '5. H4: Sigma(z*) = Sigma(z)*', f"{worst['reality']:.1e} relative")
    return ok


def check_large_beta(mols):
    start = Start.from_system(mols['H4/STO-3G'], 'HF')
    worst = 0.0
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        for bg in (1e3, 1e5):
            beta = bg / start.gap
            z = points(start, beta)
            for order in (1, 2, 3):
                for d in diagrams(order, 'HF'):
                    worst = max(worst, relative(evaluator.sigma(d, start, z, beta), orderings.sigma(d, start, z)))
    return check(worst < PATHS_TOL, '6. H4 (HF): the evaluator at beta gap = 1e3 and 1e5 = orderings, without overflow',
                 f'{worst:.1e} relative')


def refused(f):
    try:
        f()
    except ValueError:
        return True
    return False


def check_sums_and_refusals(mols):
    start = Start.from_system(mols['H4/STO-3G'], 'HF')
    beta = BETA_GAP / start.gap
    z = points(start, beta)
    d1, d2 = diagrams(2, 'HF')
    combo = Sum(2, {d1: 2, d2: -1})
    want = 2 * evaluator.sigma(d1, start, z, beta) - evaluator.sigma(d2, start, z, beta)
    summed = max(relative(evaluator.sigma_sum(combo, start, z, beta), want),
                 relative(orderings.sigma_sum(combo, start, z), want))
    ok = check(summed < PATHS_TOL, '7. sigma_sum on a Sum with coefficients 2 and -1, both paths', f'{summed:.1e}')
    (fock,) = diagrams(1, 'H')
    cases = {
        'three slots': lambda: Structure((4, (0, 1, 2), ((0, 1, 0), (2, 3, 0)), ((0, 2), (1, 3)))),
        'a probe line': lambda: Structure((2, (0, 1), ((0, 1, PROBE),), ((0, 1),))),
        'a point with the wrong lines': lambda: Structure((2, (0, 1), ((0, 1, 0), (1, 0, 0)), ((0, 1),))),
        'a point without an interaction line': lambda: Structure((2, (0, 1), ((0, 1, 0),), ())),
        'beta = 0': lambda: evaluator.sigma(fock, start, z, 0.0),
        'frequencies of two dimensions': lambda: evaluator.sigma(fock, start, z.reshape(2, 3), beta),
        'frequencies of two dimensions at T = 0': lambda: orderings.sigma(fock, start, z.reshape(2, 3)),
    }
    taken = [name for name, f in cases.items() if not refused(f)]
    ok &= check(not taken, '7. refusals', f'taken {taken}')
    return ok


def run():
    t0 = time.time()
    mols = systems()
    ok = check_divided_differences()
    for f in (check_known, check_paths, check_quadrature, check_symmetries, check_large_beta, check_sums_and_refusals):
        t1 = time.time()
        ok &= f(mols)
        print(f'   {f.__name__}: {time.time() - t1:.1f} s')
    print(f'{time.time() - t0:.1f} s')
    print('ALL PASSED' if ok else 'FAILURES DETECTED')
    return ok


def test_hedin_closed_forms_evaluator():
    assert run()


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
