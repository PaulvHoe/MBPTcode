"""The Hartree term on the linearized density, run_cycles(..., hartree='linearized') (milestone 3, fast).

The Dyson lines of the cycles keep the start's chemical potential and need not hold the electron count: from
'H' the cycle-1 line of H2/STO-3G holds +0.019 electrons too many, cycle 2's Hartree term carries them, and two
molecules R apart feel each other's as dN / R. A chemical potential cannot remove them (the extra charge sits
in satellite weight of the empty orbitals below mu: inside the gap the count of the line does not move, and a
level shift against the fixed Sigma^(1) reaches 2 electrons only at -0.43 Ha). The option builds the Hartree
term of cycle n >= 2 on the linearized density, the start's density plus its first-order response to
Sigma^(n-1) - Sigma^(0). On H2/STO-3G:

1. The density holds the count: its trace moves by below 1e-9 at beta = 80 / Ha (measured 1e-11, the thermal
   response of the start's levels gives 1.9e-5 at beta = 40), where the line's moves by +0.019 (above 1e-2).
2. Size consistency without any correction: two H2 50 bohr apart (beta = 40 / Ha), SG-I/L from 'H' at cycle 2
   on one molecule equals the single molecule's to below 1e-6 (measured 2.7e-7), against above 1e-4 with the
   line (measured 3.8e-4).
3. Cycle 2 keeps its order of exactness: from 'H' the error against exact diagonalization (the Frobenius norm
   of [G^(2)]^-1 - [G_exact]^-1 at the four lowest frequencies, beta = 72 / Ha, the default box, a boson grid of
   m_boson = 256) scales as lambda^3 for SG-I/L and SG-Gamma/W (extrapolated slopes 2 s_2 - s_1 measured 3.02 and
   3.00). At m_boson = 128 the boson grid's cut left a lambda^2 part in SG-I/L's error, 3.4 % of it at
   lambda = 0.025 by the coefficients of tests/coupling_orders.py (0.42 % at 256), and the slopes 3.06 and 3.01.
4. The option changes cycle 2 at lambda^3 from 'H' and lambda^5 from 'HF' (the Frobenius norm of the difference
   of the two Sigma^(2) at the four lowest frequencies, extrapolated slopes measured 3.00 and 5.00), with lambda
   the scale of the two-electron integrals (v -> lambda v), and cycle 1 not at all: its Hartree term is the
   start's in both runs, and its self-energy agrees to rounding (below 1e-12, measured 0).
5. With hartree='line' the source of each Hartree term is the previous line itself, and the refusals: an
   unknown hartree, lag=False with 'linearized' (its tangent is not written), and a backend without
   linearized_line (the 0-D one).
6. Both Hartree terms from one run: at cycle 2 the two runs differ only in the static Hartree term, so
   other_hartree turns a two-cycle run into the other one. Against the second run, both ways, for every scheme
   from both starts on H2/STO-3G in spatial orbitals (beta = 20 / Ha): Sigma^(2) and G^(2) at the four lowest
   frequencies and the cycle-2 Hartree charge to 1e-12 (measured 5.1e-15), and the numerical flags, names and
   messages, equal to the second run's (its own Dyson line raises 'hedin_line_near_mu' from 'H' at this beta, with
   its own message) in a list that is not the source run's. Before other_hartree rebuilt them (2026-12-01) it
   returned the source run's list itself, and the 8 cases from 'H' differed. Refused: a one-cycle run, and
   lag=False, whose vertex holds the Hartree term of G^(1).
7. The linearized density's change from the start's is the derivative of the density of the Dyson line of s dSigma
   with respect to s at s = 0, with dSigma = Sigma^(1) - Sigma^(0) of SG-I/L from 'HF' on H2/6-31G in spatial
   orbitals (beta = 20 / Ha). There each irrep holds two orbitals, so that G^(0) dSigma G^(0) and its factors in
   another order differ (by 3.7e-3 in the density, 39 % of the change's largest element), where in STO-3G every
   matrix is diagonal and checks 1 to 6 cannot tell them apart. A central difference with s = 0.01 agrees to below
   1e-8 (measured 3.8e-10, and 3.8e-12 with s = 0.001).

Run: python tests/test_hedin_cycles_hartree_option.py (16 s), or under pytest.
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import numpy as np
from pyscf import gto, scf

import test_hedin_cycles_size_consistency as sc
from test_hedin_cycles_dimer import exact_inverse
from test_hedin_cycles_matsubara import check, h2
from test_hedin_cycles_tier2 import LAMBDAS, NAMES
from src.SingleReference.HedinCycles import other_hartree, run_cycles, zero_d
from src.SingleReference.HedinCycles.matsubara.backend import MatsubaraBackend, SelfEnergy
from src.SingleReference.HedinCycles.matsubara.grids import Grids
from src.SingleReference.HedinCycles.matsubara.systems import from_pyscf

COLD = Grids(beta=80.0, n_fermion=128, n_vertex=8, m_boson=128, m_vertex=8)
#: check 3's grids, the default box at beta = 72 / Ha with a boson grid of 256: at m_boson = 128 its cut leaves a
#: lambda^2 part in SG-I/L's error, 3.4 % of it at lambda = 0.025 by the coefficients of tests/coupling_orders.py,
#: which falls 8 times per doubling of m_boson (0.42 % at 256)
EXACT = Grids(beta=72.0, n_fermion=128, n_vertex=16, m_boson=256, m_vertex=16)
SMALL = Grids(beta=20.0, n_fermion=32, n_vertex=8, m_boson=32, m_vertex=4)
#: the extrapolated slope may miss its power by this much (measured within 0.06)
SLOPE_TOL = 0.15
#: other_hartree against the second run: Sigma^(2) and G^(2) at the four lowest frequencies and the cycle-2 Hartree
#: charge (measured 5.1e-15 over the 16 cases)
OTHER_HARTREE_TOL = 1e-12
#: check 7: the step s of the central difference, and how far it may lie from the linearized density's change
#: (measured 3.8e-10, falling as s^2)
DENSITY_STEP, DENSITY_TOL = 0.01, 1e-8
NN = np.arange(4)


def slopes(v):
    s1, s2 = np.log2(v[0] / v[1]), np.log2(v[1] / v[2])
    return s1, s2, 2 * s2 - s1


def check_count():
    alg = MatsubaraBackend(h2(), 'H', COLD)
    by_line = run_cycles(alg, 'sg_il', 'H', 2)
    line = by_line.diagnostics
    lin = run_cycles(alg, 'sg_il', 'H', 2, hartree='linearized').diagnostics
    ok = check(abs(lin[2]['hartree_charge']) < 1e-9 and line[2]['hartree_charge'] > 1e-2,
               '(H) the linearized density holds the electron count, the cycle-1 line does not',
               f"{lin[2]['hartree_charge']:+.1e} against {line[2]['hartree_charge']:+.4f}")
    same = by_line.hartree_lines[2] is by_line.lines[1]
    ok &= check(same and abs(line[2]['hartree_charge'] - line[1]['excess_charge']) < 1e-14,
                "(H) with hartree='line' the Hartree term of cycle 2 is built on G^(1) itself",
                f"the same object: {same}, charges {line[2]['hartree_charge']:+.6f} and {line[1]['excess_charge']:+.6f}")
    return ok


def check_size_consistency():
    single, pair, A, B, _ = sc.systems(50.0)
    out = {}
    for hartree in ('line', 'linearized'):
        a1, a2 = MatsubaraBackend(single, 'H', sc.GRIDS), MatsubaraBackend(pair, 'H', sc.GRIDS)
        h1, h2_ = run_cycles(a1, 'sg_il', 'H', 2, hartree=hartree), run_cycles(a2, 'sg_il', 'H', 2, hartree=hartree)
        i1 = np.linalg.inv(sc.in_system_basis(a1, h1.lines[2].at(NN)))
        i2 = np.linalg.inv(sc.in_system_basis(a2, h2_.lines[2].at(NN)))
        out[hartree] = np.abs(i2[:, A][:, :, A] - i1).max()
    return check(out['linearized'] < 1e-6 and out['line'] > 1e-4,
                 '(H) SG-I/L cycle 2 of two H2 50 bohr apart equals one H2\'s without correction',
                 f"{out['linearized']:.1e} with the linearized Hartree term, {out['line']:.1e} with the line's")


def check_exactness():
    ok, mol = True, h2()
    for scheme in ('sg_il', 'sg_gw'):
        err = []
        for lam in LAMBDAS:
            alg = MatsubaraBackend(mol.scaled(lam), 'H', EXACT)
            exact = np.array(exact_inverse(alg, 1j * EXACT.nu(NN) + alg.start.mu))
            h = run_cycles(alg, scheme, 'H', 2, hartree='linearized')
            err.append(np.linalg.norm(np.linalg.inv(h.lines[2].at(NN)) - exact))
        s1, s2, p = slopes(err)
        ok &= check(abs(p - 3) < SLOPE_TOL, f'(H) {NAMES[scheme]} cycle 2 with the linearized Hartree term is exact '
                    'through v^2', ', '.join(f'{e:.2e}' for e in err) + f', slopes {s1:.2f}, {s2:.2f}, '
                    f'extrapolated {p:.2f}')
    return ok


def check_change():
    ok, mol = True, h2()
    low = slice(SMALL.n_fermion, SMALL.n_fermion + 4)
    for start, power in (('H', 3), ('HF', 5)):
        d, first, sources = [], 0.0, True
        for lam in LAMBDAS:
            alg = MatsubaraBackend(mol.scaled(lam), start, SMALL)
            a = run_cycles(alg, 'sg_il', start, 2)
            b = run_cycles(alg, 'sg_il', start, 2, hartree='linearized')
            d.append(np.linalg.norm(b.sigmas[2].at_grid()[low] - a.sigmas[2].at_grid()[low]))
            first = max(first, np.abs(b.sigmas[1].at_grid() - a.sigmas[1].at_grid()).max())
            sources &= a.hartree_lines[1] is alg.line0 and b.hartree_lines[1] is alg.line0
        s1, s2, p = slopes(d)
        ok &= check(abs(p - power) < SLOPE_TOL and sources and first < 1e-12,
                    f'({start}) the option changes cycle 2 at lambda^{power} and cycle 1 not at all',
                    ', '.join(f'{x:.2e}' for x in d) + f', slopes {s1:.2f}, {s2:.2f}, extrapolated {p:.2f}; '
                    f'cycle 1 {first:.0e}')
    return ok


def refused(fn, text):
    try:
        fn()
    except (ValueError, TypeError) as err:
        return text in str(err)
    return False


def check_refusals():
    alg = MatsubaraBackend(h2(), 'H', SMALL)
    ok = check(refused(lambda: run_cycles(alg, 'sg_il', 'H', 2, hartree='density'), 'unknown hartree'),
               'an unknown hartree is refused')
    ok &= check(refused(lambda: run_cycles(alg, 'sg_gw', 'H', 2, lag=False, hartree='linearized'), 'lag=False'),
                "lag=False with hartree='linearized' is refused")
    ok &= check(refused(lambda: run_cycles(zero_d.ZeroDBackend(), 'sg_il', 'H', 2, hartree='linearized'),
                        'linearized_line'), "the 0-D backend refuses hartree='linearized'")
    return ok


def flag_list(hist):
    """The run's numerical flags as (name, message) pairs, in their order."""
    return [(f['flag'], f['message']) for f in hist.numerical_flags]


def check_other_hartree():
    """other_hartree turns a two-cycle run into the run with the other Hartree source, both ways, for every
    scheme from both starts: Sigma^(2) at the four lowest frequencies and the static parts, and G^(2) there, and
    the numerical flags (those of its own Dyson line, in a list of its own)."""
    worst, n_cases, low = 0.0, 0, slice(SMALL.n_fermion, SMALL.n_fermion + 4)
    differ, aliased, thermal = [], 0, 0
    mf = scf.RHF(gto.M(atom='H 0 0 0; H 0 0 0.74', basis='sto-3g', verbose=0)).run(conv_tol=1e-12)
    spatial = from_pyscf(mf, 'H2/STO-3G', spin_adapted=True)
    for start in ('H', 'HF'):
        alg = MatsubaraBackend(spatial, start, SMALL)
        for scheme in ('sg_il', 'sg_gw', 'cb_gw', 'cb_il'):
            runs = {h: run_cycles(alg, scheme, start, 2, hartree=h) for h in ('line', 'linearized')}
            for h, other in (('line', 'linearized'), ('linearized', 'line')):
                made = other_hartree(alg, runs[h])
                want = runs[other]
                worst = max(worst, np.abs(made.sigmas[2].at_grid()[low] - want.sigmas[2].at_grid()[low]).max(),
                            np.abs(made.lines[2].at(NN) - want.lines[2].at(NN)).max())
                worst = max(worst, abs(made.diagnostics[2]['hartree_charge'] - want.diagnostics[2]['hartree_charge']))
                n_cases += made.hartree == other
                if flag_list(made) != flag_list(want):
                    differ.append(f'{scheme} from {start!r}, {h} -> {other}')
                aliased += made.numerical_flags is runs[h].numerical_flags
                thermal += any(f['flag'] == 'hedin_line_near_mu' for f in want.numerical_flags)
    ok = check(worst < OTHER_HARTREE_TOL and n_cases == 16,
               'other_hartree gives the run with the other Hartree source, both ways, every scheme and start',
               f'{worst:.1e} at most over {n_cases} cases')
    ok &= check(not differ and not aliased and thermal > 0,
                "other_hartree's numerical flags are the second run's (its own Dyson line's), in a list of its own",
                f'{len(differ)} of 16 cases differ{": " + "; ".join(differ) if differ else ""}, {aliased} share the '
                f"source run's list, {thermal} second runs carry 'hedin_line_near_mu'")
    alg = MatsubaraBackend(spatial, 'HF', SMALL)
    one = run_cycles(alg, 'sg_il', 'HF', 1)
    unlagged = run_cycles(alg, 'sg_gw', 'HF', 2, lag=False)
    ok &= check(refused(lambda: other_hartree(alg, one), 'needs a run of two cycles')
                and refused(lambda: other_hartree(alg, unlagged), 'lag=False'),
                'other_hartree refuses a one-cycle run and a run with lag=False')
    return ok


def check_first_order():
    """The linearized density against a central difference of the Dyson line's, on matrices that do not commute."""
    mf = scf.RHF(gto.M(atom='H 0 0 0; H 0 0 0.74', basis='6-31g', verbose=0)).run(conv_tol=1e-12)
    alg = MatsubaraBackend(from_pyscf(mf, 'H2/6-31G', spin_adapted=True), 'HF', SMALL)
    h = run_cycles(alg, 'sg_il', 'HF', 1)
    d = h.sigmas[1] - h.sigmas[0]
    change = alg.linearized_line(d).density() - alg.line0.density()
    up, down = (alg.dyson(SelfEnergy(alg.ctx, s * d.static, s * d.dyn)).density()
                for s in (DENSITY_STEP, -DENSITY_STEP))
    off = np.abs((up - down) / (2 * DENSITY_STEP) - change).max()
    G = alg.line0.at(alg.grids.fermion_n)
    other = np.abs(((d.dyn @ G - G @ d.dyn) @ G).sum(axis=0)).max() / alg.grids.beta
    return check(off < DENSITY_TOL and other > 1e-3,
                 "the linearized density's change is the derivative of the Dyson line's density",
                 f'{off:.1e} apart, largest element {np.abs(change).max():.1e}, '
                 f'the factors in another order {other:.1e}')


def run():
    warnings.simplefilter('ignore')
    print('-- 1. the electron count')
    ok = check_count()
    print('\n-- 2. size consistency')
    ok &= check_size_consistency()
    print('\n-- 3. the order of exactness')
    ok &= check_exactness()
    print('\n-- 4. what the option changes')
    ok &= check_change()
    print('\n-- 5. refusals')
    ok &= check_refusals()
    print('\n-- 6. both Hartree terms from one run')
    ok &= check_other_hartree()
    print('\n-- 7. the linearized density is the first order of the line')
    ok &= check_first_order()
    print('\nALL PASSED' if ok else '\nFAILURES DETECTED')
    return ok


def test_hedin_cycles_hartree_option():
    assert run()


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
