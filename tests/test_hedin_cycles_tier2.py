"""TEST_PLAN's Tier 2 on small molecules: the order of exactness by coupling scaling (milestone 3, fast since the speed-ups of milestone 4).

The two-electron integrals are scaled, v -> lambda v (System.scaled), and the start is rerun at each lambda =
0.1, 0.05 and 0.025. ||X|| is the Frobenius norm of X over the four lowest Matsubara frequencies and all
orbitals of the run (the spatial orbitals of one spin block, 1/sqrt(2) of the spin-orbital norm). (The largest element is not smooth in lambda once the element that holds it changes: on H2/6-31G the
error of cycle 1 against exact diagonalization moves from (6,6) to (0,0) between lambda = 0.05 and 0.025, which
bends its slopes to 2.10 and 1.98.) s_1 and s_2 are the slopes of log ||X|| against log lambda between 0.1 and
0.05 and between 0.05 and 0.025. If ||X|| = C lambda^p (1 + a lambda + O(lambda^2)), then
s_i = p + a lambda_i / (2 ln 2) + O(lambda^2), with lambda_i the larger lambda of the pair, so that the
extrapolated slope 2 s_2 - s_1 equals p + O(lambda^2). No reference is needed:

1. Successive cycles: ||Sigma^(n) - Sigma^(n-1)|| scales as lambda^n from (H) and as lambda^(n+1) from (HF), for
   n = 1, 2 and every scheme, where Sigma^(0) is the start's static self-energy.
2. Scheme differences at cycle 2: from (H) every scheme's cycle 2 is exact through v^2, so two schemes differ
   from v^3 on and their difference scales as lambda^3. From (HF) every cycle 2 is exact through v^3 (the
   dimer's Tier 4), so the difference scales as lambda^4. The two cycle-based schemes are equal at cycle 2
   (Tier 1) and are not paired.
3. Cycle 3 of the SG schemes on H2/STO-3G (milestone 5), at lambda = 0.05, 0.025 and 0.0125: ||Sigma^(3) -
   Sigma^(2)|| scales as lambda^3 from (H) and lambda^4 from (HF) (measured 2.98 and 3.00, 4.00 and 4.00,
   extrapolated), and the two schemes differ at cycle 3 as lambda^4 and lambda^5 (s_2 = 3.93 and 4.97). From (HF)
   that difference is the lag's own effect (SG-Gamma/W without its lag minus with it, lambda^5) plus the routes' cut
   of the boson grid (SG-I/L minus SG-Gamma/W without its lag, equal but for truncation), which scales as lambda^3.
   Its coefficient falls 8.4 and 9.6 times from m_boson = 32 to 64 and 128 (the coefficient fits below, on
   lambda = 0.075 to 0.0125). At m_boson = 64 it holds 6.5 % of the difference at lambda = 0.0125 (37 % at 32, where
   s_2 read 4.80), so that on the test's grid the fit from lambda^3 reads 'lower 3'. At 128 that fit reads the
   order, with the cut at 0.7 % and 9 standard errors (s_2 = 4.96), while the fit from lambda^4, which has no
   lambda^3 term to take the cut, still reads 'unresolved'. SG-I/L's cycle-3 change from (H) carries a large
   lambda^4 part, about -4 lambda relative, so that at lambda = 0.1, 0.05 and 0.025 it extrapolates to 2.90.

Successive cycles are read from 2 s_2 - s_1. Scheme differences are read from s_2 alone, with a bar that still
separates their power from the one below. The boson grid's cut enters the (HF) differences one order early (check 3
and below). From (H), SG-I/L minus the cycle-based schemes has slopes 2.84 and 2.71, and 2 s_2 - s_1 = 2.59, but the
coefficient fits find no lambda^2 part above 1 % of it: fitted element by element from lambda^2 on lambda = 0.075 to
0.0125 (m_boson = 32), it reads the order, with c_2 at 0.13 % of the difference at lambda = 0.0125 and 3.7 standard
errors. Its slope between neighbouring lambda falls to 2.68 between lambda = 0.05 and 0.0375 and rises again to 2.86
between 0.0175 and 0.0125, where a lambda^2 part would bend it further down. On lambda = 0.075 to 0.0125 its norm is
C lambda^3 (1 + a lambda + b lambda^2) within 5e-4, with C = 1.29e-2, a = -9.9 and b = 57, and a lambda^2 term
fitted beside these three takes -0.45 % of the fitted norm at lambda = 0.0125, a sign that a norm's lowest order
cannot have (2026-12-08). The large b spoils the extrapolation at lambda = 0.1: over all eleven couplings from 0.15
the same norm fit misses by up to 2 % and its lambda^2 term takes +6.2 %, and on the seven couplings from 0.15 the
element fit reads 'unresolved' (c_2 at 1.1 % and 4 standard errors). Its norm changes by less than 1e-3 between
m_boson = 32 and 128.

H2/STO-3G runs the four schemes, and H2/6-31G and He/cc-pVDZ (4 and 5 orbitals) the SG schemes: a cycle-based
run takes 1 to 2 minutes there, and those runs were made on the cluster. Every molecule runs in spatial orbitals
(System.spin = 2), which equal the spin-orbital runs to 1e-12 (tests/test_hedin_cycles_spin_adapted.py). The grids are fixed for each
molecule (beta = 20 / Ha, n_fermion = 32, n_vertex = 8, m_vertex = 4, and m_boson = 64, or 128 on He), so lambda
changes only the integrals and the start line. Every run must end without a numerical flag.

Measured on one thread, with the Frobenius norm, in spatial orbitals: on H2/STO-3G, H2/6-31G and He/cc-pVDZ every
successive cycle within 0.01 of its power (2 s_2 - s_1), the scheme differences' s_2 from 2.71 to 2.96 (H) and
from 3.93 to 4.01 (HF). The coefficient fits (2026-12-08, tests/coupling_orders.py) fit sum_k c_k lambda^k to
every element of a quantity at seven lambda from 0.15 to 0.025 (0.075 to 0.0125 for cycle 3), and the share of
order k is ||c_k|| lambda^k over the sum of these norms at the smallest lambda. From (HF) both SG schemes are exact
through v^3 (their 0-D counts agree with the exact ones), so a lambda^3 part of their difference is a cut. On He
it is the boson grid's: on the vertex box n_vertex x m_vertex = 8 x 4 its coefficient falls 9.8 and 8.7 times from
m_boson = 32 to 64 and 128 and holds 27 %, 3.6 % and 0.4 % of the difference at lambda = 0.025. He therefore runs
at m_boson = 128, where the fit reads lambda^4 and s_2 = 3.98, and its row is asserted (at m_boson = 32 it was
reported, with slopes 3.93 and 3.88). A cluster scan had blamed the transfer box, but it took m_boson to eight
times the box. At m_boson = 128 a larger box raises the cut's coefficient a little (1.1e-6, 1.8e-6 and 2.0e-6 on
boxes 8 x 4, 16 x 8 and 24 x 12). On H2/6-31G the same cut holds 1.6 % at m_boson = 32 and 0.2 % at 64.

Run: python tests/test_hedin_cycles_tier2.py (about 40 s), or under pytest.
"""
import itertools
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import numpy as np
from pyscf import gto, scf

from test_hedin_cycles_matsubara import check
from src.SingleReference.HedinCycles.matsubara.backend import MatsubaraBackend
from src.SingleReference.HedinCycles.matsubara.grids import Grids
from src.SingleReference.HedinCycles.matsubara.systems import from_pyscf
from src.SingleReference.HedinCycles.schemes import SCHEMES, run_cycles

#: the grids of the runs, and the coupling scales. m_boson = 64 on the H2 molecules and in cycle 3, and 128 on He,
#: where the boson grid's lambda^3 cut of the (HF) SG pair holds 0.4 % of the pair at lambda = 0.025 (3.6 % at 64)
GRIDS = Grids(beta=20.0, n_fermion=32, n_vertex=8, m_boson=64, m_vertex=4)
HE_GRIDS = Grids(beta=20.0, n_fermion=32, n_vertex=8, m_boson=128, m_vertex=4)
LAMBDAS = (0.1, 0.05, 0.025)
#: the coupling scales of cycle 3, half of cycles 1 and 2's: SG-I/L's cycle-3 change from (H) on H2/STO-3G carries a
#: large lambda^4 part (about -4 lambda relative), so that 2 s_2 - s_1 reads 2.90 at LAMBDAS and 2.98 here
LAMBDAS_CYCLE_THREE = (0.05, 0.025, 0.0125)
#: successive cycles: the extrapolated slope 2 s_2 - s_1 may miss its power by this much (measured within 0.01
#: on H2/STO-3G, and the bar is the old one, three times the largest of the earlier largest-element norm)
SLOPE_TOL = 0.12
#: scheme differences: the plain slope s_2 may miss its power by this much, which still separates it from the
#: power below. Their extrapolated slope is not taken: from (H) SG-I/L minus the cycle-based schemes nears
#: lambda^3 slowly (2 s_2 - s_1 = 2.59, see the docstring), and the boson grid's cut enters the (HF) differences
#: one order early (measured s_2 within 0.29 on H2/STO-3G)
PAIR_SLOPE_TOL = 0.35
NAMES = {'sg_il': 'SG-I/L', 'sg_gw': 'SG-Gamma/W', 'cb_gw': 'cycle-based Gamma/W', 'cb_il': 'cycle-based I/L'}


def molecule(atom, basis, name):
    """A closed-shell molecule in spatial orbitals (System.spin = 2, equal to the spin-orbital runs to 1e-12)."""
    return from_pyscf(scf.RHF(gto.M(atom=atom, basis=basis, verbose=0)).run(conv_tol=1e-12), name, spin_adapted=True)


#: (name, system, schemes, grids)
CASES = (('H2/STO-3G', lambda: molecule('H 0 0 0; H 0 0 0.74', 'sto-3g', 'H2/STO-3G'), SCHEMES, GRIDS),
         ('H2/6-31G', lambda: molecule('H 0 0 0; H 0 0 0.74', '6-31g', 'H2/6-31G'), ('sg_il', 'sg_gw'), GRIDS),
         ('He/cc-pVDZ', lambda: molecule('He 0 0 0', 'cc-pvdz', 'He/cc-pVDZ'), ('sg_il', 'sg_gw'), HE_GRIDS))


def scaling_norms(system, start, schemes, grids, lambdas=LAMBDAS):
    """The norms at each lambda, {(scheme, n): ||Sigma^(n) - Sigma^(n-1)||} for n = 1, 2 and
    {(a, b): ||Sigma_a^(2) - Sigma_b^(2)||} for the pairs of schemes, and the numerical flags of every run."""
    low = slice(grids.n_fermion, grids.n_fermion + 4)
    norms, flags = {}, set()
    for lam in lambdas:
        alg = MatsubaraBackend(system.scaled(lam), start, grids)
        sig = {}
        for s in schemes:
            hist = run_cycles(alg, s, start, 2)
            flags.update(f['flag'] for f in hist.numerical_flags)
            sig[s] = [x.at_grid()[low] for x in hist.sigmas]
        for s in schemes:
            for n in (1, 2):
                norms.setdefault((s, n), []).append(np.linalg.norm(sig[s][n] - sig[s][n - 1]))
        for a, b in itertools.combinations(schemes, 2):
            if {a, b} != {'cb_gw', 'cb_il'}:
                norms.setdefault((a, b), []).append(np.linalg.norm(sig[a][2] - sig[b][2]))
    return norms, sorted(flags)


def expected_power(key, start):
    """lambda^n from (H) and lambda^(n+1) from (HF) for successive cycles, lambda^3 and lambda^4 for pairs."""
    return (key[1] if isinstance(key[1], int) else 3) + (start == 'HF')


def check_scaling(name, system, start, schemes, grids):
    norms, flags = scaling_norms(system, start, schemes, grids)
    ok = check(not flags, f'{name} ({start}): no numerical flag in any run', ', '.join(flags) or 'none')
    for key, v in norms.items():
        p = expected_power(key, start)
        s1, s2 = (np.log2(v[i] / v[i + 1]) for i in (0, 1))
        what = (f'{NAMES[key[0]]}, ||Sigma^({key[1]}) - Sigma^({key[1] - 1})||' if isinstance(key[1], int)
                else f'cycle 2, {NAMES[key[0]]} - {NAMES[key[1]]}')
        detail = ', '.join(f'{x:.2e}' for x in v) + f', slopes {s1:.2f}, {s2:.2f}, extrapolated {2 * s2 - s1:.2f}'
        good = abs(2 * s2 - s1 - p) < SLOPE_TOL if isinstance(key[1], int) else abs(s2 - p) < PAIR_SLOPE_TOL
        ok &= check(good, f'{name} ({start}) {what} scales as lambda^{p}', detail)
    return ok


def check_cycle_three(name, system, start):
    """Cycle 3 of the SG schemes (milestone 5): ||Sigma^(3) - Sigma^(2)|| as lambda^3 from (H) and lambda^4 from (HF),
    read from 2 s_2 - s_1, and the schemes' difference at cycle 3 one order above cycle 2's, lambda^4 and lambda^5,
    read from s_2, at LAMBDAS_CYCLE_THREE."""
    low = slice(GRIDS.n_fermion, GRIDS.n_fermion + 4)
    norms, flags = {}, set()
    for lam in LAMBDAS_CYCLE_THREE:
        alg = MatsubaraBackend(system.scaled(lam), start, GRIDS)
        sig = {}
        for s in ('sg_il', 'sg_gw'):
            hist = run_cycles(alg, s, start, 3)
            flags.update(f['flag'] for f in hist.numerical_flags)
            sig[s] = [x.at_grid()[low] for x in hist.sigmas]
            norms.setdefault((s, 3), []).append(np.linalg.norm(sig[s][3] - sig[s][2]))
        norms.setdefault(('sg_il', 'sg_gw'), []).append(np.linalg.norm(sig['sg_il'][3] - sig['sg_gw'][3]))
    ok = check(not flags, f'{name} ({start}) cycle 3: no numerical flag in any run', ', '.join(sorted(flags)) or 'none')
    for key, v in norms.items():
        pair = not isinstance(key[1], int)
        p = 3 + (start == 'HF') + pair
        s1, s2 = (np.log2(v[i] / v[i + 1]) for i in (0, 1))
        what = (f'cycle 3, {NAMES[key[0]]} - {NAMES[key[1]]}' if pair
                else f'{NAMES[key[0]]}, ||Sigma^(3) - Sigma^(2)||')
        detail = ', '.join(f'{x:.2e}' for x in v) + f', slopes {s1:.2f}, {s2:.2f}, extrapolated {2 * s2 - s1:.2f}'
        good = abs(s2 - p) < PAIR_SLOPE_TOL if pair else abs(2 * s2 - s1 - p) < SLOPE_TOL
        if pair and start == 'HF':
            detail += ' (s_2 read, the coefficient fits find the boson grid\'s lambda^3 cut in it, the docstring)'
        ok &= check(good, f'{name} ({start}) {what} scales as lambda^{p}', detail)
    return ok


def run():
    warnings.simplefilter('ignore')
    ok = True
    print(f'grids: {GRIDS}, with m_boson = {HE_GRIDS.m_boson} on He')
    for name, system, schemes, grids in CASES:
        print(f'-- {name}')
        mol = system()
        for start in ('H', 'HF'):
            ok &= check_scaling(name, mol, start, schemes, grids)
    print(f'-- H2/STO-3G, cycle 3 of the SG schemes (lambda = {", ".join(map(str, LAMBDAS_CYCLE_THREE))})')
    h2 = CASES[0][1]()
    for start in ('H', 'HF'):
        ok &= check_cycle_three('H2/STO-3G', h2, start)
    print('\nALL PASSED' if ok else '\nFAILURES DETECTED')
    return ok


def test_hedin_cycles_tier2():
    assert run()


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
