"""The Hedin cycles on two-electron molecules against exact diagonalization (milestone 3, slow).

TEST_PLAN's Tier 5 for two electrons, read as the dimer's Tier 4 on molecules. The interaction is scaled,
v -> lambda v (System.scaled), the start is rerun at each coupling lambda, and the error of cycle n is the matrix
E^(n) = [G^(n)]^-1 - [G_exact]^-1 at the four lowest Matsubara frequencies, with G_exact the T = 0 Lehmann G of
`ExactSelfEnergy`. Both inverses are carried from the start's orbitals to the system's (C X C^T, with C the start's
orbitals in the system's basis, which move with lambda), so that each element of E^(n) is one function of lambda.
The molecules are closed shells and run in spatial orbitals (System.spin = 2, equal to the spin-orbital runs to
1e-12, tests/test_hedin_cycles_spin_adapted.py), and exact_inverse sets up the exact problem in spin orbitals and
returns one spin block (it matches the spin-orbital reference to 4e-15). The error must scale as the cycle's first
wrong order p:

    cycle 1: lambda^2 from (H) (G0W0 misses the second-order exchange), lambda^3 from (HF)
    cycle 2: lambda^3 from (H), lambda^4 from (HF), in every scheme

Checks 1 and 3 read p from coefficients (tests/coupling_orders.py). E^(n) at the seven couplings of COUPLINGS (0.15
down to 0.025) is fitted element by element as sum_k c_k lambda^k over the orders k = p - 1 to p + 3, and the check
passes only on the fit's verdict 'order'. No order below p may make more than 1 % of E^(n) at lambda = 0.025: such
an order reads 'lower k' when it is significant (above the Student-t bar of 31.6 standard errors) and stable (moved
by less than half by the fit's other models), and 'unresolved' otherwise, and both fail. The floor model, the same
fit over the orders 0 to 4, counts its c_0 and c_1 in the same way when it fits better than the main one. No order
above p may lead ('higher k' fails too), and c_p must be significant and moved by less than 5 %. A fit that the
helper refuses (a non-finite error) fails the check, and the run goes on. The detail prints the fit's summary and
the slopes s_1 and s_2 of log ||E^(n)|| (the Frobenius norm) against log lambda between 0.1 and 0.05 and between
0.05 and 0.025, with their extrapolation 2 s_2 - s_1, which the test read until 2026-12-08. Those slopes missed a
lower order: at m_boson = 128 He's cycle 1 from (HF) carried a lambda^2 part of 11.8 % of E^(1) at lambda = 0.025,
nearly at right angles to its lambda^3 part over the elements (cosine -0.16), so that it moved the norm by 1.3 % and
the slopes read 3.00, 3.01 and 3.01.

The boson grid has m_boson = 512 on every molecule (GRIDS and HE_GRIDS). Its cut leaves a lambda^2 part in the
errors, whose coefficient falls about 8 times per doubling of m_boson. At m_boson = 128 it made 0.96 % to 11.8 % of
the (H) cycle-2 and (HF) cycle-1 errors at lambda = 0.025, above 1 % in nine of these ten rows, and on each molecule
those rows carried the same c_2 (8.71e-5 and 8.72e-5 on H2/6-31G): one remainder of the grid. At m_boson = 64 He's
cycle 1 from (HF) missed its order even by the slopes (extrapolated 2.41 where 3 is due).

The transfer box decides cycle 2 from (HF). The dynamic part of the cycle-2 vertex is second order, so dropping
it beyond the box of M transfers (m_vertex = M) is a lambda^3 error, the order this cycle must get right. On
H2/STO-3G at beta = 72 / Ha its share of the error at lambda = 0.1 falls from 61 % at M = 16 (the default box,
transfers up to 1.4 Ha) as M^-2.7, so that cycle 2 from (HF) shows lambda^3 at the default box (extrapolated
slopes 2.84 and 2.94 with the largest element) and lambda^4 once extrapolated to an infinite box. The test
extrapolates it:

1. H2/STO-3G at beta = 72 / Ha and the default box: cycles 1 and 2 from (H) (SG-I/L, SG-Gamma/W and cycle-based
   Gamma/W, which equals cycle-based I/L at cycle 2) and cycle 1 from (HF), by the fit.
2. H2/STO-3G, cycle 2 from (HF) (the SG schemes), extrapolated in the box: with X_k = [G^(2)]^-1 at the boxes
   M_k = 24, 36, 54 (n_vertex = m_vertex = M_k, m_boson = 8 M_k, a geometric sequence of ratio r = 1.5),
   r^a = ||X_1 - X_2|| / ||X_2 - X_3|| and X_inf = X_3 + (X_3 - X_2) / (r^a - 1), the Richardson step with the
   measured exponent a, which must lie between 2 and 3.5. The order of X_inf - [G_exact]^-1 is read from the
   extrapolated slope over lambda = 0.1, 0.05 and 0.025, within SLOPE_TOL of 4.
3. H2/6-31G (beta = 72 / Ha, the default box) and He/cc-pVDZ (beta = 30 / Ha, n_fermion = 64,
   n_vertex = m_vertex = 8): cycles 1 and 2 from (H) (the SG schemes) and cycle 1 from (HF), by the fit. He's fermion
   grid does not matter (n_fermion = 64 and 128 gave the same slopes to every printed digit).

Measured at m_boson = 512 (ADA job 1273563, the same runs at the seven couplings): every row of checks 1 and 3 reads
'order', with c_p at 2.9e3 to 3.3e6 standard errors. The share of the order below p at lambda = 0.025, and the
extrapolated slope:

| | cycle 1 (H) | SG-I/L 2 (H) | SG-Gamma/W 2 (H) | cycle-based 2 (H) | cycle 1 (HF) | cycle 2 (HF), infinite box |
|---|---|---|---|---|---|---|
| H2/STO-3G | 0.00 %, 2.00 | 0.04 %, 2.91 | 0.01 %, 3.00 | 0.05 %, 3.02 | 0.04 %, 3.00 | SG-I/L 4.02, SG-Gamma/W 4.01 |
| H2/6-31G | 0.00 %, 2.00 | 0.06 %, 3.00 | 0.04 %, 3.00 | | 0.13 %, 3.00 | |
| He/cc-pVDZ | 0.01 %, 2.00 | 0.04 %, 3.01 | 0.05 %, 3.00 | | 0.21 %, 3.00 | |

The box's exponent was 2.65 to 2.73. Check 2 keeps its slopes. The Richardson step removes only the box's leading
M^-a part, and the coefficient fits (orders from lambda^3) still find a lambda^3 part on the infinite box, its
coefficient 1.4e-5 in both schemes, 2.3 % (SG-I/L) and 1.3 % (SG-Gamma/W) of the error at lambda = 0.025. On the
boxes 36, 54 and 81 (ADA job 1273663) the coefficient is ten times smaller (1.4e-6, 0.23 % and 0.13 %) and the fit
reads 'order' (slopes 3.95 and 3.97, extrapolated 4.00, for SG-I/L, 3.92 and 3.96, extrapolated 4.00, for
SG-Gamma/W, exponent 2.81 to 2.87), at about three times the boxes' cost (14 minutes in place of 5 on ADA).

Run: python tests/test_hedin_cycles_two_electrons.py (about 28 minutes on one thread, estimated from ADA job 1273563's
parts at the seven couplings with 16 runs sharing a node, so probably high: checks 1 and 3 take 24 minutes, 12 of
them for cycle-based Gamma/W, and the boxes 5. The workstation took 7 minutes at m_boson = 128 and three couplings.
On a cluster), or under pytest.
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import numpy as np

from pyscf import gto, scf

from coupling_orders import COUPLINGS, fit_orders, slopes
from test_hedin_cycles_dimer import exact_inverse
from test_hedin_cycles_matsubara import check
from test_hedin_cycles_tier2 import LAMBDAS, NAMES
from src.SingleReference.HedinCycles.matsubara.backend import MatsubaraBackend
from src.SingleReference.HedinCycles.matsubara.grids import Grids
from src.SingleReference.HedinCycles.matsubara.systems import from_pyscf
from src.SingleReference.HedinCycles.schemes import run_cycles

#: the default box (16 transfers) at beta = 72 / Ha on milestone 2's fermion grid of 128, and He's grids. The boson
#: grid is 512 on both: at 128 its cut left a lambda^2 part of 0.96 % to 11.8 % of the (H) cycle-2 and (HF) cycle-1
#: errors at lambda = 0.025 by the coefficients of tests/coupling_orders.py, at 512 0.01 % to 0.21 %
GRIDS = Grids(beta=72.0, n_fermion=128, n_vertex=16, m_boson=512, m_vertex=16)
HE_GRIDS = Grids(beta=30.0, n_fermion=64, n_vertex=8, m_boson=512, m_vertex=8)
#: the transfer boxes of the extrapolation, a geometric sequence
BOXES = (24, 36, 54)
#: the window of the measured exponent a of the box (measured 2.7 at lambda = 0.1)
BOX_EXPONENT = (2.0, 3.5)
#: the extrapolated slope of check 2 may miss the first wrong order by this much (measured within 0.06, and the bar
#: is three times that)
SLOPE_TOL = 0.18


def molecule(atom, basis, name):
    """A closed-shell molecule in spatial orbitals."""
    mf = scf.RHF(gto.M(atom=atom, basis=basis, verbose=0)).run(conv_tol=1e-12)
    return from_pyscf(mf, name, spin_adapted=True)


def box_grids(M):
    return Grids(beta=72.0, n_fermion=128, n_vertex=M, m_boson=8 * M, m_vertex=M)


def to_system(alg, X):
    """X (..., N, N) in the start's orbitals carried to the system's: C X C^T, with C = alg.start.C."""
    C = alg.start.C
    return np.einsum('ip,...pq,jq->...ij', C, X, C)


def inverse_lines(system, start, scheme, grids, lam, cycles):
    """[G^(n)]^-1 for n = 1 .. cycles and [G_exact]^-1 at the four lowest frequencies in the system's orbitals, each
    (4, N, N), and the run's numerical flags."""
    nn = np.arange(4)
    alg = MatsubaraBackend(system.scaled(lam), start, grids)
    exact = to_system(alg, np.array(exact_inverse(alg, 1j * grids.nu(nn) + alg.start.mu)))
    hist = run_cycles(alg, scheme, start, cycles)
    ours = [to_system(alg, np.linalg.inv(hist.lines[n].at(nn))) for n in range(1, cycles + 1)]
    return ours, exact, [f['flag'] for f in hist.numerical_flags]


def slope_check(label, v, p, note=''):
    """v: the norms at LAMBDAS (halving couplings). The extrapolated slope 2 s_2 - s_1 must lie within SLOPE_TOL of p,
    and note is added to the detail."""
    s1, s2 = (np.log2(v[i] / v[i + 1]) for i in (0, 1))
    return check(abs(2 * s2 - s1 - p) < SLOPE_TOL, f'{label}: the extrapolated slope reads lambda^{p}',
                 ', '.join(f'{x:.2e}' for x in v) + f', slopes {s1:.2f}, {s2:.2f}, extrapolated {2 * s2 - s1:.2f}'
                 + note)


def order_check(label, errors, p):
    """errors: E^(n) at each coupling of COUPLINGS. The coefficient fit from lambda^(p - 1) must read the order p, and
    the slopes of the norm at 0.1, 0.05 and 0.025 are printed beside it. A fit that the helper refuses (a non-finite
    error) fails the check without ending the run."""
    try:
        fit = fit_orders(np.array(errors), COUPLINGS, lowest=p - 1)
    except ValueError as err:
        return check(False, f'{label}: the error scales as lambda^{p}', f'no fit: {err}')
    verdict = fit.verdict(p)
    s1, s2, extrapolated = slopes(errors, COUPLINGS)
    return check(verdict == 'order', f'{label}: the error scales as lambda^{p}',
                 f'{verdict}, slopes {s1:.2f}, {s2:.2f}, extrapolated {extrapolated:.2f}, fit: {fit.summary()}')


def check_on_one_box(name, system, grids, rows):
    """rows: (start, scheme, cycles), every cycle of each row checked (cycle 1 once per start), at the couplings of
    COUPLINGS."""
    ok, flags, seen = True, set(), set()
    for start, scheme, cycles in rows:
        errors = [[] for _ in range(cycles)]
        for lam in COUPLINGS:
            ours, exact, f = inverse_lines(system, start, scheme, grids, lam, cycles)
            flags.update(f)
            for n in range(cycles):
                errors[n].append(ours[n] - exact)
        for n in range(cycles):
            if n == 0 and start in seen:
                continue                                     # cycle 1 is the same in every scheme
            what = 'cycle 1' if n == 0 else f'{NAMES[scheme]} cycle 2'
            ok &= order_check(f'{name} ({start}) {what}', errors[n], n + 2 + (start == 'HF'))
        seen.add(start)
    return check(not flags, f'{name}: no numerical flag in any run', ', '.join(sorted(flags)) or 'none') and ok


def box_extrapolated(system, start, scheme, lam):
    """The cycle-2 error extrapolated to an infinite transfer box, the measured exponent a, the error on the
    largest box and the numerical flags."""
    X, flags = [], set()
    for M in BOXES:
        ours, exact, f = inverse_lines(system, start, scheme, box_grids(M), lam, 2)
        X.append(ours[1])
        flags.update(f)
    ra = np.linalg.norm(X[0] - X[1]) / np.linalg.norm(X[1] - X[2])
    X_inf = X[2] + (X[2] - X[1]) / (ra - 1)
    return np.linalg.norm(X_inf - exact), np.log(ra) / np.log(BOXES[1] / BOXES[0]), np.linalg.norm(X[2] - exact), flags


def check_box_extrapolated(name, system, schemes):
    ok, flags = True, set()
    for scheme in schemes:
        errors, exponents, largest = [], [], []
        for lam in LAMBDAS:
            err, a, last, f = box_extrapolated(system, 'HF', scheme, lam)
            errors.append(err)
            exponents.append(a)
            largest.append(last)
            flags.update(f)
        ok &= check(all(BOX_EXPONENT[0] < a < BOX_EXPONENT[1] for a in exponents),
                    f'{name} (HF) {NAMES[scheme]} cycle 2: the box truncation falls as M^-a',
                    'a = ' + ', '.join(f'{a:.2f}' for a in exponents) + ', error on the box of '
                    f'{BOXES[-1]} ' + ', '.join(f'{x:.2e}' for x in largest))
        ok &= slope_check(f'{name} (HF) {NAMES[scheme]} cycle 2, on an infinite box', errors, 4,
                          ' (the coefficient fits find a lambda^3 remainder of the Richardson step on these boxes, '
                          'the docstring)')
    return check(not flags, f'{name} (HF), the boxes: no numerical flag in any run',
                 ', '.join(sorted(flags)) or 'none') and ok


def run():
    warnings.simplefilter('ignore')
    mol = molecule('H 0 0 0; H 0 0 0.74', 'sto-3g', 'H2/STO-3G')
    print(f'-- 1. H2/STO-3G, {GRIDS}, lambda = {COUPLINGS}')
    ok = check_on_one_box('H2/STO-3G', mol, GRIDS, [('H', 'sg_il', 2), ('H', 'sg_gw', 2), ('H', 'cb_gw', 2),
                                                    ('HF', 'sg_il', 1)])
    print(f'\n-- 2. H2/STO-3G, cycle 2 from (HF) on the boxes {BOXES}, lambda = {LAMBDAS}')
    ok &= check_box_extrapolated('H2/STO-3G', mol, ('sg_il', 'sg_gw'))
    print(f'\n-- 3. H2/6-31G and He/cc-pVDZ, lambda = {COUPLINGS}')
    rows = [('H', 'sg_il', 2), ('H', 'sg_gw', 2), ('HF', 'sg_il', 1)]
    ok &= check_on_one_box('H2/6-31G', molecule('H 0 0 0; H 0 0 0.74', '6-31g', 'H2/6-31G'), GRIDS, rows)
    ok &= check_on_one_box('He/cc-pVDZ', molecule('He 0 0 0', 'cc-pvdz', 'He/cc-pVDZ'), HE_GRIDS, rows)
    print('\nALL PASSED' if ok else '\nFAILURES DETECTED')
    return ok


def test_hedin_cycles_two_electrons():
    assert run()


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
