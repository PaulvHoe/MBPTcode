"""Closed forms of the Hedin cycles, milestone 3, step 1 (E0): the Moller-Plesset (MP) scaled System of
`closed_forms.mp_system`, whose Hartree-Fock (HF) line is f at every coupling lambda.

MPScaling(system) runs the backend's HF start once on a closed-shell System (one-body Hamiltonian h, Coulomb factors
B with (pq|rs) = sum_P B^P_pq B^P_rs), takes its density D_HF and its Fock matrix f = h + v_HF[D_HF], and gives the
System at coupling lambda,

    h_lambda = h + (1 - lambda) v_HF[D_HF],   B_lambda = sqrt(lambda) B,

the MP partition H(lambda) = F + lambda (H - F), with eps the levels of f. The checks, on the systems below at the
couplings LAMBDAS:

1. Levels (DESIGN.md, milestone 3, step 1): the backend's HF start on the System at lambda, which begins from its
   Reference density D_HF, ends on the levels eps to the SCF tolerance (HEDIN_SCF_TOL) and raises no numerical flag
   (in particular not 'hedin_start_off_reference').
2. Cold start: the same System without its Reference, whose SCF begins from the aufbau density of h_lambda, ends on
   eps to the same bar, without a flag. Left out (COLD_LEFT_OUT): N2/STO-3G at lambda = 1, the System itself, whose
   SCF from the aufbau density of h (the core-Hamiltonian guess) ends on another stationary point, 0.37 Ha off eps
   and with the point group broken, with and without symmetry. The check prints its miss.
3. Fock: the backend's Fock matrix of the System at lambda, at D_HF, is f to rounding.
4. Level spaces: the start's orbitals at lambda span the same spaces as at lambda = 1, level by level (a level holds
   the levels of eps within LEVEL_GROUP of each other). Within a degenerate level they rotate from one lambda to
   the next (the 2p levels of He/cc-pVDZ and Ne/6-31G, Li's 2p pair in LiH, N2's pi pairs), so a comparison over
   lambda (E2's coefficients) must use quantities that do not depend on that rotation, or rotate back to the
   System's basis.
5. The factor cut: with the backend's cut of the response factors (hedin.factor_cut = CUT, relative to the largest
   eigenvalue of their Gram matrix), the start at lambda keeps as many factors as at lambda = 1, and their
   integrals, rotated back to the System's basis, are lambda times those at lambda = 1 to rounding. The cut removes
   factors on at least one system, so the check is not empty (it removes some on six: H4, He, LiH, H2O, Ne and
   N2).
6. lambda = 1 gives the System's h and B bit for bit, mp_system(system, lam) equals MPScaling(system).at(lam) bit for
   bit, a numpy float is taken as the same coupling, and the System at every lambda carries the System's irreps
   (on N2/STO-3G with symmetry, for the backend's cost lever 4, which MPScaling.at dropped before the review of
   2026-12-21).
7. The pitfall of TEST_PLAN section 10: System.scaled(lambda) (v -> lambda v), whose start reruns with lambda, misses
   eps by more than SCALED_MIN at every lambda < 1, so check 1 tells the two scalings apart.
8. Refusals: a System in spin orbitals (spin = 1), and lambda at 0, below 0, not finite, complex, a bool or not a
   number.

Systems: the Hubbard dimer at t = 1 and U = 2 with site energies (0, 0.3), and at U = 4 at half filling (both spin
adapted), and on pyscf's RHF at conv_tol 1e-13 (geometries in bohr) H2/STO-3G and H2/6-31G at a bond of 1.4, linear
H4/STO-3G at a spacing of 1.4, He/cc-pVDZ, LiH/STO-3G at 3.0, H2O/STO-3G with its O 1s frozen (from_pyscf's ncore =
1), Ne/6-31G, and N2/STO-3G at a bond of 2.07 with pyscf's symmetry on (D2h's irreps).

Measured on one thread (2.1 s with the imports, 0.14 GB), over all systems and couplings:

| check | measured | bar |
|---|---|---|
| 1. levels from D_HF | below 8.9e-15 Ha, one SCF iteration each, no flag | 1e-12 Ha |
| 2. levels from the aufbau density of h_lambda | below 8.9e-15 Ha, 1 to 10 iterations, no flag | 1e-12 Ha |
| 3. Fock matrix at D_HF minus f | below 1.8e-15 of f's largest element | 1e-12 |
| 4. level projectors at lambda minus lambda = 1 | below 6.5e-15 | 1e-10 |
| 5. integrals of the cut factors minus lambda times lambda = 1's | below 6.1e-15, ranks equal | 1e-12 |
| 7. System.scaled's levels minus eps at lambda < 1 | at least 0.10 Ha | above 1e-2 Ha |
"""
import numbers
import os
import sys
import time
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import numpy as np
from pyscf import gto, scf

from test_hedin_cycles_matsubara import check
from src.Base.numerical_flags import collecting
from src.Base.numerics.constants import HEDIN_SCF_TOL
from src.Base.numerics.numerics import Numerics
from src.SingleReference.HedinCycles.closed_forms.mp_system import MPScaling, mp_system
from src.SingleReference.HedinCycles.closed_forms.start import Start
from src.SingleReference.HedinCycles.matsubara.starts import fock, start_line
from src.SingleReference.HedinCycles.matsubara.systems import System, from_pyscf, hubbard_dimer

#: the couplings of every check
LAMBDAS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 0.9, 1.0)
#: the bar of the levels in checks 1 and 2 (Ha): the backend's SCF tolerance, as the design states the check
LEVEL_TOL = HEDIN_SCF_TOL
#: rounding bar, relative to the largest element compared (checks 3 and 5)
ROUNDING_TOL = 1e-12
#: levels of eps closer than this (Ha) form one level in check 4
LEVEL_GROUP = 1e-6
#: the bar of the level projectors in check 4 (their orbitals hold to the SCF tolerance over the gaps between levels)
PROJECTOR_TOL = 1e-10
#: the backend's factor cut in check 5 (relative to the largest eigenvalue of the factors' Gram matrix)
CUT = 1e-4
#: the least miss (Ha) of System.scaled's levels at lambda < 1 in check 7
SCALED_MIN = 1e-2
#: (system, lambda) left out of check 2, where the System at lambda is the System itself and the aufbau density of h
#: (the core-Hamiltonian guess) leads the SCF to another stationary point: N2/STO-3G's ends 0.37 Ha off eps, with and
#: without symmetry, and breaks the point group (2026-12-21)
COLD_LEFT_OUT = (('N2/STO-3G, with symmetry', 1.0),)


def molecule(atom, basis, ncore=0, symmetry=False):
    mf = scf.RHF(gto.M(atom=atom, basis=basis, unit='Bohr', symmetry=symmetry, verbose=0))
    mf.conv_tol, mf.conv_tol_grad = 1e-13, 1e-10
    mf.run()
    return from_pyscf(mf, name=f'{atom} {basis}', spin_adapted=True, ncore=ncore)


def systems():
    return {
        'dimer U=2': hubbard_dimer(1.0, 2.0, eps=(0.0, 0.3), spin_adapted=True),
        'dimer U=4, half filling': hubbard_dimer(1.0, 4.0, eps=(0.0, 0.0), spin_adapted=True),
        'H2/STO-3G': molecule('H 0 0 0; H 0 0 1.4', 'sto-3g'),
        'H2/6-31G': molecule('H 0 0 0; H 0 0 1.4', '6-31g'),
        'H4/STO-3G': molecule('H 0 0 0; H 0 0 1.4; H 0 0 2.8; H 0 0 4.2', 'sto-3g'),
        'He/cc-pVDZ': molecule('He 0 0 0', 'cc-pvdz'),
        'LiH/STO-3G': molecule('Li 0 0 0; H 0 0 3.0', 'sto-3g'),
        'H2O/STO-3G, O 1s frozen': molecule('O 0 0 0; H 0 1.4305 1.1093; H 0 -1.4305 1.1093', 'sto-3g', ncore=1),
        'Ne/6-31G': molecule('Ne 0 0 0', '6-31g'),
        'N2/STO-3G, with symmetry': molecule('N 0 0 0; N 0 0 2.07', 'sto-3g', symmetry=True),
    }


def same_irreps(a, b):
    """Both systems without irreps, or both with the same."""
    return (a.irreps is None) == (b.irreps is None) and (a.irreps is None or np.array_equal(a.irreps, b.irreps))


def hf_start(system, numerics=None):
    """The backend's HF start on system, with every numerical flag and warning it raised."""
    flags = []
    with warnings.catch_warnings(record=True) as caught, collecting(flags):
        warnings.simplefilter('always')
        line = start_line(system, 'HF', (Numerics() if numerics is None else numerics).hedin)
    return line, [f['flag'] for f in flags] + [w.category.__name__ for w in caught]


def level_groups(e, tol):
    """Slices of the sorted levels e whose neighbours lie within tol of each other."""
    groups, first = [], 0
    for k in range(1, len(e) + 1):
        if k == len(e) or e[k] - e[k - 1] > tol:
            groups.append(slice(first, k))
            first = k
    return groups


def in_system_basis(start, line):
    """The integrals of a Start's response factors in the System's basis, B -> C B C^T with C the orbitals of the
    start line it was built on."""
    B = np.einsum('ip,Ppq,jq->Pij', line.C, start.B, line.C)
    return np.einsum('Pij,Pkl->ijkl', B, B)


def check_levels(cases):
    """1. and 2.: the HF start at lambda from D_HF and from the aufbau density of h_lambda ends on eps."""
    worst, worst_cold, iters, iters_cold, flagged, left_out = 0.0, 0.0, set(), set(), [], []
    for name, mp in cases.items():
        for lam in LAMBDAS:
            s = mp.at(lam)
            line, flags = hf_start(s)
            worst = max(worst, np.abs(line.e - mp.levels).max())
            iters.add(line.iterations)
            flagged += [(name, lam, f) for f in flags]
            cold, flags_cold = hf_start(System(s.h, s.B, s.nelec, s.name, s.spin, None, irreps=s.irreps))
            miss = np.abs(cold.e - mp.levels).max()
            if (name, lam) in COLD_LEFT_OUT:
                left_out.append(f'{name} at lambda = {lam:g} {miss:.2f} Ha')
                continue
            worst_cold = max(worst_cold, miss)
            iters_cold.add(cold.iterations)
            flagged += [(name, lam, f) for f in flags_cold]
    ok = check(worst <= LEVEL_TOL and not flagged, '1. levels of the HF start from D_HF',
               f'max |e - eps| {worst:.1e} Ha, iterations {sorted(iters)}, bar {LEVEL_TOL:g}, flags {flagged[:3]}')
    ok &= check(worst_cold <= LEVEL_TOL, '2. levels of the HF start from the aufbau density of h_lambda',
                f'max |e - eps| {worst_cold:.1e} Ha, iterations {min(iters_cold)} to {max(iters_cold)}, left out '
                f'(COLD_LEFT_OUT) {left_out}')
    return ok


def check_fock(cases):
    """3.: the Fock matrix of the System at lambda at D_HF is f."""
    worst = max(np.abs(fock(mp.at(lam), mp.density, 'HF') - mp.fock).max() / np.abs(mp.fock).max()
                for mp in cases.values() for lam in LAMBDAS)
    return check(worst <= ROUNDING_TOL, "3. the Fock matrix at D_HF is f at every lambda",
                 f'{worst:.1e} of the largest element, bar {ROUNDING_TOL:g}')


def check_level_spaces(cases):
    """4.: the start's orbitals at lambda span the spaces of eps's levels at lambda = 1."""
    worst, rotated = 0.0, []
    for name, mp in cases.items():
        groups = level_groups(mp.levels, LEVEL_GROUP)
        C1 = hf_start(mp.at(1.0))[0].C
        for lam in LAMBDAS:
            C = hf_start(mp.at(lam))[0].C
            for g in groups:
                P, P1 = C[:, g] @ C[:, g].T, C1[:, g] @ C1[:, g].T
                worst = max(worst, np.abs(P - P1).max())
                if g.stop - g.start > 1 and np.abs(np.abs(C[:, g]) - np.abs(C1[:, g])).max() > 1e-6:
                    rotated.append(name)
    return check(worst <= PROJECTOR_TOL, '4. the level spaces at lambda are those at lambda = 1',
                 f'projectors within {worst:.1e}, bar {PROJECTOR_TOL:g}, orbitals rotated within a degenerate level '
                 f'on {sorted(set(rotated))}')


def check_factor_cut(cases):
    """5.: the backend's cut keeps as many factors at lambda as at lambda = 1, of lambda times the integrals."""
    numerics = Numerics(hedin=dict(factor_cut=CUT))
    worst, ranks, cut = 0.0, True, []
    for name, mp in cases.items():
        s1 = mp.at(1.0)
        base = Start.from_system(s1, 'HF', numerics)
        eri1 = in_system_basis(base, hf_start(s1)[0])
        if base.B.shape[0] < s1.B.shape[0]:
            cut.append(f'{name} {base.B.shape[0]} of {s1.B.shape[0]}')
        for lam in LAMBDAS:
            s = mp.at(lam)
            st = Start.from_system(s, 'HF', numerics)
            ranks &= st.B.shape[0] == base.B.shape[0]
            worst = max(worst, np.abs(in_system_basis(st, hf_start(s)[0]) - lam * eri1).max()
                        / (lam * np.abs(eri1).max()))
    return check(worst <= ROUNDING_TOL and ranks and cut, f'5. the factor cut at {CUT:g} scales with lambda',
                 f'integrals within {worst:.1e} of the largest, ranks equal {ranks}, cut on {cut}')


def check_bits(cases):
    """6.: lambda = 1 is the System itself, the helper and a numpy float give the same System, and every System at
    lambda keeps the System's irreps."""
    ok, irreps = True, []
    for name, mp in cases.items():
        s1 = mp.at(1.0)
        ok &= np.array_equal(s1.h, mp.system.h) and np.array_equal(s1.B, mp.system.B)
        a, b, c = mp.at(0.35), mp_system(mp.system, 0.35), mp.at(np.float64(0.35))
        ok &= all(np.array_equal(a.h, x.h) and np.array_equal(a.B, x.B) for x in (b, c))
        ok &= a.spin == 2 and a.nelec == mp.system.nelec and a.norb == mp.system.norb
        ok &= all(same_irreps(mp.at(lam), mp.system) for lam in LAMBDAS)
        if mp.system.irreps is not None:
            irreps.append(name)
    return check(ok and irreps, '6. lambda = 1 is the System bit for bit, mp_system and numpy floats agree, the '
                 'irreps pass on', f'systems with irreps {irreps}')


def check_scaled_contrast(cases):
    """7.: System.scaled(lambda) reruns the start, and its levels miss eps."""
    least = min(np.abs(hf_start(mp.system.scaled(lam))[0].e - mp.levels).max()
                for mp in cases.values() for lam in LAMBDAS if lam < 1)
    return check(least > SCALED_MIN, "7. System.scaled's levels leave eps at every lambda < 1",
                 f'least miss {least:.2f} Ha, bar above {SCALED_MIN:g}')


def refused(f):
    try:
        f()
    except ValueError:
        return True
    return False


def check_refusals(cases):
    """8.: spin orbitals, and couplings that are not real numbers above 0."""
    mp = cases['dimer U=2']
    bad = [0, 0.0, -0.5, float('nan'), float('inf'), -float('inf'), True, np.True_, 0.5 + 0j, '0.5', None]
    taken = [lam for lam in bad if not refused(lambda lam=lam: mp.at(lam))]
    spin = refused(lambda: MPScaling(hubbard_dimer(1.0, 2.0, eps=(0.0, 0.3), spin_adapted=False)))
    assert isinstance(np.float64(0.5), numbers.Real)
    return check(spin and not taken, '8. spin orbitals and couplings that are not real numbers above 0 refused',
                 f'spin orbitals refused {spin}, couplings taken {taken}')


def run():
    t0 = time.time()
    cases = {name: MPScaling(system) for name, system in systems().items()}
    ok = True
    for f in (check_levels, check_fock, check_level_spaces, check_factor_cut, check_bits, check_scaled_contrast,
              check_refusals):
        print(f.__name__)
        ok &= f(cases)
    print(f'{time.time() - t0:.1f} s')
    print('ALL PASSED' if ok else 'FAILURES DETECTED')
    return ok


def test_hedin_closed_forms_mp():
    assert run()


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
