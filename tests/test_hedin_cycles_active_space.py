"""Frozen-core active spaces for the Hedin cycles, from_pyscf(..., ncore=k) (milestone 4, fast).

The M4 benchmark compares the cycles with the FCI vertex split panel (GW.fci_vertex_split), whose exact ionization
energies and G0W0@HF live on a frozen-core active space: every orbital above the ncore lowest, with the core's
Hartree-Fock potential in the one-body part (pyscf's CASCI effective Hamiltonian). The cycles must run on the same
Hamiltonian:

1. H2O/6-31G with ncore = 1: the system's one-body matrix and two-electron integrals (rebuilt from its Coulomb
   factors) equal fci_vertex_split.active_hamiltonian's (measured 0 and 1.3e-15), with 12 spatial orbitals and 8
   electrons, and the HF start reproduces the mean field's active levels mo_energy[1:] (measured 7.2e-10 Ha, the
   mean field's own Fock miss is 1.5e-9) without a flag, in spatial and in spin orbitals.
2. Cycle 1 from 'HF' on LiH/STO-3G with ncore = 1 (one active pair in 5 orbitals) against the house pole sums
   of Sigma_TDHF@L_TDHF on the same active space, the HOMO and LUMO quasiparticles to 1e-4 Ha (beta = 80 / Ha,
   n_fermion = m_boson = 256, a box of 8, measured 1.1e-5 at most).
3. The refusals: an ncore that is negative, not an integer or True, one at or above the occupied orbitals, one
   that splits a degenerate level (Ne/6-31G with ncore = 3 cuts its 2p level), a frozen core for a mean field
   without occupations, and a density-fitted mean field with ncore = 0 and 1 (pyscf's CASCI would build the active
   space on the fitted integrals, while ncore = 0 took the exact ones until 2026-12-01).

Run: python tests/test_hedin_cycles_active_space.py (2 s), or under pytest.
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import numpy as np
from pyscf import gto, scf

from test_hedin_cycles_matsubara import check
from src.SingleReference.BSE.second_order_qp import cycle_self_energy
from src.SingleReference.GW.fci_vertex_split import active_hamiltonian
from src.SingleReference.HedinCycles import run_cycles
from src.SingleReference.HedinCycles.matsubara.backend import MatsubaraBackend
from src.SingleReference.HedinCycles.matsubara.grids import Grids
from src.SingleReference.HedinCycles.matsubara.quasiparticles import quasiparticles
from src.SingleReference.HedinCycles.matsubara.systems import from_pyscf
from src.Solvers.qp_equation import solve_qp_equation_poles

#: grids for building the start alone, and for cycle 1 against the house (beta in 1/Ha)
SMALL = Grids(beta=20.0, n_fermion=32, n_vertex=4, m_boson=32, m_vertex=2)
HOUSE = Grids(beta=80.0, n_fermion=256, n_vertex=8, m_boson=256, m_vertex=8)
#: cycle 1 against the house pole sums (measured 2.3e-6 Ha with the Thiele-Pade and 4.5e-6 with the AAA, the default
#: continuation since 2026-12-08)
HOUSE_TOL = 1e-4


def rhf(atom, basis):
    return scf.RHF(gto.M(atom=atom, basis=basis, verbose=0)).run(conv_tol=1e-12)


def check_against_the_fci_split():
    mf = rhf('O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587', '6-31g')
    h1, eri, _, e, _, _ = active_hamiltonian(mf, 1)
    system = from_pyscf(mf, 'H2O/6-31G', spin_adapted=True, ncore=1)
    same = max(np.abs(system.h - h1).max(), np.abs(system.eri() - eri).max())
    ok = check(same < 1e-12 and system.norb == 12 and system.nelec == 8,
               'H2O/6-31G, ncore = 1: the one-body matrix and integrals of fci_vertex_split\'s active space',
               f'{same:.1e}, {system.norb} spatial orbitals, {system.nelec} electrons')
    for spin_adapted in (True, False):
        alg = MatsubaraBackend(from_pyscf(mf, 'H2O/6-31G', spin_adapted=spin_adapted, ncore=1), 'HF', SMALL)
        ref = np.sort(np.concatenate([e] * (1 if spin_adapted else 2)))
        off = np.abs(np.sort(alg.e) - ref).max()
        ok &= check(off < 1e-8 and not alg.numerical_flags,
                    f"the HF start reproduces the active levels mo_energy[1:] ({'spatial' if spin_adapted else 'spin'} "
                    'orbitals)', f'{off:.1e} Ha, flags {alg.numerical_flags or "none"}')
    return ok


def check_cycle_one():
    mf = rhf('Li 0 0 0; H 0 0 1.596', 'sto-3g')
    alg = MatsubaraBackend(from_pyscf(mf, 'LiH/STO-3G', spin_adapted=True, ncore=1), 'HF', HOUSE)
    hist = run_cycles(alg, 'sg_il', 'HF', 1)
    poles_of, _ = cycle_self_energy('Sigma_TDHF@L_TDHF', alg.e, alg.ctx.B.real, alg.start.nocc)
    d = hist.sigmas[1] - hist.sigmas[0]
    errors = []
    for q in quasiparticles(alg, hist, 1):
        r, P = poles_of(q.orbital)
        w, _ = solve_qp_equation_poles(r, P, alg.e[q.orbital] + d.static[q.orbital, q.orbital].real)
        errors.append(abs(q.energy - w))
    worst = np.max(errors)
    return check(worst < HOUSE_TOL, "LiH/STO-3G, ncore = 1: cycle 1 from 'HF' equals the house pole sums on the "
                 'active space', f'{worst:.1e} Ha')


def refused(fn, text):
    try:
        fn()
    except ValueError as err:
        return text in str(err)
    return False


def check_refusals():
    mf = rhf('O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587', '6-31g')
    ok = check(all(refused(lambda k=k: from_pyscf(mf, ncore=k), 'a non-negative integer') for k in (-1, 1.5, True)),
               'an ncore that is negative, not an integer or True is refused')
    ok &= check(refused(lambda: from_pyscf(mf, ncore=5), 'the core must be doubly occupied'),
                'an ncore at the occupied orbitals is refused')
    ne = rhf('Ne 0 0 0', '6-31g')
    ok &= check(refused(lambda: from_pyscf(ne, ncore=3), 'splits the degenerate level')
                and from_pyscf(ne, ncore=1).norb == 2 * 8,
                'an ncore that splits a degenerate level (Ne/6-31G, ncore = 3 inside 2p) is refused, ncore = 1 is not')
    unrun = scf.RHF(mf.mol)
    unrun.mo_coeff = mf.mo_coeff
    ok &= check(refused(lambda: from_pyscf(unrun, ncore=1), 'needs the mean field\'s occupations'),
                'a frozen core for a mean field without occupations is refused')
    fitted = scf.RHF(mf.mol).density_fit().run(conv_tol=1e-10)
    ok &= check(all(refused(lambda k=k: from_pyscf(fitted, ncore=k), 'with_df') for k in (0, 1)),
                'a density-fitted mean field is refused, with a frozen core and without (pyscf would build the '
                'active space on the fitted integrals)')
    return ok


def run():
    warnings.simplefilter('ignore')
    print('-- 1. the active space of the FCI split')
    ok = check_against_the_fci_split()
    print('\n-- 2. cycle 1 on an active space')
    ok &= check_cycle_one()
    print('\n-- 3. refusals')
    ok &= check_refusals()
    print('\nALL PASSED' if ok else '\nFAILURES DETECTED')
    return ok


def test_hedin_cycles_active_space():
    assert run()


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
