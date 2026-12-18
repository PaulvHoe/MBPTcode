"""The screened tadpole T_c of G0W0@HF (`screened_tadpole`,
src/SingleReference/GW/screened_tadpole.py): what is held.

1. The FCI split's density side, as the ADA panel recorded it (FCI_SPLIT_PANEL below, full
   precision): T_c, its bare part and the G0W0@HF IP of He and H2 in cc-pVDZ and cc-pVTZ
   (ncore = 0, so the FCI split's active space is the whole space) and of HF/6-31G with ncore = 1
   (the 1pi HOMO and the 3sigma), on the panel's own SCF, each to PANEL_BAR: 7.3e-13 (T_c),
   1.5e-12 (bare) and 3.4e-11 eV (IP) measured at worst, all HF/6-31G.
2. The dense route: on H2O/6-31G (ncore = 0 and 1; the three highest occupied orbitals) T_c, its
   bare part and the unscreened Hartree-exchange shift equal the FCI split's four-index formulas
   (its linearized_gw_density on its Casida residues; W_RPA(0) from
   static_screened_coulomb_chemist; J and K of dD_lin) to CROSS_PATH_RTOL: 2.2e-14 relative
   measured, the exact factor against the four-index integrals.
3. The density: dD_lin is the house's unrelaxed GW density (casida_unrelaxed_blocks, RPA, dense
   integrals) on H2O/6-31G to CROSS_PATH_RTOL (7.1e-14 relative, the ov block, whose house form
   adds <i|Sigma_x - v_x|a>, zero on HF to rounding), its trace 0 to WEIGHT_SUM_BAR, and the same
   for blocks of 1, 7 and every state (6.1e-16 relative). It is symmetric as two computations of
   one number are equal (`tests.pins.assert_same`): its oo and vv blocks are products A^T A,
   bitwise symmetric on one BLAS and only to rounding on another (ADA's, two threads).
4. The G0W0@HF root is `calc_qp_energy`'s (df=False, eta=0) to HOUSE_SCAN_BAR, as the FCI split's
   RPA rung (2.4e-8 eV measured, H2O/6-31G HOMO and HOMO-1), and the corrected IP is
   IP[G0W0] - T_c to SPLIT_SUM_BAR.
5. A fitted factor: df_coeff from mf.density_fit(auxbasis='cc-pvdz-ri') on the exact orbitals of
   H2O/cc-pVDZ gives T_c within RI_BAR of the exact factor (3.4e-4 eV measured at worst), and the
   same mean field with that fit attached (mf.with_df) gives the same record to the bit.
6. Refusals before any work (ValueError naming the argument): a UHF, ROHF, Kohn-Sham, solvated,
   environment-carrying or unconverged mean field (a gas phase marked by `NoEnvironment` is
   accepted), an open shell, a non-aufbau occupation, a basis without virtuals; ncore, orbitals,
   block and df_coeff outside their ranges; an ncore that splits a degenerate occupied level
   (HF/6-31G's pi pair); an exact factor above SCREENED_TADPOLE_EXACT_FACTOR_GB.
7. Nothing existing changes: the mean field's arrays are bitwise their copies after a run; the
   default orbitals are the FCI split's (HF/6-31G: the HOMO and the 3sigma); the record survives a
   JSON round trip.

Run: python tests/test_screened_tadpole.py, or under pytest.
"""
import functools
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pytest
from pyscf import dft, gto, scf

from src.Base.environment_seam import NoEnvironment, attach_environment
from src.Base.numerics.constants import HARTREE_TO_EV
from src.Base.pyscf.pyscf_interface import get_density_fitting_coefficients
import src.SingleReference.GW.fci_vertex_split as FVS
import src.SingleReference.GW.screened_tadpole as ST
from src.Base.pyscf.pyscf_interface import get_spin_factor
from src.SingleReference.GW.density_matrix import casida_screening, casida_unrelaxed_blocks
from src.SingleReference.GW.qp_energy import calc_qp_energy
from src.SingleReference.GW.screened_tadpole import screened_tadpole
from src.SingleReference.LinearResponse.linear_response import static_screened_coulomb_chemist
from src.environments.environment import PointCharges
from tests.pins import CROSS_PATH_RTOL, assert_same, bitwise_arrays
from tests.reference_scf import rhf_conv_1e12

#: eV. The ADA panel's numbers against this module on the panel's SCF: two codes, two machines,
#: one orbital set: 7.3e-13 (T_c), 1.5e-12 (bare), 3.4e-11 eV (the G0W0 IP) measured at worst.
PANEL_BAR = 1e-9
#: eV. The G0W0 root against `calc_qp_energy`'s Casida route, whose graphical scan stops at
#: QP_GRAPHICAL_TOL = 1e-8 Ha: 2.4e-8 eV measured (H2O/6-31G HOMO), as the FCI split's test.
HOUSE_SCAN_BAR = 1e-6
#: The trace of dD_lin, 0 by construction: 6e-18 measured.
WEIGHT_SUM_BAR = 1e-12
#: eV. IP[G0W0] - T_c against the record's corrected IP, an identity: 0 measured.
SPLIT_SUM_BAR = 1e-12
#: eV. T_c on a cc-pvdz-ri fit against the exact factor, H2O/cc-pVDZ: 3.4e-4 eV measured at worst
#: (HOMO-1; 2.8e-4 the HOMO, 6.3e-5 the HOMO-2), the fit's own error and not a code path.
RI_BAR = 2e-3

#: The panel's geometries (Angstrom), as its panel.py holds them.
GEOMETRIES = {'He': 'He 0 0 0', 'H2': 'H 0 0 0; H 0 0 0.741', 'HF': 'F 0 0 0; H 0 0 0.917',
              'H2O': 'O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692'}

#: The FCI split's density side as the ADA panel recorded it: fci_vertex_split's record of
#: AutomaticEquationGenerator's job folder fci_split_ada_2026-11 (jobs 1251888-1251891, results
#: collected 2026-11-25, results/<label>.json), per orbital (full-MO numbering)
#: density['tc_ev'], density['tc_bare_ev'] and rungs['rpa']['ip_ev'], in eV; the SCF is
#: `panel_rhf`'s, which every one of these reached by DIIS, stable.
FCI_SPLIT_PANEL = {
    ('He', 'cc-pvdz', 0): {0: (-0.04593416900672553, -0.0618473313325478, 24.360369962930765)},
    ('He', 'cc-pvtz', 0): {0: (0.021843215374197547, 0.03640382615485366, 24.573997930566033)},
    ('H2', 'cc-pvdz', 0): {0: (0.0353463063455681, 0.043828038236377896, 16.251060101346425)},
    ('H2', 'cc-pvtz', 0): {0: (0.08379724076714301, 0.11167173870845007, 16.479725379124126)},
    ('HF', '6-31g', 1): {4: (-0.2804308368929511, -0.5332834814217355, 15.389674940534395),
                         2: (-0.22524775922832757, -0.4269824801847037, 19.183886777399405)},
}


@functools.lru_cache(maxsize=None)
def panel_rhf(name, basis):
    """The panel's RHF (its run_split.py): conv_tol 1e-12 Ha, conv_tol_grad 1e-8, 200 cycles."""
    mol = gto.M(atom=GEOMETRIES[name], basis=basis, unit='Angstrom', verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle, mf.verbose = 1e-12, 1e-8, 200, 0
    mf.kernel()
    assert mf.converged
    return mf


@functools.lru_cache(maxsize=None)
def rhf(name, basis):
    """`rhf_conv_1e12` on GEOMETRIES[name]."""
    return rhf_conv_1e12(gto.M(atom=GEOMETRIES[name], basis=basis, verbose=0))


def relative(got, want):
    """max |got - want| / max |want|."""
    got, want = np.asarray(got, float), np.asarray(want, float)
    return float(np.abs(got - want).max() / np.abs(want).max())


# -- 1. the FCI split's panel ---------------------------------------------------------------------

@pytest.mark.parametrize('key', list(FCI_SPLIT_PANEL))
def test_the_panel_density_side_is_reproduced(key):
    name, basis, ncore = key
    want = FCI_SPLIT_PANEL[key]
    rec = screened_tadpole(panel_rhf(name, basis), orbitals=sorted(want, reverse=True),
                           ncore=ncore)
    assert rec['parameters']['factor'] == 'exact' and rec['numerical_flags'] == []
    assert [o['orbital'] for o in rec['orbitals']] == sorted(want, reverse=True)
    for orb in rec['orbitals']:
        tc, bare, ip = want[orb['orbital']]
        assert abs(orb['tc_ev'] - tc) < PANEL_BAR
        assert abs(orb['tc_bare_ev'] - bare) < PANEL_BAR
        assert abs(orb['g0w0']['ip_ev'] - ip) < PANEL_BAR
        assert orb['g0w0']['quasiparticle']


# -- 2. the dense route -------------------------------------------------------------------------

@pytest.mark.parametrize('ncore', [0, 1])
def test_the_factor_route_is_the_four_index_one(ncore):
    mf = rhf('H2O', '6-31g')
    rec = screened_tadpole(mf, orbitals=[4, 3, 2], ncore=ncore)
    _, eri, _, e, m, _ = FVS.active_hamiltonian(mf, ncore)
    omega, xpy = FVS.casida_rungs(e, eri, m)['rpa']
    dD = FVS.linearized_gw_density(e, m, omega, FVS.casida_residues(eri, m, xpy,
                                                                     list(range(len(e)))))
    W0 = static_screened_coulomb_chemist(e, eri, m)
    J = np.einsum('pqrs,rs->pq', eri, dD)
    K = np.einsum('prsq,rs->pq', eri, dD)
    for orb in rec['orbitals']:
        p = orb['active_orbital']
        assert p == orb['orbital'] - ncore
        assert relative(orb['tc_ev'], np.einsum('rs,rs->', W0[p, p], dD) * HARTREE_TO_EV) \
            < CROSS_PATH_RTOL
        assert relative(orb['tc_bare_ev'], J[p, p] * HARTREE_TO_EV) < CROSS_PATH_RTOL
        assert relative(orb['hx_bare_ev'], (J[p, p] - 0.5 * K[p, p]) * HARTREE_TO_EV) \
            < CROSS_PATH_RTOL


# -- 3. the density -----------------------------------------------------------------------------

def test_the_density_is_the_house_gw_density_in_any_blocks():
    mf = rhf('H2O', '6-31g')
    e, m = np.asarray(mf.mo_energy), 5
    B, source = ST.three_index_factor(mf, None)
    assert source == 'exact'
    omega, X, Y = casida_screening(e, m, df_coeff=B, polarizability='RPA')
    rho = ST.transition_densities(B, m, X + Y)
    dD = ST.linearized_gw_density(e, B, m, omega, rho)
    oo, ov, vv = (get_spin_factor('restricted') * b
                  for b in casida_unrelaxed_blocks(mf, mf.mol, e, m, 'RPA', df=False))
    for got, want in ((dD[:m, :m], oo), (dD[:m, m:], ov), (dD[m:, m:], vv)):
        assert relative(got, want) < CROSS_PATH_RTOL
    assert_same(dD, dD.T, unit='1', quantity='vector', label='dD_lin against its transpose')
    assert abs(np.trace(dD)) < WEIGHT_SUM_BAR
    for block in (1, 7, len(omega)):
        assert relative(ST.linearized_gw_density(e, B, m, omega, rho, block), dD) \
            < CROSS_PATH_RTOL
    rec = screened_tadpole(mf, block=1)
    assert rec['parameters']['block_states'] == 1
    assert abs(rec['screening']['trace_dd_lin']) < WEIGHT_SUM_BAR
    assert ST.block_states(5, 8, 40) == 40 and ST.block_states(5, 8, 40, budget_gb=1e-9) == 1


# -- 4. the G0W0 root ---------------------------------------------------------------------------

def test_the_g0w0_root_is_the_house_one():
    mf = rhf('H2O', '6-31g')
    rec = screened_tadpole(mf, orbitals=[4, 3])
    for orb in rec['orbitals']:
        house = float(np.ravel(calc_qp_energy(mf, df=False, eta=0.0, state=orb['orbital']))[0])
        assert abs(orb['g0w0']['ip_ev'] + house) < HOUSE_SCAN_BAR
        assert abs(orb['ip_g0w0_tc_ev'] - (orb['g0w0']['ip_ev'] - orb['tc_ev'])) < SPLIT_SUM_BAR
        assert 0.5 < orb['g0w0']['z'] <= 1.0 and 0.5 < orb['g0w0']['z_linearized'] <= 1.0


# -- 5. a fitted factor -------------------------------------------------------------------------

def test_a_fitted_factor_is_close_and_with_df_is_the_same():
    mf = rhf('H2O', 'cc-pvdz')
    exact = screened_tadpole(mf, orbitals=[4, 3, 2])
    fitted_mf = mf.density_fit(auxbasis='cc-pvdz-ri')
    B = get_density_fitting_coefficients(mf.mol, fitted_mf)
    given = screened_tadpole(mf, orbitals=[4, 3, 2], df_coeff=B)
    attached = screened_tadpole(fitted_mf, orbitals=[4, 3, 2])
    assert (exact['parameters']['factor'], given['parameters']['factor'],
            attached['parameters']['factor']) == ('exact', 'given', 'with_df')
    assert given['sizes']['naux'] == attached['sizes']['naux'] == B.shape[0]
    for a, g, w in zip(exact['orbitals'], given['orbitals'], attached['orbitals']):
        assert abs(g['tc_ev'] - a['tc_ev']) < RI_BAR
        assert {k: g[k] for k in ('tc_ev', 'tc_bare_ev', 'hx_bare_ev', 'g0w0')} == {
            k: w[k] for k in ('tc_ev', 'tc_bare_ev', 'hx_bare_ev', 'g0w0')}


# -- 6. refusals --------------------------------------------------------------------------------

def copied(mf):
    """A fresh RHF object holding mf's converged state."""
    new = scf.RHF(mf.mol)
    new.__dict__.update(mf.__dict__)
    return new


def refusal_cases():
    """(label, mean field, keywords, the message's start) of each refusal."""
    hf = rhf('HF', '6-31g')
    mol = hf.mol
    unconverged = scf.RHF(mol)
    triplet = scf.hf.RHF(gto.M(atom='O 0 0 0; O 0 0 1.21', basis='sto-3g', spin=2, verbose=0))
    triplet.converged = True
    shuffled = copied(hf)
    shuffled.mo_occ = np.array(hf.mo_occ)
    shuffled.mo_occ[[4, 5]] = shuffled.mo_occ[[5, 4]]
    charged = attach_environment(copied(hf), PointCharges([[0.0, 0.0, 5.0]], [0.4]))
    helium = rhf('He', 'sto-3g')
    return [('UHF', scf.UHF(mol), {}, r'^mf = UHF'),
            ('ROHF', scf.ROHF(mol), {}, r'^mf = ROHF'),
            ('RKS', dft.RKS(mol), {}, r'^mf\.xc = '),
            ('solvated', scf.RHF(mol).ddCOSMO(), {}, r'^mf\.with_solvent = '),
            ('point charges', charged, {}, r'^mf\.with_screening = PointCharges: '),
            ('unconverged', unconverged, {}, r'^mf\.converged = '),
            ('open shell', triplet, {}, r'^mf\.mol\.spin = 2: '),
            ('non-aufbau', shuffled, {}, r'^mf\.mo_occ: .* aufbau'),
            ('no virtual', helium, {}, r'^mf\.mo_occ: all 1 orbitals occupied'),
            ('ncore = nocc', hf, dict(ncore=5), r'^ncore = 5: '),
            ('ncore < 0', hf, dict(ncore=-1), r'^ncore = '),
            ('ncore float', hf, dict(ncore=1.0), r'^ncore = '),
            ('ncore bool', hf, dict(ncore=True), r'^ncore = '),
            ('ncore splits the pi pair', hf, dict(ncore=4),
             r'^ncore = 4: it splits the degenerate occupied level \[3, 4\]'),
            ('a virtual orbital', hf, dict(orbitals=[5]), r'^orbitals = '),
            ('a virtual orbital as an int', hf, dict(orbitals=5), r'^orbitals = 5: '),
            ('a core orbital', hf, dict(ncore=1, orbitals=[0]), r'^orbitals = '),
            ('twice the HOMO', hf, dict(orbitals=[4, 4]), r'^orbitals = '),
            ('no orbital', hf, dict(orbitals=[]), r'^orbitals = '),
            ('orbital float', hf, dict(orbitals=[4.0]), r'^orbitals = '),
            ('orbital bool', hf, dict(orbitals=[True]), r'^orbitals = '),
            ('a string', hf, dict(orbitals='4'), r'^orbitals = '),
            ('block 0', hf, dict(block=0), r'^block = '),
            ('block float', hf, dict(block=2.0), r'^block = '),
            ('block bool', hf, dict(block=True), r'^block = '),
            ('a factor of the wrong shape', hf, dict(df_coeff=np.zeros((3, 4, 4))),
             r'^df_coeff of shape \(3, 4, 4\): ')]


def no_work(*args, **kwargs):
    raise AssertionError('work started')


def test_every_wrong_input_is_refused_before_any_work(monkeypatch):
    cases = refusal_cases()
    gas = attach_environment(copied(rhf('HF', '6-31g')), NoEnvironment())
    monkeypatch.setattr(ST, 'casida_screening', no_work)
    for label, mf, kw, start in cases:
        with pytest.raises(ValueError, match=start):
            screened_tadpole(mf, **kw)
    monkeypatch.setattr(ST, 'SCREENED_TADPOLE_EXACT_FACTOR_GB', 1e-6)
    monkeypatch.setattr(ST, 'get_density_fitting_coefficients', no_work)
    with pytest.raises(ValueError, match=r'^df_coeff = None on exact integrals: .* 11 orbitals'):
        screened_tadpole(rhf('HF', '6-31g'))
    monkeypatch.setattr(ST, 'SCREENED_TADPOLE_EXACT_FACTOR_GB', 1.0)
    with pytest.raises(AssertionError, match='work started'):       # the gas phase marked
        screened_tadpole(gas)


# -- 7. nothing changes -------------------------------------------------------------------------

def test_the_mean_field_is_untouched_and_the_defaults_are_the_splits():
    mf = rhf('HF', '6-31g')
    kept = [np.array(mf.mo_energy), np.array(mf.mo_coeff), np.array(mf.mo_occ),
            np.array(mf.e_tot)]
    rec = screened_tadpole(mf, ncore=1)
    assert bitwise_arrays([mf.mo_energy, mf.mo_coeff, mf.mo_occ, np.array(mf.e_tot)], kept)
    assert rec['parameters']['orbitals'] == [4, 2]
    assert [o['level'] for o in rec['orbitals']] == [[3, 4], [2]]
    assert screened_tadpole(mf)['parameters']['orbitals'] == [4, 2]


def test_the_record_is_json():
    rec = screened_tadpole(rhf('HF', '6-31g'), ncore=1)
    back = json.loads(json.dumps(rec))
    naux = back['sizes'].pop('naux')
    assert back['sizes'] == {'nmo': 11, 'nocc': 5, 'n_act': 10, 'n_ov': 24}
    assert 0 < naux <= 66                     # the exact factor's rank, at most 11 * 12 / 2
    assert set(back['orbitals'][0]) == {'orbital', 'active_orbital', 'level', 'eps_hf_ev',
                                        'tc_ev', 'tc_bare_ev', 'hx_bare_ev', 'g0w0',
                                        'ip_g0w0_tc_ev'}
    assert set(back['orbitals'][0]['g0w0']) == {'ip_ev', 'z', 'quasiparticle',
                                                'ip_linearized_ev', 'z_linearized'}
    assert set(back['timings_s']) == {'factor', 'casida', 'density', 'screening', 'orbitals',
                                      'total'}


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
