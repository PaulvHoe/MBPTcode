"""The density responses of the Hedin cycles on the Matsubara axis (milestone 6, stage A, fast).

chi^(n)(i Omega_m) = MatsubaraBackend.density_response(hist, n) is the density response of cycle n in the Coulomb
factors B^P, the response that screens Sigma^(n), read from what cycle n built: M - 1 from the screened interaction
W = sum_PQ B^P M_PQ B^Q on the Gamma/W route, and on the I/L route the legs L^(n) closed with the factors, for SG-I/L
from cycle 2 on L^(n) = G^(n-1) [Gamma^(1) + delta Sigma^(n-1) - delta Sigma^(0)] G^(n-1), the tangent along the map
of the Dyson line G^(n-1) seeded with the start's L^(1). Here G^(n) is the line of cycle n, Sigma^(n) its
self-energy, Gamma^(1) the vertex of the start's L^(1), delta the tangent along the map, Omega_m = 2 m pi / beta a
bosonic Matsubara frequency at the inverse temperature beta, and lambda the Tier 2 scale of the interaction
(v -> lambda v, System.scaled, the start rerun). Its poles are the neutral excitations of cycle n (stage B). The checks,
on closed shells in spatial orbitals:

1. Cycle 1 of every scheme against the Casida forms of TDHF (from (HF)) and the RPA (from (H)),
   chi_PQ(i Omega) = -4 B_P^T [(A + B) + Omega^2 (A - B)^-1]^-1 B_Q, with A and B the Casida blocks of
   LinearResponseSolver on the start's levels and B_P the occupied-empty block of the factor P, at m = 0 to 5 on
   H2/STO-3G and H2/6-31G at beta = 300 / Ha: to 1e-13 of the largest entry (measured 2.3e-16 to 4.2e-15). Cycle 1's
   kernel is static and its line a model line, so the Matsubara response is exact at every transfer but for the
   temperature: the start from (H) of H2/6-31G has its levels 0.17 Ha from the chemical potential, and at
   beta = 120 / Ha the intraband term -beta f (1 - f) of its pairs (f the Fermi function) leaves 5.7e-7.
2. SG-I/L's chi^(2) and chi^(3), read from the tangent along the map that the cycle took, against the tangent engine's
   own tangent of the Dyson line (density_response's other path, taken here by handing it an equal but distinct
   Sigma^(0)), from both starts on H2/STO-3G: to 1e-14 relative (measured 1.9e-16 and 1.8e-16). Also other_hartree's
   chi^(2) equal to that of the run it comes from (bitwise: cycle 2's screening is shared), and the refusals.
3. The identities at lambda = 1 on H2/STO-3G (beta = 60 / Ha, n_fermion = m_boson = 32) at m = 0 to 3, relative to
   |chi^(2) - chi^(1)| there: SG-Gamma/W without its lag equals SG-I/L, and cycle-based Gamma/W equals cycle-based I/L,
   to the truncation of their sums, below IDENTITY_TOL at a box of 8 fermion frequencies by 4 transfers (measured
   4.3e-4 and 1.4e-3 for the SG pair from (H) and (HF), 6.3e-5 and 9.4e-4 for the cycle-based pair), the SG pair's
   gap falling when the box doubles (to 2.7e-4 and 9.1e-4). The cycle-based pair's gap is the routes' truncation of
   their internal boson sums, as for their self-energies (tests/test_hedin_cycles_matsubara): it falls with the
   boson grid at the lowest transfers. SG-I/L differs from cycle-based I/L by more than 1e-2 of the change (measured
   0.22 and 0.13), so the identities are not met by accident.
4. Tier 2 on H2/STO-3G (beta = 20 / Ha, n_fermion = 32, m_boson = 64, a box of 8 by 4) at lambda = 0.1, 0.05 and 0.025,
   with chi taken in the whitened factors divided by lambda (the factors scale as sqrt(lambda), so its orders are those
   of the orbital response) over m = 0 to 3: successive cycles' changes chi^(n) - chi^(n-1) scale as lambda^(n-1) from
   (H) and lambda^n from (HF), one order below Sigma's (chi^(1) from (H), the RPA, is wrong at lambda^1), for cycle 2
   of every scheme and cycle 3 of the SG schemes, and the schemes' differences at cycle 2 as lambda^2 and lambda^3, read
   from the extrapolated slope 2 s_2 - s_1 (s_1 and s_2 the slopes of log norm against log lambda between successive
   lambda) within SLOPE_TOL. Measured: 0.99 for cycle 2 of every scheme and 1.99 and 2.00 for cycle 3 of the SG
   schemes from (H), 2.00 and 3.00 from (HF), the schemes' differences 1.98 to 2.00 from (H) and 3.00 from (HF). The
   boson grid is twice the fermion grid: at m_boson = 32 its cut leaves a lambda^2 part in the cycle-2 difference of
   SG-I/L and cycle-based Gamma/W from (HF), 0.84 % of it at lambda = 0.025 (1.7 % at 0.0125) by the coefficients of
   tests/coupling_orders.py, which falls 8 times per doubling of m_boson. The two cycle-based routes differ by their
   cut, at lambda^2 from both starts by the slopes (reported): 1.3e-7 of the change at lambda = 0.1 from (H), eight
   times less than at m_boson = 32. The coefficients leave this cut unresolved at m_boson = 64 (a lambda part of 1.6 %
   at 1.5 standard errors beside c_2 at 59 and 60 from (H) and (HF)), as it falls toward the noise of the runs.

Run: python tests/test_hedin_cycles_responses.py (40 s and 0.2 GB on one thread), or under pytest.
"""
import itertools
import os
import sys
import time
import warnings
from dataclasses import replace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import numpy as np
from pyscf import gto, scf

from test_hedin_cycles_matsubara import check
from src.SingleReference.HedinCycles.matsubara.backend import MatsubaraBackend
from src.SingleReference.HedinCycles.matsubara.grids import Grids
from src.SingleReference.HedinCycles.matsubara.systems import from_pyscf
from src.SingleReference.HedinCycles.schemes import SCHEMES, other_hartree, run_cycles
from src.SingleReference.LinearResponse.linear_response import LinearResponseSolver

#: cycle 1 against the Casida forms, relative to the largest entry (rounding: measured 2.3e-16 to 4.2e-15)
CASIDA_TOL = 1e-13
#: the fast path of SG-I/L's chi against the tangent engine's line tangent, relative (rounding: measured 1.9e-16)
ENGINE_TOL = 1e-14
#: the two identities' gaps at m = 0 to 3 at the small box, relative to |chi^(2) - chi^(1)| (measured up to 1.4e-3,
#: the truncation of the box and of the boson grid)
IDENTITY_TOL = 3e-3
#: the extrapolated slopes may miss their powers by this much (as tests/test_hedin_cycles_tier2)
SLOPE_TOL = 0.12
LAMBDAS = (0.1, 0.05, 0.025)
#: Tier 2's grids, the boson grid twice the fermion grid: at m_boson = 32 its cut leaves a lambda^2 part in the cycle-2
#: difference of SG-I/L and cycle-based Gamma/W from (HF), 0.84 % of it at lambda = 0.025 and 1.7 % at 0.0125 by the
#: coefficients of tests/coupling_orders.py, which falls 8 times per doubling of m_boson (0.11 % and 0.22 % at 64)
TIER2_GRIDS = Grids(beta=20.0, n_fermion=32, n_vertex=8, m_boson=64, m_vertex=4)
NAMES = {'sg_il': 'SG-I/L', 'sg_gw': 'SG-Gamma/W', 'cb_gw': 'cycle-based Gamma/W', 'cb_il': 'cycle-based I/L'}


def molecule(atom, basis):
    """A closed-shell molecule in spatial orbitals (System.spin = 2)."""
    mf = scf.RHF(gto.M(atom=atom, basis=basis, verbose=0)).run(conv_tol=1e-12)
    return from_pyscf(mf, f'{atom}/{basis}', spin_adapted=True)


H2 = ('H 0 0 0; H 0 0 0.74', 'sto-3g')
H2_631G = ('H 0 0 0; H 0 0 0.74', '6-31g')


def casida_response(alg, start, Ws):
    """-4 B_P^T [(A + B) + W^2 (A - B)^-1]^-1 B_Q for each W, on the start's levels and factors (TDHF from 'HF', the
    RPA from 'H')."""
    nocc = alg.start.nocc
    B = np.asarray(alg.ctx.B).real
    A_, B_ = LinearResponseSolver(alg.start.e, coeff_df=B).build_casida_matrices(nocc, lBSE=start == 'HF')
    A_, B_ = np.asarray(A_), np.asarray(B_)
    Bov = B[:, :nocc, nocc:].reshape(B.shape[0], -1)
    apb, amb_inv = A_ + B_, np.linalg.inv(A_ - B_)
    return np.array([-4.0 * Bov @ np.linalg.solve(apb + W ** 2 * amb_inv, Bov.T) for W in Ws])


def check_cycle_one():
    ok = True
    g = Grids(beta=300.0, n_fermion=16, n_vertex=4, m_boson=16, m_vertex=2)
    ms = range(6)
    for name, (atom, basis) in (('H2/STO-3G', H2), ('H2/6-31G', H2_631G)):
        system = molecule(atom, basis)
        for start in ('HF', 'H'):
            alg = MatsubaraBackend(system, start, g)
            ref = casida_response(alg, start, alg.grids.omega(np.array(ms)))
            idx = [alg.grids.boson_index(m) for m in ms]
            errs = {}
            for scheme in SCHEMES:
                chi = alg.density_response(run_cycles(alg, scheme, start, 1), 1).data[idx]
                errs[scheme] = np.abs(chi - ref).max() / np.abs(ref).max()
            worst = max(errs.values())
            ok &= check(worst < CASIDA_TOL, f'{name} ({start}): chi^(1) of every scheme is the Casida '
                        f'{"TDHF" if start == "HF" else "RPA"} response at m = 0 to 5',
                        f'{worst:.1e} of the largest entry {np.abs(ref).max():.2e}')
    return ok


def check_engine_and_history():
    ok = True
    system = molecule(*H2)
    g = Grids(beta=60.0, n_fermion=32, n_vertex=8, m_boson=32, m_vertex=4)
    for start in ('H', 'HF'):
        alg = MatsubaraBackend(system, start, g)
        hist = run_cycles(alg, 'sg_il', start, 3)
        # an equal but distinct Sigma^(0): the Dyson lines no longer refer to it, so the engine takes their tangents
        other = replace(hist, sigmas=[hist.sigmas[0] + alg.zero_self_energy()] + hist.sigmas[1:])
        errs = []
        for n in (2, 3):
            fast, engine = alg.density_response(hist, n).data, alg.density_response(other, n).data
            errs.append(np.abs(fast - engine).max() / np.abs(engine).max())
        ok &= check(max(errs) < ENGINE_TOL, f'({start}) SG-I/L: chi^(2) and chi^(3) from the cycles\' tangents equal '
                    f'the tangent engine\'s line tangents', ', '.join(f'{e:.1e}' for e in errs) + ' relative')
        cb = run_cycles(alg, 'cb_il', start, 2)
        same = np.array_equal(alg.density_response(other_hartree(alg, cb), 2).data, alg.density_response(cb, 2).data)
        ok &= check(same, f'({start}) other_hartree\'s chi^(2) is that of the run it comes from', 'bitwise')
        refused = []
        for bad in (0, 3, True, 1.0):
            try:
                alg.density_response(cb, bad)
            except ValueError as e:
                refused.append('cycle 1 .. 2' in str(e))
        ok &= check(len(refused) == 4 and all(refused), f'({start}) a cycle outside 1 .. 2 refused (0, 3, True, 1.0)',
                    f'{sum(refused)} of 4 by their message')
    return ok


def identity_gaps(system, start, nv, mv):
    """The two identities' gaps and SG-I/L against cycle-based I/L at m = 0 to 3, relative to |chi^(2) - chi^(1)|."""
    alg = MatsubaraBackend(system, start, Grids(beta=60.0, n_fermion=32, n_vertex=nv, m_boson=32, m_vertex=mv))
    low = [alg.grids.boson_index(m) for m in range(4)]
    runs = {s: run_cycles(alg, s, start, 2) for s in ('sg_il', 'cb_gw', 'cb_il')}
    runs['nolag'] = run_cycles(alg, 'sg_gw', start, 2, lag=False)
    chi = {k: [alg.density_response(h, n).data[low] for n in (1, 2)] for k, h in runs.items()}
    scale = np.abs(chi['sg_il'][1] - chi['sg_il'][0]).max()
    return {'lag': np.abs(chi['nolag'][1] - chi['sg_il'][1]).max() / scale,
            'routes': np.abs(chi['cb_gw'][1] - chi['cb_il'][1]).max() / scale,
            'apart': np.abs(chi['sg_il'][1] - chi['cb_il'][1]).max() / scale}


def check_identities():
    ok = True
    system = molecule(*H2)
    for start in ('H', 'HF'):
        small, large = identity_gaps(system, start, 8, 4), identity_gaps(system, start, 16, 8)
        ok &= check(small['lag'] < IDENTITY_TOL and large['lag'] < small['lag'],
                    f'({start}) chi^(2): SG-Gamma/W without its lag = SG-I/L to the box\'s truncation',
                    f"{small['lag']:.1e} of the change at a box of 8 by 4, {large['lag']:.1e} at 16 by 8")
        ok &= check(small['routes'] < IDENTITY_TOL,
                    f'({start}) chi^(2): cycle-based Gamma/W = cycle-based I/L to the routes\' truncation',
                    f"{small['routes']:.1e} of the change")
        ok &= check(small['apart'] > 1e-2, f'({start}) chi^(2): SG-I/L apart from cycle-based I/L',
                    f"{small['apart']:.1e} of the change")
    return ok


def tier2_norms(system, start):
    """{key: [norm at each lambda]} for successive changes (scheme, n) and the schemes' differences at cycle 2."""
    low = [TIER2_GRIDS.boson_index(m) for m in range(4)]
    norms = {}
    for lam in LAMBDAS:
        alg = MatsubaraBackend(system.scaled(lam), start, TIER2_GRIDS)
        chi = {}
        for scheme in SCHEMES:
            cycles = 3 if scheme.startswith('sg') else 2
            hist = run_cycles(alg, scheme, start, cycles)
            chi[scheme] = [alg.density_response(hist, n).data[low] / lam for n in range(1, cycles + 1)]
            for n in range(2, cycles + 1):
                norms.setdefault((scheme, n), []).append(np.linalg.norm(chi[scheme][n - 1] - chi[scheme][n - 2]))
        for a, b in itertools.combinations(SCHEMES, 2):
            norms.setdefault((a, b), []).append(np.linalg.norm(chi[a][1] - chi[b][1]))
    return norms


def check_tier2():
    ok = True
    system = molecule(*H2)
    for start in ('H', 'HF'):
        for key, v in tier2_norms(system, start).items():
            s1, s2 = (np.log2(v[i] / v[i + 1]) for i in (0, 1))
            detail = ', '.join(f'{x:.2e}' for x in v) + f', slopes {s1:.2f}, {s2:.2f}, extrapolated {2 * s2 - s1:.2f}'
            if isinstance(key[1], int):
                p = key[1] - 1 + (start == 'HF')
                what = f'{NAMES[key[0]]}, chi^({key[1]}) - chi^({key[1] - 1})'
            else:
                p = 2 + (start == 'HF')
                what = f'cycle 2, {NAMES[key[0]]} - {NAMES[key[1]]}'
                if set(key) == {'cb_gw', 'cb_il'}:
                    print(f'  [report] ({start}) {what}, the routes\' cut   ({detail})')
                    continue
            ok &= check(abs(2 * s2 - s1 - p) < SLOPE_TOL, f'({start}) {what} scales as lambda^{p}', detail)
    return ok


def run():
    warnings.simplefilter('ignore')
    t0 = time.time()
    print('-- 1. cycle 1 against the Casida forms of TDHF and the RPA')
    ok = check_cycle_one()
    print(f'\n-- 2. SG-I/L\'s tangents against the engine, other_hartree and the refusals   [{time.time() - t0:.0f} s]')
    ok &= check_engine_and_history()
    print(f'\n-- 3. the identities at lambda = 1   [{time.time() - t0:.0f} s]')
    ok &= check_identities()
    print(f'\n-- 4. Tier 2   [{time.time() - t0:.0f} s]')
    ok &= check_tier2()
    print(f'\n{time.time() - t0:.0f} s')
    print('\nALL PASSED' if ok else '\nFAILURES DETECTED')
    return ok


def test_hedin_cycles_responses():
    assert run()


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
