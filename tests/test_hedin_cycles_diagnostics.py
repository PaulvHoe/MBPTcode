"""The per-cycle diagnostics of the Hedin cycles (TEST_PLAN section 8), CycleHistory.diagnostics (fast).

The diagnostics are reported and not asserted by the runs. This file checks what they report against numbers
built another way, on H2/STO-3G (beta = 20 / Ha, n_fermion = m_boson = 32, n_vertex = 8, m_vertex = 4) in spin
orbitals, and in spatial orbitals for the triplet channel:

1. One dict per line, with the keys of MatsubaraBackend.cycle_diagnostics for each scheme and cycle, and empty
   dicts from the 0-D backend.
2. The excess charge of the cycle-1 line: none from 'HF' (7.8e-10 here, the thermal occupation of its levels at
   beta = 20, below 1e-8) and +0.042 from 'H' (above 1e-2), the particle number the Dyson lines do not conserve
   (tests/test_hedin_cycles_size_consistency.py).
3. The start's two BSEs, both entries of start_bse_min from both starts (and start_bse_min_triplet in spatial
   orbitals), against min |eig(1 - K chi(0))| built from the two-electron integrals and the start's levels
   alone: chi_ab = (f_a - f_b) / (e_a - e_b), f the Fermi occupation at beta (-beta f (1 - f) for a degenerate
   pair), and K_(pq),(rs) = a_H s (pq|sr) - a_x (pr|sq) in the start's orbitals, a_H and a_x the kernel's
   Hartree and exchange weights and s the spin factor (I/L: a_H = 1 and a_x = 1 from 'HF', Gamma/W: the
   exchange alone, 1 from 'H'). start_bse_lowest (and its triplet) against the smallest real part of the same
   eigenvalues. To 1e-12. The signed value shows what the modulus hides: on the Hubbard dimer from 'HF' (spatial
   orbitals, beta = 10/t) the RHF triplet's eigenvalue is +0.50 at U = t and -0.50 at U = 3t, beyond its crossing
   at U = 2t, where start_bse_min_triplet reads 0.50 both times.
4. dyson_min against 1 / max over nu of ||G^(n)(i nu) [G^(0)(i nu)]^-1||_2, since (1 - G^(0) dSigma)^-1 =
   G^(n) [G^(0)]^-1, from the lines themselves (to 1e-10, measured to rounding), and screening_min against
   min |eig(1 - P^(2))| of SG-Gamma/W's polarizability rebuilt from G^(1) and Gamma^(2) (to 1e-10).
5. SG-Gamma/W's Hartree-feedback factor 1 + Lambda_H: exactly 1 at cycle 2 with the lag (Lambda_H vanishes
   there) and off 1 by more than 1e-6 without it.
6. The charge SG-Gamma/W's cycle-2 bubble induces: above 1e-3 from both starts (measured 1.5e-2 from 'H' and
   9.2e-3 from 'HF' here, 1.1e-2 and 4.0e-3 at beta = 40 in the size-consistency test), where the start's
   bubble induces none.
7. The thermal flag: from 'H' at beta = 20 the cycle-1 and cycle-2 lines have a level 0.197 and 0.208 Ha from the
   chemical potential (mu_distance, the start's 0.378), occupied far more than the start's, and raise
   'hedin_line_near_mu'. At the default beta (74 / Ha) they do not.

Run: python tests/test_hedin_cycles_diagnostics.py (2 s), or under pytest.
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import numpy as np
from pyscf import gto, scf

from test_hedin_cycles_matsubara import check, h2
from src.SingleReference.HedinCycles import zero_d
from src.SingleReference.HedinCycles.matsubara.backend import MatsubaraBackend
from src.SingleReference.HedinCycles.matsubara.grids import Grids
from src.SingleReference.HedinCycles.matsubara.systems import from_pyscf, hubbard_dimer
from src.SingleReference.HedinCycles.schemes import run_cycles

GRIDS = Grids(beta=20.0, n_fermion=32, n_vertex=8, m_boson=32, m_vertex=4)
KEYS = {0: {'excess_charge', 'mu_distance', 'start_bse_min', 'start_bse_lowest'},
        1: {'excess_charge', 'mu_distance', 'hartree_charge', 'sigma_change', 'dyson_min'}}
SG_GW_KEYS = KEYS[1] | {'screening_min', 'hartree_feedback_min', 'bubble_charge'}


def check_keys(runs):
    ok = True
    for (start, scheme), hist in runs.items():
        expected = [KEYS[0], KEYS[1], SG_GW_KEYS if scheme == 'sg_gw' else KEYS[1]]
        got = [set(d) for d in hist.diagnostics]
        ok &= check(got == expected, f'({start}) {scheme}: one dict of diagnostics per line, with its keys',
                    f'{[sorted(k) for k in got]}')
    hist = run_cycles(zero_d.ZeroDBackend(), 'sg_gw', 'H', 2)
    ok &= check(hist.diagnostics == [{}, {}, {}], 'the 0-D backend reports empty dicts', f'{hist.diagnostics}')
    return ok


def start_bse_reference(alg, triplet=False, signed=False):
    """min |eig(1 - K chi(0))| of the start's I/L and Gamma/W BSEs (with signed=True the smallest real part of the
    eigenvalues) from the integrals and the start's levels alone (no Kernel or Line code): chi_ab = (f_a - f_b) /
    (e_a - e_b), -beta f_a (1 - f_a) for a degenerate pair, and K_(pq),(rs) = a_H s (pq|sr) - a_x (pr|sq) in the
    start's orbitals."""
    C, e, mu, beta = alg.start.C, alg.e, alg.start.mu, alg.grids.beta
    s, N = alg.system.spin, len(alg.e)
    eri = np.einsum('ip,jq,kr,ls,ijkl->pqrs', C, C, C, C, alg.system.eri())
    f = 1.0 / (1.0 + np.exp(beta * (e - mu)))
    de = e[:, None] - e[None, :]
    near = np.abs(de) < 1e-10
    chi = np.where(near, -beta * f[:, None] * (1 - f[:, None]), (f[:, None] - f[None, :]) / np.where(near, 1.0, de))
    hartree = s * np.einsum('pqsr->pqrs', eri).reshape(N * N, N * N)
    exchange = np.einsum('prsq->pqrs', eri).reshape(N * N, N * N)
    a_x = 1.0 if alg.start_name == 'HF' else 0.0
    out = []
    for K in ((0.0 if triplet else 1.0) * hartree - a_x * exchange, -a_x * exchange):
        if not np.any(K):
            out.append(1.0)
            continue
        eig = np.linalg.eigvals(np.eye(N * N) - K * chi.reshape(-1)[None, :])
        out.append(float(eig.real.min() if signed else np.abs(eig).min()))
    return tuple(out)


def check_unstable_start():
    """The signed start_bse_lowest shows an instability that the modulus start_bse_min hides: the Hubbard dimer's
    RHF triplet (spatial orbitals from 'HF', beta = 10/t) has its eigenvalue at +0.50 for U = t and at -0.50 for
    U = 3t, beyond its crossing at U = 2t, where start_bse_min_triplet reads 0.50 both times. Against the reference
    from the integrals and levels."""
    grids = Grids(beta=10.0, n_fermion=32, n_vertex=4, m_boson=32, m_vertex=4)
    got, worst = {}, 0.0
    for U in (1.0, 3.0):
        alg = MatsubaraBackend(hubbard_dimer(1.0, U, spin_adapted=True), 'HF', grids)
        d = alg.cycle_diagnostics(run_cycles(alg, 'sg_il', 'HF', 1), 0)
        got[U] = (d['start_bse_min_triplet'][1], d['start_bse_lowest_triplet'][1])
        worst = max(worst, *(abs(a - b) for a, b in zip(d['start_bse_lowest_triplet'],
                                                         start_bse_reference(alg, triplet=True, signed=True))))
    return check(got[1.0][1] > 0.4 and got[3.0][1] < -0.4 and min(got[1.0][0], got[3.0][0]) > 0.4 and worst < 1e-12,
                 "the dimer's RHF triplet beyond U = 2t: start_bse_lowest negative where start_bse_min is not",
                 f'(min, lowest) at U = t {got[1.0][0]:.4f}, {got[1.0][1]:+.4f}, at U = 3t {got[3.0][0]:.4f}, '
                 f'{got[3.0][1]:+.4f}, against the reference {worst:.1e}')


def dyson_reference(alg, hist, n):
    """The smallest singular value of 1 - G^(0) dSigma^(n) over the fermion grid, from the lines:
    1 / max over nu of ||G^(n) [G^(0)]^-1||_2."""
    nn = alg.grids.fermion_n
    Gn, G0 = hist.lines[n].at(nn), alg.line0.at(nn)
    return float(min(1.0 / np.linalg.norm(a @ np.linalg.inv(b), 2) for a, b in zip(Gn, G0)))


def check_values(runs, algs):
    ok = True
    hf, h = runs['HF', 'sg_gw'].diagnostics, runs['H', 'sg_gw'].diagnostics
    ok &= check(abs(hf[1]['excess_charge']) < 1e-8 and h[1]['excess_charge'] > 1e-2,
                'the excess charge of the cycle-1 line: none from HF, the Dyson line\'s from H',
                f"{hf[1]['excess_charge']:+.1e} and {h[1]['excess_charge']:+.4f}")
    worst, shown = 0.0, []
    for start in ('H', 'HF'):
        for key, signed in (('start_bse_min', False), ('start_bse_lowest', True)):
            got = runs[start, 'sg_gw'].diagnostics[0][key]
            worst = max(worst, *(abs(a - b) for a, b in zip(got, start_bse_reference(algs[start], signed=signed))))
        shown.append(f'{start}: ' + ', '.join(f'{x:.6f}' for x in runs[start, 'sg_gw'].diagnostics[0]['start_bse_min']))
    spatial = from_pyscf(scf.RHF(gto.M(atom='H 0 0 0; H 0 0 0.74', basis='sto-3g', verbose=0)).run(conv_tol=1e-12),
                         'H2/STO-3G', spin_adapted=True)
    for start in ('H', 'HF'):
        d = run_cycles(MatsubaraBackend(spatial, start, GRIDS), 'sg_il', start, 1).diagnostics[0]
        for key, triplet, signed in (('start_bse_min', False, False), ('start_bse_min_triplet', True, False),
                                     ('start_bse_lowest', False, True), ('start_bse_lowest_triplet', True, True)):
            ref = start_bse_reference(MatsubaraBackend(spatial, start, GRIDS), triplet, signed)
            worst = max(worst, *(abs(a - b) for a, b in zip(d[key], ref)))
    ok &= check(worst < 1e-12, "the start's I/L and Gamma/W BSEs (spin orbitals, and singlet and triplet in spatial "
                'orbitals) equal min |eig(1 - K chi(0))| and the smallest real eigenvalue from the integrals and levels',
                f'{worst:.1e}, ' + '; '.join(shown))
    ok &= check_unstable_start()
    dyson = max(abs(d['dyson_min'] - dyson_reference(algs[start], hist, n)) / d['dyson_min']
                for (start, _), hist in runs.items() for n, d in enumerate(hist.diagnostics) if n >= 1)
    hist = runs['HF', 'sg_gw']
    P = algs['HF'].polarizability(hist.lines[1], hist.vertices[2]).data
    screen = min(np.abs(np.linalg.eigvals(np.eye(algs['HF'].ctx.naux) - Pm)).min() for Pm in P)
    ok &= check(dyson < 1e-10 and abs(hist.diagnostics[2]['screening_min'] - screen) < 1e-10,
                'dyson_min equals 1 / max ||G^(n) [G^(0)]^-1|| from the lines, screening_min min |eig(1 - P^(2))|',
                f"{dyson:.1e} relative, screening {hist.diagnostics[2]['screening_min']:.6f} against {screen:.6f}")
    unlagged = run_cycles(algs['HF'], 'sg_gw', 'HF', 2, lag=False).diagnostics[2]
    key = 'hartree_feedback_min'
    ok &= check(hf[2][key] == 1.0 and h[2][key] == 1.0 and abs(1.0 - unlagged[key]) > 1e-6,
                "SG-Gamma/W's Hartree-feedback factor is 1 at cycle 2 with the lag, not without it",
                f'{hf[2][key]}, {h[2][key]}, unlagged {unlagged[key]:.6f}')
    ok &= check(min(hf[2]['bubble_charge'], h[2]['bubble_charge']) > 1e-3,
                'SG-Gamma/W\'s cycle-2 bubble induces a charge', f"{h[2]['bubble_charge']:.1e} (H), "
                f"{hf[2]['bubble_charge']:.1e} (HF)")
    return ok


def check_thermal_flag(runs):
    names = lambda h: [f['flag'] for f in h.numerical_flags]
    warm = runs['H', 'sg_il']
    distance = [d['mu_distance'] for d in warm.diagnostics]
    cold = run_cycles(MatsubaraBackend(h2(), 'H'), 'sg_il', 'H', 2)
    return check(names(warm).count('hedin_line_near_mu') == 2 and 'hedin_line_near_mu' not in names(cold)
                 and distance[1] < 0.6 * distance[0],
                 "(H) the cycles' lines near the chemical potential raise 'hedin_line_near_mu' at beta = 20, "
                 'not at the default beta', 'mu_distance ' + ', '.join(f'{x:.3f}' for x in distance))


def run():
    warnings.simplefilter('ignore')
    algs = {start: MatsubaraBackend(h2(), start, GRIDS) for start in ('H', 'HF')}
    runs = {(start, scheme): run_cycles(algs[start], scheme, start, 2)
            for start in ('H', 'HF') for scheme in ('sg_il', 'sg_gw')}
    print('-- the keys')
    ok = check_keys(runs)
    print('\n-- the values')
    ok &= check_values(runs, algs)
    print('\n-- the thermal flag')
    ok &= check_thermal_flag(runs)
    print('\nALL PASSED' if ok else '\nFAILURES DETECTED')
    return ok


def test_hedin_cycles_diagnostics():
    assert run()


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
