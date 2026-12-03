"""The D(0) proxy of the Hedin cycles on the Hubbard dimer (t = 1): excitations.static_ratio (milestone 6, stage D,
fast).

Symbols. chi^(n)(0) is cycle n's static response in the on-site factors at Omega = 0, the density response
(MatsubaraBackend.density_response, the singlet channel) or the spin-density response (spin_response, the triplet
channel). U is the on-site interaction, (H) and (HF) the two starts, and r^(n) the eigenvalues of
chi^(n)(0) [chi^(1)(0)]^-1 on the modes of -chi^(1)(0) above HEDIN_STATIC_RATIO_RCOND of its largest (static_ratio).
The dimer has two factors in each channel: the total charge (or total spin), which no static field moves in a gapped
system at a low temperature, and the staggered one, which carries the excitation near 2t. r_exact is the same ratio
for the exact chi(0) (a full CI, tests/test_hedin_cycles_dimer_excitations) through the start's modes. At beta = 20,
n_fermion 32, n_vertex 16, m_boson 64 and m_vertex 4, at half filling and with site energies 0 and 0.4t:

1. Cycle 1: r^(1) = 1 for the four schemes, both starts and both channels, to IDENTITY_TOL (measured 3.3e-16).
2. The modes: one mode kept in each channel, the total one below the cut (its eigenvalue of -chi^(1)(0) at 9.1e-8 of
   the kept one at half filling and 6.8e-8 off it), and at half filling the staggered factor vector (1, -1)/sqrt 2 to
   1e-10 (measured exact), where r^(2) equals the Rayleigh quotient of chi^(2)(0) over chi^(1)(0) on that vector to
   IDENTITY_TOL (an independent route, measured 4.2e-16).
3. The orders: r^(2) - 1 scales as U^2 from (HF) and as U from (H) for SG-I/L, SG-Gamma/W and cycle-based I/L at
   U = 0.1, 0.05 and 0.025 (both slopes within SLOPE_TOL): the cycle-2 change of the response at the pairs, the
   factors' own U dividing out. Measured: slopes 1.90 to 2.02 from (HF), 0.88 to 1.01 from (H).
4. Reported: r^(1) - r_exact and r^(2) - r_exact at the three U. From (HF) r^(1) - r_exact falls as U^2 and
   r^(2) - r_exact with slopes 2.4 to 2.9 (U^3 is due, the vertex box of 16 leaving a U^2 part, as stage C's d_chi),
   from (H) as U and U^2 (slopes 1.86 to 2.04).

Run: python tests/test_hedin_cycles_static_ratio.py (39 s and 0.24 GB on one thread), or under pytest.
"""
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import numpy as np

from test_hedin_cycles_dimer_excitations import exact_dimer, exact_response
from test_hedin_cycles_matsubara import check
from src.SingleReference.HedinCycles.matsubara.backend import MatsubaraBackend
from src.SingleReference.HedinCycles.matsubara.excitations import static_ratio
from src.SingleReference.HedinCycles.matsubara.grids import Grids
from src.SingleReference.HedinCycles.matsubara.systems import hubbard_dimer
from src.SingleReference.HedinCycles.schemes import SCHEMES, run_cycles

GRIDS = Grids(beta=20.0, n_fermion=32, n_vertex=16, m_boson=64, m_vertex=4)
US = (0.1, 0.05, 0.025)
#: r^(1) = 1 and the Rayleigh route, relative (rounding)
IDENTITY_TOL = 1e-12
#: a slope of r^(2) - 1 may miss its order by this much
SLOPE_TOL = 0.25
FILLINGS = {'half filling': (0.0, 0.0), 'site energies 0 and 0.4t': (0.0, 0.4)}
CHANNELS = ('singlet', 'triplet')
NAMES = {'sg_il': 'SG-I/L', 'sg_gw': 'SG-Gamma/W', 'cb_gw': 'cycle-based Gamma/W', 'cb_il': 'cycle-based I/L'}
ORDERED = ('sg_il', 'sg_gw', 'cb_il')


def static_responses(start, U, eps, schemes):
    """{(scheme, channel): [chi^(1)(0), chi^(2)(0)]} on the dimer."""
    alg = MatsubaraBackend(hubbard_dimer(1.0, U, eps=eps), start, GRIDS)
    m0 = int(GRIDS.boson_index(np.array([0]))[0])
    out = {}
    for scheme in schemes:
        hist = run_cycles(alg, scheme, start, 2)
        for channel in CHANNELS:
            response = alg.density_response if channel == 'singlet' else alg.spin_response
            out[scheme, channel] = [response(hist, n).data[m0] for n in (1, 2)]
    return out


def exact_static(U, eps, channel):
    omega, dens = exact_dimer(U, eps)
    d = dens[channel]
    keep = (d ** 2).sum(axis=1) > 1e-14
    return exact_response(omega[keep], d[keep], np.array([0.0]))[0]


def run():
    t0 = time.time()
    ok = True
    staggered = np.array([1.0, -1.0]) / np.sqrt(2.0)
    data = {}
    for where, eps in FILLINGS.items():
        for start in ('HF', 'H'):
            for U in US:
                data[where, start, U] = static_responses(start, U, eps, SCHEMES if U == US[0] else ORDERED)
    print(f'-- 1. cycle 1 and 2. the modes   [{time.time() - t0:.0f} s]')
    for where, eps in FILLINGS.items():
        worst, kept, gaps, ray, vec = 0.0, set(), [], 0.0, 0.0
        for start in ('HF', 'H'):
            for (scheme, channel), (chi1, chi2) in data[where, start, US[0]].items():
                one, two = static_ratio(chi1, chi1), static_ratio(chi2, chi1)
                worst = max(worst, np.abs(one.values - 1.0).max())
                kept.add(len(two.values))
                s = np.sort(np.linalg.eigvalsh(-chi1.real))[::-1]
                gaps.append(s[1] / s[0])
                if eps == (0.0, 0.0):
                    vec = max(vec, min(np.abs(two.basis[:, 0] - staggered).max(),
                                       np.abs(two.basis[:, 0] + staggered).max()))
                    q = (staggered @ chi2 @ staggered) / (staggered @ chi1 @ staggered)
                    ray = max(ray, abs(two.values[0] - q) / abs(q))
        ok &= check(worst < IDENTITY_TOL, f'{where}, U = {US[0]}: r^(1) = 1 in every scheme, start and channel',
                    f'{worst:.1e}')
        ok &= check(kept == {1}, f'{where}: one mode kept in every channel (the total one below the cut)',
                    f'modes kept {sorted(kept)}, the dropped eigenvalue of -chi^(1)(0) at {max(gaps):.1e} of the kept one')
        if eps == (0.0, 0.0):
            ok &= check(vec < 1e-10 and ray < IDENTITY_TOL, f'{where}: the kept mode is the staggered factor vector, '
                        'and r^(2) is the Rayleigh quotient on it', f'vector {vec:.1e}, quotient {ray:.1e}')
    print(f'\n-- 3. the orders of r^(2) - 1 and 4. against the exact ratio   [{time.time() - t0:.0f} s]')
    for where, eps in FILLINGS.items():
        for start in ('HF', 'H'):
            up = 2 if start == 'HF' else 1
            for scheme in ORDERED:
                for channel in CHANNELS:
                    change, err1, err2 = [], [], []
                    for U in US:
                        chi1, chi2 = data[where, start, U][scheme, channel]
                        r2 = static_ratio(chi2, chi1).values[0]
                        exact = static_ratio(exact_static(U, eps, channel), chi1).values[0]
                        change.append(abs(r2 - 1.0))
                        err1.append(abs(1.0 - exact))
                        err2.append(abs(r2 - exact))
                    sl = [np.log2(change[i] / change[i + 1]) for i in range(2)]
                    ok &= check(all(abs(x - up) < SLOPE_TOL for x in sl),
                                f'({start}) {where}, {NAMES[scheme]}, {channel}: r^(2) - 1 scales as U^{up}',
                                ', '.join(f'{x:.2e}' for x in change) + f', slopes {sl[0]:.2f} {sl[1]:.2f}')
                    print(f'  [report] ({start}) {where}, {NAMES[scheme]}, {channel}: r^(1) - r_exact '
                          + ', '.join(f'{x:.2e}' for x in err1) + '; r^(2) - r_exact '
                          + ', '.join(f'{x:.2e}' for x in err2) + ', slopes '
                          + ' '.join(f'{np.log2(err2[i] / err2[i + 1]):.2f}' for i in range(2)))
    print(f'\n{time.time() - t0:.0f} s')
    print('ALL PASSED' if ok else 'FAILURES DETECTED')
    return ok


def test_hedin_cycles_static_ratio():
    assert run()


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
