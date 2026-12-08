"""Neutral excitations of the Hedin cycles on the Hubbard dimer (t = 1): TEST_PLAN's Tier 4 for the cycle-based
schemes, on the asymmetric dimer and at three U (milestone 6, stage C, slow).

As tests/test_hedin_cycles_dimer_excitations.py (its symbols, grids, exact references and helpers), over
U = 0.1, 0.05 and 0.025, so each error has two slopes (log2 of the error at one U over that at half that U), on the
symmetric dimer (site energies 0 and 0, labelled half filling) and the asymmetric one (site energies 0 and 0.4t, which
holds two electrons too: the site energies break the particle-hole symmetry, not the filling), in the singlet
(density) and triplet (spin density) channels:

1. The cycle-based schemes at half filling, from both starts. Cycle-based I/L and Gamma/W solve a new BSE at G^(1), so
   their cycle 2 moves the pole: the error of the cluster's strongest pole scales as U^3 from (HF) and as U^2 from
   (H), one order above cycle 1's (measured in the stage C prototypes: singlet 2.96 and 2.97 from (HF), 1.84 and 1.92
   from (H), triplet 2.96 and 2.96, 1.94 and 1.97), and the two routes' responses agree to CB_TOL of the cycle-2 change
   (measured 2.6e-11 to 3.4e-9 in the singlet).
2. The asymmetric dimer, cycle-based I/L and both SG schemes from both starts: the cycle-based pole and the SG centroid one
   order up per cycle (measured singlet: cycle-based 3.02 and 3.01 from (HF), 1.93 and 1.97 from (H), SG-I/L 2.86 and
   2.94 from (HF), 1.97 and 1.98 from (H), SG-Gamma/W 3.00 and 3.00, 1.92 and 1.96), cycle-based I/L against
   cycle-based Gamma/W from (HF) at U = 0.1 (measured 1.3e-6 of the change).
3. At half filling the SG schemes' second slopes, from U = 0.05 to 0.025.

Every row also asserts the slope of d_chi from U = 0.1 to 0.05 within CHI_SLOPE_TOL, and reports the second: the
vertex box leaves a U^2 part in chi^(2) whose share grows as U falls (SG-I/L's singlet on the asymmetric dimer from
(HF): 2.74 and 2.58, cycle-based I/L's triplet from (HF): 2.92 and 2.78), while the poles and centroids, which the
box moves less, keep their order at every U. The coefficient fits of 2026-12-08 (seven U from 0.15 to 0.025) put
that part on the box's fermion side, as in the fast file: on the asymmetric dimer from (HF) the U^2 coefficient of
d_chi (the fit from U^2) falls 4.2 to 4.6 times from n_vertex = 32 to 64 in the SG rows (3.79e-4 to 9.0e-5 in
SG-I/L's singlet) and 6.0 and 6.3 times from 16 to 32 in cycle-based I/L's, while m_boson = 256 moves it by under
0.4 %. The centroid of SG-I/L's (HF) singlet on the asymmetric dimer carries a U^2 part too, 1.8 % of its error at
U = 0.025 (c_2 = 8.2e-6 at 154 standard errors), which m_boson = 256 lowers to 2.7e-6 (19 standard errors, under the
fit's bar), a fall of 3.1 where the boson grid's cut falls about 8 times elsewhere, and n_vertex = 64 to 5.6e-6 (12
standard errors): the boson grid is its source on the evidence of one doubling, and the vertex box moves it too.
Since 2026-12-04 d_chi is measured against the exact response at the cycles' beta and the start's chemical potential
(chi_T, the fast file's thermal_reference), not at zero temperature. The d_chi slopes quoted here are against chi_T
(ADA job 1271839 at 54ebb6d). Against the zero-temperature response they were 2.75 and 2.59, and 2.92 and 2.71, its
thermal floor (about 4.3e-8 in chi / U) lowering the second slopes most.

Run: python tests/test_hedin_cycles_dimer_excitations_full.py, or under pytest, on ADA: cycles 1 and 2 of one run take
61 s for cycle-based I/L, 72 s for cycle-based Gamma/W and 2 s for an SG scheme on the workstation (measured on the
asymmetric dimer from (HF) at U = 0.1, one thread), the file makes 19 cycle-based runs, and its one whole run took
2067 s on one thread on ADA (job 1271839, 2019 s in job 1266733).
"""
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import numpy as np

from test_hedin_cycles_dimer_excitations import (CHANNELS, NAMES, SLOPE_TOL, check, errors, exact_dimer, responses,
                                                 slope, thermal_reference)

#: the three U
US = (0.1, 0.05, 0.025)
#: the slope of d_chi from U = 0.1 to 0.05 may miss its order by this much (measured up to 0.26: SG-I/L's singlet on
#: the asymmetric dimer from (HF), 2.74 against chi_T, the vertex box's U^2 part)
CHI_SLOPE_TOL = 0.35
#: cycle-based Gamma/W's chi^(2) against cycle-based I/L's, relative to the cycle-2 change of cycle-based I/L (measured
#: 2.6e-11 to 1.3e-6)
CB_TOL = 1e-4
HALF, OFF = (0.0, 0.0), (0.0, 0.4)


def table(start, eps, schemes):
    """{U: (rows, errors)} over the three U."""
    out = {}
    for U in US:
        rows, _, alg = responses(start, U, schemes, eps=eps)
        out[U] = (rows, errors(rows, U, exact_dimer(U, eps), thermal_reference(U, eps, alg)))
    return out


def check_orders(data, start, schemes, where, quantity):
    """quantity 0 (the strongest pole) for the cycle-based schemes, 1 (the centroid) for the SG schemes."""
    ok = True
    up = 3 if start == 'HF' else 2
    for scheme in schemes:
        for channel in CHANNELS:
            key = (scheme, 2, channel)
            e = [data[U][1][key] for U in US]
            sl = [slope(e[i][quantity], e[i + 1][quantity]) for i in range(2)]
            sc = [slope(e[i][2], e[i + 1][2]) for i in range(2)]
            what = 'strongest pole' if quantity == 0 else 'centroid'
            ok &= check(all(abs(x - up) < SLOPE_TOL for x in sl) and abs(sc[0] - up) < CHI_SLOPE_TOL,
                        f'({start}) {where}, {NAMES[scheme]} cycle 2, {channel}: the {what}\'s error and chi\'s scale '
                        f'as U^{up}', f'{what} {e[0][quantity]:.2e} at U = 0.1, slopes {sl[0]:.2f} {sl[1]:.2f}, '
                        f'd_chi {e[0][2]:.2e}, slopes {sc[0]:.2f} {sc[1]:.2f}')
    return ok


def check_routes(rows, start, where, U):
    """rows holds cycles 1 and 2 of cycle-based I/L and cycle 2 of cycle-based Gamma/W at U."""
    ok = True
    for channel in CHANNELS:
        il, gw, one = (rows[s, n, channel][0] for s, n in (('cb_il', 2), ('cb_gw', 2), ('cb_il', 1)))
        ratio = np.abs(gw - il).max() / np.abs(il - one).max()
        ok &= check(ratio < CB_TOL, f'({start}) {where}, U = {U}, {channel}: cycle-based Gamma/W\'s chi^(2) is '
                    f'cycle-based I/L\'s', f'{ratio:.1e} of the cycle-2 change')
    return ok


def run():
    t0 = time.time()
    ok = True
    print('-- 1. the cycle-based schemes at half filling')
    for start in ('HF', 'H'):
        data = table(start, HALF, ('cb_il', 'cb_gw'))
        ok &= check_orders(data, start, ('cb_il', 'cb_gw'), 'half filling', 0)
        ok &= check_routes(data[US[0]][0], start, 'half filling', US[0])
        print(f'  [{time.time() - t0:.0f} s]')
    print('\n-- 2. the asymmetric dimer (site energies 0 and 0.4t)')
    for start in ('HF', 'H'):
        data = table(start, OFF, ('cb_il', 'sg_il', 'sg_gw'))
        ok &= check_orders(data, start, ('cb_il',), 'asymmetric dimer', 0)
        ok &= check_orders(data, start, ('sg_il', 'sg_gw'), 'asymmetric dimer', 1)
        if start == 'HF':
            rows = dict(data[US[0]][0])
            rows.update(responses(start, US[0], ('cb_gw',), eps=OFF)[0])
            ok &= check_routes(rows, start, 'asymmetric dimer', US[0])
        print(f'  [{time.time() - t0:.0f} s]')
    print('\n-- 3. the SG schemes at half filling over three U')
    for start in ('HF', 'H'):
        ok &= check_orders(table(start, HALF, ('sg_il', 'sg_gw')), start, ('sg_il', 'sg_gw'), 'half filling', 1)
    print(f'\n{time.time() - t0:.0f} s')
    print('ALL PASSED' if ok else 'FAILURES DETECTED')
    return ok


def test_hedin_cycles_dimer_excitations_full():
    assert run()


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
