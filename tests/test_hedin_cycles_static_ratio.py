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
   the kept one at half filling and 6.8e-8 with site energies 0 and 0.4t), and at half filling the staggered factor
   vector (1, -1)/sqrt 2 to 1e-10 (measured exact), where r^(2) equals the Rayleigh quotient of chi^(2)(0) over
   chi^(1)(0) on that vector to IDENTITY_TOL (measured 4.2e-16). Check 1 and the Rayleigh quotient hold by
   construction (with one mode kept, static_ratio's whitened 1 x 1 matrix is that quotient), so they guard the
   plumbing, not the algebra. The independent route is the definition: the nonzero eigenvalues of
   chi^(2)(0) pinv(chi^(1)(0)), with numpy's pseudo-inverse cut at HEDIN_STATIC_RATIO_RCOND, equal r^(2) in every
   scheme, start and channel at U = 0.1 within ROUTE_TOL (measured 6.4e-16).
3. The orders: r^(2) - 1 scales as U^2 from (HF) and as U from (H) for SG-I/L, SG-Gamma/W and cycle-based I/L at
   U = 0.1, 0.05 and 0.025 (both slopes within SLOPE_TOL): the cycle-2 change of the response at the pairs, the
   factors' own U dividing out. Measured: slopes 1.90 to 2.02 from (HF), 0.88 to 1.01 from (H).
4. Reported: r^(1) - r_exact and r^(2) - r_exact at the three U. From (HF) r^(1) - r_exact falls as U^2 and r^(2) -
   r_exact with slopes 2.03 to 2.87, where U^3 is due: the vertex box's fermion side leaves a U^2 part in it, as in
   stage C's d_chi. The coefficient fits of 2026-12-08 (tests/coupling_orders.py: sum_k c_k U^k fitted at seven U
   from 0.15 to 0.025, from U^2) give its coefficient at half filling as 5.3e-3, 1.1e-3 and 2.4e-4 at n_vertex = 8,
   16 and 32, the same in every scheme and channel and 4.6 to 4.8 times less per doubling, and 2.6e-5 at 64 (at
   n_fermion = 64), under the fit's bar at 10 standard errors. With the site energies it is 9.8e-4 in the singlet
   and 1.2e-3 in the triplet at 16 and falls 4.1 to 6.3 times per doubling, to 3.8e-5 and 4.3e-5 at 64. At half
   filling n_fermion = 64 alone lowers it by 8 % and m_vertex = 2 leaves it. From (H) the two errors fall as U and
   U^2 (slopes 1.86 to 2.04).
5. Synthetic responses with known ratios: chi^(1) = -Q diag(s) Q^T and chi^(n) = -K W diag(r) W^T K^T plus an
   arbitrary block on the other modes, with Q and W random orthogonal matrices, K the first three columns of Q scaled
   by the square roots of their s, r = (1.3, 0.9, 0.7) and s = (3, 1, 0.5, 1e-9), then the same with a fifth mode
   s = -0.2. static_ratio returns r (both times) and the definition route too (the first time), within ROUTE_TOL
   (measured 6.7e-16 and 1.3e-15). The near-null mode is dropped, and the negative one, a mode past an instability
   of the start, is left out, counted and flagged 'hedin_static_unstable'. A start with every mode negative gives no
   ratio, both modes counted, and the flag.
6. static_ratio_of on SG-I/L's run from (HF) at U = 0.1 and half filling equals static_ratio of the run's own
   responses in both channels, with no flag at beta gap = 40 and one mode kept. At beta = 10 / t (HOT_GRIDS, beta gap
   = 20), where the total mode's thermal remnant is about beta gap exp(-beta gap / 2) = 9e-4 of the staggered mode,
   the cut keeps it (two modes) and static_ratio_of raises 'hedin_static_thermal'.

Run: python tests/test_hedin_cycles_static_ratio.py (39 s and 0.28 GB on one thread), or under pytest.
"""
import os
import sys
import time
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import numpy as np

from test_hedin_cycles_dimer_excitations import exact_dimer, exact_response
from test_hedin_cycles_matsubara import check
from src.SingleReference.HedinCycles.matsubara.backend import MatsubaraBackend
from src.SingleReference.HedinCycles.matsubara.excitations import static_ratio, static_ratio_of
from src.SingleReference.HedinCycles.matsubara.grids import Grids
from src.SingleReference.HedinCycles.matsubara.systems import hubbard_dimer
from src.SingleReference.HedinCycles.schemes import SCHEMES, run_cycles

GRIDS = Grids(beta=20.0, n_fermion=32, n_vertex=16, m_boson=64, m_vertex=4)
US = (0.1, 0.05, 0.025)
#: r^(1) = 1 and the Rayleigh route, relative (rounding)
IDENTITY_TOL = 1e-12
#: a slope of r^(2) - 1 may miss its order by this much
SLOPE_TOL = 0.25
#: the independent routes (the definition and the synthetic responses), relative (measured up to 1.3e-15)
ROUTE_TOL = 1e-12
#: a hotter grid for the thermal flag: beta = 10 / t puts beta gap near 20, where the total mode's remnant,
#: about beta gap exp(-beta gap / 2) = 9e-4 of the staggered one, is far above HEDIN_STATIC_RATIO_RCOND
HOT_GRIDS = Grids(beta=10.0, n_fermion=32, n_vertex=16, m_boson=64, m_vertex=4)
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


def definition_route(chi_n, chi_1):
    """The nonzero eigenvalues of chi_n pinv(chi_1) with pinv's cut at HEDIN_STATIC_RATIO_RCOND of the largest
    singular value: the ratio by its definition, through numpy's pseudo-inverse and a general eigensolver, with none
    of static_ratio's steps (for a start with no unstable mode)."""
    from src.Base.numerics.constants import HEDIN_STATIC_RATIO_RCOND
    r = np.linalg.eigvals(chi_n @ np.linalg.pinv(chi_1, rcond=HEDIN_STATIC_RATIO_RCOND))
    r = r[np.abs(r) > 1e-8 * np.abs(r).max()]
    return r[np.argsort(-r.real, kind='stable')]


def check_synthetic():
    """5. static_ratio on responses built with known ratios."""
    ok = True
    rng = np.random.default_rng(11)
    r_true = np.array([1.3, 0.9, 0.7])
    W, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    worst, worst_def, flags, counts = 0.0, 0.0, [], []
    for s in (np.array([3.0, 1.0, 0.5, 1e-9]), np.array([3.0, 1.0, 0.5, 1e-9, -0.2])):
        n = s.size
        Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
        X = rng.standard_normal((n - 3, n - 3))
        chi_1 = -(Q * s) @ Q.T
        kept = Q[:, :3] * np.sqrt(s[:3])
        chi_n = -(kept @ (W * r_true) @ W.T @ kept.T) - Q[:, 3:] @ (X + X.T) @ Q[:, 3:].T
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            ratio = static_ratio(chi_n, chi_1)
        worst = max(worst, np.abs(ratio.values - r_true).max())
        flags.append([f['flag'] for f in ratio.flags])
        counts.append((len(ratio.values), ratio.unstable))
        if n == 4:
            worst_def = np.abs(definition_route(chi_n, chi_1) - r_true).max()
    ok &= check(worst < ROUTE_TOL and worst_def < ROUTE_TOL and counts == [(3, 0), (3, 1)]
                and flags == [[], ['hedin_static_unstable']],
                'synthetic responses with r = 1.3, 0.9 and 0.7 on three modes, beside a near-null mode and, the second '
                'time, an unstable one: static_ratio returns r, the definition route too, and the unstable mode is '
                'left out and flagged',
                f'r {worst:.1e}, definition {worst_def:.1e}, (kept, unstable) {counts}, flags {flags}')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        none = static_ratio(np.diag([-1.0, -2.0]), np.diag([0.3, 0.1]))
    ok &= check(none.values.size == 0 and none.unstable == 2 and [f['flag'] for f in none.flags]
                == ['hedin_static_unstable'], 'every mode of the start unstable: no ratio, both modes counted, flagged',
                f'{none.values.size} values, {none.unstable} unstable')
    return ok


def check_static_ratio_of():
    """6. static_ratio_of on the runs, and its thermal flag."""
    ok = True
    m0 = int(GRIDS.boson_index(np.array([0]))[0])
    out = {}
    for name, grids in (('beta = 20', GRIDS), ('beta = 10', HOT_GRIDS)):
        alg = MatsubaraBackend(hubbard_dimer(1.0, US[0]), 'HF', grids)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            hist = run_cycles(alg, 'sg_il', 'HF', 2)
            for channel in CHANNELS:
                ratio = static_ratio_of(alg, hist, 2, channel)
                response = alg.density_response if channel == 'singlet' else alg.spin_response
                direct = static_ratio(response(hist, 2).data[grids.boson_index(np.array([0]))[0]],
                                      response(hist, 1).data[grids.boson_index(np.array([0]))[0]])
                out[name, channel] = (ratio, np.array_equal(ratio.values, direct.values),
                                      alg.grids.beta * alg.start.gap)
    for channel in CHANNELS:
        cold, same_cold, x_cold = out['beta = 20', channel]
        hot, same_hot, x_hot = out['beta = 10', channel]
        ok &= check(same_cold and same_hot and not cold.flags and len(cold.values) == 1
                    and [f['flag'] for f in hot.flags] == ['hedin_static_thermal'] and len(hot.values) == 2,
                    f'(HF) SG-I/L, {channel}, U = {US[0]}: static_ratio_of is static_ratio of the run\'s responses, '
                    f'with no flag at beta gap = {x_cold:.1f} (one mode kept), and \'hedin_static_thermal\' at '
                    f'{x_hot:.1f}, where the total mode\'s remnant is kept',
                    f'modes kept {len(cold.values)} and {len(hot.values)}, flags {[f["flag"] for f in hot.flags]}')
    return ok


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
        worst, kept, gaps, ray, vec, dfn = 0.0, set(), [], 0.0, 0.0, 0.0
        for start in ('HF', 'H'):
            for (scheme, channel), (chi1, chi2) in data[where, start, US[0]].items():
                one, two = static_ratio(chi1, chi1), static_ratio(chi2, chi1)
                worst = max(worst, np.abs(one.values - 1.0).max())
                by_definition = definition_route(chi2, chi1)
                dfn = max(dfn, np.abs(by_definition - two.values).max() / np.abs(two.values).max()
                          if by_definition.shape == two.values.shape else np.inf)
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
        ok &= check(dfn < ROUTE_TOL, f'{where}, U = {US[0]}: r^(2) by the definition route (pinv and eigvals) in every '
                    'scheme, start and channel', f'{dfn:.1e} relative')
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
                          + ', '.join(f'{x:.2e}' for x in err1) + ', r^(2) - r_exact '
                          + ', '.join(f'{x:.2e}' for x in err2) + ', slopes '
                          + ' '.join(f'{np.log2(err2[i] / err2[i + 1]):.2f}' for i in range(2)))
    print(f'\n-- 5. synthetic responses   [{time.time() - t0:.0f} s]')
    ok &= check_synthetic()
    print(f'\n-- 6. static_ratio_of and its thermal flag   [{time.time() - t0:.0f} s]')
    ok &= check_static_ratio_of()
    print(f'\n{time.time() - t0:.0f} s')
    print('ALL PASSED' if ok else 'FAILURES DETECTED')
    return ok


def test_hedin_cycles_static_ratio():
    assert run()


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
