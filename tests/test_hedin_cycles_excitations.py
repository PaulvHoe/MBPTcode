"""Neutral excitation energies of the Hedin cycles: the poles of their density responses (milestone 6, stage B, fast).

HedinCycles.matsubara.excitations reads the excitations of cycle n from its density response chi^(n)(i Omega_m)
(MatsubaraBackend.density_response, in the whitened Coulomb factors P): one set-valued AAA fit (AAAFit,
tests/test_aaa_fit) continues the diagonal chi_PP through the transfers -M <= m <= M, an excitation is a pole p of
the fit with Re p > 0 and |Im p| < Re p, and its strength is the sum over P of the residues of chi_PP at p. Here
Omega_m = 2 m pi / beta is a bosonic Matsubara frequency at the inverse temperature beta, M = min(m_boson, 64) at
cycle 1 and M = m_vertex from cycle 2 on, and a fit that keeps |m| <= 3 M / 4 gives each excitation's move. The
references are the Casida roots of the start, TDHF from (HF) and the RPA from (H): with A and B the Casida blocks of
LinearResponseSolver on the start's levels and factors, the excitation energies Omega_n are the square roots of the
eigenvalues of (A - B)^1/2 (A + B) (A - B)^1/2, t_n its eigenvectors, and in the Casida response
chi_PQ(i Omega) = -4 B_P^T [(A + B) + Omega^2 (A - B)^-1]^-1 B_Q (B_P the occupied-empty block of the factor P) the
strength of Omega_n is sum_P 2 b_nP^2 / Omega_n with b_nP = B_P^T (A - B)^1/2 t_n. Where A - B is not positive
definite the squares Omega_n^2 are the eigenvalues of (A + B)^1/2 (A - B) (A + B)^1/2, and a negative one is a mode
turned imaginary, Omega_n = i gamma_n. The checks, on closed shells in spatial orbitals:

1. Cycle 1 against the Casida roots on both routes (SG-I/L and SG-Gamma/W, whose cycle-1 response is every scheme's,
   as tests/test_hedin_cycles_responses checks, read as P on the I/L route and as M P on the Gamma/W route, M the
   screening (1 - P)^-1) with n_fermion = 16 and m_boson = 64: H2/6-31G at beta = 100 / Ha and H2O/STO-3G with the
   O 1s frozen at beta = 200 / Ha, from both starts. Every root is found, the energies within ENERGY_TOL (measured on
   the I/L route 5.2e-14 and 2.2e-8 Ha on H2 from (HF) and (H), 1.8e-9 and 2.2e-9 Ha on H2O, and on the Gamma/W route
   4.2e-14 to 2.2e-8 Ha), the strengths within STRENGTH_TOL of the largest (1.0e-13 and 3.5e-7 on H2, 1.8e-8 and
   2.2e-7 on H2O, and 1.2e-7 to 3.5e-7 on the Gamma/W route), and no flag is raised. The Gamma/W route's fit stops
   at the I/L route's support count plus at most SUPPORT_EXTRA (measured: the same counts, 7, 12, 17 and 20). Read as
   M - 1, whose rounding is of order 1e-15 of M in every element, its weakest columns carried relative errors up to
   3e-12 and the fit ran to max_terms (64), 1e-5 Ha off the roots on H2O from (H). From (H) the temperature leaves
   thermal poles of the pairs near the chemical potential, whose strengths (3e-7 and 2e-8 of the largest on H2) fall
   below HEDIN_EXC_WEIGHT_MIN, and moves H2's roots by the 2.2e-8 Ha above.
2. MgO/6-31G (Mg 1s2s2p and O 1s frozen, R = 1.749 Angstrom) from (HF) at beta = 100 / Ha: A - B is not positive
   definite (a complex instability), and TDHF has a degenerate pair of pi modes at i gamma, gamma = 0.0201068 Ha. The
   sign test raises 'hedin_exc_sign' at a transfer above gamma (m = 1, 0.10 of the largest modulus), while chi(0) has no
   positive eigenvalue (1e-16), the fit holds the imaginary mode within IMAGINARY_TOL of gamma (measured 2.4e-6 Ha)
   and the lowest real excitation, 0.0896248 Ha, within ENERGY_TOL of Casida's (5.3e-8 Ha, where the fit moves it
   by 2.0e-6 Ha).
3. The flags on synthetic responses chi_PQ(i Omega_m) = sum_s c_s,PQ [1 / (i Omega_m - w_s) - 1 / (i Omega_m + w_s)]
   with c_s = sigma_s rho_s rho_s^T over three factors (rho_s random, sigma_s = +-1 the sign of the strength) at
   beta = 50 / Ha and M = 16: four poles (0.31 to 1.3 Ha) give them back within SYNTHETIC_TOL with their strengths
   (measured 7.0e-13 and 5.3e-13) and no flag, and one change at a time raises its flag: a pole at 0.03 Ha
   'hedin_exc_soft', one of negative strength 'hedin_exc_negative_weight', one at 0.52 - 0.003 i Ha
   'hedin_exc_complex' (its damping given back), a quasi-continuum of 60 poles 'hedin_exc_unstable', and a mode at
   i gamma (a term d rho rho^T / (z^2 + gamma^2), z = i Omega_m, gamma = 0.15 Ha) 'hedin_exc_sign' below gamma,
   m = 0 among them, for d > 0 (as a negative eigenvalue of A + B gives) and above gamma alone for d < 0 (as one of
   A - B gives), the fit holding gamma. Also the refusals of response_excitations.
4. Cycle 2 on H2/6-31G at beta = 100 / Ha (n_fermion = m_boson = 64, a vertex box of 32 by 16, so M = 16) from
   (HF): SG-I/L's lowest excitation is TDHF's within its move (L^(2) is the start's L^(1) dressed by the line, so it
   keeps TDHF's poles: measured 0.551960 against 0.551961 Ha, moved 5e-5), and SG-Gamma/W's is shifted by more than
   ten times its move (0.542525 Ha, moved 4.2e-4). Reported: the same from (H), where both SG schemes raise
   'hedin_exc_sign' (1.0e-2 at m = 3 and 1.1e-2 at m = 4, with no imaginary mode in the fit) and
   'hedin_exc_unstable' (moves 1.8e-4 and 1.3e-4 Ha).

Run: python tests/test_hedin_cycles_excitations.py (10 s and 1.1 GB on one thread), or under pytest.
"""
import os
import sys
import time
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import numpy as np
from pyscf import gto, scf

from test_hedin_cycles_matsubara import check
from src.Base.numerics.constants import HEDIN_EXC_SIGN_TOL, HEDIN_EXC_STABILITY_TOL
from src.SingleReference.HedinCycles.matsubara.backend import MatsubaraBackend
from src.SingleReference.HedinCycles.matsubara.excitations import (HedinExcitationWarning, excitations,
                                                                    response_excitations)
from src.SingleReference.HedinCycles.matsubara.grids import Grids
from src.SingleReference.HedinCycles.schemes import run_cycles
from src.SingleReference.HedinCycles.matsubara.systems import from_pyscf
from src.SingleReference.LinearResponse.linear_response import LinearResponseSolver

#: cycle 1's energies against the Casida roots, Ha (measured up to 2.2e-8 on H2 from (H), the temperature, and
#: 5.3e-8 for MgO's lowest real excitation, which the fit moves by 2.0e-6)
ENERGY_TOL = 1e-6
#: cycle 1's strengths against the Casida strengths, relative to the largest (measured up to 3.5e-7)
STRENGTH_TOL = 1e-5
#: MgO's imaginary mode against Casida's gamma, Ha (measured 2.4e-6)
IMAGINARY_TOL = 1e-5
#: the synthetic poles and strengths given back, relative (rounding)
SYNTHETIC_TOL = 1e-8
#: at cycle 1 the Gamma/W route's fit may take this many support points more than the I/L route's: their responses
#: agree to rounding in every element (measured: the same counts), while the Gamma/W response read as M - 1, whose
#: rounding is absolute, ran the fit to max_terms (64)
SUPPORT_EXTRA = 2
ROUTES = {'sg_il': 'SG-I/L', 'sg_gw': 'SG-Gamma/W'}

H2_631G = ('H 0 0 0; H 0 0 0.74', '6-31g', 0)
H2O = ('O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587', 'sto-3g', 1)
MGO = ('Mg 0 0 0; O 0 0 1.749', '6-31g', 6)


def molecule(atom, basis, ncore):
    """A closed-shell molecule in spatial orbitals with its ncore lowest orbitals frozen."""
    mf = scf.RHF(gto.M(atom=atom, basis=basis, verbose=0)).run(conv_tol=1e-12)
    return from_pyscf(mf, f'{atom}/{basis}', spin_adapted=True, ncore=ncore)


def _sqrt_spd(a):
    """The square root of a symmetric positive definite matrix."""
    lam, v = np.linalg.eigh(a)
    return (v * np.sqrt(lam)) @ v.T


def casida_roots(alg, start):
    """The squares Omega_n^2 (ascending) of the Casida excitation energies on the start's levels and factors (TDHF from
    'HF', the RPA from 'H'), with their strengths where A - B is positive definite and every square positive (None
    otherwise)."""
    nocc = alg.start.nocc
    B = np.asarray(alg.ctx.B).real
    A_, B_ = (np.asarray(x) for x in LinearResponseSolver(alg.start.e, coeff_df=B).build_casida_matrices(
        nocc, lBSE=start == 'HF'))
    apb, amb = A_ + B_, A_ - B_
    if np.linalg.eigvalsh(amb).min() <= 0:
        S = _sqrt_spd(apb)
        return np.linalg.eigvalsh(S @ amb @ S), None
    S = _sqrt_spd(amb)
    w2, t = np.linalg.eigh(S @ apb @ S)
    if w2.min() <= 0:
        return w2, None
    b = B[:, :nocc, nocc:].reshape(B.shape[0], -1) @ S @ t
    return w2, (2.0 * b ** 2 / np.sqrt(w2)).sum(axis=0)


def flag_names(ex):
    return sorted({f['flag'] for f in ex.flags})


def quiet_excitations(*args):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', HedinExcitationWarning)
        return excitations(*args)


def quiet_response(*args):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', HedinExcitationWarning)
        return response_excitations(*args)


def check_cycle_one():
    ok = True
    for name, (atom, basis, ncore), beta in (('H2/6-31G', H2_631G, 100.0), ('H2O/STO-3G fc', H2O, 200.0)):
        system = molecule(atom, basis, ncore)
        for start in ('HF', 'H'):
            alg = MatsubaraBackend(system, start, Grids(beta=beta, n_fermion=16, n_vertex=4, m_boson=64, m_vertex=2))
            w2, strengths = casida_roots(alg, start)
            roots = np.sqrt(w2)
            support = {}
            for scheme in ('sg_il', 'sg_gw'):
                ex = quiet_excitations(alg, run_cycles(alg, scheme, start, 1), 1)
                support[scheme] = ex.support
                found = len(ex.energies) == len(roots)
                e_err = np.abs(ex.energies - roots).max() if found else np.inf
                s_err = np.abs(ex.strengths - strengths).max() / strengths.max() if found else np.inf
                ok &= check(found and e_err < ENERGY_TOL and s_err < STRENGTH_TOL and not ex.flags,
                            f'{name} ({start}), {ROUTES[scheme]}: cycle 1\'s excitations are the '
                            f'{"TDHF" if start == "HF" else "RPA"} roots with their strengths, no flag',
                            f'{len(ex.energies)} of {len(roots)}, energies {e_err:.1e} Ha, strengths {s_err:.1e}, '
                            f'largest move {ex.moved.max():.1e} Ha, support {ex.support}, flags {flag_names(ex)}')
            ok &= check(support['sg_gw'] <= support['sg_il'] + SUPPORT_EXTRA,
                        f'{name} ({start}): the Gamma/W route\'s fit (chi = M P) stops where the I/L route\'s does',
                        f'support {support["sg_gw"]} against {support["sg_il"]}')
    return ok


def check_mgo():
    ok = True
    t0 = time.time()
    alg = MatsubaraBackend(molecule(*MGO), 'HF', Grids(beta=100.0, n_fermion=16, n_vertex=4, m_boson=64, m_vertex=2))
    w2, _ = casida_roots(alg, 'HF')
    gamma, lowest = np.sqrt(-w2[w2 < 0]), np.sqrt(w2[w2 > 0][0])
    hist = run_cycles(alg, 'sg_il', 'HF', 1)
    ex = quiet_excitations(alg, hist, 1)
    chi0 = alg.density_response(hist, 1).data[alg.grids.boson_index(0)]
    ev0 = np.linalg.eigvalsh(0.5 * (chi0 + chi0.conj().T))
    at_zero = ev0.max() / np.abs(ev0).max()
    ok &= check(len(gamma) == 2 and np.ptp(gamma) < 1e-9,
                'MgO/6-31G (HF): TDHF has a degenerate pair of modes at i gamma (A - B not positive definite)',
                f'{len(gamma)} at gamma = {gamma.min():.7f} Ha, lowest real root {lowest:.7f} Ha')
    ok &= check('hedin_exc_sign' in flag_names(ex) and ex.sign_transfer >= 1
                and alg.grids.omega(ex.sign_transfer) > gamma.min() and at_zero <= HEDIN_EXC_SIGN_TOL,
                'the sign test flags it above gamma, while chi(0) has no positive eigenvalue',
                f'{ex.sign:.2f} of the largest modulus at m = {ex.sign_transfer}, {at_zero:.1e} at m = 0')
    im_err = np.abs(ex.imaginary - gamma.min()).min() if len(ex.imaginary) else np.inf
    ok &= check(im_err < IMAGINARY_TOL, 'the fit holds the imaginary mode at gamma',
                f'{ex.imaginary} Ha, {im_err:.1e} Ha off')
    e_err = np.abs(ex.energies[0] - lowest) if len(ex.energies) else np.inf
    ok &= check(e_err < ENERGY_TOL, 'its lowest real excitation is Casida\'s',
                f'{ex.energies[0]:.7f} Ha, {e_err:.1e} Ha off, moved {ex.moved[0]:.1e} Ha ({time.time() - t0:.0f} s)')
    return ok


SYN_BETA, SYN_M = 50.0, 16
SYN_OMEGA = 2 * np.pi / SYN_BETA * np.arange(-SYN_M, SYN_M + 1)
SYN_POLES = np.array([0.31, 0.52, 0.8, 1.3])


def synthetic(poles, signs=None, imaginary=None, seed=3):
    """chi(i Omega_m) over three factors with c_s = sigma_s rho_s rho_s^T at the poles w_s, plus d rho rho^T /
    (z^2 + gamma^2) for imaginary = (gamma, d). It returns chi and the strengths sigma_s |rho_s|^2."""
    rng = np.random.default_rng(seed)
    poles = np.asarray(poles, dtype=complex)
    signs = np.ones(len(poles)) if signs is None else np.asarray(signs, dtype=float)
    rho = rng.normal(size=(len(poles), 3))
    z = 1j * SYN_OMEGA[:, None, None]
    chi = sum(sg * np.outer(r, r)[None] * (1 / (z - w) - 1 / (z + w)) for w, sg, r in zip(poles, signs, rho))
    if imaginary is not None:
        gamma, d = imaginary
        r = rng.normal(size=3)
        chi = chi + d * np.outer(r, r)[None] / (z ** 2 + gamma ** 2)
    return chi, signs * (rho ** 2).sum(axis=1)


def check_synthetic():
    ok = True
    chi, strengths = synthetic(SYN_POLES)
    ex = quiet_response(SYN_OMEGA, chi)
    found = len(ex.energies) == len(SYN_POLES)
    e_err = np.abs(ex.energies - SYN_POLES).max() if found else np.inf
    s_err = np.abs(ex.strengths - strengths).max() / strengths.max() if found else np.inf
    ok &= check(found and e_err < SYNTHETIC_TOL and s_err < SYNTHETIC_TOL and not ex.flags,
                'four poles given back with their strengths, no flag',
                f'energies {e_err:.1e} Ha, strengths {s_err:.1e}, flags {flag_names(ex)}')
    cases = (('a pole at 0.03 Ha', synthetic(np.r_[0.03, SYN_POLES])[0], 'hedin_exc_soft'),
             ('a pole of negative strength', synthetic(SYN_POLES, signs=[1, -1, 1, 1])[0], 'hedin_exc_negative_weight'),
             ('a pole at 0.52 - 0.003 i Ha', synthetic([0.31, 0.52 - 0.003j, 0.8, 1.3])[0], 'hedin_exc_complex'),
             ('a quasi-continuum of 60 poles', synthetic(np.r_[0.31, np.linspace(0.6, 2.4, 60)])[0],
              'hedin_exc_unstable'))
    for what, chi, name in cases:
        ex = quiet_response(SYN_OMEGA, chi)
        names = flag_names(ex)
        ok &= check(name in names, f'{what} raises {name}', f'flags {names}')
        if name == 'hedin_exc_complex':
            k = np.argmin(np.abs(ex.energies - 0.52))
            ok &= check(abs(ex.damping[k] + 0.003) < SYNTHETIC_TOL, 'its damping is given back',
                        f'{ex.energies[k]:.9f}{ex.damping[k]:+.9f} i Ha')
    gamma = 0.15
    for d, where in ((1.0, 'below gamma, m = 0 among them'), (-1.0, 'above gamma alone')):
        chi = synthetic(SYN_POLES, imaginary=(gamma, d))[0]
        ex = quiet_response(SYN_OMEGA, chi)
        positive = []
        for m in range(SYN_M + 1):
            h = 0.5 * (chi[SYN_M + m] + chi[SYN_M - m])
            ev = np.linalg.eigvalsh(0.5 * (h + h.conj().T))
            positive.append(ev.max() / np.abs(ev).max() > HEDIN_EXC_SIGN_TOL)
        positive, above = np.array(positive), SYN_OMEGA[SYN_M:] > gamma
        right = (positive[0] and not positive[above].any()) if d > 0 else (positive[above].any()
                                                                            and not positive[~above].any())
        im_err = np.abs(ex.imaginary - gamma).min() if len(ex.imaginary) else np.inf
        ok &= check('hedin_exc_sign' in flag_names(ex) and right and im_err < SYNTHETIC_TOL,
                    f'a mode at i gamma with d = {d:+g} raises hedin_exc_sign {where}, the fit holding gamma',
                    f'positive eigenvalues at m = {np.flatnonzero(positive).tolist()}, gamma off by {im_err:.1e} Ha')
    ok &= check_refusals()
    return ok


def check_refusals():
    ok = True
    chi, _ = synthetic(SYN_POLES)
    bad = {'a two-dimensional omega': (SYN_OMEGA[:, None], chi),
           'an even number of transfers': (SYN_OMEGA[1:], chi[1:]),
           'three transfers': (SYN_OMEGA[SYN_M - 1:SYN_M + 2], chi[SYN_M - 1:SYN_M + 2]),
           'an omega not ascending': (SYN_OMEGA[::-1], chi),
           'an omega not symmetric about 0': (SYN_OMEGA + 0.01, chi),
           'a response of other length': (SYN_OMEGA, chi[1:]),
           'a response not square': (SYN_OMEGA, chi[:, :, :2]),
           'a response not finite': (SYN_OMEGA, np.where(np.arange(len(SYN_OMEGA))[:, None, None] == 4, np.nan, chi))}
    refused = []
    for what, (omega, c) in bad.items():
        try:
            quiet_response(omega, c)
            refused.append(False)
            print(f'      not refused: {what}')
        except ValueError:
            refused.append(True)
    ok &= check(all(refused), 'response_excitations refuses ' + ', '.join(bad), f'{sum(refused)} of {len(bad)}')
    return ok


def check_cycle_two():
    ok = True
    t0 = time.time()
    system = molecule(*H2_631G)
    g = Grids(beta=100.0, n_fermion=64, n_vertex=32, m_boson=64, m_vertex=16)
    for start in ('HF', 'H'):
        alg = MatsubaraBackend(system, start, g)
        root = np.sqrt(casida_roots(alg, start)[0][0])
        ex = {s: quiet_excitations(alg, run_cycles(alg, s, start, 2), 2) for s in ('sg_il', 'sg_gw')}
        line = ', '.join(f'{s} {e.energies[0]:.6f} Ha (moved {e.moved[0]:.1e}, sign {e.sign:.1e} at m = '
                         f'{e.sign_transfer}, imaginary modes {e.imaginary}, flags {flag_names(e)})'
                         for s, e in ex.items())
        if start == 'H':
            print(f'  [report] (H) cycle 2: RPA {root:.6f} Ha, {line}')
            continue
        il, gw = ex['sg_il'], ex['sg_gw']
        ok &= check(abs(il.energies[0] - root) <= max(il.moved[0], 1e-6) and il.moved[0] <= HEDIN_EXC_STABILITY_TOL,
                    '(HF) cycle 2: SG-I/L\'s lowest excitation is TDHF\'s within its move',
                    f'{il.energies[0]:.6f} against {root:.6f} Ha, moved {il.moved[0]:.1e} Ha')
        shift = abs(gw.energies[0] - root)
        ok &= check(shift > 10 * gw.moved[0], '(HF) cycle 2: SG-Gamma/W\'s lowest excitation moves off TDHF\'s by more '
                    'than ten times its move', f'{gw.energies[0]:.6f} Ha, shift {shift:.1e} Ha, moved '
                    f'{gw.moved[0]:.1e} Ha ({time.time() - t0:.0f} s)')
    return ok


def run():
    t0 = time.time()
    print('-- 1. cycle 1 against the Casida roots')
    ok = check_cycle_one()
    print('\n-- 2. MgO/6-31G from (HF): a mode turned imaginary')
    ok &= check_mgo()
    print('\n-- 3. the flags on synthetic responses')
    ok &= check_synthetic()
    print('\n-- 4. cycle 2 on H2/6-31G')
    ok &= check_cycle_two()
    print(f'\n{time.time() - t0:.0f} s')
    print('ALL PASSED' if ok else 'FAILURES DETECTED')
    return ok


def test_hedin_cycles_excitations():
    assert run()


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
