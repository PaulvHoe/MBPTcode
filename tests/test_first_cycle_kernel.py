"""BSE(2)'s second-cycle kernel without approximation (ii) (src/SingleReference/LinearResponse/first_cycle_kernel.py).

1. The L_0 limit (response='L0') is the paper's kernel: the rules 'v', 'average' and '2sosex' of FirstCycleKernel equal
   SecondOrderKernel's A(w) and B on H2O/STO-3G (O 1s frozen), singlet and triplet, at w = 0 and 0.3 Ha, to 1e-12 of
   the largest entry (measured 4.7e-16 absolute; the mirror average reproduces the paper's (T + T~)/2 exactly).
2. With L^(1) kept the kernel is the particle-hole projection of the cycle-based kernel at cycle 2 from (HF),
   delta(Sigma_H + S_1)/delta G with S_1 on the I/L route (il_level), minus its TDHF part, on the HF line of H2/6-31G
   (singlet and triplet) and H2O/STO-3G (singlet), at the Matsubara transfers m = 0, 1, 2: the raw blocks
   (A+, A-, B1, B2) against the backend at M = 64 and 128 (test_hedin_cycles_bse2.ph_blocks), whose error falls as
   M^-3, after the Richardson step within RICHARDSON_TOL of the largest entry. Measured at beta = 60 (H2) and 40 (H2O):
   2.2e-5 (H2 singlet), 6.5e-5 (H2 triplet) and 1.6e-6 (H2O) of the largest entry, while the kernel differs from the
   paper's by 29, 37 and 35 % of it.
3. The driver, second_order_bse with l1='L1', on H2O/STO-3G: at the HF energies (rules 'v' and '2sosex', singlet in
   full and triplet in the TDA) the static roots equal an assembly here (A(1) + sym A(2)(0), B(1) + sym B(2)(0) from
   LinearResponseSolver and FirstCycleKernel.blocks(0), solved by (A - B)^1/2 (A + B) (A - B)^1/2) and dBSE(2) equals
   dynamical_correction_l1 on a kernel built here, within DRIVER_TOL. With eps='Sigma_BSE@L_BSE', tda=True and
   qp_tda=False the roots equal the assembly with L^(1) in full and its own W0 screened in full RPA, the vertex's W0
   in the TDA (the driver's W_aux), and differ by more than W_L_EFFECT from L^(1) with the TDA-screened W0. The
   driver refuses an unknown l1, l1='L1' with a subset of channels or rings=False, and FirstCycleKernel refuses
   W_L_aux with the rule 'v'.
4. dBSE(2) of l1='L1' (dynamical_correction_l1, the kernel's forms at Omega and Omega +- DYN_STEP, slopes by central
   differences) in the L_0 limit equals the paper's dynamical_correction for the rules 'v' and '2sosex' (H2O/STO-3G,
   HF energies, two roots), the corrected roots within DYN_TOL (the slopes' O(DYN_STEP^2) error).
5. The general seed: apply(w, x, y) on a random seed (x, y) equals the four raw blocks applied to it,
   E_ai = A+ x + B1 y and E_ia = B2 x + A- y, for every vertex slot, at w = 0.3, 0.2i and 0, on H2O/6-31G at the HF
   energies (v > o): L^(1) kept with the rules 'v' and '2sosex' (singlet and triplet), in the TDA ('v'), and the
   L_0 limit ('average', triplet); within SEED_TOL of the largest entry (measured 1.4e-16 absolute against 0.3).
6. form(w, x, y) equals x^T A(w) x + y^T A(-w) y + x^T B(w) y + y^T B(-w) x from blocks(+-w) for the same cases at
   w = 0.3, within SEED_TOL of the form.
7. dBSE(2) through the forms (second_order_bse with l1='L1') equals the route it replaced, the whole kernel at
   +-Omega and +-Omega +- DYN_STEP (whole_kernel_dbse below), for the rule 'v' and for '2sosex' with and without
   the TDA (H2O/STO-3G, HF energies, two roots), within ROUTE_TOL: both take the same central differences.

Run: python tests/test_first_cycle_kernel.py (about 11 s), or under pytest.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from test_hedin_cycles_bse2 import H2, H2O, _ComplexTables, grids, molecule, ph_blocks
from src.SingleReference.HedinCycles.matsubara.backend import MatsubaraBackend
from src.SingleReference.HedinCycles.schemes import il_level, start_level
from src.SingleReference.LinearResponse.first_cycle_kernel import FirstCycleKernel
from src.SingleReference.LinearResponse.second_order_kernel import static_screening_aux

#: check 1, relative to the largest entry
LIMIT_TOL = 1e-12
#: check 2: after the Richardson step from M = 64 and 128, relative to the largest entry (measured up to 6.5e-5)
RICHARDSON_TOL = 3e-4
TRANSFERS = (0, 1, 2)
#: check 3, Ha: the driver against the assembly here (measured up to 5.7e-14 Ha, dBSE(2) 0)
DRIVER_TOL = 1e-10
#: check 3: the least move (Ha) of the roots that L^(1)'s own W0 must make (measured 8.3e-4 Ha, 22.5 meV)
W_L_EFFECT = 1e-4
#: check 3's cases: (rule, spin, tda)
DRIVER_CASES = (('v', 'singlet', False), ('v', 'triplet', True), ('2sosex', 'singlet', False),
                ('2sosex', 'triplet', True))
HA_EV = 27.211386245988
#: check 4, Ha (measured 1.1e-10)
DYN_TOL = 1e-8
#: checks 5 and 6, relative to the largest entry or the form
SEED_TOL = 1e-12
#: check 7, Ha (measured 7.7e-14)
ROUTE_TOL = 1e-10
#: check 5's cases: (rule, spin, response, tda of L^(1))
SEED_CASES = (('v', 'singlet', 'L1', False), ('v', 'triplet', 'L1', False), ('2sosex', 'singlet', 'L1', False),
              ('2sosex', 'triplet', 'L1', False), ('v', 'singlet', 'L1', True), ('average', 'triplet', 'L0', False))


def check(ok, label, detail=''):
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + (f': {detail}' if detail else ''))
    return bool(ok)


def hf_levels(system):
    alg = MatsubaraBackend(system, 'HF', grids(40.0, 8))
    return np.real(np.diag(alg.start.C @ alg.line0.h @ alg.start.C.T))


def check_limit():
    system, n, nocc = molecule(*H2O, ncore=1)
    levels, B = hf_levels(system), system.B
    W_aux = static_screening_aux(levels, B, nocc)
    ok = True
    for rule in ('v', 'average', '2sosex'):
        W = None if rule == 'v' else W_aux
        for spin in ('singlet', 'triplet'):
            k = FirstCycleKernel(levels, B, nocc, spin=spin, rule=rule, W_aux=W, response='L0')
            ref = _ComplexTables(levels, B, nocc, spin=spin, rule=rule, W_aux=W)
            err, big = 0.0, 0.0
            for w in (0.0, 0.3):
                A, Bm = k.blocks(w)
                err = max(err, np.abs(A - ref.A(w)).max(), np.abs(Bm - ref.B()).max())
                big = max(big, np.abs(ref.A(w)).max())
            ok &= check(err < LIMIT_TOL * big, f"L_0 limit, rule '{rule}', {spin}: SecondOrderKernel's A(w) and B",
                        f'{err:.1e} of {big:.2e}')
    return ok


def check_backend(name, mol, ncore, beta, spin_adapted, channel):
    rows = []
    for M in (64, 128):
        system, n, nocc = molecule(*mol, spin_adapted=spin_adapted, ncore=ncore)
        alg = MatsubaraBackend(system, 'HF', grids(beta, M, m_vertex=max(TRANSFERS)))
        S1 = il_level(alg, start_level(alg, 'HF'))
        full, levels = ph_blocks(alg, lambda g: alg.sigma_h(g) + S1(g), alg.line0, n, nocc, transfers=TRANSFERS)
        hf, _ = ph_blocks(alg, lambda g: alg.sigma_h(g) + alg.sigma_x(g), alg.line0, n, nocc, transfers=TRANSFERS)
        rows.append({m: full[m][channel] - hf[m][channel] for m in TRANSFERS})
    B = system.B if spin_adapted else system.B[:, :n, :n]
    levels = levels[:n]
    k = FirstCycleKernel(levels, B, nocc, spin=channel)
    k0 = FirstCycleKernel(levels, B, nocc, spin=channel, response='L0')
    err, big, effect = 0.0, 0.0, 0.0
    for m in TRANSFERS:
        w = 1j * alg.grids.omega(m)
        mine = k.raw_blocks(w)
        rich = (8.0 * rows[1][m] - rows[0][m]) / 7.0
        err = max(err, np.abs(rich - mine).max())
        big = max(big, np.abs(mine).max())
        effect = max(effect, np.abs(mine - k0.raw_blocks(w)).max())
    return check(err < RICHARDSON_TOL * big, f'{name} {channel}: the kernel with L^(1) kept equals the backend\'s '
                 'cycle-2 kernel from (HF) (Richardson from M = 64, 128)',
                 f'{err / big:.1e} of the largest entry {big:.2e}; L^(1) moves it by {effect / big:.0%}')


def own_roots(eps, coeff_df, nocc, rule, spin, tda, W_aux=None, W_L_aux=None, tda_l1=None):
    """The static roots of BSE(2) with L^(1) kept, assembled here as the paper adds its kernel, A = A(1) + sym A(2)(0)
    and B = B(1) + sym B(2)(0), and solved as (A - B)^1/2 (A + B) (A - B)^1/2, or A alone in the TDA. tda_l1: the
    Tamm-Dancoff switch of L^(1), tda when None."""
    from src.SingleReference.LinearResponse.linear_response import LinearResponseSolver
    A1, B1 = LinearResponseSolver(eps, coeff_df=coeff_df).build_casida_matrices(
        nocc, lBSE=True, W_aux=None, triplet=spin == 'triplet')
    k = FirstCycleKernel(eps, coeff_df, nocc, spin=spin, rule=rule, W_aux=W_aux, W_L_aux=W_L_aux,
                         tda=tda if tda_l1 is None else tda_l1)
    A2, B2 = (np.real(M) for M in k.blocks(0.0))
    A = A1 + 0.5 * (A2 + A2.T)
    if tda:
        return np.linalg.eigvalsh(A)
    Bm = B1 + 0.5 * (B2 + B2.T)
    w, U = np.linalg.eigh(A - Bm)
    S = (U * np.sqrt(w)) @ U.T
    return np.sqrt(np.linalg.eigvalsh(S @ (A + Bm) @ S))


def check_driver():
    from src.SingleReference.BSE.second_order_bse import dynamical_correction_l1, second_order_bse
    mf, eps, coeff_df, nocc = hf_case('sto-3g')
    ok = True
    for rule, spin, tda in DRIVER_CASES:
        out = second_order_bse(mf, kernel=rule, spin=spin, tda=tda, dynamical_roots=2, l1='L1')
        W = None if rule == 'v' else static_screening_aux(eps, coeff_df, nocc, tda=tda)
        err = np.abs(np.sort(out['omega']) - own_roots(eps, coeff_df, nocc, rule, spin, tda, W)).max()
        k = FirstCycleKernel(eps, coeff_df, nocc, spin=spin, rule=rule, W_aux=W, tda=tda)
        static = tuple(np.real(M) for M in k.blocks(0.0))
        dyn = dynamical_correction_l1(k, out['omega'], out['X'], out['Y'], 2, tda, static)
        derr = max(np.abs(dyn[key] - out['dynamical'][key]).max() for key in ('omega', 'delta', 'slope', 'zeta'))
        ok &= check(max(err, derr) < DRIVER_TOL,
                    f"second_order_bse with l1='L1', rule '{rule}', {spin}{', TDA' if tda else ''} (H2O/STO-3G, HF "
                    'energies): the static roots = the assembly here, dBSE(2) = dynamical_correction_l1 on its kernel',
                    f'{err:.1e} Ha, dBSE(2) {derr:.1e} Ha')
    # the sequence in full and this last cycle in the TDA: L^(1) and its own W0 are the sequence's (W0 screened in
    # full), the vertex kernel's W0 this cycle's (screened in the TDA)
    out = second_order_bse(mf, eps='Sigma_BSE@L_BSE', kernel='2sosex', tda=True, qp_tda=False, dynamical_roots=0,
                           l1='L1')
    e = out['eps']
    Wt, Wf = (static_screening_aux(e, coeff_df, nocc, tda=t) for t in (True, False))
    got = np.sort(out['omega'])
    err = max(np.abs(got - own_roots(e, coeff_df, nocc, '2sosex', 'singlet', True, Wt, Wf, False)).max(),
              np.abs(out['W_aux'] - Wt).max())
    moved = np.abs(got - own_roots(e, coeff_df, nocc, '2sosex', 'singlet', True, Wt, None, False)).max()
    ok &= check(err < DRIVER_TOL and moved > W_L_EFFECT,
                "second_order_bse with l1='L1', Sigma_BSE@L_BSE, tda=True, qp_tda=False: L^(1) with its own W0 "
                "screened in full, the vertex's W0 in the TDA",
                f'{err:.1e} Ha; L^(1) with the TDA-screened W0 would move the roots by {moved * 1000 * HA_EV:.1f} meV')
    refused = 0
    for kwargs in (dict(l1='L2'), dict(l1='L1', channels=('ph',)), dict(l1='L1', rings=False)):
        try:
            second_order_bse(mf, kernel='v', dynamical_roots=0, **kwargs)
        except ValueError:
            refused += 1
    try:
        FirstCycleKernel(eps, coeff_df, nocc, rule='v', W_L_aux=np.eye(coeff_df.shape[0]))
    except ValueError:
        refused += 1
    ok &= check(refused == 4, "refused: an unknown l1, l1='L1' with a subset of the channels or without the ring "
                "terms, and W_L_aux with the rule 'v'", f'{refused} of 4')
    return ok


def check_dynamical_limit():
    from pyscf import gto, scf
    from src.Base.pyscf.pyscf_interface import get_density_fitting_coefficients
    from src.SingleReference.BSE.second_order_bse import dynamical_correction_l1, second_order_bse
    mol = gto.M(atom=H2O[0], basis='sto-3g', verbose=0)
    mf = scf.RHF(mol).run()
    nocc = mol.nelectron // 2
    coeff_df = np.asarray(get_density_fitting_coefficients(mol, mf))
    ok = True
    for rule in ('v', '2sosex'):
        out = second_order_bse(mf, kernel=rule, dynamical_roots=2)
        k0 = FirstCycleKernel(out['eps'], coeff_df, nocc, rule=rule,
                              W_aux=None if rule == 'v' else out['W_aux'], response='L0')
        static = tuple(np.real(M) for M in k0.blocks(0.0))
        mine = dynamical_correction_l1(k0, out['omega'], out['X'], out['Y'], 2, False, static)
        ref = out['dynamical']
        err = max(np.abs(mine[key] - ref[key]).max() for key in ('omega', 'delta', 'slope'))
        ok &= check(err < DYN_TOL, f"dBSE(2) of l1='L1' in the L_0 limit, rule '{rule}': the paper's "
                    'dynamical_correction', f'{err:.1e} Ha')
    return ok


def hf_case(basis):
    """H2O in basis at its RHF: (mf, HF energies, density-fitting factors, nocc)."""
    from pyscf import gto, scf
    from src.Base.pyscf.pyscf_interface import get_density_fitting_coefficients
    mol = gto.M(atom=H2O[0], basis=basis, verbose=0)
    mf = scf.RHF(mol).run()
    return mf, mf.mo_energy, np.asarray(get_density_fitting_coefficients(mol, mf)), mol.nelectron // 2


def check_general_seed():
    _, eps, B, nocc = hf_case('6-31g')
    nvirt = eps.size - nocc
    W_aux = static_screening_aux(eps, B, nocc)
    rng = np.random.default_rng(3)
    x, y = rng.standard_normal((nocc, nvirt)), rng.standard_normal((nocc, nvirt))
    xf, yf = x.ravel(), y.ravel()
    ok = True
    for rule, spin, response, tda in SEED_CASES:
        k = FirstCycleKernel(eps, B, nocc, spin=spin, rule=rule, W_aux=None if rule == 'v' else W_aux,
                             response=response, tda=tda)
        err, big = 0.0, 0.0
        for w in (0.3, 0.2j, 0.0):
            for which in range(2 if rule == '2sosex' else 1):
                Ap, Am, B1, B2 = k.raw_blocks(w, which)
                ref_ai = (Ap @ xf + B1 @ yf).reshape(nocc, nvirt).T
                ref_ia = (B2 @ xf + Am @ yf).reshape(nocc, nvirt)
                E_ai, E_ia = k.apply(w, x, y, which)
                err = max(err, np.abs(E_ai - ref_ai).max(), np.abs(E_ia - ref_ia).max())
                big = max(big, np.abs(ref_ai).max(), np.abs(ref_ia).max())
        label = f"rule '{rule}', {spin}, {response}{', L^(1) in the TDA' if tda else ''}"
        ok &= check(err < SEED_TOL * big, f'general seed, {label}: apply = the raw blocks on (x, y) (H2O/6-31G)',
                    f'{err:.1e} of {big:.2e}')
        (A, Bp), (Am_, Bm) = k.blocks(0.3), k.blocks(-0.3)
        ref = xf @ A @ xf + yf @ Am_ @ yf + xf @ Bp @ yf + yf @ Bm @ xf
        ferr = abs(k.form(0.3, x, y) - ref)
        ok &= check(ferr < SEED_TOL * abs(ref), f'general seed, {label}: form = z^T M(w) z from blocks(+-w)',
                    f'{ferr:.1e} of {ref:.6f}')
    return ok


def whole_kernel_dbse(second, omega, X, Y, count, tda, static):
    """dBSE(2) of l1='L1' with the kernel evaluated whole at +-Omega and +-Omega +- DYN_STEP, the route the general
    seed replaced: check 7's reference."""
    from src.SingleReference.BSE.second_order_bse import DYN_STEP
    n = min(int(count), omega.size)
    out = {key: np.zeros(n) for key in ('omega', 'delta', 'slope')}
    A0, B0 = static
    for m in range(n):
        w, x = omega[m], X[:, m]
        Ap, Bp = (np.real(M) for M in second.blocks(w))
        Am, Bm = (np.real(M) for M in second.blocks(-w))
        dAp, dBp = (np.real(a - b) / (2 * DYN_STEP) for a, b in zip(second.blocks(w + DYN_STEP),
                                                                    second.blocks(w - DYN_STEP)))
        delta, slope = x @ (Ap - A0) @ x, x @ dAp @ x
        if not tda:
            y = Y[:, m]
            dAm, dBm = (np.real(a - b) / (2 * DYN_STEP) for a, b in zip(second.blocks(-w + DYN_STEP),
                                                                        second.blocks(-w - DYN_STEP)))
            delta += y @ (Am - A0) @ y + x @ (Bp - B0) @ y + y @ (Bm - B0) @ x
            slope += x @ dBp @ y - y @ dBm @ x - y @ dAm @ y
        out['delta'][m], out['slope'][m] = delta, slope
        out['omega'][m] = w + delta / (1.0 - slope)
    return out


def check_routes():
    from src.SingleReference.BSE.second_order_bse import second_order_bse
    mf, _, coeff_df, nocc = hf_case('sto-3g')
    ok = True
    for rule, tda in (('v', False), ('2sosex', False), ('2sosex', True)):
        out = second_order_bse(mf, kernel=rule, tda=tda, dynamical_roots=2, l1='L1')
        k = FirstCycleKernel(out['eps'], coeff_df, nocc, rule=rule, W_aux=None if rule == 'v' else out['W_aux'],
                             tda=tda)
        static = tuple(np.real(M) for M in k.blocks(0.0))
        ref = whole_kernel_dbse(k, out['omega'], out['X'], out['Y'], 2, tda, static)
        err = max(np.abs(out['dynamical'][key] - ref[key]).max() for key in ('omega', 'delta', 'slope'))
        ok &= check(err < ROUTE_TOL, f"dBSE(2) of l1='L1', rule '{rule}'{' in the TDA' if tda else ''}: the forms "
                    'route = the whole-kernel route (H2O/STO-3G, two roots)', f'{err:.1e} Ha')
    return ok


def run():
    ok = check_limit()
    ok &= check_backend('H2/6-31G', H2, 0, 60.0, True, 'singlet')
    ok &= check_backend('H2/6-31G', H2, 0, 60.0, False, 'triplet')
    ok &= check_backend('H2O/STO-3G (O 1s frozen)', H2O, 1, 40.0, True, 'singlet')
    ok &= check_driver()
    ok &= check_dynamical_limit()
    ok &= check_general_seed()
    ok &= check_routes()
    return ok


def test_first_cycle_kernel():
    assert run()


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
