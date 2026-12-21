"""Cycle 2 of the cycle-based scheme with the kernel of BSE(2) (CB-B2) from (HF) at T = 0 in closed form
(`closed_forms.cb_b2_cycle2`): Sigma^(2) - Sigma^(0) = Sigma_A + Sigma_B as a pole sum on the quasiparticle line G~ of
cycle 1, for the kernel's response L_0 or L^(1) ('L0', 'L1'), the closing response L_0, BSE(2)'s or TDHF ('L0', 'L2',
'TDHF') and the vertex end P-dyn or P-ph ('dyn', 'ph').

Symbols as in the module: eps~ the levels of G~ (the start's or cycle 1's quasiparticle energies), K the HF kernel,
K_c the derivative of cycle 1's correlation self-energy, K_eff BSE(2)'s static kernel, lambda the coupling of
H(lambda) = f + lambda (H - f) at fixed levels. The checks:

1. The SG-I/L limit: with SG-I/L's Dyson line as the closure (closure='dyson'), the start's levels, kernel 'L1' and the
   TDHF response, the full pole list, the one-orbital path and the roots equal SGILCycle2's.
2. The quasiparticle closure: (E, R, L) are the eigenpairs of H~ = [[diag eps~, Cb], [0, diag D]] (H~ R = R diag E,
   L^T R = 1) and sum_m R_m L_m^T / (z - E_m) = (z - H~)^-1.
3. Sigma_A of the response L_0 is GF2 on G~: the pp elements against ADC's second-order poles at eps~.
4. P-ph against its direct form, cycle 1's with the response's bosons S and K + K_eff in the residues:
   sum_S [sum_i (p i|S) ((K + K_eff) rho+_S)_iq / (z - eps~_i + Omega_S) + sum_a (p a|S) ((K + K_eff) rho-_S)_aq /
   (z - eps~_a - Omega_S)].
5. Each of the ten variants at cycle 1's levels: the pole list (with its pair terms, double poles where the response's
   bosons are the kernel's) against the body form, the one-orbital path against the list's pp element, and the root
   and weight of the one-orbital path against those of the list's pp element.
6. Two statements of the derivation: the two-boson coefficients of bare pairs (kernel 'L0') vanish for any ends, and
   P-dyn's vertex blocks as they act (the line block on its side mask) do not change when the seed's fields
   (K + K_eff) rho become K rho.
7. The coupling expansion: the lambda^k coefficients of Sigma_A and Sigma_B at fixed levels, by a circle of complex
   lambda (k = 2 .. 4 on H4 at the start's and at cycle 1's levels, k = 2 .. 3 on H2O/STO-3G at cycle 1's), against
   the diagram sets of their definitions on the symbolic backend, Sigma_A = sigma_il(G, K L) and Sigma_B =
   sigma_il(G, K_c L) with K_c = kernel(S_c, G) and S_c[g] = sigma_il(g, K L_k[g]) (L_k = solve_l(g, 0) for 'L0',
   solve_l(g, K) for 'L1'), L = solve_l(G, 0) or solve_l(G, K), evaluated by time orderings on G~.
8. BSE(2)'s seed: its Casida matrices against MBPTcode's (LinearResponseSolver.build_casida_matrices plus the
   symmetrized static kernel, as second_order_bse adds them) on the same factors at the same levels.
9. cycle1_levels: each level solves w = e_p + Sigma^(1)_c,pp(w) and equals the root of milestone 1's Cycle1.

Measured on one thread (51 s, 0.25 GB at most, 2026-12-21), relative to the largest element compared unless said
otherwise, on linear H4/STO-3G (1.8 Bohr apart), LiH/STO-3G (degenerate pi levels, 144 and 96 pair terms of double
poles in two variants), H2O/STO-3G and H2O/6-31G at pyscf's exact integrals:
| check | measured | bar |
|---|---|---|
| 1. SG-I/L limit: list, one-orbital path, roots and Z (since the levers of 981f0bd reordered SG-I/L's one-orbital sums) | 0, 7.3e-16, 5.6e-17 | 1e-12 |
| 2. closure: H~ R = R E, L^T R = 1, resolvent | 2.5e-17, 0, 2.4e-16 | 1e-12 |
| 3. Sigma_A of L_0 against GF2 | 2.6e-15 | 1e-12 |
| 4. P-ph against its direct form | 6.2e-16 | 1e-12 |
| 5. list against body form, one-orbital path against list, roots and Z | 1.5e-14, 9.8e-14, 1.9e-14 | 1e-12 |
| 6. two-boson coefficients of bare pairs, P-dyn's blocks with and without K_eff | 0, 0 | 0, 1e-14 |
| 7. lambda^2 .. lambda^4 (H4), lambda^3 (H2O) against the diagram sets | 8.7e-17, 1.1e-15 absolute | 1e-11 absolute |
| 8. BSE(2)'s Casida matrices against MBPTcode's | 0 | 1e-14 |
| 9. cycle 1's levels: residual, against Cycle1 | 5.6e-14 Ha, 2.6e-14 Ha | 1e-10 Ha |

Run: python tests/test_cb_b2_cycle2.py, or under pytest.
"""
import os
import sys
import time
import warnings
from types import SimpleNamespace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
import numpy as np
from test_hedin_closed_forms_cycle2 import H2O, rhf, start_from_mf
from test_hedin_cycles_matsubara import check
from src.SingleReference.ADC.second_order import sigma2_poles
from src.SingleReference.HedinCycles.closed_forms import CBB2Cycle2, Cycle1, SGILCycle2
from src.SingleReference.HedinCycles.closed_forms.cb_b2_cycle2 import (PairedPoleSum, cycle1_levels, paired_root,
                                                                       static_kernel_blocks)
from src.SingleReference.HedinCycles.closed_forms.compare import relative as rel
from src.SingleReference.HedinCycles.closed_forms.diagrams import orderings
from src.SingleReference.HedinCycles.closed_forms.diagrams.evaluator import terms_of
from src.SingleReference.HedinCycles.closed_forms.diagrams.graph import Sum
from src.SingleReference.HedinCycles.closed_forms.diagrams.symbolic import SymbolicBackend
from src.SingleReference.HedinCycles.closed_forms.realaxis import qp_root
from src.SingleReference.LinearResponse.linear_response import LinearResponseSolver

ROUNDING_TOL = 1e-12
ORDER_TOL = 1e-11
LEVEL_TOL = 1e-10
#: the order of the coupling expansion per molecule and its levels (both, or cycle 1's alone)
ORDERS = {'H4/STO-3G': (4, ('start', 'cycle 1')), 'H2O/STO-3G': (3, ('cycle 1',))}
H4 = ('H 0 0 0; H 0 0 1.8; H 0 0 3.6; H 0 0 5.4', 'sto-3g')
LIH = ('Li 0 0 0; H 0 0 3.0', 'sto-3g')
VARIANTS = [(k, r, 'dyn') for k in ('L0', 'L1') for r in ('L0', 'L2', 'TDHF')] + \
           [(k, r, 'ph') for k in ('L0', 'L1') for r in ('L0', 'L2')]


def points(c):
    """Three complex points about the levels' gap."""
    e, no = c.e, c.nocc
    return np.array([0.5 * (e[no - 1] + e[no]) + 0.4j, e[no - 1] - 0.3 + 0.3j, e[no] + 0.2 + 0.1j])


def diagonal_at(pos, res, pairs, z):
    pa, pb, pA = pairs
    return ((res[None, :] / (z[:, None] - pos[None, :])).sum(1)
            + (pA[None, :] / ((z[:, None] - pa[None, :]) * (z[:, None] - pb[None, :]))).sum(1))


def starts():
    out = {}
    for name, (atom, basis) in (('H4/STO-3G', H4), ('LiH/STO-3G', LIH), ('H2O/STO-3G', H2O),
                                ('H2O/6-31G', (H2O[0], '6-31g'))):
        st = start_from_mf(rhf(atom, basis), name)
        out[name] = (st, cycle1_levels(st)[0])
    return out


# ------------------------------------------------------------------------------------------------- checks
def check_sgil_limit(cases):
    ok = True
    for name in ('H4/STO-3G', 'LiH/STO-3G'):
        st, _ = cases[name]
        sg = SGILCycle2(st)
        cb = CBB2Cycle2(st, kernel='L1', response='TDHF', vertex='dyn', closure='dyson')
        z = points(sg)
        d_list = rel(cb.sigma_c()(z), sg.sigma_c()(z))
        d_diag, d_root = 0.0, 0.0
        for p in (st.nocc - 2, st.nocc - 1, st.nocc):
            d_diag = max(d_diag, rel(diagonal_at(*cb.sigma_c_diagonal(p), z), diagonal_at(*sg.sigma_c_diagonal(p), z)))
            r1, r2 = cb.quasiparticle(p)[0], sg.quasiparticle(p)[0]
            d_root = max(d_root, abs(r1.energy - r2.energy), abs(r1.weight - r2.weight))
        ok &= check(max(d_list, d_diag, d_root) < ROUNDING_TOL,
                    f"{name}: closure 'dyson', kernel 'L1', response 'TDHF' at the start's levels = SG-I/L",
                    f'list {d_list:.1e}, one-orbital path {d_diag:.1e}, roots and Z {d_root:.1e}')
    return ok


def check_closure(cases):
    ok = True
    for name in ('H4/STO-3G', 'H2O/6-31G'):
        st, lev = cases[name]
        c = CBB2Cycle2(st, lev, 'L1', 'L0', 'dyn')
        n = c.n
        Ht = np.diag(np.concatenate([c.e, c.D]).astype(complex))
        Ht[:n, n:] = c.Cb
        d_eig = rel(Ht @ c.R, c.R * c.E[None, :])
        d_bi = np.abs(c.L.T @ c.R - np.eye(c.N1)).max()
        d_res = 0.0
        for z in points(c):
            d_res = max(d_res, rel((c.R / (z - c.E)[None, :]) @ c.L.T, np.linalg.inv(z * np.eye(c.N1) - Ht)))
        ok &= check(max(d_eig, d_bi, d_res) < ROUNDING_TOL, f'{name}: the closure is the eigen-decomposition of H~',
                    f'H~ R = R E {d_eig:.1e}, L^T R = 1 {d_bi:.1e}, resolvent {d_res:.1e}')
    return ok


def check_gf2(cases):
    ok = True
    for name in ('H4/STO-3G', 'H2O/6-31G'):
        st, lev = cases[name]
        c = CBB2Cycle2(st, lev, 'L0', 'L0', 'dyn')
        z = points(c)
        sa = c.sigma_c(parts=('pp',))(z)
        err = 0.0
        for p in range(c.n):
            rD, rX, poles = sigma2_poles(lev, c.nocc, p, B_aa=st.B)
            ref = ((rD + rX)[None, :] / (z[:, None] - poles[None, :])).sum(1)
            err = max(err, rel(sa[:, p, p], ref))
        ok &= check(err < ROUNDING_TOL, f"{name}: Sigma_A of the response 'L0' = GF2 at cycle 1's levels", f'{err:.1e}')
    return ok


def check_pph(cases):
    ok = True
    for name in ('H4/STO-3G', 'H2O/6-31G'):
        st, lev = cases[name]
        o, v = np.arange(st.nocc), np.arange(st.nocc, st.N)
        err = 0.0
        for kernel in ('L0', 'L1'):
            sk = static_kernel_blocks(lev, st.B, st.nocc, kernel)
            for resp in ('L0', 'L2'):
                c = CBB2Cycle2(st, lev, kernel, resp, 'ph', static_kernel=sk)
                z = points(c)
                t = np.einsum('pqia,Sia->Spq', c.eri[:, :, o][:, :, :, v], c.sX + c.sY)
                Kp = c.K(c.s_rho_plus) + c.K_eff(c.s_rho_plus)
                Km = c.K(c.s_rho_minus) + c.K_eff(c.s_rho_minus)
                ref = (np.einsum('Spi,Siq,zSi->zpq', t[:, :, o], Kp[:, o, :],
                                 1.0 / (z[:, None, None] - lev[o][None, None, :] + c.sOm[None, :, None]))
                       + np.einsum('Spa,Saq,zSa->zpq', t[:, :, v], Km[:, v, :],
                                   1.0 / (z[:, None, None] - lev[v][None, None, :] - c.sOm[None, :, None])))
                err = max(err, rel(c.sigma_c()(z), ref))
        ok &= check(err < ROUNDING_TOL, f'{name}: P-ph = cycle 1\'s form with the response\'s bosons and K + K_eff',
                    f'{err:.1e} over kernels L0, L1 and responses L0, L2')
    return ok


def check_variants(cases):
    ok = True
    for name in ('H4/STO-3G', 'LiH/STO-3G'):
        st, lev = cases[name]
        sk = {k: static_kernel_blocks(lev, st.B, st.nocc, k) for k in ('L0', 'L1')}
        worst = dict(body=0.0, diag=0.0, root=0.0)
        pairs = []
        for kernel, resp, vertex in VARIANTS:
            c = CBB2Cycle2(st, lev, kernel, resp, vertex, static_kernel=sk[kernel])
            z = points(c)
            full = c.sigma_c()
            worst['body'] = max(worst['body'], rel(full(z), c.sigma_c_at(z)))
            pairs.append(len(full.pairs[0]))
            for p in (st.nocc - 2, st.nocc - 1, st.nocc):
                pos, res, pp = c.sigma_c_diagonal(p)
                worst['diag'] = max(worst['diag'], rel(diagonal_at(pos, res, pp, z), full(z)[:, p, p]))
                mine = c.quasiparticle(p)[0]
                keep = np.abs(full.pairs[2][:, p, p]) > 0
                ref = paired_root(p, float(c.e_hf[p]), PairedPoleSum(
                    np.zeros((1, 1)), full.poles, full.residues[:, p, p][:, None, None],
                    (full.pairs[0][keep], full.pairs[1][keep], full.pairs[2][keep, p, p])))
                worst['root'] = max(worst['root'], abs(mine.energy - ref.energy), abs(mine.weight - ref.weight))
        ok &= check(max(worst.values()) < ROUNDING_TOL,
                    f'{name}: ten variants, list = body form, one-orbital path = list, roots and Z',
                    f"{worst['body']:.1e}, {worst['diag']:.1e}, {worst['root']:.1e} (pair terms per variant {pairs})")
    return ok


def acting(blocks):
    """The fields of Blocks as they act: the line block on its side mask."""
    out = {f: getattr(blocks, f) for f in ('pp', 'pq', 'qp', 'boson')}
    out['line'] = None if blocks.line is None else blocks.line * blocks._side_mask()
    return out


def check_structure(cases):
    ok = True
    for name in ('H4/STO-3G', 'LiH/STO-3G'):
        st, lev = cases[name]
        c = CBB2Cycle2(st, lev, 'L0', 'TDHF', 'dyn')
        g = c.F[:3].astype(complex)
        _, Pm, Ppt = c._linear(g, np.flip(g, 0), ('b', 'c'))
        two = max(np.abs(Pm).max(), np.abs(Ppt).max())
        moved = 0.0
        for kernel in ('L0', 'L1'):
            c = CBB2Cycle2(st, lev, kernel, 'L2', 'dyn')
            H1 = c.pole_blocks(c.F[:3])
            c.s_field_plus, c.s_field_minus = c.K(c.s_rho_plus), c.K(c.s_rho_minus)
            H2 = c.pole_blocks(c.F[:3])
            for (_, A, _), (_, B, _) in zip([(0, H1[0], 0)] + H1[1], [(0, H2[0], 0)] + H2[1]):
                a, b = acting(A), acting(B)
                moved = max([moved] + [np.abs(a[f] - b[f]).max() for f in a if a[f] is not None])
        ok &= check(two == 0.0 and moved < 1e-14,
                    f"{name}: bare pairs' two-boson coefficients, P-dyn's blocks as they act with K_eff in the fields",
                    f'{two:.1e}, {moved:.1e} (|K_eff rho| {np.abs(c.K_eff(c.s_rho_plus)).max():.1e})')
    return ok


def diagram_sets(order):
    """{(kernel, response): (Sigma_A, Sigma_B)} as Sums through the order, and the time it took."""
    alg = SymbolicBackend(order, 1)
    G0 = alg.line0
    K = alg.kernel(lambda g: alg.sigma_h(g) + alg.sigma_x(g), G0)
    L = {'L0': alg.solve_l(G0, Sum(4)), 'TDHF': alg.solve_l(G0, K)}

    def S_c(Kk):
        return lambda g: alg.sigma_il(g, alg.apply_kernel(K, alg.solve_l(g, Kk)))
    Kc = {'L0': alg.kernel(S_c(Sum(4)), G0), 'L1': alg.kernel(S_c(K), G0)}
    return {(k, r): (alg.sigma_il(G0, alg.apply_kernel(K, L[r])), alg.sigma_il(G0, alg.apply_kernel(Kc[k], L[r])))
            for k in Kc for r in L}


def by_order(S):
    out = {}
    for d, c in terms_of(S):
        out.setdefault(len(d[3]), {})[d] = c
    return out


def check_orders(cases):
    ok = True
    sets = {order: diagram_sets(order) for order, _ in ORDERS.values()}
    radius, npts = 0.3, 32
    lams = radius * np.exp(2j * np.pi * np.arange(npts) / npts)

    def coef(vals, k):
        return (np.fft.fft(np.array(vals), axis=0) / npts)[k] / radius ** k
    for name, (order, which) in ORDERS.items():
        st, lev = cases[name]
        for label in which:
            levels = st.e.copy() if label == 'start' else lev
            ns = SimpleNamespace(e=levels, nocc=st.nocc, spin=st.spin, N=st.N, eri=lambda hf=True, st=st: st.eri(hf))
            worst, size = 0.0, 0.0
            for (kernel, resp), (A, B) in sets[order].items():
                vals = {('pp',): [], ('b', 'c'): []}
                for lam in lams:
                    c = CBB2Cycle2(st, levels, kernel, resp, 'dyn', coupling=lam)
                    z = points(c)[:2]
                    for parts in vals:
                        vals[parts].append(c.sigma_c_at(z, parts=parts))
                for parts, ref in ((('pp',), by_order(A)), (('b', 'c'), by_order(B))):
                    for k in range(2, order + 1):
                        want = orderings.sigma_sum(ref.get(k, {}), ns, z)
                        worst = max(worst, np.abs(coef(vals[parts], k) - want).max())
                        size = max(size, np.abs(want).max())
            ok &= check(worst < ORDER_TOL,
                        f"{name}, {label}'s levels: lambda^2 .. lambda^{order} of Sigma_A and Sigma_B = their diagrams",
                        f'{worst:.1e} absolute (largest coefficient {size:.1e})')
    return ok


def check_seed(cases):
    ok = True
    for name in ('H4/STO-3G', 'H2O/6-31G'):
        st, lev = cases[name]
        solver = LinearResponseSolver(lev, coeff_df=st.B)
        A1, B1 = solver.build_casida_matrices(st.nocc, lBSE=True, W_aux=None, triplet=False)
        err = 0.0
        for kernel in ('L0', 'L1'):
            sk = static_kernel_blocks(lev, st.B, st.nocc, kernel)
            c = CBB2Cycle2(st, lev, kernel, 'L2', 'dyn', static_kernel=sk)
            err = max(err, rel(c.A_seed, A1 + sk[0]), rel(c.B_seed, B1 + sk[1]))
        ok &= check(err < 1e-14, f"{name}: BSE(2)'s Casida matrices = MBPTcode's on the same factors and levels",
                    f'{err:.1e}')
    return ok


def check_levels(cases):
    ok = True
    for name in ('H4/STO-3G', 'H2O/6-31G'):
        st, lev = cases[name]
        _, Z, kept = cycle1_levels(st)
        s1 = Cycle1(st).sigma()
        resid, against = 0.0, 0.0
        for p in range(st.N):
            _, poles, res = s1.element(p)
            resid = max(resid, abs(lev[p] - st.e[p] - np.real((res / (lev[p] - poles)).sum())))
            against = max(against, abs(qp_root(st, s1, p).energy - lev[p]))
        ok &= check(max(resid, against) < LEVEL_TOL and not kept.any() and np.all((Z > 0) & (Z <= 1)),
                    f"{name}: cycle 1's levels solve their equation and equal Cycle1's roots",
                    f'residual {resid:.1e} Ha, against Cycle1 {against:.1e} Ha, Z {Z.min():.3f} to {Z.max():.3f}')
    return ok


def run():
    warnings.simplefilter('ignore')
    t0 = time.time()
    cases = starts()
    ok = True
    for f in (check_sgil_limit, check_closure, check_gf2, check_pph, check_variants, check_structure, check_orders,
              check_seed, check_levels):
        t1 = time.time()
        print(f.__name__)
        ok &= f(cases)
        print(f'  ({time.time() - t1:.1f} s)')
    print(f'{time.time() - t0:.1f} s')
    return ok


def test_cb_b2_cycle2():
    assert run()


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
