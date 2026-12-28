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
   bosons are the kernel's) against the body form, the diagonal elements of every orbital in one pass
   (`sigma_c_diagonals`, cb_b2_rows; on H4 with the response's four bosons in batches of three) against the list's, for
   the whole vertex and for each of its blocks alone, and three orbitals' roots and weights (`quasiparticles`) against
   those of the list's elements. One variant also at a coupling of -0.3, where the factors are imaginary. And on LiH
   stretched to 4.4 Bohr an orbital whose root of Sigma^(2) has Z > 1.
6. Two statements of the derivation: the two-boson coefficients of bare pairs (kernel 'L0') vanish for any ends, and
   P-dyn's vertex blocks as they act (the line block on its side mask) do not change when the seed's fields
   (K + K_eff) rho become K rho.
7. The coupling expansion: the lambda^k coefficients of Sigma_A and Sigma_B at fixed levels, by a circle of complex
   lambda (k = 2 .. 4 on H4 at the start's and at cycle 1's levels, k = 2 .. 3 on H2O/STO-3G at cycle 1's), against
   the diagram sets of their definitions on the symbolic backend, Sigma_A = sigma_il(G, K L) and Sigma_B =
   sigma_il(G, K_c L) with K_c = kernel(S_c, G) and S_c[g] = sigma_il(g, K L_k[g]) (L_k = solve_l(g, 0) for 'L0',
   solve_l(g, K) for 'L1'), L = solve_l(G, 0) or solve_l(G, K), evaluated by time orderings on G~.
8. BSE(2)'s seed: at cycle 1's levels its Casida matrices against LinearResponseSolver.build_casida_matrices plus the
   static kernel assembled here as second_order_bse adds it (SecondOrderKernel's A(2) and B(2), or
   FirstCycleKernel.blocks(0), symmetrized); at the start's levels its bosons against second_order_bse's static roots
   on the start's factors (the driver's density-fitting factors replaced by the start's here); and K_eff on a random
   real density against A_eff and B_eff (Eq. E7), these real and complex. static_kernel_blocks refuses complex factors.
9. cycle1_levels: each level solves w = e_p + Sigma^(1)_c,pp(w) with the poles of milestone 1's Cycle1 and is the root
   that the rule of check 10 keeps among all its roots (H4, H2O/6-31G, LiH stretched to 4.4 Bohr). Two levels are not
   the root of largest Z in (0, 1], there a satellite, but the quasiparticle at Z > 1: Li's 1s in that LiH, and CH2O's
   1b2 orbital in 6-31G (occupied orbitals only, on the module's own poles), the case that led to the rule.
10. The root rule on self-energies with negative residues (ROOT_CASES), against every real root of the equation, the
   eigenvalues of [[e_p, c^T], [c, diag z]] with c^2 the residues. With z_max 1 paired_root keeps the largest Z in
   (0, 1], with z_max CLOSED_FORMS_Z_MAX and 10 the root nearest the level among those with Z in [0.5, z_max], else that
   of z_max 1. out lists the good roots it passed over and tells whether the root is a quasiparticle's and whether
   Z > 1. Each case as it is, with 200 poles of 1e-12 Ha^2 about the level, with far poles and the compressed search,
   and with a complex pair (the smooth part). A root 7 mHa from a double pole is refused, unless the double pole has no
   weight. And the search behind the rule, _good_roots, on random lists of up to 120 poles in cells of 16 intervals:
   every root with Z in [0.5, 2] within 1 Ha of the level and no other.
11. Near-coincident poles in the one-pass diagonal elements, on a bent H4/STO-3G chain without symmetry. With the gap
   below which a pair of poles stays whole raised from 1e-6 to 0.2 Ha, the four kinds of pair terms of cb_b2_rows
   occur together, and every element must stay the full list's at the default gap. And with a level moved onto a
   satellite it couples to, which the full list refuses, the elements against the limit of the full list from both
   sides, [4 (f(d) + f(-d)) - f(2 d) - f(-2 d)] / 6 with an error of order d^4 (d = 1 mHa). And with the bar for
   splitting three poles lowered until it refuses some orbitals and not all: `quasiparticles` gives NaN and the reason
   for those and the same roots as before for the others, and `sigma_c_diagonals` raises.

Measured on one thread (53 s, 0.39 GB at most, 2026-12-22), relative to the largest element compared unless said
otherwise, on linear H4/STO-3G (1.8 Bohr apart), LiH/STO-3G (degenerate pi levels, 144 and 96 pair terms of double
poles in two variants), H2O/STO-3G and H2O/6-31G at pyscf's exact integrals:
| check | measured | bar |
|---|---|---|
| 1. SG-I/L limit: list, one-orbital path (SG-I/L's own under closure 'dyson'), roots and Z | 0, 0, 0 | 1e-12 |
| 2. closure: H~ R = R E, L^T R = 1, resolvent | 9.5e-16, 0, 5.1e-14 | 1e-12 |
| 3. Sigma_A of L_0 against GF2 | 2.6e-15 | 1e-12 |
| 4. P-ph against its direct form | 6.2e-16 | 1e-12 |
| 5. list against body form, one-pass elements against list, roots and Z | 1.5e-14, 5.9e-13, 1.9e-14 | 1e-12, 1e-11, 1e-12 |
| 6. two-boson coefficients of bare pairs, P-dyn's blocks with and without K_eff | 0, 0 | 0, 1e-14 |
| 7. lambda^2 .. lambda^4 (H4), lambda^3 (H2O) against the diagram sets | 8.7e-17, 1.1e-15 absolute | 1e-11 absolute |
| 8. Casida matrices, bosons against second_order_bse, K_eff on a random density | 0, 1.5e-14, 2.5e-16 | 1e-12 |
| 9. cycle 1's levels: residual and Z F' - 1, against all roots | 1.9e-12, 2.6e-14 Ha | 1e-10 |
| 10. the root rule and its search: roots and Z against all roots | 1.8e-14, 2.0e-15 absolute | 1e-11 |
| 11. pairs kept whole at a gap of 0.2 Ha, a level on a satellite against its limit | 8.4e-15, 4.0e-11 | 1e-12, 2e-9 |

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
from src.Base.numerical_flags import collecting
from src.Base.numerics.constants import CLOSED_FORMS_Z_MAX, QP_WINDOW_Z_MIN
from src.SingleReference.ADC.second_order import sigma2_poles
from src.SingleReference.HedinCycles.closed_forms import (CBB2Cycle2, Cycle1, SGILCycle2, cb_b2_cycle2, cb_b2_rows,
                                                          sg_il_cycle2)
from src.SingleReference.HedinCycles.closed_forms.cb_b2_cycle2 import (PairedPoleSum, cycle1_levels, paired_root,
                                                                       static_kernel_blocks)
from src.SingleReference.HedinCycles.closed_forms.compare import relative as rel
from src.SingleReference.HedinCycles.closed_forms.diagrams import orderings
from src.SingleReference.HedinCycles.closed_forms.diagrams.evaluator import terms_of
from src.SingleReference.HedinCycles.closed_forms.diagrams.graph import Sum
from src.SingleReference.HedinCycles.closed_forms.diagrams.symbolic import SymbolicBackend
from src.SingleReference.HedinCycles.closed_forms.realaxis import qp_root
from src.SingleReference.HedinCycles.closed_forms.sg_il_cycle2 import ConfluentPoles
from src.SingleReference.LinearResponse.first_cycle_kernel import FirstCycleKernel
from src.SingleReference.LinearResponse.linear_response import LinearResponseSolver
from src.SingleReference.LinearResponse.second_order_kernel import SecondOrderKernel

ROUNDING_TOL = 1e-12
ORDER_TOL = 1e-11
LEVEL_TOL = 1e-10
#: roots and weights of check 10, on lists with poles close to a root
ROOT_TOL = 1e-11
#: check 5's one-pass elements: on LiH's 1s the terms of Sigma_B cancel to 1/2000 of their size
ELEMENT_TOL = 1e-11
#: check 11: the raised gap (Ha), the step d (Ha) of the limit from both sides and its bar (relative)
WIDE_GAP, LIMIT_STEP, LIMIT_TOL = 0.2, 1e-3, 2e-9
#: check 10's self-energies sum_k r_k / (w - z_k) at e_p = 0: (poles, residues, the Z kept at z_max 1, 2 and 10, what
#: they hold, whether other poles may join without changing that)
ROOT_CASES = (((-0.3, 0.5), (0.002, -0.01), (0.019, 1.027, 1.027), 'a quasiparticle above one', True),
              ((-0.3, 0.2), (0.002, -0.0093), (0.019, 0.019, 3.812), 'a near-tangency above two and a satellite', True),
              ((-1.2, -0.5), (-0.262, 0.038), (0.942, 0.942, 0.942), 'a near-tangency at Z 1.48 far from the level',
               True),
              ((-1.2, -0.5), (-0.262, 0.0318), (0.995, 0.970, 0.970), 'a near-tangency at Z 0.995 far from the level',
               True),
              ((-0.2248, 0.4579, -0.6445), (0.0037, -0.0121, -0.0820), (0.584, 1.087, 1.087),
               'a quasiparticle above one and a farther root at Z 0.584', True),
              ((-0.5511, -0.0667), (-0.038303, 0.009852), (0.719, 0.533, 0.533),
               'a quasiparticle at Z 0.533 and a farther root at Z 0.719', True),
              ((-0.29, -0.69), (0.033, -0.062), (0.819, 0.819, 0.819),
               'a quasiparticle at Z 0.819 and a farther root above one', True),
              ((-0.2127, -0.8574, -1.0514), (0.0232, 0.0248, -0.2726), (0.497, 1.863, 1.863),
               'a root just below one half and a farther one above one', True),
              ((-0.0083, 0.5), (-2.1e-6, 0.002), (0.0078, 1.162, 1.162), 'two roots 3 mHa apart by a weak pole', True),
              ((-0.0039835, 0.5), (-2.5e-11, 0.002), (0.0078, 1.160, 1.160), 'two roots 11 uHa apart by a weak pole',
               False),
              ((-0.3,), (-0.0215,), (2.872, 2.872, 2.872), 'no root with Z in (0, 1]', False))
#: the RHF of each start (check 8 runs second_order_bse on it)
MEAN_FIELDS = {}


def most(*values):
    """The largest of the values, nan where one of them is nan (Python's max can drop it)."""
    return float(np.max(values))
#: the order of the coupling expansion per molecule and its levels (both, or cycle 1's alone)
ORDERS = {'H4/STO-3G': (4, ('start', 'cycle 1')), 'H2O/STO-3G': (3, ('cycle 1',))}
H4 = ('H 0 0 0; H 0 0 1.8; H 0 0 3.6; H 0 0 5.4', 'sto-3g')
H4_BENT = ('H 0 0 0; H 0 0.41 2.25; H 0.77 0 4.17; H 0 0.52 6.3', 'sto-3g')
LIH = ('Li 0 0 0; H 0 0 3.0', 'sto-3g')
LIH_LONG = ('Li 0 0 0; H 0 0 4.4', 'sto-3g')
CH2O = ('C 0 0 0; O 0 0 2.27; H 0 1.77 -1.1; H 0 -1.77 -1.1', '6-31g')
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
        MEAN_FIELDS[name] = mf = rhf(atom, basis)
        st = start_from_mf(mf, name)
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
            d_diag = most(d_diag, rel(diagonal_at(*cb.sigma_c_diagonal(p), z), diagonal_at(*sg.sigma_c_diagonal(p), z)))
            want = sg.quasiparticle(p)[0]
            for root in (cb.quasiparticle(p)[0], cb.quasiparticles([p])[0][0]):
                d_root = most(d_root, abs(root.energy - want.energy), abs(root.weight - want.weight))
        ok &= check(most(d_list, d_diag, d_root) < ROUNDING_TOL,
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
            d_res = most(d_res, rel((c.R / (z - c.E)[None, :]) @ c.L.T, np.linalg.inv(z * np.eye(c.N1) - Ht)))
        ok &= check(most(d_eig, d_bi, d_res) < ROUNDING_TOL, f'{name}: the closure is the eigen-decomposition of H~',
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
            err = most(err, rel(sa[:, p, p], ref))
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
                err = most(err, rel(c.sigma_c()(z), ref))
        ok &= check(err < ROUNDING_TOL, f'{name}: P-ph = cycle 1\'s form with the response\'s bosons and K + K_eff',
                    f'{err:.1e} over kernels L0, L1 and responses L0, L2')
    return ok


def routes(st, lev, sk, variants=VARIANTS):
    """(worst, pairs) of the variants at the levels lev with the static kernels sk by kernel: the largest differences of
    the pole list from the body form (worst['body']), of the diagonal elements in one pass from the list's, for the
    whole vertex and for each of its blocks ('diag'), and of three orbitals' roots and weights from those of the list's
    elements ('root'), and the number of pair terms in each list."""
    worst, pairs = dict(body=0.0, diag=0.0, root=0.0), []
    for kernel, resp, vertex in variants:
        c = CBB2Cycle2(st, lev, kernel, resp, vertex, static_kernel=sk[kernel])
        z = points(c)
        full = c.sigma_c()
        worst['body'] = most(worst['body'], rel(full(z), c.sigma_c_at(z)))
        pairs.append(len(full.pairs[0]))
        for parts in (None,) + ((('pp',), ('b',), ('c',), ('b', 'c')) if vertex == 'dyn' else ()):
            want = (full if parts is None else c.sigma_c(parts=parts))(z)
            for p, (pos, res, pp, _) in enumerate(c.sigma_c_diagonals(range(c.n), parts)):
                worst['diag'] = most(worst['diag'], rel(diagonal_at(pos, res, pp, z), want[:, p, p]))
        ps = (st.nocc - 2, st.nocc - 1, st.nocc)
        for p, (mine, _) in zip(ps, c.quasiparticles(ps)):
            keep = np.abs(full.pairs[2][:, p, p]) > 0
            ref = paired_root(p, float(c.e_hf[p]), PairedPoleSum(
                np.zeros((1, 1)), full.poles, full.residues[:, p, p][:, None, None],
                (full.pairs[0][keep], full.pairs[1][keep], full.pairs[2][keep, p, p])), z_max=CLOSED_FORMS_Z_MAX)
            worst['root'] = most(worst['root'], abs(mine.energy - ref.energy), abs(mine.weight - ref.weight))
    return worst, pairs


def check_variants(cases):
    ok = True
    for name in ('H4/STO-3G', 'LiH/STO-3G'):
        st, lev = cases[name]
        batch = cb_b2_rows.CLOSED_FORMS_ROW_BATCH
        cb_b2_rows.CLOSED_FORMS_ROW_BATCH = 3 if name.startswith('H4') else batch
        worst, pairs = routes(st, lev, {k: static_kernel_blocks(lev, st.B, st.nocc, k) for k in ('L0', 'L1')})
        cb_b2_rows.CLOSED_FORMS_ROW_BATCH = batch
        with warnings.catch_warnings():                                   # imaginary factors: no part is cast away
            warnings.simplefilter('error', np.exceptions.ComplexWarning)
            c = CBB2Cycle2(st, lev, 'L1', 'L0', 'dyn', coupling=-0.3)
            z = points(c)
            want = c.sigma_c()(z)
            for p, (pos, res, pp, _) in enumerate(c.sigma_c_diagonals(range(c.n))):
                worst['diag'] = most(worst['diag'], rel(diagonal_at(pos, res, pp, z), want[:, p, p]))
        ok &= check(most(worst['body'], worst['root']) < ROUNDING_TOL and worst['diag'] < ELEMENT_TOL,
                    f'{name}: ten variants, list = body form, diagonal elements in one pass = list, roots and Z',
                    f"{worst['body']:.1e}, {worst['diag']:.1e}, {worst['root']:.1e} (pair terms per variant {pairs})")
    st = start_from_mf(rhf(*LIH_LONG), 'LiH/STO-3G at 4.4 Bohr')
    c = CBB2Cycle2(st, cycle1_levels(st)[0], 'L0', 'L0', 'dyn')
    notes, note = [], {}
    (root, sig), = c.quasiparticles([5], out=notes)
    alone, house = c.quasiparticle(5, out=note)[0], paired_root(5, float(c.e_hf[5]), sig)
    resid = abs(root.energy - c.e_hf[5] - sig(root.energy)[0, 0])
    ok &= check(resid < ROUNDING_TOL and house.weight < QP_WINDOW_Z_MIN and 1.0 < root.weight <= CLOSED_FORMS_Z_MAX
                and abs(alone.energy - root.energy) < ROUNDING_TOL and notes[0]['z_above_one'] and note['z_above_one'],
                "LiH/STO-3G at 4.4 Bohr, orbital 5: Sigma^(2)'s quasiparticle above one, in one pass and alone",
                f'Z {root.weight:.3f}, the house rule {house.weight:.3f}, residual {resid:.1e} Ha')
    return ok


def check_near_poles(cases):
    st = start_from_mf(rhf(*H4_BENT), 'bent H4/STO-3G')
    lev = cycle1_levels(st)[0]
    sk = {k: static_kernel_blocks(lev, st.B, st.nocc, k) for k in ('L0', 'L1')}
    variants = [(k, r) for k in ('L0', 'L1') for r in ('L0', 'L2')]
    largest = {}
    pair = cb_b2_rows._Collect.pair

    def recorded(self, a, b, A, kind):
        largest[kind] = most(largest.get(kind, 0.0), np.abs(A).max(initial=0.0))
        pair(self, a, b, A, kind)
    wide, gap = 0.0, cb_b2_rows.CLOSED_FORMS_CONFLUENT_GAP
    for kernel, resp in variants:
        z = points(CBB2Cycle2(st, lev, kernel, resp, 'dyn', static_kernel=sk[kernel]))
        full = CBB2Cycle2(st, lev, kernel, resp, 'dyn', static_kernel=sk[kernel]).sigma_c()(z)
        cb_b2_rows._Collect.pair = recorded
        cb_b2_rows.CLOSED_FORMS_CONFLUENT_GAP = cb_b2_cycle2.CLOSED_FORMS_CONFLUENT_GAP = WIDE_GAP
        try:
            c = CBB2Cycle2(st, lev, kernel, resp, 'dyn', static_kernel=sk[kernel])
            for p, (pos, res, pp, _) in enumerate(c.sigma_c_diagonals(range(c.n))):
                wide = most(wide, rel(diagonal_at(pos, res, pp, z), full[:, p, p]))
        finally:
            cb_b2_rows._Collect.pair = pair
            cb_b2_rows.CLOSED_FORMS_CONFLUENT_GAP = cb_b2_cycle2.CLOSED_FORMS_CONFLUENT_GAP = gap
    ok = check(wide < ROUNDING_TOL and set(largest) == set('abcd') and min(largest.values()) > 1e-5,
               f'bent H4/STO-3G, gap {WIDE_GAP:g} Ha: the diagonal elements = the full list at {gap:g} Ha, with pair terms '
               'of all four kinds', f"{wide:.1e} (largest amplitude, Ha^3: "
               + ', '.join(f'{k} {largest[k]:.0e}' for k in sorted(largest)) + ')')
    limit, refused, kept, alone = 0.0, 0, 0, []
    top = st.N - 1
    for kernel, resp in variants:
        def make(x):
            e = lev.copy()
            e[top] += x
            return CBB2Cycle2(st, e, kernel, resp, 'dyn', static_kernel=sk[kernel])
        c = make(0.0)
        y = int(np.argmin(np.where(np.abs(c.Cb[top]) > 1e-3, np.abs(c.D - c.e[top]), np.inf)))
        x, step = 0.0, 1e-3                                    # the shift that puts the satellite y on the level
        off = c.D[y] - c.e[top]
        for _ in range(12):
            new = make(x + step)
            moved = new.D[y] - new.e[top]
            x += step
            if moved == off or abs(moved) < 1e-15:
                break
            step, off = -moved * step / (moved - off), moved
        c = make(x)
        z = points(c)
        kept += len(c.closure_pairs[0])
        try:
            c.sigma_c()
        except ConfluentPoles:
            refused += 1
        f = {j: make(x + j * LIMIT_STEP).sigma_c()(z) for j in (-2, -1, 1, 2)}
        want = (4 * (f[1] + f[-1]) - f[2] - f[-2]) / 6
        for p, (pos, res, pp, _) in enumerate(c.sigma_c_diagonals(range(c.n))):
            limit = most(limit, rel(diagonal_at(pos, res, pp, z), want[:, p, p]))
        if resp == 'L2':
            alone.append(refused_alone(c))
    ok &= check(limit < LIMIT_TOL and refused == len(variants) == kept,
                'bent H4/STO-3G, a level on a satellite it couples to (refused by the full list): the diagonal elements '
                '= the limit from both sides',
                f'{limit:.1e} at d = {LIMIT_STEP:g} Ha, {refused} of {len(variants)} refused')
    ok &= check(all(same for _, same in alone),
                'bent H4/STO-3G, the same with a lower bar for splitting three poles: the refused orbitals give NaN and '
                "the reason, the others' roots do not move",
                "refused with kernel 'L0' and 'L1': " + ', '.join(str(ps) for ps, _ in alone))
    return ok


def refused_alone(c):
    """(refused orbitals, whether all went as it should) of c.quasiparticles with CLOSED_FORMS_TRIPLE_LOSS lowered until
    it refuses some orbitals and not all: NaN, no list and a reason for these, the roots of the usual bar for the
    others, ConfluentPoles from sigma_c_diagonals, and the named flag 'cb_b2_row_refused' for each one refused."""
    ps, bar = range(c.n), cb_b2_rows.CLOSED_FORMS_TRIPLE_LOSS
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            before = c.quasiparticles(ps, out=[])
            for power in np.arange(-13, -45, -0.25):
                cb_b2_rows.CLOSED_FORMS_TRIPLE_LOSS = 10.0 ** power
                notes = []
                after = c.quasiparticles(ps, out=notes)
                gone = [p for p in ps if 'coupled poles' in notes[p].get('refused', '')]
                if gone:
                    break
            flags = []
            with collecting(flags):
                c.quasiparticles(gone)
        same = 0 < len(gone) < c.n and [f['flag'] for f in flags] == ['cb_b2_row_refused'] * len(gone)
        for p in ps:
            (a, sig), (b, _) = after[p], before[p]
            if p in gone or np.isnan(b.energy):
                same &= np.isnan(a.energy) and (sig is None) == (p in gone)
            else:
                same &= abs(a.energy - b.energy) < ROOT_TOL and abs(a.weight - b.weight) < ROOT_TOL
        try:
            c.sigma_c_diagonals(ps)
            same = False
        except ConfluentPoles:
            pass
    finally:
        cb_b2_rows.CLOSED_FORMS_TRIPLE_LOSS = bar
    return gone, bool(same)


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
        two = most(np.abs(Pm).max(), np.abs(Ppt).max())
        moved = 0.0
        for kernel in ('L0', 'L1'):
            c = CBB2Cycle2(st, lev, kernel, 'L2', 'dyn')
            H1 = c.pole_blocks(c.F[:3])
            c.s_field_plus, c.s_field_minus = c.K(c.s_rho_plus), c.K(c.s_rho_minus)
            H2 = c.pole_blocks(c.F[:3])
            for (_, A, _), (_, B, _) in zip([(0, H1[0], 0)] + H1[1], [(0, H2[0], 0)] + H2[1]):
                a, b = acting(A), acting(B)
                moved = most([moved] + [np.abs(a[f] - b[f]).max() for f in a if a[f] is not None])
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
                        worst = most(worst, np.abs(coef(vals[parts], k) - want).max())
                        size = most(size, np.abs(want).max())
            ok &= check(worst < ORDER_TOL,
                        f"{name}, {label}'s levels: lambda^2 .. lambda^{order} of Sigma_A and Sigma_B = their diagrams",
                        f'{worst:.1e} absolute (largest coefficient {size:.1e})')
    return ok


def check_seed(cases):
    import src.SingleReference.BSE.second_order_bse as driver
    rng = np.random.default_rng(5)
    ok = True
    for name in ('H4/STO-3G', 'H2O/6-31G'):
        st, lev = cases[name]
        n, no = st.N, st.nocc
        A1, B1 = LinearResponseSolver(lev, coeff_df=st.B).build_casida_matrices(no, lBSE=True, W_aux=None,
                                                                                triplet=False)
        err_m, err_w, err_k = 0.0, 0.0, 0.0
        factors = driver.get_density_fitting_coefficients
        driver.get_density_fitting_coefficients = lambda mol, mf, B=st.B: B          # the driver on the start's factors
        try:
            for kernel in ('L0', 'L1'):
                if kernel == 'L0':                    # the static kernel as second_order_bse adds it, built here
                    k = SecondOrderKernel(lev, st.B, no, spin='singlet', rule='v')
                    A2, B2 = k.A(), k.B()
                else:
                    A2, B2 = (np.real(M) for M in FirstCycleKernel(lev, st.B, no, spin='singlet',
                                                                   rule='v').blocks(0.0))
                c = CBB2Cycle2(st, lev, kernel, 'L2', 'dyn')
                err_m = most(err_m, rel(c.A_seed, A1 + 0.5 * (A2 + A2.T)), rel(c.B_seed, B1 + 0.5 * (B2 + B2.T)))
                ref = np.sort(driver.second_order_bse(MEAN_FIELDS[name], kernel='v', dynamical_roots=0,
                                                      l1=kernel)['omega'])
                err_w = most(err_w, rel(np.sort(CBB2Cycle2(st, None, kernel, 'L2', 'dyn').sOm), ref))
                rho = rng.standard_normal((n, n))
                A4, B4 = (M.reshape(no, n - no, no, n - no) for M in (c.A_eff, c.B_eff))
                o, v = slice(0, no), slice(no, n)
                want = np.zeros((n, n))
                want[v, o] = np.einsum('iajb,bj->ai', A4, rho[v, o]) + np.einsum('iajb,jb->ai', B4, rho[o, v])
                want[o, v] = np.einsum('iajb,bj->ia', B4, rho[v, o]) + np.einsum('iajb,jb->ia', A4, rho[o, v])
                err_k = most(err_k, rel(c.K_eff(rho), want))
                c.A_eff, c.B_eff = (0.3 + 0.5j) * c.A_eff, (0.3 + 0.5j) * c.B_eff
                err_k = most(err_k, rel(c.K_eff(rho), (0.3 + 0.5j) * want))
                try:
                    static_kernel_blocks(lev, st.B * np.sqrt(-0.4 + 0j), no, kernel)
                    err_k = np.inf
                except ValueError:
                    pass
        finally:
            driver.get_density_fitting_coefficients = factors
        ok &= check(most(err_m, err_w, err_k) < ROUNDING_TOL,
                    f"{name}: BSE(2)'s Casida matrices = the assembly here, its bosons = second_order_bse's roots, "
                    'K_eff = its real or complex blocks on a random density, complex factors refused',
                    f'{err_m:.1e}, {err_w:.1e}, {err_k:.1e}')
    return ok


def all_roots(z, r, e_p=0.0):
    """(w, Z): the real roots of w = e_p + sum_k r_k / (w - z_k), ascending, and their Z = 1 / (1 + sum_k r_k /
    (w - z_k)^2), from the real eigenvalues of [[e_p, c^T], [c, diag z]] with c^2 = r (complex z and r in conjugate
    pairs), polished by Newton's method. A root on a pole too weak to weigh it is left out."""
    z, r = np.asarray(z, dtype=complex), np.asarray(r, dtype=complex)
    A = np.diag(np.append(e_p, z))
    A[0, 1:] = A[1:, 0] = np.sqrt(r)
    w = np.linalg.eigvals(A)
    w = w.real[np.abs(w.imag) < 1e-9]
    with np.errstate(all='ignore'):
        for _ in range(4):
            d = 1.0 / (w[:, None] - z)
            F, dF = w - e_p - (r * d).sum(1).real, 1.0 + (r * d * d).sum(1).real
            w = w - F / dF
    w, Z = w[np.abs(F) < 1e-12], 1.0 / dF[np.abs(F) < 1e-12]
    order = np.argsort(w)
    w, Z = w[order], Z[order]
    new = np.diff(w, prepend=-np.inf) > 1e-11
    return w[new], Z[new]


def rule(w, Z, e_p, z_max):
    """(the index of the root that paired_root should keep among the roots w of weight Z, whether it is a good one, the
    indices of those it should list as others)."""
    valid = [k for k in range(len(w)) if 0.0 < Z[k] <= 1.0]
    house = max(valid, key=lambda k: Z[k]) if valid else min(range(len(w)), key=lambda k: abs(w[k] - e_p))
    if z_max == 1.0:
        return house, None, None
    good = [k for k in range(len(w)) if QP_WINDOW_Z_MIN <= Z[k] <= z_max and abs(w[k] - e_p) < 1.0]
    kept = min(good, key=lambda k: abs(w[k] - e_p)) if good else house
    return kept, bool(good), sorted({*good, house} - {kept}, key=lambda k: abs(w[k] - e_p))


def element(z, r, pairs=None, static=0.0):
    none = np.zeros(0, dtype=complex)
    return PairedPoleSum(np.array([[static]]), np.asarray(z, dtype=complex), np.asarray(r, dtype=complex)[:, None, None],
                         (none, none, none) if pairs is None else pairs)


def check_root_rule(cases):
    ok, rng = True, np.random.default_rng(5)
    side = np.array([1.0, -1.0] * 100)
    added = {'as it is': ((), (), {}),
             'weightless poles': (rng.uniform(-0.25, 0.25, 200), np.full(200, 1e-12), {}),
             'compressed': (side * np.linspace(3.0, 9.0, 200), rng.choice([-2e-6, 2e-6], 200), dict(compress=True)),
             'a smooth part': ((0.93 + 0.004j, 0.93 - 0.004j), (1e-5 + 2e-6j, 1e-5 - 2e-6j), {})}
    for z0, r0, weights, what, others_may_join in ROOT_CASES:
        err, told = 0.0, True
        for how, (z1, r1, options) in added.items():
            if how != 'as it is' and not others_may_join:
                continue
            z, r = np.append(z0, z1), np.append(r0, r1)
            w, Z = all_roots(z, r)
            for z_max, weight in zip((1.0, CLOSED_FORMS_Z_MAX, 10.0), weights):
                want, good, others = rule(w, Z, 0.0, z_max)
                for e_p in (0.0, -0.6):                             # the level e_p + the static part stays at zero
                    out = {}
                    root = paired_root(0, e_p, element(z, r, static=-e_p), out=out, z_max=z_max, **options)
                    err = most(err, abs(root.energy - w[want]), abs(root.weight - Z[want]))
                    told &= abs(Z[want] / weight - 1.0) < 0.02 and ('compressed' in out) == (how == 'compressed')
                    if z_max > 1.0:
                        told &= out['quasiparticle'] == good and out['z_above_one'] == bool(Z[want] > 1.0)
                        listed = np.array(out['others']).reshape(-1, 2)
                        told &= len(listed) == len(others) and np.abs(
                            listed - np.column_stack([w[others], Z[others]])).max(initial=0.0) < ROOT_TOL
        ok &= check(err < ROOT_TOL and told, f'z_max 1, {CLOSED_FORMS_Z_MAX:g}, 10 on {what}: the root nearest the level '
                    'with Z in [0.5, z_max], else the largest Z in (0, 1], the others listed, also with the level '
                    'split into e_p and a static part',
                    f"Z {', '.join(f'{x:.3f}' for x in weights)}; {err:.1e} against all roots")
    z, r = (np.array(x) for x in ROOT_CASES[0][:2])
    w0, held = paired_root(0, 0.0, element(z, r), z_max=CLOSED_FORMS_Z_MAX).energy, []
    for A in (1e-30, 1e-6):                                       # a double pole 7 mHa from the root
        try:
            held.append(paired_root(0, 0.0, element(z, r, (np.array([w0 + 7e-3]),) * 2 + (np.array([A]),)),
                                    z_max=CLOSED_FORMS_Z_MAX).energy - w0)
        except ConfluentPoles:
            held.append(None)
    ok &= check(held[0] is not None and abs(held[0]) < ROOT_TOL and held[1] is None,
                'a root 7 mHa from a double pole: kept where the double pole has no weight, refused where it has',
                f'{held}')
    found, wrong, err, cell = 0, 0, 0.0, sg_il_cycle2.CLOSED_FORMS_SCAN_CELL
    none = np.zeros(0, dtype=complex)
    sg_il_cycle2.CLOSED_FORMS_SCAN_CELL = 16
    try:
        for _ in range(150):
            n = rng.integers(2, 121)
            z, e_p = np.sort(rng.uniform(-2.5, 2.5, n)), rng.uniform(-0.3, 0.3)
            r = 10.0 ** rng.uniform(-8, rng.choice([-1, -2, -3]), n) * rng.choice([-1.0, 1.0], n)
            w, Z = all_roots(z, r, e_p)
            on = (Z >= QP_WINDOW_Z_MIN) & (Z <= CLOSED_FORMS_Z_MAX) & (np.abs(w - e_p) < 1.0)
            eq = sg_il_cycle2._AxisEquation(e_p, z, r, none, none, (none, none, none))
            got = np.array(sg_il_cycle2._good_roots(eq, z, 1.0, CLOSED_FORMS_Z_MAX)).reshape(-1, 2)
            found += on.sum()
            if len(got) != on.sum():
                wrong += 1
            elif len(got):
                err = most(err, np.abs(got - np.column_stack([w[on], Z[on]])).max())
    finally:
        sg_il_cycle2.CLOSED_FORMS_SCAN_CELL = cell
    ok &= check(wrong == 0 and err < ROOT_TOL and found > 80,
                '_good_roots on 150 random lists = all roots with Z in [0.5, 2] within 1 Ha of the level',
                f'{found} roots, {wrong} lists wrong, {err:.1e}')
    return ok


def check_levels(cases):
    ok, moved = True, []
    systems = {k: cases[k][0] for k in ('H4/STO-3G', 'H2O/6-31G')}
    systems['LiH/STO-3G at 4.4 Bohr'] = start_from_mf(rhf(*LIH_LONG), 'LiH/STO-3G at 4.4 Bohr')
    for name, st in systems.items():
        lev, Z, kept = cycle1_levels(st)
        s1 = Cycle1(st).sigma()
        resid, against = 0.0, 0.0
        for p in range(st.N):
            _, poles, res = s1.element(p)
            d = 1.0 / (lev[p] - poles)
            resid = most(resid, abs(lev[p] - st.e[p] - np.real((res * d).sum())),
                        abs(Z[p] * np.real(1 + (res * d * d).sum()) - 1))
            w, weights = all_roots(poles, res, st.e[p])
            against = most(against, abs(w[rule(w, weights, st.e[p], CLOSED_FORMS_Z_MAX)[0]] - lev[p]))
            house = qp_root(st, s1, p, z_max=1.0)
            if abs(house.energy - lev[p]) > LEVEL_TOL:
                moved.append((name, p, house.weight, Z[p]))
        ok &= check(most(resid, against) < LEVEL_TOL and not kept.any(),
                    f"{name}: cycle 1's levels solve the equation of Cycle1's poles and are the rule's roots",
                    f'residual {resid:.1e} Ha, against all roots {against:.1e} Ha, Z {Z.min():.3f} to {Z.max():.3f}')
    st = start_from_mf(rhf(*CH2O), 'CH2O/6-31G')
    lev, Z, _ = cycle1_levels(st)
    c = CBB2Cycle2(st, kernel='L1', response='TDHF', vertex='dyn')
    for p in range(st.nocc):
        house = paired_root(p, float(st.e[p]), element(c.D, c.Cb[p] * c.C[:, p]))
        if abs(house.energy - lev[p]) > LEVEL_TOL:
            moved.append(('CH2O/6-31G', p, house.weight, Z[p]))
    ok &= check([x[:2] for x in moved] == [('LiH/STO-3G at 4.4 Bohr', 0), ('CH2O/6-31G', 4)]
                and all(a < QP_WINDOW_Z_MIN and 1.0 < b <= CLOSED_FORMS_Z_MAX for _, _, a, b in moved),
                'the levels that are not the root of largest Z in (0, 1], a satellite, but a quasiparticle at Z > 1: '
                "Li's 1s and CH2O's 1b2 orbital",
                ', '.join(f'{name} orbital {p}: Z {a:.3f} -> {b:.3f}' for name, p, a, b in moved))
    return ok


def run():
    warnings.simplefilter('ignore')
    t0 = time.time()
    cases = starts()
    ok = True
    for f in (check_sgil_limit, check_closure, check_gf2, check_pph, check_variants, check_structure, check_orders,
              check_seed, check_levels, check_root_rule, check_near_poles):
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
