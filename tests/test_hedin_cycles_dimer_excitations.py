"""Neutral excitations of the Hedin cycles on the Hubbard dimer (t = 1): TEST_PLAN's Tier 4 for the density and
spin-density responses (milestone 6, stage C, fast).

Symbols. U is the on-site interaction, c = sqrt(U^2 + 16), chi^(n) and chi_s^(n) the density and spin-density
responses of cycle n (MatsubaraBackend.density_response and spin_response, the singlet and the triplet channel of the
closed shell) in the factors B^P = sqrt(U) |P><P| at the transfers i Omega_m, Omega_m = 2 m pi / beta, and z a complex
frequency. The excitations of a response are the poles p_k of its set-valued AAA fit, with strengths s_k
(HedinCycles.matsubara.excitations). The cluster of a cycle is its excitations with 1 < Re p_k < 3, around the start's
pair energy 2t, and its centroid is Omega_bar = Re[sum_k s_k p_k / sum_k s_k], the first moment of its strength. The
exact excitations omega_k and transition densities d_kP = <k| rho^P |0> (density) and <k| s^P |0> (spin density) come
from a full CI of the dimer (pyscf), with the exact responses at zero temperature
chi_PQ(z) = sum_k d_kP d_kQ [1 / (z - omega_k) - 1 / (z + omega_k)]: at half filling the density reaches one singlet,
at (U + c) / 2, and the spin density one triplet, at (c - U) / 2. The errors are those of the cluster's strongest pole
and of its centroid against that excitation, and d_chi = max |chi^(n) - chi_T| / U over |m| <= 3 (each factor
carries sqrt(U), so chi / U is what has an order). chi_T is the dimer's exact response at the cycles' own temperature:
grand canonical at the grids' beta and the start's chemical potential mu (StartLine.mu), by a Lehmann sum over the 16
Fock states (exact_thermal). The cycles' responses are finite-temperature ones, and against the zero-temperature
response d_chi would hold their thermal part, a floor of about 4.3e-8 at m = 0 that no cycle removes (beta f (1 - f)
with f = exp(-20) the occupation of a level 1 Ha from mu), which flattens the slopes once the cycles' own error
comes near it. A slope is log2 of an error at U = 0.1 over the same error at U = 0.05. Half filling, beta = 20 / t,
and n_fermion = 64, m_boson = 128 and a vertex box of 32 fermionic frequencies by 32 transfers. The grids leave a
U^2 part in chi^(2) that falls as the box grows: the slope of SG-I/L's singlet d_chi from (HF) is 2.1, 2.5, 2.8 and
2.9 at n_vertex = 8, 16, 32 and 64, that of the cycle-based schemes 2.4 at 8 and 2.9 at 32 (measured in the stage C
prototypes against the zero-temperature response, in ~/Documents/Soft mode GW/hedin_cycles_2026-11/m6_stage_c). The
coefficient fits of 2026-12-08 (tests/coupling_orders.py: sum_k c_k U^k fitted to each element at seven U from 0.15
to 0.025) put that part on the box's fermion side, n_vertex. In SG-I/L's singlet d_chi from (HF) its coefficient is
2.7e-3, 4.4e-4, 9.9e-5 and 1.5e-5 at n_vertex = 16, 32, 64 and 128 (the last at n_fermion = 128, the fit from U^2),
4 to 7 times less per doubling, while n_fermion = 128 alone lowers it by 9 % and m_vertex = 64 or m_boson = 512 by
under 1 %. At these grids it holds 26 % of that d_chi at U = 0.025, and 4 % to 7 % in the other (HF) cycle-2 rows.
The centroid of SG-I/L's (HF) singlet carries a U^2 part of 1.6 % that the boson grid sets (its coefficient 6.3e-6
at 61 standard errors at m_boson = 128, unmoved by the vertex box and n_fermion, and under the fit's bar at 256 and
512, 6.3e-7 at 7 and 7.4e-8 at 1 standard error).

1. Cycle 1 of every scheme is the start's response in both channels: the poles sqrt(4 + 2U) and sqrt(4 - 2U) (TDHF,
   from (HF)), sqrt(4 + 4U) and 2 (the RPA, from (H), whose triplet kernel vanishes), each with the strength
   2U / Omega of Casida's one pair, within POLE_TOL and STRENGTH_TOL (measured up to 3.9e-10 and 4.2e-9 relative),
   and the four schemes' responses are equal within IDENTITY_TOL (measured 4.7e-15 relative in the singlet, 0 in the
   triplet). The errors of the pole and of chi scale as U^2 from (HF) and as U from (H) (slopes 1.94 to 2.06 and 0.87
   to 1.01).
2. Cycle 2 of the two SG schemes from both starts in both channels: d_chi and the centroid's error are one order up
   (U^3 from (HF), U^2 from (H): slopes 2.80 to 3.00 and 1.82 to 2.06), while the strongest pole keeps the start's
   order (1.86 to 2.01 from (HF), 0.98 and 0.99 from (H)). SG-I/L keeps the start's pole itself (L^(2) =
   D(Omega) L^(1), D regular at the start's poles: stage B), to KEPT_TOL, and SG-Gamma/W moves it at the start's
   order. The cluster carries the missing shift on poles near the pair energies of G^(1): from (HF) at half filling
   SG-I/L's second pole holds -U/4 of the start pole's strength in the singlet and +U/4 in the triplet (TDHF misses the
   exact excitation by U^2/8 in both channels, and the second pole lies U/2 below the singlet's and above the
   triplet's start pole, so a strength of U^2/8 / (U/2) = U/4 of the start pole's moves the centroid there), within
   WEIGHT_TOL (measured -0.01242 and +0.01212 against -+0.0125 at U = 0.05). Reported, not asserted: from (H) the SG
   schemes split the singlet's strength into two halves (SG-I/L at the RPA's pole and at the pair energy, SG-Gamma/W
   a complex pair between them), their spin responses hold a near double pole at 2t whose two strengths cancel
   ('hedin_exc_negative_weight'), and SG-Gamma/W's strongest singlet pole from (H) lies near the exact excitation
   (slope 1.71).
3. In the spin channel of a spin-symmetric start nothing screens and every Hartree term vanishes, so SG-Gamma/W's spin
   response equals SG-I/L's at cycle 2 to rounding, on the asymmetric dimer (site energies 0 and 0.4t, two electrons
   as at half filling: the site energies break the particle-hole symmetry, not the filling), with its lag and without
   it, where its singlet lag coefficients D are not zero (5.3e-5): measured 1.4e-16 relative, within IDENTITY_TOL,
   where the singlet responses are 9.6e-5 apart with the lag and 1.3e-9 without it (the vertex box). At cycle 2 with
   the lag the Hartree piece of SG-Gamma/W's vertex, Sigma_H[G^(0)] - Sigma_H[G^(0)], vanishes identically.
4. spin_factors carries the system's spin density: C F^P C^T = sigma B^P_sys with C the start's orbitals and sigma
   +1 on the up block and -1 on the down block, and spin_response refuses a closed shell in spatial orbitals, a cycle
   outside the run, and an SG-Gamma/W run with screening='linearized'.
5. An open shell: the dimer with one electron at U = t = 1 from (HF), whose start's up and down blocks differ by the
   exchange splitting (0.5t), on OPEN_GRIDS. With one electron the down levels are all empty, so a source on the total
   density and one on the spin density move the up density alike, and the exact chi_s equals chi. Cycle 1 is TDHF,
   exact for one electron, and the I/L route, which solves with the whole kernel, holds the identity in both I/L
   schemes within OPEN_TOL (measured 3.4e-10). The Gamma/W route's vertex holds Hedin's kernel without its Hartree
   term and its W screens the total density alone, so its spin response would be the proper part alone (on H/6-31G
   from (HF) 48 % off the density response at cycle 1, measured before the refusal), and spin_response refuses it
   for SG-Gamma/W at cycles 1 and 2 and for cycle-based Gamma/W at cycle 1. Not asserted: SG-I/L's cycle 2 misses the
   identity by the vertex box's cut (3.8e-3, 8.2e-4 and 2.1e-4 at n_vertex = 16, 32 and 64).
6. The thermal reference: exact_thermal at beta = 60 is the zero-temperature response within THERMAL_TOL (its
   thermal weights are near exp(-60)), in both channels at half filling and on the asymmetric dimer, and at beta = 20
   it differs from it by the floor above (reported: 4.3e-8 at half filling and 2.9e-8 on the asymmetric dimer in
   chi / U). Against chi_T instead of the zero-temperature response the slopes of checks 1 and 2 move by 0.007 at
   most (d_chi at U = 0.05 is 1.5e-6 or more there): the floor matters at cycle 3 and at smaller U.

The cycle-based schemes (U^3 and U^2 for their poles: slopes 2.96 to 3.02 from (HF) and 1.84 to 1.97 from (H) in the
prototypes), the asymmetric dimer and U = 0.025 are in tests/test_hedin_cycles_dimer_excitations_full.py (slow, on
ADA).
Cycle 3 is not tested: SG-I/L's cycle 3 at these grids takes over two minutes on one thread.

Run: python tests/test_hedin_cycles_dimer_excitations.py (24 s and 0.4 GB on one thread), or under pytest.
"""
import os
import sys
import time
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import numpy as np

from test_hedin_cycles_matsubara import check
from src.SingleReference.HedinCycles.matsubara.backend import MatsubaraBackend
from src.SingleReference.HedinCycles.matsubara.excitations import response_excitations
from src.SingleReference.HedinCycles.matsubara.grids import Grids
from src.SingleReference.HedinCycles.matsubara.systems import hubbard_dimer
from src.SingleReference.HedinCycles.schemes import SCHEMES, run_cycles

#: the grids of every check (a vertex box of 32 by 32, see above)
GRIDS = Grids(beta=20.0, n_fermion=64, n_vertex=32, m_boson=128, m_vertex=32)
#: the two U of the slopes
US = (0.1, 0.05)
#: a slope may miss its order by this much (measured up to 0.20: SG-I/L's singlet d_chi from (HF), 2.80, the vertex
#: box's U^2 part)
SLOPE_TOL = 0.25
#: cycle 1's poles against the analytic roots (measured up to 3.9e-10, the fit's)
POLE_TOL = 1e-8
#: cycle 1's strengths against 2U / Omega, relative (measured 3.9e-9 to 4.2e-9)
STRENGTH_TOL = 1e-7
#: SG-I/L's start pole at cycle 2 against cycle 1's, from (HF) at U = 0.05 (measured 3.4e-8 and 4.2e-8, the fit's
#: move on 65 transfers)
KEPT_TOL = 1e-6
#: SG-I/L's second pole's strength over its start pole's, against -U/4 (singlet) and +U/4 (triplet), relative
#: (measured 0.006 and 0.030 at U = 0.05)
WEIGHT_TOL = 0.1
#: responses that must be equal, relative to the largest element: the schemes' cycle 1 (measured 4.7e-15) and
#: SG-Gamma/W's spin response against SG-I/L's at cycle 2 (1.4e-16)
IDENTITY_TOL = 1e-12
#: the grids of the open shell (check 5): the dimer with one electron from (HF) at U = t = 1 has the gap 0.5t, and
#: beta = 90 / t keeps the thermal occupation exp(-beta gap / 2) of its empty levels at 1.7e-10
OPEN_GRIDS = Grids(beta=90.0, n_fermion=128, n_vertex=16, m_boson=128, m_vertex=16)
#: the open shell's chi_s^(1) against its chi^(1), relative to the largest element (measured 3.4e-10: the residual of
#: the spin response's own solve, HEDIN_BSE_TOL = 1e-10, and the thermal occupation of the empty levels)
OPEN_TOL = 1e-8
#: exact_thermal at beta = 60 against the zero-temperature response, relative to the largest element (measured
#: 2.6e-16 to 2.8e-16 in the triplet and 2.8e-14 to 3.7e-14 in the singlet, whose static element subtracts
#: beta <A_P> <A_Q>, about 6, from a sum of the same size: rounding, as the thermal weights are near exp(-60))
THERMAL_TOL = 1e-12
#: exact_thermal's Fock states whose K = H - mu N differ by less than this (Ha) are one degenerate level
DEGENERATE = 1e-9
CHANNELS = ('singlet', 'triplet')
NAMES = {'sg_il': 'SG-I/L', 'sg_gw': 'SG-Gamma/W', 'cb_gw': 'cycle-based Gamma/W', 'cb_il': 'cycle-based I/L'}


def exact_dimer(U, eps=(0.0, 0.0)):
    """(omega, {'singlet': rho, 'triplet': s}): the excitation energies of the dimer's ground-state sector (two
    electrons, M_S = 0), ascending, and the transition densities of the density and the spin density in the on-site
    factors, (n_states - 1, 2), by a full CI (pyscf)."""
    from pyscf import fci
    h = np.array([[eps[0], -1.0], [-1.0, eps[1]]])
    B = np.zeros((2, 2, 2))
    B[0, 0, 0] = B[1, 1, 1] = np.sqrt(U)
    eri = np.einsum('Ppq,Prs->pqrs', B, B)
    ne = (1, 1)
    h2e = fci.direct_spin1.absorb_h1e(h, eri, 2, ne, 0.5)
    H = np.array([fci.direct_spin1.contract_2e(h2e, v.reshape(2, 2), 2, ne).ravel() for v in np.eye(4)]).T
    E, V = np.linalg.eigh(0.5 * (H + H.T))
    rho, s = [], []
    for k in range(1, 4):
        dma, dmb = fci.direct_spin1.trans_rdm1s(V[:, k].reshape(2, 2), V[:, 0].reshape(2, 2), 2, ne)
        rho.append(np.einsum('Ppq,pq->P', B, dma + dmb))
        s.append(np.einsum('Ppq,pq->P', B, dma - dmb))
    return E[1:] - E[0], {'singlet': np.array(rho), 'triplet': np.array(s)}


def exact_response(omega, dens, z):
    """chi_PQ(z) of the excitations omega with transition densities dens (n, N_aux), at the points z."""
    z = np.asarray(z, dtype=complex)[:, None]
    f = 1.0 / (z - omega[None]) - 1.0 / (z + omega[None])
    return np.einsum('zk,kP,kQ->zPQ', f, dens, dens)


def exact_thermal(U, eps, beta, mu, omegas):
    """{'singlet': chi, 'triplet': chi}, each (len(omegas), 2, 2) complex: the dimer's exact connected responses in
    the factors at the bosonic frequencies omegas (Ha), grand canonical at the inverse temperature beta and the
    chemical potential mu. The Lehmann sum over the 16 Fock states (spin orbitals site 0 up, site 1 up, site 0 down,
    site 1 down, Jordan-Wigner signs) of H = sum_sigma sum_ij h_ij c+_i,sigma c_j,sigma + U sum_i n_i,up n_i,down,
    h = [[eps_0, -1], [-1, eps_1]] (systems.hubbard_dimer):
    chi_PQ(i Omega) = sum_{n, m} (p_n - p_m) / (i Omega - (K_m - K_n)) <n|A_P|m> <m|A_Q|n>, with K = H - mu N,
    p_n = exp(-beta K_n) / Z, -beta p_n in place of the fraction for the pairs within DEGENERATE at Omega = 0, and
    beta <A_P> <A_Q> added there (the connected part). A_P = sqrt(U) (n_P,up + n_P,down) for the density (singlet)
    and sqrt(U) (n_P,up - n_P,down) for the spin density (triplet)."""
    c = []
    for k in range(4):
        op = np.zeros((16, 16))
        for state in range(16):
            if state >> k & 1:
                op[state ^ (1 << k), state] = (-1) ** bin(state & ((1 << k) - 1)).count('1')
        c.append(op)
    n = [x.T @ x for x in c]
    h = np.array([[eps[0], -1.0], [-1.0, eps[1]]])
    H = U * (n[0] @ n[2] + n[1] @ n[3])
    for spin in (0, 2):
        for i in range(2):
            for j in range(2):
                H = H + h[i, j] * c[spin + i].T @ c[spin + j]
    E, V = np.linalg.eigh(H - mu * sum(n))
    p = np.exp(-beta * (E - E.min()))
    p /= p.sum()
    dE = E[None, :] - E[:, None]
    dp = p[:, None] - p[None, :]
    deg = np.abs(dE) < DEGENERATE
    out = {}
    for channel, sign in (('singlet', 1.0), ('triplet', -1.0)):
        A = np.array([V.T @ (np.sqrt(U) * (n[P] + sign * n[P + 2])) @ V for P in (0, 1)])
        mean = np.einsum('n,Pnn->P', p, A)
        chi = np.zeros((len(omegas), 2, 2), dtype=complex)
        for k, W in enumerate(omegas):
            if W == 0:
                f = np.where(deg, -beta * p[:, None] * np.ones_like(dE), dp / np.where(deg, 1.0, -dE))
            else:
                f = np.where(deg, 0.0, dp / (1j * W - dE))
            chi[k] = np.einsum('nm,Pnm,Qmn->PQ', f, A, A)
            if W == 0:
                chi[k] += beta * np.outer(mean, mean)
        out[channel] = chi
    return out


def thermal_reference(U, eps, alg):
    """{channel: chi_T} at the transfers |m| <= 3 of GRIDS, at its beta and the chemical potential of alg's start."""
    return exact_thermal(U, eps, GRIDS.beta, alg.start.mu, GRIDS.omega(np.arange(-3, 4)))


def responses(start, U, schemes, cycles=2, eps=(0.0, 0.0), **options):
    """{(scheme, n, channel): (chi at the transfers |m| <= m_vertex, its Excitations)} on the dimer, with the runs
    {scheme: CycleHistory} and the backend."""
    alg = MatsubaraBackend(hubbard_dimer(1.0, U, eps=eps), start, GRIDS)
    ms = np.arange(-GRIDS.m_vertex, GRIDS.m_vertex + 1)
    out, runs = {}, {}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for scheme in schemes:
            hist = runs[scheme] = run_cycles(alg, scheme, start, cycles, **options)
            for n in range(1, cycles + 1):
                for channel, read in (('singlet', alg.density_response), ('triplet', alg.spin_response)):
                    chi = read(hist, n).data[GRIDS.boson_index(ms)]
                    out[scheme, n, channel] = (chi, response_excitations(GRIDS.omega(ms), chi, n))
    return out, runs, alg


def cluster(ex):
    """The excitations with 1 < Re p < 3 (around the start's pair energy 2t): poles (complex) and strengths."""
    sel = (ex.energies > 1.0) & (ex.energies < 3.0)
    return ex.energies[sel] + 1j * ex.damping[sel], ex.strengths[sel]


def errors(rows, U, exact, thermal):
    """{key: (strongest pole's error, centroid's error, d_chi)} for one U: the poles against the excitations of
    exact (exact_dimer's), d_chi against thermal ({channel: chi_T at |m| <= 3}, thermal_reference's)."""
    omega, dens = exact
    out = {}
    for key, (chi, ex) in rows.items():
        d = dens[key[2]]
        w = (d ** 2).sum(axis=1)
        k0 = int(np.argmax(w))
        M = GRIDS.m_vertex
        d_chi = np.abs(chi[M - 3:M + 4] - thermal[key[2]]).max() / U
        p, s = cluster(ex)
        strongest = p[int(np.argmax(np.abs(s)))].real if len(p) else np.nan
        centroid = ((s * p).sum() / s.sum()).real if len(p) else np.nan
        out[key] = (abs(strongest - omega[k0]), abs(centroid - omega[k0]), d_chi)
    return out


def slope(a, b):
    return float(np.log2(a / b))


def check_cycle_one(data):
    ok = True
    for start in ('HF', 'H'):
        U = US[0]
        rows = data[start, U][0]
        roots = ({'singlet': np.sqrt(4 + 2 * U), 'triplet': np.sqrt(4 - 2 * U)} if start == 'HF' else
                 {'singlet': np.sqrt(4 + 4 * U), 'triplet': 2.0})
        for channel in CHANNELS:
            worst_pole = worst_strength = worst_same = 0.0
            first = rows['sg_il', 1, channel][0]
            for scheme in SCHEMES:
                chi, ex = rows[scheme, 1, channel]
                p, s = cluster(ex)
                k = int(np.argmax(np.abs(s)))
                worst_pole = max(worst_pole, abs(p[k] - roots[channel]))
                worst_strength = max(worst_strength, abs(s[k] / (2 * U / roots[channel]) - 1))
                worst_same = max(worst_same, np.abs(chi - first).max() / np.abs(first).max())
            ok &= check(worst_pole < POLE_TOL and worst_strength < STRENGTH_TOL and worst_same < IDENTITY_TOL,
                        f'({start}) cycle 1, {channel}: every scheme\'s pole is the start\'s, {roots[channel]:.8f}, '
                        f'with the strength 2U / Omega, and the schemes\' responses are equal',
                        f'pole {worst_pole:.1e}, strength {worst_strength:.1e} relative, schemes {worst_same:.1e} '
                        f'relative')
        e1, e2 = data[start, US[0]][1], data[start, US[1]][1]
        power = 2 if start == 'HF' else 1
        for channel in CHANNELS:
            key = ('sg_il', 1, channel)
            sl = [slope(e1[key][i], e2[key][i]) for i in (0, 2)]
            ok &= check(all(abs(x - power) < SLOPE_TOL for x in sl),
                        f'({start}) cycle 1, {channel}: the pole\'s and chi\'s errors scale as U^{power}',
                        f'pole {e1[key][0]:.2e} at U = 0.1, slope {sl[0]:.2f}, d_chi {e1[key][2]:.2e}, '
                        f'slope {sl[1]:.2f}')
    return ok


def check_cycle_two(data):
    ok = True
    for start in ('HF', 'H'):
        e1, e2 = data[start, US[0]][1], data[start, US[1]][1]
        for scheme in ('sg_il', 'sg_gw'):
            for channel in CHANNELS:
                key = (scheme, 2, channel)
                sl = [slope(e1[key][i], e2[key][i]) for i in range(3)]
                up, kept = (3, 2) if start == 'HF' else (2, 1)
                ok &= check(abs(sl[1] - up) < SLOPE_TOL and abs(sl[2] - up) < SLOPE_TOL,
                            f'({start}) {NAMES[scheme]} cycle 2, {channel}: the centroid\'s and chi\'s errors scale as '
                            f'U^{up}', f'centroid {e1[key][1]:.2e} at U = 0.1, slope {sl[1]:.2f}, d_chi '
                            f'{e1[key][2]:.2e}, slope {sl[2]:.2f}')
                what = (f'({start}) {NAMES[scheme]} cycle 2, {channel}: the strongest pole keeps the start\'s order, '
                        f'U^{kept}')
                detail = f'{e1[key][0]:.2e} at U = 0.1, slope {sl[0]:.2f}'
                if scheme == 'sg_gw' and start == 'H':
                    print(f'  [report] (H) SG-Gamma/W cycle 2, {channel}: the strongest pole\'s error {detail}')
                    continue
                ok &= check(abs(sl[0] - kept) < SLOPE_TOL, what, detail)
        U = US[1]
        rows = data[start, U][0]
        for channel in CHANNELS:
            p1, _ = cluster(rows['sg_il', 1, channel][1])
            p2, s2 = cluster(rows['sg_il', 2, channel][1])
            start_pole = p1[0]
            k = int(np.argmin(np.abs(p2 - start_pole)))
            kept = abs(p2[k] - start_pole)
            line = (f'{len(p2)} poles {np.round(p2.real, 6)} with strengths / U {np.round(s2.real / U, 4)}, '
                    f'flags {sorted({f["flag"] for f in rows["sg_il", 2, channel][1].flags})}')
            if start == 'H':
                gw = rows['sg_gw', 2, channel][1]
                pg, sg = cluster(gw)
                print(f'  [report] (H) cycle 2, {channel}, U = {U}: SG-I/L {line}, SG-Gamma/W poles '
                      f'{np.round(pg, 6)} with strengths / U {np.round(sg.real / U, 4)}, flags '
                      f'{sorted({f["flag"] for f in gw.flags})}')
                continue
            others = [i for i in range(len(p2)) if i != k]
            other = others[int(np.argmax(np.abs(s2[others])))] if others else None
            ratio = (s2[other] / s2[k]).real if others else np.nan
            expected = -U / 4 if channel == 'singlet' else U / 4
            ok &= check(kept < KEPT_TOL and abs(ratio / expected - 1) < WEIGHT_TOL,
                        f'(HF) SG-I/L cycle 2, {channel}, U = {U}: the start\'s pole kept, and one more pole holding '
                        f'{"-" if channel == "singlet" else "+"}U/4 of its strength',
                        f'kept to {kept:.1e}, ratio {ratio:+.5f} against {expected:+.5f}, {line}')
    return ok


def check_spin_identity():
    ok = True
    rows, runs, _ = responses('HF', US[0], ('sg_il', 'sg_gw'), eps=(0.0, 0.4))
    nolag, nolag_runs, _ = responses('HF', US[0], ('sg_gw',), eps=(0.0, 0.4), lag=False)
    D = np.abs(nolag_runs['sg_gw'].vertices[2].recipe[2].coeff).max()
    il = rows['sg_il', 2, 'triplet'][0]
    top = np.abs(il).max()
    for what, other, singlet in (('with its lag', rows['sg_gw', 2, 'triplet'][0], rows['sg_gw', 2, 'singlet'][0]),
                                 ('without its lag', nolag['sg_gw', 2, 'triplet'][0], nolag['sg_gw', 2, 'singlet'][0])):
        diff = np.abs(other - il).max() / top
        apart = np.abs(singlet - rows['sg_il', 2, 'singlet'][0]).max() / np.abs(rows['sg_il', 2, 'singlet'][0]).max()
        extra = f', where its singlet lag coefficients D reach {D:.1e}' if what == 'without its lag' else ''
        ok &= check(diff < IDENTITY_TOL and (D > 1e-6 or what == 'with its lag'),
                    f'(HF) asymmetric dimer, cycle 2: SG-Gamma/W\'s spin response {what} is SG-I/L\'s',
                    f'{diff:.1e} relative{extra}, the singlet responses {apart:.1e} apart')
    return ok


def check_spin_factors_and_refusals():
    ok = True
    alg = MatsubaraBackend(hubbard_dimer(1.0, 0.3, eps=(0.0, 0.4)), 'HF', GRIDS)
    F = alg.spin_factors()
    C = alg.start.C
    sigma = np.r_[np.ones(2), -np.ones(2)]
    back = np.einsum('ip,Ppq,jq->Pij', C, F, C.conj())
    err = np.abs(back - sigma[:, None] * alg.system.B).max()
    ok &= check(err < 1e-14, 'spin_factors in the system\'s orbitals: C F^P C^T = sigma B^P', f'{err:.1e}')
    refused = []
    spatial = MatsubaraBackend(hubbard_dimer(1.0, 0.3, spin_adapted=True), 'HF', GRIDS)
    small = Grids(beta=20.0, n_fermion=16, n_vertex=4, m_boson=16, m_vertex=4)
    alg = MatsubaraBackend(hubbard_dimer(1.0, 0.3), 'HF', small)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        hist = run_cycles(alg, 'sg_il', 'HF', 2)
        linearized = run_cycles(alg, 'sg_gw', 'HF', 2, screening='linearized')
        cases = {'a closed shell in spatial orbitals': (spatial, run_cycles(spatial, 'sg_il', 'HF', 1), 1),
                 'cycle 0': (alg, hist, 0), 'cycle 3 of a run of two': (alg, hist, 3),
                 'a bool cycle': (alg, hist, True),
                 "SG-Gamma/W's screening='linearized'": (alg, linearized, 2)}
    for what, (backend, h, n) in cases.items():
        try:
            backend.spin_response(h, n)
            refused.append(False)
            print(f'      not refused: {what}')
        except ValueError:
            refused.append(True)
    ok &= check(all(refused), 'spin_response refuses ' + ', '.join(cases), f'{sum(refused)} of {len(cases)}')
    return ok


def check_open_shell():
    ok = True
    alg = MatsubaraBackend(hubbard_dimer(1.0, 1.0, nelec=1), 'HF', OPEN_GRIDS)
    F = alg.start.F
    apart = max(np.abs(F[:2, :2] - F[2:, 2:]).max(), np.abs(F[:2, 2:]).max())
    ms = OPEN_GRIDS.boson_index(np.arange(-OPEN_GRIDS.m_vertex, OPEN_GRIDS.m_vertex + 1))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        runs = {scheme: run_cycles(alg, scheme, 'HF', 2 if scheme == 'sg_gw' else 1) for scheme in SCHEMES}
    for scheme in ('sg_il', 'cb_il'):
        chi = alg.density_response(runs[scheme], 1).data[ms]
        diff = np.abs(alg.spin_response(runs[scheme], 1).data[ms] - chi).max() / np.abs(chi).max()
        ok &= check(diff < OPEN_TOL, f'one electron from (HF), {NAMES[scheme]}: chi_s^(1) = chi^(1)',
                    f'{diff:.1e} relative')
    refused = []
    for scheme, n in (('sg_gw', 1), ('sg_gw', 2), ('cb_gw', 1)):
        try:
            alg.spin_response(runs[scheme], n)
            refused.append(False)
            print(f'      not refused: {NAMES[scheme]} at cycle {n}')
        except ValueError:
            refused.append(True)
    ok &= check(all(refused), 'spin_response refuses the Gamma/W route from a spin-polarized start (SG-Gamma/W at '
                'cycles 1 and 2, cycle-based Gamma/W at cycle 1)',
                f'{sum(refused)} of {len(refused)}, the start\'s spin blocks {apart:.2f} Ha apart')
    return ok


def check_thermal_reference():
    ok = True
    omegas = GRIDS.omega(np.arange(-3, 4))
    for where, eps in (('half filling', (0.0, 0.0)), ('the asymmetric dimer', (0.0, 0.4))):
        U = US[0]
        omega, dens = exact_dimer(U, eps)
        mu = MatsubaraBackend(hubbard_dimer(1.0, U, eps=eps), 'HF', GRIDS).start.mu
        for channel in CHANNELS:
            d = dens[channel]
            w = (d ** 2).sum(axis=1)
            cold = exact_response(omega[w > 1e-14], d[w > 1e-14], 1j * omegas)
            hot = exact_thermal(U, eps, 60.0, mu, omegas)[channel]
            warm = exact_thermal(U, eps, GRIDS.beta, mu, omegas)[channel]
            diff = np.abs(hot - cold).max() / np.abs(cold).max()
            ok &= check(diff < THERMAL_TOL, f'{where}, U = {U}, {channel}: chi_T at beta = 60 is the '
                        'zero-temperature response', f'{diff:.1e} relative, at beta = {GRIDS.beta:g} '
                        f'(chi_T - chi_0K) / U reaches {np.abs(warm - cold).max() / U:.1e}')
    return ok


def run():
    t0 = time.time()
    data = {}
    for start in ('HF', 'H'):
        for U in US:
            rows, _, alg = responses(start, U, SCHEMES, cycles=1)
            rows.update(responses(start, U, ('sg_il', 'sg_gw'))[0])
            data[start, U] = (rows, errors(rows, U, exact_dimer(U), thermal_reference(U, (0.0, 0.0), alg)))
    print(f'-- 1. cycle 1: the start\'s responses   [{time.time() - t0:.0f} s]')
    ok = check_cycle_one(data)
    print(f'\n-- 2. cycle 2 of the SG schemes: one order up   [{time.time() - t0:.0f} s]')
    ok &= check_cycle_two(data)
    print(f'\n-- 3. the spin channel of the SG schemes   [{time.time() - t0:.0f} s]')
    ok &= check_spin_identity()
    print(f'\n-- 4. spin_factors and the refusals   [{time.time() - t0:.0f} s]')
    ok &= check_spin_factors_and_refusals()
    print(f'\n-- 5. an open shell   [{time.time() - t0:.0f} s]')
    ok &= check_open_shell()
    print(f'\n-- 6. the thermal reference   [{time.time() - t0:.0f} s]')
    ok &= check_thermal_reference()
    print(f'\n{time.time() - t0:.0f} s')
    print('ALL PASSED' if ok else 'FAILURES DETECTED')
    return ok


def test_hedin_cycles_dimer_excitations():
    assert run()


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
