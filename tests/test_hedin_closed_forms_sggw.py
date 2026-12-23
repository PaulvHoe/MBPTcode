"""Closed forms of the Hedin cycles, milestone 2b: SG-Gamma/W's cycle 2 from (HF) at T = 0 (W^(2) and Sigma^(2)) as pole
sums, against code paths of its own (Tier 1) and the Matsubara backend (Tier 2).

`closed_forms.sg_gw_cycle2.SGGWCycle2` builds on milestone 2's SG-I/L cycle (`SGILCycle2`). Symbols as in its
docstring: dchi the change of SG-I/L's density response from cycle 1's, M_D = (1 - dchi)^-1 the re-screening, M^(1)
and M^(2) = M^(1) M_D cycle 1's and SG-Gamma/W's screening in the Coulomb factors F^I, Bmat the boson matrix with the
eigenvalues Omega2_x (the poles of W^(2)) and M_D's residue factors p_x and q_x, zeta_nu the poles of milestone 2's
vertex H with the residues H_nu, Omega_S the TDHF energies, lambda the coupling, and for the backend box its
n_vertex = m_vertex, n and m its fermion and boson indices and beta its inverse temperature. The check numbers of the
design note's section 10.8 are given in brackets.

Tier 1 (H4/STO-3G, spacing 1.4 Bohr, and LiH/STO-3G, bond 1.6 Bohr, with exact factors)
1. [3] dchi from its factors against milestone 2's `chi_at`, M_D by Bmat's eigenpairs against the inverse of
   1 - dchi, and det(1 - dchi(w)) = det(w - Bmat) / det(w - d) at four complex points (route B is not built). On H4
   each real Omega2_x farther than 1e-3 Ha from dchi's poles makes 1 - dchi by `chi_at` singular, with the null
   vector p_x.
2. M^(2) has no pole at +-Omega_S: b^T M_D(+-Omega_S) = 0 for the TDHF projections b = <S|F> and <S~|F>, and
   M^(2) - 1 by its poles Omega2_x against M^(1) M_D - 1.
3. [4] The family (iii): the span test (H_nu[F^I] within the span of dchi's right factors at zeta_nu), and on H4 the
   product sum_I H_nu[F^I] M_D(zeta_nu)_IJ over max |M_D(zeta_nu)|, both relative to the largest H_nu. LiH's product
   is 7.4e-9 and is not asserted: two near-dark directions of its merged pi pair sums at 4.3868 Ha (singular values
   2.3e-8 of the largest) put eigenvalues 1.3e-8 Ha from that pole, where M_D's pole form loses digits. The span test
   has no such distance.
4. Sigma^(2)_c's pole list against its body form, and on H4 against the closure's integral over the imaginary
   transferred frequency with M_D as the inverse of 1 - dchi by `chi_at` (no boson matrix, and the family (iii)
   left in the integrand).
5. The one-orbital path against the full pole list's pp elements. Its HOMO and LUMO roots solve
   w = e_p + (Sigma^(2) - Sigma^(0))_pp(w) on the full list, and Z equals a four-point difference there (qp_root
   refuses a list with complex poles, which SG-Gamma/W's has).
6. [5] The coupling circle on H4 (radius 0.3, 32 points, as milestone 2's): the lambda^2 and lambda^3 coefficients of
   Sigma_GW - Sigma_IL at two points below 1e-11 of Sigma^(2)_c's lambda^2 coefficient (milestone 2's bar for its
   coupling circle), and its lambda^4 coefficient above 1e-4 of it (the first order of its own). At small coupling the
   Omega2_x lie about lambda^2 from the vertex's poles, where their residues lose about 1e-16 / |Omega2_x - zeta_nu| of
   their digits: radius 0.1 with 16 points gives 4.3e-11, radius 0.3 with 32 points 2.7e-12.

7. [7] Route C (`SGGWContour`, contour deformation on a fixed imaginary grid) against route A on H4 and LiH: the HOMO
   and LUMO elements of Sigma^(2)_c at real points (the route-A roots, 0.05 Ha below and above them, -1 Ha, which
   crosses poles of G^(1), and 1e-4 Ha below and above the HOMO pole of G^(1), where the subtraction of that pole
   carries the integral), and the roots and Z of every occupied level and the LUMO by route C's Newton search from
   SG-I/L's root, in 2 evaluations of Sigma^(2)_pp for the HOMO and the LUMO and at most 4 for LiH's Li 1s, a level
   close to satellites (Z = 0.11). The design's bar for the panel labels is 1e-8 Ha in the roots. Measured: 2.8e-12
   relative at the points, 6.3e-13 Ha in the roots, 1.2e-11 in Z. Route C without re-screening (rescreening='none',
   M_D = 1), from 0.01 Ha off, against milestone 2's exact SG-I/L roots and Z, which keep every pole of the vertex
   (measured 7e-15 Ha and 4e-11).
8. The linearized re-screening L (rescreening='linear', M_D replaced by 1 + dchi) on H4 by route C against the same
   deformation by adaptive quadrature (scipy's quad_vec, the dense vertex, a second code path), at SG-Gamma/W's HOMO
   root and 1e-4 Ha below the HOMO pole of G^(1). L has no pole list.
9. L's order on H4 by route C at the real point mu: Sigma_GW - Sigma_L falls as lambda^7 between lambda = 0.4, 0.2
   and 0.1 (measured slopes 7.17 and 7.09), against lambda^4 for Sigma_GW - Sigma_IL (4.06 and 4.03).

Tier 2 (the backend's SG-Gamma/W at cycle 2 from (HF), one run per system and box)
10. [1] The per-end vertex: the backend's vertex of the end F^R contracted with M^(1) is milestone 2's vertex of F^R,
    at six points (n, m) inside the box, the difference falling as box^-3, and beyond the box its static part
    (dimer: two sites, hopping 1, on-site repulsion 1, beta 25, boxes 24 and 36. H2/STO-3G, bond 1.4 Bohr, beta 50,
    boxes 36 and 48).
11. [2, 6] From the same runs, M^(2) at m = 0 and 1 and Sigma^(2) - Sigma^(0) at n = 0 fall with the box. Beyond
    the box the backend's vertex keeps only its static part, so only points inside it compare. On the dimer the signed
    differences at boxes 16 to 81 fall toward zero (M^(2) at local rates 2.2 to 2.8, Sigma to 4e-6 at box 81 after a
    change of sign), and milestone 2's SG-I/L against the backend shows the same sizes (2b's notes of 2026-12-09).
12. The factor order on H4 (beta 70, box 16): the antisymmetric part of the backend's M^(2) against that of M^(1) M_D
    (0.29 of the largest) and of the wrong order M_D M^(1) (3.0).

Tier 1 on a panel label (Ne/6-31G, the 1s frozen, factor cut 1e-4, as the IP panel builds it)
13. dchi has no residue at +-2 Omega of one threefold multiplet of the TDHF energies (2 x 1.84643 Ha, six pairs of
    bosons within it), where the vertex has, so the re-screening leaves those poles of the vertex in Sigma, route A
    (which assumes that the family (iii) cancels) refuses by the span test, and route C without re-screening equals
    SG-I/L's exact HOMO root and Z from 0.01 Ha off (route C makes no assumption on the family (iii)).

Tier 1 on a complex pole of G^(1) (H2O/STO-3G, all electrons, as milestone 2's test builds it)
14. Route C at the complex pair E_c of G^(1) (Im E_c = 0.0173 Ha), without re-screening and with near 0.005 Ha (below
    a third of Im E_c), against SG-I/L's exact Sigma^(2)_c (its body form) for the O 1s orbital at Re E_c and 0.01 and
    0.04 Ha above it, where route C subtracts E_c by its real part and the window CLOSED_FORMS_CD_NEAR_RATIO Im E_c
    (review of 2026-12-09, finding A1). Measured 1.1e-12 relative. Without that window the point 0.01 Ha above is off
    by 2.2e-5, and with the complex distance |z - E_c| < near (the rule until the review) the point at Re E_c by 0.13.

The root search on its own (sg_gw_cycle2.newton_root, no molecule)
15. On 200 random pole sums with a root 0.05 Ha or more from every pole, from up to 0.01 Ha off: the root against
    brentq's and Z against the pole sum's derivative to the search's own tolerance of 1e-8, in at most 4 evaluations.
    On a polynomial g of third order, with the tolerance raised so that the search ends at its second point: the root
    of the parabola through that point's value and both points' slopes, and Z = 1 / g' there, which the cubic through
    both values and slopes gives exactly for such a g. A guess that is the root takes one evaluation. A guess that is
    not finite, a g without a slope and a g without a root give NaN after 0, 1 and CLOSED_FORMS_CD_NEWTON_MAX_ITER
    evaluations. From 2.0e-4 Ha beside a pole of weight 1e-6 the search finds the level's root 0.01 Ha away, and from
    2e-8 Ha beside one of 1e-8 it gives NaN. The search of 2026-12-22 ended at both places, where w and the pole sum
    differ by 0.6 and 0.3 Ha. On Ne's 2s level in model form (a pole of weight -5.5e-4 at 0 on a straight line, the
    line's own root 0.023 above it), which has no real root, no step is longer than CLOSED_FORMS_CD_NEWTON_REACH and
    the search ends without a root. Without that bound its longest step is 27 Ha.

The root rule of the pole list (route A, no molecule)
16. SGGWCycle2.quasiparticles keeps the root nearest the level with Z from 0.5 to CLOSED_FORMS_Z_MAX (since 2026-12-23,
    as SG-I/L's cycle 2), on a constructed pp element whose root beside the level has Z above one, where the largest Z
    in (0, 1], kept with z_max = 1, is a satellite's.
"""
import os
import sys
import time
import warnings
from types import SimpleNamespace

import numpy as np
from pyscf import ao2mo, gto, scf
from scipy.integrate import quad_vec
from scipy.optimize import brentq

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_hedin_cycles_matsubara import check
from src.Base.numerics.numerics import Numerics
from src.SingleReference.HedinCycles.closed_forms import SGILCycle2, Start, sg_gw_cycle2
from src.SingleReference.HedinCycles.closed_forms.compare import backend_delta_sigma, fermion_points
from src.SingleReference.HedinCycles.closed_forms.compare import relative as rel
from src.SingleReference.HedinCycles.closed_forms.sg_gw_cycle2 import SGGWContour, SGGWCycle2, newton_root
from src.SingleReference.HedinCycles.matsubara.backend import MatsubaraBackend
from src.SingleReference.HedinCycles.matsubara.systems import from_pyscf, hubbard_dimer
from src.SingleReference.HedinCycles.schemes import run_cycles

ROUNDING_TOL = 1e-12
INTEGRAL_TOL = 1e-10
#: the bar of a real Omega2_x's null vector of 1 - dchi (check_boson on H4/STO-3G), its residual relative to the
#: largest elements of 1 - dchi and of the vector. It follows the integral factors' basis: 9.1e-12 on the workstation,
#: 1.1e-11 and 1.6e-11 there with the factors rotated or one occupied orbital's sign flipped, and 1.2e-11 and 2.1e-11
#: in ADA's runs on one thread and on two (job 1000496, and 2.1e-11 in job 1000447).
NULL_TOL = 1e-9
RATE = (2.8, 3.2)
POINTS = (0.3 + 0.2j, -0.5 + 0.1j, 1.1j, 2.0 + 0.05j)
H2 = ('H 0 0 0; H 0 0 1.4', 'sto-3g')
H4 = ('H 0 0 0; H 0 0 1.4; H 0 0 2.8; H 0 0 4.2', 'sto-3g')
LIH = ('Li 0 0 0; H 0 0 1.6', 'sto-3g')
NE = ('Ne 0 0 0', '6-31g')
H2O = ('O 0 0 0; H 0 1.4305 1.1093; H 0 -1.4305 1.1093', 'sto-3g')


def rhf(atom, basis):
    mf = scf.RHF(gto.M(atom=atom, basis=basis, unit='Bohr', verbose=0))
    mf.conv_tol, mf.conv_tol_grad = 1e-13, 1e-10
    return mf.run()


def start_from_mf(mf, name):
    """The (HF) Start in pyscf's orbitals, with factors from the eigenvectors of the exact integrals' (pq),(rs)
    matrix."""
    C, e = mf.mo_coeff, mf.mo_energy
    n = C.shape[1]
    eri = ao2mo.restore(1, ao2mo.full(mf.mol, C), n)
    w, V = np.linalg.eigh(eri.reshape(n * n, n * n))
    keep = w > 1e-14 * w.max()
    B = (V[:, keep] * np.sqrt(w[keep])).T.reshape(-1, n, n)
    nocc = mf.mol.nelectron // 2
    return Start('HF', e, (e[nocc - 1] + e[nocc]) / 2, nocc, B, B, 2, name)


def integral(f, tol=1e-11):
    """int dnu / 2pi f(nu) over the real line."""
    val, _ = quad_vec(lambda t: f(np.tan(t)) / np.cos(t) ** 2, -np.pi / 2, np.pi / 2, epsabs=tol, epsrel=tol,
                      limit=4000)
    return val / (2 * np.pi)


def rate(a, b, box_a, box_b):
    return np.log(a / b) / np.log(box_b / box_a)


# ---------------------------------------------------------------------------------------------------- Tier 1
def check_boson(gw, name):
    """1. The response change's factors, the boson matrix's determinant and M_D's pole form."""
    naux = len(gw.p)
    one = np.eye(naux)
    e_fac = max(rel(gw.dchi_factored(w), gw.dchi_at(w)) for w in POINTS)
    Bmat = gw.boson_matrix()
    e_det = e_md = 0.0
    for w in POINTS:
        s1, l1 = np.linalg.slogdet(one - gw.dchi_at(w))
        s2, l2 = np.linalg.slogdet(w * np.eye(gw.n_P) - Bmat)
        e_det = max(e_det, abs(np.exp(np.log(s1) + l1 - np.log(s2) - l2 + np.sum(np.log(w - gw.d))) - 1))
        e_md = max(e_md, rel(gw.M_delta(w), np.linalg.inv(one - gw.dchi_at(w))))
    text = f'{e_fac:.1e}, {e_det:.1e}, {e_md:.1e}'
    ok_null = True
    if name.startswith('H4'):
        null, count = 0.0, 0
        for x, w in enumerate(gw.Omega):
            if abs(w.imag) > 1e-8 or np.abs(gw.dchi_poles - w).min() < 1e-3:
                continue
            X = one - gw.dchi_at(w.real)
            null = max(null, np.abs(X @ gw.p[:, x]).max() / (np.abs(X).max() * np.abs(gw.p[:, x]).max()))
            count += 1
        ok_null = null < NULL_TOL
        text += f', null vectors of {count} real Omega2_x {null:.1e}'
    label = (f'{name}: dchi factored = that by chi_at, det(1 - dchi) = det(w - Bmat) / det(w - d), M_D by eigenpairs = '
             f'(1 - dchi)^-1')
    if name.startswith('H4'):
        label += ', each real Omega2_x a zero of 1 - dchi'
    return check(e_fac < 2e-11 and e_det < 1e-11 and e_md < ROUNDING_TOL and ok_null, label, text)


def check_no_tdhf_pole(gw, name):
    """2. b^T M_D(+-Omega_S) = 0, and M^(2) - 1 by its poles against M^(1) M_D - 1."""
    il = gw.il
    cp, cm = il.proj(il.F)
    zero = 0.0
    for S in range(il.nS):
        for sign, b in ((1, cp[:, S]), (-1, cm[:, S])):
            MD = gw.M_delta(sign * il.Om[S])
            zero = max(zero, np.abs(b @ MD).max() / (np.abs(b).max() * np.abs(MD).max()))
    sp = gw.screening_poles()
    form = max(rel(sp(w), gw.M2(w) - np.eye(len(gw.p))) for w in POINTS)
    return check(zero < 1e-10 and form < 1e-10,
                 f'{name}: b^T M_D(+-Omega_S) = 0, M^(2) - 1 = its {gw.n_P} poles Omega2_x ({gw.n_complex} complex)',
                 f'{zero:.1e}, {form:.1e}')


def check_family_iii(gw, name):
    """3. The span test, and on H4 the product."""
    f3 = gw.family_iii()
    ok = f3['span'] < ROUNDING_TOL and (f3['product'] < 1e-11 if name.startswith('H4') else True)
    return check(ok, f'{name}: the vertex\'s residues within the span of dchi\'s right factors'
                 + (', H_nu M_D(zeta_nu) = 0' if name.startswith('H4') else ' (the product reported only)'),
                 f'{f3["span"]:.1e}, product {f3["product"]:.1e} (nearest Omega2_x to a zeta_nu '
                 f'{gw.vertex_gap:.1e} Ha)')


def check_sigma(gw, name):
    """4. Sigma^(2)_c: pole list, body form and, on H4, the closure's integral."""
    il = gw.il
    n = il.n
    sc, counts = gw.sigma_c(return_counts=True)
    zs = il.mu + np.array([0.2j, -0.3 + 0.05j, 0.7 + 0.11j])
    err = rel(sc(zs), gw.sigma_c_at(zs))
    text = f'{err:.1e}'
    err2 = 0.0
    if name.startswith('H4'):
        z = il.mu + 0.03 + 0.17j
        one = np.eye(len(gw.p))

        def f(nu):
            MD = np.linalg.inv(one - gw.dchi_at(1j * nu))
            H = il.blocks_at(np.einsum('Spq,SR->Rpq', il.F, MD), 1j * nu)
            H.pp = H.pp - il.F
            G = np.linalg.inv((z + 1j * nu) * np.eye(il.N1) - il.H1)[:n]
            return -np.einsum('xpt,ta,xab,bq->pq', il.F, G, H.dense(), il.J(z), optimize=True)
        err2 = rel(sc(z), integral(f))
        text += f', {err2:.1e}'
    return check(err < ROUNDING_TOL and err2 < INTEGRAL_TOL,
                 f'{name}: Sigma^(2)_c pole list ({counts["(i)"]} poles (i), {counts["(ii)"]} (ii)) = body form'
                 + (', = the closure\'s integral with (1 - dchi)^-1' if name.startswith('H4') else ''), text)


def check_diagonal(gw, name):
    """5. The one-orbital path and its roots against the full pole list."""
    il = gw.il
    full = gw.sigma()
    zs = (il.mu + np.linspace(-3, 3, 13)[:, None] + 1j * np.array([0.05, 0.3, 1.0])[None, :]).ravel()
    ps = [il.nocc - 1, il.nocc]
    errs, resid, d_z, roots = [], [], [], []
    for p, (root, sig) in zip(ps, gw.quasiparticles(ps)):
        errs.append(rel(sig(zs)[:, 0, 0], full(zs)[:, p, p]))
        w = root.energy
        f = lambda x: full(np.array([x]))[0, p, p]                                     # noqa: E731
        resid.append(abs(w - il.e[p] - f(w)))
        h = 1e-3 * np.abs(full.poles.real - w).min()
        slope = (8 * (f(w + h) - f(w - h)) - (f(w + 2 * h) - f(w - 2 * h))).real / (12 * h)
        d_z.append(abs(root.weight - 1.0 / (1.0 - slope)))
        roots.append(f'{w:.6f} Ha (Z {root.weight:.3f})')
    return check(max(errs) < ROUNDING_TOL and max(resid) < 1e-10 and max(d_z) < 1e-9,
                 f'{name}: the one-orbital path = the full pole list\'s pp elements, its HOMO and LUMO roots solve the '
                 f'equation on the full list, Z = a four-point difference',
                 f'{max(errs):.1e}, {max(resid):.1e} Ha, {max(d_z):.1e}, roots ' + ', '.join(roots))


def check_coupling(start):
    """6. The lambda^2 and lambda^3 coefficients of Sigma_GW - Sigma_IL vanish, its lambda^4 coefficient does not."""
    radius, npts = 0.3, 32
    lams = radius * np.exp(2j * np.pi * np.arange(npts) / npts)
    zs = start.mu + np.array([0.4j, -0.5 + 0.3j])
    gw_vals, dw_vals = [], []
    for lam in lams:
        gw = SGGWCycle2(start, coupling=lam)
        s_gw = gw.sigma_c_at(zs)
        gw_vals.append(s_gw)
        dw_vals.append(s_gw - gw.il.sigma_c_at(zs))
    coef = lambda vals, k: (np.fft.fft(np.array(vals), axis=0) / npts)[k] / radius ** k   # noqa: E731
    ref = np.abs(coef(gw_vals, 2)).max()
    low = max(np.abs(coef(dw_vals, k)).max() for k in (2, 3)) / ref
    fourth = np.abs(coef(dw_vals, 4)).max() / ref
    return check(low < 1e-11 and fourth > 1e-4,
                 'H4/STO-3G: Sigma_GW - Sigma_IL has no lambda^2 or lambda^3 coefficient, a lambda^4 one',
                 f'{low:.1e}, lambda^4 {fourth:.1e} (of Sigma^(2)_c\'s lambda^2 coefficient)')


def check_route_c(gw, name):
    """7. Route C against route A: Sigma_c at real points, the roots and Z of the occupied levels and the LUMO."""
    il = gw.il
    cd = SGGWContour.from_cycle(il)
    full = gw.sigma_c()
    ho, lu = il.nocc - 1, il.nocc
    pole = np.sort(il.E.real[il.bright & (il.f > 0)])[-1]
    errs, d_root, d_z, counts = [], [], [], []
    for p, (ra, _) in enumerate(gw.quasiparticles(range(lu + 1))):
        near = [pole - 1e-4, pole + 1e-4] if p == ho else []
        for w in [ra.energy, ra.energy - 0.05, ra.energy + 0.05, -1.0] + near if p >= ho else []:
            ref = full(np.array([w]))[0, p, p]
            errs.append(abs(cd.sigma_c_at(p, w) - ref) / abs(ref))
        rc, count = cd.quasiparticle(p)
        d_root.append(abs(rc.energy - ra.energy))
        d_z.append(abs(rc.weight - ra.weight))
        counts.append(count)
    ok = check(max(errs) < 1e-10 and max(d_root) < 1e-10 and max(d_z) < 1e-8 and counts[ho:] == [2, 2]
               and max(counts) <= 4,
               f'{name}: route C ({len(cd.nu)} imaginary nodes) = route A at {len(errs)} real points and in the roots '
               f'and Z of the {ho + 1} occupied levels and the LUMO', f'{max(errs):.1e}, {max(d_root):.1e} Ha, '
               f'{max(d_z):.1e}, evaluations {counts}')
    none = cd.with_rescreening('none')
    d_root, d_z, counts = [], [], []
    for p in (ho, lu):
        exact = il.quasiparticle(p)[0]
        rc, count = none.quasiparticle(p, guess=exact.energy + 0.01)
        d_root.append(abs(rc.energy - exact.energy))
        d_z.append(abs(rc.weight - exact.weight))
        counts.append(count)                                # one evaluation would mean that the guess was not taken
    return ok & check(max(d_root) < 1e-10 and max(d_z) < 1e-8 and min(counts) > 1,
                      f'{name}: route C without re-screening = SG-I/L\'s exact HOMO and LUMO roots and Z',
                      f'{max(d_root):.1e} Ha, {max(d_z):.1e}, evaluations {counts}')


def adaptive_deformation(il, omega, M_of):
    """Route C's formula by adaptive quadrature with the dense vertex (a second code path): the closure's integral at
    z = omega with the vertex of the re-screened ends sum_S F^S M_of(w)_SR less the bare F^R in the PP block, plus the
    residue of each pole of G^(1) with its real part between omega and mu, with the vertex at E_m - omega."""
    n = il.n

    def Y(w):
        H = il.blocks_at(np.einsum('Spq,SR->Rpq', il.F, M_of(w)), w)
        H.pp = H.pp - il.F
        return H.dense()

    def f(nu):
        G = np.linalg.inv((omega + 1j * nu) * np.eye(il.N1) - il.H1)[:n]
        return -np.einsum('xpt,ta,xab,bq->pq', il.F, G, Y(1j * nu), il.J(omega), optimize=True)
    out = integral(f)
    for m in range(il.N1):
        x = il.E[m].real
        sign = -1.0 if omega < x < il.mu else (1.0 if il.mu < x < omega else 0.0)
        if sign:
            RL = np.outer(il.R[:n, m], il.L[:, m])
            out = out + sign * np.einsum('xpt,ta,xab,bq->pq', il.F, RL, Y(il.E[m] - omega), il.J(omega),
                                         optimize=True)
    return out


def check_linear(gw, name):
    """8. L by route C against the same deformation by adaptive quadrature."""
    il = gw.il
    one = np.eye(len(gw.p))
    cdL = SGGWContour.from_cycle(il).with_rescreening('linear')
    ho, lu = il.nocc - 1, il.nocc
    pole = np.sort(il.E.real[il.bright & (il.f > 0)])[-1]
    root = gw.quasiparticles([ho])[0][0].energy
    errs = []
    for w in (root, pole - 1e-4):
        ref = adaptive_deformation(il, w, lambda x: one + gw.dchi_at(x))
        errs += [abs(cdL.sigma_c_at(p, w) - ref[p, p]) / abs(ref[p, p]) for p in (ho, lu)]
    return check(max(errs) < 1e-9, f'{name}: L by route C = the adaptive deformation (HOMO and LUMO elements)',
                 f'{max(errs):.1e}')


def check_linear_order(start):
    """9. Sigma_GW - Sigma_L falls as lambda^7 and Sigma_GW - Sigma_IL as lambda^4 (H4, route C at mu)."""
    rows = []
    for lam in (0.4, 0.2, 0.1):
        il = SGILCycle2(start, coupling=lam)
        p, w = il.nocc - 1, il.mu
        gw = SGGWContour.from_cycle(il).sigma_c_at(p, w)
        lin = SGGWContour.from_cycle(il, rescreening='linear').sigma_c_at(p, w)
        rows.append((abs(gw - lin), abs(gw - il.sigma_c_at([w])[0][p, p])))
    slopes = [[np.log(a / b) / np.log(2) for a, b in zip(r1, r2)] for r1, r2 in zip(rows, rows[1:])]
    seven, four = [s[0] for s in slopes], [s[1] for s in slopes]
    return check(all(6.8 < x < 7.4 for x in seven) and all(3.8 < x < 4.3 for x in four),
                 'H4/STO-3G: Sigma_GW - Sigma_L falls as lambda^7, Sigma_GW - Sigma_IL as lambda^4 (route C at mu)',
                 f'slopes {seven[0]:.2f} and {seven[1]:.2f}, {four[0]:.2f} and {four[1]:.2f}')


# ---------------------------------------------------------------------------------------------------- Tier 2
def backend_run(system, beta, box):
    alg = MatsubaraBackend(system, 'HF', Numerics(hedin=dict(beta=beta, n_vertex=box, m_vertex=box)))
    return alg, run_cycles(alg, 'sg_gw', 'HF', 2)


VERTEX_POINTS = ((0, 0), (0, 1), (0, 12), (3, 0), (-4, 5), (7, 12))


def check_backend():
    """10. The per-end vertex, 11. M^(2) and Sigma^(2) falling with the box, on the dimer and H2."""
    ok = True
    h2 = from_pyscf(rhf(*H2), name='H2', spin_adapted=True)
    dimer = hubbard_dimer(t=1.0, U=1.0, spin_adapted=True)
    for name, system, beta, boxes in (('dimer', dimer, 25.0, (24, 36)), ('H2/STO-3G', h2, 50.0, (36, 48))):
        vert, static, screen, sigma = {}, {}, {}, {}
        for box in boxes:
            alg, hist = backend_run(system, beta, box)
            il = SGILCycle2.from_backend(alg)
            gw = SGGWCycle2.from_cycle(il)
            g, B, mu = alg.grids, alg.ctx.B, alg.ctx.mu
            one = np.eye(len(B))
            V = hist.vertices[2]
            for n, m in VERTEX_POINTS:
                w, z = 1j * g.omega(m), 1j * g.nu(n) + mu
                gam = V.static_at(m) + V.dyn_at(m)[:, n + g.n_vertex]
                lhs = np.einsum('QR,Qpq->Rpq', one + gw.chi1_at(w), gam) - B
                parts = il.vertex_at(B, z, w, ('a', 'b', 'c'))
                vert[(box, n, m)] = rel(lhs, (parts['a'] + parts['b'] + parts['c'])[:, 0])
            static[box] = max(rel(np.einsum('QR,Qpq->Rpq', one + gw.chi1_at(1j * g.omega(m)), V.static_at(m)) - B,
                                  il.vertex_at(B, mu, 1j * g.omega(m), ('a',))['a'][:, 0])
                              for m in (g.m_vertex + 1, g.m_boson))
            change = max(np.abs(gw.M2(1j * g.omega(m)) - one - gw.chi1_at(1j * g.omega(m))).max() for m in (0, 1))
            screen[box] = max(np.abs(hist.screened[2].at(m) - gw.M2(1j * g.omega(m))).max() for m in (0, 1)) / change
            closed = gw.sigma()(fermion_points(alg, [0]))
            sigma[box] = rel(backend_delta_sigma(hist, alg, 2, [0]), closed)
        a, b = boxes
        rates = [rate(vert[(a, n, m)], vert[(b, n, m)], a, b) for n, m in VERTEX_POINTS]
        ok &= check(all(RATE[0] < r < RATE[1] for r in rates) and max(static.values()) < 1e-10,
                    f'{name}: the backend\'s vertex times M^(1) = milestone 2\'s per end, falling as box^-3, and its '
                    f'static part beyond the box',
                    f'{max(vert[(a, n, m)] for n, m in VERTEX_POINTS):.1e} -> '
                    f'{max(vert[(b, n, m)] for n, m in VERTEX_POINTS):.1e}, rates {min(rates):.2f} to '
                    f'{max(rates):.2f}, static {max(static.values()):.1e}')
        rm, rs = rate(screen[a], screen[b], a, b), rate(sigma[a], sigma[b], a, b)
        ok &= check(2.4 < rm < 3.2 and rs > 2.6,
                    f'{name}: M^(2) at m = 0 and 1 and Sigma^(2) - Sigma^(0) at n = 0 fall with the box',
                    f'M^(2) {screen[a]:.1e} -> {screen[b]:.1e} of max|M^(2) - M^(1)| (rate {rm:.2f}), Sigma '
                    f'{sigma[a]:.1e} -> {sigma[b]:.1e} (rate {rs:.2f})')
    return ok


def check_order():
    """12. The backend's M^(2) tells M^(1) M_D from M_D M^(1) by its antisymmetric part (H4, beta 70, box 16)."""
    h4 = from_pyscf(rhf(*H4), name='H4', spin_adapted=True)
    alg, hist = backend_run(h4, 70.0, 16)
    gw = SGGWCycle2.from_backend(alg)
    g = alg.grids
    one = np.eye(len(alg.ctx.B))
    right = wrong = anti = 0.0
    for m in range(-g.m_vertex, g.m_vertex + 1):
        w = 1j * g.omega(m)
        M1, MD = one + gw.chi1_at(w), gw.M_delta(w)
        back = hist.screened[2].at(m)
        back_anti = back - back.T
        X, Y = M1 @ MD, MD @ M1
        anti = max(anti, np.abs(X - X.T).max())
        right = max(right, np.abs(back_anti - (X - X.T)).max())
        wrong = max(wrong, np.abs(back_anti - (Y - Y.T)).max())
    return check(right / anti < 0.5 and wrong / anti > 2.0,
                 'H4/STO-3G: the backend\'s M^(2) is M^(1) M_D, not M_D M^(1) (antisymmetric parts, box 16)',
                 f'{right / anti:.2f} against {wrong / anti:.2f} of the largest')


def check_blind_channel():
    """13. Ne/6-31G: route A refuses where the re-screening leaves poles of the vertex in Sigma, route C without
    re-screening equals SG-I/L's exact HOMO root and Z."""
    mf = scf.RHF(gto.M(atom=NE[0], basis=NE[1], verbose=0)).run(conv_tol=1e-12)
    start = Start.from_system(from_pyscf(mf, name='Ne', spin_adapted=True, ncore=1), 'HF',
                              Numerics(hedin=dict(beta=100.0, factor_cut=1e-4)))
    il = SGILCycle2(start)
    try:
        SGGWCycle2.from_cycle(il)
        refused = ''
    except ValueError as exc:
        refused = str(exc)
    ho = il.nocc - 1
    exact = il.quasiparticle(ho)[0]
    rc, count = SGGWContour.from_cycle(il, rescreening='none').quasiparticle(ho, guess=exact.energy + 0.01)
    d, dz = abs(rc.energy - exact.energy), abs(rc.weight - exact.weight)
    return check('family (iii)' in refused and d < 1e-10 and dz < 1e-8,
                 'Ne/6-31G: route A refuses by the span test, route C without re-screening = SG-I/L\'s exact HOMO root '
                 'and Z', f'{d:.1e} Ha, {dz:.1e}, {count} evaluations')


def check_complex_pole():
    """14. Route C at the complex pair E_c of G^(1) on H2O/STO-3G against SG-I/L's exact Sigma^(2)_c."""
    il = SGILCycle2(start_from_mf(rhf(*H2O), 'H2O/STO-3G'))
    m = np.flatnonzero(np.abs(il.E.imag) > 1e-8)
    c = m[np.argmax(il.E[m].imag)]
    none = SGGWContour.from_cycle(il, rescreening='none', near=0.005)
    errs, taken = [], []
    for delta in (0.0, 0.01, 0.04):
        z = il.E[c].real + delta
        ref = il.sigma_c_at(np.array([z]))[0, 0, 0]
        errs.append(abs(none.sigma_c_at(0, z) - ref) / abs(ref))
        taken.append(c in none.subtracted(z))
    return check(max(errs) < 1e-10 and all(taken),
                 f'H2O/STO-3G: route C at the complex pole E_c = {il.E[c]:.4f} Ha of G^(1) (near 0.005 Ha) = SG-I/L\'s '
                 f'exact Sigma_c at Re E_c and 0.01 and 0.04 Ha above, E_c subtracted at each', f'{max(errs):.1e}')


def check_newton_root():
    """15. newton_root on functions known in closed form."""
    rng = np.random.default_rng(15)
    d_root, d_z, counts = [], [], []
    for _ in range(200):
        a = rng.choice([-1, 1], 30) * rng.uniform(0.3, 3.0, 30)
        r = 0.003 * rng.uniform(-0.2, 1.0, 30)
        level = rng.uniform(-0.2, 0.2)
        exact = brentq(lambda w: w - level - np.sum(r / (w - a)), -0.25, 0.25, xtol=1e-15)
        w, Z, count = newton_root(lambda z: np.sum(r / (z - a)), level, exact + rng.uniform(-0.01, 0.01))
        d_root.append(abs(w - exact))
        d_z.append(abs(Z - 1 / (1 + np.sum(r / (exact - a) ** 2))))
        counts.append(count)
    ok = check(max(d_root) < ROUNDING_TOL and max(d_z) < 1e-8 and max(counts) <= 4,
               f'newton_root on {len(counts)} random pole sums = brentq\'s root and the pole sum\'s Z',
               f'{max(d_root):.1e}, {max(d_z):.1e}, {np.mean(counts):.2f} evaluations, at most {max(counts)}')
    g = np.poly1d([0.7, 0.4, 1.3, -0.02])
    slope, x0 = g.deriv(), 0.1
    x1 = x0 - g(x0) / slope(x0)
    ends = np.roots([(slope(x0) - slope(x1)) / (2 * (x0 - x1)), slope(x1), g(x1)])
    end = x1 + ends[np.abs(ends).argmin()]
    tol = sg_gw_cycle2.CLOSED_FORMS_CD_NEWTON_TOL
    try:
        sg_gw_cycle2.CLOSED_FORMS_CD_NEWTON_TOL = 0.05
        w, Z, count = newton_root(lambda z: z - 0.3 - g(z), 0.3, x0)
    finally:
        sg_gw_cycle2.CLOSED_FORMS_CD_NEWTON_TOL = tol
    ok &= check(abs(w - end) < ROUNDING_TOL and abs(Z - 1 / slope(end)) < ROUNDING_TOL and count == 2,
                'newton_root closes a cubic at its second point: the parabola\'s root and the cubic\'s Z there',
                f'{abs(w - end):.1e}, {abs(Z - 1 / slope(end)):.1e}, {count} evaluations')
    most = sg_gw_cycle2.CLOSED_FORMS_CD_NEWTON_MAX_ITER
    root = g.roots[np.isreal(g.roots)].real[0]
    at_root = newton_root(lambda z: z - g(z), 0.0, root)
    none = [newton_root(f, 0.0, x) for f, x in ((lambda z: z - g(z), np.nan), (lambda z: z + 1.0, 0.5),
                                                (lambda z: z - z ** 2 - 1.0, 0.53))]
    exact = 0.005 - np.sqrt(2.5e-5 + 1e-6)
    beside = [newton_root(lambda z: r / (z - 0.01), 0.0, x) for r, x in ((1e-6, 0.0102004259), (1e-8, 0.01000002))]
    ok &= check(abs(beside[0][0] - exact) < ROUNDING_TOL and abs(beside[0][1] - 1 / (1 + 1e-6 / (exact - 0.01) ** 2))
                < 1e-8 and np.isnan(beside[1][0]) and np.isnan(beside[1][1]),
                'newton_root beside a weak pole: the level\'s root, or NaN, and no energy that is no root',
                f'{abs(beside[0][0] - exact):.1e} after {beside[0][2]} evaluations, {beside[1][0]}')
    points = []
    w, Z, count = newton_root(lambda z: (points.append(z.real), 1.26 * 0.023 - 0.26 * z - 5.5e-4 / z)[1], 0.0, 0.0209)
    step = np.abs(np.diff(points)).max()
    ok &= check(np.isnan(w) and np.isnan(Z) and count == most
                and step < sg_gw_cycle2.CLOSED_FORMS_CD_NEWTON_REACH * (1 + 1e-12),
                'newton_root on a level inside a pole of negative weight: no root, and no step above the bound',
                f'longest step {step:.2g} Ha')
    return ok & check(abs(at_root[0] - root) < ROUNDING_TOL and abs(at_root[1] - 1 / slope(root)) < ROUNDING_TOL
                      and at_root[2] == 1 and [c for _, _, c in none] == [0, 1, most]
                      and all(np.isnan(w) and np.isnan(Z) for w, Z, _ in none),
                      'newton_root: one evaluation at a guess that is the root, NaN without a finite guess, a slope or '
                      'a root', f'evaluations {at_root[2]} and {[c for _, _, c in none]}')


def check_root_rule():
    """16. The root that quasiparticles keeps of w = -1e-3 / (w - 0.1) + 0.05 / (w - 2)."""
    poles, res = np.array([0.1, 2.0]), np.array([-1e-3, 0.05])
    sig = sg_gw_cycle2.PairedPoleSum(np.zeros((1, 1)), poles, res[:, None, None], (np.zeros(0),) * 3)
    of = SimpleNamespace(il=SimpleNamespace(e=np.zeros(1)), sigma_diagonals=lambda ps, hermitian: [sig] * len(ps))
    notes, got = [], []
    for options in (dict(out=notes), dict(z_max=1.0)):
        (root, _), = SGGWCycle2.quasiparticles(of, [0], **options)
        d = root.energy - poles
        got.append((abs(root.energy - (res / d).sum()), abs(root.weight - 1.0 / (1.0 + (res / d ** 2).sum())), root))
    near, house = got[0][2], got[1][2]
    return check(max(max(x[:2]) for x in got) < ROUNDING_TOL and abs(near.energy) < 0.1 and near.weight > 1.0
                 and abs(house.energy) > 1.0 and house.weight < 0.5 and notes[0]['quasiparticle'],
                 "the pole list's root: the one beside the level at Z above one, and with z_max = 1 the satellite",
                 f'{near.energy:.4f} Ha (Z {near.weight:.3f}) and {house.energy:.4f} Ha (Z {house.weight:.3f})')


def run():
    warnings.simplefilter('ignore')
    t0 = time.time()
    ok = True
    starts = {name: start_from_mf(rhf(*geo), name) for name, geo in (('H4/STO-3G', H4), ('LiH/STO-3G', LIH))}
    for name, start in starts.items():
        gw = SGGWCycle2(start)
        print(f'{name}: n_P {gw.n_P}, {gw.n_dchi} poles of dchi merged into {gw.n_merged}')
        for f in (check_boson, check_no_tdhf_pole, check_family_iii, check_sigma, check_diagonal, check_route_c):
            ok &= f(gw, name)
        if name.startswith('H4'):
            ok &= check_linear(gw, name)
    print('check_coupling')
    ok &= check_coupling(starts['H4/STO-3G'])
    ok &= check_linear_order(starts['H4/STO-3G'])
    print('check_blind_channel')
    ok &= check_blind_channel()
    print('check_complex_pole')
    ok &= check_complex_pole()
    for f in (check_newton_root, check_root_rule, check_backend, check_order):
        print(f.__name__)
        ok &= f()
    print(f'{time.time() - t0:.1f} s')
    print('ALL PASSED' if ok else 'FAILURES DETECTED')
    return ok


def test_hedin_closed_forms_sggw():
    assert run()


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
