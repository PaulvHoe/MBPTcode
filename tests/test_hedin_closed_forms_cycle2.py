"""Closed forms of the Hedin cycles, milestone 2: SG-I/L's cycle 2 from (HF) at T = 0 (Sigma^(2) and chi^(2)) as pole
sums, against code paths of its own (TEST_PLAN's Tier 1), the Matsubara backend (Tier 2) and the exact self-energy
(Tier 3).

`closed_forms.SGILCycle2` builds cycle 1 in its upfolded form (one satellite per orbital and TDHF excitation), the
vertex of cycle 2 as the upfolded perturbation H(w) by blocks, H's pole form, and from them Sigma^(2) - Sigma^(0) (the
HF change on G^(1)'s density plus the closure term Sigma^(2)_c, poles of the families F1 and F3) and chi^(2) (bubble
poles and the poles of H). Symbols as in its docstring: L^(1) cycle 1's two-particle (TDHF) propagator, an end a
one-body matrix that closes it, R^(1) = R_a + R_b + R_c the vertex of cycle 2 (the static HF rung, the change of the
line inside Sigma^(1)_c, the change of L^(1) inside it), X^(1) the backend's
along_map(Sigma^(1), L^(1)), lambda the coupling of H(lambda) = f + lambda (H - f), box the backend's
n_vertex = m_vertex, nu_n and Omega_m its fermion and boson points. The checks:

Tier 1 (no reference needed)
1. The density response: its TDHF pole form against the linear response equations.
2. Cycle 1: the upfolded Sigma^(1) against milestone 1's Cycle1 (pair-space poles).
3. The folded vertex: R_b + R_c = Jout(z + w)^T H_bc(w) J(z) against the frequency integral of the two diagrams they
   come from, built from the linear and second-order response equations (no pole form, no folding):
   R_b = -int dnu/2pi sum_rs G0_r(z + i nu + w) Gamma[M](w)_rs G0_s(z + i nu) [K drho[(ur|..)](i nu)]_sq and
   R_c = -int dnu/2pi sum_r G0_r(z + w + i nu) [K rho2[(ur|..), i nu, M, w]]_rq, for the Coulomb ends M = (pt|..).
   The second-order density matrix comes from the module's rho2_eom, which shares its occupied and virtual blocks
   (rho2_d), J_n and K with the code under test: an error there is caught by checks 10 to 12, not by this one.
4. H's pole form against H at complex points, and the blocks' structured products against the dense matrix.
5. Sigma^(2)_c's pole list against its body form and against the imaginary-axis integral of its closure,
   -int dnu/2pi sum_Q F^Q P (z + i nu - H1)^-1 K^Q(i nu) J(z). On H4 also in other bases of the integral factors (the
   eight sign patterns of its orbitals and two orthogonal rotations of the factors in their auxiliary index): the pole
   list against the body form in each, and its move between them with the signs undone.
6. chi^(2)'s pole list against its bubble form and against the integral s int dnu/2pi sum_ab F^P_ba
   [P (z + w - H1)^-1 H^Q(w) (z - H1)^-1 P]_ab, z = mu + i nu.
7. Spin: the spin-orbital dimer's Sigma^(2) equals the spatial one in each spin block and vanishes between them. On
   H2/STO-3G and linear H4/STO-3G, where R_c and the HF change of the density do not vanish (the dimer's R_c is
   1e-18), the eigenvalues of Sigma^(2) - Sigma^(0) at complex points, of its static part and of chi^(2), and the HOMO
   and LUMO roots and weights, equal the spatial ones (each spatial eigenvalue of Sigma twice).
8. The one-orbital path of the IP panel (sigma_diagonal, quasiparticle) against the full pole list's pp element, its
   roots and their weights Z, and Z against a four-point difference of the whole pp element at the root, also with
   the partial-fraction gap raised to 0.02 Ha so that near-confluent pairs are kept whole (mild ones as partial
   fractions, stiff ones in the smooth part, where the local Newton and the scan alone run). paired_root on
   constructed pp elements (a complex pair 1e-9 Ha off the axis, a complex pair 0.03 Ha off it, a mild and a stiff
   pair term) against a dense search of the whole function, by both branches, and a stiff pair near the root refused.
9. A line G^(1) with a complex conjugate pair of poles (H2O/STO-3G, all electrons, at -21.38 Ha), occupied by its
   real part: G^(1)'s density against the integral of G^(1) over the imaginary axis through mu, Sigma^(2)_c against the
   closure's integral (5.), and the roots with the complex poles in a smooth part, by the local Newton and by the scan
   alone, against bisection on the full list, and their Z against a four-point difference of the full list.

Tier 2 (against the backend, on its own start and factors)
10. X^(1)'s static part equals R_a = K drho at every boson point but Omega = 0, where the backend's thermal confluent
    term beta f (1 - f) differs, and its frequency-dependent part falls against R_b + R_c as box^-3 at fixed
    (nu, Omega).
11. The closure: Sigma_HF[G^(1)] - Sigma_HF[G^(0)] with the Hermitian part of G^(1)'s density (the backend's
    Line.density), not the density as it stands (H4 tells them apart), and Sigma^(2)_c and chi^(2) falling with the box.
    On the dimer the closure's difference splits into the backend's vertex error (the backend's Sigma_c against the
    closed-form vertex put on its grids and closed by its own sigma_il, rate 3) and the closure's cut at the box (the
    rest, rate 3 only from a box of about 100 at nu_8).

Tier 3 (exact)
12. Cycle 2 is exact through lambda^3: the lambda^2 and lambda^3 coefficients of Sigma^(2)_c and of the static part
    against exact_oracle's Sigma_dyn and Sigma_inf (determinant space), both by a complex-lambda circle, on H2/STO-3G
    and linear H4/STO-3G. At lambda^4 they differ.
13. The compressed search of paired_root (constructed pp element, 11060 real poles and a complex pair, three levels):
    compress_far's sum against the whole sum within window / 2 of the level, the root and Z against the whole-list
    search, and the fall back to the whole list for a window of 1e-3 Ha. 500 far complex pairs near the axis are no
    points of the compressed search and leave the root as it is.
15. SGILCycle2.quasiparticle's root rule on two rows in small bases (frozen cores, factor cut 1e-4): the root nearest
    the level with Z from 0.5 to CLOSED_FORMS_Z_MAX, where the house rule (the largest Z up to one) keeps another. HF's
    2 sigma level has two roots with Z above a half, and the house rule takes the one 15 eV from the level. H2O's second
    empty level has its root at Z above one, and the house rule takes a satellite.

Measured on one thread (34 s, 0.82 GB at most, 2026-12-08, and rows 5, 7, 8, 9 and 12 again on 2026-12-15 after
sigma_c's two halves came to share one denominator), relative to the largest element compared unless said otherwise. The
molecules of Tier 1 are linear H4/STO-3G and LiH/STO-3G on pyscf's exact integrals (and H2O/STO-3G in 9., H2/STO-3G in
7.), the dimer is the half-filled Hubbard dimer at hopping 1 and on-site interaction 1:
| check | measured | bar |
|---|---|---|
| 1. drho pole form against the response equations | below 2.9e-14 | 1e-12 |
| 2. upfolded Sigma^(1) against Cycle1 | below 2.2e-14 | 1e-12 |
| 3. folded R_b + R_c against the diagrams' integral (H4) | 1.7e-15 | 1e-10 |
| 4. H's pole form, blocks against dense | below 3.7e-16, 8.0e-16 | 1e-12 |
| 5. Sigma^(2)_c pole list against body form, against the integral | below 3.0e-14, 2.8e-14 | 1e-12, 1e-10 |
| 5. H4 in 10 bases of the factors (8 sign patterns of its orbitals, 2 rotations): pole list against body form, its move between the bases | 3.0e-14, 1.1e-14 | 1e-12, 1e-12 |
| 6. chi^(2) pole list against bubble form, against the integral (H4) | 1.2e-15, 2.3e-15 | 1e-12, 1e-10 |
| 7. spin orbitals against spatial, the dimer | 2.5e-15 | 1e-12 |
| 7. H2 and H4: Sigma's eigenvalues, its static part's, chi^(2)'s, roots, Z | 1.0e-14 and 1.1e-13, 7.5e-14 and 1.4e-13, 3.8e-16 and 2.9e-15, 2.2e-16 and 4.6e-15 Ha, 0 and 3.6e-15 | 1e-10, then 1e-12 |
| 8. one-orbital path against the full list: pp element, roots, Z, Z against the difference (H4 and LiH, also with 52 and 822 pair terms at 0.02 Ha, 4 of 4 and 2 of 6 rows with stiff ones) | below 2.6e-14, 1.0e-15 Ha, 1.3e-15, 5.5e-12 | 1e-12, 1e-12, 1e-12, 1e-9 |
| 8. paired_root on constructed pp elements against a dense search: roots, Z (2 of 10 levels kept the scan's root) | 6.9e-17 Ha, 1.7e-12 | 1e-12, 1e-9 |
| 9. H2O/STO-3G: density, Sigma^(2)_c against body form and integral, roots against bisection, Z against the difference | 2.3e-15, 3.6e-15 and 8.7e-15, 3.5e-14 Ha, 2.7e-13 | 1e-10, 1e-12 and 1e-10, 1e-12, 1e-9 |
| 10. X^(1) static (H2 at beta 50, dimer at beta 25) | 8.3e-14 and 2.8e-11 off Omega = 0, 4.7e-11 and 1.0e-9 at 0 | 100 exp(-beta gap / 2) off 0 (at least 1e-12), beta times that at 0 |
| 10. X^(1) dynamic at (nu_0, Omega_0) and (nu_0, Omega_12), boxes 36 and 48 (H2) and 24 and 36 (dimer) | rates 2.99 to 3.00 | (2.8, 3.2) |
| 11. Sigma_HF on H4 (beta 70, box 18): Hermitian density, as it stands | 3.0e-4, 3.3e-2 | below 1e-3, above 1e-2 |
| 11. Sigma^(2)_c and chi^(2) at nu_0, Omega_0 (H2, boxes 36 and 48) | rates 2.84, 2.81 | above 2.6 |
| 11. dimer: backend's vertex error in Sigma_c, boxes 24 and 36 | rate 3.00, 7.0e-7 at 24 | (2.8, 3.2), below 1e-5 |
| 12. lambda^2, lambda^3 against the oracle (dynamic, static) | below 1.4e-13 absolute | 1e-11 |
| 13. compressed search: sums within window / 2, roots, Z against the whole list, fall back | 1.1e-16 Ha, 5.6e-17 Ha, 2.2e-16, 3 of 3 | 1e-12, 1e-12, 1e-12, all |
| 13. the same with 500 far complex pairs: points of the compressed search, root and Z against the whole list | 571 (2060 in the whole list), 0, 0 | fewer than the 1000 poles, 1e-12, 1e-12 |
| 12. lambda^4 against the oracle | 1.1e-3 to 1.9e-2 absolute | above 1e-4 |
| 15. HF/3-21G's 2 sigma level at 42.28 eV: root and Z, the house rule's | 40.79 eV, 0.857, 27.14 eV, 0.867 | nearer the level, both Z in [0.5, 1] |
| 15. H2O/3-21G's second empty level at -32.45 eV: root and Z, the house rule's | -31.23 eV, 1.172, -29.04 eV, 0.144 | Z in (1, 2], below 0.5 |
| 15. both rows: the equation at both roots, Z against the difference | 2.8e-13 Ha, 9.3e-11 | 1e-12 Ha, 1e-9 |
| 14. LiH with Omega_S moved to within 3e-7, 1e-8 and 2e-9 Ha of Omega_V + Omega_T: roots and Z against the line through +-1e-5 Ha, closer than 1e-9 Ha refused | 5.9e-13, 1.1e-11, 5.0e-10 | 2e-9 |

Run: python tests/test_hedin_closed_forms_cycle2.py, or under pytest.
"""
import copy
import os
import sys
import time
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
import numpy as np
from pyscf import ao2mo, gto, scf
from scipy.integrate import quad_vec
from scipy.optimize import brentq
from test_hedin_cycles_matsubara import check
from src.Base.numerics.constants import (CLOSED_FORMS_TRIPLE_GAP, CLOSED_FORMS_Z_MAX, HARTREE_TO_EV,
                                         QP_WINDOW_Z_MIN)
from src.Base.numerics.numerics import Numerics
from src.CodeGeneration.diagrammatic import exact_oracle as EO
from src.SingleReference.HedinCycles.closed_forms import Cycle1, SGILCycle2, Start
from src.SingleReference.HedinCycles.closed_forms import sg_il_cycle2 as cycle2_module
from src.SingleReference.HedinCycles.closed_forms.compare import relative as rel
from src.SingleReference.HedinCycles.closed_forms.poles import PoleSum
from src.SingleReference.HedinCycles.closed_forms.realaxis import qp_root
from src.SingleReference.HedinCycles.matsubara.backend import MatsubaraBackend, ThreePoint
from src.SingleReference.HedinCycles.matsubara.systems import from_pyscf, hubbard_dimer
from src.SingleReference.HedinCycles.schemes import run_cycles
from src.Solvers.qp_equation import select_qp_root

ROUNDING_TOL = 1e-12
INTEGRAL_TOL = 1e-10
TRIPLE_TOL = 2e-9                           # Ha and Z: rounding of residues of 3e5 Ha^2 that cancel
Z_DIFFERENCE_TOL = 1e-9                     # a four-point difference with a step of 1e-3 of the nearest pole's distance
RATE = (2.8, 3.2)
H2 = ('H 0 0 0; H 0 0 1.4', 'sto-3g')
H4 = ('H 0 0 0; H 0 0 1.4; H 0 0 2.8; H 0 0 4.2', 'sto-3g')
H2O = ('O 0 0 0; H 0 1.4305 1.1093; H 0 -1.4305 1.1093', 'sto-3g')     # 0.757 and 0.587 Angstrom


def rhf(atom, basis):
    mf = scf.RHF(gto.M(atom=atom, basis=basis, unit='Bohr', verbose=0))
    mf.conv_tol, mf.conv_tol_grad = 1e-13, 1e-10
    return mf.run()


def start_from_mf(mf, name):
    """The (HF) Start in pyscf's orbitals, with factors from the eigenvectors of the exact integrals'
    (pq),(rs) matrix."""
    C, e = mf.mo_coeff, mf.mo_energy
    n = C.shape[1]
    eri = ao2mo.restore(1, ao2mo.full(mf.mol, C), n)
    w, V = np.linalg.eigh(eri.reshape(n * n, n * n))
    keep = w > 1e-14 * w.max()
    B = (V[:, keep] * np.sqrt(w[keep])).T.reshape(-1, n, n)
    nocc = mf.mol.nelectron // 2
    return Start('HF', e, (e[nocc - 1] + e[nocc]) / 2, nocc, B, B, 2, name)


def integral(f, tol=1e-12):
    """int dnu / 2pi f(nu) over the real line."""
    val, _ = quad_vec(lambda t: f(np.tan(t)) / np.cos(t) ** 2, -np.pi / 2, np.pi / 2, epsabs=tol, epsrel=tol,
                      limit=4000)
    return val / (2 * np.pi)


def molecules():
    out = {}
    for name, (atom, basis) in (('H4/STO-3G', H4), ('LiH/STO-3G', ('Li 0 0 0; H 0 0 1.6', 'sto-3g'))):
        out[name] = SGILCycle2(start_from_mf(rhf(atom, basis), name))
    return out


# ---------------------------------------------------------------------------------------------------- Tier 1
def check_response(cases):
    ok = True
    for name, c2 in cases.items():
        ends = c2.eri.reshape(-1, c2.n, c2.n)
        err = max(rel(c2.drho(ends, w), c2.drho_eom(ends, w)) for w in (0.3j, 0.2 + 0.1j, -0.7 + 0.05j))
        ok &= check(err < ROUNDING_TOL, f'{name}: drho by the TDHF poles = by the response equations', f'{err:.1e}')
    return ok


def check_cycle1(cases):
    ok = True
    for name, c2 in cases.items():
        s1 = Cycle1(c2.start).sigma()
        zs = c2.mu + np.array([0.2j, -0.3 + 0.05j, 0.7 + 0.11j])
        err = max(rel(c2.sigma1()(z), s1(z)) for z in zs)
        ok &= check(err < ROUNDING_TOL, f'{name}: the upfolded Sigma^(1) = Cycle1\'s', f'{err:.1e}')
    return ok


def check_folded_vertex(c2, name):
    """R_b + R_c folded against the integral of their diagrams (module docstring, check 3)."""
    n, eri = c2.n, c2.eri
    z, w = c2.mu + 0.03 + 0.17j, 0.04 + 0.29j
    M = eri.reshape(n * n, n, n)                                                       # the Coulomb ends (pt|..)
    parts = c2.vertex_at(M, z, w, parts=('b', 'c'))
    folded = (parts['b'] + parts['c'])[:, 0].reshape(n, n, n, n)
    W = (M + c2.K(c2.drho_eom(M, w))).reshape(n, n, n, n)
    G0 = lambda x: 1.0 / (x - c2.e)                                                    # noqa: E731

    def f(nu):
        Wt = c2.K(c2.drho_eom(eri, 1j * nu))                                           # [u, r, s, q]
        rb = -np.einsum('r,ptrs,s,ursq->ptuq', G0(z + 1j * nu + w), W, G0(z + 1j * nu), Wt)
        r2 = c2.rho2_eom(eri[None, None], 1j * nu, eri[:, :, None, None], w)
        rc = -np.einsum('r,pturrq->ptuq', G0(z + w + 1j * nu), c2.K(r2))
        return rb + rc
    err = rel(folded, integral(f, 1e-11))
    return check(err < INTEGRAL_TOL, f'{name}: folded R_b + R_c = the integral of their diagrams', f'{err:.1e}')


def check_pole_form(cases):
    ok = True
    for name, c2 in cases.items():
        H_inf, poles = c2.pole_blocks(c2.F)
        err = max(rel(c2.blocks_from_poles(H_inf, poles, w).dense(), c2.blocks_at(c2.F, w).dense())
                  for w in (0.04 + 0.29j, -0.3 + 0.1j))
        H = c2.blocks_at(c2.F, 0.1 + 0.2j)
        err2 = rel(H.sandwich(c2.L, c2.R), np.einsum('am,xab,bn->xmn', c2.L, H.dense(), c2.R))
        ok &= check(err < ROUNDING_TOL and err2 < ROUNDING_TOL,
                    f'{name}: H\'s pole form = H at points ({len(poles)} poles), blocks = dense', f'{err:.1e}, {err2:.1e}')
    return ok


def check_sigma(c2, name):
    n = c2.n
    sc, counts = c2.sigma_c(return_counts=True)
    zs = c2.mu + np.array([0.2j, -0.3 + 0.05j, 0.7 + 0.11j])
    body = c2.sigma_c_at(zs)
    err = rel(sc(zs), body)
    # the integral is the time-ordered Sigma only with no pole of G^(1) between Re z and mu
    z = c2.mu + 0.03 + 0.17j

    def f(nu):
        H = c2.blocks_at(c2.F, 1j * nu)
        H.pp = H.pp - c2.F
        G = np.linalg.inv((z + 1j * nu) * np.eye(c2.N1) - c2.H1)[:n]
        return -np.einsum('xpt,ta,xab,bq->pq', c2.F, G, H.dense(), c2.J(z), optimize=True)
    err2 = rel(sc(z), integral(f, 1e-11))
    return check(err < ROUNDING_TOL and err2 < INTEGRAL_TOL,
                 f'{name}: Sigma^(2)_c pole list ({counts["F1"]} F1, {counts["F3"]} F3) = body form, = the closure\'s integral',
                 f'{err:.1e}, {err2:.1e}')


def check_pole_list_basis():
    """Sigma^(2)_c's full pole list on H4/STO-3G in other bases of the integral factors: the eight sign patterns of
    its orbitals (the first orbital's sign kept, since flipping all four leaves the factors as they are) and two
    orthogonal rotations of the factors in their auxiliary index. The pole list against the body form in each basis,
    and its move between them with the signs undone. While SGILCycle2.sigma_c took the denominator of each partial
    fraction in two orders for its two halves (D_k - E_m + w_nu and (E_m - w_nu) - D_k), half of these bases left
    2.3e-12 in the full list on the workstation, and pyscf's own basis did on ADA (job 1000496)."""
    mf = rhf(*H4)
    ref = start_from_mf(mf, 'H4/STO-3G')
    zs = ref.mu + np.array([0.2j, -0.3 + 0.05j, 0.7 + 0.11j])
    bases = []
    for bits in range(8):
        s = np.array([1.0] + [-1.0 if bits >> j & 1 else 1.0 for j in range(3)])
        flipped = copy.copy(mf)
        flipped.mo_coeff = mf.mo_coeff * s
        bases.append((s, start_from_mf(flipped, 'H4/STO-3G')))
    for seed in (1, 2):
        Q, _ = np.linalg.qr(np.random.default_rng(seed).standard_normal((ref.naux, ref.naux)))
        B = np.einsum('xy,ypq->xpq', Q, ref.B)
        bases.append((np.ones(ref.e.size), Start('HF', ref.e, ref.mu, ref.nocc, B, B, 2, 'H4/STO-3G')))
    errs, back = [], []
    for s, start in bases:
        c2 = SGILCycle2(start)
        sc = c2.sigma_c()(zs)
        errs.append(rel(sc, c2.sigma_c_at(zs)))
        back.append(sc * np.outer(s, s))
    moves = [rel(b, back[0]) for b in back[1:]]
    return check(max(errs) < ROUNDING_TOL and max(moves) < ROUNDING_TOL,
                 f'H4/STO-3G in {len(bases)} bases of the factors (8 sign patterns, 2 rotations): Sigma^(2)_c pole '
                 f'list = body form in each, and the same in all', f'{max(errs):.1e}, {max(moves):.1e}')


def check_chi(c2, name):
    n = c2.n
    ch, counts = c2.chi(return_counts=True)
    ws = (0.04 + 0.29j, -0.2 + 0.1j, 0.9j)
    err = max(rel(ch(w), c2.chi_at(w)) for w in ws)
    w = ws[0]
    H = c2.blocks_at(c2.F, w).dense()

    def f(nu):
        z = c2.mu + 1j * nu
        A = np.linalg.inv((z + w) * np.eye(c2.N1) - c2.H1)[:n]
        Bm = np.linalg.inv(z * np.eye(c2.N1) - c2.H1)[:, :n]
        return c2.s * np.einsum('Pba,ac,Qcd,db->PQ', c2.F, A, H, Bm, optimize=True)
    err2 = rel(ch(w), integral(f, 1e-11))
    return check(err < ROUNDING_TOL and err2 < INTEGRAL_TOL,
                 f'{name}: chi^(2) pole list ({counts["bubble"]} bubble poles) = bubble form, = the integral',
                 f'{err:.1e}, {err2:.1e}')


def check_spin():
    """The spin-orbital dimer's Sigma^(2) - Sigma^(0) against the spatial one, block by block, and H2 and H4 in spin
    orbitals against spatial orbitals, basis-free (check 7)."""
    num = Numerics(hedin=dict(beta=25.0))
    spatial = SGILCycle2(Start.from_system(hubbard_dimer(t=1.0, U=1.0, spin_adapted=True), 'HF', num))
    so_start = Start.from_system(hubbard_dimer(t=1.0, U=1.0), 'HF', num)
    so = SGILCycle2(so_start)
    # the spin of each spin orbital from the factors: the on-site factors couple orbitals of one spin only
    coupled = (np.abs(so_start.B).sum(axis=0) > 1e-12) | np.eye(so_start.N, dtype=bool)
    labels = -np.ones(so_start.N, dtype=int)
    for p in range(so_start.N):
        if labels[p] < 0:
            labels[p] = labels.max() + 1
            todo = [p]
            while todo:
                q = todo.pop()
                for r in np.flatnonzero(coupled[q]):
                    if labels[r] < 0:
                        labels[r] = labels[p]
                        todo.append(r)
    zs = spatial.mu + np.array([0.3j, 0.5 + 0.2j])
    a, b = spatial.sigma(), so.sigma()
    errs, cross = [], 0.0
    for z in zs:
        S = b(z)
        for lab in np.unique(labels):
            idx = np.flatnonzero(labels == lab)
            errs.append(rel(np.sort_complex(np.linalg.eigvals(S[np.ix_(idx, idx)])),
                            np.sort_complex(np.linalg.eigvals(a(z)))))
        cross = max(cross, np.abs(S[np.ix_(labels == 0, labels == 1)]).max())
    ok = check(len(np.unique(labels)) == 2 and max(errs) < ROUNDING_TOL and cross < ROUNDING_TOL,
               'dimer: spin orbitals = spatial in each spin block, zero between', f'{max(errs):.1e}, {cross:.1e}')
    for name, atom in (('H2/STO-3G', H2[0]), ('H4/STO-3G', H4[0])):
        mf = rhf(atom, 'sto-3g')
        num = Numerics(hedin=dict(beta=50.0))
        sp = SGILCycle2(Start.from_system(from_pyscf(mf, spin_adapted=True), 'HF', num))
        so = SGILCycle2(Start.from_system(from_pyscf(mf, spin_adapted=False), 'HF', num))
        ev = lambda M: np.sort_complex(np.linalg.eigvals(M))                            # noqa: E731
        twice = lambda M: np.sort_complex(np.repeat(ev(M), 2))                          # noqa: E731
        a, b = sp.sigma(), so.sigma()
        e_sig = max(np.abs(ev(b(z)) - twice(a(z))).max() / np.abs(ev(a(z))).max()
                    for z in sp.mu + np.array([0.3j, 0.5 + 0.2j, -0.4 + 0.1j]))
        stat = sp.sigma_hf_change()
        e_stat = np.abs(ev(so.sigma_hf_change()) - twice(stat)).max() / np.abs(stat).max()
        ca, cb = sp.chi(), so.chi()
        e_chi = max(np.abs(ev(cb(w)) - ev(ca(w))).max() / np.abs(ev(ca(w))).max() for w in (0.2j, 0.1 + 0.3j))
        d_root = d_z = 0.0
        for p_sp, p_so in ((sp.nocc - 1, so.nocc - 1), (sp.nocc, so.nocc)):
            r_sp, r_so = sp.quasiparticle(p_sp)[0], so.quasiparticle(p_so)[0]
            d_root = max(d_root, abs(r_sp.energy - r_so.energy))
            d_z = max(d_z, abs(r_sp.weight - r_so.weight))
        parts = sp.vertex_at(sp.F, sp.mu + 0.2j, 0.3j, ('b', 'c'))
        rc = np.abs(parts['c']).max() / np.abs(parts['b']).max()
        ok &= check(e_sig < INTEGRAL_TOL and max(e_stat, e_chi, d_root, d_z) < ROUNDING_TOL,
                    f'{name}: spin orbitals = spatial (|R_c|/|R_b| {rc:.1f}): eigenvalues of Sigma, of its static part '
                    f'and of chi^(2), HOMO and LUMO roots and Z',
                    f'{e_sig:.1e}, {e_stat:.1e}, {e_chi:.1e}, {d_root:.1e} Ha, {d_z:.1e}')
    return ok


# ---------------------------------------------------------------------------------------------------- Tier 2
def z_difference(sig, w):
    """Z = 1 / (1 - dSigma_pp/dw) at the real point w by the four-point stencil on the whole 1 x 1 pole sum sig (pair
    terms and complex poles included), with a step of 1e-3 of the distance to the nearest real part of a pole."""
    d = np.abs(np.concatenate([sig.poles.real] + [x.real for x in getattr(sig, 'pairs', ())[:2]]) - w).min()
    h = 1e-3 * d
    f = lambda x: sig(np.array([x]))[0, 0, 0].real                                      # noqa: E731
    return 1.0 / (1.0 - (8 * (f(w + h) - f(w - h)) - (f(w + 2 * h) - f(w - 2 * h))) / (12 * h))


def check_diagonal(cases):
    """The one-orbital path (the IP panel's) against the full pole list's pp element, its roots and weights, and Z
    against a four-point difference, also with the partial-fraction gap raised to 0.02 Ha (below H4's closest
    Omega_S - Omega_V - Omega_T, 0.036 Ha) so that pairs of near-confluent poles are kept whole as pair terms. Where a
    pp element has a smooth part (stiff pairs), the scan alone (scan=True) gives the same root."""
    ok = True
    for name, c2 in cases.items():
        full = c2.sigma()
        zs = c2.mu + np.linspace(-3, 3, 13)[:, None] + 1j * np.array([0.05, 0.3, 1.0])[None, :]
        zs = zs.ravel()
        for gap in (None, 0.02):
            saved = cycle2_module.CLOSED_FORMS_CONFLUENT_GAP
            if gap is not None:
                cycle2_module.CLOSED_FORMS_CONFLUENT_GAP = gap
            try:
                errs, d_root, d_z, d_diff, pairs, branches = [], [], [], [], 0, []
                for p in range(c2.n):
                    out = {}
                    root, sig = c2.quasiparticle(p, out=out)
                    pairs += len(sig.pairs[0])
                    branches.append(out['branch'])
                    errs.append(rel(sig(zs)[:, 0, 0], full(zs)[:, p, p]))
                    ref = qp_root(c2.start, full, p)
                    found = [root]
                    if out['branch'] != 'plain':
                        found.append(c2.quasiparticle(p, scan=True)[0])
                    for r in found:
                        d_root.append(abs(r.energy - ref.energy))
                        d_z.append(abs(r.weight - ref.weight))
                    d_diff.append(abs(root.weight - z_difference(sig, root.energy)))
            finally:
                cycle2_module.CLOSED_FORMS_CONFLUENT_GAP = saved
            smooth = sum(b != 'plain' for b in branches)
            what = 'the one-orbital path' if gap is None else (f'the one-orbital path with {pairs} pair terms, '
                                                               f'{smooth} of {c2.n} rows with stiff ones')
            ok &= check(max(errs) < ROUNDING_TOL and max(d_root) < ROUNDING_TOL and max(d_z) < ROUNDING_TOL
                        and max(d_diff) < Z_DIFFERENCE_TOL,
                        f'{name}: {what} = the full pole list\'s pp element, roots and Z (Z also by a difference)',
                        f'{max(errs):.1e}, {max(d_root):.1e} Ha, {max(d_z):.1e}, {max(d_diff):.1e}')
    return ok


def check_paired_root():
    """paired_root on constructed pp elements (check 8): real poles of both signs, a complex pair 1e-9 Ha off the axis
    (each pole of which counted as real, with its complex residue, gave NaN before 2026-12-08), a complex pair 0.03 Ha
    off it, a mild and a stiff pair term, at eleven levels, against a dense search of the whole function: every root
    between its singular points on 4001 Chebyshev points per interval, refined by brentq, Z by z_difference, the
    largest Z in (0, 1] kept. The root 2.6 mHa from the stiff pair (level 0.6) and a stiff pair put 3 mHa from a root
    raise ConfluentPoles."""
    zr = np.array([-1.3, -0.62, -0.35, 0.21, 0.48, 1.1])
    rr = np.array([0.04, 0.015, -0.006, 0.01, 0.03, 0.05])
    zc = np.array([0.05 + 1e-9j, 0.05 - 1e-9j, -0.9 + 0.03j, -0.9 - 0.03j])
    rc = np.array([0.004 + 0.002j, 0.004 - 0.002j, 0.02 - 0.01j, 0.02 + 0.01j])

    def make(pairs):
        return cycle2_module.PairedPoleSum(np.array([[0.01]]), np.concatenate([zr, zc]),
                                           np.concatenate([rr, rc])[:, None, None], pairs)

    def dense(sig, e_p, k=4001):
        sing = np.unique(np.concatenate([sig.poles.real[np.abs(sig.poles.imag) < 1e-2]]
                                        + [x.real for x in sig.pairs[:2]]))
        edges = np.concatenate([[-3.0], sing[(sing > -3.0) & (sing < 3.0)], [3.0]])
        t = (1 - np.cos(np.pi * np.arange(1, k + 1) / (k + 1))) / 2
        f = lambda x: x - e_p - sig(np.array([x]))[0, 0, 0].real                       # noqa: E731
        roots = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            x = lo + (hi - lo) * t
            F = x - e_p - sig(x)[:, 0, 0].real
            for j in np.flatnonzero(np.sign(F[:-1]) != np.sign(F[1:])):
                roots.append(brentq(f, x[j], x[j + 1], xtol=1e-15, rtol=4 * np.finfo(float).eps))
        weights = [z_difference(sig, w) for w in roots]
        i = select_qp_root(roots, weights)
        return roots[i], weights[i]

    sig = make((np.array([0.7, 0.3]), np.array([0.7 + 1e-9, 0.304]), np.array([2e-9, 1e-5])))
    d_root, d_z, branches, refused = [], [], [], []
    for e_p in (-1.0, -0.5, -0.2, -0.05, 0.0, 0.1, 0.25, 0.4, 0.6, 0.9, 1.3):
        w_ref, z_ref = dense(sig, e_p)
        for scan in (False, True):
            out = {}
            try:
                r = cycle2_module.paired_root(0, e_p, sig, scan, out)
            except cycle2_module.ConfluentPoles:
                refused.append((e_p, scan, abs(w_ref - 0.7)))
                continue
            branches.append(out['branch'])
            d_root.append(abs(r.energy - w_ref))
            d_z.append(abs(r.weight - z_ref))
    w0 = cycle2_module.paired_root(0, 0.1, sig).energy
    near = make((np.array([w0 + 3e-3, 0.3]), np.array([w0 + 3e-3 + 1e-12, 0.304]), np.array([1e-12, 1e-5])))
    try:
        cycle2_module.paired_root(0, 0.1, near)
        refused_near = False
    except cycle2_module.ConfluentPoles:
        refused_near = True
    return check(max(d_root) < ROUNDING_TOL and max(d_z) < Z_DIFFERENCE_TOL and len(refused) == 2
                 and all(e_p == 0.6 and d < cycle2_module.CLOSED_FORMS_PAIR_DISTANCE for e_p, _, d in refused)
                 and refused_near and 'local' in branches and 'scan' in branches[0::2],
                 'paired_root on constructed pp elements = a dense search (local Newton and scan, '
                 f'{branches[0::2].count("scan")} of 10 levels kept the scan\'s root), stiff pairs near a root refused',
                 f'{max(d_root):.1e} Ha, {max(d_z):.1e}')


def check_complex_line():
    """H2O/STO-3G (all electrons): cycle 1's upfolded line has a complex conjugate pair at -21.38 Ha, occupied by its
    real part. Checked without occupations: G^(1)'s density against the integral of G^(1) over the imaginary axis
    through mu, Sigma^(2)_c against the closure's integral (check_sigma), and the roots of the one-orbital path
    (complex poles in a smooth part) against bisection on the full list."""
    c2 = SGILCycle2(start_from_mf(rhf(*H2O), 'H2O/STO-3G'))
    n, N1 = c2.n, c2.N1
    eye_n = np.eye(N1)[:, :n]
    # G^(1) falls as 1 / (i nu): subtract 1 / (mu + i nu - c), c = mu - 1, whose symmetric integral is 1/2
    rho = 0.5 * c2.R[:n] @ c2.L[:n].T + 0.5 * np.eye(n) + integral(
        lambda nu: np.linalg.solve((c2.mu + 1j * nu) * np.eye(N1) - c2.H1, eye_n)[:n] - np.eye(n) / (1.0 + 1j * nu))
    err_rho = rel(c2.density1(hermitian=False), rho)
    ok = check(c2.n_complex > 0 and err_rho < INTEGRAL_TOL,
               f'H2O/STO-3G: {c2.n_complex} complex poles of G^(1), its density by occupation = the integral',
               f'{err_rho:.1e}')
    ok &= check_sigma(c2, 'H2O/STO-3G')
    full = c2.sigma()
    diffs, d_z = [], []
    for p in (c2.nocc - 1, c2.nocc):
        roots = [c2.quasiparticle(p)[0], c2.quasiparticle(p, scan=True)[0]]
        zr = np.sort(full.poles.real[np.abs(full.poles.imag) < 1e-8])
        k = np.searchsorted(zr, roots[0].energy)
        half = 0.5 * min(roots[0].energy - zr[k - 1], zr[k] - roots[0].energy, 1e-3)
        w = brentq(lambda x: x - c2.e[p] - full(np.array([x]))[0, p, p].real, roots[0].energy - half,
                   roots[0].energy + half, xtol=1e-15, rtol=1e-15)
        pp = PoleSum(full.static[p:p + 1, p:p + 1], full.poles, full.residues[:, p:p + 1, p:p + 1])
        z_ref = z_difference(pp, w)
        diffs += [abs(r.energy - w) for r in roots]
        d_z += [abs(r.weight - z_ref) for r in roots]
    return ok & check(max(diffs) < ROUNDING_TOL and max(d_z) < Z_DIFFERENCE_TOL,
                      'H2O/STO-3G: HOMO and LUMO roots and Z with the complex poles, local Newton and scan alone, '
                      '= bisection and a difference on the full list', f'{max(diffs):.1e} Ha, {max(d_z):.1e}')


def backend_run(system, beta, box, cycles=2):
    alg = MatsubaraBackend(system, 'HF', Numerics(hedin=dict(beta=beta, n_vertex=box, m_vertex=box)))
    hist = run_cycles(alg, 'sg_il', 'HF', cycles)
    return alg, hist


def rate(a, b, box_a, box_b):
    return np.log(a / b) / np.log(box_b / box_a)


def check_backend_vertex():
    """X^(1) against R_a and R_b + R_c, Sigma^(2)_c and chi^(2) on H2, the vertex on the dimer."""
    ok = True
    h2 = from_pyscf(rhf(*H2), name='H2', spin_adapted=True)
    dimer = hubbard_dimer(t=1.0, U=1.0, spin_adapted=True)
    for name, system, beta, boxes in (('H2/STO-3G', h2, 50.0, (36, 48)), ('dimer', dimer, 25.0, (24, 36))):
        errs, sig, chi, split = {}, {}, {}, {}
        for box in boxes:
            alg, hist = backend_run(system, beta, box)
            X = alg.along_map(hist.sigmas[1], hist.l1)
            c2 = SGILCycle2.from_backend(alg)
            g, B, mu = alg.grids, alg.ctx.B, alg.ctx.mu
            if box == boxes[0]:
                # the backend's thermal pairs: weights exp(-beta gap / 2) off Omega = 0, beta times that at 0
                thermal = np.exp(-beta * c2.start.gap / 2)
                st = [rel(X.static[g.boson_index(m)], c2.vertex_at(B, mu, 1j * g.omega(m), ('a',))['a'][:, 0])
                      for m in (1, 2, g.m_vertex, g.m_boson, -g.m_vertex)]
                st0 = rel(X.static[g.boson_index(0)], c2.vertex_at(B, mu, 0.0, ('a',))['a'][:, 0])
                ok &= check(max(st) < max(ROUNDING_TOL, 100 * thermal) and st0 < max(ROUNDING_TOL, 100 * beta * thermal),
                            f'{name}: X^(1) static = K drho off Omega = 0, and to the thermal term at 0',
                            f'{max(st):.1e}, {st0:.1e} (exp(-beta gap / 2) = {thermal:.1e})')
            z0 = 1j * g.nu(0) + mu
            for m in (0, 12):
                p = c2.vertex_at(B, z0, 1j * g.omega(m), ('b', 'c'))
                ref = (p['b'] + p['c'])[:, 0]
                errs[(box, m)] = np.abs(X.dyn[m + g.m_vertex][:, g.n_vertex] - ref).max() / np.abs(ref).max()
            if name == 'H2/STO-3G':
                sig[box] = rel(alg.sigma_il(hist.lines[1], X).at_grid()[g.n_fermion], c2.sigma_c()(z0))
                chi[box] = rel(alg.density_response(hist, 2).data[g.boson_index(0)], c2.chi_at(0.0))
            else:
                static = np.stack([c2.vertex_at(B, mu, 1j * g.omega(m), ('a',))['a'][:, 0] for m in g.boson_m])
                zs = 1j * g.nu(g.vertex_n) + mu
                dyn = np.empty((len(g.vertex_m), B.shape[0], 2 * g.n_vertex, c2.n, c2.n), dtype=complex)
                for i, m in enumerate(g.vertex_m):
                    p = c2.vertex_at(B, zs, 1j * g.omega(m), ('b', 'c'))
                    dyn[i] = p['b'] + p['c']
                grid = alg.sigma_il(hist.lines[1], ThreePoint(alg.ctx, False, static, dyn)).at_grid()[g.n_fermion]
                split[box] = rel(alg.sigma_il(hist.lines[1], X).at_grid()[g.n_fermion], grid)
        a, b = boxes
        rates = [rate(errs[(a, m)], errs[(b, m)], a, b) for m in (0, 12)]
        ok &= check(all(RATE[0] < r < RATE[1] for r in rates),
                    f'{name}: X^(1) dynamic - (R_b + R_c) at nu_0, Omega_0 and Omega_12 falls as box^-3',
                    f'{errs[(a, 0)]:.1e} -> {errs[(b, 0)]:.1e}, rates {rates[0]:.2f} {rates[1]:.2f}')
        if sig:
            rs, rc = rate(sig[a], sig[b], a, b), rate(chi[a], chi[b], a, b)
            ok &= check(rs > 2.6 and rc > 2.6, f'{name}: Sigma^(2)_c at nu_0 and chi^(2) at Omega_0 fall with the box',
                        f'{sig[a]:.1e} -> {sig[b]:.1e} (rate {rs:.2f}), {chi[a]:.1e} -> {chi[b]:.1e} (rate {rc:.2f})')
        if split:
            r = rate(split[a], split[b], a, b)
            ok &= check(RATE[0] < r < RATE[1] and split[a] < 1e-5,
                        f'{name}: the backend\'s vertex error in Sigma_c (the closed vertex on its grids) falls as box^-3',
                        f'{split[a]:.1e} -> {split[b]:.1e}, rate {r:.2f}')
    return ok


def check_backend_density():
    """Sigma_HF[G^(1)] - Sigma_HF[G^(0)] on linear H4: the backend takes the Hermitian part of G^(1)'s density."""
    h4 = from_pyscf(rhf(*H4), name='H4', spin_adapted=True)
    alg, hist = backend_run(h4, 70.0, 18, cycles=1)
    c2 = SGILCycle2.from_backend(alg)
    g = alg.grids
    hf = ((alg.sigma_h(hist.lines[1]) + alg.sigma_x(hist.lines[1])).at_grid()[g.n_fermion]
          - (alg.sigma_h(alg.line0) + alg.sigma_x(alg.line0)).at_grid()[g.n_fermion])
    herm, raw = rel(hf, c2.sigma_hf_change(True)), rel(hf, c2.sigma_hf_change(False))
    return check(herm < 1e-3 and raw > 1e-2, 'H4: Sigma_HF[G^(1)] change with the Hermitian density, not as it stands',
                 f'{herm:.1e} against {raw:.1e}')


# ---------------------------------------------------------------------------------------------------- Tier 3
def check_oracle():
    ok = True
    radius, npts = 0.3, 32
    for name, (mol, mf) in (('H2/STO-3G', EO.h2_sto3g()), ('H4/STO-3G', EO.h4_chain())):
        eps, h1, g, nocc_so = EO.spinorb_system(mol, mf)
        ex = EO.ExactSelfEnergy(eps, h1, g, nocc_so)
        st = start_from_mf(mf, name)
        no, n = st.nocc, st.N
        alpha = np.concatenate([np.arange(no), 2 * no + np.arange(n - no)])
        lams = radius * np.exp(2j * np.pi * np.arange(npts) / npts)
        cs = [SGILCycle2(st, coupling=lam) for lam in lams]
        sc = [c.sigma_c() for c in cs]
        coef = lambda vals, k: (np.fft.fft(np.array(vals), axis=0) / npts)[k] / radius ** k   # noqa: E731
        gam_hf = np.zeros((len(eps), len(eps)))
        gam_hf[:nocc_so, :nocc_so] = np.eye(nocc_so)
        sinf = [lam * np.einsum('prqs,rs->pq', g, ex.gamma(lam) - gam_hf) for lam in lams]
        stat = [c.sigma_hf_change() for c in cs]
        exact_errs, fourth = [], []
        for k in (2, 3, 4):
            d = np.abs(coef(stat, k) - coef(sinf, k)[np.ix_(alpha, alpha)]).max()
            (exact_errs if k < 4 else fourth).append(d)
        for om in (st.mu + 0.4j, st.mu - 0.5 + 0.3j):
            ref = ex.m_coefficients_contour(om, [2, 3, 4], radius=radius, n_points=npts)
            mine = [s(om) for s in sc]
            for k in (2, 3, 4):
                d = np.abs(coef(mine, k) - ref[k][np.ix_(alpha, alpha)]).max()
                (exact_errs if k < 4 else fourth).append(d)
        ok &= check(max(exact_errs) < 1e-11 and min(fourth) > 1e-4,
                    f'{name}: lambda^2 and lambda^3 of Sigma^(2) = the exact ones (static and dynamic), lambda^4 not',
                    f'{max(exact_errs):.1e}, lambda^4 {min(fourth):.1e} to {max(fourth):.1e}')
    return ok


def check_near_triple(cases):
    """14. The one-orbital path where a TDHF energy Omega_S lies at a small distance d from a sum Omega_V + Omega_T, as
    happens by accident in molecules of aug-cc-pVTZ size. The two poles then carry residues of opposite sign and about
    1 / d in size, which cancel in the sum. Omega_S of LiH's closest triple that has such residues is moved onto its
    sum, the vectors kept. The roots and Z of all rows at three distances lie on the line through those at d = +-1e-5
    Ha, and a distance below CLOSED_FORMS_TRIPLE_GAP is refused."""
    class Moved(SGILCycle2):
        triple = distance = None

        def _tdhf(self):
            super()._tdhf()
            S, V, T = self.triple
            self.Om = self.Om.copy()
            self.Om[S] = self.Om[V] + self.Om[T] - self.distance

    def moved(d):
        Moved.distance = d
        return Moved(c2.start)

    def values(d):
        c = moved(d)
        return np.array([[r.energy, r.weight] for r in (c.quasiparticle(p)[0] for p in range(c.n))])

    def largest(d):
        c = moved(d)
        return max(np.abs(c.sigma_c_diagonal(p)[1]).max() for p in range(c.n))

    c2 = cases['LiH/STO-3G']
    gaps = np.abs(c2.Om[:, None, None] - c2.Om[None, :, None] - c2.Om[None, None, :])
    for k in np.argsort(gaps, axis=None):
        Moved.triple = np.unravel_index(k, gaps.shape)
        size = largest(1e-6)
        if size > 100 * largest(1e-3):
            break
    up, down = values(1e-5), values(-1e-5)
    errs = [np.abs(values(d) - (up + down) / 2 - (up - down) / 2e-5 * d).max() for d in (3e-7, -1e-8, 2e-9)]
    try:
        values(0.5 * CLOSED_FORMS_TRIPLE_GAP)
        refused = False
    except cycle2_module.ConfluentPoles:
        refused = True
    return check(size > 100 and max(errs) < TRIPLE_TOL and refused,
                 'LiH/STO-3G with Omega_{} = Omega_{} + Omega_{} - d: roots and Z at d = 3e-7, -1e-8 and 2e-9 Ha, and '
                 'd = 5e-10 Ha refused'.format(*Moved.triple),
                 f'{", ".join(f"{e:.1e}" for e in errs)}, largest residue {size:.0e} Ha^2 at 1e-6 Ha')


def check_compressed_root():
    """paired_root's compressed search (check 13) on a constructed pp element: 60 real poles within 1 Ha of zero, 11000
    between 1 and 8 Ha from it on both sides, residues of both signs, and a complex pair, at three levels.
    compress_far's sum equals the whole sum within window / 2 of the level to 1e-12 Ha. The compressed search (taken by
    itself above CLOSED_FORMS_COMPRESS_MIN real poles) gives the whole-list search's root and Z to 1e-12 with
    out['compressed'] set, and a window of 1e-3 Ha, with the root beyond its half, falls back to the whole list."""
    rng = np.random.default_rng(7)
    side = rng.choice([-1.0, 1.0], 11000)
    zr = np.concatenate([rng.uniform(-1.0, 1.0, 60), side * rng.uniform(1.0, 8.0, 11000)])
    rr = rng.choice([-1.0, 1.0], len(zr), p=[0.3, 0.7]) * rng.uniform(1e-6, 2e-5, len(zr))
    zc = np.array([0.3 + 0.02j, 0.3 - 0.02j])
    rc = np.array([0.002 - 0.001j, 0.002 + 0.001j])
    sig = cycle2_module.PairedPoleSum(np.array([[0.0]]), np.concatenate([zr, zc]),
                                      np.concatenate([rr, rc])[:, None, None], (np.zeros(0),) * 3)
    window = cycle2_module.CLOSED_FORMS_COMPRESS_WINDOW
    d_sum, d_root, d_z, compressed, fellback = [], [], [], [], []
    for e_p in (-0.2, 0.0, 0.35):
        zk, rk = cycle2_module.compress_far(zr, rr, e_p)
        w = e_p + np.linspace(-0.5 * window, 0.5 * window, 201)
        d_sum.append(np.abs((rr / (w[:, None] - zr)).sum(1) - (rk / (w[:, None] - zk)).sum(1)).max())
        out = {}
        r = cycle2_module.paired_root(0, e_p, sig, out=out)
        ref = cycle2_module.paired_root(0, e_p, sig, compress=False)
        compressed.append('compressed' in out and out['compressed'][1] < len(zr))
        d_root.append(abs(r.energy - ref.energy))
        d_z.append(abs(r.weight - ref.weight))
        out = {}
        r = cycle2_module.paired_root(0, e_p, sig, out=out, compress=True, window=1e-3)
        fellback.append('fallback' in out and abs(r.energy - ref.energy) == 0.0)
    ok = check(max(d_sum) < 1e-12 and max(d_root) < 1e-12 and max(d_z) < 1e-12 and all(compressed) and all(fellback),
               f'compressed search: sums {max(d_sum):.1e} Ha, roots {max(d_root):.1e} Ha, Z {max(d_z):.1e}, '
               f'compressed {compressed}, fallback {fellback}')
    # complex pairs near the axis and far from the level, with 1060 of the real poles
    pairs = rng.choice([-1.0, 1.0], 500) * rng.uniform(2.5, 8.0, 500) + 1e-3j
    r_pairs = rng.uniform(-1e-5, 1e-5, 500) + 1j * rng.uniform(-1e-5, 1e-5, 500)
    sig = cycle2_module.PairedPoleSum(np.array([[0.0]]), np.concatenate([zr[:1060], pairs, pairs.conj()]),
                                      np.concatenate([rr[:1060], r_pairs, r_pairs.conj()])[:, None, None],
                                      (np.zeros(0),) * 3)
    solver, points, out = cycle2_module.solve_qp_equation_poles, [], {}

    def counted(r, z, level):
        points.append(len(z))
        return solver(r, z, level)

    cycle2_module.solve_qp_equation_poles = counted
    try:
        r = cycle2_module.paired_root(0, 0.0, sig, out=out, compress=True)
        short = len(points)
        ref = cycle2_module.paired_root(0, 0.0, sig, compress=False)
    finally:
        cycle2_module.solve_qp_equation_poles = solver
    return ok & check('compressed' in out and short == 1 and points[0] < 2 * len(pairs) < points[1]
                      and abs(r.energy - ref.energy) < 1e-12 and abs(r.weight - ref.weight) < 1e-12,
                      f'far complex poles near the axis: {points[0]} points in the compressed search, {points[1]} in '
                      f'the whole one, root {abs(r.energy - ref.energy):.1e} Ha, Z {abs(r.weight - ref.weight):.1e}')


def check_root_rule():
    """15. SGILCycle2.quasiparticle keeps the root nearest the level with Z in [QP_WINDOW_Z_MIN, CLOSED_FORMS_Z_MAX],
    since Sigma^(2) has residues of both signs, on two rows where the house rule keeps another root. Both roots solve
    the row's equation, with Z = the slope's inverse by a difference, and z_max = 1 gives the house rule's."""
    ok = True
    for name, atom, p in (('HF/3-21G', 'H 0 0 0; F 0 0 0.9169', 0),
                          ('H2O/3-21G', 'O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587', 6)):
        mf = scf.RHF(gto.M(atom=atom, basis='3-21g', verbose=0))
        mf.conv_tol, mf.conv_tol_grad = 1e-13, 1e-10
        system = from_pyscf(mf.run(), name, spin_adapted=True, ncore=1)
        c2 = SGILCycle2(Start.from_system(system, 'HF', Numerics(hedin=dict(factor_cut=1e-4))))
        out = {}
        root, sig = c2.quasiparticle(p, out=out)
        level = float(c2.e[p])
        house = cycle2_module.paired_root(p, level, sig)
        same = c2.quasiparticle(p, z_max=1.0)[0]
        resid = max(abs(r.energy - level - sig(np.array([r.energy + 0j]))[0, 0, 0].real) for r in (root, house))
        d_z = max(abs(r.weight - z_difference(sig, r.energy)) for r in (root, house))
        two_good = QP_WINDOW_Z_MIN <= min(root.weight, house.weight) and house.weight <= 1.0
        above_one = 1.0 < root.weight <= CLOSED_FORMS_Z_MAX and house.weight < QP_WINDOW_Z_MIN
        ok &= check((two_good if p == 0 else above_one) and out.get('quasiparticle') and same.energy == house.energy
                    and abs(root.energy - level) < abs(house.energy - level) and resid < ROUNDING_TOL
                    and d_z < Z_DIFFERENCE_TOL,
                    f'{name} orbital {p}, level {-HARTREE_TO_EV * level:.2f} eV: the root at '
                    f'{-HARTREE_TO_EV * root.energy:.2f} eV, Z {root.weight:.3f}, not the house rule\'s at '
                    f'{-HARTREE_TO_EV * house.energy:.2f} eV, Z {house.weight:.3f}', f'{resid:.1e} Ha, {d_z:.1e}')
    return ok


def run():
    warnings.simplefilter('ignore')
    t0 = time.time()
    ok = True
    cases = molecules()
    for f in (check_response, check_cycle1, check_pole_form):
        print(f.__name__)
        ok &= f(cases)
    print('check_folded_vertex, check_sigma, check_pole_list_basis, check_chi')
    ok &= check_folded_vertex(cases['H4/STO-3G'], 'H4/STO-3G')
    for name, c2 in cases.items():
        ok &= check_sigma(c2, name)
    ok &= check_pole_list_basis()
    ok &= check_chi(cases['H4/STO-3G'], 'H4/STO-3G')
    print('check_diagonal, check_paired_root, check_compressed_root')
    ok &= check_diagonal(cases)
    ok &= check_paired_root()
    ok &= check_compressed_root()
    ok &= check_near_triple(cases)
    for f in (check_root_rule, check_complex_line, check_spin, check_backend_vertex, check_backend_density,
              check_oracle):
        print(f.__name__)
        ok &= f()
    print(f'{time.time() - t0:.1f} s')
    print('ALL PASSED' if ok else 'FAILURES DETECTED')
    return ok


def test_hedin_closed_forms_cycle2():
    assert run()


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
