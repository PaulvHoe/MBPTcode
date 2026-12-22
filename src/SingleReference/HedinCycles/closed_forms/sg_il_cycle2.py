"""SG-I/L's cycle 2 from (HF) at T = 0 in closed form (milestone 2): Sigma^(2) and chi^(2) as finite pole sums.

The derivation is ~/Documents/Soft mode GW/hedin_closed_forms_2026-12/m2_dev/derivation_m2.pdf (DERIVATION_NOTES.md
beside it), in the notation of Bruneval and Foerster's G3W2 paper (JCTC 20, 3218 (2024)) with the normalization of the
notes' Eq. B4, so that the equal-time L^(1) is the density response. This module evaluates its residues on the
backend's start and factors.

Symbols. The start is (HF), closed shell or spin orbitals, real orbitals. e_p are its levels, mu its chemical
potential, i, j, k, l occupied and a, b, c, d virtual orbitals, p, q, r, s, t, u any, and S, T and V label TDHF
excitations. F^Q (N_aux, n, n) are the Coulomb factors of the responses times sqrt(lambda), with lambda the coupling
(1 for the physical system, any complex number for the lambda-Taylor coefficients of H(lambda) = f + lambda (H - f),
whose (HF) start keeps its levels and orbitals), (pq|rs) = sum_Q F^Q_pq F^Q_rs and s the factor of a closed loop (2 in
spatial orbitals, 1 in spin orbitals).

- The start's kernel: (K rho)_pq = sum_rs [s (pq|rs) - (pr|qs)] rho_rs.
- TDHF: excitations S with energies Omega_S and amplitudes X^S_ia, Y^S_ia, X^T X - Y^T Y = 1 (bilinear). rho+_S has
  the (a, i) elements X^S_ia and the (i, a) elements Y^S_ia, rho-_S the same with X and Y swapped,
  kappa^S = K rho+_S, kappa~^S = K rho-_S and (pq|S) = sum_ia (pq|ia) (X + Y)^S_ia. For a one-body matrix g,
  <S|g> = sum_ia X^S_ia g_ai + Y^S_ia g_ia, and <S~|g> the same with X and Y swapped.
- L^(1) is cycle 1's four-point particle-hole propagator, the TDHF one: L^(1) = L^(0) + L^(0) K L^(1) with L^(0) the
  start's. An end g is a one-body matrix (n, n) that closes L^(1) at its outer pair: the Coulomb end (pt|..) of a pair
  pt, a Coulomb factor F^Q, or one of the matrices gamma+-_T, gamma0_(pr) and gamma_2 that the derivative of L^(1)
  with respect to the line leaves (below). L^(1) closed with g at the transferred frequency w and taken at equal time
  at its inner pair is the density matrix drho[g](w), and Gamma[g] the vertex it gives:
      drho[g](w) = sum_S [rho+_S <S|g> / (w - Omega_S) - rho-_S <S~|g> / (w + Omega_S)],   Gamma[g](w) = g + K drho[g](w).
- Cycle 1 upfolded: one satellite (r, S) per orbital r and excitation S, at D_(rS) = e_r - Omega_S for an occupied
  r and e_r + Omega_S for a virtual r, coupled by Cb_(u,(rS)) = (ur|S) and C_((rS),q) = kappa^S_rq (occupied r) or
  kappa~^S_rq (virtual r), the derivation's C-bar and C. H1 = [[diag e, Cb], [C, diag D]] has N1 = n (1 + n_S) rows,
  eigenvalues E_m, right and left eigenvectors R_m and L_m (L^T R = 1), and G^(1)(z) = P (z - H1)^-1 P, P the first n
  rows. f_m = 1 for Re E_m < mu and 0 above. H1 is not symmetric (Sigma^(1) from (HF) has negative residues), and
  some E_m come in complex conjugate pairs far from mu (H2O/6-31G at -73, -54 and +44 eV, |Im| up to 3.7e-3 Ha).
  Every formula below holds for them with f_m from Re E_m, the T = 0 limit of the Fermi function at a complex E_m
  that the backend's Matsubara sums carry, and Sigma^(2) then has complex poles in conjugate pairs (`paired_root`).
- J(z) = [1, (z - D)^-1 C] (N1, n) is the incoming leg and Jout(z) = [1, (z - D)^-1 Cb^T] the outgoing one.

The vertex of cycle 2 (derivation, "Cycle 2 of SG-I/L"). Cycle 1's self-energy differentiated with respect to the
line G^(0), along the three-point line G^(0) Gamma[g] G^(0), is R^(1)[g] = R_a + R_b + R_c: R_a = K drho the static HF
rung, R_b the change of the line inside Sigma^(1)_c and R_c the change of L^(1) inside it. With the end itself,
Jout(z + w)^T H(w) J(z) = g + R^(1)[g](z, w), where H(w) is the upfolded vertex of the end g (the derivation's H-hat,
"The folded form"), by blocks (class Blocks):
- PP: Gamma[g] (the end and part a),
- PQ, QP and QQ: the changes of Cb, C and D (parts b and c), with the pieces of the second-order density matrix
  D+-_T = rho2_d[drho, rho+-_T], gamma+-_T = J_n([Gamma, rho+-_T] + [kappa^T or kappa~^T, drho]) + K D+-_T and
  gamma0_(pr) = J_n [(pr|..), drho], where rho2_d is the occupied-occupied and virtual-virtual part of the
  second-order density matrix and J_n is +1 on the (a, i) elements and -1 on the (i, a) ones. Terms with two bosons
  in flight carry the explicit factors 1 / (w -+ (Omega_V + Omega_T)).

H(w) = H_inf + sum_nu H_nu / (w - w_nu) with w_nu in {+-Omega_S, +-(Omega_V + Omega_T)} (pole_blocks).

Sigma^(2) - Sigma^(0) = [Sigma_HF[G^(1)] - Sigma_HF[G^(0)]] + Sigma^(2)_c, the first with the full factors (B_hf) on
G^(1)'s density, whose Hermitian part is taken as the backend's Line.density takes it, and

    Sigma^(2)_c(z) = sum_Q sum_m [F^Q R_m]_p {-f_m L_m^T K^Q_inf J(z) + sum_nu (f_m - h_nu) / (z - E_m + w_nu)
                                                L_m^T K^Q_nu J(z)}_q,

with K^Q = H[F^Q], the upfolded vertex of the end F^Q, without its bare PP block (that is Sigma_x's) and h_nu = 1 for
Re w_nu < 0. Its poles are the family F1 at E_m - w_nu (f_m != h_nu) and the family F3 at the satellites D_k.
Sigma^(2)_c has no static part. The density response is the bubble of the upfolded line with the vertex H,

    chi^(2)_PQ(w) = s sum_(m, n) (f_n - f_m) / (w - E_m + E_n) [sum_ab F^P_ba R_m,a L_n,b] [L_m^T H^Q(w) R_n],

with poles at E_m - E_n and at the w_nu. Confluent cases (two poles of a partial fraction within
CLOSED_FORMS_CONFLUENT_GAP: Omega_S = Omega_V + Omega_T, E_m - w_nu = D_k, E_m - E_n = w_nu) raise ConfluentPoles, the
double poles they need not being carried here, whatever the weight of the pair. The one-orbital path
(`sigma_c_diagonal`) keeps the pairs of E_m - w_nu = D_k whole instead.

Cost. N1 = n (1 + n_S), F1 holds up to N1 (n_S + n_S (n_S + 1) / 2) poles and F3 n n_S, chi^(2) about N1^2 / 2 bubble
poles. The full residue matrices are meant for small systems (tests, the dimer, H2, H4, LiH, He).
"""
import threading

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from src.Base.numerics.constants import (CLOSED_FORMS_CHUNK_MB, CLOSED_FORMS_COMPRESS_MIN, CLOSED_FORMS_COMPRESS_NODES,
                                         CLOSED_FORMS_COMPRESS_RATIO, CLOSED_FORMS_COMPRESS_TOL,
                                         CLOSED_FORMS_COMPRESS_WINDOW, CLOSED_FORMS_CONFLUENT_GAP,
                                         CLOSED_FORMS_FORK_BLOCKS, CLOSED_FORMS_PAIR_DISTANCE, CLOSED_FORMS_POLE_MERGE,
                                         CLOSED_FORMS_RANK_TOL, CLOSED_FORMS_REAL_TOL, CLOSED_FORMS_SCAN_INTERVALS,
                                         CLOSED_FORMS_SCAN_NODES, HEDIN_QP_WINDOW, QP_WINDOW_Z_MIN)
from src.Base.utils.parallel.processes import fork_available, fork_ranges, shared_zeros
from src.Base.utils.parallel.threads import blas_single_threaded
from src.SingleReference.HedinCycles.closed_forms.casida import UnstableStart
from src.SingleReference.HedinCycles.closed_forms.poles import PoleSum
from src.SingleReference.HedinCycles.closed_forms.realaxis import Root, diagonal
from src.SingleReference.HedinCycles.closed_forms.start import Start
from src.Solvers.qp_equation import select_qp_root, solve_qp_equation_poles


class ConfluentPoles(ValueError):
    """Two poles of one of the derivation's partial fractions lie within CLOSED_FORMS_CONFLUENT_GAP."""


def gap_check(gaps, what):
    """Raise ConfluentPoles when two poles of a partial fraction lie closer than CLOSED_FORMS_CONFLUENT_GAP: gaps holds
    their distances (Ha) and what names the pair in the message. SG-Gamma/W's cycle 2 (sg_gw_cycle2) makes the same
    check."""
    gaps = np.asarray(gaps)
    if gaps.size and np.abs(gaps).min() < CLOSED_FORMS_CONFLUENT_GAP:
        raise ConfluentPoles(f'{what}: two poles {np.abs(gaps).min():.2e} Ha apart (confluent case, not carried)')


def _bilinear_normalize(vecs, what):
    """Columns scaled to u^T u = 1, refused when they are not bilinearly orthogonal (degenerate eigenvalues of a
    complex symmetric matrix)."""
    vecs = vecs / np.sqrt(np.sum(vecs * vecs, axis=0))[None, :]
    off = np.abs(vecs.T @ vecs - np.eye(vecs.shape[1])).max(initial=0.0)
    if off > 1e-8:
        raise ValueError(f'{what}: the eigenvectors are not bilinearly orthogonal ({off:.1e}), a degenerate spectrum '
                         f'at complex coupling is not supported')
    return vecs


def casida_from_matrices(A, Bm):
    """(Omega, X + Y, X - Y) of the Casida problem with A and B (n_ov, n_ov), ascending in Re Omega, X^T X - Y^T Y = 1.
    Real matrices: the Hermitian form (A - B)^(1/2) (A + B) (A - B)^(1/2) as casida.casida_t0, raising UnstableStart.
    Complex symmetric ones (complex coupling): the same form continued with the bilinear product."""
    if not (np.iscomplexobj(A) or np.iscomplexobj(Bm)):
        ev, vecs = np.linalg.eigh(A - Bm)
        if ev.min() <= 0:
            raise UnstableStart(f'A - B has the eigenvalue {ev.min():.3e}')
        sq, isq = (vecs * np.sqrt(ev)) @ vecs.T, (vecs / np.sqrt(ev)) @ vecs.T
        om2, Z = np.linalg.eigh(sq @ (A + Bm) @ sq)
        if om2.min() <= 0:
            raise UnstableStart(f'the start has the squared excitation energy {om2.min():.3e}')
    else:
        ev, vecs = np.linalg.eig(A - Bm)
        vecs = _bilinear_normalize(vecs, 'A - B')
        sq, isq = (vecs * np.sqrt(ev)) @ vecs.T, (vecs / np.sqrt(ev)) @ vecs.T
        om2, Z = np.linalg.eig(sq @ (A + Bm) @ sq)
        Z = _bilinear_normalize(Z, 'the Casida problem')
        order = np.argsort(om2.real)
        om2, Z = om2[order], Z[:, order]
    om = np.sqrt(om2)
    return om, (sq @ Z) / np.sqrt(om)[None, :], (isq @ Z) * np.sqrt(om)[None, :]


class PairedPoleSum(PoleSum):
    """A 1 x 1 PoleSum plus pair terms A_j / ((z - a_j)(z - b_j)) of two poles too close for partial fractions
    (`SGILCycle2.sigma_c_diagonal`). Calling it adds the pair terms. `element` and the realaxis tools see the simple
    poles only, which is right for the residue counts: a pair term has no residue of its own in the limit a = b."""

    def __init__(self, static, poles, residues, pairs):
        super().__init__(static, poles, residues)
        self.pairs = tuple(np.asarray(x, dtype=complex).reshape(-1) for x in pairs)

    def __call__(self, z):
        z = np.asarray(z, dtype=complex)
        a, b, A = self.pairs
        extra = (A / ((z[..., None] - a) * (z[..., None] - b))).sum(axis=-1)
        return super().__call__(z) + extra[..., None, None]


class _AxisEquation:
    """F(w) = w - level - S_real(w) - S_c(w) and F'(w) on real points w: S_real the real poles' sum and S_c the smooth
    part (the complex poles and the pair terms kept whole), real on the real axis."""

    BLOCK = 2 ** 21                                                                 # elements per block of points

    def __init__(self, level, zr, rr, zc, rc, pairs):
        self.level, self.zr, self.rr, self.zc, self.rc = level, zr, rr, zc, rc
        self.pa, self.pb, self.pA = pairs

    def __call__(self, w):
        w = np.atleast_1d(np.asarray(w, dtype=float))
        F, dF = np.empty(w.shape), np.empty(w.shape)
        rows = max(1, self.BLOCK // max(len(self.zr) + len(self.zc) + len(self.pA), 1))
        for i in range(0, len(w), rows):
            x = w[i:i + rows, None]
            d = 1.0 / (x - self.zr)
            t = self.rr * d
            s, ds = t.sum(axis=1), (t * d).sum(axis=1)
            dc = 1.0 / (x - self.zc)
            tc = self.rc * dc
            s, ds = s + tc.sum(axis=1).real, ds + (tc * dc).sum(axis=1).real
            if len(self.pA):
                da, db = 1.0 / (x - self.pa), 1.0 / (x - self.pb)
                g = self.pA * da * db
                s, ds = s + g.sum(axis=1).real, ds + (g * (da + db)).sum(axis=1).real
            F[i:i + rows] = w[i:i + rows] - self.level - s
            dF[i:i + rows] = 1.0 + ds
        return F, dF


def _interval(points, w):
    """(lo, hi): the neighbours of w among the points, -inf or inf beyond them."""
    s = np.sort(points)
    k = np.searchsorted(s, w)
    return (s[k - 1] if k > 0 else -np.inf), (s[k] if k < len(s) else np.inf)


def _local_newton(eq, w, lo, hi):
    """(root, Z) by Newton's method on F from w, or None where a step leaves (lo, hi) or 50 steps do not settle."""
    for _ in range(50):
        F, dF = eq(w)
        step = F[0] / dF[0]
        w = w - step
        if not lo < w < hi:
            return None
        if abs(step) <= 1e-14 * max(1.0, abs(w)):
            return w, 1.0 / eq(w)[1][0]
    return None


def _brackets(eq, a, b, Fa, Fb, dFa, dFb):
    """The brackets of the roots of F between the neighbouring points a < b: a sign change, or a turn of F toward
    zero (F' against F's sign at a and with it at b) whose extremum crosses zero, split there."""
    if np.sign(Fa) != np.sign(Fb):
        return [(a, b)]
    sign = np.sign(Fa)
    if not (np.sign(dFa) == -sign and np.sign(dFb) == sign):
        return []
    turn = minimize_scalar(lambda x: sign * eq(x)[0][0], bounds=(a, b), method='bounded',
                           options=dict(xatol=1e-14 * max(1.0, abs(a))))
    if np.sign(eq(turn.x)[0][0]) == sign:
        return []
    return [(a, turn.x), (turn.x, b)]


def _scan(eq, singular, center, window=HEDIN_QP_WINDOW):
    """[(root, Z)] of F in the intervals between the singular points within window of center, at most
    CLOSED_FORMS_SCAN_INTERVALS on each side of it. Each interval is sampled at CLOSED_FORMS_SCAN_NODES Chebyshev
    points and at relative distances 1e-10 to 1e-3 from each singular end (a root close to a pole), and each bracket
    is refined by brentq."""
    s = np.unique(singular[np.abs(singular - center) < window])
    k, cap = int(np.searchsorted(s, center)), CLOSED_FORMS_SCAN_INTERVALS
    edges = np.concatenate([[center - window] if k <= cap else [], s[max(0, k - cap):k + cap],
                            [center + window] if k + cap >= len(s) else []])
    nodes = CLOSED_FORMS_SCAN_NODES
    near = np.array([1e-10, 1e-8, 1e-6, 1e-4, 1e-3])
    t = np.unique(np.concatenate([near, (1.0 - np.cos(np.pi * np.arange(1, nodes + 1) / (nodes + 1))) / 2,
                                  1.0 - near]))
    roots = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        x = np.unique(lo + (hi - lo) * t)
        x = x[(x > lo) & (x < hi)]                                      # points that round onto an end are dropped
        if len(x) < 2:
            continue
        F, dF = eq(x)
        roots.extend(x[F == 0.0])
        for j in range(len(x) - 1):
            if F[j] == 0.0 or F[j + 1] == 0.0 or not np.isfinite(F[j:j + 2]).all():
                continue
            for a, b in _brackets(eq, x[j], x[j + 1], F[j], F[j + 1], dF[j], dF[j + 1]):
                roots.append(brentq(lambda y: eq(y)[0][0], a, b, xtol=1e-15, rtol=4 * np.finfo(float).eps))
    return [(w, 1.0 / eq(w)[1][0]) for w in roots]


def _gauss_rule(x, w, q):
    """(nodes, weights) of the q-point Gauss rule of the measure sum_i w_i delta(x - x_i), w_i > 0: Lanczos with full
    reorthogonalization on x scaled to [-1, 1], started from sqrt(w / sum w), then the eigenpairs of the Jacobi
    matrix. The measure itself when it has at most q points."""
    if len(x) <= q:
        return x, w
    c, h = 0.5 * (x.max() + x.min()), max(0.5 * (x.max() - x.min()), 1e-300)
    t, total = (x - c) / h, w.sum()
    V, alpha, beta = [np.sqrt(w / total)], [], []
    prev, b = np.zeros_like(t), 0.0
    for k in range(q):
        u = t * V[-1] - b * prev
        a = V[-1] @ u
        u = u - a * V[-1]
        for v in V:
            u = u - (v @ u) * v
        alpha.append(a)
        b = np.linalg.norm(u)
        if k == q - 1 or b < 1e-13:
            break
        beta.append(b)
        prev = V[-1]
        V.append(u / b)
    m = len(alpha)
    J = np.diag(alpha) + np.diag(beta[:m - 1], 1) + np.diag(beta[:m - 1], -1)
    th, U = np.linalg.eigh(J)
    return c + h * th, total * U[0] ** 2


def compress_far(z, r, center, window=CLOSED_FORMS_COMPRESS_WINDOW, ratio=CLOSED_FORMS_COMPRESS_RATIO,
                 nodes=CLOSED_FORMS_COMPRESS_NODES):
    """(z', r'): the real poles z with residues r of either sign, those within window (Ha) of center kept and the
    farther ones replaced. These are grouped per side of center, per sign of r and per geometric bin (d, ratio d] of the
    distance d from center, starting at d = window, and a bin of more than `nodes` poles becomes the Gauss rule of that
    many nodes of its |r| (`_gauss_rule`), with the bin's sign. Seen from a point w within window / 2 of center, a bin's
    sum is smooth on the bin, which the rule reproduces to rounding (the constants registry, CLOSED_FORMS_COMPRESS_*)."""
    d = z - center
    keep = np.abs(d) <= window
    out_z, out_r = [z[keep]], [r[keep]]
    for side in (1.0, -1.0):
        far = side * d > window
        top = np.abs(d[far]).max(initial=window)
        lo = window
        while lo < top:
            sel = far & (side * d > lo) & (side * d <= lo * ratio)
            for sign in (1.0, -1.0):
                s = sel & (sign * r > 0)
                if s.any():
                    x, w = _gauss_rule(z[s], sign * r[s], nodes)
                    out_z.append(x)
                    out_r.append(sign * w)
            lo *= ratio
    return np.concatenate(out_z), np.concatenate(out_r)


def _above_one(found, z_max):
    """Index of the root of largest Z in (1, z_max] among found [(w, Z)], the first of equal ones, or None."""
    ok = [k for k, (_, Z) in enumerate(found) if np.isfinite(Z) and 1.0 < Z <= z_max]
    return max(ok, key=lambda k: found[k][1]) if ok else None


def paired_root(p, e_p, sigma, scan=False, out=None, compress=None, window=CLOSED_FORMS_COMPRESS_WINDOW,
                z_max=1.0):
    """The Root of w = e_p + sigma(w), sigma the pp element of a self-energy difference as a 1 x 1 PairedPoleSum
    (`SGILCycle2.sigma_diagonal`). out (a dict) receives the branch: 'plain', 'local' or 'scan'.

    Pair terms. A pair term A / ((w - a)(w - b)) with both poles real goes in as its partial fractions, A / (a - b) at a
    and -A / (a - b) at b, where these stay within the largest simple residue. Its poles then join the simple poles
    they coincide with (a pole of F1 and a satellite of F3), and the list is the full residue path's pp element. A
    stiffer pair, or one with a complex pole, stays whole in the smooth part below. On the panel every pair is of the
    first kind (PH3/6-31G's largest |A / (a - b)|, 1.1e-3 Ha^2, is about 1 % of its largest residue).

    The list goes through `realaxis.diagonal` (poles closer than CLOSED_FORMS_POLE_MERGE merged, rounding residues
    dropped). A pole whose imaginary part exceeds half CLOSED_FORMS_POLE_MERGE is complex: its conjugate was not merged
    with it, and the two add a real function on the real axis. A real pole with a complex residue leaves no root (NaN,
    the pole in Root.complex_poles).

    'plain': without a smooth part, the real poles go to `solve_qp_equation_poles`, the root of largest weight Z among
    all roots (as `realaxis.qp_root`), and that root is final. The smooth part S_c (the complex poles and the stiff
    pairs) is real and finite on the real axis away from its singular points, the real parts of its poles within
    CLOSED_FORMS_PAIR_DISTANCE of the axis. With a smooth part:
    - The search of every interval runs on the real poles with those singular points added as real poles (a complex
      pole's real part with the real part of its residue, which its conjugate doubles, and a stiff pair's ends with
      its partial fractions), the landscape of the whole equation F(w) = w - level - S_real(w) - S_c(w) away from them.
    - 'local': Newton's method on F moves that root within its interval between the real poles and the singular
      points, with Z = 1 / F'(w) = 1 / (1 - S_real'(w) - S_c'(w)).
    - 'scan': F on the intervals between those points within HEDIN_QP_WINDOW of that root, at most
      CLOSED_FORMS_SCAN_INTERVALS on each side (`_scan`). A sign change of F between two sampled points, or a turn of F
      toward zero that crosses it, brackets a root, refined by brentq.
    The root of largest Z in (0, 1] (`select_qp_root`) among the local root and the scan's is kept. scan=True leaves
    the local root out (a check of the scan). The scan costs about 2 CLOSED_FORMS_SCAN_INTERVALS (CLOSED_FORMS_SCAN_NODES
    + 40) evaluations of the pole sum, 6 s for 7.5e5 poles. It does not see two roots closer together than the points
    of their interval, nor a root beyond the intervals it scans, where the search on the added poles stands for it.
    A stiff pair within CLOSED_FORMS_PAIR_DISTANCE of the root raises ConfluentPoles, and so does no root at all when
    stiff pairs are present. Without them no root at all raises RuntimeError. Root.complex_poles lists the complex
    poles beside a finite root.

    Compression. With more than CLOSED_FORMS_COMPRESS_MIN real poles (compress=None), or always (compress=True), the
    search above runs on `compress_far`'s list about the level, the poles within `window` (Ha) of it kept exact. Its
    root, if it lies within window / 2 of the level, is polished by Newton's method on the whole equation inside its
    interval between the whole list's real poles and singular points, and kept when the polish moves it by at most
    CLOSED_FORMS_COMPRESS_TOL with Z in (0, z_max]. Otherwise the search runs again on the whole list. out receives
    'compressed' (the numbers of real poles before and after) or 'fallback' (why the whole list was searched).
    compress=False searches the whole list at once.

    Weights above one. z_max = 1, the default, is the house rule above (`quasiparticle_weight`), which presumes a
    self-energy with positive residues, where no root has Z > 1. A self-energy with negative residues (CB-B2's, whose
    two ends differ) can carry its quasiparticle root at Z > 1, and that rule then rejects it and keeps a satellite
    (NaF/6-31G's HOMO, 2026-12-21: the root at Z 1.205 left for one at Z 0.106, 20.5 eV away). With z_max > 1
    (CLOSED_FORMS_Z_MAX for CB-B2) a house rule's root with Z below QP_WINDOW_Z_MIN (or none) is taken for the satellite
    it is, and the intervals within HEDIN_QP_WINDOW of the level are scanned too (`_scan`): the root of largest Z in
    (1, z_max] among all found replaces it. Without one, and wherever the house rule's root carries at least that
    weight, the house rule's root stands, bit for bit. out['z_above_one'] tells whether the root kept has Z > 1.
    The cap keeps out the two roots of a near-tangency of F, whose weights have opposite signs and grow without bound,
    but not a milder one: LiCl/6-31G has a pair at Z 1.244 and -1.228, 0.46 Ha below the level, beside its quasiparticle
    at Z 0.935 (2026-12-22), which is why a good root is never given up for one above one."""
    out = {} if out is None else out
    pa, pb, pA = sigma.pairs
    s0, z0, r0 = sigma.element(0)
    real_ends = ((np.abs(pa.imag) <= CLOSED_FORMS_REAL_TOL) & (np.abs(pb.imag) <= CLOSED_FORMS_REAL_TOL)
                 & (pa != pb))
    R = np.divide(pA, pa - pb, out=np.zeros_like(pA), where=real_ends)
    mild = real_ends & (np.abs(R) <= np.abs(r0).max(initial=0.0))
    whole = PoleSum(np.array([[s0]]), np.concatenate([z0, pa[mild], pb[mild]]),
                    np.concatenate([r0, R[mild], -R[mild]])[:, None, None])
    s0, z, r = diagonal(whole, 0)
    level = float(e_p + s0.real)
    cx = np.abs(z.imag) > 0.5 * CLOSED_FORMS_POLE_MERGE
    bad = ~cx & (np.abs(r.imag) > CLOSED_FORMS_REAL_TOL)
    if bad.any() or abs(s0.imag) > CLOSED_FORMS_REAL_TOL:
        return Root(p, float('nan'), float('nan'), level, z[bad])
    zr, rr, zc, rc = z[~cx].real, r[~cx].real, z[cx], r[cx]
    sa, sb, sA = pa[~mild], pb[~mild], pA[~mild]
    smooth = bool(len(zc) or len(sA))
    singular = extra_z = extra_r = np.zeros(0)
    if smooth:
        # the singular points of the smooth part, added to the search as real poles
        near = np.abs(zc.imag) < CLOSED_FORMS_PAIR_DISTANCE
        split = sa != sb
        Rs = np.divide(sA, sa - sb, out=np.zeros_like(sA), where=split)
        keep_a = np.abs(sa.imag) < CLOSED_FORMS_PAIR_DISTANCE
        keep_b = np.abs(sb.imag) < CLOSED_FORMS_PAIR_DISTANCE
        singular = np.concatenate([zc[near].real, sa[keep_a].real, sb[keep_b].real])
        extra_r = np.concatenate([rc[near].real, Rs[keep_a & split].real, -Rs[keep_b & split].real])
        extra_z = np.concatenate([zc[near].real, sa[keep_a & split].real, sb[keep_b & split].real])

    def search(zs, rs):
        """(w, Z, branch) on the real poles zs with residues rs, the smooth part whole."""
        if not smooth:
            w, Z = solve_qp_equation_poles(rs, zs, level)
            if z_max > 1.0 and not Z >= QP_WINDOW_Z_MIN:
                above = _scan(_AxisEquation(level, zs, rs, zc, rc, (sa, sb, sA)), zs, level)
                i = _above_one(above, z_max)
                if i is not None:
                    return float(above[i][0]), float(above[i][1]), 'scan'
            return float(w), float(Z), 'plain'
        w0, _ = solve_qp_equation_poles(np.concatenate([rs, extra_r]), np.concatenate([zs, extra_z]), level)
        if not np.isfinite(w0):
            return float('nan'), float('nan'), 'plain'
        eq = _AxisEquation(level, zs, rs, zc, rc, (sa, sb, sA))
        points = np.concatenate([zs, singular])
        found = [] if scan else [got for got in [_local_newton(eq, w0, *_interval(points, w0))] if got is not None]
        local = len(found)
        found += _scan(eq, points, w0)
        i = select_qp_root([w for w, _ in found], [Z for _, Z in found])
        if z_max > 1.0 and (i is None or found[i][1] < QP_WINDOW_Z_MIN):
            found += _scan(eq, points, level)
            above = _above_one(found, z_max)
            i = i if above is None else above
        if i is None:
            message = f'orbital {p}: no root of weight in (0, {z_max:g}] of the whole equation about {w0:.6f} Ha'
            if len(sA):
                raise ConfluentPoles(message + ', with pair terms of near-confluent poles in its smooth part')
            raise RuntimeError(message)
        w, Z = found[i]
        return float(w), float(Z), 'local' if i < local else 'scan'

    got = None
    if (len(zr) > CLOSED_FORMS_COMPRESS_MIN) if compress is None else bool(compress):
        zr_c, rr_c = compress_far(zr, rr, level, window)
        why = 'nothing to compress'
        if len(zr_c) < len(zr):
            try:
                wc, Zc, branch = search(zr_c, rr_c)
            except (RuntimeError, ConfluentPoles) as err:
                wc, why = float('nan'), f'the compressed search failed: {err}'
            if np.isfinite(wc) and abs(wc - level) <= 0.5 * window:
                eq = _AxisEquation(level, zr, rr, zc, rc, (sa, sb, sA))
                polished = _local_newton(eq, wc, *_interval(np.concatenate([zr, singular]), wc))
                if (polished is not None and abs(polished[0] - wc) <= CLOSED_FORMS_COMPRESS_TOL
                        and 0.0 < polished[1] <= z_max):
                    got = (float(polished[0]), float(polished[1]), branch)
                    out['compressed'] = (len(zr), len(zr_c))
                else:
                    why = f'the polish on the whole sum moved or lost the root at {wc:.6f} Ha'
            elif np.isfinite(wc):
                why = f'the compressed root {wc:.6f} Ha lies beyond window / 2 of the level'
            elif why == 'nothing to compress':
                why = 'the compressed search found no root'
        if got is None:
            out['fallback'] = why
    w, Z, out['branch'] = got if got is not None else search(zr, rr)
    if z_max > 1.0:
        out['z_above_one'] = bool(np.isfinite(Z) and Z > 1.0)
    if not np.isfinite(w):
        return Root(p, float('nan'), float('nan'), level, zc)
    gap = np.abs(np.concatenate([sa, sb]) - w).min(initial=np.inf)
    if gap < CLOSED_FORMS_PAIR_DISTANCE:
        raise ConfluentPoles(f'orbital {p}: a pair term of near-confluent poles lies {gap:.2e} Ha from the root')
    return Root(p, float(w), float(Z), level, zc)


def chunks(items, item_bytes, mb):
    """Consecutive pieces of items (an index array, or a count for range(items)) of about mb MB at item_bytes bytes an
    item, at least one item a piece (the cost note's lever L3, CLOSED_FORMS_CHUNK_MB)."""
    items = np.arange(items) if np.ndim(items) == 0 else np.asarray(items)
    step = max(1, int(mb * 1e6 // max(item_bytes, 1)))
    return [items[i:i + step] for i in range(0, len(items), step)]


def selection_size(sel):
    """The number of items that an index array, or a slice with start and stop, selects."""
    return sel.stop - sel.start if isinstance(sel, slice) else len(sel)


def selection_part(sel, positions):
    """The items at the consecutive positions `positions` (a piece of chunks) of an index array or of a slice, again a
    slice for a slice, so that arrays indexed with it stay views."""
    if isinstance(sel, slice):
        return slice(sel.start + int(positions[0]), sel.start + int(positions[-1]) + 1)
    return sel[positions]


_IN_WORKER = False                      # True in a forked worker of each_task, which never forks again


def forking(workers, count):
    """Whether each_task forks for `count` tasks: more than one worker for them, the main thread, a platform that forks,
    and not inside a forked worker already."""
    return (min(workers, count) > 1 and fork_available() and not _IN_WORKER
            and threading.current_thread() is threading.main_thread())


def task_array(forked, shape, dtype=complex):
    """A zero array for the results of each_task's tasks: in shared memory where they run forked (forking)."""
    return (shared_zeros if forked else np.zeros)(shape, dtype=dtype)


def _as_worker(run):
    def child(i0, i1):
        global _IN_WORKER
        _IN_WORKER = True
        run(i0, i1)
    return child


def each_task(fn, count, workers=1, name=None):
    """fn(i) for i in range(count) (the cost note's lever L2): in order here, or, where forking(workers, count), over
    that many processes forked from this one, each on a contiguous range of the tasks in order with BLAS at one thread
    under them (processes.fork_ranges, whose RuntimeError carries a failed child's traceback and names its tasks by
    name(i)). fn returns nothing and writes into arrays from task_array. The children read the parent's arrays (R and
    L, say) without copying them, and each task is the same arithmetic either way, so the workers give the serial
    numbers bitwise where the serial loop runs BLAS at one thread too."""
    if forking(workers, count):
        with blas_single_threaded(min_threads=1):
            fork_ranges(_as_worker(lambda i0, i1: [fn(i) for i in range(i0, i1)]), count, min(workers, count),
                        name=name)
        return
    for i in range(count):
        fn(i)


def near_pairs(Em, D, w, gap=None):
    """The (i, k), in the row-major order of np.nonzero, where |D_k - Em_i + w| < gap by the arithmetic of the dense
    test np.abs(D[None, :] - Em[:, None] + w) < gap, found through the real parts of D sorted (a pair within gap is
    within gap in its real part, here searched within twice that). gap is CLOSED_FORMS_CONFLUENT_GAP as the module
    holds it at the call (a test may raise it) when None."""
    gap = CLOSED_FORMS_CONFLUENT_GAP if gap is None else gap
    order = np.argsort(D.real, kind='stable')
    x = (Em - w).real
    lo = np.searchsorted(D.real[order], x - 2 * gap, side='left')
    hi = np.searchsorted(D.real[order], x + 2 * gap, side='right')
    cnt = hi - lo
    total = int(cnt.sum())
    if not total:
        return np.zeros(0, dtype=int), np.zeros(0, dtype=int)
    i = np.repeat(np.arange(len(Em)), cnt)
    k = order[np.repeat(lo, cnt) + np.arange(total) - np.repeat(np.cumsum(cnt) - cnt, cnt)]
    keep = np.abs(D[k] - Em[i] + w) < gap
    i, k = i[keep], k[keep]
    first = np.lexsort((k, i))
    return i[first], k[first]


class Blocks:
    """The upfolded vertex H of k ends by blocks (any may be None for zero):
    pp (k, n, n), pq (k, n, n, n_S) [p, r, S] in the column (r, S), qp (k, n, n_S, n) [r, S, q] in the row (r, S),
    line (k, n, n): the QQ part delta_SS' line_rr' between two occupied or two virtual r, r',
    boson (k, 2, n_S, n_S): the QQ part delta_rr' boson[side(r), S, S'], side 0 for occupied r and 1 for virtual r."""

    FIELDS = ('pp', 'pq', 'qp', 'line', 'boson')

    def __init__(self, n, nS, nocc, pp=None, pq=None, qp=None, line=None, boson=None):
        self.n, self.nS, self.nocc = n, nS, nocc
        self.pp, self.pq, self.qp, self.line, self.boson = pp, pq, qp, line, boson

    @property
    def N1(self):
        return self.n * (1 + self.nS)

    def _new(self, **parts):
        return Blocks(self.n, self.nS, self.nocc, **parts)

    def __add__(self, other):
        out = {}
        for name in self.FIELDS:
            a, b = getattr(self, name), getattr(other, name)
            out[name] = a if b is None else (b if a is None else a + b)
        return self._new(**out)

    def scaled(self, c):
        """The blocks times c, a number or an array over the ends (k,)."""
        c = np.asarray(c)
        out = {}
        for name in self.FIELDS:
            a = getattr(self, name)
            out[name] = None if a is None else a * c.reshape(c.shape + (1,) * (a.ndim - c.ndim))
        return self._new(**out)

    def _side_mask(self):
        hole = np.arange(self.n) < self.nocc
        return (hole[:, None] == hole[None, :]).astype(float)

    def _boson_rows(self):
        """boson expanded to (k, n, n_S, n_S) over the orbital r of the satellite."""
        hole = np.arange(self.n) < self.nocc
        return np.where(hole[None, :, None, None], self.boson[:, 0][:, None], self.boson[:, 1][:, None])

    def dense(self):
        """H as (k, N1, N1)."""
        n, nS = self.n, self.nS
        k = next(getattr(self, f).shape[0] for f in self.FIELDS if getattr(self, f) is not None)
        out = np.zeros((k, self.N1, self.N1), dtype=complex)
        if self.pp is not None:
            out[:, :n, :n] += self.pp
        if self.pq is not None:
            out[:, :n, n:] += self.pq.reshape(k, n, n * nS)
        if self.qp is not None:
            out[:, n:, :n] += self.qp.reshape(k, n * nS, n)
        qq = np.zeros((k, n, nS, n, nS), dtype=complex)
        if self.line is not None:
            qq += np.einsum('xrs,ST->xrSsT', self.line * self._side_mask(), np.eye(nS))
        if self.boson is not None:
            qq += np.einsum('rs,xrST->xrSsT', np.eye(n), self._boson_rows())
        out[:, n:, n:] += qq.reshape(k, n * nS, n * nS)
        return out

    def left(self, L):
        """L^T H (k, a, N1) for L (N1, a), by blocks.

        The boson block is one matrix per side, so its term is one matrix product per end and side over the rows (r, a)
        of that side (the cost note's lever L1), without the expansion over r (`_boson_rows`), which numpy's einsum
        could only run off BLAS (its batch index r is shared by both operands). The terms are added into one array."""
        n, nS, nocc = self.n, self.nS, self.nocc
        LP, LQ = L[:n], L[n:].reshape(n, nS, -1)
        a = L.shape[1]
        k = next(getattr(self, f).shape[0] for f in self.FIELDS if getattr(self, f) is not None)
        out = np.zeros((k, a, self.N1), dtype=complex)
        outP, outQ = out[:, :, :n], out[:, :, n:].reshape(k, a, n, nS)                # views into out
        if self.pp is not None:
            outP += np.einsum('pa,xpq->xaq', LP, self.pp, optimize=True)
        if self.qp is not None:
            outP += np.einsum('rSa,xrSq->xaq', LQ, self.qp, optimize=True)
        if self.pq is not None:
            outQ += np.einsum('pa,xprS->xarS', LP, self.pq, optimize=True)
        if self.line is not None:
            outQ += np.einsum('rSa,xrs->xasS', LQ, self.line * self._side_mask(), optimize=True)
        if self.boson is not None:
            for side, rows in ((0, slice(0, nocc)), (1, slice(nocc, n))):
                X = LQ[rows].transpose(0, 2, 1).reshape(-1, nS)                         # rows (r, a), columns S
                if not X.size:
                    continue
                for x in range(k):
                    outQ[x, :, rows, :] += (X @ self.boson[x, side]).reshape(-1, a, nS).transpose(1, 0, 2)
        return out

    def ends(self, sel):
        """The blocks of the ends sel (an index array or a slice) alone."""
        return self._new(**{name: None if getattr(self, name) is None else getattr(self, name)[sel]
                            for name in self.FIELDS})

    def left_sum(self, W):
        """sum_x W[:, x]^T H_x (N1,) for W (N1, k), one column per end x: left's diagonal in (x, a), summed."""
        n, nS, nocc = self.n, self.nS, self.nocc
        WP, WQ = W[:n], W[n:].reshape(n, nS, -1)
        out = np.zeros(self.N1, dtype=complex)
        outP, outQ = out[:n], out[n:].reshape(n, nS)                                    # views into out
        if self.pp is not None:
            outP += np.einsum('px,xpq->q', WP, self.pp, optimize=True)
        if self.qp is not None:
            outP += np.einsum('rSx,xrSq->q', WQ, self.qp, optimize=True)
        if self.pq is not None:
            outQ += np.einsum('px,xprS->rS', WP, self.pq, optimize=True)
        if self.line is not None:
            outQ += np.einsum('rSx,xrs->sS', WQ, self.line * self._side_mask(), optimize=True)
        if self.boson is not None:
            for side, rows in ((0, slice(0, nocc)), (1, slice(nocc, n))):
                outQ[rows] += np.einsum('rSx,xST->rT', WQ[rows], self.boson[:, side], optimize=True)
        return out

    def sandwich(self, L, R):
        """L^T H R (k, a, b) for L (N1, a) and R (N1, b)."""
        return self.left(L) @ R


class SGILCycle2:
    """SG-I/L's cycle 2 from an (HF) Start at T = 0 and coupling lambda (module docstring)."""

    #: forked workers and the chunk size in MB (levers L2 and L3), here for a subclass that builds itself without
    #: this __init__ (CBB2Cycle2)
    workers, chunk_mb = 1, CLOSED_FORMS_CHUNK_MB

    def __init__(self, start, coupling=1.0, workers=1):
        if start.kind != 'HF':
            raise ValueError(f"SGILCycle2 takes an (HF) start, got {start.kind!r}")
        self.start, self.coupling = start, coupling
        self.workers, self.chunk_mb = workers, CLOSED_FORMS_CHUNK_MB
        lam = coupling
        root = np.sqrt(complex(lam)) if (np.iscomplexobj(lam) or lam < 0) else np.sqrt(lam)
        self.F = root * start.B
        self.F_hf = root * start.B_hf
        n, nocc, s = start.N, start.nocc, start.spin
        self.n, self.nocc, self.s = n, nocc, s
        o, v = np.arange(nocc), np.arange(nocc, n)
        self.o, self.v = o, v
        self.e, self.mu = start.e, start.mu
        self.eri = lam * start.eri()
        self.Kmat = (s * self.eri - self.eri.transpose(0, 2, 1, 3)).reshape(n * n, n * n)
        self._tdhf()
        self._upfold()

    @classmethod
    def from_backend(cls, alg, coupling=1.0):
        """Cycle 2 on a backend's own start and factors."""
        return cls(Start.from_backend(alg), coupling)

    # ------------------------------------------------------------------------------------------- TDHF
    def _tdhf(self):
        n, o, v, s, eri, e = self.n, self.o, self.v, self.s, self.eri, self.e
        no, nv = len(o), len(v)
        J = eri[np.ix_(o, v, o, v)].reshape(no * nv, no * nv)                      # (ia|jb)
        Xab = eri[np.ix_(o, o, v, v)].transpose(0, 2, 1, 3).reshape(no * nv, no * nv)  # (ij|ab)
        Xib = eri[np.ix_(o, v, o, v)].transpose(0, 3, 2, 1).reshape(no * nv, no * nv)  # (ib|ja)
        D = (e[v][None, :] - e[o][:, None]).ravel()
        self.A = np.diag(D) + s * J - Xab
        self.Bm = s * J - Xib
        om, XpY, XmY = casida_from_matrices(self.A, self.Bm)
        self.Om = om
        self.X = ((XpY + XmY) / 2).T.reshape(-1, no, nv)
        self.Y = ((XpY - XmY) / 2).T.reshape(-1, no, nv)
        nS = len(om)
        self.nS = nS
        dt = np.result_type(self.X, float)
        rp, rm = np.zeros((nS, n, n), dtype=dt), np.zeros((nS, n, n), dtype=dt)
        rp[:, v[:, None], o[None, :]] = self.X.transpose(0, 2, 1)
        rp[:, o[:, None], v[None, :]] = self.Y
        rm[:, v[:, None], o[None, :]] = self.Y.transpose(0, 2, 1)
        rm[:, o[:, None], v[None, :]] = self.X
        self.rho_plus, self.rho_minus = rp, rm
        self.kap, self.kapt = self.K(rp), self.K(rm)
        self.tS = np.einsum('pqia,Sia->Spq', eri[:, :, o][:, :, :, v], self.X + self.Y)

    def K(self, rho):
        """The start's kernel on one-body matrices (..., n, n)."""
        rho = np.asarray(rho)
        return (rho.reshape(-1, self.n ** 2) @ self.Kmat.T).reshape(rho.shape)

    def proj(self, g):
        """(<V|g>, <V~|g>) for one-body matrices g (..., n, n): (..., n_S) each."""
        o, v = self.o, self.v
        gai = np.swapaxes(g[..., v[:, None], o[None, :]], -1, -2)
        gia = g[..., o[:, None], v[None, :]]
        p = np.einsum('Via,...ia->...V', self.X, gai) + np.einsum('Via,...ia->...V', self.Y, gia)
        pt = np.einsum('Via,...ia->...V', self.Y, gai) + np.einsum('Via,...ia->...V', self.X, gia)
        return p, pt

    def drho(self, g, w):
        """drho[g](w), L^(1) closed with the ends g (..., n, n) and taken at equal time, by the TDHF poles."""
        cp, cm = self.proj(np.asarray(g))
        return (np.einsum('...S,Spq->...pq', cp / (w - self.Om), self.rho_plus)
                - np.einsum('...S,Spq->...pq', cm / (w + self.Om), self.rho_minus))

    def drho_eom(self, g, w):
        """drho[g](w) by the linear response equations, a second code path."""
        g = np.asarray(g)
        shape = g.shape
        gf = g.reshape(-1, self.n, self.n)
        o, v = self.o, self.v
        no, nv = len(o), len(v)
        Mw = np.block([[self.A - w * np.eye(no * nv), self.Bm], [self.Bm, self.A + w * np.eye(no * nv)]])
        rhs = -np.concatenate([np.swapaxes(gf[:, v[:, None], o[None, :]], 1, 2).reshape(len(gf), -1),
                               gf[:, o[:, None], v[None, :]].reshape(len(gf), -1)], axis=1).T
        sol = np.linalg.solve(Mw, rhs).T
        out = np.zeros((len(gf), self.n, self.n), dtype=complex)
        out[:, v[:, None], o[None, :]] = sol[:, :no * nv].reshape(-1, no, nv).transpose(0, 2, 1)
        out[:, o[:, None], v[None, :]] = sol[:, no * nv:].reshape(-1, no, nv)
        return out.reshape(shape)

    def rho2_d(self, dA, dB):
        """The occupied-occupied and virtual-virtual part of the second-order density matrix of two first-order
        ones."""
        o, v = self.o, self.v
        out = np.zeros(np.broadcast_shapes(np.shape(dA), np.shape(dB)), dtype=complex)
        out[..., o[:, None], o[None, :]] = -(dA[..., o, :][..., :, v] @ dB[..., v, :][..., :, o]
                                             + dB[..., o, :][..., :, v] @ dA[..., v, :][..., :, o])
        out[..., v[:, None], v[None, :]] = (dA[..., v, :][..., :, o] @ dB[..., o, :][..., :, v]
                                            + dB[..., v, :][..., :, o] @ dA[..., o, :][..., :, v])
        return out

    def Jn(self, S):
        """+1 on the (a, i) elements, -1 on the (i, a) ones, zero elsewhere."""
        o, v = self.o, self.v
        out = np.zeros_like(S)
        out[..., v[:, None], o[None, :]] = S[..., v[:, None], o[None, :]]
        out[..., o[:, None], v[None, :]] = -S[..., o[:, None], v[None, :]]
        return out

    def rho2_eom(self, gA, wA, gB, wB):
        """The second-order density matrix rho_2 of the ends gA at wA and gB at wB, by the EOM (a second code path):
        rho2_d plus drho[gamma_2] at wA + wB."""
        dA, dB = self.drho_eom(gA, wA), self.drho_eom(gB, wB)
        GA, GB = gA + self.K(dA), gB + self.K(dB)
        g2 = self.Jn(GA @ dB - dB @ GA + GB @ dA - dA @ GB) + self.K(self.rho2_d(dA, dB))
        return self.rho2_d(dA, dB) + self.drho_eom(g2, wA + wB)

    # -------------------------------------------------------------------------------------- cycle 1
    def _upfold(self):
        n, nS, e, Om = self.n, self.nS, self.e, self.Om
        hole = np.arange(n) < self.nocc
        self.hole = hole
        self.D = np.where(hole[:, None], e[:, None] - Om[None, :], e[:, None] + Om[None, :]).ravel()
        self.Cb = self.tS.transpose(1, 2, 0).reshape(n, n * nS)
        self.C = np.where(hole[:, None, None], self.kap.transpose(1, 0, 2),
                          self.kapt.transpose(1, 0, 2)).reshape(n * nS, n)
        N1 = n * (1 + nS)
        self.N1 = N1
        H = np.zeros((N1, N1), dtype=np.result_type(self.Cb, self.C, float))
        H[:n, :n] = np.diag(e)
        H[:n, n:], H[n:, :n] = self.Cb, self.C
        H[n:, n:] = np.diag(self.D)
        self.H1 = H
        E, R = np.linalg.eig(H)
        order = np.argsort(E.real)
        E, R = E[order], R[:, order]
        # complex conjugate pairs (Sigma^(1)'s negative residues allow them) keep the T = 0 occupation of their real
        # part, the limit of the Fermi function at complex E. A pole whose real part is at mu has none
        gap_check(E.real - self.mu, 'a pole of G^(1) at the chemical potential')
        self.n_complex = int(np.sum(np.abs(E.imag) > CLOSED_FORMS_REAL_TOL))
        self.E, self.R = E, R
        self.L = np.linalg.inv(R).T
        self.f = (E.real < self.mu).astype(float)
        size = np.abs(R[:n]).max(axis=0)
        self.bright = size > CLOSED_FORMS_RANK_TOL * size.max()

    def sigma1(self):
        """Delta Sigma^(1) = Vd (z - D)^-1 V as a PoleSum, the cycle-1 self-energy of the upfolded form."""
        res = self.Cb.T[:, :, None] * self.C[:, None, :]
        return PoleSum(np.zeros((self.n, self.n)), self.D, res)

    def line1(self):
        """G^(1) as a PoleSum: residues R_m L_m^T on the first n rows at E_m."""
        n = self.n
        return PoleSum(np.zeros((n, n)), self.E, np.einsum('pm,qm->mpq', self.R[:n], self.L[:n]))

    def density1(self, hermitian=True):
        """G^(1)'s density at T = 0, rho_pq = sum_(f_m = 1) R_m,p L_m,q, its Hermitian part as the backend's
        Line.density takes it (hermitian=True), or as it stands."""
        n = self.n
        occ = self.f.astype(bool)
        rho = self.R[:n, occ] @ self.L[:n, occ].T
        return 0.5 * (rho + rho.T) if hermitian else rho

    def sigma_hf_change(self, hermitian=True):
        """Sigma_HF[G^(1)] - Sigma_HF[G^(0)] on the full factors, as the backend's sigma_h and sigma_x take it."""
        n = self.n
        drho = self.density1(hermitian) - np.diag((np.arange(n) < self.nocc).astype(float))
        B = self.F_hf
        hart = self.s * np.einsum('Ppq,P->pq', B, np.einsum('Psr,rs->P', B, drho))
        return hart - (B @ drho @ B).sum(axis=0)

    def J(self, z):
        """The incoming leg J(z) (N1, n)."""
        return np.vstack([np.eye(self.n), self.C / (z - self.D)[:, None]])

    def Jout(self, z):
        """The outgoing leg Jout(z) (N1, n), with Jout(z)^T = G^(1)(z)^-1 P (z - H1)^-1."""
        return np.vstack([np.eye(self.n), self.Cb.T / (z - self.D)[:, None]])

    # --------------------------------------------------------------------- the upfolded vertex H
    def _u0_coefficients(self, Dr):
        """P0[x, u, r, S] = <S|gamma0_(ur)> and P0t with <S~|.>, gamma0_(ur) = J_n [(ur|..), Dr_x], through the
        matrices Z^S[Dr] with <S|J_n [M, Dr]> = sum_st M_st Z^S_st."""
        n, o, v = self.n, self.o, self.v
        k = Dr.shape[0]

        def zmat(X, Y):
            Z = np.zeros((k, self.nS, n, n), dtype=complex)
            Z[:, :, v, :] += np.einsum('Sia,xsi->xSas', X, Dr[:, :, o])
            Z[:, :, :, o] -= np.einsum('Sia,xas->xSsi', X, Dr[:, v, :])
            Z[:, :, o, :] -= np.einsum('Sia,xsa->xSis', Y, Dr[:, :, v])
            Z[:, :, :, v] += np.einsum('Sia,xis->xSsa', Y, Dr[:, o, :])
            return Z
        eri = self.eri.reshape(n * n, n * n)
        out = []
        for Z in (zmat(self.X, self.Y), zmat(self.Y, self.X)):
            out.append((eri @ Z.reshape(k * self.nS, n * n).T).reshape(n, n, k, self.nS).transpose(2, 0, 1, 3))
        return out

    def _linear(self, Dr, W, parts):
        """The blocks linear in (Dr, W) without the two-boson factors, and the coefficients (Pm, Ppt) [x, T, V] =
        (<V|gamma-_T>, <V~|gamma+_T>) that the two-boson terms carry. parts: a subset of 'pp' (the PP block W), 'b' and
        'c' (derivation section 5)."""
        n, nS, o, v = self.n, self.nS, self.o, self.v
        k = Dr.shape[0]
        out = Blocks(n, nS, self.nocc)
        if 'pp' in parts:
            out.pp = W.copy()
        pq = np.zeros((k, n, n, nS), dtype=complex)
        qp = np.zeros((k, n, nS, n), dtype=complex)
        Pm = Ppt = None
        if 'b' in parts:
            pq[:, :, o, :] += np.einsum('Suc,xci->xuiS', self.tS[:, :, v], Dr[:, v][:, :, o])
            pq[:, :, v, :] -= np.einsum('Sui,xia->xuaS', self.tS[:, :, o], Dr[:, o][:, :, v])
            qp[:, o, :, :] += np.einsum('xic,Scq->xiSq', Dr[:, o][:, :, v], self.kap[:, v, :])
            qp[:, v, :, :] -= np.einsum('xai,Siq->xaSq', Dr[:, v][:, :, o], self.kapt[:, o, :])
            out.line = W.copy()
        if 'c' in parts:
            Drx, Wx = Dr[:, None], W[:, None]
            rp, rm = self.rho_plus[None], self.rho_minus[None]
            Dp, Dm = self.rho2_d(Drx, rp), self.rho2_d(Drx, rm)
            KDp, KDm = self.K(Dp), self.K(Dm)
            gp = self.Jn(Wx @ rp - rp @ Wx + self.kap[None] @ Drx - Drx @ self.kap[None]) + KDp
            gm = self.Jn(Wx @ rm - rm @ Wx + self.kapt[None] @ Drx - Drx @ self.kapt[None]) + KDm
            Pp, Ppt = self.proj(gp)
            Pm, Pmt = self.proj(gm)
            qp[:, o, :, :] += KDp[:, :, o, :].transpose(0, 2, 1, 3)
            qp[:, v, :, :] += KDm[:, :, v, :].transpose(0, 2, 1, 3)
            P0, P0t = self._u0_coefficients(Dr)
            pq[:, :, o, :] += P0[:, :, o, :]
            pq[:, :, v, :] += P0t[:, :, v, :]
            out.boson = np.stack([-Pp, Pmt], axis=1)
        if 'b' in parts or 'c' in parts:
            out.pq, out.qp = pq, qp
        return out, Pm, Ppt

    def _two_boson(self, Pm, Ppt, fp, fm):
        """The two-boson terms of H for the coefficients Pm, Ppt [x, T, V] and the factors fp[V, T] of
        1 / (w - Omega_V - Omega_T) and fm[V, T] of 1 / (w + Omega_V + Omega_T) (either pair may be None)."""
        n, nS, o, v = self.n, self.nS, self.o, self.v
        k = (Pm if Pm is not None else Ppt).shape[0]
        pq = np.zeros((k, n, n, nS), dtype=complex)
        qp = np.zeros((k, n, nS, n), dtype=complex)
        if Pm is not None:
            qp[:, v, :, :] += np.einsum('Vrq,xSV,VS->xrSq', self.kap[:, v, :], Pm, fp, optimize=True)
            pq[:, :, o, :] += np.einsum('Tur,xTS,ST->xurS', self.tS[:, :, o], Pm, fp, optimize=True)
        if Ppt is not None:
            qp[:, o, :, :] -= np.einsum('Vrq,xSV,VS->xrSq', self.kapt[:, o, :], Ppt, fm, optimize=True)
            pq[:, :, v, :] -= np.einsum('Tur,xTS,ST->xurS', self.tS[:, :, v], Ppt, fm, optimize=True)
        return Blocks(n, nS, self.nocc, pq=pq, qp=qp)

    def blocks_at(self, g, w, parts=('pp', 'b', 'c')):
        """H(w), the upfolded vertex of the ends g (k, n, n) at the transferred frequency w, as Blocks."""
        g = np.asarray(g)
        Dr = self.drho(g, w)
        W = g + self.K(Dr)
        out, Pm, Ppt = self._linear(Dr, W, parts)
        if 'c' in parts:
            a = self.Om[:, None] + self.Om[None, :]
            out = out + self._two_boson(Pm, Ppt, 1.0 / (w - a), 1.0 / (w + a))
        return out

    def vertex_at(self, g, z, w, parts=('a', 'b', 'c')):
        """R^(1)[g](z, w) by parts: a dict over the parts asked, each (k, len(z), n, n), g the ends (k, n, n), z an
        array of fermion points and w one transferred frequency. Part a is K drho, b and c the folded
        Jout(z + w)^T H_part(w) J(z)."""
        g = np.asarray(g)
        z = np.atleast_1d(z)
        out = {}
        if 'a' in parts:
            out['a'] = np.repeat(self.K(self.drho(g, w))[:, None], len(z), axis=1)
        for part in ('b', 'c'):
            if part in parts:
                H = self.blocks_at(g, w, (part,))
                out[part] = np.stack([H.sandwich(self.Jout(zz + w), self.J(zz)) for zz in z], axis=1)
        return out

    def pole_blocks(self, g, parts=('pp', 'b', 'c')):
        """H for the ends g in pole form: (H_inf, [(w_nu, H_nu, label)]), labels ('S+', S), ('S-', S),
        ('2+', V, T) and ('2-', V, T) (V <= T). Raises ConfluentPoles where Omega_S = Omega_V + Omega_T."""
        g = np.asarray(g)
        k, nS, n, Om = g.shape[0], self.nS, self.n, self.Om
        cp, cm = self.proj(g)                                                       # (k, S)
        zero = np.zeros_like(g, dtype=complex)
        Dr = np.concatenate([zero[None], np.einsum('xS,Spq->Sxpq', cp, self.rho_plus),
                             -np.einsum('xS,Spq->Sxpq', cm, self.rho_minus)])
        W = np.concatenate([g[None].astype(complex), np.einsum('xS,Spq->Sxpq', cp, self.kap),
                            -np.einsum('xS,Spq->Sxpq', cm, self.kapt)])
        lin, Pm, Ppt = self._linear(Dr.reshape(-1, n, n), W.reshape(-1, n, n), parts)
        npart = 2 * nS + 1

        def piece(blocks, j):
            fields = {f: None if getattr(blocks, f) is None else getattr(blocks, f).reshape((npart, k) +
                      getattr(blocks, f).shape[1:])[j] for f in Blocks.FIELDS}
            return Blocks(n, nS, self.nocc, **fields)
        H_inf = piece(lin, 0)
        poles = []
        a = Om[:, None] + Om[None, :]
        if 'c' in parts:
            gap_check([Om[S] - a for S in range(nS)], 'Omega_S against Omega_V + Omega_T')
            Pm = Pm.reshape(npart, k, nS, nS)
            Ppt = Ppt.reshape(npart, k, nS, nS)
        for S in range(nS):
            for sign, j in ((1, 1 + S), (-1, 1 + nS + S)):
                H = piece(lin, j)
                if 'c' in parts:
                    H = H + self._two_boson(Pm[j], Ppt[j], 1.0 / (sign * Om[S] - a), 1.0 / (sign * Om[S] + a))
                poles.append((sign * Om[S], H, ('S+' if sign > 0 else 'S-', S)))
        if 'c' in parts:
            # the coefficients at the two-boson poles: Pm at w = a_VT and Ppt at w = -a_VT
            wp = 1.0 / (a[None] - Om[:, None, None])                                # [S, V, T] 1 / (a_VT - Omega_S)
            wm = 1.0 / (a[None] + Om[:, None, None])
            Pm_at = Pm[0] + np.einsum('SVT,SxTV->xTV', wp, Pm[1:1 + nS]) + np.einsum('SVT,SxTV->xTV', wm, Pm[1 + nS:])
            Ppt_at = (Ppt[0] - np.einsum('SVT,SxTV->xTV', wm, Ppt[1:1 + nS])
                      - np.einsum('SVT,SxTV->xTV', wp, Ppt[1 + nS:]))
            for V in range(nS):
                for T in range(V, nS):
                    mask = np.zeros((nS, nS))
                    mask[V, T] = mask[T, V] = 1.0
                    poles.append((a[V, T], self._two_boson(Pm_at, None, mask, None), ('2+', V, T)))
                    poles.append((-a[V, T], self._two_boson(None, Ppt_at, None, mask), ('2-', V, T)))
        return H_inf, poles

    def blocks_from_poles(self, H_inf, poles, w):
        """H(w) = H_inf + sum_nu H_nu / (w - w_nu) from pole_blocks' output (a check of the pole form)."""
        out = H_inf
        for w_nu, H, _ in poles:
            out = out + H.scaled(1.0 / (w - w_nu))
        return out

    # ------------------------------------------------------------------------------ the self-energy
    def sigma_c(self, return_counts=False):
        """Sigma^(2)_c as a PoleSum (module docstring): F1 at E_m - w_nu, F3 at D_k. The two halves of each partial
        fraction share one denominator, D_k - (E_m - w_nu) from the poles as listed (as SGGWCycle2.sigma_c)."""
        n, E, f, R, L = self.n, self.E, self.f, self.R, self.L
        F = self.F
        FR = np.einsum('xpt,tm->xpm', F, R[:n])
        H_inf, poles = self.pole_blocks(F)
        H_inf.pp = None                                     # the bare PP block is Sigma_x's
        pos, res = [], []
        acc = np.zeros((n * self.nS, n), dtype=complex)    # F3: [k, p]
        Y = H_inf.left(L)                                   # (x, m, N1)
        acc += np.einsum('xpm,m,xmk->kp', FR, -f, Y[:, :, n:], optimize=True)
        for w_nu, H, _ in poles:
            h_nu = float(w_nu.real < 0)
            Y = H.left(L)
            c = f - h_nu
            ms = np.flatnonzero((c != 0) & self.bright)
            if not len(ms):
                continue
            # F1 at z = E_m - w_nu and F3 at the D_k share one denominator, D_k - z, taken from the poles as listed, so
            # that the two halves of each partial fraction cancel to rounding where E_m - w_nu nears a satellite. Two
            # copies rounded apart (D_k - E_m + w_nu and z - D_k) left H4/STO-3G 2.3e-12 off as the factors' basis fell
            z = E[ms] - w_nu
            den = self.D[None, :] - z[:, None]
            gap_check(den, 'E_m - w_nu against a satellite D_k')
            YQd = Y[:, ms, n:] / den[None]                                        # [x, m, k]
            acc += np.einsum('xpm,m,xmk->kp', FR[:, :, ms], c[ms], YQd, optimize=True)
            Z = Y[:, ms, :n] - np.einsum('xmk,kq->xmq', YQd, self.C, optimize=True)
            pos.append(z)
            res.append(c[ms, None, None] * np.einsum('xpm,xmq->mpq', FR[:, :, ms], Z, optimize=True))
        nF1 = sum(len(p) for p in pos)
        pos.append(self.D)
        res.append(acc[:, :, None] * self.C[:, None, :])
        out = PoleSum(np.zeros((n, n)), np.concatenate(pos), np.concatenate(res))
        if return_counts:
            return out, {'F1': nF1, 'F3': len(self.D), 'boson poles': len(poles)}
        return out

    def sigma_c_at(self, z, H_inf=None, poles=None):
        """Sigma^(2)_c at the points z by the body form of the derivation (one sum over m and nu at each z, J(z)
        kept whole): a second evaluation of sigma_c's pole list. (len(z), n, n)."""
        n, f, R, L = self.n, self.f, self.R, self.L
        if H_inf is None:
            H_inf, poles = self.pole_blocks(self.F)
            H_inf.pp = None
        FR = np.einsum('xpt,tm->xpm', self.F, R[:n])
        LK = [(None, H_inf.left(L))] + [(w_nu, H.left(L)) for w_nu, H, _ in poles]
        out = []
        for zz in np.atleast_1d(z):
            body = -f[None, :, None] * LK[0][1]
            for w_nu, Y in LK[1:]:
                body = body + ((f - float(w_nu.real < 0)) / (zz - self.E + w_nu))[None, :, None] * Y
            out.append(np.einsum('xpm,xmb,bq->pq', FR, body, self.J(zz), optimize=True))
        return np.array(out)

    def sigma(self, hermitian=True):
        """Sigma^(2) - Sigma^(0) as a PoleSum: the HF change on G^(1)'s density plus Sigma^(2)_c."""
        sc = self.sigma_c()
        return PoleSum(self.sigma_hf_change(hermitian), sc.poles, sc.residues)

    # ------------------------------------------------------------------- one orbital (the IP panel)
    def sigma_c_diagonal(self, p, return_counts=False):
        """The pp element of Sigma^(2)_c as (poles, residues), without the full residue matrices.

        sigma_c's Coulomb factors F^Q enter only through sum_Q [F^Q R_m]_p H[F^Q] = H[g_m], H being linear in its
        end, with the end g_m = sum_t R_t,m (pt|..), so the n Coulomb ends (pt|..) replace the N_aux factors. The
        pieces of H at the poles +-Omega_S are rank one in the end (a multiple <S|g> or <S~|g> of the piece of
        rho+-_S), and the two-boson poles touch only the satellites of V and T, whose rows and columns are summed in
        closed form here. Same poles and residues as
        sigma_c's pp element, except where a pole E_m - w_nu lies within CLOSED_FORMS_CONFLUENT_GAP of a satellite
        D_k: sigma_c refuses that pair, and this path keeps it whole as a pair term A / ((z - a)(z - b)), a = E_m -
        w_nu and b = D_k, out of both pole families. On the panel such pairs are accidental coincidences in the
        satellite region (H2O/6-31G: 9.4e-7 Ha apart at +117 eV).

        Returns (poles, residues, pairs) with pairs = (a, b, A), and the counts as a fourth item if asked."""
        n, nS, N1, E, f, R, L = self.n, self.nS, self.N1, self.E, self.f, self.R, self.L
        o, v, Om, D = self.o, self.v, self.Om, self.D
        Rn = R[:n]
        Cp = self.C.reshape(n, nS, n)[:, :, p]                                     # [r, S] = V_((rS), p)
        ends = self.eri[p].astype(complex)                                          # [t] = (pt|..)
        cp, cm = self.proj(ends)                                                    # (t, S)
        pos, res = [], []
        pairs = ([], [], [])                                                        # (a, b, A) of the pair terms
        acc = np.zeros(n * nS, dtype=complex)                                       # F3 coefficients [k]
        # H_inf: the ends with Dr = 0, its bare PP block left out (Sigma_x's). Its part sum_tm R_tm (-f_m) [L_m^T
        # H_inf,t]_k takes the sum over the poles m first, W = L diag(-f) R_n^T (N1, n), one column per end t, and
        # builds the blocks a chunk of ends at a time (the cost note's lever L3)
        Wf = L @ (Rn.T * -f[:, None])
        Pm0, Ppt0 = [], []
        for ts in chunks(n, self.end_bytes(), self.chunk_mb):
            lin0, Pm, Ppt = self._linear(np.zeros_like(ends[ts]), ends[ts], ('b', 'c'))
            acc += lin0.left_sum(Wf[:, ts])[n:]
            Pm0.append(Pm)
            Ppt0.append(Ppt)
        Pm0, Ppt0 = np.concatenate(Pm0), np.concatenate(Ppt0)
        # the poles at +-Omega_S: unit pieces (Dr, W) = (rho+_S, kappa^S) and (rho-_S, kappa~^S), j = S and n_S + S,
        # taken S by S, '+' before '-' (the order js), in CLOSED_FORMS_FORK_BLOCKS blocks of contiguous pieces, each
        # block's F3 sums in a row of its own (lever L2), the blocks of the pieces built a chunk of pieces at a time and
        # their left products taken a chunk of poles m at a time (lever L3)
        Dr_u = np.concatenate([self.rho_plus, self.rho_minus]).astype(complex)
        W_u = np.concatenate([self.kap, self.kapt]).astype(complex)
        a = Om[:, None] + Om[None, :]
        gap_check([Om[S] - a for S in range(nS)], 'Omega_S against Omega_V + Omega_T')
        js = np.stack([np.arange(nS), nS + np.arange(nS)], axis=1).ravel()
        w_u = np.concatenate([Om, -Om])                                             # [j] = w_nu
        coef_u = np.concatenate([cp, -cm], axis=1)                                  # [t, j]
        sets = {}                                                                   # [w_nu < 0] = (c, the poles m)
        for neg in (False, True):
            c = f - float(neg)
            sets[neg] = (c, np.flatnonzero((c != 0) & self.bright))
        sizes = np.array([len(sets[bool(w_u[j].real < 0)][1]) for j in js])
        offs = np.concatenate([[0], np.cumsum(sizes)])
        # the pairs E_m - w_nu = D_k within CLOSED_FORMS_CONFLUENT_GAP, found here and closed after the blocks
        near_at = {}
        for q, j in enumerate(js):
            ms = sets[bool(w_u[j].real < 0)][1]
            i, k = near_pairs(E[ms], D, w_u[j])
            if len(i):
                near_at[q] = (i, k)
        blocks = np.array_split(np.arange(len(js)), min(len(js), CLOSED_FORMS_FORK_BLOCKS))
        forked = forking(self.workers, len(blocks))
        res_u = task_array(forked, int(offs[-1]))
        acc_b = task_array(forked, (len(blocks), n * nS))
        Pmu = task_array(forked, (2 * nS, nS, nS))
        Pptu = task_array(forked, (2 * nS, nS, nS))

        def unit_block(b):
            for piece in chunks(blocks[b], self.end_bytes(), self.chunk_mb):      # positions q in js
                jj = js[piece]
                lin, Pm, Ppt = self._linear(Dr_u[jj], W_u[jj], ('pp', 'b', 'c'))
                Pmu[jj], Pptu[jj] = Pm, Ppt
                for i, (q, j) in enumerate(zip(piece, jj)):
                    w_nu = w_u[j]
                    c, ms_all = sets[bool(w_nu.real < 0)]
                    if not len(ms_all):
                        continue
                    H = lin.ends(slice(i, i + 1)) + self._two_boson(Pm[i:i + 1], Ppt[i:i + 1], 1.0 / (w_nu - a),
                                                                    1.0 / (w_nu + a))
                    for at in chunks(len(ms_all), 96 * N1, self.chunk_mb):         # positions in ms_all
                        ms = ms_all[at]
                        Y = H.left(L[:, ms])[0]                                     # (m, N1)
                        wt = c[ms] * (coef_u[:, j] @ Rn[:, ms])
                        den = D[None, :] - E[ms, None] + w_nu
                        YQ = Y[:, n:]
                        far = ~(np.abs(den) < CLOSED_FORMS_CONFLUENT_GAP)
                        YQd = np.divide(YQ, den, out=np.zeros_like(YQ), where=far)
                        acc_b[b] += np.einsum('m,mk->k', wt, YQd)
                        res_u[offs[q] + at] = wt * (Y[:, p] - YQd @ self.C[:, p])

        each_task(unit_block, len(blocks), self.workers, name=lambda b: f'the unit poles of block {b}')
        for j in js:
            ms = sets[bool(w_u[j].real < 0)][1]
            if len(ms):
                pos.append(E[ms] - w_u[j])
        res.append(np.array(res_u))
        for row in acc_b:
            acc += row
        nF1 = int(offs[-1])
        for q in sorted(near_at):
            j = js[q]
            i, k = near_at[q]
            w_nu = w_u[j]
            c, ms_all = sets[bool(w_nu.real < 0)]
            rows = np.unique(i)
            lin, Pm, Ppt = self._linear(Dr_u[j:j + 1], W_u[j:j + 1], ('pp', 'b', 'c'))
            H = lin + self._two_boson(Pm, Ppt, 1.0 / (w_nu - a), 1.0 / (w_nu + a))
            Y = H.left(L[:, ms_all[rows]])[0]
            ms = ms_all[i]
            wt = c[ms] * (coef_u[:, j] @ Rn[:, ms])
            pairs[0].append(E[ms] - w_nu)
            pairs[1].append(D[k])
            pairs[2].append(wt * Y[np.searchsorted(rows, i), n + k] * self.C[k, p])
        # the two-boson poles at +-(Omega_V + Omega_T), V <= T: their coefficients at the pole (pole_blocks)
        wp = 1.0 / (a[None] - Om[:, None, None])                                    # [S, V, T]
        wm = 1.0 / (a[None] + Om[:, None, None])
        Pm_at = (Pm0 + np.einsum('SVT,xS,STV->xTV', wp, cp, Pmu[:nS], optimize=True)
                 - np.einsum('SVT,xS,STV->xTV', wm, cm, Pmu[nS:], optimize=True))
        Ppt_at = (Ppt0 - np.einsum('SVT,xS,STV->xTV', wm, cp, Pptu[:nS], optimize=True)
                  + np.einsum('SVT,xS,STV->xTV', wp, cm, Pptu[nS:], optimize=True))
        LQ = L[n:].reshape(n, nS, N1)
        iu = np.triu_indices(nS)
        accQ = np.zeros((n, nS), dtype=complex)
        for sign, rows, kap, Pat in ((1, o, self.kap, Pm_at), (-1, v, self.kapt, Ppt_at)):
            # '+' (Pm, occupied satellites, kappa of the virtual rows) and '-' (Ppt, the other sides)
            c = f - float(sign < 0)
            ms_all = np.flatnonzero((c != 0) & self.bright)
            if not len(ms_all):
                continue
            other = v if sign > 0 else o
            # in chunks of the poles m (lever L3): about ten (m, n_S, n_S) and (m, r, n_S) arrays at a time
            for ms in chunks(ms_all, 16 * (10 * nS * nS + 4 * len(rows) * nS), self.chunk_mb):
                C = np.einsum('xm,xTV->mTV', Rn[:, ms], Pat, optimize=True)             # [m, T, V]
                A = np.einsum('rTm,Vr->mVT', LQ[other][:, :, ms], kap[:, other, p], optimize=True)
                den = E[ms, None, None] - sign * Om[None, None, :] - self.e[rows][None, :, None]   # [m, r, T]
                Gr = np.einsum('um,Tur->mrT', L[:n, ms], self.tS[:, :, rows], optimize=True)   # (m, r, T)
                near = np.abs(den) < CLOSED_FORMS_CONFLUENT_GAP
                if near.any():
                    # the pair of E_m -+ (Omega_V + Omega_T) and D_(r, V) = e_r -+ Omega_V, for every V
                    mi, ri, T = np.nonzero(near)
                    pairs[0].append((E[ms[mi], None] - sign * a[:, T].T).ravel())
                    pairs[1].append((self.e[rows][ri, None] - sign * Om[None, :]).ravel())
                    pairs[2].append((sign * c[ms[mi], None] * C[mi, T, :] * Gr[mi, ri, T][:, None]
                                     * Cp[rows][ri, :]).ravel())
                Gd = np.divide(Gr, den, out=np.zeros_like(Gr), where=~near)
                B = np.einsum('mrT,rV->mTV', Gd, Cp[rows], optimize=True)
                Q = C * (A.transpose(0, 2, 1) + B)
                pair = Q + Q.transpose(0, 2, 1) - np.einsum('mV,VT->mVT', np.einsum('mVV->mV', Q), np.eye(nS))
                pos.append((E[ms, None] - sign * a[iu][None, :]).ravel())
                res.append((sign * c[ms, None] * pair[:, iu[0], iu[1]]).ravel())
                nF1 += len(ms) * len(iu[0])
                accQ[rows] -= sign * np.einsum('m,mTS,mrT->rS', c[ms], C, Gd, optimize=True)
        acc += accQ.ravel()
        pos.append(D)
        res.append(acc * self.C[:, p])
        pos, res = np.concatenate(pos), np.concatenate(res)
        pairs = tuple(np.concatenate(x) if x else np.zeros(0, dtype=complex) for x in pairs)
        if return_counts:
            return pos, res, pairs, {'F1': nF1, 'F3': len(D), 'pairs': len(pairs[0])}
        return pos, res, pairs

    def sigma_diagonal(self, p, hermitian=True):
        """(Sigma^(2) - Sigma^(0))_pp as a 1 x 1 PairedPoleSum: the HF change on G^(1)'s density plus
        sigma_c_diagonal."""
        pos, res, pairs = self.sigma_c_diagonal(p)
        return PairedPoleSum(np.array([[self.sigma_hf_change(hermitian)[p, p]]]), pos, res[:, None, None], pairs)

    def quasiparticle(self, p, hermitian=True, scan=False, out=None, compress=None):
        """(Root, sigma): the root of w = e_p + (Sigma^(2) - Sigma^(0))_pp(w) by `paired_root` and the 1 x 1
        PairedPoleSum it was taken on. scan=True goes to paired_root's scan at once (a check of the scan), out (a
        dict) receives the branch taken, and compress is paired_root's (None: by the number of real poles)."""
        sig = self.sigma_diagonal(p, hermitian)
        return paired_root(p, float(self.e[p]), sig, scan, out, compress), sig

    # ---------------------------------------------------------------------------- the density response
    def _bubble_parts(self):
        n, f, R, L = self.n, self.f, self.R, self.L
        dens = np.einsum('Pba,am,bn->Pmn', self.F, R[:n], L[:n], optimize=True)
        occ = f[None, :] - f[:, None]                                               # [m, n]: f_n - f_m
        return dens, occ

    def end_bytes(self):
        """About the bytes per end of the arrays that blocks_at and _linear build (a dozen (n_S, n, n) arrays and the
        boson block), the measure of their chunks of ends."""
        return 16 * (12 * self.n ** 2 * self.nS + 4 * self.nS ** 2)

    def bubble_blocks(self):
        """The pairs (occupied poles, empty poles) and (empty, occupied) of G^(1), the only blocks of pole pairs (m, n)
        where the bubble's factor f_n - f_m is nonzero. They are slices where the occupied poles (f = 1) come first and
        the empty ones (f = 0) after them, as _upfold sorts them (by real part, with f = Re E < mu), so that R[:, b] and
        L[:n, b] are views and not copies of N1 x len(b) for each chunk of ends. Otherwise they are index arrays."""
        occupied, empty = self.f == 1, self.f == 0
        no = int(np.count_nonzero(occupied))
        if occupied[:no].all() and empty[no:].all():
            mo, mv = slice(0, no), slice(no, len(occupied))
        else:
            mo, mv = np.flatnonzero(occupied), np.flatnonzero(empty)
        return ((mo, mv), (mv, mo))

    def chi_at(self, w):
        """chi^(2)(w) (N_aux, N_aux) [P, Q], P the density end and Q the end of the vertex, by the bubble form at w.

        Only the pole pairs (m, n) of G^(1) with one pole occupied and the other empty enter (bubble_blocks, the cost
        note's lever L5). The ends Q and the rows m go in chunks (lever L3), each chunk's (L^T H_Q R)_mn closed at once
        with the bubble factor fac_mn and the orbital rows of R and L into Z_Q,ab = sum_mn R_am fac_mn (L^T H_Q R)_mn
        L_bn, so that chi_PQ = s sum_ab F_P,ba Z_Q,ab. The chunks of ends run on self.workers forked processes (lever
        L2), each writing its own rows Q of Z. Inside a worker of a stage that is forked itself (route C's nodes) they
        run in turn."""
        n, F, R, L, E, f = self.n, self.F, self.R, self.L, self.E, self.f
        naux = F.shape[0]
        pieces = chunks(naux, self.end_bytes(), self.chunk_mb)
        Z = task_array(forking(self.workers, len(pieces)), (naux, n, n))

        def ends(i):
            qs = pieces[i]
            H = self.blocks_at(F[qs], w)
            for a, b in self.bubble_blocks():
                na, nb = selection_size(a), selection_size(b)
                if not na or not nb:
                    continue
                Rb, Lb = R[:, b], L[:n, b]
                for piece in chunks(na, 16 * len(qs) * (2 * self.N1 + 2 * nb), self.chunk_mb):
                    ms = selection_part(a, piece)
                    X = H.left(L[:, ms]) @ Rb                                           # (Q, m, len(b))
                    X *= (f[b][None, :] - f[ms][:, None]) / (w - E[ms][:, None] + E[b][None, :])
                    Z[qs] += np.einsum('am,qmn,bn->qab', R[:n, ms], X, Lb, optimize=True)
        each_task(ends, len(pieces), self.workers,
                  name=lambda i: f'chi^(2) at w = {w:.6g}, the ends {pieces[i][0]} to {pieces[i][-1]}')
        return self.s * np.einsum('Pba,Qab->PQ', F, Z, optimize=True)

    def chi(self, return_counts=False):
        """chi^(2) as a PoleSum over (N_aux, N_aux): the poles w_nu of H and the bubble poles E_m - E_n."""
        dens, occ = self._bubble_parts()
        E, s = self.E, self.s
        mm, nn = np.nonzero(occ)
        bub_pos = E[mm] - E[nn]
        H_inf, poles = self.pole_blocks(self.F)
        bub = H_inf.sandwich(self.L, self.R)[:, mm, nn]                             # [Q, pair]
        pos, res = [], []
        for w_nu, H, _ in poles:
            M = H.sandwich(self.L, self.R)[:, mm, nn]
            den = bub_pos - w_nu
            gap_check(den, 'a bubble pole E_m - E_n against a pole of H')
            bub += M / den[None, :]
            pos.append(w_nu)
            res.append(s * np.einsum('Pj,j,Qj->PQ', dens[:, mm, nn], occ[mm, nn] / (w_nu - bub_pos), M, optimize=True))
        pos.extend(bub_pos)
        res.extend(s * occ[mm, nn][:, None, None] * dens[:, mm, nn].T[:, :, None] * bub.T[:, None, :])
        naux = self.F.shape[0]
        out = PoleSum(np.zeros((naux, naux)), np.array(pos), np.array(res))
        if return_counts:
            return out, {'bubble': len(mm), 'boson poles': len(poles)}
        return out
