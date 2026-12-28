"""SG-I/L's cycle 2 from (HF) at T = 0 in closed form (milestone 2): Sigma^(2) and chi^(2) as finite pole sums.

The derivation is ~/Documents/Soft mode GW/hedin_closed_forms_2026-12/m2_dev/derivation_m2.pdf (DERIVATION_NOTES.md
beside it), in the notation of Bruneval and Foerster's G3W2 paper (JCTC 20, 3218 (2024)) with the normalization of the
notes' Eq. B4, so that the equal-time L^(1) is the density response. This module evaluates its residues on the
backend's start and factors.

Symbols. The start is (HF), or a static one (below), closed shell or spin orbitals, real orbitals. e_p are its levels,
mu its chemical potential, i, j, k, l occupied and a, b, c, d virtual orbitals, p, q, r, s, t, u any, and S, T and V
label TDHF excitations. F^Q (N_aux, n, n) are the Coulomb factors of the responses times sqrt(lambda), with lambda the
coupling (1 for the physical system, any complex number for the lambda-Taylor coefficients of H(lambda) = f + lambda
(H - f), whose (HF) start keeps its levels and orbitals), (pq|rs) = sum_Q F^Q_pq F^Q_rs and s the factor of a closed
loop (2 in spatial orbitals, 1 in spin orbitals).

- The start's kernel: (K rho)_pq = sum_rs [s (pq|rs) - (pr|qs)] rho_rs.
- TDHF: excitations S with energies Omega_S and amplitudes X^S_ia, Y^S_ia, X^T X - Y^T Y = 1 (bilinear, so that the
  amplitudes of an excitation of negative norm, as C2 and BN have one, are imaginary: casida's docstring). rho+_S has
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
  A pole that crosses mu takes an electron out of G^(1) or brings one in, which a named flag reports
  (`SGILCycle2._count_crossed`).
- J(z) = [1, (z - D)^-1 C] (N1, n) is the incoming leg and Jout(z) = [1, (z - D)^-1 Cb^T] the outgoing one.
- A static start (`start.Start`: COHSEX, qsGW, hybrid functionals, 2026-12-28) has the interaction U in the place of
  (pr|qs) in the exchange of K, and so in the excitations S and in C. Cb and the ends keep (pq|rs), and cycle 1's own
  static part stays Hartree-Fock's, whose kernel is K_HF. So diag e becomes diag e + shift in H1 and in M(z), with
  shift = Sigma_HF[G^(0)] - Sigma^(0), and below R_a is K_HF drho, the block PP is g + K_HF drho
  (`SGILCycle2.static_response`), and shift joins the static part of Sigma^(2) - Sigma^(0).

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

with poles at E_m - E_n and at the w_nu. At one frequency `chi_at` takes it from the occupied poles alone, the sum over
the partner n being a resolvent of H1. Confluent cases (two poles of a partial fraction within
CLOSED_FORMS_CONFLUENT_GAP: Omega_S = Omega_V + Omega_T, E_m - w_nu = D_k, E_m - E_n = w_nu) raise ConfluentPoles, the
double poles they need not being carried here, whatever the weight of the pair. The one-orbital path
(`sigma_c_diagonal`) keeps the pairs of E_m - w_nu = D_k whole instead.

Cost. N1 = n (1 + n_S), F1 holds up to N1 (n_S + n_S (n_S + 1) / 2) poles and F3 n n_S, chi^(2) about N1^2 / 2 bubble
poles. The full residue matrices are meant for small systems (tests, the dimer, H2, H4, LiH, He). Where the start
carries the irreps of its orbitals (Start.irreps), the TDHF, H1's eigenproblem, the one-orbital pole list
(`sigma_c_diagonal`) and chi^(2) at one frequency (`chi_at`) run on the blocks of `point_group` (the cost note's lever
L4), which leave out what symmetry sets to zero. With g irreps of equal size the eigenproblem and chi_at cost g^2 times
less and a pole list is g times shorter. Without irreps the same code runs on one block. A pole list takes 32 bytes a
pole, 284 GB for one orbital of CO2 in aug-cc-pVTZ. The quasiparticle's root needs the poles within 2 Ha of its level
alone and the sum of the others (`sigma_near`, a NearPoleSum), which `quasiparticle` takes for a long list.
"""
import threading
from functools import cached_property, partial
from itertools import groupby

import numpy as np
from numpy.polynomial.chebyshev import chebinterpolate, chebpts1, chebval
from scipy.optimize import brentq, minimize_scalar

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import (CLOSED_FORMS_CHUNK_MB, CLOSED_FORMS_COMPRESS_MIN, CLOSED_FORMS_COMPRESS_NODES,
                                         CLOSED_FORMS_COMPRESS_RATIO, CLOSED_FORMS_COMPRESS_TOL,
                                         CLOSED_FORMS_COMPRESS_WINDOW, CLOSED_FORMS_CONFLUENT_GAP,
                                         CLOSED_FORMS_ENDS_MB, CLOSED_FORMS_FORK_BLOCKS, CLOSED_FORMS_LIST_MAX,
                                         CLOSED_FORMS_OCCUPIED_GAP, CLOSED_FORMS_PAIR_DISTANCE, CLOSED_FORMS_POLE_MERGE,
                                         CLOSED_FORMS_RANK_TOL, CLOSED_FORMS_REAL_TOL, CLOSED_FORMS_RESIDUE_MAX,
                                         CLOSED_FORMS_SCAN_CELL, CLOSED_FORMS_SCAN_DEGREE, CLOSED_FORMS_SCAN_INTERVALS,
                                         CLOSED_FORMS_SCAN_NODES, CLOSED_FORMS_SCAN_RATIO, CLOSED_FORMS_TRIPLE_GAP,
                                         CLOSED_FORMS_Z_MAX, HEDIN_QP_WINDOW, QP_WINDOW_Z_MIN)
from src.Base.utils.parallel.processes import fork_available, fork_ranges, shared_zeros
from src.Base.utils.parallel.threads import blas_single_threaded
from src.SingleReference.HedinCycles.closed_forms.casida import UnstableStart, signed_casida
from src.SingleReference.HedinCycles.closed_forms.point_group import (IrrepPoles, IrrepVertex, RowIrreps, VertexTables,
                                                                      product)
from src.SingleReference.HedinCycles.closed_forms.poles import PoleSum
from src.SingleReference.HedinCycles.closed_forms.realaxis import Root, diagonal
from src.SingleReference.HedinCycles.closed_forms.resolvent import Resolvent
from src.SingleReference.HedinCycles.closed_forms.start import Start
from src.Solvers.qp_equation import select_qp_root, solve_qp_equation_poles


class ConfluentPoles(ValueError):
    """Two poles of one of the derivation's partial fractions lie closer than the path carries (`gap_check`)."""


def gap_check(gaps, what, least=None):
    """Raise ConfluentPoles when two poles of a partial fraction lie closer than `least` (CLOSED_FORMS_CONFLUENT_GAP by
    default): gaps holds their distances (Ha) and what names the pair in the message. SG-Gamma/W's cycle 2
    (sg_gw_cycle2) makes the same check."""
    gaps = np.asarray(gaps)
    least = CLOSED_FORMS_CONFLUENT_GAP if least is None else least
    if gaps.size and np.abs(gaps).min() < least:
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


def casida_from_matrices(A, Bm, negative_norm=False, what='the start'):
    """(Omega, X + Y, X - Y) of the Casida problem with A and B (n_ov, n_ov), ascending in Re Omega, X^T X - Y^T Y = 1.
    Real matrices: the Hermitian form (A - B)^(1/2) (A + B) (A - B)^(1/2) as casida.casida_t0, raising UnstableStart.
    Where A - B is not positive, negative_norm=True takes the excitations of negative norm with imaginary amplitudes
    (casida.signed_casida, which raises UnstableStart where an energy is not real), and False raises it at once. what
    names the problem in the message.
    Complex symmetric matrices (complex coupling): the same form continued with the bilinear product."""
    if not (np.iscomplexobj(A) or np.iscomplexobj(Bm)):
        ev, vecs = np.linalg.eigh(A - Bm)
        if ev.min() <= 0:
            if negative_norm:
                return signed_casida(A, Bm, what)
            raise UnstableStart(f'{what}: A - B has the eigenvalue {ev.min():.3e}')
        sq, isq = (vecs * np.sqrt(ev)) @ vecs.T, (vecs / np.sqrt(ev)) @ vecs.T
        om2, Z = np.linalg.eigh(sq @ (A + Bm) @ sq)
        if om2.min() <= 0:
            raise UnstableStart(f'{what} has the squared excitation energy {om2.min():.3e}')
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


class NearPoleSum(PairedPoleSum):
    """The pp element of a self-energy difference near its level alone (`SGILCycle2.sigma_near`): the poles and pair
    terms within 2 HEDIN_QP_WINDOW of the level as a PairedPoleSum, and the sum of all others, which are not held, as
    `far` (a `_FarSum`). It holds within HEDIN_QP_WINDOW of the level, on the real axis and near it. count is the number
    of poles of the whole list."""

    def __init__(self, static, poles, residues, pairs, far, count):
        super().__init__(static, poles, residues, pairs)
        self.far, self.count = far, count

    def __call__(self, z):
        return super().__call__(z) + self.far(z)[0][..., None, None]


def _pole_sums(w, z, r, block=2 ** 17):
    """(S, T) at the real points w, S = sum_j r_j / (w - z_j) and T = sum_j r_j / (w - z_j)^2 = -S', about `block`
    elements 1 / (w_i - z_j) at a time. z and r are taken as real numbers where all their imaginary parts are zero."""
    z, r = _real(z), _real(r)
    S, T = np.zeros((2, len(w)), dtype=np.result_type(z, r, float))
    step = max(1, block // len(w))
    for j in range(0, len(z), step):
        d = 1.0 / (w[:, None] - z[j:j + step])
        S += d @ r[j:j + step]
        T += np.square(d, out=d) @ r[j:j + step]
    return S, T


def _pair_sums(w, a, b, A):
    """`_pole_sums` of the pair terms A_j / ((w - a_j)(w - b_j))."""
    da, db = 1.0 / (w[:, None] - a), 1.0 / (w[:, None] - b)
    g = A * da * db
    return g.sum(axis=1), (g * (da + db)).sum(axis=1)


class _FarSum:
    """The sum S(w) of poles farther than 2 half (Ha) from mid, on the stretch of the real axis within half of mid, as a
    Chebyshev interpolant of degree CLOSED_FORMS_SCAN_DEGREE, and -S'(w) as another. The error for the nearest of them
    is about (2 + sqrt(3))^-24 = 2e-14 of its term. `add` takes poles in, which are not held, `values` holds the sums at
    the interpolation points `nodes`, `largest` the largest |r| of the poles taken in, and calling it, once all poles
    are in, gives (S, -S') at the points w."""

    def __init__(self, mid, half):
        self.mid, self.half, self.largest = mid, half, 0.0
        self.nodes = mid + half * chebpts1(CLOSED_FORMS_SCAN_DEGREE + 1)
        self.values = np.zeros((2, len(self.nodes)), dtype=complex)

    def add(self, z, r):
        self.values += _pole_sums(self.nodes, z, r)
        self.largest = float(np.abs(_real(r)).max(initial=self.largest))

    @cached_property
    def coef(self):
        return chebinterpolate(lambda t: self.values.real.T, CLOSED_FORMS_SCAN_DEGREE)

    def __call__(self, w):
        return chebval((w - self.mid) / self.half, self.coef)


class _AxisEquation:
    """F(w) = w - level - S_real(w) - S_c(w) - S_far(w) and F'(w) on real points w: S_real the real poles' sum, S_c the
    smooth part (the complex poles and the pair terms kept whole), real on the real axis, and S_far, where `far` is
    given, the sum of the poles that are not held (a `_FarSum`)."""

    BLOCK = 2 ** 21                                                                 # elements per block of points

    def __init__(self, level, zr, rr, zc, rc, pairs, far=None):
        self.level, self.zr, self.rr, self.zc, self.rc, self.far = level, zr, rr, zc, rc, far
        self.pa, self.pb, self.pA = pairs

    def __len__(self):
        return len(self.zr) + len(self.zc) + len(self.pA)

    def sums(self, w):
        """(S, -S') at the points w, S = S_real + S_c + S_far."""
        S, T = np.empty(w.shape), np.empty(w.shape)
        if len(self) > self.BLOCK:                                                  # a long list, in blocks of poles
            parts = [_pole_sums(w, self.zr, self.rr), _pole_sums(w, self.zc, self.rc),
                     _pair_sums(w, self.pa, self.pb, self.pA)]
            S[:], T[:] = (sum(x[i].real for x in parts) for i in (0, 1))
        else:
            rows = max(1, self.BLOCK // max(len(self), 1))
            for i in range(0, len(w), rows):
                x = w[i:i + rows, None]
                d = 1.0 / (x - self.zr)
                t = self.rr * d
                s, ds = t.sum(axis=1), (t * d).sum(axis=1)
                dc = 1.0 / (x - self.zc)
                tc = self.rc * dc
                s, ds = s + tc.sum(axis=1).real, ds + (tc * dc).sum(axis=1).real
                if len(self.pA):
                    g, dg = _pair_sums(w[i:i + rows], self.pa, self.pb, self.pA)
                    s, ds = s + g.real, ds + dg.real
                S[i:i + rows], T[i:i + rows] = s, ds
        if self.far is not None:
            s, ds = self.far(w)
            S, T = S + s, T + ds
        return S, T

    def __call__(self, w):
        w = np.atleast_1d(np.asarray(w, dtype=float))
        S, T = self.sums(w)
        return w - self.level - S, 1.0 + T

    def part(self, r, c, p, far):
        """The equation with the real poles r, the complex poles c and the pair terms p (masks) alone, and `far`."""
        return _AxisEquation(self.level, self.zr[r], self.rr[r], self.zc[c], self.rc[c],
                             (self.pa[p], self.pb[p], self.pA[p]), far)

    def stretch(self, lo, hi):
        """The equation on the stretch [lo, hi] of the axis alone: the poles within its length of its middle as they
        are, and the sum of the others, which is smooth there, as a _FarSum."""
        far = _FarSum(0.5 * (lo + hi), 0.5 * (hi - lo))
        length = 2.0 * far.half
        r, c = np.abs(self.zr - far.mid) <= length, np.abs(self.zc - far.mid) <= length
        p = np.minimum(np.abs(self.pa - far.mid), np.abs(self.pb - far.mid)) <= length
        far.values += self.part(~r, ~c, ~p, self.far).sums(far.nodes)
        return self.part(r, c, p, far)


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


def _sample_points():
    """Where an interval between singular points is sampled, relative to its width: CLOSED_FORMS_SCAN_NODES Chebyshev
    points, and 1e-10 to 1e-3 from each end (a root close to a pole)."""
    nodes = CLOSED_FORMS_SCAN_NODES
    near = np.array([1e-10, 1e-8, 1e-6, 1e-4, 1e-3])
    return np.unique(np.concatenate([near, (1.0 - np.cos(np.pi * np.arange(1, nodes + 1) / (nodes + 1))) / 2,
                                     1.0 - near]))


def _split(eq, edges):
    """The ends `edges` of the intervals of a search, ascending, with three more for each complex pole of eq at x +- i g
    whose interval is wider than CLOSED_FORMS_SCAN_RATIO times g: x - g, x and x + g. Beside such a pole F changes
    within g, which the points of a wide interval (`_sample_points`) can pass over, and they are dense at its ends."""
    z = np.concatenate([eq.zc, eq.pa, eq.pb])
    k = np.searchsorted(edges, z.real)
    inside = (k > 0) & (k < len(edges))
    x, g, k = z.real[inside], np.abs(z.imag[inside]), k[inside]
    wide = edges[k] - edges[k - 1] > CLOSED_FORMS_SCAN_RATIO * g
    x, g = x[wide], g[wide]
    new = np.concatenate([x - g, x, x + g])
    return np.unique(np.concatenate([edges, new[(new > edges[0]) & (new < edges[-1])]]))


def _scan(eq, singular, center, window=HEDIN_QP_WINDOW):
    """[(root, Z)] of F in the intervals between the singular points within window of center, at most
    CLOSED_FORMS_SCAN_INTERVALS on each side of it, wide ones split beside the complex poles (`_split`). Each interval
    is sampled at `_sample_points`, and each bracket is refined by brentq."""
    s = np.unique(singular[np.abs(singular - center) < window])
    k, cap = int(np.searchsorted(s, center)), CLOSED_FORMS_SCAN_INTERVALS
    edges = np.concatenate([[center - window] if k <= cap else [], s[max(0, k - cap):k + cap],
                            [center + window] if k + cap >= len(s) else []])
    edges = _split(eq, edges)
    t = _sample_points()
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


def _crossings(eq, x, F, dF):
    """The brackets (a, b, up) of the roots of F that its values and slopes at the points x show, a row of points per
    interval between singular points (NaN where a point is left out): a sign change between neighbours, F rising where
    up, or a turn of F toward zero that crosses it, split there. All turns are bisected together. One is given up once
    the tangents at its two ends, which lie below a function that curves away from zero, meet on F's own side."""
    sign = np.where(F < 0.0, -1.0, 1.0)
    known = np.isfinite(F[:, :-1]) & np.isfinite(F[:, 1:])
    cross = known & (sign[:, :-1] != sign[:, 1:])
    turn = known & ~cross & (sign[:, :-1] * dF[:, :-1] < 0.0) & (sign[:, 1:] * dF[:, 1:] > 0.0)
    found = [(x[:, :-1][cross], x[:, 1:][cross], sign[:, :-1][cross] < 0.0)]
    s, a, b = sign[:, :-1][turn], x[:, :-1][turn], x[:, 1:][turn]
    ga, da, gb, db = s * F[:, :-1][turn], s * dF[:, :-1][turn], s * F[:, 1:][turn], s * dF[:, 1:][turn]
    while len(a):
        m = 0.5 * (a + b)
        g, d = (s * y for y in eq(m))
        hit = g < 0.0
        found += [(a[hit], m[hit], s[hit] < 0.0), (m[hit], b[hit], s[hit] > 0.0)]
        right = d < 0.0                                                 # F turns to the right of m
        a, ga, da = np.where(right, m, a), np.where(right, g, ga), np.where(right, d, da)
        b, gb, db = np.where(right, b, m), np.where(right, gb, g), np.where(right, db, d)
        go = ~hit & (ga + da * (gb - ga - db * (b - a)) / (da - db) < 0.0) & (b - a > 4.0 * np.spacing(np.abs(m)))
        s, a, b, ga, da, gb, db = (y[go] for y in (s, a, b, ga, da, gb, db))
    return tuple(np.concatenate(y) for y in zip(*found))


def _refined(eq, a, b, up):
    """The root of F in each bracket (a, b), F rising through it where up: Newton's method on all of them at once, a
    step that leaves its bracket replaced by the bracket's middle."""
    w = 0.5 * (a + b)
    roots, left = w.copy(), np.arange(len(w))
    for _ in range(200):
        if not len(left):
            break
        F, dF = eq(w)
        right = (F < 0.0) == up                                         # the root lies to the right of w
        a, b = np.where(right, w, a), np.where(right, b, w)
        with np.errstate(divide='ignore', invalid='ignore'):
            new = w - F / dF
        new = np.where((new >= a) & (new <= b), new, 0.5 * (a + b))
        roots[left] = new
        go = np.abs(new - w) > 1e-14 * np.maximum(1.0, np.abs(w))
        left, w, a, b, up = left[go], new[go], a[go], b[go], up[go]
    return roots


def _roots_near(eq, singular, reach):
    """(w, Z): the roots of F within reach (Ha) of its level, ascending, and their weights Z = 1 / F'(w). Every interval
    between the singular points is split and sampled as `_scan` does it, without its cap: CLOSED_FORMS_SCAN_CELL
    intervals in a row share one stretch of eq, and their brackets are refined together. Two roots closer together than
    the points of their interval can be missed."""
    level = eq.level
    edges = np.concatenate([[level - reach], np.unique(singular[np.abs(singular - level) < reach]), [level + reach]])
    edges = _split(eq, edges)
    t, found = _sample_points(), []
    for i in range(0, len(edges) - 1, CLOSED_FORMS_SCAN_CELL):
        ends = edges[i:i + CLOSED_FORMS_SCAN_CELL + 1]
        lo, hi = ends[:-1, None], ends[1:, None]
        x = lo + (hi - lo) * t
        inside = (x > lo) & (x < hi)                                    # points that round onto an end are dropped
        cell = eq.stretch(ends[0], ends[-1])
        F, dF = np.full(x.shape, np.nan), np.full(x.shape, np.nan)
        F[inside], dF[inside] = cell(x[inside])
        roots = _refined(cell, *_crossings(cell, x, F, dF))
        found.append((roots, 1.0 / cell(roots)[1]))
    w, Z = (np.concatenate(x) for x in zip(*found))
    order = np.argsort(w)
    return w[order], Z[order]


def _good_roots(eq, singular, reach, z_max):
    """[(root, Z)]: the roots of F within reach (Ha) of its level whose Z lies in [QP_WINDOW_Z_MIN, z_max], ascending
    (`_roots_near`), each polished on F itself. Of more than CLOSED_FORMS_COMPRESS_MIN poles those farther than twice
    the reach enter the search through their sum alone (`_AxisEquation.stretch`)."""
    short = eq if len(eq) <= CLOSED_FORMS_COMPRESS_MIN else eq.stretch(eq.level - reach, eq.level + reach)
    w, Z = _roots_near(short, singular, reach)
    good = np.flatnonzero((Z >= QP_WINDOW_Z_MIN) & (Z <= z_max))
    return sorted(_polished(eq, singular, w[k], Z[k]) for k in good)


def _polished(eq, singular, w, Z):
    """(root, Z) from the root w of weight Z by Newton's method on F between its neighbours among the singular points,
    or the two as they are where it leaves that interval."""
    w, Z = _local_newton(eq, float(w), *_interval(singular, w)) or (w, Z)
    return float(w), float(Z)


def _level_root(eq, singular, z_max, out):
    """(root, Z, branch) of a long list for z_max > 1, from the roots within HEDIN_QP_WINDOW of the level alone, or None
    where there is none (`paired_root`, "Long lists")."""
    level, reach = eq.level, HEDIN_QP_WINDOW
    near = eq.stretch(level - reach, level + reach)
    points = np.concatenate([near.zr, singular[np.abs(singular - level) <= 2.0 * reach]])
    w, Z = _roots_near(near, points, reach)
    if not len(w):
        return None
    good, valid = (Z >= QP_WINDOW_Z_MIN) & (Z <= z_max), np.where((Z > 0.0) & (Z <= 1.0), Z, 0.0)
    house = int(np.argmax(valid)) if valid.any() else int(np.argmin(np.abs(w - level)))
    listed = sorted({*np.flatnonzero(good).tolist(), house}, key=lambda k: abs(w[k] - level))
    kept = next((k for k in listed if good[k]), house)
    out['others'] = [_polished(near, points, w[k], Z[k]) for k in listed if k != kept]
    return (*_polished(eq, points, w[kept], Z[kept]), 'near')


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


def paired_root(p, e_p, sigma, scan=False, out=None, compress=None, window=CLOSED_FORMS_COMPRESS_WINDOW,
                z_max=1.0):
    """The Root of w = e_p + sigma(w), sigma the pp element of a self-energy difference as a 1 x 1 PairedPoleSum
    (`SGILCycle2.sigma_diagonal`), or as a NearPoleSum (`sigma_near`). out (a dict) receives the branch: 'plain',
    'local', 'scan' or 'near'.

    Pair terms. A pair term A / ((w - a)(w - b)) with both poles real goes in as its partial fractions, A / (a - b) at a
    and -A / (a - b) at b, where these stay within the largest simple residue, which counts as
    CLOSED_FORMS_RESIDUE_MAX at most. Its poles then join the simple poles they coincide with (a pole of F1 and a
    satellite of F3), and the list is the full residue path's pp element. A stiffer pair, or one with a complex pole,
    stays whole in the smooth part below. On the panel every pair is of the first kind (PH3/6-31G's largest
    |A / (a - b)|, 1.1e-3 Ha^2, is about 1 % of its largest residue).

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
      CLOSED_FORMS_SCAN_INTERVALS on each side, wide ones split beside the complex poles above them (`_scan`,
      `_split`). A sign change of F between two sampled points, or a turn of F toward zero that crosses it, brackets a
      root, refined by brentq.
    The root of largest Z in (0, 1] (`select_qp_root`) among the local root and the scan's is kept. scan=True leaves
    the local root out (a check of the scan). The scan costs about 2 CLOSED_FORMS_SCAN_INTERVALS (CLOSED_FORMS_SCAN_NODES
    + 40) evaluations of the pole sum, 6 s for 7.5e5 poles. It does not see two roots closer together than the points
    of their interval, nor a root beyond the intervals it scans, where the search on the added poles stands for it.
    A stiff pair within CLOSED_FORMS_PAIR_DISTANCE of the root raises ConfluentPoles, unless its own term at the root is
    at most CLOSED_FORMS_COMPRESS_TOL (Ha). So does no root at all when stiff pairs are present. Without them no root at
    all raises RuntimeError. Root.complex_poles lists the complex poles beside a finite root.

    Compression (z_max = 1). With more than CLOSED_FORMS_COMPRESS_MIN real poles (compress=None), or always
    (compress=True), the search above runs on `compress_far`'s list about the level, the poles within `window` (Ha) of
    it kept exact. The complex poles near the axis enter its starting value the same way, and only those within the
    window bound its intervals, while the equation keeps them all. Its root, if it lies within window / 2 of the level,
    is polished by Newton's method on the whole equation inside its interval between the whole list's real poles and
    singular points, and kept when the polish moves it by at most CLOSED_FORMS_COMPRESS_TOL with Z in (0, z_max].
    Otherwise the search runs again on the whole list. out receives 'compressed' (the numbers of real poles before and
    after) or 'fallback' (why the whole list was searched). compress=False searches the whole list at once.

    Weights above one. z_max = 1, the default, is the house rule above (`quasiparticle_weight`), which presumes a
    self-energy with positive residues. There the weights of the roots are positive and add up to one, so none exceeds
    one and at most one exceeds a half. With negative residues (cycle 1's, SG-I/L's, SG-Gamma/W's and CB-B2's
    self-energies, whose two ends differ) weights can be negative too, and neither holds: the quasiparticle root can
    have Z > 1, which the house rule rejects, and a near-tangency of F can put a second root of any large Z far from
    the level. With z_max > 1 (CLOSED_FORMS_Z_MAX for these four) the root kept is therefore the one nearest the level
    among the good ones, those with Z in [QP_WINDOW_Z_MIN, z_max]: the house rule's root and every root within
    HEDIN_QP_WINDOW of the level (`_good_roots`). A house rule's root that stays is kept bit for bit. Without a good
    root it stays too, a satellite or, where no root has Z in (0, 1], the root nearest the level whatever its Z, and
    the row has no quasiparticle on the real axis. out receives
    - 'quasiparticle': whether the root kept is a good one,
    - 'z_above_one': whether its Z exceeds one,
    - 'others': [(root, Z)], nearest the level first, the good roots that were not kept, and the house rule's root where
      it was not.
    Measured cases: NaF/6-31G's HOMO has its quasiparticle at Z 1.205, and the house rule keeps a satellite at Z 0.106,
    20.5 eV away (2026-12-21). LiCl/6-31G has one at Z 0.935 beside a near-tangency's pair at Z 1.244 and -1.228,
    0.46 Ha below the level (2026-12-22). The cap z_max keeps out the roots so close to a tangency that their weights,
    of opposite signs, grow without bound.

    Long lists. The house rule's search over the whole axis takes a time that grows as the number of poles to the power
    1.8. With z_max > 1 a list that would be compressed is therefore searched within HEDIN_QP_WINDOW of the level alone
    (`_level_root`, branch 'near'), in a time proportional to the number of poles there: all roots there, with the
    poles farther than twice that distance entering through their sum as a Chebyshev interpolant (`_FarSum`). The rule
    is the same, with the house rule's root taken among these roots, so a satellite farther away is not found, nor is a
    quasiparticle more than HEDIN_QP_WINDOW from its level (compress=False finds both). The root kept is polished on
    the whole equation. Where there is no root at all, the search above follows. A NearPoleSum, whose far poles are not
    held, takes this path alone. out receives 'compressed' as above."""
    out = {} if out is None else out
    far = getattr(sigma, 'far', None)
    if far is not None and (z_max <= 1.0 or scan or compress is False):
        raise ValueError('a NearPoleSum holds the poles near its level alone: the house rule (z_max = 1), scan and '
                         'compress=False need the whole list')
    pa, pb, pA = sigma.pairs
    s0, z0, r0 = sigma.element(0)
    real_ends = ((np.abs(pa.imag) <= CLOSED_FORMS_REAL_TOL) & (np.abs(pb.imag) <= CLOSED_FORMS_REAL_TOL)
                 & (pa != pb))
    R = np.divide(pA, pa - pb, out=np.zeros_like(pA), where=real_ends)
    largest = np.abs(r0).max(initial=0.0 if far is None else far.largest)
    mild = real_ends & (np.abs(R) <= min(largest, CLOSED_FORMS_RESIDUE_MAX))
    whole = PoleSum(np.array([[s0]]), np.concatenate([z0, pa[mild], pb[mild]]),
                    np.concatenate([r0, R[mild], -R[mild]])[:, None, None])
    s0, z, r = diagonal(whole, 0)
    level = float(e_p + s0.real)
    cx = np.abs(z.imag) > 0.5 * CLOSED_FORMS_POLE_MERGE
    bad = ~cx & (np.abs(r.imag) > CLOSED_FORMS_REAL_TOL)
    if bad.any() or abs(s0.imag) > CLOSED_FORMS_REAL_TOL or (
            far is not None and np.abs(far.values.imag).max() > CLOSED_FORMS_REAL_TOL):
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

    def nearest(eq, points, w, Z, branch):
        """(root, Z, branch) for z_max > 1, from the house rule's root w (NaN where there is none)."""
        good = QP_WINDOW_Z_MIN <= Z <= z_max
        found = [got for got in _good_roots(eq, points, HEDIN_QP_WINDOW, z_max)
                 if not abs(got[0] - w) < CLOSED_FORMS_POLE_MERGE]                 # the house rule's root once more
        found += [(w, Z)] if good else []
        found.sort(key=lambda got: abs(got[0] - level))
        kept = found.pop(0) if found else (w, Z)
        out['others'] = found + ([(w, Z)] if np.isfinite(w) and not good and kept[0] != w else [])
        return kept + (branch if kept[0] == w or not np.isfinite(kept[0]) else 'scan',)

    def search(zs, rs, extra_z, extra_r, singular):
        """(w, Z, branch) on the real poles zs with residues rs, the smooth part whole. Its poles near the axis enter
        the starting value as real poles extra_z with residues extra_r, and the points singular bound the intervals."""
        eq, points = _AxisEquation(level, zs, rs, zc, rc, (sa, sb, sA)), np.concatenate([zs, singular])
        if not smooth:
            w, Z = solve_qp_equation_poles(rs, zs, level)
            got = float(w), float(Z), 'plain'
            return got if z_max <= 1.0 else nearest(eq, points, *got)
        w0, _ = solve_qp_equation_poles(np.concatenate([rs, extra_r]), np.concatenate([zs, extra_z]), level)
        got = float('nan'), float('nan'), 'plain'
        if np.isfinite(w0):
            found = [] if scan else [got for got in [_local_newton(eq, w0, *_interval(points, w0))] if got is not None]
            local = len(found)
            found += _scan(eq, points, w0)
            i = select_qp_root([w for w, _ in found], [Z for _, Z in found])
            if i is not None:
                got = float(found[i][0]), float(found[i][1]), 'local' if i < local else 'scan'
        if z_max > 1.0:
            got = nearest(eq, points, *got)
        if np.isfinite(w0) and not np.isfinite(got[0]):
            message = f'orbital {p}: no root of weight in (0, {z_max:g}] of the whole equation about {w0:.6f} Ha'
            if len(sA):
                raise ConfluentPoles(message + ', with pair terms of near-confluent poles in its smooth part')
            raise RuntimeError(message)
        return got

    got = None
    long = far is not None or ((len(zr) > CLOSED_FORMS_COMPRESS_MIN) if compress is None else bool(compress))
    if long and z_max > 1.0 and not scan:
        eq = _AxisEquation(level, zr, rr, zc, rc, (sa, sb, sA), far)
        got = _level_root(eq, singular, z_max, out)
        out['compressed'] = (len(zr) if far is None else sigma.count,
                             int(np.count_nonzero(np.abs(zr - level) <= 2.0 * HEDIN_QP_WINDOW)))
        if got is None and far is not None:
            got = float('nan'), float('nan'), 'near'
    if got is None and long:
        zr_c, rr_c = compress_far(zr, rr, level, window)
        near_axis = (*compress_far(extra_z, extra_r, level, window),
                     singular[np.abs(singular - level) <= window])
        why = 'nothing to compress'
        if len(zr_c) < len(zr):
            try:
                wc, Zc, branch = search(zr_c, rr_c, *near_axis)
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
    w, Z, out['branch'] = got if got is not None else search(zr, rr, extra_z, extra_r, singular)
    if z_max > 1.0:
        out['z_above_one'] = bool(np.isfinite(Z) and Z > 1.0)
        out['quasiparticle'] = bool(QP_WINDOW_Z_MIN <= Z <= z_max)
    if not np.isfinite(w):
        return Root(p, float('nan'), float('nan'), level, zc)
    da, db = np.abs(sa - w), np.abs(sb - w)
    gap = np.minimum(da, db)[np.abs(sA) > CLOSED_FORMS_COMPRESS_TOL * da * db].min(initial=np.inf)
    if gap < CLOSED_FORMS_PAIR_DISTANCE:
        raise ConfluentPoles(f'orbital {p}: a pair term of near-confluent poles lies {gap:.2e} Ha from the root')
    return Root(p, float(w), float(Z), level, zc)


def _real(x):
    """x as real numbers where all its imaginary parts are zero, else x."""
    return x.real if np.iscomplexobj(x) and not x.imag.any() else x


def chunks(items, item_bytes, mb):
    """Consecutive pieces of items (an index array, or a count for range(items)) of about mb MB at item_bytes bytes an
    item, at least one item a piece (the cost note's lever L3, CLOSED_FORMS_CHUNK_MB)."""
    items = np.arange(items) if np.ndim(items) == 0 else np.asarray(items)
    step = max(1, int(mb * 1e6 // max(item_bytes, 1)))
    return [items[i:i + step] for i in range(0, len(items), step)]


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


def each_task(fn, count, workers=1, name=None, turns=False):
    """fn(i) for i in range(count) (the cost note's lever L2): in order here, or, where forking(workers, count), over
    that many processes forked from this one, each on a contiguous range of the tasks in order, or with `turns` on every
    workers-th task, for tasks whose cost changes steadily along the list. BLAS runs at one thread under them
    (processes.fork_ranges, whose RuntimeError carries a failed child's traceback and names its tasks by name(i)). fn
    returns nothing and writes into arrays from task_array. The children read the parent's arrays (R and L, say)
    without copying them, and each task is the same arithmetic either way, so the workers give the serial numbers
    bitwise where the serial loop runs BLAS at one thread too."""
    if forking(workers, count):
        workers = min(workers, count)
        with blas_single_threaded(min_threads=1):
            if turns:
                named = name or (lambda i: f'task {i}')
                fork_ranges(_as_worker(lambda k0, k1: [fn(i) for k in range(k0, k1) for i in range(k, count, workers)]),
                            workers, workers, name=lambda k: f'{named(k)} and every {workers}th task after it')
            else:
                fork_ranges(_as_worker(lambda i0, i1: [fn(i) for i in range(i0, i1)]), count, workers, name=name)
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

    def sandwich(self, L, R):
        """L^T H R (k, a, b) for L (N1, a) and R (N1, b)."""
        return self.left(L) @ R


class SGILCycle2:
    """SG-I/L's cycle 2 from an (HF) Start at T = 0 and coupling lambda (module docstring), or from a static one at the
    coupling 1, on `workers` forked processes.

    sym holds the index sets of the irreps (point_group.RowIrreps), poles the poles of G^(1) with their eigenvectors by
    irrep (point_group.IrrepPoles), and E, f, bright, pole_irrep and pole_col all of them in the order of Re E. The
    whole matrices R, L and H1 are assembled from the blocks when a dense path first asks for them."""

    #: forked workers and the chunk size in MB (levers L2 and L3), here for a subclass that builds itself without
    #: this __init__ (CBB2Cycle2)
    workers, chunk_mb = 1, CLOSED_FORMS_CHUNK_MB
    #: what a static start has beside its levels and orbitals: K_HF - K (n^2, n^2) and Sigma_HF[G^(0)] - Sigma^(0)
    #: (n, n), both None from (HF)
    dK = shift = None
    #: how many poles of G^(1) have crossed mu (_count_crossed)
    crossed_mu = 0
    #: the irreps of the orbitals (Start.irreps) and of the excitations, None for one irrep, and the poles of G^(1) by
    #: irrep, as they are for a subclass that does not set them (CBB2Cycle2)
    irreps = exc = poles = None

    def __init__(self, start, coupling=1.0, workers=1):
        if start.kind not in ('HF', 'static'):
            raise ValueError(f"SGILCycle2 takes an (HF) or a static start, got {start.kind!r}")
        if start.kind == 'static' and coupling != 1.0:
            raise ValueError('a static start is made at the coupling 1, and its U and V have no other')
        self.start, self.coupling = start, coupling
        self.irreps = start.irreps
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
        if start.kind == 'static':
            self.dK, self.shift = start.kernel_difference(self.eri), start.shift
            if self.dK is not None:
                self.Kmat -= self.dK
        self._tdhf()
        self._upfold()

    @classmethod
    def from_backend(cls, alg, coupling=1.0):
        """Cycle 2 on a backend's own start and factors."""
        return cls(Start.from_backend(alg), coupling=coupling)

    def orbital_irreps(self):
        """The irreps of the orbitals (n,), one irrep (0) for all of them without a point group."""
        return np.zeros(self.n, dtype=int) if self.irreps is None else self.irreps

    # ------------------------------------------------------------------------------------------- TDHF
    def _tdhf(self, what='the start'):
        """TDHF at the levels e, its bosons and their couplings. what names it where it is refused."""
        n, o, v, s, eri, e = self.n, self.o, self.v, self.s, self.eri, self.e
        no, nv = len(o), len(v)
        J = eri[np.ix_(o, v, o, v)].reshape(no * nv, no * nv)                      # (ia|jb)
        Xab = eri[np.ix_(o, o, v, v)].transpose(0, 2, 1, 3).reshape(no * nv, no * nv)  # (ij|ab)
        Xib = eri[np.ix_(o, v, o, v)].transpose(0, 3, 2, 1).reshape(no * nv, no * nv)  # (ib|ja)
        D = (e[v][None, :] - e[o][:, None]).ravel()
        self.A = np.diag(D) + s * J - Xab
        self.Bm = s * J - Xib
        if self.dK is not None:                                                    # U in the place of v in Xab and Xib
            dK = self.dK.reshape(n, n, n, n)
            self.A -= dK[np.ix_(o, v, o, v)].reshape(no * nv, no * nv)
            self.Bm -= dK[np.ix_(o, v, v, o)].transpose(0, 1, 3, 2).reshape(no * nv, no * nv)
        # one Casida problem per pair irrep of the excitations (i, a), all sorted together by their energies
        orb = self.orbital_irreps()
        pair = (orb[o][:, None] ^ orb[v][None, :]).ravel()
        parts = [(y, np.flatnonzero(pair == y)) for y in np.unique(pair)]
        solved = [casida_from_matrices(self.A[np.ix_(ov, ov)], self.Bm[np.ix_(ov, ov)], True, what)
                  for _, ov in parts]
        om = np.concatenate([got[0] for got in solved])
        order = np.argsort(om.real, kind='stable')
        XpY, XmY = np.zeros((2, no * nv, no * nv), dtype=np.result_type(*[got[1] for got in solved]))
        at = 0
        for (_, ov), (_, P, M) in zip(parts, solved):
            XpY[ov, at:at + len(ov)], XmY[ov, at:at + len(ov)] = P, M
            at += len(ov)
        om, XpY, XmY = om[order], XpY[:, order], XmY[:, order]
        self.exc = np.concatenate([np.full(len(ov), y) for y, ov in parts])[order]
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

    def static_response(self, W, rho):
        """W + (K_HF - K) rho for one-body matrices W and rho (..., n, n). Cycle 1's own static part is Hartree-Fock's
        whatever the start, so where the start's vertex W = g + K rho enters a block between orbitals, the change of
        that part takes the full kernel. From (HF) this is W."""
        return W if self.dK is None else W + (rho.reshape(-1, self.n ** 2) @ self.dK.T).reshape(rho.shape)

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
        """Cycle 1 upfolded (module docstring): the satellites (D, Cb, C), the poles of G^(1) by irrep (_solve_irreps),
        the vertex's arrays by irrep (point_group.VertexTables) and factors, {pair irrep: its Coulomb factors F^Q}."""
        n, nS, e, Om = self.n, self.nS, self.e, self.Om
        hole = np.arange(n) < self.nocc
        self.hole = hole
        self.D = np.where(hole[:, None], e[:, None] - Om[None, :], e[:, None] + Om[None, :]).ravel()
        self.Cb = self.tS.transpose(1, 2, 0).reshape(n, n * nS)
        self.C = np.where(hole[:, None, None], self.kap.transpose(1, 0, 2),
                          self.kapt.transpose(1, 0, 2)).reshape(n * nS, n)
        self.N1 = n * (1 + nS)
        self.sym = RowIrreps(self.orbital_irreps(), np.zeros(nS, dtype=int) if self.exc is None else self.exc,
                             self.nocc)
        self._solve_irreps()
        self.tables = VertexTables(self, self.sym)
        self.factors = self.sym.groups(np.zeros(len(self.F), dtype=int) if self.irreps is None
                                       else self.start.factor_irreps)

    def _solve_irreps(self):
        """The poles of G^(1) by irrep (point_group.IrrepPoles, a list over the irreps, None without orbitals), the
        blocks of H1 diagonalized over forked workers (lever L2), and the list of all of them, E, f and bright, in the
        order of Re E, with pole_irrep and pole_col the irrep of each and its place among that irrep's. The satellites
        of an irrep without orbitals couple to nothing: they are poles D_k that do not reach the orbitals."""
        sym, D = self.sym, self.D
        sizes = [sym.rows[h].size for h in sym.coupled]
        forked = forking(self.workers, len(sizes))
        kind = np.result_type(self.Cb, self.C, self.D)
        got = [[task_array(True, (m,)), task_array(True, (m, m), kind), task_array(True, (m, m), kind),
                task_array(True, (2, m), int)] if forked else None for m in sizes]

        def solve(i):
            h = sym.coupled[i]
            solved = IrrepPoles.solve(self._block_matrix(h), sym.rows[h].n, self.mu)
            if not forked:
                got[i] = solved
                return
            for out, x in zip(got[i], solved):
                out[...] = x
        each_task(solve, len(sizes), self.workers, name=lambda i: f'the poles of G^(1) of the irrep {sym.coupled[i]}')
        self.poles = [None] * sym.g
        for h, arrays in zip(sym.coupled, got):
            self.poles[h] = IrrepPoles(h, *arrays, sym.rows[h].n, self.mu)
        found = [D[sym.rows[h].sat] if x is None else x.E for h, x in enumerate(self.poles)]
        E = np.concatenate(found)
        order = np.argsort(E.real, kind='stable')
        place = np.empty(len(E), dtype=int)
        place[order] = np.arange(len(E))
        self.E = E[order]
        # complex conjugate pairs (Sigma^(1)'s negative residues allow them) keep the T = 0 occupation of their real
        # part, the limit of the Fermi function at complex E. A pole whose real part is at mu has none
        gap_check(self.E.real - self.mu, 'a pole of G^(1) at the chemical potential')
        self.n_complex = int(np.sum(np.abs(self.E.imag) > CLOSED_FORMS_REAL_TOL))
        self.f = (self.E.real < self.mu).astype(float)
        self.bright = np.zeros(len(E), dtype=bool)
        self.pole_irrep = np.repeat(np.arange(sym.g), [len(x) for x in found])[order]
        self.pole_col = np.concatenate([np.arange(len(x)) for x in found])[order]
        self._places = np.split(place, np.cumsum([len(x) for x in found])[:-1])
        for x, at in zip(self.poles, self._places):
            if x is not None:
                x.at = at
                self.bright[at] = x.bright
        self._count_crossed()

    def _count_crossed(self):
        """Set crossed_mu, how many poles of G^(1) have crossed mu: in each irrep the number of poles below mu against
        that of the zeroth-order energies below it (the start's levels and the satellites), the differences added up. A
        level that a static start's shift or Sigma^(1) carries over mu takes its electron out of the density of cycle 1
        and out of the occupied poles, and cycle 2 is then not that of the molecule. The named flag
        'hedin_poles_crossed_mu' says so, and the numbers are left as they are."""
        def below(x):
            return np.count_nonzero(np.real(x) < self.mu)
        rows = [(self.poles[h].E, self.sym.rows[h]) for h in self.sym.coupled]
        self.crossed_mu = sum(abs(below(E) - below(self.e[row.orbs]) - below(self.D[row.sat])) for E, row in rows)
        if self.crossed_mu:
            flag('hedin_poles_crossed_mu', f'{self.crossed_mu} of the poles of G^(1) lie on the other side of the '
                 f'chemical potential than the levels and satellites of the start that they come from: cycle 1 does '
                 f'not hold the electrons of the start, and cycle 2 is not that of the molecule', RuntimeWarning,
                 stacklevel=5)

    def _block_matrix(self, h):
        """The block of H1 on the rows of the irrep h, its orbitals first."""
        row = self.sym.rows[h]
        n = row.n
        H = np.diag(np.concatenate([self.e[row.orbs], self.D[row.sat]]).astype(np.result_type(self.Cb, self.C, self.D)))
        H[:n, n:], H[n:, :n] = self.Cb[np.ix_(row.orbs, row.sat)], self.C[np.ix_(row.sat, row.orbs)]
        if self.shift is not None:
            H[:n, :n] += self.shift_on(h)
        return H

    def shift_on(self, h):
        """The static start's shift on the orbitals of the irrep h, None from (HF)."""
        return None if self.shift is None else self.shift[np.ix_(self.sym.orbs[h], self.sym.orbs[h])]

    def _whole(self, name):
        """The right ('R') or left ('L') eigenvectors of all irreps as columns (N1, N1), the orbitals first and the
        satellites k = r n_S + S after them, the poles in the order of E."""
        sym, blocks = self.sym, []
        for row, x, at in zip(sym.rows, self.poles, self._places):
            M = np.eye(row.size) if x is None else x.vectors()[name == 'L']
            blocks.append((np.concatenate([row.orbs, self.n + row.sat]), at, M))
        out = np.zeros((self.N1, self.N1), dtype=np.result_type(*[M for _, _, M in blocks]))
        for i, at, M in blocks:
            out[np.ix_(i, at)] = M
        return out

    @cached_property
    def R(self):
        """The right eigenvectors R_m of H1 as columns (N1, N1), assembled from the irreps' blocks when first asked
        for: the dense paths take them, the one-orbital path, chi_at and route C the blocks."""
        return self._whole('R')

    @cached_property
    def L(self):
        """The left eigenvectors L_m of H1 as columns (N1, N1), L^T R = 1, assembled as R is."""
        return self._whole('L')

    @cached_property
    def H1(self):
        """Cycle 1's upfolded matrix [[diag e, Cb], [C, diag D]] (N1, N1), with a static start's shift added to diag e,
        assembled when first asked for."""
        n = self.n
        H = np.diag(np.concatenate([self.e, self.D]).astype(np.result_type(self.Cb, self.C, self.D)))
        H[:n, n:], H[n:, :n] = self.Cb, self.C
        if self.shift is not None:
            H[:n, :n] += self.shift
        return H

    def sigma1(self):
        """Delta Sigma^(1) = Vd (z - D)^-1 V as a PoleSum, the cycle-1 self-energy of the upfolded form, with a static
        start's shift as its static part."""
        res = self.Cb.T[:, :, None] * self.C[:, None, :]
        return PoleSum(np.zeros((self.n, self.n)) if self.shift is None else self.shift, self.D, res)

    def cycle1_quasiparticle(self, p, out=None):
        """Cycle 1's Root of the orbital p, w = e_p + Delta Sigma^(1)_pp(w), by the rule of `quasiparticle`, from the
        pp element of `sigma1` alone. out (a dict) receives paired_root's record."""
        none, res = np.zeros(0, dtype=complex), self.Cb[p] * self.C[:, p]
        static = np.zeros((1, 1)) if self.shift is None else self.shift[p, p].reshape(1, 1)
        return paired_root(p, float(self.e[p]), PairedPoleSum(static, self.D, res[:, None, None], (none, none, none)),
                           out=out, z_max=CLOSED_FORMS_Z_MAX)

    def line1(self):
        """G^(1) as a PoleSum: residues R_m L_m^T on the first n rows at E_m."""
        n = self.n
        return PoleSum(np.zeros((n, n)), self.E, np.einsum('pm,qm->mpq', self.R[:n], self.L[:n]))

    def density1(self, hermitian=True):
        """G^(1)'s density at T = 0, rho_pq = sum_(f_m = 1) R_m,p L_m,q, its Hermitian part as the backend's
        Line.density takes it (hermitian=True), or as it stands."""
        n = self.n
        if self.poles is None:
            occ = self.f.astype(bool)
            rho = self.R[:n, occ] @ self.L[:n, occ].T
        else:
            parts = [(self.sym.orbs[h], self.poles[h]) for h in self.sym.coupled]
            rho = np.zeros((n, n), dtype=np.result_type(*[x.Rn for _, x in parts]))
            for p, x in parts:
                rho[np.ix_(p, p)] = x.Rn[:, x.occupied] @ x.Ln[x.occupied]
        return 0.5 * (rho + rho.T) if hermitian else rho

    def sigma_hf_change(self, hermitian=True):
        """Sigma_HF[G^(1)] - Sigma_HF[G^(0)] on the full factors, as the backend's sigma_h and sigma_x take it. A static
        start's shift is added, Sigma_HF[G^(0)] less the start's self-energy, so that this is the static part of
        Sigma^(2) - Sigma^(0) from any start."""
        n = self.n
        drho = self.density1(hermitian) - np.diag((np.arange(n) < self.nocc).astype(float))
        B = self.F_hf
        hart = self.s * np.einsum('Ppq,P->pq', B, np.einsum('Psr,rs->P', B, drho))
        change = hart - (B @ drho @ B).sum(axis=0)
        return change if self.shift is None else change + self.shift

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
        (<V|gamma-_T>, <V~|gamma+_T>) that the two-boson terms carry. parts: a subset of 'pp' (the PP block W, from a
        static start with `static_response`), 'b' and 'c' (derivation section 5)."""
        n, nS, o, v = self.n, self.nS, self.o, self.v
        k = Dr.shape[0]
        out = Blocks(n, nS, self.nocc)
        if 'pp' in parts:
            out.pp = W.copy() if self.dK is None else self.static_response(W, Dr)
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

    def irrep_vertex(self, hx, g, w, rows=None, bare=None):
        """H(w) of blocks_at irrep by irrep, a point_group.IrrepVertex, for the ends g (k, pairs) given on the pairs of
        their one pair irrep hx, for the row irreps `rows` (all with orbitals when None). bare (k, pairs) is taken out
        of the PP block."""
        sym, tab = self.sym, self.tables
        ai, ia, Om = g[:, sym.ai[hx]], g[:, sym.ia[hx]], self.Om[sym.excs[hx]]
        X, Y = tab.X[hx], tab.Y[hx]
        a = (ai @ X.T + ia @ Y.T) / (w - Om)                                        # <S|g> / (w - Omega_S)
        b = (ai @ Y.T + ia @ X.T) / (w + Om)
        W = g + a @ tab.kap[hx] - b @ tab.kapt[hx]
        return IrrepVertex(sym, tab, self.Om, hx, a @ X - b @ Y, a @ Y - b @ X, W, W if bare is None else W - bare, w,
                           rows)

    def vertex_at(self, g, z, w, parts=('a', 'b', 'c')):
        """R^(1)[g](z, w) by parts: a dict over the parts asked, each (k, len(z), n, n), g the ends (k, n, n), z an
        array of fermion points and w one transferred frequency. Part a is K_HF drho, the change of cycle 1's static
        part, b and c the folded Jout(z + w)^T H_part(w) J(z)."""
        g = np.asarray(g)
        z = np.atleast_1d(z)
        out = {}
        if 'a' in parts:
            Dr = self.drho(g, w)
            out['a'] = np.repeat(self.static_response(self.K(Dr), Dr)[:, None], len(z), axis=1)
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
        satellite region (H2O/6-31G: 9.4e-7 Ha apart at +117 eV). A pole at Omega_S and one at Omega_V + Omega_T stay
        two poles down to CLOSED_FORMS_TRIPLE_GAP, where sigma_c refuses them at CLOSED_FORMS_CONFLUENT_GAP: in
        aug-cc-pVTZ about one triple a molecule lies within the latter by accident.

        Irreps (lever L4, point_group). With h(p) the irrep of p, a pole m of the irrep h(m) meets the ends t of that
        irrep alone, and every row L_m^T H that enters has its columns in the irrep h(p). So the pole at +-Omega_S takes
        only the poles m with h(m) = h(p) ^ h(S), the one at +-(Omega_V + Omega_T) those with h(m) = h(p) ^ h(V) ^ h(T),
        and the satellites D_k those of the irrep h(p). The other combinations, whose residues vanish, are not listed.

        Returns (poles, residues, pairs) with pairs = (a, b, A), and the counts as a fourth item if asked."""
        pos, res, pairs, acc, sets, P_at = self._one_boson_poles(p)
        nF1, Dp, Cp = sum(map(len, pos)), *self._satellites(p)
        for hm, sign, size in self._two_boson_runs(p):
            c, ms_all = sets[hm, sign < 0]
            # in chunks of the poles m (lever L3): about ten arrays (m, T, V) and four over the satellites at a time
            for ms in chunks(ms_all, 16 * (10 * size + 4 * len(self.sym.rows[hm].sat)), self.chunk_mb):
                parts, near = self._two_boson_poles(p, hm, ms, c, sign, P_at, Cp, acc)
                for got, new in zip(pairs, near):
                    got.append(new)
                for z, r in parts:
                    pos.append(z.ravel())
                    res.append(r.ravel())
                    nF1 += z.size
        pos.append(Dp)
        res.append(acc * Cp)
        pos, res = np.concatenate(pos), np.concatenate(res)
        pairs = tuple(np.concatenate(x) if x else np.zeros(0, dtype=complex) for x in pairs)
        if return_counts:
            return pos, res, pairs, {'F1': nF1, 'F3': len(Dp), 'pairs': len(pairs[0])}
        return pos, res, pairs

    def _satellites(self, p):
        """(D_k, C_kp) over the satellites k of the irrep of the orbital p, the columns of every row L_m^T H."""
        sat = self.sym.rows[int(self.sym.orb[p])].sat
        return self.D[sat], self.C[sat, p]

    def _pole_sets(self, hm, neg):
        """(c, ms): c_m = f_m - h_nu for the poles m of the irrep hm, at a pole w_nu of H of negative sign where neg,
        and the bright poles m where it is not zero."""
        c = self.poles[hm].f - float(neg)
        return c, np.flatnonzero((c != 0) & self.poles[hm].bright)

    def _two_boson_runs(self, p):
        """[(h(m), sign, the number of pairs (T, V) of excitations)] of the poles E_m - sign (Omega_V + Omega_T) of the
        orbital p."""
        exc, hp = [len(S) for S in self.sym.excs], int(self.sym.orb[p])
        return [(hm, sign, sum(exc[hT] * exc[hT ^ hm ^ hp] for hT in range(self.sym.g)))
                for sign in (1, -1) for hm in self.sym.coupled]

    def _one_boson_poles(self, p):
        """The part of `sigma_c_diagonal` before the two-boson poles: (pos, res, pairs, acc, sets, P_at) with lists of
        arrays, the poles at E_m -+ Omega_S with their residues and the pair terms, the coefficients acc of the
        satellites D_k as far as these poles give them, `_pole_sets` by (h(m), neg), and the coefficients of the
        two-boson terms at their poles, (Pm, Ppt) [t, T, V] by the irreps of t and T."""
        sym, tab, Om = self.sym, self.tables, self.Om
        hp = int(sym.orb[p])
        dst = sym.rows[hp]                                                          # the columns of every row L^T H
        n_p, at_p = dst.n, int(np.searchsorted(dst.orbs, p))
        Dp, Cp = self._satellites(p)                                                # [k] over the irrep's satellites
        ends = self.eri[p]                                                          # [t] = (pt|..)
        cp, cm = self.proj(ends)                                                    # (t, S)
        pos, res = [], []
        pairs = ([], [], [])                                                        # (a, b, A) of the pair terms
        acc = np.zeros(len(dst.sat), dtype=complex)                                 # F3 coefficients [k]
        # H_inf: the ends with Dr = 0, its bare PP block left out (Sigma_x's). Its part sum_tm R_tm (-f_m) [L_m^T
        # H_inf,t]_k takes the sum over the poles m first, W_t = sum_m (-f_m) R_tm L_m^T, a row per end t, and builds
        # the blocks a chunk of ends at a time (the cost note's lever L3)
        P0 = {}                                                                     # {(h(t), h(T)): (Pm, Ppt)}
        for ht in sym.coupled:
            hx, ts, x = ht ^ hp, sym.orbs[ht], self.poles[ht]
            W = -x.projector_rows()
            g, got = sym.pairs(ends[ts], hx), []
            for at in chunks(len(ts), sym.vertex_bytes(hx, [ht]), self.chunk_mb):
                H = IrrepVertex(sym, tab, Om, hx, None, None, g[at], rows=[ht])
                acc += np.einsum('tkt->k', H.left(ht, W[at].T)[:, n_p:])
                got.append(H)
            for hT in range(sym.g):
                P0[ht, hT] = np.concatenate([H.Pm[hT] for H in got]), np.concatenate([H.Ppt[hT] for H in got])
        # the poles at +-Omega_S: unit pieces (Dr, W) = (rho+_S, kappa^S) and (rho-_S, kappa~^S), taken S by S, '+'
        # before '-', in CLOSED_FORMS_FORK_BLOCKS blocks of contiguous pieces, each block's F3 sums in a row of its own
        # (lever L2), the blocks of the pieces built a chunk of pieces at a time and their left products taken a chunk
        # of poles m at a time (lever L3)
        units = [(hS, i, neg) for hS in range(sym.g) if sym.rows[hS ^ hp].n
                 for i in range(len(sym.excs[hS])) for neg in (False, True)]        # neg: w_nu = -Omega_S
        sets = {}                                                                   # (c, the poles m) of an irrep
        for ht in sym.coupled:
            for neg in (False, True):
                sets[ht, neg] = self._pole_sets(ht, neg)

        def unit(q):
            """(w_nu, h(t), c, the poles m) of the unit piece q."""
            hS, i, neg = units[q]
            w_nu = Om[sym.excs[hS][i]]
            return (-w_nu if neg else w_nu), hS ^ hp, *sets[hS ^ hp, neg]

        def unit_vertex(qs):
            """The vertex of the unit pieces qs, all of one irrep, each at its own pole."""
            hS = units[qs[0]][0]
            i, neg = (np.array(x) for x in zip(*[units[q][1:] for q in qs]))
            X, Y, kap, kapt = tab.X[hS][i], tab.Y[hS][i], tab.kap[hS][i], tab.kapt[hS][i]
            minus = neg[:, None]
            W = np.where(minus, kapt, kap)
            return IrrepVertex(sym, tab, Om, hS, np.where(minus, Y, X), np.where(minus, X, Y), W, W,
                               np.array([unit(q)[0] for q in qs]), [hS ^ hp])

        def weights(q, ht, c, ms):
            """c_m <S|g_m> of the unit piece q (-c_m <S~|g_m> at -Omega_S) for the poles ms."""
            hS, i, neg = units[q]
            ts, S = sym.orbs[ht], sym.excs[hS][i]
            return c[ms] * ((-cm[ts, S] if neg else cp[ts, S]) @ self.poles[ht].Rn[:, ms])

        offs = np.concatenate([[0], np.cumsum([len(unit(q)[3]) for q in range(len(units))])]).astype(int)
        # the pairs E_m - w_nu = D_k within CLOSED_FORMS_CONFLUENT_GAP, found here and closed after the blocks
        near_at = {}
        for q in range(len(units)):
            w_nu, ht, _, ms = unit(q)
            i, k = near_pairs(self.poles[ht].E[ms], Dp, w_nu)
            if len(i):
                near_at[q] = (i, k)
        blocks = np.array_split(np.arange(len(units)), max(1, min(len(units), CLOSED_FORMS_FORK_BLOCKS)))
        forked = forking(self.workers, len(blocks))
        res_u = task_array(forked, int(offs[-1]))
        acc_b = task_array(forked, (len(blocks), len(dst.sat)))
        kind = float if tab.real else complex
        Pu = {}                                                                     # Pm, Ppt [neg, S, T, V] by irreps
        for hS in sorted({hS for hS, _, _ in units}):
            for hT in range(sym.g):
                shape = (2, len(sym.excs[hS]), len(sym.excs[hT]), len(sym.excs[hT ^ hS]))
                Pu[hS, hT] = task_array(forked, shape, kind), task_array(forked, shape, kind)

        def unit_block(b):
            for hS, run in groupby(blocks[b], key=lambda q: units[q][0]):
                ht = hS ^ hp
                x = self.poles[ht]
                for qs in chunks(np.array(list(run)), sym.vertex_bytes(hS, [ht]), self.chunk_mb):
                    H = unit_vertex(qs)
                    for j, q in enumerate(qs):
                        _, i, neg = units[q]
                        for hT in range(sym.g):
                            Pu[hS, hT][0][int(neg), i], Pu[hS, hT][1][int(neg), i] = H.Pm[hT][j], H.Ppt[hT][j]
                        w_nu, _, c, ms_all = unit(q)
                        for at in chunks(len(ms_all), 96 * dst.size, self.chunk_mb):   # positions in ms_all
                            ms = ms_all[at]
                            Y = x.left(H, ms, slice(j, j + 1))[0]                   # (the columns, m)
                            wt = weights(q, ht, c, ms)
                            den = Dp[:, None] - x.E[ms] + w_nu
                            YQ = Y[n_p:]
                            far = ~(np.abs(den) < CLOSED_FORMS_CONFLUENT_GAP)
                            YQd = np.divide(YQ, den, out=np.zeros(YQ.shape, np.result_type(YQ, den)), where=far)
                            acc_b[b] += YQd @ wt
                            res_u[offs[q] + at] = wt * (Y[at_p] - Cp @ YQd)

        each_task(unit_block, len(blocks), self.workers, name=lambda b: f'the unit poles of block {b}')
        for q in range(len(units)):
            w_nu, ht, _, ms = unit(q)
            if len(ms):
                pos.append(self.poles[ht].E[ms] - w_nu)
        res.append(np.array(res_u))
        for row in acc_b:
            acc += row
        for q in sorted(near_at):
            i, k = near_at[q]
            w_nu, ht, c, ms_all = unit(q)
            x, rows = self.poles[ht], np.unique(i)
            Y = x.left(unit_vertex([q]), ms_all[rows])[0]
            ms = ms_all[i]
            pairs[0].append(x.E[ms] - w_nu)
            pairs[1].append(Dp[k])
            pairs[2].append(weights(q, ht, c, ms) * Y[n_p + k, np.searchsorted(rows, i)] * Cp[k])
        # the two-boson poles at +-(Omega_V + Omega_T), V <= T: their coefficients at the pole (pole_blocks), from Pm at
        # '+' and Ppt at '-'
        P_at = {}
        for (ht, hT), (Pm, Ppt) in P0.items():
            hS = ht ^ hp
            ts, S = sym.orbs[ht], sym.excs[hS]
            a = Om[sym.excs[hT]][:, None] + Om[sym.excs[hT ^ hS]][None, :]          # [T, V]
            if len(S) and a.size:
                below, above = a[None] - Om[S][:, None, None], a[None] + Om[S][:, None, None]     # [S, T, V]
                gap_check(below, 'Omega_S against Omega_V + Omega_T', CLOSED_FORMS_TRIPLE_GAP)
                plus, minus = cp[np.ix_(ts, S)], cm[np.ix_(ts, S)]
                (Pm_p, Pm_m), (Pt_p, Pt_m) = Pu[hS, hT]
                Pm = Pm + np.tensordot(plus, Pm_p / below, 1) - np.tensordot(minus, Pm_m / above, 1)
                Ppt = Ppt - np.tensordot(plus, Pt_p / above, 1) + np.tensordot(minus, Pt_m / below, 1)
            P_at[ht, hT] = Pm, Ppt
        return pos, res, pairs, acc, sets, P_at

    def _two_boson_poles(self, p, hm, ms, c, sign, P_at, Cp, acc):
        """The poles E_m - sign (Omega_V + Omega_T), V <= T, of the poles ms of the irrep hm, by the irreps of T and V:
        ([(poles, residues)], pairs), arrays (m, the pairs V <= T), and `_duo`'s pair terms as three arrays (a, b, A).
        The satellites get their part of the coefficients acc."""
        sym, Om, hp, x = self.sym, self.Om, int(self.sym.orb[p]), self.poles[hm]
        # '+' (Pm, occupied satellites, kappa of the virtual rows) and '-' (Ppt, the other sides)
        kap, Q, near, parts = self.kap if sign > 0 else self.kapt, {}, [], []
        for hT in self._duos(p, hm):
            Q[hT], got = self._duo(p, hm, hT, ms, c, sign, kap, P_at[hm, hT][int(sign < 0)], Cp, acc)
            near += [got] if got else []
        for hT in Q:
            hV = hT ^ hm ^ hp
            if hV < hT:
                continue
            a = Om[sym.excs[hT]][:, None] + Om[sym.excs[hV]][None, :]
            pair = Q[hT] + Q[hV].transpose(0, 2, 1)                                 # V and T, V <= T, in either order
            if hV == hT:
                i = np.arange(len(a))
                pair[:, i, i] /= 2
                iu = np.triu_indices(len(a))
                a, pair = a[iu], pair[:, iu[0], iu[1]]
            parts.append((x.E[ms, None] - sign * a.ravel()[None, :], sign * c[ms, None] * pair.reshape(len(ms), -1)))
        return parts, [np.concatenate(got) for got in zip(*near)]

    def _duos(self, p, hm):
        """The irreps h(T) of the two-boson poles E_m -+ (Omega_V + Omega_T) of the poles m of the irrep hm."""
        exc, hp = self.sym.excs, int(self.sym.orb[p])
        return [hT for hT in range(self.sym.g) if len(exc[hT]) * len(exc[hT ^ hm ^ hp])]

    def _duo(self, p, hm, hT, ms, c, sign, kap, Pat, Cp, acc):
        """The two-boson poles E_m - sign (Omega_V + Omega_T) of the poles ms of the irrep hm and the excitations T of
        the irrep hT for `sigma_c_diagonal`: (Q [m, T, V], pairs), the residue of the pole is sign c_m (Q_TV + Q_VT), or
        sign c_m Q_TT at V = T, with
            Q_TV = C_TV (sum_r L_m,(rT) kap^V_rp + sum_r G_rT / (E_m - sign Omega_T - e_r) C_(rV),p),
        C_TV = sum_t R_tm Pat_tTV and G_rT = sum_u L_um (ur|T), r of the irrep h(T) ^ h(m), in the first sum on the side
        of kap and in the second on the other. The satellites (r, V) of the second sum get their part of the F3
        coefficients acc. A denominator below CLOSED_FORMS_CONFLUENT_GAP leaves both and goes to the pair terms
        (a, b, A) of E_m - sign (Omega_V + Omega_T) and D_(rV), for every V."""
        sym, x, Om = self.sym, self.poles[hm], self.Om
        src, dst, hr = sym.rows[hm], sym.rows[sym.orb[p]], hT ^ hm
        T, V, us, E = sym.excs[hT], sym.excs[hT ^ hm ^ sym.orb[p]], src.orbs, x.E[ms]
        CTV = np.tensordot(x.Rn[:, ms].T, Pat, 1)                                   # [m, T, V]
        Q, near = np.zeros(CTV.shape, dtype=complex), []
        if not len(sym.orbs[hr]):
            return Q, near
        s, d = src.slabs[hr], dst.slabs[hr]
        occ, vir = (slice(0, s.no), sym.occ[hr]), (slice(s.no, s.nr), sym.vir[hr])
        (side, rows), (across, others) = (occ, vir) if sign > 0 else (vir, occ)
        if len(others):
            LQ = x.left_rows(ms)[:, src.n + s.start:src.n + s.stop].reshape(len(ms), s.nr, s.m)[:, across]
            Q += CTV * np.einsum('mrT,Vr->mTV', LQ, kap[np.ix_(V, others)][:, :, p], optimize=True)
        if len(rows):
            CpV = Cp[d.start:d.stop].reshape(d.nr, d.m)[side]                       # [r, V]
            den = E[:, None, None] - sign * Om[T][None, None, :] - self.e[rows][None, :, None]          # [m, r, T]
            Gr = np.einsum('mu,Tur->mrT', x.Ln[ms], self.tS[np.ix_(T, us, rows)], optimize=True)
            close = np.abs(den) < CLOSED_FORMS_CONFLUENT_GAP
            if close.any():
                mi, ri, Ti = np.nonzero(close)
                near = [(E[mi, None] - sign * (Om[T[Ti], None] + Om[V][None, :])).ravel(),
                        (self.e[rows][ri, None] - sign * Om[V][None, :]).ravel(),
                        (sign * c[ms[mi], None] * CTV[mi, Ti] * Gr[mi, ri, Ti][:, None] * CpV[ri]).ravel()]
            Gd = np.divide(Gr, den, out=np.zeros(Gr.shape, dtype=np.result_type(Gr, den)), where=~close)
            Q += CTV * np.einsum('mrT,rV->mTV', Gd, CpV, optimize=True)
            view = acc[d.start:d.stop].reshape(d.nr, d.m)                           # a view of acc
            view[side] -= sign * np.einsum('m,mTV,mrT->rV', c[ms], CTV, Gd, optimize=True)
        return Q, near

    def sigma_diagonal(self, p, hermitian=True):
        """(Sigma^(2) - Sigma^(0))_pp as a 1 x 1 PairedPoleSum: the HF change on G^(1)'s density plus
        sigma_c_diagonal."""
        pos, res, pairs = self.sigma_c_diagonal(p)
        return PairedPoleSum(np.array([[self.sigma_hf_change(hermitian)[p, p]]]), pos, res[:, None, None], pairs)

    def pole_count(self, p):
        """The number of poles that sigma_c_diagonal lists for the orbital p, without its pair terms."""
        exc, hp = [len(S) for S in self.sym.excs], int(self.sym.orb[p])
        count = len(self._satellites(p)[0])
        for h in self.sym.coupled:
            pairs = sum(exc[hT] * (exc[hT] + 1) // 2 if h == hp else exc[hT] * exc[hT ^ h ^ hp] * (hT < hT ^ h ^ hp)
                        for hT in range(self.sym.g))
            count += sum(len(self._pole_sets(h, neg)[1]) for neg in (False, True)) * (exc[h ^ hp] + pairs)
        return count

    def sigma_near(self, p, hermitian=True):
        """(Sigma^(2) - Sigma^(0))_pp near its level as a NearPoleSum: sigma_diagonal's list, of which the poles within
        2 HEDIN_QP_WINDOW of the level are held and the others go into their sum as they come. The two-boson poles,
        nearly all of a long list, are made in CLOSED_FORMS_FORK_BLOCKS blocks on self.workers forked processes (lever
        L2), each block with sums of its own, so that the workers give the serial numbers bitwise."""
        sym, Om, reach = self.sym, self.Om, HEDIN_QP_WINDOW
        static = self.sigma_hf_change(hermitian)[p, p]
        level, hp = float(self.e[p] + static.real), int(sym.orb[p])
        pos, res, pairs, acc, sets, P_at = self._one_boson_poles(p)
        Dp, Cp = self._satellites(p)

        def split(z, r, far):
            """The poles near the level, as (z, r), and the others added to far."""
            near = np.abs(z.real - level) <= 2.0 * reach
            far.add(z[~near], r[~near])
            return z[near], r[near]

        # the tasks: the poles m of a run in the chunks of sigma_c_diagonal, the real poles of G^(1) apart from the
        # complex ones, so that they take real arithmetic
        runs, tasks = self._two_boson_runs(p), []
        for hm, sign, size in runs:
            ms, real = sets[hm, sign < 0][1], self.poles[hm].E.imag == 0.0
            for some in (ms[real[ms]], ms[~real[ms]]):
                tasks += [(hm, sign, at) for at in chunks(some, 16 * (10 * size + 4 * len(sym.rows[hm].sat)),
                                                          self.chunk_mb)]
        # at least as many near poles as a task has: Omega_V + Omega_T of the pairs V <= T, ascending, about E_m - level
        sums = {}
        for hm in sym.coupled:
            a = [np.add.outer(Om[sym.excs[hT]], Om[sym.excs[hT ^ hm ^ hp]]) for hT in self._duos(p, hm)
                 if hT <= hT ^ hm ^ hp]
            sums[hm] = np.sort(np.concatenate([x.ravel().real for x in a])) if a else np.zeros(0)

        def most(hm, sign, ms):
            x, wide = sign * (self.poles[hm].E[ms].real - level), 2.0 * reach + CLOSED_FORMS_CONFLUENT_GAP
            return int(np.sum(np.searchsorted(sums[hm], x + wide) - np.searchsorted(sums[hm], x - wide)))

        blocks = np.array_split(np.arange(len(tasks)), max(1, min(len(tasks), CLOSED_FORMS_FORK_BLOCKS)))
        offs = np.concatenate([[0], np.cumsum([sum(most(*tasks[i]) for i in b) for b in blocks])]).astype(int)
        forked, far = forking(self.workers, len(blocks)), _FarSum(level, reach)
        held, ends = task_array(forked, (2, int(offs[-1]))), task_array(forked, len(blocks), int)
        far_b, largest_b = task_array(forked, (len(blocks),) + far.values.shape), task_array(forked, len(blocks), float)
        acc_b = task_array(forked, (len(blocks), len(acc)))

        def block(b):
            rest, mine, at = _FarSum(level, reach), held[:, offs[b]:offs[b + 1]], 0     # one pole too many raises
            for hm, sign, ms in (tasks[i] for i in blocks[b]):
                for z, r in self._two_boson_poles(p, hm, ms, sets[hm, sign < 0][0], sign, P_at, Cp, acc_b[b])[0]:
                    z, r = split(z, r, rest)
                    mine[:, at:at + len(z)] = z, r
                    at += len(z)
            far_b[b], largest_b[b], ends[b] = rest.values, rest.largest, at

        each_task(block, len(blocks), self.workers, name=lambda b: f'the two-boson poles of block {b}')
        near = [held[:, a:a + k] for a, k in zip(offs[:-1], ends)]
        for row, values in zip(acc_b, far_b):
            acc += row
            far.values += values
        far.largest = float(largest_b.max(initial=0.0))
        near += [np.array(split(np.concatenate(pos), np.concatenate(res), far)), np.array(split(Dp, acc * Cp, far))]
        # the pair terms of `_duo`: found once more through the sorted satellites, for the poles m that have any
        for hm, sign, _ in runs:
            (c, ms), kap = sets[hm, sign < 0], self.kap if sign > 0 else self.kapt
            for hT in self._duos(p, hm):
                rows = (sym.occ if sign > 0 else sym.vir)[hT ^ hm]
                D = np.add.outer(self.e[rows], sign * Om[sym.excs[hT]]).ravel()
                i, _ = near_pairs(self.poles[hm].E[ms], D, 0.0, 2.0 * CLOSED_FORMS_CONFLUENT_GAP)
                if len(i):
                    got = self._duo(p, hm, hT, ms[np.unique(i)], c, sign, kap, P_at[hm, hT][int(sign < 0)], Cp,
                                    np.zeros_like(acc))[1]
                    for x, new in zip(pairs, got):
                        x.append(new)
        a, b, A = (np.concatenate(x) if x else np.zeros(0, dtype=complex) for x in pairs)
        close = np.minimum(np.abs(a - level), np.abs(b - level)) <= 2.0 * reach
        far.values += _pair_sums(far.nodes, a[~close], b[~close], A[~close])
        z, r = np.concatenate(near, axis=1)
        return NearPoleSum(np.array([[static]]), z, r[:, None, None], (a[close], b[close], A[close]), far,
                           self.pole_count(p))

    def quasiparticle(self, p, hermitian=True, scan=False, out=None, compress=None, z_max=CLOSED_FORMS_Z_MAX,
                      near=None):
        """(Root, sigma): the root of w = e_p + (Sigma^(2) - Sigma^(0))_pp(w) by `paired_root` and the 1 x 1
        PairedPoleSum it was taken on. The root kept is the one nearest the level with Z in [QP_WINDOW_Z_MIN, z_max],
        since Sigma^(2) has residues of both signs (CH2O's fourth level in 6-31G has Z = 1.05). Where there is none it
        is a satellite, and out['quasiparticle'] is False. scan=True goes to paired_root's scan at once (a check of the
        scan), out (a dict) receives the branch taken, and compress is paired_root's (None: by the number of real
        poles).

        near: whether sigma holds the poles near the level alone (sigma_near), a NearPoleSum. None takes that for a list
        of more than CLOSED_FORMS_LIST_MAX poles, unless z_max, scan or compress ask for the whole one."""
        if near is None:
            near = (z_max > 1.0 and not scan and compress is not False
                    and self.pole_count(p) > CLOSED_FORMS_LIST_MAX)
        sig = self.sigma_near(p, hermitian) if near else self.sigma_diagonal(p, hermitian)
        return paired_root(p, float(self.e[p]), sig, scan, out, compress, z_max=z_max), sig

    # ---------------------------------------------------------------------------- the density response
    def _bubble_parts(self):
        n, f, R, L = self.n, self.f, self.R, self.L
        dens = np.einsum('Pba,am,bn->Pmn', self.F, R[:n], L[:n], optimize=True)
        occ = f[None, :] - f[:, None]                                               # [m, n]: f_n - f_m
        return dens, occ

    def resolvent(self, h, z, near=None, transposed=False, zeros=None):
        """(z_a - H1)^-1 on the irrep h for the frequencies z (a,), closed on its orbitals, without the poles near[a]
        (their places among the irrep's), or (z_a - H1^T)^-1 with transposed. zeros is resolvent.Resolvent's."""
        row, x = self.sym.rows[h], self.poles[h]
        B, A = self.Cb[np.ix_(row.orbs, row.sat)], self.C[np.ix_(row.sat, row.orbs)]
        right, left = x.right_columns, x.left_columns
        if transposed:                                                              # the shift is symmetric
            B, A, right, left = A.T, B.T, left, right
        return Resolvent(self.e[row.orbs], B, A, self.D[row.sat], z, near, x.E, right, left, zeros, self.shift_on(h))

    def _occupied_lines(self, hx, w):
        """{h: (left, right)}, chi_at's resolvents for the ends of the pair irrep hx: left acts at E_m - w on the rows
        L_m^T H of the occupied poles m of h, right at E_n + w on the columns H R_n of those n of h ^ hx, both without
        the pairs (m, n) of occupied poles within CLOSED_FORMS_OCCUPIED_GAP of w, dark poles included. Their matrices
        are built on self.workers forked processes (lever L2)."""
        out, zeros = {}, partial(task_array, forking(self.workers, self.workers))
        for h in self.sym.coupled:
            x, y = self.poles[h], self.poles[h ^ hx]
            if y is None:
                continue
            ms, ns = np.flatnonzero(x.f), np.flatnonzero(y.f)                       # the occupied slice comes first
            close = np.abs(w - x.E[ms][:, None] + y.E[ns][None, :]) < CLOSED_FORMS_OCCUPIED_GAP
            out[h] = (self.resolvent(h ^ hx, x.E[x.occupied] - w, [ns[c] for c in close[x.occupied]], True, zeros),
                      self.resolvent(h, y.E[y.occupied] + w, [ms[c] for c in close.T[y.occupied]], zeros=zeros))
        parts = [(line, i) for pair in out.values() for line in pair for i in range(line.parts)]
        each_task(lambda k: parts[k][0].build(parts[k][1]), len(parts), self.workers, turns=True,
                  name=lambda k: f'part {k} of the resolvents of chi^(2) at w = {w:.6g}')
        return out

    def chi_at(self, w, irreps=None):
        """chi^(2)(w) (N_aux, N_aux) [P, Q], P the density end and Q the end of the vertex, at any w off its poles. It
        couples only factors of one pair irrep, and `irreps` names the pair irreps to take (None: all), the elements of
        the others left at zero.

        The bubble form sums over the pairs (m, n) of one occupied and one empty pole of G^(1),

            chi_PQ = s sum_ab F_P,ba Z_Q,ab,
            Z_Q,ab = sum_mn (f_n - f_m) R_am [L_m^T H_Q(w) R_n] L_bn / (w - E_m + E_n).

        For an occupied m the sum over the empty n is the one over all n, a resolvent at E_m - w, less the one over the
        occupied n, and the same holds for an occupied n with the resolvent at E_n + w. The two sums over occupied
        pairs cancel, so that

            Z_Q,ab = sum_(m occ) R_am [L_m^T H_Q (E_m - w - H1)^-1]_b + sum_(n occ) [(E_n + w - H1)^-1 H_Q R_n]_a L_bn

        meets the vertex with the occupied poles alone, which are n_o / n of all (2026-12-23). The occupied pairs within
        CLOSED_FORMS_OCCUPIED_GAP of w, whose terms are large, are left out of both sums (`resolvent.Resolvent`).

        The ends Q and the occupied poles go in chunks (lever L3), the ends in chunks of CLOSED_FORMS_ENDS_MB at most,
        so that there are enough for many workers. The resolvents and then the chunks of ends run on self.workers
        forked processes (lever L2), each chunk writing its own rows Q of Z. Inside a worker of a stage that is forked
        itself (route C's nodes) they run in turn."""
        n, F, sym = self.n, self.F, self.sym
        naux = F.shape[0]
        out = np.zeros((naux, naux), dtype=complex)
        for hx in (h for h in self.factors if irreps is None or h in irreps):
            qs = self.factors[hx]
            lines = self._occupied_lines(hx, w)
            pieces = chunks(len(qs), sym.vertex_bytes(hx), min(self.chunk_mb, CLOSED_FORMS_ENDS_MB))
            Z = task_array(forking(self.workers, len(pieces)), (len(qs), n, n))

            def ends(i):
                at = pieces[i]
                H = self.irrep_vertex(hx, sym.pairs(F[qs[at]], hx), w)
                for h, (left, right) in lines.items():
                    x, y = self.poles[h], self.poles[h ^ hx]
                    part = np.zeros((len(at), len(sym.orbs[h]), len(sym.orbs[h ^ hx])), dtype=complex)
                    for piece in self._occupied_pieces(x, len(at) * sym.rows[h ^ hx].size):
                        part += product(left(x.left(H, piece), piece), x.Rn[:, piece].T).transpose(0, 2, 1)
                    for piece in self._occupied_pieces(y, len(at) * sym.rows[h].size):
                        part += product(right(y.right(H, piece), piece), y.Ln[piece])
                    Z[np.ix_(at, sym.orbs[h], sym.orbs[h ^ hx])] = part
            each_task(ends, len(pieces), self.workers,
                      name=lambda i: f'chi^(2) at w = {w:.6g}, the ends {qs[pieces[i][0]]} to {qs[pieces[i][-1]]}')
            out[np.ix_(qs, qs)] = self.s * product(sym.pairs(F[qs].transpose(0, 2, 1), hx), sym.pairs(Z, hx).T)
        return out

    def _occupied_pieces(self, x, size):
        """The occupied poles of x (IrrepPoles) in slices whose vectors of `size` elements a pole, held about three
        times, take about chunk_mb MB."""
        return [slice(int(c[0]), int(c[-1]) + 1) for c in chunks(x.occupied.stop, 48 * size, self.chunk_mb)]

    def chi1_at(self, w, qs=slice(None)):
        """chi^(1)(w)_PQ = s sum_ab F^P_ab drho[F^Q](w)_ab, cycle 1's density response, by its poles +-Omega_S, for the
        factors qs (all by default) at both ends."""
        cp, cm = (x[qs] for x in self._factor_ends)
        return self.s * ((cp / (w - self.Om)) @ cp.T - (cm / (w + self.Om)) @ cm.T)

    @cached_property
    def _factor_ends(self):
        """(<S|F^Q>, <S~|F^Q>) of the factors, (N_aux, n_S) each."""
        return self.proj(self.F)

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
