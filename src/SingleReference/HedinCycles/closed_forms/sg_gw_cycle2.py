"""SG-Gamma/W's cycle 2 from (HF) at T = 0 in closed form (milestone 2b): W^(2) and Sigma^(2) as finite pole sums.

The derivation is section 11 of ~/Documents/Soft mode GW/hedin_closed_forms_2026-12/m2_dev/derivation_m2.pdf, in the
notation of Bruneval and Foerster's G3W2 paper (JCTC 20, 3218 (2024)). The module builds on milestone 2's SG-I/L cycle
(`sg_il_cycle2.SGILCycle2`, whose docstring defines the symbols not defined here) and leaves it unchanged. It takes the
same starts, (HF) and the static ones (`start.Start`), whose kernel enters through that cycle alone.

Symbols. F^I (N_aux, n, n) are the Coulomb factors times sqrt(lambda), lambda the coupling, and s is the factor of a
closed loop. Omega_S are the TDHF energies. E_m, R_m and L_m are the poles and the right and left eigenvectors of
cycle 1's upfolded line H1 (N1 = n (1 + n_S) rows, the orbitals first), f_m = 1 for Re E_m < mu and 0 above, D_k the
satellites of Sigma^(1) with the couplings C, and J(z) the incoming leg. H(w)[g] is milestone 2's upfolded vertex of
the end g at the transferred frequency w, with the poles zeta_nu at +-Omega_S and +-(Omega_V + Omega_T) and the
residues H_nu[g] there. A two-point function closed with F^I at its first point and F^J at its second is the matrix
X_IJ, I at the density end and J at the vertex, and (q . F) = sum_I q_I F^I for a vector q over the factors.

- chi^(1)(w)_IJ = s sum_ab F^I_ab drho[F^J](w)_ab is cycle 1's density response, and M^(1) = 1 + chi^(1) is cycle 1's
  screening in the factors, W^(1) = sum_IJ F^I M^(1)_IJ F^J.
- chi^(2)_IL is SG-I/L's density response at cycle 2 (`SGILCycle2.chi`), dchi = chi^(2)_IL - chi^(1) its change from
  cycle 1 and M_D = (1 - dchi)^-1 the re-screening. SG-Gamma/W's screening at cycle 2 is M^(2) = M^(1) M_D, because
  SG-I/L's vertex at the end F^J is SG-Gamma/W's vertex at the end that cycle 1 screens, sum_I M^(1)_IJ times
  SG-Gamma/W's vertex at F^I (the derivation's per-end identity).
- dchi(w) = A (w - d)^-1 B^T. The poles of dchi closer than CLOSED_FORMS_POLE_MERGE are merged with their residues
  summed, each residue is factored by its singular values into the columns a_j of A (the density end) and b_j of B
  (the vertex end, unit vectors), and d_j is the pole of column j. Singular values below CLOSED_FORMS_RANK_TOL of the
  largest of all residues are dropped (residues that vanish by symmetry).
- The boson matrix Bmat = diag(d) + B^T A (n_P x n_P, n_P the number of columns) has the eigenvalues Omega2_x and the
  right and left eigenvectors r_x and l_x, l_x^T r_y = delta_xy. With p_x = A r_x and q_x = B l_x,
      M_D(w) = 1 + sum_x p_x q_x^T / (w - Omega2_x),
      M^(2)(w) = 1 + sum_x M^(1)(Omega2_x) p_x q_x^T / (w - Omega2_x).
  The Omega2_x are the poles of W^(2), SG-Gamma/W's neutral excitations at cycle 2, and h_x = 1 for Re Omega2_x < 0
  and 0 above. Bmat is not symmetric and the residues of dchi have both signs, so some Omega2_x come in complex
  conjugate pairs (notes of 2026-12-09 in m2b_dev/complex_poles beside the derivation).
- The derivation's lemma: b^T M_D(w_j) = 0 at a pole w_j of dchi with the right factor b. So M^(2) has no pole at
  +-Omega_S, and the vertex at the re-screened ends has none at the zeta_nu (the family (iii)), provided H_nu[g]
  depends on g only through the right factors of dchi's residue at zeta_nu (the span test, run at construction).

Sigma^(2) - Sigma^(0) = [Sigma_HF[G^(1)] - Sigma_HF[G^(0)]] + Sigma^(2)_c, the first as in SG-I/L, and

    Sigma^(2)_c(z) = sum_m { -f_m sum_I [F^I R_m] L_m^T K^I_inf J(z)
                     + sum_x (f_m - h_x) / (z - E_m + Omega2_x) [(q_x . F) R_m] L_m^T H(Omega2_x)[p_x . F] J(z) },

with [F R_m] the column F R_m[:n] and K^I_inf SG-I/L's static vertex of the end F^I without its bare PP block (that
block is Sigma_x's). Its poles are the family (i) at E_m - Omega2_x (f_m != h_x) and the family (ii) at the D_k.
Complex Omega2_x give complex poles of Sigma in conjugate pairs, which `sg_il_cycle2.paired_root` takes as a smooth part
on the real axis.

Refused and confluent cases. An Omega2_x within CLOSED_FORMS_POLE_MERGE of a pole zeta_nu of the vertex (the
derivation's exception, where the family F1 returns) raises ConfluentPoles. Farther away the residue
H(Omega2_x)[p_x . F] is a ratio of two small numbers that loses about 1e-16 / |Omega2_x - zeta_nu| of its digits
(H2O/STO-3G has an eigenvalue 1.2e-8 Ha from a pair sum). A pole E_m - Omega2_x within CLOSED_FORMS_CONFLUENT_GAP of a
satellite D_k raises ConfluentPoles in the full residue matrices, and the one-orbital path keeps the pair whole, as
SG-I/L's does. A boson matrix whose eigenvectors have a condition number above CLOSED_FORMS_DEFECTIVE_COND (a defective
matrix) and an Omega2_x whose real part lies within CLOSED_FORMS_CONFLUENT_GAP of zero (a pole of W^(2) on the path of
the transferred frequency's integral, UnstableScreening) are refused.

Cost. n_P <= 2 N1_o N1_v + 2 n_S + 2 n_S (n_S + 1), N1_o and N1_v the poles of G^(1) below and above mu. The
diagonalization holds about 48 n_P^2 bytes, and each Omega2_x needs one vertex H of one end and its product with the
left eigenvectors L_m. The full residue matrices are meant for small systems (tests, the dimer, H2, H4, LiH). They
refuse H2O/STO-3G by the rule above, at a pole E_m - Omega2_x 4.7e-7 Ha from a satellite D_k, whose pair term
A / ((z - a)(z - b)) in the one-orbital path has |A| = 2e-49 Ha^3 (review of 2026-12-09, finding A5).

Route C (`SGGWContour`), contour deformation: diagonal elements of Sigma^(2)_c at chosen points z without the boson
matrix, from the closure over the imaginary transferred frequency. With G^(1)(z) = sum_m R_m L_m^T / (z - E_m),

    (Sigma^(2)_c)_pp(z) = sum_m int dnu / 2pi N_m(i nu) / (z - E_m + i nu)  + the deformation's residues,
    N_m(w) = -sum_I [F^I R_m]_p [L_m^T Y^I(w) J(z)]_p,

with Y^I(w) the vertex H(w) of the re-screened end sum_S F^S M_D(w)_SI less the bare end F^I in its PP block. The
deformation adds N_m(E_m - z) for an occupied pole with Re z < Re E_m < mu and -N_m(E_m - z) for an empty pole with
mu < Re E_m < Re z. The integral is taken on a fixed grid in nu (CLOSED_FORMS_CD_PANEL, CLOSED_FORMS_CD_NODES and
CLOSED_FORMS_CD_TAIL_NODES). A pole of G^(1) is subtracted when the deformation crosses it or when its real part
lies within max(CLOSED_FORMS_CD_NEAR, CLOSED_FORMS_CD_NEAR_RATIO |Im(z - E_m)|) of Re z: its integrand becomes
[N_m(i nu) - N_m(E_m - z)] / (z - E_m + i nu), smooth on the scale of the excitations, and the part taken out, with
the residue, gives N_m(E_m - z) (f_m - 1/2) exactly, since the integral of 1 / (z - E_m + i nu) over nu / 2 pi is
sign(Re(z - E_m)) / 2 for a complex E_m as for a real one. A pole left in the integrand has its singularity at
nu = Im(E_m - z) + i Re(z - E_m), at the angle arctan(|Re(z - E_m)| / |Im(z - E_m)|) from the grid's line in ln(nu)
(pi / 2 for a real pole at a real z), which the window keeps above arctan(CLOSED_FORMS_CD_NEAR_RATIO). So the grid
resolves no width set by z - E_m, and the result is continuous across the poles of G^(1), the complex ones
included. The re-screening at the nodes is computed once (one dchi each, `SGILCycle2.chi_at` from the N1_o occupied
poles of G^(1) alone, about 2 N_aux N1_o n n_S (n + n_S) / g^2 operations with g irreps on the start, and one inverse
each), and each point z costs one more per subtracted pole (one per group of poles within CLOSED_FORMS_POLE_MERGE,
degenerate levels). The grid (`contour_grid`) and dchi at its nodes (`response_change_at`) may be computed outside the
class, in parallel over the nodes, and passed to `SGGWContour.from_cycle`. The orbital's part of the integrand needs the
n re-screened Coulomb ends G_t = sum_SI F^S M_SI F^I_pt in place of the N_aux factors, as milestone 2's one-orbital path
does, and no eigenvector of H1 (2026-12-23), since the sum over m is a resolvent,

    sum_m N_m(i nu) / (z - E_m + i nu) = -sum_t [(z + i nu - H1)^-1 Y_t(i nu) J(z)_p]_t,

with Y_t the vertex Y of the end G_t. As a function of z its poles are the E_m - i nu of the nodes +-i nu and the
satellites D_k, so that one pass over the nodes gives it around a level (`SGGWContour._window`). Route C gives no pole
list. A complex pair of W^(2) adds no residue, but one close to the imaginary axis needs a finer grid than the default
one, which `SGGWContour.phase_step` shows (below).

Unstable screening. The poles of W^(2) are the zeros of D(w) = det(1 - dchi(w)). At weak coupling each lies close to a
pole of dchi, on its side of the imaginary axis. Where one has crossed the axis since, W^(2) diverged at an imaginary
frequency (or at zero) on the way from weak coupling, and Sigma^(2) is no longer the continuation of weak coupling's.
It keeps a limit T -> 0 as long as no pole lies on the axis, but only temperatures far below the real part of the
crossed pole come near it. D tends to 1 at infinity and D(-i nu) = D(i nu)^*, so that the argument principle on the
right half plane gives the net number of poles that have crossed into it,

    N = [arg D(0) - arg D(i nu -> i infinity)] / pi,

from the turn of the phase of D over route C's nodes, for one block of dchi (a pair irrep) at a time (`crossed_poles`).
Route A counts them on its lists. Where N is not zero both raise the named flag 'hedin_screening_unstable', a
RuntimeWarning (since 2026-12-23). An eigenvalue of dchi(0) above 1 is a sign of it but no criterion: of 1390 random
four-level models 15 have one with N = 0, and one has N = 2 without it. At zero alone the sign of D tells whether N is
odd. BN/6-31+G* has N = 1, the eigenvalue 1.20 and the pole 0.0014 + 0.0167i Ha. Beside a pole close to the axis the
phase turns by about pi within the pole's distance from it. So a large turn between two neighbouring nodes
(`SGGWContour.phase_step`, in units of pi) shows a pole that the grid does not resolve, where route C's Sigma^(2) and
its N can both be wrong. Above CLOSED_FORMS_CD_PHASE_STEP it raises the named flag 'hedin_contour_grid_coarse'. Two
such turns between the same two nodes, as of a pole of dchi and one of W^(2) on opposite sides of the axis, can add up
to 2 pi, which the nodes do not show: N is then wrong by two without a flag (measured on the method page).

The option rescreening='linear' replaces M_D by 1 + dchi, the linearized re-screening L,
W^(2) = W^(1) + W^(1) [P^(2) - P^(1)] W^(1), equal to SG-Gamma/W through lambda^6 and with no boson matrix (notes of
2026-12-09 in m2b_dev/complex_poles).
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.polynomial.chebyshev import chebinterpolate, chebpts1, chebval

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import (CLOSED_FORMS_CD_NEAR, CLOSED_FORMS_CD_NEAR_RATIO, CLOSED_FORMS_CD_NODES,
                                         CLOSED_FORMS_CD_NEWTON_MAX_ITER, CLOSED_FORMS_CD_NEWTON_REACH,
                                         CLOSED_FORMS_CD_NEWTON_STEP, CLOSED_FORMS_CD_NEWTON_TOL,
                                         CLOSED_FORMS_CD_NEWTON_Z_MIN, CLOSED_FORMS_CD_PANEL,
                                         CLOSED_FORMS_CD_PHASE_STEP, CLOSED_FORMS_CD_TAIL_NODES, CLOSED_FORMS_CD_WINDOW,
                                         CLOSED_FORMS_CONFLUENT_GAP, CLOSED_FORMS_DEFECTIVE_COND,
                                         CLOSED_FORMS_ENDS_MB, CLOSED_FORMS_POLE_MERGE, CLOSED_FORMS_RANK_TOL,
                                         CLOSED_FORMS_REAL_TOL, CLOSED_FORMS_SCAN_DEGREE, CLOSED_FORMS_SPAN_TOL,
                                         CLOSED_FORMS_Z_MAX)
from src.SingleReference.HedinCycles.closed_forms.poles import PoleSum
from src.SingleReference.HedinCycles.closed_forms.realaxis import Root, pole_groups
from src.SingleReference.HedinCycles.closed_forms.sg_il_cycle2 import (ConfluentPoles, PairedPoleSum, SGILCycle2,
                                                                       chunks, each_task, forking, gap_check,
                                                                       paired_root, task_array)
from src.SingleReference.HedinCycles.closed_forms.start import Start

SVD_CHUNK = 2000            # residues of dchi factored at a time, 48 N_aux^2 bytes each


class UnstableScreening(ValueError):
    """A pole of W^(2) with its real part at zero: an instability of SG-Gamma/W's cycle 2, not carried."""


def _flat(blocks):
    """The Blocks of k ends as one matrix (k, size), each field that is set raveled per end, the line block on its
    elements that enter H (two occupied or two virtual orbitals)."""
    parts = []
    for name in blocks.FIELDS:
        x = getattr(blocks, name)
        if x is not None:
            if name == 'line':
                x = x * blocks._side_mask()
            parts.append(x.reshape(x.shape[0], -1))
    return np.concatenate(parts, axis=1)


def _min_distance(a, b, chunk=4096):
    """min |a_i - b_j| over all pairs, in chunks of a."""
    if not (len(a) and len(b)):
        return np.inf
    return min(float(np.abs(a[i:i + chunk, None] - b[None, :]).min()) for i in range(0, len(a), chunk))


def crossed_poles(nu, dchi, blocks):
    """(N, step) from dchi (n_nu, N_aux, N_aux) at the frequencies i nu > 0: how many poles of W^(2) have crossed the
    imaginary axis on the way from weak coupling (module docstring, Unstable screening), the net number of each of the
    `blocks` (the factors of a pair irrep) without its sign, added up, and the largest turn of a block's phase between
    two neighbouring frequencies in units of pi. One frequency close to zero alone tells whether N is odd in a block.
    Where two zeros or poles of det(1 - dchi) beside the axis turn the phase by 2 pi in all between two neighbouring
    frequencies, N is wrong by two and step does not show it."""
    order, crossed, step = np.argsort(nu), 0, 0.0
    for qs in blocks:
        one = np.eye(len(qs))
        phase = np.unwrap([np.angle(np.linalg.slogdet(one - dchi[i][np.ix_(qs, qs)])[0]) for i in order])
        left = np.angle(np.exp(1j * phase[-1]))             # what the last frequency's phase still turns to infinity
        crossed += abs(round(float(phase[0] - phase[-1] + left) / np.pi))
        step = max(step, float(np.abs(np.diff(phase)).max(initial=0.0) / np.pi))
    return crossed, step


def _screening_flags(crossed, step=0.0):
    """The named flags of an unstable screening, for `crossed` poles, and of a grid too coarse for a pole beside the
    imaginary axis, for the largest turn `step` of the phase between two nodes."""
    if step > CLOSED_FORMS_CD_PHASE_STEP:
        flag('hedin_contour_grid_coarse', f'route C\'s grid does not resolve a pole of W^(2) beside the imaginary '
             f'axis: the phase of det(1 - dchi) turns by {step:.2f} pi between two nodes, so SG-Gamma/W\'s self-energy '
             f'and the count of crossed poles can be wrong', RuntimeWarning, stacklevel=4)
    if crossed:
        flag('hedin_screening_unstable', f'SG-Gamma/W\'s cycle 2 has an unstable screening: {crossed} of the poles of '
             f'W^(2) crossed the imaginary axis on the way from weak coupling', RuntimeWarning, stacklevel=4)


class SGGWCycle2:
    """SG-Gamma/W's cycle 2 from an (HF) or a static Start at T = 0 and coupling lambda (module docstring), on the
    SG-I/L cycle il of the same start and coupling.

    Attributes: Omega (n_P,) the eigenvalues Omega2_x in the order of their real and then imaginary parts, p and q
    (N_aux, n_P) M_D's residue factors, h (n_P,) the boson occupations, A, B and d dchi's factors, n_P, n_complex (the
    Omega2_x with |Im| above CLOSED_FORMS_REAL_TOL), cond (the eigenvectors' condition number in the 1-norm), crossed
    (how many of W^(2)'s poles have crossed the imaginary axis, a net number, with the flag of an unstable screening
    where it is not zero, both for a real positive coupling alone), vertex_gap (the least |Omega2_x - zeta_nu|),
    span_residual (the span test), and the counts n_dchi (dchi's poles), n_merged (after merging), most_merged (the most
    poles in one) and ranks (the rank of each merged residue)."""

    def __init__(self, start, coupling=1.0):
        self._build(SGILCycle2(start, coupling))

    @classmethod
    def from_backend(cls, alg, coupling=1.0):
        """Cycle 2 on a backend's own start and factors."""
        return cls(Start.from_backend(alg), coupling)

    @classmethod
    def from_cycle(cls, il):
        """Cycle 2 on an SG-I/L cycle already built, with its start and coupling."""
        out = cls.__new__(cls)
        out._build(il)
        return out

    def _build(self, il):
        self.il = il
        self.start, self.coupling = il.start, il.coupling
        self._response_change()
        self._vertex()
        self._boson()
        self.crossed = None
        if not np.iscomplexobj(il.coupling) and il.coupling > 0:
            # the argument principle on the right half plane: the zeros of det(1 - dchi) less its poles there
            self.crossed = abs(int(np.count_nonzero(self.Omega.real > 0)) - int(np.count_nonzero(self.d.real > 0)))
            _screening_flags(self.crossed)

    # ------------------------------------------------------------------------------- the response change
    def _response_change(self):
        """dchi's merged poles and the factors A, B and d (module docstring)."""
        il = self.il
        nS, s = il.nS, il.s
        ch = il.chi()
        pos = np.array(ch.poles, dtype=complex)
        res = np.array(ch.residues, dtype=complex)
        del ch
        # chi's list opens with the vertex's poles in pole_blocks' order, Omega_S and -Omega_S for each S first
        if not (np.array_equal(pos[0:2 * nS:2], il.Om) and np.array_equal(pos[1:2 * nS:2], -il.Om)):
            raise RuntimeError('SGILCycle2.chi no longer opens with the poles +-Omega_S of the vertex')
        cp, cm = il.proj(il.F)                                                     # (N_aux, n_S)
        res[0:2 * nS:2] -= s * np.einsum('IS,JS->SIJ', cp, cp)
        res[1:2 * nS:2] += s * np.einsum('IS,JS->SIJ', cm, cm)
        group, n_groups = pole_groups(pos)
        count = np.bincount(group, minlength=n_groups)
        mpos = np.zeros(n_groups, dtype=complex)
        np.add.at(mpos, group, pos)
        mpos /= count
        mres = np.zeros((n_groups,) + res.shape[1:], dtype=complex)
        np.add.at(mres, group, res)
        del res
        sv = np.concatenate([np.linalg.svd(mres[i:i + SVD_CHUNK], compute_uv=False)
                             for i in range(0, n_groups, SVD_CHUNK)])
        cut = CLOSED_FORMS_RANK_TOL * sv.max()
        cols_a, cols_b, owner = [], [], []
        for i in range(0, n_groups, SVD_CHUNK):
            U, sing, Vh = np.linalg.svd(mres[i:i + SVD_CHUNK])
            j, k = np.nonzero(sing > cut)
            cols_a.append(U[j, :, k] * sing[j, k][:, None])
            cols_b.append(Vh[j, k, :])
            owner.append(i + j)
        self.A = np.concatenate(cols_a).T                                          # (N_aux, n_P)
        self.B = np.concatenate(cols_b).T
        self.owner = np.concatenate(owner)                                         # the merged pole of each column
        self.d = mpos[self.owner]
        self.dchi_poles = mpos
        self.ranks = np.bincount(self.owner, minlength=n_groups)
        self.n_dchi, self.n_merged, self.most_merged = len(pos), n_groups, int(count.max())
        self.vertex_group = group[:2 * nS + nS * (nS + 1)]                         # the merged pole of each zeta_nu

    def _span(self, poles):
        """Per pole of the vertex: (the largest element of H_nu[F^I] outside the span of dchi's right factors at
        zeta_nu, the largest element of H_nu[F^I], H_nu[F^I] as (N_aux, size))."""
        for nu, (_, H, _) in enumerate(poles):
            h = _flat(H)
            cols = self.B[:, self.owner == self.vertex_group[nu]]
            yield float(np.abs(h - cols @ (cols.conj().T @ h)).max()), float(np.abs(h).max()), h

    def _vertex(self):
        """The static vertex K_inf of Sigma's static part, the poles zeta_nu of the vertex and the span test."""
        il = self.il
        H_inf, poles = il.pole_blocks(il.F)
        H_inf.pp = None                                                            # the bare PP block is Sigma_x's
        self.H_inf = H_inf
        self.zeta = np.array([w for w, _, _ in poles], dtype=complex)
        out = [(a, b) for a, b, _ in self._span(poles)]
        scale = max((b for _, b in out), default=0.0)
        self.span_residual = max((a for a, _ in out), default=0.0) / scale if scale > 0 else 0.0
        if self.span_residual > CLOSED_FORMS_SPAN_TOL:
            raise ValueError(f'the vertex\'s residues leave the span of the response change\'s right factors by '
                             f'{self.span_residual:.1e} of the largest: the re-screening does not cancel the family '
                             f'(iii), not carried')

    # ---------------------------------------------------------------------------------- the boson matrix
    def boson_matrix(self):
        """Bmat = diag(d) + B^T A (n_P, n_P), rebuilt (the eigenpairs are kept, not the matrix)."""
        out = self.B.T @ self.A
        out[np.diag_indices_from(out)] += self.d
        return out

    def _boson(self):
        Om, V = np.linalg.eig(self.boson_matrix())
        order = np.lexsort((Om.imag, Om.real))
        Om, V = Om[order], V[:, order]
        Vinv = np.linalg.inv(V)
        self.cond = float(np.linalg.norm(V, 1) * np.linalg.norm(Vinv, 1))
        if not self.cond < CLOSED_FORMS_DEFECTIVE_COND:
            raise ValueError(f'the boson matrix is defective (its eigenvectors\' condition number {self.cond:.1e}), '
                             f'a double pole of W^(2), not carried')
        self.Omega = Om
        self.p = self.A @ V                                                        # (N_aux, n_P)
        self.q = (Vinv @ self.B.T).T
        del V, Vinv
        self.h = (Om.real < 0).astype(float)
        self.n_P = len(Om)
        self.n_complex = int(np.sum(np.abs(Om.imag) > CLOSED_FORMS_REAL_TOL))
        if np.abs(Om.real).min() < CLOSED_FORMS_CONFLUENT_GAP:
            raise UnstableScreening(f'W^(2) has a pole at {Om[np.argmin(np.abs(Om.real))]:.3e} Ha, its real part '
                                    f'within CLOSED_FORMS_CONFLUENT_GAP of zero')
        self.vertex_gap = _min_distance(Om, self.zeta)
        if self.vertex_gap < CLOSED_FORMS_POLE_MERGE:
            raise ConfluentPoles(f'an eigenvalue of the boson matrix {self.vertex_gap:.1e} Ha from a pole of the '
                                 f'vertex (the family F1 returns, not carried)')

    # ------------------------------------------------------------------------------------- the screening
    def chi1_at(self, w):
        """chi^(1)(w) (N_aux, N_aux), cycle 1's density response, by the TDHF poles."""
        il = self.il
        return il.s * np.einsum('Iab,Jab->IJ', il.F, il.drho(il.F, w))

    def dchi_at(self, w):
        """dchi(w) = chi^(2)_IL(w) - chi^(1)(w) at one frequency (SGILCycle2.chi_at), without the pole list."""
        return self.il.chi_at(w) - self.chi1_at(w)

    def dchi_factored(self, w):
        """dchi(w) from its factors, A (w - d)^-1 B^T."""
        return (self.A / (w - self.d)[None, :]) @ self.B.T

    def M_delta(self, w):
        """M_D(w) = (1 - dchi(w))^-1 by the eigenpairs of the boson matrix."""
        return np.eye(len(self.p)) + (self.p / (w - self.Omega)[None, :]) @ self.q.T

    def M2(self, w):
        """M^(2)(w) = M^(1)(w) M_D(w), SG-Gamma/W's screening at cycle 2 in the factors (W^(2) = F M^(2) F)."""
        return (np.eye(len(self.p)) + self.chi1_at(w)) @ self.M_delta(w)

    def screening_poles(self):
        """M^(2) - 1 as a PoleSum over (N_aux, N_aux): the poles Omega2_x with the residues M^(1)(Omega2_x) p_x q_x^T
        (M^(2) has no pole at +-Omega_S by the lemma)."""
        naux = len(self.p)
        res = np.empty((self.n_P, naux, naux), dtype=complex)
        for x, w in enumerate(self.Omega):
            res[x] = np.outer(self.p[:, x] + self.chi1_at(w) @ self.p[:, x], self.q[:, x])
        return PoleSum(np.zeros((naux, naux)), self.Omega, res)

    def family_iii(self):
        """The family (iii) check, a dict of three numbers, each relative to the largest element of the vertex's
        residues H_nu[F^I] over all nu. span: the part of H_nu[F^I] outside the span of dchi's right factors at zeta_nu
        (as at construction). product: sum_I H_nu[F^I] M_D(zeta_nu)_IJ, the residue of the vertex at the re-screened
        ends (zero by the lemma), also over max |M_D(zeta_nu)|, which carries the amplification of rounding near an
        Omega2_x close to zeta_nu. product_unscaled: the same without that factor."""
        il = self.il
        _, poles = il.pole_blocks(il.F)
        span, prod, prod_abs, scale = 0.0, 0.0, 0.0, 0.0
        for (w, _, _), (a, b, h) in zip(poles, self._span(poles)):
            MD = self.M_delta(w)
            X = float(np.abs(MD.T @ h).max())
            span, prod_abs, scale = max(span, a), max(prod_abs, X), max(scale, b)
            prod = max(prod, X / np.abs(MD).max())
        return {'span': span / scale, 'product': prod / scale, 'product_unscaled': prod_abs / scale}

    # ----------------------------------------------------------------------------------- the self-energy
    def _terms(self):
        """For each Omega2_x with f_m != h_x on some bright pole of G^(1): (x, ms, c, qF, Y) with c = f_m - h_x on
        the poles ms, qF = (q_x . F) (n, n) and Y = L_m^T H(Omega2_x)[p_x . F] (len(ms), N1)."""
        il = self.il
        for x, w in enumerate(self.Omega):
            c = il.f - self.h[x]
            ms = np.flatnonzero((c != 0) & il.bright)
            if not len(ms):
                continue
            g = np.einsum('I,Ipq->pq', self.p[:, x], il.F)
            Y = il.blocks_at(g[None], w).left(il.L[:, ms])[0]
            yield x, ms, c[ms], np.einsum('I,Ipq->pq', self.q[:, x], il.F), Y

    def sigma_c(self, return_counts=False):
        """Sigma^(2)_c as a PoleSum (module docstring): the family (i) at E_m - Omega2_x and (ii) at the D_k."""
        il = self.il
        n, E, D, C = il.n, il.E, il.D, il.C
        Rn = il.R[:n]
        FR = np.einsum('xpt,tm->xpm', il.F, Rn)
        acc = np.einsum('xpm,m,xmk->kp', FR, -il.f, self.H_inf.left(il.L)[:, :, n:], optimize=True)
        pos, res = [], []
        for x, ms, c, qF, Y in self._terms():
            a = E[ms] - self.Omega[x]
            den = D[None, :] - a[:, None]
            gap_check(den, 'E_m - Omega2_x against a satellite D_k')
            YQd = Y[:, n:] / den
            wt = (qF @ Rn[:, ms]) * c[None, :]                                     # [p, m]
            acc += np.einsum('pm,mk->kp', wt, YQd, optimize=True)
            pos.append(a)
            res.append(np.einsum('pm,mq->mpq', wt, Y[:, :n] - YQd @ C, optimize=True))
        n_i = sum(len(a) for a in pos)
        pos.append(D)
        res.append(acc[:, :, None] * C[:, None, :])
        out = PoleSum(np.zeros((n, n)), np.concatenate(pos), np.concatenate(res))
        if return_counts:
            return out, {'(i)': n_i, '(ii)': len(D), 'n_P': self.n_P}
        return out

    def sigma_c_at(self, z):
        """Sigma^(2)_c at the points z by the body form (one sum over m and x at each z, J(z) kept whole), a second
        evaluation of sigma_c's partial fractions: (len(z), n, n)."""
        il = self.il
        n, E = il.n, il.E
        Rn = il.R[:n]
        zs = np.atleast_1d(z)
        Js = [il.J(zz) for zz in zs]
        FR = np.einsum('xpt,tm->xpm', il.F, Rn)
        Y0 = -il.f[None, :, None] * self.H_inf.left(il.L)
        out = np.array([np.einsum('xpm,xmb,bq->pq', FR, Y0, J, optimize=True) for J in Js])
        for x, ms, c, qF, Y in self._terms():
            qFR = qF @ Rn[:, ms]
            for i, zz in enumerate(zs):
                out[i] += qFR @ (((c / (zz - E[ms] + self.Omega[x]))[:, None] * Y) @ Js[i])
        return out

    def sigma(self, hermitian=True):
        """Sigma^(2) - Sigma^(0) as a PoleSum: the HF change on G^(1)'s density plus Sigma^(2)_c."""
        sc = self.sigma_c()
        return PoleSum(self.il.sigma_hf_change(hermitian), sc.poles, sc.residues)

    # ------------------------------------------------------------------- one orbital (the IP panel)
    def sigma_c_diagonals(self, ps, return_counts=False):
        """The pp elements of Sigma^(2)_c for the orbitals ps, each as (poles, residues, pairs), without the full
        residue matrices and with one pass over the Omega2_x for all of them. The static part takes the n Coulomb ends
        (pt|..) in place of the N_aux factors, as SG-I/L's one-orbital path does. A pole a = E_m - Omega2_x within
        CLOSED_FORMS_CONFLUENT_GAP of a satellite b = D_k stays whole with it as a pair term A / ((z - a)(z - b)), out
        of both families, pairs = (a, b, A). The poles and residues are sigma_c's pp elements otherwise."""
        il = self.il
        n, nS, N1, E, f, L, D, C = il.n, il.nS, il.N1, il.E, il.f, il.L, il.D, il.C
        Rn = il.R[:n]
        ps = [int(p) for p in ps]
        acc = np.zeros((len(ps), n * nS), dtype=complex)                           # family (ii) [p, k]
        pos, res = [[] for _ in ps], [[] for _ in ps]
        pairs = [([], [], []) for _ in ps]
        chunk = max(1, int(5e6 // (n * N1)))                                      # about 80 MB of the static Y
        for i, p in enumerate(ps):
            ends = il.eri[p].astype(complex)                                       # [t] = (pt|..)
            lin0 = il._linear(np.zeros_like(ends), ends, ('b', 'c'))[0]
            for start in range(0, N1, chunk):
                ms = np.arange(start, min(N1, start + chunk))
                acc[i] += np.einsum('tm,m,tmk->k', Rn[:, ms], -f[ms], lin0.left(L[:, ms])[:, :, n:], optimize=True)
        n_i = 0
        for x, ms, c, qF, Y in self._terms():
            a = E[ms] - self.Omega[x]
            den = D[None, :] - a[:, None]
            YQ = Y[:, n:]
            near = np.abs(den) < CLOSED_FORMS_CONFLUENT_GAP
            YQd = np.divide(YQ, den, out=np.zeros_like(YQ), where=~near)
            wts = c[None, :] * (qF[ps] @ Rn[:, ms])                                # [p, m]
            mi, k = np.nonzero(near)
            for i, p in enumerate(ps):
                if len(mi):
                    pairs[i][0].append(a[mi])
                    pairs[i][1].append(D[k])
                    pairs[i][2].append(wts[i, mi] * YQ[mi, k] * C[k, p])
                acc[i] += wts[i] @ YQd
                pos[i].append(a)
                res[i].append(wts[i] * (Y[:, p] - YQd @ C[:, p]))
            n_i += len(ms)
        out = []
        for i, p in enumerate(ps):
            pr = tuple(np.concatenate(z) if z else np.zeros(0, dtype=complex) for z in pairs[i])
            out.append((np.concatenate(pos[i] + [D]), np.concatenate(res[i] + [acc[i] * C[:, p]]), pr))
        if return_counts:
            return out, {'(i)': n_i, '(ii)': len(D), 'pairs': [len(o[2][0]) for o in out], 'n_P': self.n_P}
        return out

    def sigma_diagonals(self, ps, hermitian=True):
        """(Sigma^(2) - Sigma^(0))_pp for the orbitals ps, each a 1 x 1 PairedPoleSum: the HF change on G^(1)'s
        density plus sigma_c_diagonals."""
        hf = self.il.sigma_hf_change(hermitian)
        return [PairedPoleSum(np.array([[hf[p, p]]]), pos, res[:, None, None], pairs)
                for p, (pos, res, pairs) in zip(ps, self.sigma_c_diagonals(ps))]

    def quasiparticles(self, ps, hermitian=True, scan=False, compress=None, z_max=CLOSED_FORMS_Z_MAX, out=None):
        """[(Root, sigma)] for the orbitals ps: the root of w = e_p + (Sigma^(2) - Sigma^(0))_pp(w) by `paired_root`
        and the 1 x 1 PairedPoleSum it was taken on, the root nearest the level with Z in [QP_WINDOW_Z_MIN, z_max] as
        `SGILCycle2.quasiparticle` takes it (z_max = 1: the largest Z in (0, 1]). scan and compress are paired_root's,
        and out (a list) receives its notes, a dict per orbital."""
        found = []
        for p, sig in zip(ps, self.sigma_diagonals(ps, hermitian)):
            note = {}
            found.append((paired_root(p, float(self.il.e[p]), sig, scan, note, compress, z_max=z_max), sig))
            if out is not None:
                out.append(note)
        return found


# ------------------------------------------------------------------------------------- route C
def imaginary_grid(lo, hi, panel=CLOSED_FORMS_CD_PANEL, nodes=CLOSED_FORMS_CD_NODES, tail=CLOSED_FORMS_CD_TAIL_NODES):
    """Nodes nu > 0 and weights for the integral over (0, infinity): Gauss-Legendre on [0, lo], on panels of equal
    width at most `panel` in ln(nu) between lo and hi, and on [hi, infinity) in s = hi / nu."""
    x, w = np.polynomial.legendre.leggauss(tail)
    nus, wts = [lo * (x + 1) / 2], [lo * w / 2]
    n_panels = max(1, int(np.ceil(np.log(hi / lo) / panel)))
    edges = np.linspace(np.log(lo), np.log(hi), n_panels + 1)
    xp, wp = np.polynomial.legendre.leggauss(nodes)
    for a, b in zip(edges[:-1], edges[1:]):
        u = (a + b) / 2 + (b - a) / 2 * xp
        nus.append(np.exp(u))
        wts.append(np.exp(u) * (b - a) / 2 * wp)
    s = (x + 1) / 2
    nus.append(hi / s)
    wts.append(hi / s ** 2 * w / 2)
    return np.concatenate(nus), np.concatenate(wts)


def contour_grid(il, near=CLOSED_FORMS_CD_NEAR):
    """Route C's default grid (nu, wt) on the SG-I/L cycle il: imaginary_grid from near / 4 to twice the largest of
    the spread of the bright poles of G^(1) and the satellites D_k, 2 max Omega_S and near."""
    E, D = il.E.real[il.bright], il.D
    scale = max(np.ptp(np.concatenate([E, D])), 2 * il.Om.max(), near)
    return imaginary_grid(near / 4, 2 * scale)


def newton_root(sigma, level, guess):
    """(w, Z, count): the root of w = level + sigma(w) from guess by Newton's method, without a pole list, its weight
    Z = 1 / (1 - sigma'(w)), and the number of evaluations of sigma, a function of a complex argument that is real on
    the real axis, such as a diagonal element of a self-energy.

    One evaluation at x + i h, with h = CLOSED_FORMS_CD_NEWTON_STEP (Ha), gives sigma(x) as its real part and
    sigma'(x) as its imaginary part over h, both up to the order h^2, so a step takes one evaluation and Z takes none
    of its own. The next point is the root of the tangent to g(w) = w - level - sigma(w) at the last point x_1, at most
    CLOSED_FORMS_CD_NEWTON_REACH (Ha) from it. With x_0 the point before it, d = x_0 - x_1 and t = w - x_1,
    - the parabola g(x_1) + g'(x_1) t + c t^2 with the slope g'(x_0) at x_0 gives a root t closer than the tangent's,
    - the cubic with the value g(x_0) there too adds b t^2 (t - 3 d / 2) to it, and 3 b t (t - d) to its slope, which Z
      takes in.
    The search ends there when that last term changes Z by less than CLOSED_FORMS_CD_NEWTON_TOL times Z. It also ends at
    the root of the tangent, with Z from the slope at x_1, when that root lies closer than CLOSED_FORMS_CD_NEWTON_TOL
    (Ha): a guess that is the root already, or a pole of sigma too close for the cubic. Beside a weak pole of sigma g is
    so steep that this happens where g is not small, so an end with |Z| < CLOSED_FORMS_CD_NEWTON_Z_MIN counts as none.
    w and Z are NaN then, after CLOSED_FORMS_CD_NEWTON_MAX_ITER evaluations without an end, and for a guess that is not
    finite."""
    h, tol, reach = CLOSED_FORMS_CD_NEWTON_STEP, CLOSED_FORMS_CD_NEWTON_TOL, CLOSED_FORMS_CD_NEWTON_REACH
    x, before, count = float(guess), None, 0
    w = Z = float('nan')
    while np.isfinite(x) and count < CLOSED_FORMS_CD_NEWTON_MAX_ITER:
        s = complex(sigma(x + 1j * h))
        count += 1
        g, slope = x - level - s.real, 1.0 - s.imag / h
        if slope == 0.0:
            break
        if before is not None:
            d, g0, slope0 = before[0] - x, before[1], before[2]
            c = (slope0 - slope) / (2 * d)
            b = (slope0 + slope - 2 * (g0 - g) / d) / d ** 2
            square = slope ** 2 - 4 * c * g
            if square > 0.0:
                t = -2 * g / (slope + np.copysign(np.sqrt(square), slope))
                bent = slope + 2 * c * t
                full = bent + 3 * b * t * (t - d)
                if abs(full - bent) < tol * abs(full):
                    w, Z = x + t, 1.0 / full
                    break
        if abs(g / slope) < tol:
            w, Z = x - g / slope, 1.0 / slope
            break
        before = (x, g, slope)
        x -= np.clip(g / slope, -reach, reach)
    if not abs(Z) >= CLOSED_FORMS_CD_NEWTON_Z_MIN:
        w = Z = float('nan')
    return float(w), float(Z), count


def response_change_at(il, w, irreps=None):
    """dchi(w) = chi^(2)_IL(w) - chi^(1)(w) (N_aux, N_aux) on the SG-I/L cycle il, chi^(2)_IL from the occupied poles of
    G^(1) alone (SGILCycle2.chi_at). It couples factors of one pair irrep only, and `irreps` names those to take (None:
    all)."""
    out = il.chi_at(w, irreps)
    for h, qs in il.factors.items():
        if irreps is None or h in irreps:
            out[np.ix_(qs, qs)] -= il.chi1_at(w, qs)
    return out


@dataclass(frozen=True)
class GridPart:
    """The imaginary grid's part of a diagonal element of Sigma^(2)_c within `half` (Ha) of the real point mid: the
    poles in z whose real parts lie within 2 half of mid, with their residues, and the Chebyshev coefficients coef of
    the others' sum as a polynomial in (z - mid) / half, whose error is about (2 + sqrt(3))^-24 = 2e-14 of it."""
    mid: float
    half: float
    poles: np.ndarray
    residues: np.ndarray
    coef: np.ndarray

    @staticmethod
    def near_axis(z):
        """Whether z is close enough to the real axis for a window's polynomial, whose error grows by at most 11 up to
        there (at the window's ends)."""
        return abs(z.imag) <= CLOSED_FORMS_CD_WINDOW / 100

    def covers(self, z):
        return abs(z.real - self.mid) <= self.half and self.near_axis(z)

    def __call__(self, z):
        return chebval((z - self.mid) / self.half, self.coef) + np.sum(self.residues / (z - self.poles))


class SGGWContour:
    """SG-Gamma/W's cycle 2 from an (HF) or a static Start at T = 0 by contour deformation (route C, module docstring):
    diagonal elements of Sigma^(2) - Sigma^(0) at chosen points and the quasiparticle roots, without the boson matrix.

    rescreening 'resummed' is SG-Gamma/W, M_D = (1 - dchi)^-1. 'linear' is its linearization L, M_D = 1 + dchi, that is
    W^(2) = W^(1) + W^(1) [P^(2) - P^(1)] W^(1), which differs from SG-Gamma/W from lambda^7 on and whose W^(2) has
    the poles of W^(1) and dchi, none complex that G^(1) does not give it. 'none' (M_D = 1) is SG-I/L's cycle 2 by the
    same deformation, a check against SG-I/L's exact pole list that keeps every pole of the vertex.

    Attributes: il (the SG-I/L cycle), rescreening, near (CLOSED_FORMS_CD_NEAR by default), nu and wt (the nodes and
    weights of the imaginary grid on (0, infinity)), dchi_nodes and M_nodes (n_nu, N_aux, N_aux) dchi and the
    re-screening at the nodes i nu, crossed and phase_step (crossed_poles on them, None without dchi, with their named
    flags for 'resummed' alone), and evaluations (the re-screenings at points off the grid so far, one per group of
    coinciding subtracted poles). The coupling must be real and positive, since M_D(-i nu) is taken as the complex
    conjugate of M_D(i nu). il must hold all N1 poles of G^(1), since route C looks up in its list which of them to
    subtract (subtracted, _window). ValueError refuses a cycle with fewer, as an OccupiedCycle is. OccupiedContour takes
    that one.

    The nodes (dchi in the build, an orbital's closures in _nodes) run on il.workers processes forked from this one (the
    cost note's lever L2), and so do chi^(2) at each point off the grid (SGILCycle2.chi_at) and the closures of its
    poles (_closed). An orbital takes one pass over the nodes for all points within CLOSED_FORMS_CD_WINDOW of the first
    real point asked for (_window), so a root search takes one, and one for each point farther off the axis (_grid_at).
    The Coulomb ends t go in chunks of at most CLOSED_FORMS_ENDS_MB, or il.chunk_mb where that is less (lever L3)."""

    RESCREENINGS = ('resummed', 'linear', 'none')
    #: whether il must hold all poles of G^(1). A subclass that keeps clear of the missing ones sets False.
    ALL_POLES = True

    def __init__(self, start, coupling=1.0, rescreening='resummed', near=CLOSED_FORMS_CD_NEAR, grid=None, workers=1):
        self._build(SGILCycle2(start, coupling, workers), rescreening, near, grid)

    @classmethod
    def from_cycle(cls, il, rescreening='resummed', near=CLOSED_FORMS_CD_NEAR, grid=None, dchi_nodes=None):
        """Route C on an SG-I/L cycle already built. grid (nu, wt) is contour_grid(il, near) by default, and dchi_nodes
        (n_nu, N_aux, N_aux), dchi at the nodes i nu as response_change_at gives it, may come from elsewhere (a pool
        of processes, say). It is a matrix in the Coulomb factors of this il. Another run's dchi does not fit, since
        its factors can have other signs and another order within a degenerate set."""
        out = cls.__new__(cls)
        out._build(il, rescreening, near, grid, dchi_nodes)
        return out

    def _build(self, il, rescreening, near, grid, dchi_nodes=None):
        if rescreening not in self.RESCREENINGS:
            raise ValueError(f'rescreening is one of {self.RESCREENINGS}, got {rescreening!r}')
        lam = il.coupling
        if np.iscomplexobj(lam) or not lam > 0:
            raise ValueError('route C takes a real positive coupling')
        if self.ALL_POLES and len(il.E) < il.N1:
            raise ValueError(f'the cycle holds {len(il.E)} of the {il.N1} poles of G^(1), and {type(self).__name__} '
                             'needs all of them. For the occupied poles alone take OccupiedContour')
        self.il, self.rescreening, self.near = il, rescreening, near
        if grid is None:
            grid = contour_grid(il, near)
        self.nu, self.wt = grid
        naux = len(il.F)
        if dchi_nodes is None and rescreening != 'none':
            dchi_nodes = self._dchi_nodes()
        self.dchi_nodes = dchi_nodes                # None for 'none' built on its own (dchi is not needed)
        self.crossed, self.phase_step = (None, None) if dchi_nodes is None else crossed_poles(
            self.nu, dchi_nodes, il.factors.values())
        if rescreening == 'resummed':
            _screening_flags(self.crossed, self.phase_step)
        self.M_nodes = (np.broadcast_to(np.eye(naux), (len(self.nu), naux, naux)) if rescreening == 'none'
                        else np.array([self._rescreen(d) for d in dchi_nodes]))
        self._windows = {}
        self.evaluations = 0                       # re-screenings at points off the grid

    def with_rescreening(self, rescreening):
        """Route C of the re-screening `rescreening` on the same SG-I/L cycle and grid, reusing dchi at the nodes (the
        most of the build's cost)."""
        out = SGGWContour.__new__(SGGWContour)
        out._build(self.il, rescreening, self.near, (self.nu, self.wt), self.dchi_nodes)
        return out

    def _dchi_nodes(self):
        """dchi at the nodes i nu (n_nu, N_aux, N_aux), the nodes over il.workers forked processes (lever L2)."""
        il, nu = self.il, self.nu
        naux = len(il.F)
        out = task_array(forking(il.workers, len(nu)), (len(nu), naux, naux))

        def node(i):
            out[i] = self.dchi_at(1j * nu[i])
        each_task(node, len(nu), il.workers, name=lambda i: f'dchi at the node nu = {nu[i]:.6g}', turns=True)
        return np.array(out)

    def dchi_at(self, w, irreps=None):
        """dchi(w) = chi^(2)_IL(w) - chi^(1)(w) (response_change_at)."""
        return response_change_at(self.il, w, irreps)

    def _rescreen(self, d):
        one = np.eye(len(d))
        if self.rescreening == 'resummed':
            return np.linalg.inv(one - d)
        return one + d if self.rescreening == 'linear' else one

    def rescreen_at(self, w, irreps=None):
        """M_D(w): (1 - dchi(w))^-1 ('resummed'), 1 + dchi(w) ('linear') or 1 ('none', without dchi), right for the
        factors of the pair irreps `irreps` (None: all) and 1 on the others."""
        if self.rescreening == 'none':
            return np.eye(len(self.il.F))
        return self._rescreen(self.dchi_at(w, irreps))

    def _columns(self, p):
        """The columns that orbital p's closures meet (_closed): those of p's irrep h(p), as (point_group.Rows, the
        place of p among its orbitals, the satellites D_k, the couplings C_kp)."""
        il = self.il
        dst = il.sym.rows[il.sym.orb[p]]
        return dst, int(np.searchsorted(dst.orbs, p)), il.D[dst.sat], il.C[dst.sat, p]

    def _legs(self, p, z):
        """J(z_j)'s column p on the columns of _columns for the points z (J,): (columns, J)."""
        dst, at_p, Dp, Cp = self._columns(p)
        return np.concatenate([np.repeat((np.arange(dst.n) == at_p).astype(float)[:, None], len(z), axis=1),
                               Cp[:, None] / (z - Dp[:, None])])

    def _closed(self, M, w, p, z, V, ms=(), U=None):
        """The closures at the transferred frequency w of orbital p's element with the vertex of the re-screened Coulomb
        ends, in two arrays:

            sum_t [(z_j - H1)^-1]_t . Y_t(w) V_j   for the frequencies z (J,) and the vectors V (columns, J),
            sum_t R_tm L_m^T Y_t(w) U_m            for the poles ms of G^(1) and the vectors U (columns, len(ms)),

        t the orbitals and [..]_t the row t of the resolvent, so that the first is the second summed over all poles with
        the weights 1 / (z_j - E_m), without their eigenvectors (resolvent.Resolvent). Y_t(w) is the vertex H(w) of the
        end G_t = sum_SI F^S M_SI F^I_pt less the bare one (pt|..) in its PP block, over the columns of the irrep of p
        (_columns), where alone its products with a row are nonzero (lever L4). A pole m meets the ends t of its own
        irrep. The ends go in chunks of CLOSED_FORMS_ENDS_MB at most (lever L3), the tasks of il.workers forked
        processes (lever L2) unless the nodes themselves are."""
        il = self.il
        sym, hp, ms = il.sym, int(il.sym.orb[p]), np.asarray(ms, dtype=int)
        own, sets, tasks = sym.groups(il.pole_irrep[ms]), {}, []
        for ht in (sym.coupled if len(z) else own):
            hx, mine = ht ^ hp, own.get(ht, np.zeros(0, dtype=int))
            qs = il.factors.get(hx)
            if qs is None or il.poles[ht] is None:                              # (pt|..) = 0, or no orbital t
                continue
            ts = sym.orbs[ht]
            ends = (M[np.ix_(qs, qs)] @ il.F[np.ix_(qs, [p], ts)][:, 0]).T @ sym.pairs(il.F[qs], hx)
            sets[ht] = (hx, mine, il.pole_col[ms[mine]], ends, sym.pairs(il.eri[p][ts], hx),
                        il.resolvent(ht, z) if len(z) else None)
            held = 48 * sym.rows[ht].size * (len(z) + len(mine))
            tasks += [(ht, at) for at in chunks(len(ts), sym.vertex_bytes(hx, [ht]) + held,
                                                min(il.chunk_mb, CLOSED_FORMS_ENDS_MB))]
        out = task_array(forking(il.workers, len(tasks)), (len(tasks), len(z) + len(ms)))

        @lru_cache(maxsize=1)                                                   # one irrep's at a time
        def left(ht):
            return il.poles[ht].left_columns(sets[ht][2])

        def chunk(i):
            ht, at = tasks[i]
            hx, mine, cols, ends, bare, line = sets[ht]
            H = il.irrep_vertex(hx, ends[at], w, [ht], bare[at])
            if len(z):
                out[i, :len(z)] = line(H.right(ht, V))[np.arange(len(at)), at].sum(axis=0)
            if len(mine):
                out[i, len(z) + mine] = np.einsum('tm,bm,tbm->m', il.poles[ht].Rn[np.ix_(at, cols)], left(ht),
                                                  H.right(ht, U[:, mine]), optimize=True)
        each_task(chunk, len(tasks), il.workers, name=lambda i: f'orbital {p} at w = {w:.6g}, irrep {tasks[i][0]}')
        out = out.sum(axis=0)
        return out[:len(z)], out[len(z):]

    def _nodes(self, p, z, V, ms=()):
        """_closed at every node i nu > 0 of the grid, (n_nu, J) and (n_nu, len(ms)): the closures of the points z, with
        the line at z_j + i nu, and those of the poles ms with J(E_m - i nu), the residues at the poles E_m - i nu in z.
        The nodes run over il.workers forked processes (lever L2)."""
        il, nu, ms = self.il, self.nu, np.asarray(ms, dtype=int)
        out = task_array(forking(il.workers, len(nu)), (len(nu), len(z) + len(ms)))

        def node(i):
            w = 1j * nu[i]
            out[i] = np.concatenate(self._closed(self.M_nodes[i], w, p, z + w, V, ms, self._legs(p, il.E[ms] - w)))
        each_task(node, len(nu), il.workers, name=lambda i: f'orbital {p} at the node nu = {nu[i]:.6g}', turns=True)
        return np.array(out[:, :len(z)]), np.array(out[:, len(z):])

    def _grid_at(self, p, z):
        """The imaginary grid's part of (Sigma^(2)_c)_pp at the points z (J,), one pass over the nodes. The vertex at
        -i nu is the complex conjugate of the one at i nu, so its closure at z is the conjugate of that at conj(z)."""
        z = np.asarray(z, dtype=complex)
        both = np.concatenate([z, z.conj()])
        s = self._nodes(p, both, self._legs(p, both))[0]
        return -self.wt @ (s[:, :len(z)] + s[:, len(z):].conj()) / (2 * np.pi)

    def _window(self, p, mid):
        """The imaginary grid's part of (Sigma^(2)_c)_pp around the real point mid (GridPart), in one pass over the
        nodes. Its poles in z are the E_m -+ i nu of the bright poles of G^(1) and the satellites D_k of p's irrep.
        Those with a real part within 2 CLOSED_FORMS_CD_WINDOW of mid come with their residues,

            -wt / 2 pi sum_t R_tm L_m^T Y_t(i nu) J(E_m - i nu)_p   at E_m - i nu, and its conjugate at the conjugate
            point for the partner of m (m itself where E_m is real),
            -wt / 2 pi sum_t [(D_k + i nu - H1)^-1]_t . Y_t(i nu) e_k C_kp, summed over the nodes +-i nu,   at D_k,

        and what is left of the values at the interpolation points gives the polynomial. J(z) diverges at a satellite,
        and beside a pole of G^(1) the error of its energy counts divided by the smallest node, so mid is first moved,
        by less than half / 100, to where the points stay farthest from both."""
        il, half = self.il, CLOSED_FORMS_CD_WINDOW
        dst, _, Dp, Cp = self._columns(p)
        t, avoid = half * chebpts1(CLOSED_FORMS_SCAN_DEGREE + 1), np.concatenate([Dp, il.E.real[il.bright]])
        mid = max(mid + 1e-3 * half * np.arange(8), key=lambda m: np.abs(m + t[:, None] - avoid).min())
        x = mid + t
        ks = np.flatnonzero(np.abs(Dp - mid) < 2 * half)
        ms = np.flatnonzero(il.bright & (np.abs(il.E.real - mid) < 2 * half))
        unit = np.zeros((dst.size, len(ks)), dtype=Cp.dtype)
        unit[dst.n + ks, np.arange(len(ks))] = Cp[ks]
        s, r = self._nodes(p, np.concatenate([x, Dp[ks]]), np.concatenate([self._legs(p, x), unit], axis=1), ms)
        values = -self.wt @ s.real / np.pi
        at = (il.E[ms][None, :] - 1j * self.nu[:, None]).ravel()
        r = (-self.wt[:, None] / (2 * np.pi) * r).ravel()
        poles, residues = np.concatenate([at, at.conj(), Dp[ks]]), np.concatenate([r, r.conj(), values[len(x):]])
        rest = values[:len(x)] - np.sum(residues / (x[:, None] - poles), axis=1).real
        return GridPart(mid, half, poles, residues, chebinterpolate(lambda t: rest, CLOSED_FORMS_SCAN_DEGREE))

    def _grid_part(self, p, z):
        """The imaginary grid's part of (Sigma^(2)_c)_pp at the point z, from the first of the orbital's windows
        (_window) that holds z, a new one about Re z where none does, or for z off the real axis on its own
        (_grid_at)."""
        held = self._windows.setdefault(p, [])
        part = next((x for x in held if x.covers(z)), None)
        if part is None:
            part = self._window(p, z.real) if GridPart.near_axis(z) else None
            if part is None:
                return self._grid_at(p, [z])[0]
            held.append(part)
        return part(z)

    def _quadrature_pv(self, delta):
        """The grid's value of int dnu / 2pi 1 / (delta + i nu) over the real line, whose exact (symmetric) value is
        sign(Re delta) / 2."""
        d = np.asarray(delta)[..., None]
        return np.sum(self.wt / np.pi * d / (d ** 2 + self.nu ** 2), axis=-1)

    def subtracted(self, z):
        """The poles of G^(1) whose closure terms route C takes by subtraction at the point z: the bright poles with
        Re E_m between Re z and mu (crossed by the deformation) or with Re E_m within max(near,
        CLOSED_FORMS_CD_NEAR_RATIO |Im(z - E_m)|) of Re z (module docstring)."""
        il = self.il
        z = complex(z)
        x, mu, Er = z.real, il.mu, il.E.real
        crossed = ((x < Er) & (Er < mu)) | ((mu < Er) & (Er < x))
        window = np.maximum(self.near, CLOSED_FORMS_CD_NEAR_RATIO * np.abs((z - il.E).imag))
        return np.flatnonzero(il.bright & (crossed | (np.abs(x - Er) < window)))

    def sigma_c_at(self, p, z):
        """(Sigma^(2)_c)_pp at the point z by contour deformation: the grid's part (_grid_part) plus, for each
        subtracted pole m of G^(1), N_m [(f_m - 1/2) - Q(z - E_m)], with N_m the closure's numerator taken with the
        vertex at the transferred frequency E_m - z and Q the grid's value of the integral that equals sign / 2.
        Subtracted poles within CLOSED_FORMS_POLE_MERGE of each other (degenerate levels) share one re-screening, taken
        at the first of them."""
        il = self.il
        z = complex(z)
        val = self._grid_part(p, z)
        S = self.subtracted(z)
        if len(S):
            group, count = pole_groups(il.E[S])
            for g in range(count):
                ms = S[group == g]
                w = il.E[ms[0]] - z
                met = set((il.pole_irrep[ms] ^ il.sym.orb[p]).tolist())     # the irreps of the factors these poles meet
                legs = self._legs(p, np.full(len(ms), z))
                N = -self._closed(self.rescreen_at(w, met), w, p, (), None, ms, legs)[1]
                self.evaluations += 1
                val += np.sum(N * ((il.f[ms] - 0.5) - self._quadrature_pv(z - il.E[ms])))
        return complex(val)

    def sigma_at(self, p, z, hermitian=True):
        """(Sigma^(2) - Sigma^(0))_pp at z: the HF change on G^(1)'s density plus sigma_c_at."""
        return complex(self.il.sigma_hf_change(hermitian)[p, p]) + self.sigma_c_at(p, z)

    def quasiparticle(self, p, guess=None, hermitian=True):
        """(Root, count): the root of w = e_p + (Sigma^(2) - Sigma^(0))_pp(w) and its weight Z by Newton's method
        (newton_root) from the energy guess (Ha), SG-I/L's root by default, and the number of evaluations of
        Sigma^(2)_pp, each with one re-screening per group of coinciding subtracted poles. The root is a
        realaxis.Root, NaN where the search does not end. It assumes no pole of Sigma between the guess and the root.
        Near the gap that holds for the frontier orbitals, whose nearest poles of the families (i) and (ii) lie about
        the lowest excitation energy away."""
        e_p = float(self.il.e[p])
        hf = complex(self.il.sigma_hf_change(hermitian)[p, p]).real
        if guess is None:
            guess = self.il.quasiparticle(p, hermitian)[0].energy
        w, Z, count = newton_root(lambda z: self.sigma_c_at(p, z), e_p + hf, guess)
        return Root(p, w, Z, e_p), count
