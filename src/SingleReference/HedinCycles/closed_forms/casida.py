"""The start's response in closed form: TDHF from (HF) and the RPA from (H), at T = 0 or at finite beta.

Pairs. A pair (a, b) of start orbitals carries the Matsubara weight of the backend's model line
(`matsubara.backend.Line.model_pair_weights`),

    F_ab(w) = (f_b - f_a) / (w + x_b - x_a) = w_ab / (w - D_ab),   w_ab = f_b - f_a,   D_ab = x_a - x_b,

with x = e - mu the start levels and f their occupations, and a pair density rho_ab couples to the factor B^P through
B^P_ba. The factors are real and symmetric up to rounding, and the indices stand where the backend has them
(`matsubara.backend.Kernel.static_apply`), so that the two agree to rounding. The start's kernel acts on pair
densities as

    exchange (from (HF) only):  (K_x rho)_ab = -sum_P B^P_ac rho_cd B^P_db,
    Hartree:                    (K_H rho)_ab = s sum_P B^P_ab sum_cd B^P_dc rho_cd,

with s the factor of a closed loop. The response to a pair source is chi(w) = (1 - chi0 K)^-1 chi0, chi0 = diag F, so

    chi(w) = (w - H)^-1 W,   H = D + W K,   W = diag(w_ab),

on the pairs with w_ab != 0. Its poles are the eigenvalues of H: +-Omega_S at T = 0, where the pairs are (i, a) and
(a, i), and at finite beta also the energies of pairs on one side of mu, whose weights are of order exp(-beta |x|).
`PairResponse` holds this form with the right eigenvectors R and the rows L W of the left ones, so that
chi(w) = sum_k R_k (L W)_k / (w - lambda_k).

The weights w_ab are taken as the backend takes them (`matsubara.backend.fermi_difference`), to full relative
precision also for two occupied levels a small split apart, where the plain difference of two Fermi functions near 1
rounds to zero (review of milestone 1, 2026-12-07).

Confluent pairs. A pair with |D_ab| below CLOSED_FORMS_CONFLUENT_PAIR (a = b, or exactly degenerate levels) has
w_ab = 0, but at Omega = 0 the backend gives it the limit F_ab(0) = -beta f_a (1 - f_a). That term lives at
Omega_m = 0 alone, it is not a pole, and it vanishes at T = 0. Evaluations at a point (`PairResponse.at`) include it,
the pole form leaves it out.

`casida_t0` is the T = 0 Casida problem in its Hermitian form, for a stable start: the amplitudes X, Y of each
excitation, normalized as X^T X - Y^T Y = 1, with A = D + s J - X_ab and B = s J - X_ib from (HF) (the exchange
terms absent from (H)), J_ia,jb = (ia|jb), (X_ab)_ia,jb = (ij|ab), (X_ib)_ia,jb = (ib|ja), (pq|rs) of the response
factors.
"""
import numpy as np

from src.Base.numerics.constants import CLOSED_FORMS_CONFLUENT_PAIR
from src.SingleReference.HedinCycles.matsubara.backend import fermi_difference, fermi_slope


class UnstableStart(ValueError):
    """The start's Casida problem has an excitation of zero or imaginary energy (a TDHF or RPA instability)."""


def occupation_difference(start, beta):
    """w[a, b] = f_b - f_a: at T = 0 the plain difference of 1 and 0, at finite beta the backend's
    `fermi_difference` (full relative precision for near and occupied pairs, as `Line.model_pair_weights` takes it)."""
    if beta is None:
        f = start.occupations(None)
        return f[None, :] - f[:, None]
    return fermi_difference(start.x, beta)


def pair_weights(start, beta, w):
    """F_ab(w) (n, n) at the complex boson frequency w, with the backend's confluent limit where |w + x_b - x_a| is
    below CLOSED_FORMS_CONFLUENT_PAIR (only at w = 0, and zero at T = 0)."""
    x = start.x
    den = w + x[None, :] - x[:, None]
    num = occupation_difference(start, beta)
    tiny = np.abs(den) < CLOSED_FORMS_CONFLUENT_PAIR
    F = num / np.where(tiny, 1.0, den)
    if beta is None:
        return np.where(tiny, 0.0, F)
    return np.where(tiny, np.broadcast_to(fermi_slope(x, beta), F.shape), F)


def kernel_matrix(start, hartree, exchange):
    """The start's kernel on vectorized pair densities, K[(a, b), (c, d)] with (a, b) -> a N + b."""
    B, N = start.B, start.N
    K = np.zeros((N, N, N, N))
    if exchange:
        K -= np.einsum('Pac,Pdb->abcd', B, B)
    if hartree:
        K += start.spin * np.einsum('Pab,Pdc->abcd', B, B)
    return K.reshape(N * N, N * N)


class PairResponse:
    """chi(w) = (1 - chi0 K)^-1 chi0 of the start at beta (None for T = 0), with the Hartree and exchange kernels as
    asked: on vectorized pair densities (N^2, N^2), at points and in pole form."""

    def __init__(self, start, beta, hartree, exchange):
        self.start, self.beta = start, beta
        self.K = kernel_matrix(start, hartree, exchange)
        N = start.N
        x = start.x
        D = x[:, None] - x[None, :]
        W = occupation_difference(start, beta)
        regular = (np.abs(D) >= CLOSED_FORMS_CONFLUENT_PAIR) & (W != 0)
        self.pairs = np.flatnonzero(regular.ravel())         # vector indices a N + b of the pairs of the pole form
        d, w = D.ravel()[self.pairs], W.ravel()[self.pairs]
        H = np.diag(d) + w[:, None] * self.K[np.ix_(self.pairs, self.pairs)]
        lam, R = np.linalg.eig(H)
        self.lam = lam
        self.R = R                                           # (pairs, K): right eigenvectors
        self.LW = np.linalg.inv(R) * w[None, :]              # (K, pairs): rows of L W
        self.N = N

    def at(self, w):
        """chi(w) as an (N^2, N^2) matrix, the confluent term included at w = 0."""
        F = pair_weights(self.start, self.beta, w).ravel()
        n = len(F)
        return np.linalg.solve(np.eye(n) - F[:, None] * self.K, np.diag(F))

    def poles(self):
        """(lambda (K,), R (N^2, K), LW (K, N^2)) with chi(w) = sum_k R[:, k] LW[k] / (w - lambda_k) away from the
        confluent term, R and LW zero outside the pairs of the pole form."""
        n2 = self.N * self.N
        R = np.zeros((n2, len(self.lam)), dtype=complex)
        LW = np.zeros((len(self.lam), n2), dtype=complex)
        R[self.pairs] = self.R
        LW[:, self.pairs] = self.LW
        return self.lam, R, LW


def casida_t0(start):
    """(Omega (n_ov,), X, Y (n_ov, n_o, n_v)) of the start's Casida problem at T = 0, ascending, from the Hermitian
    form (A - B)^(1/2) (A + B) (A - B)^(1/2) Z = Omega^2 Z, X + Y = (A - B)^(1/2) Z / sqrt(Omega),
    X - Y = (A - B)^(-1/2) Z sqrt(Omega). Raises UnstableStart where A - B or the product is not positive."""
    o = np.arange(start.nocc)
    v = np.arange(start.nocc, start.N)
    no, nv = len(o), len(v)
    B = start.B
    Bov = B[:, o][:, :, v]
    s = start.spin
    J = np.einsum('Qia,Qjb->iajb', Bov, Bov).reshape(no * nv, no * nv)
    D = (start.e[v][None, :] - start.e[o][:, None]).ravel()
    A = np.diag(D) + s * J
    Bm = s * J
    if start.kind == 'HF':
        A = A - np.einsum('Qij,Qab->iajb', B[:, o][:, :, o], B[:, v][:, :, v]).reshape(no * nv, no * nv)
        Bm = Bm - np.einsum('Qib,Qja->iajb', Bov, Bov).reshape(no * nv, no * nv)
    ev, U = np.linalg.eigh(A - Bm)
    if ev.min() <= 0:
        raise UnstableStart(f'A - B of the {start.kind} start has the eigenvalue {ev.min():.3e}')
    sq = (U * np.sqrt(ev)) @ U.T
    isq = (U / np.sqrt(ev)) @ U.T
    om2, Z = np.linalg.eigh(sq @ (A + Bm) @ sq)
    if om2.min() <= 0:
        raise UnstableStart(f'the {start.kind} start has the squared excitation energy {om2.min():.3e}')
    om = np.sqrt(om2)
    XpY = (sq @ Z) / np.sqrt(om)[None, :]
    XmY = (isq @ Z) * np.sqrt(om)[None, :]
    X = ((XpY + XmY) / 2).T.reshape(-1, no, nv)
    Y = ((XpY - XmY) / 2).T.reshape(-1, no, nv)
    return om, X, Y
