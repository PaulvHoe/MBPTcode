"""Two-point objects of the Hedin cycles in pole form.

A self-energy or a line in pole form is

    S(z) = S_inf + sum_k R_k / (z - z_k),

with z an absolute energy (the Matsubara backend's points are z = i nu_n + mu), poles z_k real or complex, and
residue matrices R_k (n x n, not symmetric in general: Sigma^(1) from (HF) carries its vertex at one end). A line
G(z) = [z - h - S(z)]^-1 of such a self-energy is again a pole sum, found by upfolding: the matrix

    A = [[h + S_inf, U], [V^T, D]],   R_k = U_k V_k^T,  D = diag(z_k, repeated rank(R_k) times),

has G(z) = [(z - A)^-1]_(n x n block), so G's poles are A's eigenvalues and its residues are the products of A's right
and left eigenvectors on the first n rows. A is not Hermitian when the R_k are not, and its eigenvalues may then be
complex.
"""
import numpy as np

from src.Base.numerics.constants import CLOSED_FORMS_RANK_TOL


class PoleSum:
    """S(z) = static + sum_k residues[k] / (z - poles[k]): static (n, n), poles (K,), residues (K, n, n)."""

    def __init__(self, static, poles, residues):
        self.static = np.asarray(static, dtype=complex)
        self.poles = np.asarray(poles, dtype=complex).reshape(-1)
        self.residues = np.asarray(residues, dtype=complex).reshape((-1,) + self.static.shape)
        if len(self.poles) != len(self.residues):
            raise ValueError(f'{len(self.poles)} poles but {len(self.residues)} residue matrices')

    @property
    def n(self):
        return self.static.shape[0]

    def __call__(self, z):
        """S at z (a number or an array of them): (..., n, n)."""
        z = np.asarray(z, dtype=complex)
        d = 1.0 / (z[..., None] - self.poles)
        return self.static + np.tensordot(d, self.residues, axes=([-1], [0]))

    def __add__(self, other):
        return PoleSum(self.static + other.static, np.concatenate([self.poles, other.poles]),
                       np.concatenate([self.residues, other.residues]))

    def element(self, p, q=None):
        """(static_pq, poles, residues_pq) of one element (q = p by default)."""
        q = p if q is None else q
        return self.static[p, q], self.poles, self.residues[:, p, q]


def factorize(R):
    """U (n, r), V (n, r) with R = U V^T, r the number of singular values above CLOSED_FORMS_RANK_TOL times the
    largest."""
    u, s, vh = np.linalg.svd(R)
    if s.size == 0 or s[0] == 0.0:
        return np.zeros((R.shape[0], 0), dtype=complex), np.zeros((R.shape[1], 0), dtype=complex)
    r = int(np.sum(s > CLOSED_FORMS_RANK_TOL * s[0]))
    return u[:, :r] * s[:r], vh[:r].T


def upfold(h, sigma):
    """The line G(z) = [z - h - sigma(z)]^-1 as a PoleSum (static part zero), by the upfolded eigenproblem of the
    module's docstring. h is (n, n), sigma a PoleSum. Returns (G, A) with A the upfolded matrix."""
    n = sigma.n
    Us, Vs, D = [], [], []
    for z_k, R in zip(sigma.poles, sigma.residues):
        U, V = factorize(R)
        Us.append(U)
        Vs.append(V)
        D.extend([z_k] * U.shape[1])
    U = np.concatenate(Us, axis=1) if Us else np.zeros((n, 0))
    V = np.concatenate(Vs, axis=1) if Vs else np.zeros((n, 0))
    m = U.shape[1]
    A = np.zeros((n + m, n + m), dtype=complex)
    A[:n, :n] = np.asarray(h) + sigma.static
    A[:n, n:] = U
    A[n:, :n] = V.T
    A[n:, n:] = np.diag(np.asarray(D, dtype=complex))
    lam, R = np.linalg.eig(A)
    L = np.linalg.inv(R)
    residues = np.einsum('pk,kq->kpq', R[:n], L[:, :n])
    return PoleSum(np.zeros((n, n)), lam, residues), A
