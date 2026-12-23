"""The resolvent of cycle 1's upfolded matrix on vectors, without its eigenvectors (2026-12-23).

One irrep's block of the upfolded matrix, H1 = [[e, B], [A, D]], couples the n orbitals of the irrep (levels e) to its
satellites D_k by B (n, satellites) and A (satellites, n). For a vector u = (u_P, u_S), the orbitals first, the vector
y = (z - H1)^-1 u is

    y_P = M(z)^-1 [u_P + B (z - D)^-1 u_S],   M(z) = z - e - B (z - D)^-1 A,   y_S = (z - D)^-1 (u_S + A y_P),

so its orbital part y_P takes one n x n matrix M(z), the inverse of G^(1)(z). In the poles E_n of G^(1) with the right
and left eigenvectors R_n and L_n the same vector is sum_n R_n (L_n . u) / (z - E_n). A sum over all poles thus needs no
eigenvector. SG-I/L's chi^(2) (`SGILCycle2.chi_at`) takes its sums over the empty poles this way, and SG-Gamma/W's rows
(`SGGWContour`) those over all poles. The transposed matrix, B and A^T, and L and R, exchanged, gives (z - H1^T)^-1.

Poles left out. For the poles N of a set near z the class gives y without their terms, y - sum_N R_n (L_n . y). Such a
pole can lie at any distance from z, also at zero, where y itself diverges. Their part is taken out twice: out of u
before the solve, u' = u - sum_N R_n (L_n . u), after which the solution stays finite up to rounding, 1e-16 / |z - E_n|
along R_n, and out of the solution, which removes that rounding. With

    c_n = L_n . u,   G = R_P + B (z - D)^-1 R_S,   T = L_P^T + L_S^T (z - D)^-1 A,   S = L_S^T (z - D)^-1 R_S

(R and L the columns of the set, P and S their orbital and satellite rows) both steps stay on small matrices,

    M y_P = u_P + B (z - D)^-1 u_S - G c,   y_P <- y_P - R_P [T y_P + L_S^T (z - D)^-1 u_S - S c].

Satellites within CLOSED_FORMS_SATELLITE_GAP of z stay explicit unknowns of the linear system beside the orbitals, with
their rows of G and columns of T, and leave every (z - D)^-1 above, whose elements are so bounded by the inverse of that
gap. A z within CLOSED_FORMS_ON_POLE of such a satellite or of a pole left out (z = E_n itself at w = 0) is moved by
that much, which changes y by about that much times 1 / (the distance of the nearest pole that is not left out)."""
from dataclasses import dataclass

import numpy as np

from src.Base.numerics.constants import CLOSED_FORMS_ON_POLE, CLOSED_FORMS_SATELLITE_GAP
from src.SingleReference.HedinCycles.closed_forms.point_group import product


@dataclass(frozen=True)
class _Near:
    """What a frequency with poles left out or explicit satellites needs: sat the explicit satellites, poles those left
    out, system the matrix over the orbitals and sat, and G, T, S and R_P of the module docstring."""
    sat: np.ndarray
    poles: np.ndarray
    system: np.ndarray
    G: np.ndarray
    T: np.ndarray
    S: np.ndarray
    RP: np.ndarray


class Resolvent:
    """The orbital parts of y_a = (z_a - H1)^-1 u_a for the frequencies z (a,), one vector u_a each, without the poles
    near[a] (index arrays, None for none), whose eigenvalues are E[near[a]] and whose right and left eigenvectors
    right(ms) and left(ms) give as columns (rows, ms). e, B, A and D are the blocks of H1 (module docstring)."""

    #: frequencies whose near poles are taken together in one matrix product
    BLOCK = 16
    #: elements of (z - D)^-1 held at a time while M(z) is built
    SIZE = 2 ** 22

    def __init__(self, e, B, A, D, z, near=None, E=None, right=None, left=None):
        self.n, self.B, self.A, self.D, self.left = len(e), B, A, D, left
        self.z = z = np.array(z)
        near = [np.zeros(0, dtype=int)] * len(z) if near is None else near
        self.near, plain = {}, []
        kind = np.result_type(z, B, A, D, float)
        inverse = np.empty((len(z), self.n, self.n), dtype=kind)
        step = max(1, self.SIZE // max(len(D), 1))
        for a0 in range(0, len(z), step):
            some = np.arange(a0, min(a0 + step, len(z)))
            least = np.abs(z[some] - D[:, None]).min(axis=0, initial=np.inf)
            for a, gap in zip(some, least):
                if len(near[a]):
                    gap = min(gap, np.abs(z[a] - E[near[a]]).min())
                if gap < CLOSED_FORMS_ON_POLE:
                    z[a] += CLOSED_FORMS_ON_POLE
            q, explicit = self._weights(some)
            M = np.empty((len(some), self.n, self.n), dtype=kind)
            for i in range(self.n):
                M[:, i] = -product((A * B[i][:, None]).T, q).T
            M[:, np.arange(self.n), np.arange(self.n)] += z[some][:, None] - e
            close = explicit.any(axis=0)
            for j, a in enumerate(some):
                if close[j] or len(near[a]):
                    self.near[a] = self._near(z[a], M[j], q[:, j], np.flatnonzero(explicit[:, j]), near[a], right)
                else:
                    plain.append(a)
            inverse[some] = M
        self.plain = np.zeros(len(z), dtype=bool)
        self.plain[plain] = True
        inverse[plain] = np.linalg.inv(inverse[plain])
        self.inverse = inverse
        # a complex pole left out at a real frequency makes the result complex
        self.kind = np.result_type(kind, *[x.S for x in self.near.values() if x.S is not None])

    def _weights(self, at):
        """(1 / (z_a - D_k) (satellites, a), zero for the explicit satellites, and which those are)."""
        d = self.z[at] - self.D[:, None]
        explicit = np.abs(d) < CLOSED_FORMS_SATELLITE_GAP
        return np.divide(1.0, d, out=np.zeros_like(d), where=~explicit), explicit

    def _near(self, z, M, q, sat, poles, right):
        """The matrices of one frequency (_Near), from M(z) and the weights q (satellites,)."""
        n, B, A = self.n, self.B, self.A
        system = np.zeros((n + len(sat),) * 2, dtype=M.dtype)
        system[:n, :n], system[:n, n:], system[n:, :n] = M, -B[:, sat], -A[sat]
        system[np.arange(n, len(system)), np.arange(n, len(system))] = z - self.D[sat]
        if not len(poles):
            return _Near(sat, poles, system, None, None, None, None)
        R, L = right(poles), self.left(poles)
        qR = q[:, None] * R[n:]
        G = np.concatenate([R[:n] + product(B, qR), R[n + sat]])
        T = np.concatenate([L[:n].T + product((q[:, None] * L[n:]).T, A), L[n + sat].T], axis=1)
        return _Near(sat, poles, system, G, T, product(L[n:].T, qR), R[:n])

    def __call__(self, U, at=slice(None)):
        """(k, n, a), the orbital parts of (z_a - H1)^-1 U[:, :, a] for the frequencies of the slice `at` and k sets of
        vectors U (k, rows, a)."""
        n, index = self.n, np.arange(len(self.z))[at]
        W = U[:, n:] * self._weights(index)[0]
        g = U[:, :n] + product(self.B, W)                                       # (k, n, a)
        plain = self.plain[index]
        out = np.empty(g.shape, dtype=np.result_type(g, self.kind))
        if plain.all():
            return (self.inverse[index] @ g.transpose(2, 1, 0)).transpose(2, 1, 0)
        out[:, :, plain] = (self.inverse[index[plain]] @ g[:, :, plain].transpose(2, 1, 0)).transpose(2, 1, 0)
        rest = np.flatnonzero(~plain)
        for some in (rest[i:i + self.BLOCK] for i in range(0, len(rest), self.BLOCK)):
            poles = np.unique(np.concatenate([self.near[index[i]].poles for i in some]))
            if len(poles):
                L = self.left(poles)
                c, cq = product(L.T, U[:, :, some]), product(L[n:].T, W[:, :, some])       # (k, poles, some)
            for j, i in enumerate(some):
                x = self.near[index[i]]
                rhs = np.concatenate([g[:, :, i], U[:, n + x.sat, i]], axis=1)
                if len(x.poles):
                    mine = np.searchsorted(poles, x.poles)
                    rhs = rhs - c[:, mine, j] @ x.G.T
                y = np.linalg.solve(x.system, rhs.T).T
                out[:, :, i] = y[:, :n]
                if len(x.poles):
                    out[:, :, i] -= (y @ x.T.T + cq[:, mine, j] - c[:, mine, j] @ x.S.T) @ x.RP.T
        return out
