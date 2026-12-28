"""The resolvent of cycle 1's upfolded matrix on vectors, without its eigenvectors (2026-12-23).

One irrep's block of the upfolded matrix, H1 = [[e, B], [A, D]], couples the n orbitals of the irrep (levels e) to its
satellites D_k by B (n, satellites) and A (satellites, n). From a static start (`start.Start`) e is a matrix, the levels
on its diagonal plus the start's shift. For a vector u = (u_P, u_S), the orbitals first, the vector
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
    right(ms) and left(ms) give as columns (rows, ms), real where H1 and all these poles are. e, B, A and D are the
    blocks of H1 (module docstring), e as the levels (n,), and shift (n, n), if any, is added to them.

    The matrices of the frequencies are built in `parts` parts, each from the same arithmetic whoever builds it. With
    `zeros` (a function of a shape and a dtype) their arrays come from there and are left empty, and the caller runs
    build(i) for each part i, in forked processes where the arrays are in shared memory."""

    #: frequencies whose near poles are taken together in one matrix product
    BLOCK = 16
    #: frequencies whose matrices are built together, in one part
    PART = 32

    def __init__(self, e, B, A, D, z, near=None, E=None, right=None, left=None, zeros=None, shift=None):
        self.n, self.e, self.B, self.A, self.D, self.right, self.left = len(e), e, B, A, D, right, left
        self.shift = shift
        self.z = z = np.array(z)
        kind, none, held = np.result_type(z, B, A, D, float), np.zeros(0, dtype=int), []
        order, reach = np.argsort(D.real), 2.0 * CLOSED_FORMS_SATELLITE_GAP
        lo, hi = (np.searchsorted(D.real[order], z.real + x) for x in (-reach, reach))
        for a in range(len(z)):
            sat, poles = order[lo[a]:hi[a]], none if near is None else near[a]
            if not (len(sat) or len(poles)):
                continue
            Ea = E[poles] if len(poles) else D[none]
            if min(np.abs(z[a] - x).min(initial=np.inf) for x in (D[sat], Ea)) < CLOSED_FORMS_ON_POLE:
                z[a] += CLOSED_FORMS_ON_POLE
            sat = np.sort(sat[np.abs(z[a] - D[sat]) < CLOSED_FORMS_SATELLITE_GAP])
            if len(sat) or len(poles):              # a complex pole left out makes the result complex at a real z too
                held.append((a, sat, poles, np.result_type(kind, complex) if Ea.imag.any() else kind))
        self.kind = np.result_type(kind, *(x[-1] for x in held))
        self.plain = np.ones(len(z), dtype=bool)
        self.plain[[x[0] for x in held]] = False
        make = zeros or np.zeros
        self.inverse = make((len(z), self.n, self.n), kind)

        def arrays(sat, poles, dtype):
            """The shapes, dtypes and lengths in floats of a _Near's matrices."""
            m, k = self.n + len(sat), len(poles)
            shapes = [((m, m), kind)] + [(x, dtype) for x in ((m, k), (k, m), (k, k), (self.n, k))]
            return [(x, t, x[0] * x[1] * np.dtype(t).itemsize // 8) for x, t in shapes]

        flat, at, self.near = make((sum(x[2] for h in held for x in arrays(*h[1:])),), float), 0, {}
        for a, sat, poles, dtype in held:
            views = []
            for shape, t, size in arrays(sat, poles, dtype):
                views.append(flat[at:at + size].view(t).reshape(shape))
                at += size
            self.near[a] = _Near(sat, poles, *views)
        self.parts = -(-len(z) // self.PART)
        if zeros is None:
            for i in range(self.parts):
                self.build(i)

    def build(self, i):
        """The matrices of the frequencies of part i: M(z)^-1, and those of the frequencies in `near`."""
        some = np.arange(i * self.PART, min((i + 1) * self.PART, len(self.z)))
        q, M = self._weights(some), np.empty((len(some), self.n, self.n), dtype=self.inverse.dtype)
        for r in range(self.n):
            M[:, r] = -product((self.A * self.B[r][:, None]).T, q).T
        M[:, np.arange(self.n), np.arange(self.n)] += self.z[some][:, None] - self.e
        if self.shift is not None:
            M -= self.shift
        plain = self.plain[some]
        self.inverse[some[plain]] = np.linalg.inv(M[plain])
        for j in np.flatnonzero(~plain):
            self._fill(self.near[some[j]], self.z[some[j]], M[j], q[:, j])

    def _weights(self, at):
        """1 / (z_a - D_k) (satellites, a) for the frequencies `at`, zero for the explicit satellites."""
        d = self.z[at] - self.D[:, None]
        keep = np.ones(d.shape, dtype=bool)
        for j, a in enumerate(at):
            if not self.plain[a]:
                keep[self.near[a].sat, j] = False
        return np.divide(1.0, d, out=np.zeros_like(d), where=keep)

    def _fill(self, x, z, M, q):
        """The matrices of one frequency z with poles left out or explicit satellites (_Near), from M(z) and the weights
        q (satellites,)."""
        n, B, A, sat = self.n, self.B, self.A, x.sat
        x.system[:n, :n], x.system[:n, n:], x.system[n:, :n] = M, -B[:, sat], -A[sat]
        x.system[np.arange(n, len(x.system)), np.arange(n, len(x.system))] = z - self.D[sat]
        if not len(x.poles):
            return
        R, L = self.right(x.poles), self.left(x.poles)
        qR = q[:, None] * R[n:]
        x.G[:n], x.G[n:] = R[:n] + product(B, qR), R[n + sat]
        x.T[:, :n], x.T[:, n:] = L[:n].T + product((q[:, None] * L[n:]).T, A), L[n + sat].T
        x.S[:], x.RP[:] = product(L[n:].T, qR), R[:n]

    def __call__(self, U, at=slice(None)):
        """(k, n, a), the orbital parts of (z_a - H1)^-1 U[:, :, a] for the frequencies of the slice `at` and k sets of
        vectors U (k, rows, a)."""
        n, index = self.n, np.arange(len(self.z))[at]
        W = U[:, n:] * self._weights(index)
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
