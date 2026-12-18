"""Continuation of imaginary-axis data to the real axis: the Thiele-Pade
continued fraction (one node rule `pade_nodes`, greedy ordering), and the
set-valued AAA rational fit (`AAAFit`), whose columns share their poles."""
import numpy as np
from scipy.linalg import eigvals

from src.Base.numerics.constants import AAA_RTOL
from src.Base.utils.grids.grids import gauss_legendre_grid


def pade_nodes(quadrature):
    """The imaginary frequencies Sigma_c(i omega) is sampled at for its Pade
    continuation: `quadrature.npade` Gauss-Legendre nodes of the half axis
    scaled by `quadrature.w0_gl` (a run's `QuadratureNumerics`)."""
    return gauss_legendre_grid(quadrature.npade, w0=quadrature.w0_gl)[0]


def thiele_coefficients(z, f):
    """Thiele's reciprocal-difference recursion for the continued-fraction Pade coefficients a_i from (z_i, f_i)."""
    n = len(z)
    g = np.zeros((n, n), dtype=complex)
    g[:, 0] = f
    for i in range(1, n):
        g[i:, i] = (g[i - 1, i - 1] - g[i:, i - 1]) / ((z[i:] - z[i - 1]) * g[i:, i - 1])
    return g.diagonal().copy()


def pade_eval(z_query, z, a):
    """Evaluates the Thiele continued fraction built by thiele_coefficients at z_query."""
    n = len(a)
    result = a[-1] * np.ones_like(np.asarray(z_query, dtype=complex))
    for i in range(n - 2, -1, -1):
        result = a[i] / (1.0 + (z_query - z[i]) * result)
    return result


def greedy_pade_order(z, f):
    """Greedily order (z_i, f_i) for Thiele construction: naive fixed ordering can give huge, ill-conditioned a_i.

    Starting from the point closest to the real axis, repeatedly add whichever
    remaining point keeps the next Thiele coefficient smallest in magnitude.
    """
    n = len(z)
    remaining = list(range(n))
    start = int(np.argmin(np.abs(z)))
    order = [start]
    remaining.remove(start)

    while remaining:
        best_j, best_score = None, np.inf
        for j in remaining:
            trial_order = order + [j]
            score = abs(thiele_coefficients(z[trial_order], f[trial_order])[-1])
            if np.isfinite(score) and score < best_score:
                best_score, best_j = score, j
        if best_j is None:
            raise FloatingPointError(
                f'greedy Pade ordering: every next Thiele coefficient of the '
                f'{len(remaining)} points left is non-finite after '
                f'{len(order)} nodes')
        order.append(best_j)
        remaining.remove(best_j)

    return np.array(order)


class PadeFit:
    """The Thiele-Pade continued fraction through the points (z_i, f_i):
    ordered greedily (`greedy_pade_order`) unless greedy is False, cut to the
    first `max_order` points after that ordering (None keeps all), its
    coefficients formed once (`thiele_coefficients`). Called at z_query, it
    evaluates the fraction there (`pade_eval`); `z` and `f` are the points it
    was built on, in their order."""

    def __init__(self, z, f, greedy=True, max_order=None):
        if greedy:
            order = greedy_pade_order(z, f)
            z, f = z[order], f[order]
        if max_order is not None and max_order < len(z):
            # Beyond what the data resolve (a finite temperature's few
            # independent structures) more nodes fit noise; cutting AFTER the
            # greedy ordering keeps the most informative points.
            if max_order < 2:
                raise ValueError(
                    f"max_order = {max_order} leaves too few points for a Pade "
                    f"fit; at least two are needed.")
            z, f = z[:max_order], f[:max_order]
        self.z, self.f = z, f
        self.coefficients = thiele_coefficients(z, f)

    def __call__(self, z_query):
        return pade_eval(z_query, self.z, self.coefficients)


def _greedy_thiele(z, f):
    """greedy_pade_order and thiele_coefficients in one O(n^2) pass. Returns (order, a).

    Same ordering and coefficients as the two separate calls: a candidate's next
    Thiele coefficient only needs its own row of the reciprocal-difference table,
    so every remaining row is advanced one column per added node instead of
    rebuilding the whole table for each candidate.
    """
    n = len(z)
    row = np.array(f, dtype=complex)
    remaining = np.ones(n, dtype=bool)
    order = np.empty(n, dtype=int)
    a = np.empty(n, dtype=complex)

    last = int(np.argmin(np.abs(z)))
    for i in range(n):
        if i > 0:
            with np.errstate(divide='ignore', invalid='ignore'):
                row[remaining] = (a[i - 1] - row[remaining]) / ((z[remaining] - z[last]) * row[remaining])
            score = np.where(remaining & np.isfinite(row), np.abs(row), np.inf)
            last = int(np.argmin(score))
            if not np.isfinite(score[last]):
                raise FloatingPointError(
                    f'greedy Pade ordering: every next Thiele coefficient of the '
                    f'{n - i} points left is non-finite after {i} nodes')
        order[i], a[i] = last, row[last]
        remaining[last] = False

    return order, a


def pade_fit_elementwise(z, F, greedy=True, symmetric=False, rel_tol=1e-10, max_order=None):
    """Thiele-Pade fit of every element of a matrix-valued function independently.

    z         : (n,) sample points
    F         : (n,d,d) samples
    symmetric : F[k] = F[k].T for every k, so only the upper triangle is fitted.
    rel_tol   : elements whose samples all stay below rel_tol*max|F| get all-zero
                coefficients, so they evaluate to exactly zero. Thiele divides by
                the samples, so a symmetry-forbidden element would otherwise be a
                fit to round-off.
    max_order : cap on the number of Pade nodes, applied after the ordering (None
                keeps all of them). Same meaning as in PadeFit.

    Returns (Z, A), both (n_nodes,d,d): each element's nodes, in its own greedy
    ordering (as a PadeFit per element would, but through the single-pass
    _greedy_thiele), and their Thiele coefficients. pade_eval_elementwise
    evaluates them, so the fit is done once however many points follow.
    """
    z = np.asarray(z, dtype=complex)
    F = np.asarray(F, dtype=complex)
    d = F.shape[-1]
    floor = rel_tol * np.abs(F).max()
    n_nodes = len(z) if max_order is None else min(max_order, len(z))
    Z = np.zeros((n_nodes, d, d), dtype=complex)
    A = np.zeros((n_nodes, d, d), dtype=complex)

    for p in range(d):
        for q in range(p if symmetric else 0, d):
            f = F[:, p, q]
            if np.abs(f).max() <= floor:
                continue
            if greedy:
                order, a = _greedy_thiele(z, f)
                # Thiele coefficients are nested, so truncating them is the lower-order fit.
                Z[:, p, q], A[:, p, q] = z[order[:n_nodes]], a[:n_nodes]
            else:
                Z[:, p, q] = z[:n_nodes]
                A[:, p, q] = thiele_coefficients(z[:n_nodes], f[:n_nodes])
            if symmetric:
                Z[:, q, p], A[:, q, p] = Z[:, p, q], A[:, p, q]

    return Z, A


def pade_eval_elementwise(z_query, Z, A):
    """pade_eval of every element of a pade_fit_elementwise fit at once.

    z_query : a scalar, giving (d,d), or an (nq,) array, giving (nq,d,d).

    A scalar z_query only allocates (d,d), so a real axis can be walked point
    by point (or in chunks) without storing the (nq,d,d) result.
    """
    zq = np.asarray(z_query, dtype=complex)[..., None, None]
    result = A[-1] * np.ones_like(zq)
    for i in range(len(A) - 2, -1, -1):
        result = A[i] / (1.0 + (zq - Z[i]) * result)
    return result


def pade_continue_elementwise(z, F, z_query, greedy=True, symmetric=False, rel_tol=1e-10,
                              max_order=None):
    """Thiele-Pade continuation of every element of a matrix-valued function independently.

    z_query : (nq,) points to evaluate at. The other arguments are those of
              pade_fit_elementwise.

    Returns (nq,d,d): pade_fit_elementwise, then pade_eval_elementwise at every
    point. When the points can be used one at a time, call those two directly
    so the (nq,d,d) array is never stored.
    """
    Z, A = pade_fit_elementwise(z, F, greedy=greedy, symmetric=symmetric,
                                rel_tol=rel_tol, max_order=max_order)
    return pade_eval_elementwise(np.atleast_1d(z_query), Z, A)


class AAAFit:
    """The set-valued AAA rational fit through samples (Z_i, F_ik) (Nakatsukasa, Sete and Trefethen, SIAM J. Sci.
    Comput. 40, A1494 (2018), in the set-valued form of Lietaert, Perez, Vandereycken and Meerbergen,
    arXiv:1801.08622): one barycentric rational function per column k of F,

        r_k(z) = N_k(z) / Q(z),   N_k(z) = sum_j w_j F_jk / (z - z_j),   Q(z) = sum_j w_j / (z - z_j),

    with the support points z_j taken from the samples and the weights w shared by every column, so that the columns
    have the same poles, the zeros of Q. With q support points each r_k is a ratio of two polynomials of degree
    q - 1, and r_k(z_j) = F_jk wherever w_j != 0. Each column is scaled by its largest |F_ik| (a column of zeros
    stays zero), so the fit takes data whose rounding is relative to each column: a weak column carrying absolute
    rounding, as W - 1 does for a screened response W, has a relative error above rtol that the fit chases to
    max_terms (hence MatsubaraBackend.density_response gives the Gamma/W route's response as M P, not M - 1). A
    step adds the sample where the largest scaled error over the columns is largest, then takes w
    (of unit norm) as the right singular vector of the smallest singular value of the stacked Loewner matrices
    (F_ik - F_jk) / (Z_i - z_j) over the samples left, which minimizes sum_ik |F_ik Q(Z_i) - N_k(Z_i)|^2 there. The
    fit stops once every sample left is within rtol of its scaled column, at max_terms support points (by default
    half the samples, rounded down), or when the samples left no longer outnumber the support points by two.

    Attributes: z and f, the support points and their values ((q,) and (q, K)), w the weights, and error, the
    largest scaled error at the samples left. Called at z_query it returns (nq, K), or (nq,) for a one-dimensional
    F. poles() gives the zeros of Q, the finite eigenvalues of the pencil ([[0, w^T], [1, diag(z)]],
    diag(0, 1, ..., 1)), and residues(p) the residues N_k(p) / Q'(p) of every column at the points p, (len(p), K)
    (or (len(p),)), not finite at a support point (a pole there is one whose weight w_j has vanished).

    Refused: fewer than two samples, samples or values that are not finite, a repeated sample point, values whose
    first axis is not the samples', and a max_terms that is not a positive integer."""

    def __init__(self, z, F, rtol=AAA_RTOL, max_terms=None):
        Z = np.asarray(z, dtype=complex)
        F = np.asarray(F, dtype=complex)
        if Z.ndim != 1:
            raise ValueError(f'AAAFit takes a one-dimensional array of sample points, got shape {Z.shape}')
        self._vector = F.ndim == 1
        if self._vector:
            F = F[:, None]
        if F.ndim != 2 or F.shape[0] != len(Z):
            raise ValueError(f'AAAFit: values of shape {F.shape} for {len(Z)} sample points, where (samples,) or '
                             f'(samples, columns) is needed')
        M = len(Z)
        if M < 2:
            raise ValueError(f'AAAFit needs at least two samples, got {M}')
        if not (np.isfinite(Z).all() and np.isfinite(F).all()):
            raise ValueError('AAAFit: the samples and their values must be finite')
        if len(np.unique(Z)) != M:
            raise ValueError('AAAFit: a sample point is repeated')
        if max_terms is None:
            max_terms = M // 2
        elif isinstance(max_terms, (bool, np.bool_)) or not isinstance(max_terms, (int, np.integer)) or max_terms < 1:
            raise ValueError(f'max_terms = {max_terms!r}: a positive integer')
        scale = np.abs(F).max(axis=0)
        scale[scale == 0] = 1.0
        Fs = F / scale
        R = np.tile(Fs.mean(axis=0), (M, 1))
        rest = np.ones(M, dtype=bool)
        idx = []
        w = np.ones(1, dtype=complex)
        error = float(np.abs(Fs - R).max())
        for _ in range(max(1, min(int(max_terms), M - 1))):
            err = np.abs(Fs - R).max(axis=1)
            err[~rest] = -1.0
            j = int(np.argmax(err))
            idx.append(j)
            rest[j] = False
            C = 1.0 / (Z[rest][:, None] - Z[idx][None, :])
            loewner = (Fs[rest][:, None, :] - Fs[idx][None, :, :]) * C[:, :, None]
            A = loewner.transpose(2, 0, 1).reshape(-1, len(idx))
            w = np.linalg.svd(A, full_matrices=False)[2][-1].conj()
            R = Fs.copy()
            R[rest] = (C @ (w[:, None] * Fs[idx])) / (C @ w)[:, None]
            error = float(np.abs(Fs[rest] - R[rest]).max()) if rest.any() else 0.0
            if error <= rtol or rest.sum() <= len(idx) + 1:
                break
        self.z, self.f, self.w, self.error = Z[idx], F[idx], w, error

    def __call__(self, z_query):
        zq = np.atleast_1d(np.asarray(z_query, dtype=complex))
        with np.errstate(divide='ignore', invalid='ignore'):
            C = 1.0 / (zq[:, None] - self.z[None, :])
            out = (C @ (self.w[:, None] * self.f)) / (C @ self.w)[:, None]
        hit_q, hit_j = np.nonzero(zq[:, None] == self.z[None, :])
        out[hit_q] = self.f[hit_j]
        return out[:, 0] if self._vector else out

    def poles(self):
        q = len(self.z)
        E = np.zeros((q + 1, q + 1), dtype=complex)
        E[0, 1:] = self.w
        E[1:, 0] = 1.0
        E[1:, 1:] = np.diag(self.z)
        B = np.eye(q + 1, dtype=complex)
        B[0, 0] = 0.0
        p = eigvals(E, B)
        reach = 1e12 * (1.0 + np.abs(self.z).max())
        return p[np.isfinite(p) & (np.abs(p) < reach)]

    def residues(self, p):
        p = np.atleast_1d(np.asarray(p, dtype=complex))
        with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
            C = 1.0 / (p[:, None] - self.z[None, :])
            N = C @ (self.w[:, None] * self.f)
            dQ = -(C ** 2) @ self.w
            res = N / dQ[:, None]
        return res[:, 0] if self._vector else res
