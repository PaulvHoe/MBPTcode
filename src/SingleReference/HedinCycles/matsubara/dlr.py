"""The closed boson sums of the Hedin cycles' Matsubara backend (cost lever 2): sums over the boson transfers taken over
every integer from a discrete Lehmann representation (DLR) of their summands, in place of a sum on the boson grid and
a tail model beyond it.

K(m, x) = tanh(beta x / 2) / (x - i Omega_m), with Omega_m = 2 pi m / beta, is a boson pole at the real frequency x
(kernel, with K(0, 0) = beta / 2). A summand that is a sum of such poles with |x| <= w_max, w_max = HEDIN_DLR_WINDOW
times the span of the start's levels (Lambda = beta w_max the dimensionless window), is to HEDIN_DLR_EPS a
combination of the columns K(m + t, x_l) at the DLR frequencies x_l. These are the candidates (HEDIN_DLR_PANEL_POINTS
Chebyshev points on each dyadic panel from w_max down to HEDIN_DLR_FINEST / beta, mirrored, with 0) that a pivoted
QR of the kernel over the transfers keeps above HEDIN_DLR_EPS of its largest (frequencies). A pivoted QR of the kept
columns' transpose picks as many transfers, the nodes. A sum of the summand over every integer is then a sum over the
nodes, sum_p U_p Z(m_p), with node weights U = Bn^-T c, Bn the columns at the nodes and c their own sums in closed form.
Bn has a condition number of 1e12 to 1e13, so it is only ever solved (LU), never inverted: the solve is backward
stable, and the weights of the measured runs stay moderate (their moduli sum to 260 at most).

A column's sum against a level xi of a line over every integer m is (fermi_closed)

    sum_m K(m + t, x) / (i nu_{n + m} - xi) = beta [f(x) f(-xi) + f(xi) f(-x)] / (x + i nu_{n - t} - xi),

with f the Fermi function. It follows from partial fractions, whose symmetric limits are (beta/2) coth(beta x / 2) and
-(beta/2) tanh(beta xi / 2), and from 1 - tanh a tanh b = cosh(a - b) / (cosh a cosh b). At x = 0 the column is the
Kronecker delta beta / 2 at m = -t, and the formula gives it. The constant column of step B sums to the symmetric
window's limit -(beta/2) tanh(beta xi / 2) (column_sums).

A start past an instability has response poles lambda off the real axis (a pair +-i gamma, or four at +-a +- i gamma),
which real frequencies hold the worse the further out they lie: step B misses the sum of a pole at i gamma by 6e-10 of
its largest value at m* = beta gamma / (2 pi) = 0.1, by 2e-8 at 0.5, 8e-7 at 1.1 and 7e-4 at 2.5, and by all of it from
about 4.5 on (tier B's grids, 2026-12-22). Step B takes the start's own such poles as columns beside the real ones
(MatsubaraBackend.start_off_axis_poles), (beta / 2) d / (lambda - i Omega_m) with d the pole's distance (complex) from
the boson frequency i Omega_m0 nearest to it, lambda = i Omega_m0 + d (off_axis_kernel). Their sums against a level xi
continue the one above (off_axis_closed):

    sum_m (beta / 2) d / (lambda - i Omega_{m + t}) / (i nu_{n + m} - xi)
        = (beta / 2)^2 [d coth(beta d / 2) - d tanh(beta xi / 2)] / (lambda + i nu_{n - t} - xi).

Three sums of a run take the closed form, all three or none (MatsubaraBackend.closed_sums):
- The final self-energy sum's static part beyond the boson grid (MatsubaraBackend._three_point_sigma), the DLR tail.
  Its summand Z(m) = sum_Q C^Q(m) (x) X^Q(m) is fitted at nodes among the transfers beyond the vertex box,
  m_vertex < |m| <= m_boson, and the fit is averaged with the fit at the mirrored nodes (TailBasis), so that a summand
  with time reversal keeps it. The tail is then sum_p Z(m_p) . W_p, with W_p the node weights of the line's sums
  beyond the grid (final_weights). The held-out residual (TailResidual) is the fit's error at the transfers beyond the
  box that are not nodes. Above HEDIN_DLR_TAIL_FIT_TOL it raises 'hedin_dlr_tail_fit', a summand that is not a pole sum
  in the window there.
- The tail of the self-energy tangent's first term S1 beyond the boson grid (Tangents._sigma_terms), the same tail with
  the perturbed line G Y G in place of G (pair_tail), so that at the transfer 0 the tangent stays the derivative of
  the final sum.
- Step B: the self-energy tangent's terms S2 (the perturbed coupling, in the source variable u = w - O) and S3 (the
  vertex's tangent) on the start line, whose summands are pole sums in w and w + O at cycle 2. Their bases (StepBBasis)
  hold the columns K(w, x_l), K(w + O, x_l), the same two of the start's poles off the real axis (at O = 0, where the
  two meet, a simple and a double pole in w) and a constant, with nodes picked on the rows where the summand exists:
  |w| <= m_boson - |O| for S3, and u in [-m_boson, m_boson - O] for S2 (O >= 0, mirrored for O < 0), where w = u + O
  stays on the grid. Step B is exact only where the boson grid reaches beyond the shifted family's centre w = -O by
  about Lambda / pi transfers, m_boson >= 2 m_vertex + Lambda / pi (S3's condition). The grid check
  (ClosedSums.stepb_fit) tests it at every transfer before any tangent.

Ported on 2026-12-17 from the prototypes of 2026-12-11 to 2026-12-14 with the fixes of their review (the method page's
section on the closed boson sums)."""
import numpy as np
import scipy.linalg as sla
from scipy.special import expit

from src.Base.numerics.constants import (HEDIN_CONFLUENT_PAIR, HEDIN_DLR_EPS, HEDIN_DLR_FINEST, HEDIN_DLR_PANEL_POINTS,
                                         HEDIN_DLR_TAIL_HELD_OUT, HEDIN_DLR_TAIL_PROBES, HEDIN_DLR_WINDOW,
                                         HEDIN_STEPB_CHECK_POINTS, HEDIN_STEPB_FIT_TOL, HEDIN_TRANSFER_SYMMETRY_TOL)

#: the columns of one solve of TailBasis.node_map: as fast as all of them at once (0.14 against 0.17 s for 4e5 columns at
#: 20 frequencies, 2026-12-22), and at the tail's 20 to 50 frequencies at most 1 MB an array
NODE_MAP_COLUMNS = 1024


def kernel(m, x, beta):
    """K(m, x) = tanh(beta x / 2) / (x - i Omega_m) for the integer transfers m and the real frequencies x, of shape
    m.shape + x.shape, with beta / 2 at m = 0, x = 0."""
    m = np.asarray(m, float)[..., None]
    x = np.asarray(x, float)
    with np.errstate(invalid='ignore', divide='ignore'):
        k = np.tanh(beta * x / 2) / (x - 2j * np.pi * m / beta)
    return np.where((m == 0) & (x == 0), beta / 2, k)


def candidates(w_max, beta):
    """The candidate real frequencies: HEDIN_DLR_PANEL_POINTS Chebyshev points on each dyadic panel
    [w_max 2^-(k+1), w_max 2^-k] down to HEDIN_DLR_FINEST / beta, mirrored, with 0."""
    t = np.cos(np.pi * (np.arange(HEDIN_DLR_PANEL_POINTS) + 0.5) / HEDIN_DLR_PANEL_POINTS)
    pts, hi = [], w_max
    while hi > HEDIN_DLR_FINEST / beta:
        pts.append(hi / 2 + (hi / 2) * (t + 1) / 2)
        hi /= 2
    pos = np.sort(np.concatenate(pts))
    return np.concatenate([-pos[::-1], [0.0], pos])


def frequencies(beta, w_max, m):
    """The DLR frequencies over the integer transfers m: the candidates whose columns a pivoted QR of K(m, candidates)
    keeps above HEDIN_DLR_EPS of its largest, sorted."""
    x = candidates(w_max, beta)
    _, R, piv = sla.qr(kernel(np.asarray(m), x, beta), mode='economic', pivoting=True)
    d = np.abs(np.diag(R))
    return np.sort(x[piv[:int(np.sum(d > HEDIN_DLR_EPS * d[0]))]])


def nu_of(n, beta):
    """The fermionic Matsubara frequencies nu_n = (2n + 1) pi / beta (Grids.nu)."""
    return (2 * np.asarray(n) + 1) * np.pi / beta


def fermi_closed(x, xi, nu, beta):
    """sum over every integer m of K(m, x) / (i nu_{n + m} - xi) = beta [f(x) f(-xi) + f(xi) f(-x)] / (x + i nu - xi)
    for nu = nu_n, broadcast: the products of logistic functions keep full relative precision and cannot overflow, and
    the denominator is at least pi / beta in modulus (nu is fermionic)."""
    num = expit(-beta * x) * expit(beta * xi) + expit(-beta * xi) * expit(beta * x)
    return beta * num / (x + 1j * nu - xi)


def off_axis_parts(lam, beta):
    """(i Omega_m0, d) for poles lam off the real axis: the boson frequency nearest to each and the pole's distance from
    it, lam = i Omega_m0 + d."""
    lam = np.asarray(lam, complex)
    near = 2j * np.pi * np.round(lam.imag * beta / (2 * np.pi)) / beta
    return near, lam - near


def off_axis_kernel(m, lam, beta, order=1):
    """The columns (beta / 2) [d / (lam - i Omega_m)]^order of the poles lam off the real axis (off_axis_parts) over the
    integer transfers m, of shape m.shape + lam.shape, for simple (order 1) and double poles (order 2): beta / 2 at the
    boson frequency nearest to the pole and smaller at every other, 0 there in the limit of a pole on that frequency (as
    K(m, 0) is beta / 2 at m = 0 alone)."""
    near, d = off_axis_parts(lam, beta)
    gap = near - 2j * np.pi * np.asarray(m, float)[..., None] / beta             # i Omega_m0 - i Omega_m
    here = np.abs(gap) < np.pi / beta
    return beta / 2 * np.where(here, 1.0, d / np.where(here, 1.0, gap + d)) ** order


def off_axis_closed(lam, xi, nu, beta, order=1):
    """fermi_closed for a column of off_axis_kernel: its sum over every integer m against 1 / (i nu_{n + m} - xi) for
    nu = nu_n, broadcast. With z = lam + i nu - xi, T = tanh(beta xi / 2) and D = d coth(beta d / 2), 2 / beta at d = 0
    (coth(beta lam / 2) = coth(beta d / 2), its period being i pi), it is (beta / 2)^2 (D - d T) / z at order 1 and
    (beta / 2)^2 [(beta / 2) (D^2 - d^2) / z + d (D - d T) / z^2] at order 2, d^2 times minus the derivative by lam of
    the sum for 1 / (lam - i Omega_m), with [d / sinh(beta d / 2)]^2 written as D^2 - d^2, which cannot overflow."""
    d = off_axis_parts(lam, beta)[1]
    zero = d == 0
    D = np.where(zero, 2 / beta, d / np.tanh(beta * np.where(zero, 1.0, d) / 2))
    z = np.asarray(lam, complex) + 1j * nu - xi
    first = D - d * np.tanh(beta * xi / 2)
    if order == 1:
        return (beta / 2) ** 2 * first / z
    return (beta / 2) ** 2 * (beta / 2 * (D ** 2 - d ** 2) / z + d * first / z ** 2)


class StepBBasis:
    """Step B's basis for one transfer O and one of its two sums: the nodes (boson positions), each kept column's
    shift t (0 or O) and real frequency x (nan for a column without one), or its pole lam off the real axis (nan without
    one) and that pole's order, the LU factors of Bn (the columns at the nodes), Bn's condition number, and the rows the
    nodes were picked from (S3: |w| <= m_boson - |O|, S2: the source transfers u whose w = u + O stays on the grid). The
    constant column has neither x nor lam. Built by ClosedSums.stepb in the parent process, read-only.

    poles are the start's response poles off the real axis (none for a stable start), and off_axis lists their columns
    as (shift, order): a simple pole in w and in w + O, and at O = 0, where the two families meet, a simple and a double
    pole in w."""

    def __init__(self, O, kind, m_boson, beta, freqs, poles=()):
        w = np.arange(-m_boson, m_boson + 1)
        if kind == 'S3':
            rows = np.flatnonzero(np.abs(w) <= m_boson - abs(O))
        else:
            rows = np.flatnonzero((w + O >= -m_boson) & (w + O <= m_boson))
        shifts = (0,) if O == 0 else (0, O)
        self.poles = np.asarray(poles, complex)
        self.off_axis = ((0, 1), (0, 2)) if O == 0 else ((0, 1), (O, 1))
        nf, npole = len(freqs), len(self.poles)
        B = np.hstack([kernel(w + s, freqs, beta) for s in shifts]
                      + [off_axis_kernel(w + s, self.poles, beta, k) for s, k in self.off_axis]
                      + [np.ones((len(w), 1))])
        none = np.full(len(shifts) * nf, np.nan)
        shift = np.repeat([*shifts, *(s for s, _ in self.off_axis), 0], [nf] * len(shifts) + [npole] * 2 + [1])
        xcol = np.concatenate([freqs for _ in shifts] + [np.full(2 * npole + 1, np.nan)])
        lcol = np.concatenate([none, self.poles, self.poles, [np.nan]])
        order = np.repeat([0, *(k for _, k in self.off_axis), 0], [len(none), npole, npole, 1])
        _, R, pc = sla.qr(B[rows], mode='economic', pivoting=True)
        d = np.abs(np.diag(R))
        cols = pc[:int(np.sum(d > HEDIN_DLR_EPS * d[0]))]
        _, _, pr = sla.qr(B[rows][:, cols].T, mode='economic', pivoting=True)
        self.O, self.kind, self.rows = int(O), kind, len(rows)
        self.nodes = np.sort(rows[pr[:len(cols)]])
        self.shift, self.x, self.lam, self.order = shift[cols], xcol[cols], lcol[cols], order[cols]
        Bn = B[self.nodes][:, cols]
        self.lu = sla.lu_factor(Bn)
        self.cond = float(np.linalg.cond(Bn))

    def column_sums(self, beta, levels, nf):
        """C[j, s, i] = sum over every integer w of phi_j(w) / (i nu_{nf_i + w} - levels_s) for the kept columns
        phi_j: beta [f(x) f(-xi) + f(xi) f(-x)] / (x + i nu_{nf - t} - xi) for a pole column K(w + t, x) (fermi_closed),
        its continuation for a pole off the real axis (off_axis_closed), and the symmetric window's limit
        -(beta/2) tanh(beta xi / 2) for the constant column, which differs from the time-ordered limit by beta / 2 per
        unit of a constant summand (S2's and S3's summands vanish at large |w|, so the constant column fits their
        rounding alone)."""
        beta = float(beta)
        const = np.isnan(self.x) & (self.order == 0)
        lev = np.asarray(levels, float)
        x = np.where(np.isnan(self.x), 0.0, self.x)[:, None, None]
        nu = nu_of(np.asarray(nf)[None, None, :] - self.shift[:, None, None], beta)
        C = fermi_closed(x, lev[None, :, None], nu, beta)
        C[const] = (-beta / 2 * np.tanh(beta * lev / 2))[:, None]
        for k in (1, 2):
            at = np.flatnonzero(self.order == k)
            if len(at):
                C[at] = off_axis_closed(self.lam[at][:, None, None], lev[None, :, None], nu[at], beta, k)
        return C

    def weights(self, beta, levels, nf):
        """The node weights U[p, s, i] with sum_p U[p, s, i] E(w_p) = sum over every integer w of E(w) /
        (i nu_{nf_i + w} - levels_s) for a summand E in the span of the columns: U = Bn^-T C (column_sums)."""
        C = self.column_sums(beta, levels, nf)
        r = len(self.nodes)
        return sla.lu_solve(self.lu, C.reshape(r, -1), trans=1).reshape(C.shape)


class TailBasis:
    """The DLR tail's basis beyond the boson grid |m| <= M: the DLR frequencies wl of the transfers beyond the vertex
    box, m_vertex < |m| <= M (cycle 2's W^(2) has the box edge's kink inside it), the nodes picked among them by
    pivoted QR together with their mirror images -m_p, the fits (positions in nodes, the LU factors of Bn^T, weight
    1/2 each: the mean of the fit at the picked nodes and at their mirror images, exact for a pole sum and keeping
    time reversal for a summand with Z(-m) = conj Z(m)), the held-out transfers (the rest of the candidates), and the
    rank and condition number of Bn. ok is False where the candidates leave fewer than HEDIN_DLR_TAIL_HELD_OUT held-out
    transfers, a grid that reaches too little beyond the box for the tail and its check."""

    def __init__(self, beta, M, m_vertex, w_max):
        cand = np.concatenate([np.arange(-M, -m_vertex), np.arange(m_vertex + 1, M + 1)])
        self.M, self.m_vertex = int(M), int(m_vertex)
        self.ok = len(cand) > 0
        if not self.ok:
            self.rank, self.cond, self.nodes, self.held_out, self.wl, self.fits = 0, np.inf, cand, cand, cand, []
            return
        wl = frequencies(beta, w_max, cand)
        r = len(wl)
        _, _, pr = sla.qr(kernel(cand, wl, beta).T, mode='economic', pivoting=True)
        picked = np.sort(cand[pr[:r]])
        sets = [picked, -picked]
        self.wl = wl
        self.nodes = np.unique(np.concatenate(sets))
        self.fits = [(np.searchsorted(self.nodes, p), sla.lu_factor(kernel(p, wl, beta).T), 0.5) for p in sets]
        self.held_out = np.setdiff1d(cand, self.nodes)
        self.rank = r
        self.cond = float(np.linalg.cond(kernel(picked, wl, beta)))
        self.ok = len(self.held_out) >= HEDIN_DLR_TAIL_HELD_OUT

    def node_map(self, tau):
        """The node weights W[q] = sum over the fits of their weight times Bn^-T tau at the fit's nodes, for tau
        (rank, ...). Solved NODE_MAP_COLUMNS columns at a time: the solve holds two more arrays of its right-hand side's
        size, and tau is the largest array of a final sum (rank 2 n_fermion N^2 numbers), so that only tau and W are
        held whole (MatsubaraBackend._final_weight_bytes counts these two)."""
        r = len(self.wl)
        flat = tau.reshape(r, -1)
        W = np.zeros((len(self.nodes), flat.shape[1]), dtype=complex)
        for pos, lu, wt in self.fits:
            for c in range(0, flat.shape[1], NODE_MAP_COLUMNS):
                W[pos, c:c + NODE_MAP_COLUMNS] += wt * sla.lu_solve(lu, flat[:, c:c + NODE_MAP_COLUMNS])
        return W.reshape((len(self.nodes),) + tau.shape[1:])

    def predict(self, z, m, beta):
        """The fit at the transfers m from the summand at the nodes z (len(nodes), ...): the mean over the fits of
        K(m, wl) Bn^-1 z at the fit's nodes."""
        flat = z.reshape(len(self.nodes), -1)
        a = sum(wt * sla.lu_solve(lu, flat[pos], trans=1) for pos, lu, wt in self.fits)
        return (kernel(np.asarray(m), self.wl, beta) @ a).reshape((len(m),) + z.shape[1:])


def symmetric_grid(n):
    """Whether the fermionic indices n hold their mirror images -n - 1 in reversed order."""
    n = np.asarray(n)
    return bool(np.array_equal(n[::-1], -n - 1))


def _even(X, mirror):
    """X's mirror equal to its conjugate to HEDIN_TRANSFER_SYMMETRY_TOL of its largest element (Tangents._mirrored)."""
    if X is None:
        return True
    top = np.abs(X).max()
    return bool(top == 0 or np.abs(mirror(X) - X.conj()).max() <= HEDIN_TRANSFER_SYMMETRY_TOL * top)


def line_even(G):
    """Whether time reversal holds for the line, G(nu_{-n-1}) = conj G(nu_n): its one-body part real and its
    self-energy on the fermion grid even, as Tangents._mirrored asks of a line."""
    return _even(np.asarray(G.h), lambda X: X) and _even(G.dyn, lambda X: X[::-1])


def tail_tau(G, n, M, wl):
    """tau[l, i] = sum over |m| > M of K(m, wl_l) G(nu_{n_i + m}), (rank, len(n), N, N): the model line's sum over
    every m in closed form (fermi_closed) minus its sum on the grid, plus the Dyson remainder D = G - model (on the
    fermion grid) at |k - n| > M. Mirror-exact, (tau + conj tau(-n-1)) / 2, where the grid n is symmetric and the line
    even: the grid part sums the same terms in opposite orders at n and -n-1, and the mean makes their rounding equal,
    so that the tail keeps time reversal to rounding (a summand with a non-pole part meets the rounding of tau in Bn's
    small singular directions through its large fit coefficients: 4.8e-6 of time reversal without it on SG-Gamma/W)."""
    g = G.ctx.grids
    beta = float(g.beta)
    r, N = len(wl), G.ctx.N
    x = G.x
    n = np.asarray(n)
    m = np.arange(-M, M + 1)
    Km = kernel(m, wl, beta)                                                       # (2M+1, r)
    F = fermi_closed(wl[:, None, None], x[None, :, None], g.nu(n)[None, None, :], beta)    # (r, s, i): over every m
    for s in range(N):
        gs = 1.0 / (1j * g.nu(n[:, None] + m[None, :]) - x[s])                    # (i, 2M+1)
        F[:, s, :] -= (gs @ Km).T                                                  # less the grid's part
    tau = (G.V[None, None] * F.transpose(0, 2, 1)[:, :, None, :]) @ G.V.conj().T  # (r, i, N, N)
    if G.G is not None:                                                            # the Dyson remainder
        nf = g.n_fermion
        k = np.arange(-nf, nf)
        D = (G.G - G.model(k)).reshape(2 * nf, -1)
        dm = k[None, :] - n[:, None]
        far = np.abs(dm) > M
        for j in range(r):
            Kj = np.where(far, kernel(dm, wl[j:j + 1], beta)[..., 0], 0.0)
            tau[j] += (Kj @ D).reshape(len(n), N, N)
    if symmetric_grid(n) and line_even(G):
        for row in tau:                                       # one at a time: tau is the largest array of a final sum
            row[:] = 0.5 * (row + np.conj(row[::-1]))
    return tau


def final_weights(G, n, basis):
    """W[p, i] with sum over |m| > M of Z_fit(m) . G(nu_{n_i} + Omega_m) = sum_p Z(m_p) . W[p, i] for the line G and
    the tail's basis (M = basis.M)."""
    return basis.node_map(tail_tau(G, n, basis.M, basis.wl))


def final_weights_diagonal(G, n, basis):
    """final_weights for a line without a self-energy whose model is diagonal in the backend's basis (its eigenvectors
    the identity): the diagonals W[p, i, r] of its W[p, i], which hold nothing else, (len(basis.nodes), len(n), N)."""
    g = G.ctx.grids
    beta, x, M = float(g.beta), G.x, basis.M
    n = np.asarray(n)
    m = np.arange(-M, M + 1)
    Km = kernel(m, basis.wl, beta)                                                 # (2M+1, r)
    tau = fermi_closed(basis.wl[:, None, None], x[None, :, None], g.nu(n)[None, None, :], beta)      # (l, s, i)
    for s in range(len(x)):
        gs = 1.0 / (1j * g.nu(n[:, None] + m[None, :]) - x[s])                    # (i, 2M+1)
        tau[:, s, :] -= (gs @ Km).T
    tau = tau.transpose(0, 2, 1)                                                  # (l, i, s)
    if symmetric_grid(n) and line_even(G):
        tau = 0.5 * (tau + np.conj(tau[:, ::-1]))
    return basis.node_map(tau)


def pair_tau(G, n, m, M, wl, chunk):
    """S[l, i, a, b] = sum over |w| > M of K(w, wl_l) / ((i nu_{n_i + w + m} - x_a)(i nu_{n_i + w} - x_b)) for the
    model levels x of G: every w by partial fractions minus the grid's part. At m = 0 the confluent pairs take the
    product rule, the divided difference f[x_a, x_b] of the Fermi function (backend.fermi_difference) and its slope
    for levels closer than HEDIN_CONFLUENT_PAIR (Line.model_pair_weights' threshold). The grid's part runs over chunk
    fermionic indices at a time, so that its products, chunk (2M + 1) N^2 complex numbers, fit the tile."""
    from src.SingleReference.HedinCycles.matsubara.backend import fermi_difference, fermi_slope
    g = G.ctx.grids
    beta = float(g.beta)
    x = G.x
    N = len(x)
    n = np.asarray(n)
    nu, num_ = g.nu(n), g.nu(n + m)
    L = wl[:, None, None]
    if m != 0:                    # 1/(A B) = (1/B - 1/A) / (z_a - z_b), A = i Omega_w + z_a, B = i Omega_w + z_b
        Fa = fermi_closed(L, x[None, None, :], num_[None, :, None], beta)          # (r, i, a)
        Fb = fermi_closed(L, x[None, None, :], nu[None, :, None], beta)            # (r, i, b)
        dz = 1j * g.omega(m) - x[:, None] + x[None, :]                             # z_a - z_b, (a, b)
        S = (Fb[:, :, None, :] - Fa[:, :, :, None]) / dz[None, None]
    else:                         # the divided difference in xi of beta num(xi) h(xi), h = 1 / (wl + i nu - xi)
        dx = x[None, :] - x[:, None]                                               # x_b - x_a
        with np.errstate(divide='ignore', invalid='ignore'):
            fdd = fermi_difference(x, beta) / dx                                   # f[x_a, x_b]
        tiny = np.abs(dx) < HEDIN_CONFLUENT_PAIR
        fdd[tiny] = np.broadcast_to(fermi_slope(x, beta)[:, None], fdd.shape)[tiny]
        h = 1.0 / (L + 1j * nu[None, :, None] - x[None, None, :])                  # (r, i, s)
        numa = expit(-beta * L) * expit(beta * x) + expit(-beta * x) * expit(beta * L)   # (r, 1, a)
        S = beta * (np.tanh(beta * L / 2)[..., None] * fdd[None, None] * h[:, :, None, :]
                    + (numa * h)[:, :, :, None] * h[:, :, None, :])
    w = np.arange(-M, M + 1)
    Kw = kernel(w, wl, beta)                                                       # (2M+1, r)
    for i0 in range(0, len(n), chunk):
        nc = n[i0:i0 + chunk]
        ga = 1.0 / (1j * g.nu(nc[:, None] + w[None, :] + m)[:, :, None] - x)       # (i, w, a)
        gb = 1.0 / (1j * g.nu(nc[:, None] + w[None, :])[:, :, None] - x)           # (i, w, b)
        P = (ga[:, :, :, None] * gb[:, :, None, :]).reshape(len(nc), len(w), N * N)
        S[:, i0:i0 + chunk] -= np.matmul(Kw.T[None], P).transpose(1, 0, 2).reshape(len(wl), len(nc), N, N)
    return S


def pair_tail(G, n, m, basis, chunk):
    """W1[p, i, a, b] in the eigenbasis of G's model: sum over |w| > M of Z_fit(w) . G(nu + w + O) Y G(nu + w) =
    sum_p Z(m_p) . V (Y_eig * W1[p]) V^dag at the fermionic indices n and the transfer m (O = Omega_m). Mirror-exact
    where the grid n is symmetric: S(n, -m) = conj S(-n-1, m) (the model levels real), and at m = 0 the mean of S and
    its mirror."""
    wl, M = basis.wl, basis.M
    if symmetric_grid(n):
        if m < 0:
            return basis.node_map(np.conj(pair_tau(G, n, -m, M, wl, chunk)[:, ::-1]))
        S = pair_tau(G, n, m, M, wl, chunk)
        if m == 0:
            S = 0.5 * (S + np.conj(S[:, ::-1]))
        return basis.node_map(S)
    return basis.node_map(pair_tau(G, n, m, M, wl, chunk))


class TailResidual:
    """The held-out residual of a final sum's DLR tail: the summand Z(m) beyond the vertex box seen through
    HEDIN_DLR_TAIL_PROBES fixed rank-one probes, s_k(m) = sum Z[p, r, s, q] a_p b_r c_s d_q (complex vectors from a
    seeded generator, the same in every run), fitted at the tail's nodes and compared with s_k at the held-out
    transfers. value() is the largest difference over the probes and held-out transfers relative to the largest
    |s_k(m)| beyond the box: rounding (about 1e-12) for a pole sum in the window, and the size of the rest where the
    summand is not one (W^(2) cut by a fermion grid that ends below the boson grid, a pole outside the window, or a
    pole off the real axis)."""

    def __init__(self, basis, N):
        rng = np.random.default_rng(20261217)
        self.probes = [(rng.normal(size=(4, N)) + 1j * rng.normal(size=(4, N))) for _ in range(HEDIN_DLR_TAIL_PROBES)]
        self.basis = basis
        self.values = {}

    def probe(self, C, X, cols=None):
        """The probes of the summand Z = sum_Q C^Q (.) X^Q at one transfer (C (N_aux, N, N), X the same, or
        (N_aux, N, n_t) in the target columns `cols` alone, met by the last vector's entries there), without forming it:
        s_k = sum_Q (a C^Q b) (c X^Q d)."""
        return np.array([np.sum(((C @ b) @ a) * ((X @ (d if cols is None else d[cols])) @ c))
                         for a, b, c, d in self.probes])

    def keep(self, probes, m_boson):
        """Keep the probes (probe) of the transfers beyond the box from `probes`, (2 m_boson + 1, number of probes) on
        the boson grid."""
        for m in range(-m_boson, m_boson + 1):
            if abs(m) > self.basis.m_vertex:
                self.values[m] = np.array(probes[m + m_boson])

    def value(self, beta):
        b = self.basis
        top = max(float(np.abs(v).max()) for v in self.values.values())
        if top == 0:
            return 0.0
        z = np.stack([self.values[int(m)] for m in b.nodes])                       # (nodes, probes)
        s = np.stack([self.values[int(m)] for m in b.held_out])
        return float(np.abs(b.predict(z, b.held_out, beta) - s).max() / top)


def stepb_fit(basis, m_boson, beta, w_max, levels, n_box):
    """The grid check of step B for one basis on the boson grid |w| <= m_boson: every candidate frequency y of the
    window (candidates) and every pole off the real axis that the basis was given, in both families K(w + t, y) (t = 0
    and O), summed against the levels through the node weights and in closed form (fermi_closed, off_axis_closed) at
    HEDIN_STEPB_CHECK_POINTS fermionic indices of the vertex box n_box (shifted by O, as the sums are), with its two
    innermost. Returns the largest difference over the levels and indices, relative to the largest closed sum of its
    column, over every candidate and pole. A summand that is a pole sum in
    the window is a combination of such columns, so this bounds step B's error relative to the summand's coefficients
    (the summand's own size, where its coefficients are moderate)."""
    O, nn = basis.O, len(n_box)
    pick = np.unique(np.concatenate([np.linspace(0, nn - 1, HEDIN_STEPB_CHECK_POINTS).round().astype(int),
                                     [nn // 2 - 1, nn // 2]]).clip(0, nn - 1))
    nf = np.asarray(n_box)[pick] + O
    U = basis.weights(beta, levels, nf)                                          # (r, s, i)
    families = [(kernel, fermi_closed, candidates(w_max, beta), t, ()) for t in sorted({0, O})]
    if len(basis.poles):
        families += [(off_axis_kernel, off_axis_closed, basis.poles, t, (k,)) for t, k in basis.off_axis]
    w = np.arange(-m_boson, m_boson + 1)[basis.nodes]
    worst = 0.0
    for column, closed, y, t, order in families:
        V = column(w + t, y, beta, *order)                                         # (r, cand)
        approx = (V.T @ U.reshape(len(w), -1)).reshape((len(y),) + U.shape[1:])
        exact = closed(y[:, None, None], np.asarray(levels)[None, :, None], nu_of(nf - t, beta)[None, None, :], beta,
                       *order)
        scale = np.abs(exact).reshape(len(y), -1).max(axis=1)
        err = np.abs(approx - exact).reshape(len(y), -1).max(axis=1)
        worst = max(worst, float((err / np.where(scale > 0, scale, 1.0)).max()))
    return worst


class ClosedSums:
    """The closed boson sums of one backend (cost lever 2), for its grids and start line: the DLR frequencies of the
    boson grid, step B's bases per transfer and sum (stepb), the tail's basis, and the grid check (stepb_fit, reasons).
    Built once, in the parent process before any transfer is forked, so that forked workers read the same bases
    bitwise (pivoted QR may break near ties another way under another BLAS or thread count, which moves the nodes and
    the results at the fits' accuracy, about 1e-9 in S2 and S3).

    levels are the start line's levels relative to mu and span their span (Hartree), which sets the window
    w_max = HEDIN_DLR_WINDOW span: from 'H' the start line has Hartree levels, and its span is theirs. poles are the
    start's response poles off the real axis (complex, Hartree, MatsubaraBackend.start_off_axis_poles), which step B's
    bases hold as columns of their own. The tail's basis goes without them: it is fitted beyond the vertex box, whose
    edge lies far outside every such pole, and there real frequencies hold them (TailResidual flags where they do not,
    as in SG-Gamma/W with a singlet's pole almost on a boson frequency)."""

    def __init__(self, grids, levels, span, n_box, poles=()):
        self.beta = float(grids.beta)
        self.mb, self.mv = int(grids.m_boson), int(grids.m_vertex)
        self.levels = np.asarray(levels, float)
        self.span = float(span)
        self.w_max = HEDIN_DLR_WINDOW * self.span
        self.Lambda = self.beta * self.w_max
        self.n_box = np.asarray(n_box)
        self.poles = np.asarray(poles, complex)
        self.freqs = frequencies(self.beta, self.w_max, np.arange(-self.mb, self.mb + 1))
        self._stepb = {}
        self.tail = TailBasis(self.beta, self.mb, self.mv, self.w_max)
        fits, conds = [], []
        for O in range(self.mv + 1):
            for kind in ('S2', 'S3'):
                basis = self.stepb(O, kind)
                fits.append(stepb_fit(basis, self.mb, self.beta, self.w_max, self.levels, self.n_box))
                conds.append(basis.cond)
        self.fit = max(fits)
        self.info = dict(Lambda=self.Lambda, span=self.span, frequencies=len(self.freqs), stepb_fit=self.fit,
                         stepb_cond=max(conds), stepb_columns=max(len(b.nodes) for b in self._stepb.values()),
                         tail_rank=self.tail.rank, tail_nodes=len(self.tail.nodes), tail_cond=self.tail.cond,
                         tail_held_out=len(self.tail.held_out))

    def stepb(self, O, kind):
        """Step B's basis for the transfer O and the sum kind ('S2' or 'S3'), built once."""
        key = (int(O), kind)
        if key not in self._stepb:
            self._stepb[key] = StepBBasis(O, kind, self.mb, self.beta, self.freqs, self.poles)
        return self._stepb[key]

    def reasons(self):
        """Why the grid cannot take the closed sums: step B's check above HEDIN_STEPB_FIT_TOL, or a tail without
        enough transfers beyond the vertex box (an empty list where it can)."""
        out = []
        if self.fit > HEDIN_STEPB_FIT_TOL:
            out.append(f'step B\'s grid check misses by {self.fit:.2g} (HEDIN_STEPB_FIT_TOL = '
                       f'{HEDIN_STEPB_FIT_TOL:g}): '
                       f'the boson grid (m_boson {self.mb}) reaches too little beyond the vertex box (m_vertex '
                       f'{self.mv}) at Lambda = {self.Lambda:.0f}, m_boson >= 2 m_vertex + Lambda / pi = '
                       f'{2 * self.mv + int(np.ceil(self.Lambda / np.pi))} by the rule, '
                       f'{self.smallest_m_boson()} by the check')
        if not self.tail.ok:
            out.append(f'the DLR tail has {len(self.tail.held_out)} held-out transfers beyond the vertex box '
                       f'(HEDIN_DLR_TAIL_HELD_OUT = {HEDIN_DLR_TAIL_HELD_OUT}) for {self.tail.rank} frequencies')
        return out

    def check_at(self, m_boson):
        """Step B's grid check on the boson grid |w| <= m_boson: the largest stepb_fit over every transfer of the vertex
        box and both sums (the check's worst transfer need not be the box's edge: on He/cc-pVDZ at m_boson 50 it is
        O = 13)."""
        freqs = frequencies(self.beta, self.w_max, np.arange(-m_boson, m_boson + 1))
        return max(stepb_fit(StepBBasis(O, kind, m_boson, self.beta, freqs, self.poles), m_boson, self.beta, self.w_max,
                             self.levels, self.n_box) for O in range(self.mv + 1) for kind in ('S2', 'S3'))

    def smallest_m_boson(self):
        """The smallest m_boson above this grid's at which step B's check passes (check_at), by bisection from the rule
        2 m_vertex + Lambda / pi (doubled until it passes). Called where this grid fails, for the flag's message: a
        few checks, seconds at tier B's grids."""
        lo = self.mb
        hi = max(self.mb + 1, 2 * self.mv + int(np.ceil(self.Lambda / np.pi)))
        while self.check_at(hi) > HEDIN_STEPB_FIT_TOL:
            lo, hi = hi, 2 * hi
        while hi - lo > 1:
            mid = (lo + hi) // 2
            lo, hi = (lo, mid) if self.check_at(mid) <= HEDIN_STEPB_FIT_TOL else (mid, hi)
        return hi
