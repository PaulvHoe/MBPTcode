"""Second-order tangents along the map on the start line (milestone 5, stages B and C).

At cycle 3 the SG schemes differentiate a cycle-2 self-energy that holds X2 = along_map(X, legs), the first-order
tangent of a cycle-1 quantity X (Sigma^(1), or SG-Gamma/W's Sigma_xc^(1)) along the legs' vertex Y, one source per
Coulomb factor at every inner transfer Omega. Its tangent along an outer direction Z of the start line G0 at the outer
transfer O is

    D_Z X2 = D^2 X [G0 Y G0, G0 Z G0] + D X [G0 Ytilde G0],
    Ytilde(nu; Omega, O) = Z(O) G0(nu + Omega) Y(Omega) + Y(Omega) G0(nu + O) Z(O) + D_Z Y(Omega | O),

the second-order Dyson response of X to Y and Z read as one-body perturbations of G0, plus the legs' own response
D_Z Y (the start's BSE differentiated, Tangents._solve_vertex). Every object X is built from is a cycle-1 object on
G0, a model line with static vertices and directions, so each rule is the product rule of its first-order rule
(tangents.py) with one more factor perturbed, and the sums over nu are exact: up to four propagators of G0, the third
divided differences of the Fermi function (square_weights, beside tangents.triangle_weights). The sums over the boson
grid are those of the first-order rules (Tangents._sigma_terms) differentiated term by term, and so are their tails:
the tail of a line perturbed twice is a second divided difference of the one-line tail weight (tail_divided).

Frequencies follow tangents.py: a first-order object has nu + Omega at its outgoing end, a second-order one
nu + Omega + O, the vertex of a pair density keeps its density end at w, and a coupling is read at its vertex end.
Inner transfers run over the boson grid for the static parts (the Hartree and exchange of the second-order density)
and over the vertex box for the parts on the vertex box, outer transfers over the vertex box. Sources: y the inner
(the legs' factors), z the outer.

Scope: the start line in its own orbitals (eigenvectors the identity) and the cycle-1 operations the SG schemes'
cycle 2 differentiates (sigma_h, sigma_x, sigma_gw and sigma_il on static vertices, polarizability, screen,
solve_vertex and solve_l with static kernels, apply_kernel, vertex_legs), and the Hartree and exchange of the Dyson
line G^(1) on a cycle-1 self-energy (SG-Gamma/W without its lag at cycle 3), whose second-order density the
first-order engine assembles (_line_density2). Anything else raises NotImplementedError. The cycle-3 engine calls it
for the tangent of an along-map result (tangents.Tangents._along_map), one outer transfer at a time, with itself as
the first-order engine along the outer direction.

Cost: an outer transfer holds arrays of up to (2 m_vertex + 1)(2 m_boson + 1) N_aux^3 N^2 complex numbers
(second_order_bytes), and most of its time goes to the second-order pair densities (_pair2), whose products with the
four-propagator weights are elementwise (35 of 41 s of SG-I/L's cycle 3 on H2/6-31G). Every einsum of three or more
factors takes a contraction path (optimize=True).
"""
import threading

import numpy as np
from scipy.special import psi

from src.Base.numerics.constants import HEDIN_CONFLUENT as _CONFLUENT
from src.SingleReference.HedinCycles.matsubara.backend import ThreePoint, _trigamma, apply_sandwich, depends_on
from src.SingleReference.HedinCycles.matsubara.tangents import (Seed, Tangents, _dd3, _f, _identity_basis,
                                                                pair_weights, triangle_weights)


def second_order_bytes(N, naux, bosons, transfers, n_box):
    """The bytes SecondTangents holds for one outer transfer (one per worker), counted from the code for the SG
    schemes' cycle 3, with b = bosons (2 m_boson + 1), t = transfers (2 m_vertex + 1) and n_box = 2 n_vertex: three
    arrays of t b N_aux^3 N^2 complex numbers (the second-order vertices of the start's BSE and of K L, and the
    second-order coupling), two of t b N_aux^4 (the second-order polarizability and screening), the first-order vertex
    tangents at every inner transfer, t b N_aux^2 N^2, the self-energy's products, 2 n_box b N_aux^2 N^2, and the
    result twice (BoxVertexTangent and SG-Gamma/W's copy through its vertex, R7), 2 (b + t n_box) N_aux^2 N^2.
    H2/6-31G at test_hedin_cycles_tier2's grids (N = 4, N_aux = 10): 0.72 GB, where SG-I/L's cycle 3 raised the
    process's peak resident memory from 0.17 GB (cycle 2) to 0.95 GB."""
    big = transfers * bosons * naux ** 2
    return 16 * (3 * big * naux * N ** 2 + 2 * big * naux ** 2 + big * N ** 2
                 + 2 * n_box * bosons * naux ** 2 * N ** 2 + 2 * (bosons + transfers * n_box) * naux ** 2 * N ** 2)


# ------------------------------------------------------------------------------ exact weights
def _d3f(x, beta):
    """f'''(x) of the Fermi function f(x) = 1 / (exp(beta x) + 1)."""
    f = _f(x, beta)
    return -beta ** 3 * f * (1 - f) * (1 - 6 * f + 6 * f * f)


def _dd4(xa, za, xb, zb, xc, zc, xd, zd, beta):
    """f[za, zb, zc, zd] with confluent points handled, arrays broadcast: for the first pair among (a, d), (a, c) and
    (a, b) that lies HEDIN_CONFLUENT apart, f[S] = (f[S without j] - f[S without i]) / (z_i - z_j), the three-point
    differences confluent as _dd3 holds them, and f'''(x_a) / 6 where all four meet."""
    ad, ac, ab = np.abs(za - zd), np.abs(za - zc), np.abs(za - zb)
    bcd = _dd3(xb, zb, xc, zc, xd, zd, beta)
    with np.errstate(divide='ignore', invalid='ignore'):
        r1 = (_dd3(xa, za, xb, zb, xc, zc, beta) - bcd) / (za - zd)
        r2 = (_dd3(xa, za, xb, zb, xd, zd, beta) - bcd) / (za - zc)
        r3 = (_dd3(xa, za, xc, zc, xd, zd, beta) - bcd) / (za - zb)
    r4 = _d3f(xa, beta) / 6
    return np.where(ad >= _CONFLUENT, r1, np.where(ac >= _CONFLUENT, r2, np.where(ab >= _CONFLUENT, r3, r4)))


def square_weights(line, shifts):
    """Q[w, a, b, c, d] = (1/beta) sum_nu G_a(nu + i s_a) G_b(nu + i s_b) G_c(nu + i s_c) G_d(nu + i s_d) for the model
    levels of line, shifts = (s_a, s_b, s_c, s_d) bosonic indices (arrays over w broadcast together): the third divided
    difference f[z_a, z_b, z_c, z_d] of the Fermi function at z = x - i Omega_s, as triangle_weights is the second."""
    g = line.ctx.grids
    x = line.x
    s = [np.asarray(v)[:, None, None, None, None] for v in shifts]
    xs = [x[None, :, None, None, None], x[None, None, :, None, None], x[None, None, None, :, None],
          x[None, None, None, None, :]]
    zs = [xv - 1j * g.omega(sv) for xv, sv in zip(xs, s)]
    return _dd4(xs[0], zs[0], xs[1], zs[1], xs[2], zs[2], xs[3], zs[3], g.beta)


def _tetragamma(z):
    """psi_2(z) = -2 sum_k 1/(z + k)^3 for complex z off the poles: the recurrence up to Re z >= 20, then the
    asymptotic series -1/z^2 - 1/z^3 - 1/(2 z^4) + 1/(6 z^6) - 1/(6 z^8) + 3/(10 z^10) - 5/(6 z^12), whose next term
    is below 1e-17 there (backend._trigamma's series differentiated)."""
    z = np.asarray(z, dtype=complex)
    out = np.zeros_like(z)
    shift = np.maximum(0, np.ceil(20 - z.real)).astype(int)
    for k in range(int(shift.max()) if shift.size else 0):
        mask = shift > k
        out[mask] -= 2.0 / (z[mask] + k) ** 3
    w = z + shift
    inv = 1.0 / w
    inv2 = inv * inv
    series = (-inv2 - inv2 * inv - 0.5 * inv2 * inv2
              + inv2 ** 3 * (1 / 6 + inv2 * (-1 / 6 + inv2 * (3 / 10 - inv2 * 5 / 6))))
    return out + series


def _tail_t(z, beta, M, L):
    """(t, t', t'') at the arrays z of the one-line tail weight t(z) = (1/beta) [sum_{m > M} + sum_{m < -L}]
    1 / ((i Omega_m + z) i Omega_m) (backend.tail_weights for z = i nu - x): t = u / (2 pi i z) with
    u = psi(M + 1 + c) - psi(M + 1) + psi(L + 1) - psi(L + 1 - c), c = beta z / (2 pi i)."""
    A = 2j * np.pi
    kappa = beta / A
    c = kappa * z
    u = psi(M + 1 + c) - psi(M + 1) + psi(L + 1) - psi(L + 1 - c)
    du = kappa * (_trigamma(M + 1 + c) + _trigamma(L + 1 - c))
    d2u = kappa ** 2 * (_tetragamma(M + 1 + c) - _tetragamma(L + 1 - c))
    t = u / (A * z)
    dt = du / (A * z) - t / z
    d2t = d2u / (A * z) - 2 * dt / z
    return t, dt, d2t


def tail_divided(zs, beta, M, L):
    """(1/beta) [sum_{m > M} + sum_{m < -L}] prod_k 1 / (i Omega_m + z_k) / (i Omega_m) for k = 1, 2 or 3 arrays z_k
    (broadcast): t(z_1), -t[z_1, z_2] and +t[z_1, z_2, z_3] by partial fractions, confluent points through t' and t''
    (the order of the pairs as in _dd3). With z_k = i (nu + Omega_k) - x_k this is the tail beyond the boson grid of a
    line perturbed k - 1 times (backend.tail_pair_weights is the case k = 2, M = L)."""
    zs = np.broadcast_arrays(*[np.asarray(z, dtype=complex) for z in zs])
    vals = [_tail_t(z, beta, M, L) for z in zs]
    if len(zs) == 1:
        return vals[0][0]

    def dd2(i, j):
        near = np.abs(zs[i] - zs[j]) < _CONFLUENT
        with np.errstate(divide='ignore', invalid='ignore'):
            r = (vals[i][0] - vals[j][0]) / (zs[i] - zs[j])
        return np.where(near, vals[i][1], r)
    if len(zs) == 2:
        return -dd2(0, 1)
    z0, z1, z2 = zs
    with np.errstate(divide='ignore', invalid='ignore'):
        r1 = (dd2(0, 1) - dd2(1, 2)) / (z0 - z2)
        r2 = (dd2(0, 2) - dd2(1, 2)) / (z0 - z1)
    r3 = 0.5 * vals[0][2]
    return np.where(np.abs(z0 - z2) >= _CONFLUENT, r1, np.where(np.abs(z0 - z1) >= _CONFLUENT, r2, r3))


# --------------------------------------------------------------------------------- engine
class SecondTangents:
    """The tangent along an outer direction of the start line of along_map(X, legs), for the cycle-1 quantities X of
    the SG schemes' cycle 2 (module docstring).

    backend: the Matsubara backend, legs: the legs of the derivative along the map (on the start line, with a static
    vertex), outer: the outer direction, a ThreePoint whose static part (2 m_boson + 1, R_Z, N, N) gives Z at every
    boson transfer (its transfers of the vertex box are used). along_map(X, ks) returns, for the outer transfers ks of
    the vertex box (all of them for None), {k: (static, dyn)}: the static part (2 m_boson + 1, R_Z, R_Y, N, N) over the
    inner transfers of the boson grid and
    the part on the vertex box (2 m_vertex + 1, R_Z, R_Y, 2 n_vertex, N, N) over the inner transfers of the vertex box,
    each None where X has no such part. legs_term=False leaves out the legs' own response D_Z Y (the second derivative
    alone, symmetric in the two directions where they are the same). tz: the first-order engine along the outer
    direction (a Tangents seeded on the start line with outer), a new one for None: the cycle-3 engine passes itself
    (Tangents._along_map), so that the two share their first-order tangents.

    Memory: the intermediate arrays of an outer transfer (the second-order density, vertex, screening and coupling,
    the largest (2 m_vertex + 1)(2 m_boson + 1) N_aux^3 N^2 complex numbers) are kept for the transfer being computed
    alone, one per thread, and dropped when the thread moves to the next."""

    def __init__(self, backend, legs, outer, legs_term=True, tz=None):
        line0 = backend.line0
        if legs.line is not line0:
            raise ValueError('the legs of the derivative along the map must sit on the start line')
        if legs.vertex.dyn is not None or outer.dyn is not None or outer.static is None:
            raise NotImplementedError('second-order tangents along the map take static legs and a static outer '
                                      'direction')
        if not _identity_basis(line0):
            raise NotImplementedError('the second-order tangents work in the start line\'s own orbitals, where its '
                                      'eigenvectors are the identity')
        if tz is not None and (tz.seed.leaf is not line0 or tz.seed.Y is not outer):
            raise ValueError('the outer engine must be seeded on the start line along the outer direction')
        g = backend.grids
        self.backend, self.ctx, self.g, self.line = backend, backend.ctx, g, line0
        self.bosons, self.vbox = g.boson_m, g.vertex_m
        self.Y = np.stack([legs.vertex.static_at(m) for m in g.boson_m])                     # (w, y, N, N)
        self.Z = outer.static                                                                # (w, z, N, N)
        self.ty = Tangents(backend, Seed(line0, ThreePoint(self.ctx, False, self.Y)))
        self.tz = Tangents(backend, Seed(line0, outer)) if tz is None else tz
        self.dzy = self.tz(legs.vertex) if legs_term else None                               # D_Z Y, or None
        self._local = threading.local()

    @property
    def _cache(self):
        """This thread's intermediate arrays, for the outer transfer it computes (along_map)."""
        local = self._local
        if not hasattr(local, 'cache'):
            local.cache, local.k = {}, None
        return local.cache

    def _begin(self, k):
        """Drop this thread's arrays of another outer transfer before transfer k is computed."""
        cache = self._cache
        if self._local.k != k:
            cache.clear()
            self._local.k = k

    # --------------------------------------------------------------------------- helpers
    def _g(self, n):
        """The start line at the fermionic indices n (any shape): (*n.shape, N), diagonal in its own orbitals."""
        return 1.0 / (1j * self.g.nu(np.asarray(n))[..., None] - self.line.x)

    def _leaf(self, G):
        if G is not self.line:
            raise NotImplementedError('second-order tangents along the map of an object on a line other than the start '
                                      'line are not written')

    def _yz(self, k, Om):
        """Y(Omega) (y, N, N), Z(O) (z, N, N) and D_Z Y(Omega | O) (z, y, N, N) or None, for O = vbox[k]."""
        bi = self.g.boson_index
        dzy = None if self.dzy is None else self.dzy.at(k, [bi(Om)])[0]
        return self.Y[bi(Om)], self.Z[bi(self.vbox[k])], dzy

    def _tail_k(self, n, shifts, M, L):
        """tail_divided over k = len(shifts) propagators of the start line at nu_n + Omega_s: (nn, N) for one,
        (nn, a, b) for two, (nn, a, c, b) for three (the middle orbital second)."""
        g, x = self.g, self.line.x
        nu = g.nu(np.asarray(n))
        z = [1j * (nu + g.omega(s)) for s in shifts]
        if len(shifts) == 1:
            return tail_divided([z[0][:, None] - x], g.beta, M, L)
        if len(shifts) == 2:
            return tail_divided([z[0][:, None, None] - x[None, :, None], z[1][:, None, None] - x[None, None, :]],
                                g.beta, M, L)
        return tail_divided([z[0][:, None, None, None] - x[None, :, None, None],
                             z[1][:, None, None, None] - x[None, None, :, None],
                             z[2][:, None, None, None] - x[None, None, None, :]], g.beta, M, L)

    def _coupling_first(self, t, W, k, m):
        """The first-order screened coupling C^Q(w; m) of the engine t at its transfer k over the whole boson grid,
        zero where it is not known (Tangents._coupling_block): (w, R, Q, N, N) and the mask of the known w."""
        nb = len(self.bosons)
        tW = t(W)
        dst, dC = t._coupling_block(tW, k, m, np.arange(nb))
        out = np.zeros((nb,) + dC.shape[1:], dtype=complex)
        out[dst] = dC
        known = np.zeros(nb, dtype=bool)
        known[dst] = True
        return out, known

    # ---------------------------------------------------------------------------- top level
    def along_map(self, X, ks=None):
        """{k: (static, dyn)} for the outer transfers ks of the vertex box (all of them for None, class docstring),
        sources (z, y) in that order."""
        out = {}
        for k in (range(len(self.vbox)) if ks is None else ks):
            self._begin(k)
            static, dyn = self._second(X, k)
            out[k] = (None if static is None else np.swapaxes(static, 1, 2),
                      None if dyn is None else np.swapaxes(dyn, 1, 2))
        return out

    def _second(self, obj, k):
        """(static (w, y, z, N, N), dyn (j, y, z, nn, N, N)) of the second-order tangent of the self-energy obj at the
        outer transfer k, None where obj has no such part."""
        op = obj.recipe[0]
        if op in ('add', 'sub'):
            a, b = self._second(obj.recipe[1], k), self._second(obj.recipe[2], k)
            sign = 1 if op == 'add' else -1
            return tuple(_plus(u, v, sign) for u, v in zip(a, b))
        if op == 'neg':
            return tuple(None if u is None else -u for u in self._second(obj.recipe[1], k))
        if op == 'zero':
            return (None, None)
        if op == 'sigma_h':
            return (self._hartree2(obj.recipe[1], k), None)
        if op == 'sigma_x':
            return (self._exchange2(obj.recipe[1], k), None)
        if op == 'sigma_gw':
            G, W, vertex = obj.recipe[1:]
            return (self._exchange2(G, k), self._sigma2(G, vertex, k, W))
        if op == 'sigma_il':
            G, X = obj.recipe[1:]
            return (None, self._sigma2(G, X, k, None))
        if not depends_on(obj, self.line):
            return (None, None)
        raise NotImplementedError(f'no second-order rule for {op!r} along the map')

    # ---------------------------------------------------------------------------- densities
    def _density2(self, k):
        """rho_YZ(Omega, O) = (1/beta) sum_nu G0(nu + Omega + O) Ytilde(nu) G0(nu) at every inner transfer of the boson
        grid and O = vbox[k]: (w, y, z, N, N). Three propagators for Z G0 Y and Y G0 Z, two for D_Z Y."""
        key = ('rho', k)
        if key not in self._cache:
            bi, line = self.g.boson_index, self.line
            O, Om = self.vbox[k], self.bosons
            Z, zero = self.Z[bi(O)], np.zeros_like(Om)
            out = (np.einsum('zac,wycb,wacb->wyzab', Z, self.Y, triangle_weights(line, (Om + O, Om, zero)),
                             optimize=True)
                   + np.einsum('wyac,zcb,wacb->wyzab', self.Y, Z, triangle_weights(line, (Om + O, zero + O, zero)),
                               optimize=True))
            if self.dzy is not None:
                out = out + np.swapaxes(self.dzy.at(k, None), 1, 2) * pair_weights(line, Om + O)[:, None, None]
            self._cache[key] = out
        return self._cache[key]

    def _line_density2(self, G, k):
        """rho_YZ(Omega, O) of a Dyson line G = [G0^-1 - dSigma]^-1 on a cycle-1 self-energy dSigma (G^(1)), at every
        inner transfer of the boson grid and O = vbox[k]: (w, y, z, N, N). With Ytilde = Y + D_Y dSigma and Ztilde =
        Z + D_Z dSigma the directions of G's first-order tangents (Tangents' rule for a Dyson line, its frequency
        dependent part on the vertex box), it is

            (1/beta) sum_nu [G(nu+Omega+O) Ztilde(nu+Omega) G(nu+Omega) Ytilde(nu) G(nu)
                             + G(nu+Omega+O) Ytilde(nu+O) G(nu+O) Ztilde(nu) G(nu)
                             + G(nu+Omega+O) (D_Z Y + D_Z D_Y dSigma)(nu) G(nu)],

        the first two the first-order engine's triangles along Z with Ytilde as the vertex (Tangents.triangle and
        _box_triangle), the last its shifted pair sums (_chi_shifted, _box_chi_shifted) of the inner direction's own
        response, D_Z D_Y dSigma this engine's second-order tangent of dSigma. lag=False needs it from cycle 3 on, where
        SG-Gamma/W's Lambda and Lambda_H at cycle 2 hold Sigma_H[G^(1)]."""
        key = ('rho_line', id(G), k)
        if key not in self._cache:
            if G.recipe[0] != 'dyson' or not depends_on(G, self.line):
                raise NotImplementedError('second-order tangents along the map take the start line or a Dyson line on '
                                          'it, not a line built otherwise')
            O, pos = self.vbox[k], np.arange(len(self.bosons))
            ty_line, tz_line = self.ty(G), self.tz(G)
            Yt = ty_line.Y                                                    # static (w, y, N, N), dyn on the box
            out = self.tz.triangle(tz_line, Yt.static, O, pos)                # (w, z, y, N, N)
            if Yt.dyn is not None:
                out = out + self.tz._box_triangle(G, tz_line, Yt.dyn, O, pos)
            s2, d2 = self._second(G.recipe[1], k)                             # (w, y, z, ...) and (j, y, z, n, ...)
            X = np.zeros_like(out) if s2 is None else np.swapaxes(s2, 1, 2)
            if self.dzy is not None:
                X = X + self.dzy.at(k, None)
            out = out + self.tz._chi_shifted(G, X, O, self.bosons)
            if d2 is not None:
                out = out + self.tz._box_chi_shifted(G, np.swapaxes(d2, 1, 2), O, pos)
            self._cache[key] = (G, np.swapaxes(out, 1, 2))     # G kept, so that its id is not reused
        return self._cache[key][1]

    def _rho2(self, G, k):
        """The second-order density of the line G: the start line's (_density2) or a Dyson line's (_line_density2)."""
        return self._density2(k) if G is self.line else self._line_density2(G, k)

    def _hartree_coefficients2(self, G, k):
        """spin sum_ab B^P_ba rho_YZ(Omega, O)_ab, the coefficients of the factors B^P in Sigma_H of G's second-order
        density: (w, y, z, P)."""
        ctx = self.ctx
        B, N = ctx.B, ctx.N
        rho = self._rho2(G, k)
        coeff = ctx.spin * (rho.reshape(-1, N * N) @ B.transpose(0, 2, 1).reshape(-1, N * N).T)      # both spins
        return coeff.reshape(rho.shape[:3] + (-1,))

    def _hartree2(self, G, k):
        coeff = self._hartree_coefficients2(G, k)
        N = self.ctx.N
        return (coeff.reshape(-1, coeff.shape[-1]) @ self.ctx.B.reshape(-1, N * N)).reshape(coeff.shape[:3] + (N, N))

    def _exchange2(self, G, k):
        return -apply_sandwich(self.ctx.exchange_map, self._rho2(G, k))

    def hartree_coefficients(self, X, k):
        """The Hartree coefficients of the second-order tangent of a sum of Hartree self-energies X (SG-Gamma/W's
        Lambda_H holds one): (2 m_boson + 1, R_Z, R_Y, P) at the outer transfer k, its incoming inner transfer on the
        boson grid (outgoing Omega + O), None where X does not depend on the start line."""
        self._begin(k)
        c = self._coefficients(X, k)
        return None if c is None else np.swapaxes(c, 1, 2)

    def _coefficients(self, obj, k):
        op = obj.recipe[0]
        if op in ('add', 'sub'):
            return _plus(self._coefficients(obj.recipe[1], k), self._coefficients(obj.recipe[2], k),
                         1 if op == 'add' else -1)
        if op == 'neg':
            c = self._coefficients(obj.recipe[1], k)
            return None if c is None else -c
        if op == 'sigma_h':
            return self._hartree_coefficients2(obj.recipe[1], k)
        if op == 'zero' or not depends_on(obj, self.line):
            return None
        raise NotImplementedError(f'{op!r} is not a Hartree self-energy: no Hartree coefficients')

    # ---------------------------------------------------------------------- pair densities
    def _pair2(self, gam, Vy, Vz, Vyz, k, Om):
        """rho_YZ^q(w; Omega, O) = (1/beta) sum_nu [G0 Gamma G0]_YZ for a static vertex gam^q(w) (w, q, N, N), its
        first-order tangents Vy (w, y, q, N, N) at Omega and Vz (w, z, q, N, N) at O, and Vyz (w, y, z, q, N, N), at
        every w of the boson grid: (w, y, z, q, N, N). The vertex keeps its density end at w, the pair runs from nu to
        nu + w + Omega + O. Nine terms: the outgoing line twice (Z G0 Y, Y G0 Z, D_Z Y), the incoming line twice, one
        on each line, a line with a vertex tangent, and the vertex's second order."""
        line, w = self.line, self.bosons
        Y, Z, dzy = self._yz(k, Om)
        O = self.vbox[k]
        zero = np.zeros_like(w)
        st = w + Om + O

        def sq(*s):
            return square_weights(line, s)

        def tri(*s):
            return triangle_weights(line, s)
        out = (np.einsum('zab,ybc,wqcd,wabcd->wyzqad', Z, Y, gam, sq(st, w + Om, w, zero), optimize=True)
               + np.einsum('yab,zbc,wqcd,wabcd->wyzqad', Y, Z, gam, sq(st, w + O, w, zero), optimize=True)
               + np.einsum('wqab,zbc,ycd,wabcd->wyzqad', gam, Z, Y, sq(st, zero + Om + O, zero + Om, zero),
                           optimize=True)
               + np.einsum('wqab,ybc,zcd,wabcd->wyzqad', gam, Y, Z, sq(st, zero + Om + O, zero + O, zero),
                           optimize=True)
               + np.einsum('yab,wqbc,zcd,wabcd->wyzqad', Y, gam, Z, sq(st, w + O, zero + O, zero), optimize=True)
               + np.einsum('zab,wqbc,ycd,wabcd->wyzqad', Z, gam, Y, sq(st, w + Om, zero + Om, zero), optimize=True))
        if dzy is not None:
            out = out + (np.einsum('zyab,wqbd,wabd->wyzqad', dzy, gam, tri(st, w, zero), optimize=True)
                         + np.einsum('wqab,zybd,wabd->wyzqad', gam, dzy, tri(st, zero + Om + O, zero), optimize=True))
        if Vz is not None:
            out = out + (np.einsum('yab,wzqbd,wabd->wyzqad', Y, Vz, tri(st, w + O, zero), optimize=True)
                         + np.einsum('wzqab,ybd,wabd->wyzqad', Vz, Y, tri(st, zero + Om, zero), optimize=True))
        if Vy is not None:
            out = out + (np.einsum('zab,wyqbd,wabd->wyzqad', Z, Vy, tri(st, w + Om, zero), optimize=True)
                         + np.einsum('wyqab,zbd,wabd->wyzqad', Vy, Z, tri(st, zero + O, zero), optimize=True))
        if Vyz is not None:
            out = out + Vyz * pair_weights(line, st)[:, None, None, None]
        return out

    def _first_vertex(self, vertex, k):
        """The first-order tangents of a static vertex: [Vy at each inner transfer of the vertex box] (w, y, q, N, N)
        and Vz at the outer transfer k (w, z, q, N, N), None where the vertex does not depend on the start line."""
        ty, tz = self.ty(vertex), self.tz(vertex)
        Vy = [None if ty is None else ty.at(j, None) for j in range(len(self.vbox))]
        return Vy, None if tz is None else tz.at(k, None)

    def _vertex2(self, vertex, k):
        """The second-order tangent of a static vertex or of K L at every w and inner transfer of the vertex box:
        (j, w, y, z, q, N, N), None where it does not depend on the start line."""
        key = ('vertex', id(vertex), k)
        if key in self._cache:
            return self._cache[key][1]
        op = vertex.recipe[0]
        if op == 'solve_vertex':
            G, K = vertex.recipe[1:]
            out = None if K.coefficients == (0.0, 0.0) else self._solve2(vertex, G, K, k)
        elif op == 'apply_kernel':
            out = self._apply2(*vertex.recipe[1:], k)
        elif not depends_on(vertex, self.line):
            out = None
        else:
            raise NotImplementedError(f'no second-order rule for the vertex {op!r} along the map')
        self._cache[key] = (vertex, out)            # the vertex kept, so that its id is not reused
        return out

    def _solve2(self, vertex, G, K, k):
        """Gamma_YZ of Gamma = 1 + K G0 G0 Gamma with a static K: (1 - K chi(w + Omega + O)) Gamma_YZ = K rho' with rho'
        the pair density's first eight terms (Tangents._solve_vertex one order up)."""
        if not K.is_static:
            raise NotImplementedError('the second-order tangent of a vertex with a dynamic kernel is not written')
        self._leaf(G)
        N = self.ctx.N
        Kmat = K.static_matrix()
        gam = self.ty._vertex_static_all(vertex)
        Vy, Vz = self._first_vertex(vertex, k)
        O = self.vbox[k]
        out = []
        for j, Om in enumerate(self.vbox):
            rho = self._pair2(gam, Vy[j], Vz, None, k, Om)                              # (w, y, z, q, N, N)
            F = pair_weights(self.line, self.bosons + Om + O)                            # (w, N, N)
            res = np.empty_like(rho)
            for i in range(len(self.bosons)):
                A = np.eye(N * N) - Kmat * F[i].reshape(1, N * N)                       # K chi, chi diagonal here
                rhs = Kmat @ rho[i].reshape(-1, N * N).T
                res[i] = np.linalg.solve(A, rhs).T.reshape(rho[i].shape)
            out.append(res)
        return np.stack(out)

    def _apply2(self, K, L, k):
        """(K L)_YZ = K rho[Gamma_L]_YZ for a static K and L = G0 Gamma_L G0 (Tangents._apply_kernel one order up)."""
        if not K.is_static:
            raise NotImplementedError('the second-order tangent of a dynamic kernel applied to L is not written')
        self._leaf(L.line)
        gam = self.ty._vertex_static_all(L.vertex)
        Vy, Vz = self._first_vertex(L.vertex, k)
        Vyz = self._vertex2(L.vertex, k)
        return np.stack([K.static_apply(self._pair2(gam, Vy[j], Vz, None if Vyz is None else Vyz[j], k, Om))
                         for j, Om in enumerate(self.vbox)])

    # ------------------------------------------------------------------------------ bosons
    def _polarizability2(self, P, k):
        """P_YZ[j, w, y, z, P, Q] = spin sum_ab B^P_ba rho[Gamma]_YZ^Q(w)_ab, stored at its incoming w (outgoing
        w + Omega + O), as Tangents._polarizability."""
        G, vertex = P.recipe[1:]
        self._leaf(G)
        gam = self.ty._vertex_static_all(vertex)
        Vy, Vz = self._first_vertex(vertex, k)
        Vyz = self._vertex2(vertex, k)
        B = self.ctx.B
        return self.ctx.spin * np.stack([
            np.einsum('wyzqab,pba->wyzpq', self._pair2(gam, Vy[j], Vz, None if Vyz is None else Vyz[j], k, Om), B)
            for j, Om in enumerate(self.vbox)])

    def _screen2(self, M, k):
        """M_YZ(w) = M(w + Omega + O) [P_YZ(w) + P_Y(w + O) M(w + O) P_Z(w) + P_Z(w + Omega) M(w + Omega) P_Y(w)] M(w)
        for M = (1 - P)^-1, at its incoming w, dropped where a frequency leaves the boson grid (as Tangents._screen):
        (j, w, y, z, P, Q)."""
        key = ('screen', id(M), k)
        if key in self._cache:
            return self._cache[key][1]
        P = M.recipe[1]
        PYZ = self._polarizability2(P, k)
        tPy, tPz = self.ty(P), self.tz(P)
        bi, nb = self.g.boson_index, len(self.bosons)
        O = self.vbox[k]
        Pz = tPz.at(k, None) if tPz is not None else None
        out = np.zeros_like(PYZ)
        for j, Om in enumerate(self.vbox):
            Py = tPy.at(j, None) if tPy is not None else None
            for i, w in enumerate(self.bosons):
                s, iO, iW = bi(w + Om + O), bi(w + O), bi(w + Om)
                if not (0 <= s < nb and 0 <= iO < nb and 0 <= iW < nb):
                    continue
                inner = PYZ[j, i].copy()
                if Py is not None and Pz is not None:
                    inner += np.einsum('ypr,rs,zsq->yzpq', Py[iO], M.data[iO], Pz[i], optimize=True)
                    inner += np.einsum('zpr,rs,ysq->yzpq', Pz[iW], M.data[iW], Py[i], optimize=True)
                out[j, i] = M.data[s] @ inner @ M.data[i]
        self._cache[key] = (M, out)
        return out

    def _coupling2(self, W, k):
        """C_YZ^Q(w) of the screened coupling (backend.screened_coupling): sum_P M_YZ,QP(w - Omega - O) B^P for W(4,1),
        sum_P M_YZ,PQ(-w) B^P for W(1,4), zero where its boson leaves the grid: (j, w, y, z, q, N, N)."""
        MYZ = self._screen2(W, k)
        B, N = self.ctx.B, self.ctx.N
        bi, nb = self.g.boson_index, len(self.bosons)
        O = self.vbox[k]
        out = np.zeros(MYZ.shape[:4] + (B.shape[0], N, N), dtype=complex)
        for j, Om in enumerate(self.vbox):
            if self.backend.w_order == '4,1':
                dst = bi(self.bosons + Om + O)
                ok = (dst >= 0) & (dst < nb)
                dM, dst = MYZ[j][ok], dst[ok]
            else:
                dst = bi(-self.bosons)
                dM = np.swapaxes(MYZ[j], -1, -2)
            out[j, dst] = (dM.reshape(-1, dM.shape[-1]) @ B.reshape(B.shape[0], N * N)).reshape(dM.shape[:-1] + (N, N))
        return out

    # ------------------------------------------------------------------------- self-energies
    def _sigma2(self, G, vertex, k, W):
        """The part on the vertex box of the second-order tangent of -G (W - v) Gamma - G v (Gamma - 1) (sigma_gw, W
        given) or of -v G X (sigma_il, W None, X the vertex) for a static vertex: Tangents._sigma_terms differentiated
        along Z, the nine terms of the coupling, the line and the vertex perturbed twice between them, over the w that
        each first-order term sums, and the tangents along Z of the three tails (the perturbed line's beyond the grid,
        the perturbed coupling's beyond its known range, the perturbed vertex's). (j, y, z, nn, N, N)."""
        self._leaf(G)
        if vertex.dyn is not None:
            raise NotImplementedError('the second-order tangent of a self-energy on a vertex with a box part is not '
                                      'written')
        ctx, g = self.ctx, self.g
        B, beta, mb = ctx.B, g.beta, g.m_boson
        w, n = self.bosons, g.vertex_n
        nb = len(w)
        bi = g.boson_index
        gam = self.ty._vertex_static_all(vertex)                                      # (w, q, N, N)
        if W is not None:
            C = np.stack([self.backend.screened_coupling(W, wi) for wi in w])
        else:
            C = np.broadcast_to(B, (nb,) + B.shape)
        bare_with_correction = W is not None
        corr = gam - (B[None] if vertex.bare else 0)
        bare_part = bare_with_correction and (vertex.static is not None or not vertex.bare)
        full = C + (B[None] if bare_with_correction else 0)
        O = self.vbox[k]
        Vy, Vz = self._first_vertex(vertex, k)
        Vyz = self._vertex2(vertex, k)
        if W is not None and self.ty(W) is not None:
            Cz, _ = self._coupling_first(self.tz, W, k, O)
            Cyz = self._coupling2(W, k)
        else:
            Cz = Cyz = None
        nw = n[:, None] + w[None, :]
        g0, gO = self._g(nw), self._g(nw + O)
        e_pos = (bi(mb), bi(-mb))
        out = []
        for j, Om in enumerate(self.vbox):
            Y, Z, dzy = self._yz(k, Om)
            gW, gWO = self._g(nw + Om), self._g(nw + Om + O)
            GY0 = gW[:, :, None, :, None] * Y * g0[:, :, None, None, :]                  # G_Y(nu + w)
            GYO = gWO[:, :, None, :, None] * Y * gO[:, :, None, None, :]                 # G_Y(nu + w + O)
            GZ0 = gO[:, :, None, :, None] * Z * g0[:, :, None, None, :]                  # G_Z(nu + w)
            GZW = gWO[:, :, None, :, None] * Z * gW[:, :, None, None, :]                 # G_Z(nu + w + Omega)
            mid = (np.einsum('zac,iwc,ycb->iwyzab', Z, gW, Y, optimize=True)
                   + np.einsum('yac,iwc,zcb->iwyzab', Y, gO, Z, optimize=True))
            if dzy is not None:
                mid = mid + np.swapaxes(dzy, 0, 1)
            GYZ = gWO[:, :, None, None, :, None] * mid * g0[:, :, None, None, None, :]   # G_YZ(nu + w)
            # the first-order seeded term, differentiated: the line twice, the coupling, the vertex
            acc = np.einsum('wqac,iwyzcd,wqdb->yziab', C, GYZ, gam, optimize=True)
            if bare_part:
                acc += np.einsum('qac,iwyzcd,wqdb->yziab', B, GYZ, corr, optimize=True)
            if Cz is not None:
                acc += np.einsum('wzqac,iwycd,wqdb->yziab', Cz, GY0, gam, optimize=True)
            if Vz is not None:
                acc += np.einsum('wqac,iwycd,wzqdb->yziab', full, GYO, Vz, optimize=True)
            tail = np.zeros_like(acc)
            Yt = self.backend.tail_pair_weights(self.line, n, Om, mb)                    # (n, N, N)
            T2Y = Y[None] * Yt[:, None]                                                  # (n, y, N, N)
            T2Y_O = Y[None] * self.backend.tail_pair_weights(self.line, n + O, Om, mb)[:, None]
            T2YZ = (np.einsum('zac,ycb,iacb->iyzab', Z, Y, self._tail_k(n, (Om + O, Om, 0), mb, mb), optimize=True)
                    + np.einsum('yac,zcb,iacb->iyzab', Y, Z, self._tail_k(n, (Om + O, O, 0), mb, mb), optimize=True))
            if dzy is not None:
                T2YZ = T2YZ + np.swapaxes(dzy, 0, 1)[None] * self._tail_k(n, (Om + O, 0), mb, mb)[:, None, None]
            for e, p in zip((mb, -mb), e_pos):
                part = np.einsum('qac,iyzcd,qdb->yziab', C[p], T2YZ, gam[p], optimize=True)
                if bare_part:
                    part += np.einsum('qac,iyzcd,qdb->yziab', B, T2YZ, corr[p], optimize=True)
                if Cz is not None:
                    part += np.einsum('zqac,iycd,qdb->yziab', Cz[p], T2Y, gam[p], optimize=True)
                if Vz is not None:
                    part += np.einsum('qac,iycd,zqdb->yziab', full[p], T2Y_O, Vz[p], optimize=True)
                tail -= 0.5j * g.omega(e) * part
            # the first-order coupling term, differentiated, and its tail beyond the coupling's known range
            if Cz is not None:
                Cy, known = self._coupling_first(self.ty, W, j, Om)
                acc += np.einsum('wyzqac,iwc,wqcb->yziab', Cyz[j] * known[:, None, None, None, None, None], g0, gam,
                                 optimize=True)
                acc += np.einsum('wyqac,iwzcd,wqdb->yziab', Cy, GZ0, gam, optimize=True)
                if Vz is not None:
                    acc += np.einsum('wyqac,iwc,wzqcb->yziab', Cy, gO, Vz, optimize=True)
                hi, lo = min(mb, mb + Om), max(-mb, -mb + Om)
                T = self.backend.tail_weights(self.line, n, hi, -lo)                     # (n, N, N)
                T_O = self.backend.tail_weights(self.line, n + O, hi, -lo)
                TZ = Z[None] * self._tail_k(n, (O, 0), hi, -lo)[:, None]                 # (n, z, N, N)
                for e in (hi, lo):
                    p = bi(e)
                    part = (np.einsum('yzqac,icd,qdb->yziab', Cyz[j][p], T, gam[p], optimize=True)
                            + np.einsum('yqac,izcd,qdb->yziab', Cy[p], TZ, gam[p], optimize=True))
                    if Vz is not None:
                        part += np.einsum('yqac,icd,zqdb->yziab', Cy[p], T_O, Vz[p], optimize=True)
                    tail -= 0.5j * g.omega(e) * part
            # the first-order vertex term, differentiated, and its tail
            if Vy[j] is not None:
                if Vyz is not None:
                    acc += np.einsum('wqac,iwc,wyzqcb->yziab', full, gWO, Vyz[j], optimize=True)
                if Cz is not None:
                    acc += np.einsum('wzqac,iwc,wyqcb->yziab', Cz, gW, Vy[j], optimize=True)
                acc += np.einsum('wqac,iwzcd,wyqdb->yziab', full, GZW, Vy[j], optimize=True)
                T_W = self.backend.tail_weights(self.line, n + Om, mb)
                T_WO = self.backend.tail_weights(self.line, n + Om + O, mb)
                TZ3 = Z[None] * self.backend.tail_pair_weights(self.line, n + Om, O, mb)[:, None]
                for e, p in zip((mb, -mb), e_pos):
                    part = np.einsum('qac,izcd,yqdb->yziab', full[p], TZ3, Vy[j][p], optimize=True)
                    if Vyz is not None:
                        part += np.einsum('qac,icd,yzqdb->yziab', full[p], T_WO, Vyz[j][p], optimize=True)
                    if Cz is not None:
                        part += np.einsum('zqac,icd,yqdb->yziab', Cz[p], T_W, Vy[j][p], optimize=True)
                    tail -= 0.5j * g.omega(e) * part
            out.append(-acc / beta + tail)
        return np.stack(out)


def _plus(a, b, sign):
    if a is None:
        return None if b is None else sign * b
    if b is None:
        return a
    return a + sign * b
