"""The value of a self-energy diagram on the start line at the inverse temperature beta, by divided differences of the
exponential (milestone 3, step 5, the evaluator of E2).

A diagram of the catalogue (`graph`, `catalogue`) is a Feynman diagram of Sigma - Sigma^(0) on the start line G^(0)
with the bare interaction v. Its value here is the matrix Sigma_pq(z) in the start's orbitals p, q at complex
frequencies z, absolute energies as the backend's points z = i nu_n + mu, for the start (`closed_forms.start.Start`)
with levels eps_p, chemical potential mu, x_p = eps_p - mu, the loop factor s (2 in spatial orbitals) and the
integrals (pq|rs).

Conventions (Matsubara, with Hedin's G(1,2) from 2 to 1). The start line is G^(0)_p(tau) = -<T c_p(tau) c_p^+> =
-exp(-x_p tau) [(1 - f_p) theta(tau) - f_p theta(-tau)] for -beta < tau < beta, with f_p = f(x_p) and f(x) =
1 / (exp(beta x) + 1) the Fermi function. A line whose two ends sit on one interaction line (a Fock-like line, or a loop
of one line at one point) is taken at tau = 0^-, G^(0)_p(0^-) = f_p, the order of the normal-ordered interaction. A
diagram with n interaction lines and F closed loops (graph.loops) carries the factor (-1)^n (-s)^F, the counting
convention's ell at ell = -s with v -> -v (`zero_d`): -1 per interaction line from the expansion of exp(-int H_1),
-1 per closed loop from the order of the operators and s per closed loop from the spin sum. Sigma is the self-energy
of the Dyson equation G = G^(0) + G^(0) (Sigma - Sigma^(0)) G, Sigma(i nu) = int_0^beta d tau exp(i nu tau) Sigma(tau).
A line carries one orbital (the start line is diagonal in its orbitals), and a point x of the diagram joins the orbital
of the line that arrives at x to the orbital of the line that leaves it, so an interaction line between the points x
and y gives (a_x d_x | a_y d_y), with a and d the orbitals of the arriving and the departing line. Slot 1 has no
departing line and slot 2 no arriving one, and there the external orbitals stand in: d = p at slot 1, a = q at slot 2.

The method. The interaction is instantaneous, so a diagram with n interaction lines has n times, one per interaction
line (a vertex). The vertex V2 of slot 2 sits at tau = 0 and the n - 1 others in (0, beta), ordered in one of (n - 1)!
ways. In an ordering every line runs forward (its head's vertex later than its tail's), backward, or at equal time,
with the weight -(1 - f_p), +f_p or +f_p, and between consecutive times (the gaps k = 0 .. n - 2) the product of the
lines' exponentials is exp(-E_k g_k), g_k the gap's length and E_k = sum_forward x_p - sum_backward x_p over the lines
that cross it, the cut energy. The last gap, from the last time to beta, is crossed by no line (E = 0). The integral
over the gaps, which add up to beta, is the divided difference of e(x) = exp(-beta x) (the Hermite-Genocchi formula),

    int_{g >= 0, sum g = beta} exp(-sum_k E_k g_k) = (-1)^(n - 1) e[E_0, ..., E_(n-2), 0],

and e is entire, so coincident cut energies (degenerate levels, or one level met on two lines) are its derivatives,
never a 0 / 0. Where V1 (the vertex of slot 1) is V2, Sigma is static and this is its value. Otherwise V1 sits at the
j-th time (j >= 1), and the gaps before it, of total length t, carry the Fourier factor exp(i nu t). With the points
P = {E_0, ..., E_(j-1)} of those gaps and Q = {E_j, ..., E_(n-2), 0} of the rest, the integral over t factorizes into
the divided differences over P (in x) and over Q (in y) of one kernel,

    (-1)^n DD_x[P] DD_y[Q] K(x, y),   K(x, y) = -(e(x) + e(y)) / (i nu - x + y),

where exp(i nu beta) = -1 has been used, so that i nu -> z - mu continues it to every complex z. K is regular at
coincident points, and its two divided differences are taken by the Leibniz rule for products, (g h)[y_0..y_m] =
sum_k g[y_0..y_k] h[y_k..y_m], with (1 / (y - u))[y_s..y_k] = (-1)^(k - s) prod_i 1 / (y_i - u): every factor is
1 / (z - mu - x + y) with x in P and y in Q, which vanishes only on the real axis at a pole of Sigma.

Why not the frequency sums, the route of the design: summed one Matsubara frequency at a time, a diagram at finite
beta leaves Bose functions of differences of levels with removable singularities, (f_c - f_d) n_B(x_d - x_c) at c = d
in every bubble, a 0 times infinity that each orbital assignment would need resolved apart. The time integrals hold
the same sums as divided differences of an entire function. The frequency sums are free of these at T = 0, where the
residues of the poles of one side are taken alone (the second code path, `orderings`).

Numerics. The weights are written as -(1 - f_p) = -exp(-beta a_p) f(-|x_p|) for a forward line (a_p = max(0, -x_p))
and f_p = exp(-beta a_p) f(-|x_p|) for a backward one (a_p = max(0, x_p)), and the factor exp(-beta A), A the sum of
the a_p over the lines that cross a gap, enters the integral as the shift E_k -> E_k + A of every point. Every shifted
point is then >= 0, so e never overflows at large beta, where a level of the wrong side on a line makes E_k negative
and its weight small. The divided differences of e are taken over sorted points, by the recurrence where the points
lie at least CLOSED_FORMS_EXP_CLUSTER / beta apart and by the cluster's Taylor series below (`exp_dd_prefixes`).
Every orbital runs over every line (the cost grows as N^L, L the lines of the diagram, N the orbitals), the price of
a finite beta. `orderings` keeps T = 0 on its occupied and empty blocks alone.
"""
import itertools
import math
from collections.abc import Mapping

import numpy as np
from scipy.special import expit

from src.Base.numerics.constants import CLOSED_FORMS_EXP_CLUSTER, CLOSED_FORMS_EXP_TAYLOR
from src.SingleReference.HedinCycles.closed_forms.diagrams.graph import LINE, loops

#: einsum letters of the lines of a diagram (p, q are the external orbitals, w the frequencies)
LETTERS = 'ABCDEFGHIJKLMNOPQRSTUVXYZ'


class Structure:
    """What the value of a self-energy diagram needs of its graph: the vertices (its interaction lines, numbered as in
    the canonical form), the lines as (head's vertex, tail's vertex) in the canonical order, the vertices v1 and v2
    of slots 1 and 2, the closed loops, and the numerator, one string of four einsum letters per interaction line,
    (a_x d_x | a_y d_y) (module docstring). Refused: a diagram without two slots, with a probe line, or whose slots
    or points do not have the lines of a self-energy (slot 1 an arriving line alone, slot 2 a departing one alone,
    both none where they are one point, every other point both)."""

    def __init__(self, d):
        n, slots, lines, vs = d
        if len(slots) != 2:
            raise ValueError(f'a self-energy diagram has two slots, got {len(slots)}')
        if any(kind != LINE for _, _, kind in lines):
            raise ValueError('a diagram with a probe line (a kernel diagram) has no self-energy value')
        if len(lines) > len(LETTERS):
            raise ValueError(f'a diagram of {len(lines)} lines has more lines than einsum letters')
        s1, s2 = slots
        vertex = [None] * n
        for k, (a, b) in enumerate(vs):
            vertex[a] = vertex[b] = k
        if None in vertex:
            raise ValueError('a point of the diagram holds no interaction line')
        arriving = {h: i for i, (h, _, _) in enumerate(lines)}
        departing = {t: i for i, (_, t, _) in enumerate(lines)}
        for x in range(n):
            want = (x != s2 and not x == s1 == s2, x != s1 and not x == s1 == s2)
            if (x in arriving, x in departing) != want:
                raise ValueError(f'point {x} does not have the lines of a self-energy diagram')
        self.order, self.loops = len(vs), loops(d)
        self.lines = [(vertex[h], vertex[t]) for h, t, _ in lines]
        self.v1, self.v2 = vertex[s1], vertex[s2]

        def ends(x):
            return ((LETTERS[arriving[x]] if x in arriving else 'q')
                    + (LETTERS[departing[x]] if x in departing else 'p'))
        self.numerator = [ends(a) + ends(b) for a, b in vs]

    def prefactor(self, spin):
        """(-1)^n (-s)^F, n interaction lines, F closed loops and s the loop factor."""
        return (-1) ** self.order * (-spin) ** self.loops

    def contract(self, T, blocks):
        """Sigma_pq(z) = sum over the lines' orbitals of T times the numerator: T has the axes (z, lines...), and
        blocks holds, per interaction line, the integrals over the index ranges of its four letters."""
        spec = 'w' + LETTERS[:len(self.lines)] + ',' + ','.join(self.numerator) + '->wpq'
        return np.einsum(spec, T, *blocks, optimize=True)


def terms_of(diagrams):
    """(diagram, coefficient) pairs of a graph.Sum, a mapping from diagrams to coefficients, or an iterable of
    diagrams (coefficient 1 each)."""
    if hasattr(diagrams, 'terms'):
        return list(diagrams.terms.items())
    if isinstance(diagrams, Mapping):
        return list(diagrams.items())
    return [(d, 1) for d in diagrams]


def frequencies(z):
    """z as a one-dimensional complex array (a scalar becomes one frequency)."""
    z = np.atleast_1d(np.asarray(z, dtype=complex))
    if z.ndim != 1:
        raise ValueError(f'the frequencies must be a scalar or a one-dimensional array, got shape {z.shape}')
    return z


def _exp_cluster(cols, beta):
    """e[x_0, ..., x_k] of e(x) = exp(-beta x) for points cols (arrays of one shape) that form one cluster: the Taylor
    series about their mean m through j = CLOSED_FORMS_EXP_TAYLOR, with h_j(u) the complete homogeneous symmetric
    polynomial of degree j of u_i = beta (x_i - m), built point by point (h_j += u_i h_(j-1))."""
    k = len(cols) - 1
    m = sum(cols) / (k + 1)
    h = [np.ones_like(m)] + [np.zeros_like(m) for _ in range(CLOSED_FORMS_EXP_TAYLOR)]
    for c in cols:
        u = beta * (c - m)
        for j in range(1, CLOSED_FORMS_EXP_TAYLOR + 1):
            h[j] = h[j] + u * h[j - 1]
    total = sum((-1) ** (k + j) * h[j] / math.factorial(k + j) for j in range(CLOSED_FORMS_EXP_TAYLOR + 1))
    return beta ** k * np.exp(-beta * m) * total


def exp_dd_prefixes(X, beta):
    """[e[X_0], e[X_0, X_1], ..., e[X_0, ..., X_(m-1)]] of e(x) = exp(-beta x), for real points X sorted along the
    last axis (the other axes broadcast): the table of divided differences e[X_s..X_t] by the recurrence where
    beta (X_t - X_s) >= CLOSED_FORMS_EXP_CLUSTER and by the cluster's Taylor series (on those elements alone) where the
    span is smaller. Points below about -700 / beta overflow e."""
    X = np.asarray(X, dtype=float)
    m = X.shape[-1]
    cols = [X[..., i] for i in range(m)]
    table = {(i, i): np.exp(-beta * cols[i]) for i in range(m)}
    for gap in range(1, m):
        for s in range(m - gap):
            t = s + gap
            span = cols[t] - cols[s]
            near = beta * span < CLOSED_FORMS_EXP_CLUSTER
            with np.errstate(divide='ignore', invalid='ignore'):
                value = (table[s + 1, t] - table[s, t - 1]) / span
            if np.any(near):
                value = np.where(near, 0.0, value)
                value[near] = _exp_cluster([c[near] for c in cols[s:t + 1]], beta)
            table[s, t] = value
    return [table[0, t] for t in range(m)]


def exp_dd(points, beta):
    """e[x_0, ..., x_k] of e(x) = exp(-beta x) over real points (arrays that broadcast), in any order."""
    X = np.sort(np.stack(np.broadcast_arrays(*[np.asarray(p, dtype=float) for p in points]), -1), -1)
    return exp_dd_prefixes(X, beta)[-1]


def _bivariate(X, Y, beta, zeta, n):
    """(-1)^n DD_x[X] DD_y[Y] K(x, y) with K = -(e(x) + e(y)) / (zeta - x + y), X and Y sorted along their last axes
    (a and b points), zeta the frequencies z - mu on a leading axis: (-1)^(n + 1) (S_A + S_B) with
    S_A = sum_i e[X_0..X_i] (prod_(l >= i) 1 / (y - X_l + zeta))[Y] and
    S_B = sum_i e[Y_0..Y_i] (prod_l 1 / (y - X_l + zeta))[Y_i..Y_(b-1)], the products' divided differences by the
    Leibniz rule (module docstring)."""
    a, b = X.shape[-1], Y.shape[-1]
    eX, eY = exp_dd_prefixes(X, beta), exp_dd_prefixes(Y, beta)
    lead = zeta.reshape((-1,) + (1,) * (X.ndim - 1))
    R = [[1.0 / (Y[..., i] - X[..., l] + lead) for l in range(a)] for i in range(b)]
    # P[t][s] = (prod_(l >= t) 1 / (y - X_l + zeta))[Y_s..Y_(b-1)], from t = a (the constant 1, whose divided
    # differences vanish beyond one point) down to t = 0, by (g h)[Y_s..] = sum_k g[Y_s..Y_k] h[Y_k..] with
    # g = 1 / (y - X_t + zeta) and g[Y_s..Y_k] = (-1)^(k - s) prod_(i = s..k) R[i][t]
    P = [None] * a + [[0.0] * (b - 1) + [1.0]]
    for t in range(a - 1, -1, -1):
        row = []
        for s in range(b):
            total, prod = 0.0, None
            for k in range(s, b):
                prod = R[k][t] if prod is None else -prod * R[k][t]
                if t + 1 < a or k == b - 1:
                    total = total + prod * P[t + 1][k]
            row.append(total)
        P[t] = row
    S = sum(eX[i] * P[i][0] for i in range(a)) + sum(eY[i] * P[0][i] for i in range(b))
    return (-1) ** (n + 1) * S


def _circle_ordering(S, order, x, beta, zeta):
    """The time factor of one ordering, order[0] = S.v2 at tau = 0 and the rest at increasing times in (0, beta), over
    every orbital of every line: an array (frequencies,) + (N,) * L (module docstring)."""
    n, L = S.order, len(S.lines)
    pos = {v: i for i, v in enumerate(order)}
    shape = (len(x),) * L
    level = [x.reshape([-1 if i == l else 1 for i in range(L)]) for l in range(L)]
    sign, weight, shift = 1, np.ones([1] * L), np.zeros([1] * L)
    cut = [np.zeros([1] * L) for _ in range(n - 1)]
    for l, (head, tail) in enumerate(S.lines):
        if head == tail:
            weight = weight * expit(-beta * level[l])
            continue
        forward = pos[head] > pos[tail]
        sign = -sign if forward else sign
        weight = weight * expit(beta * np.abs(level[l]))
        shift = shift + np.maximum(0.0, -level[l] if forward else level[l])
        lo, hi = sorted((pos[head], pos[tail]))
        for k in range(lo, hi):
            cut[k] = cut[k] + (level[l] if forward else -level[l])
    points = [np.broadcast_to(c + shift, shape) for c in cut] + [np.broadcast_to(shift, shape)]
    j = pos[S.v1]
    if j == 0:
        value = (-1) ** (n - 1) * exp_dd(points, beta)
        return np.broadcast_to(sign * weight * value, (len(zeta),) + shape)
    X = np.sort(np.stack(points[:j], -1), -1)
    Y = np.sort(np.stack(points[j:], -1), -1)
    return sign * weight * _bivariate(X, Y, beta, zeta, n)


def refuse_static(start):
    """ValueError for a start of the kind 'static' (`closed_forms.start.Start`), whose self-energy holds another
    interaction and a potential: a diagram set of (H) or (HF) lacks the diagrams that these leave."""
    if getattr(start, 'kind', None) == 'static':
        raise ValueError("the diagram sets are those from an (H) or an (HF) start, got 'static'")


def sigma(d, start, z, beta, eri=None):
    """Sigma_pq(z) of one self-energy diagram d on the start line at the inverse temperature beta: an array
    (len(z), N, N) at the complex frequencies z (absolute energies). eri holds the integrals (pq|rs) of v in the
    start's orbitals, by default the start's full ones (Start.eri(hf=True)), the bare interaction of the diagrams."""
    if not beta > 0:
        raise ValueError(f'beta must be positive, got {beta!r}')
    refuse_static(start)
    S = Structure(d)
    z = frequencies(z)
    zeta = z - start.mu
    x = np.asarray(start.x, dtype=float)
    eri = start.eri(hf=True) if eri is None else np.asarray(eri)
    others = [v for v in range(S.order) if v != S.v2]
    T = 0
    for rest in itertools.permutations(others):
        T = T + _circle_ordering(S, (S.v2,) + rest, x, beta, zeta)
    return S.prefactor(start.spin) * S.contract(np.asarray(T, dtype=complex), [eri] * S.order)


def sigma_sum(diagrams, start, z, beta, eri=None):
    """sum_d c_d Sigma_d(z) over a graph.Sum, a mapping from diagrams to coefficients, or an iterable of diagrams."""
    z = frequencies(z)
    total = np.zeros((len(z), start.N, start.N), dtype=complex)
    for d, c in terms_of(diagrams):
        total += c * sigma(d, start, z, beta, eri)
    return total
