"""The symbolic backend of the Hedin cycles: the operations of algebra.py on sums of Feynman diagrams on the start
line with the bare interaction, truncated at an order in the interaction (milestone 3, E2).

Every object of a cycle is a `graph.Sum` of diagrams built from the start line G^(0) and the bare interaction v, so the
unchanged loop of `schemes.run_cycles` returns, cycle by cycle, the diagrams of each scheme. Each operation joins the
diagrams of its arguments as its equation in algebra.py joins their indices, with the factors of the counting
convention of the zero-dimensional backend (every factor +1). A closed fermion loop carries the loop weight ell,
which is read off each diagram (`graph.loops`), so a Sum reproduces `zero_d.counts` at every ell
(`graph.Sum.count`).

The two requirements of algebra.py beyond the operations hold by construction:
- along_map differentiates with respect to every line of the start line in a diagram, whatever operation put it
  there (the outputs of earlier kernel and along_map calls and the legs included), since a diagram holds nothing
  but lines of G^(0) and interaction lines.
- kernel(S, G) seeds its argument with a probe line, G + g, and reads off the part of S[G + g] with one probe line,
  as the zero-dimensional backend reads off the eps-linear part. A level functional that calls kernel inside
  meets a line that already holds probe lines, and there kernel takes every probe line out in turn (the derivative
  with respect to eps of S[G + eps g], which keeps the outer derivative's probe lines), so the kernel of the next
  level holds the second derivative of the level below. Diagrams with more probe lines than eps_order are dropped,
  as the zero-dimensional backend truncates eps. A derivative nested deeper than eps_order (more kernel calls
  inside one another than eps_order) is refused, the zero-dimensional backend's bound, since the truncation could
  lose its diagrams without an error: the cycle-based scheme's cycle 3 at eps_order 1 lost 12 of its 122 diagrams at
  v^4 before the review of 2026-12-21. The bound is safe by one level: the start's level functional S_0 (the
  Hartree and exchange terms from (HF), the Hartree term from (H)) is linear in G, so the innermost kernel, its
  derivative, holds no line and needs no probe line of its own, and eps_order = cycles - 1 gives the same sets
  (checked through v^5).

`diagram_sets` gives each scheme's Sigma^(n) - Sigma^(0), and `kernel_sets` the kernels of the level functionals of
`schemes` (K_n = delta S_(n-1)[G] / delta G on the Gamma/W route, with the Hartree term on the I/L route) at the start
line or at the line of the cycle-based scheme's cycle n, the kernel that cycle solves with.
"""
from src.SingleReference.HedinCycles.closed_forms.diagrams.graph import (LINE, NEW, PROBE, Sum, canonical, glue,
                                                                        probes, without_line)
from src.SingleReference.HedinCycles.schemes import gw_level, il_level, run_cycles, start_level, validate

#: a line of the start line from its tail (slot 2) to its head (slot 1)
LINE0 = canonical(2, (0, 1), ((0, 1, LINE),), ())
#: a probe line, in the same place
PROBE0 = canonical(2, (0, 1), ((0, 1, PROBE),), ())
#: the bare interaction v(1,2)
V = canonical(2, (0, 1), (), ((0, 1),))
#: the bare vertex delta(1,2) delta(1,3): one point holding the three slots
BARE_VERTEX = canonical(1, (0, 0, 0), (), ())


class SymbolicBackend:
    """The operations of `algebra.Backend` on sums of diagrams (module docstring), kept through the order `order` in
    the interaction and with at most eps_order probe lines (at least the number of cycles of a cycle-based scheme,
    1 for the others, as in the zero-dimensional backend). kernel refuses a derivative nested deeper than
    eps_order."""

    def __init__(self, order, eps_order=1):
        if isinstance(order, bool) or not isinstance(order, int) or order < 1:
            raise ValueError(f'order must be a positive integer, got {order!r}')
        if isinstance(eps_order, bool) or not isinstance(eps_order, int) or eps_order < 1:
            raise ValueError(f'eps_order must be a positive integer, got {eps_order!r}')
        self.order, self.eps_order = order, eps_order
        self.nested = 0  # the kernel calls running at the moment, one inside the other
        self.line0 = Sum.of(LINE0)
        self.v = Sum.of(V)
        self.probe = Sum.of(PROBE0)
        self.bare = Sum.of(BARE_VERTEX)

    def _glue(self, factors, joins=(), vlines=(), slots=(), new=0):
        return glue(factors, joins, vlines, slots, new, self.order, self.eps_order)

    def _series(self, first, step):
        """first + step(first) + step(step(first)) + ..., until a term vanishes in the truncation."""
        total, term = first, first
        while True:
            term = step(term)
            if not term:
                return total
            total = total + term

    def zero_self_energy(self):
        return Sum(2)

    def sigma_h(self, G):
        """Sigma_H[G](1,2) = delta(1,2) v(1,3) G(3,3+): the line closed on one point, an interaction line to a new
        point, which holds both slots."""
        return self._glue([G], joins=[[(0, 0), (0, 1)]], vlines=[((NEW, 0), (0, 0))], slots=[(NEW, 0), (NEW, 0)],
                          new=1)

    def sigma_x(self, G):
        """Sigma_x[G](1,2) = G(1,2) v(1+,2)."""
        return self._glue([G], vlines=[((0, 0), (0, 1))], slots=[(0, 0), (0, 1)])

    def dyson(self, d_sigma):
        """G = G^(0) + G^(0) d_sigma G."""
        return self._series(self.line0, lambda G: self._glue([self.line0, d_sigma, G], joins=[[(0, 1), (1, 0)],
                                                                                            [(1, 1), (2, 0)]],
                                                             slots=[(0, 0), (2, 1)]))

    def vertex_legs(self, G, vertex):
        """(G Gamma G)(1,2;3) = G(1,4) Gamma(4,5;3) G(5,2)."""
        return self._glue([G, vertex, G], joins=[[(0, 1), (1, 0)], [(1, 1), (2, 0)]], slots=[(0, 0), (2, 1), (1, 2)])

    def polarizability(self, G, vertex):
        """P(1,2) = G(1,3) G(4,1+) Gamma(3,4;2): a closed loop through 1."""
        return self._glue([G, G, vertex], joins=[[(0, 1), (2, 0)], [(2, 1), (1, 0)], [(0, 0), (1, 1)]],
                          slots=[(0, 0), (2, 2)])

    def screen(self, P):
        """W = v + v P W."""
        return self._series(self.v, lambda W: self._glue([self.v, P, W], joins=[[(0, 1), (1, 0)], [(1, 1), (2, 0)]],
                                                         slots=[(0, 0), (2, 1)]))

    def sigma_gw(self, G, W, vertex):
        """G(1,3) W(4,1+) Gamma(3,2;4): W meets the density end of the vertex first (algebra.py)."""
        return self._glue([G, W, vertex], joins=[[(0, 1), (2, 0)], [(1, 0), (2, 2)], [(1, 1), (0, 0)]],
                          slots=[(0, 0), (2, 1)])

    def solve_vertex(self, G, K):
        """Gamma(1,2;3) = delta(1,2) delta(1,3) + K(1,2;4,5) G(4,6) G(7,5) Gamma(6,7;3)."""
        return self._series(self.bare, lambda vertex: self._glue(
            [K, G, G, vertex], joins=[[(0, 2), (1, 0)], [(1, 1), (3, 0)], [(3, 1), (2, 0)], [(2, 1), (0, 3)]],
            slots=[(0, 0), (0, 1), (3, 2)]))

    def solve_l(self, G, K):
        """L(1,2;3) = G(1,3) G(3,2) + G(1,4) G(5,2) K(4,5;6,7) L(6,7;3)."""
        first = self._glue([G, G], joins=[[(0, 1), (1, 0)]], slots=[(0, 0), (1, 1), (0, 1)])
        return self._series(first, lambda L: self._glue(
            [G, G, K, L], joins=[[(0, 1), (2, 0)], [(2, 1), (1, 0)], [(2, 2), (3, 0)], [(2, 3), (3, 1)]],
            slots=[(0, 0), (1, 1), (3, 2)]))

    def apply_kernel(self, K, L):
        """(K L)(1,2;3) = K(1,2;4,5) L(4,5;3)."""
        return self._glue([K, L], joins=[[(0, 2), (1, 0)], [(0, 3), (1, 1)]], slots=[(0, 0), (0, 1), (1, 2)])

    def sigma_il(self, G, X):
        """v(1,3) G(1,4) X(4,2;3)."""
        return self._glue([G, X], joins=[[(0, 1), (1, 0)]], vlines=[((0, 0), (1, 2))], slots=[(0, 0), (1, 1)])

    def sg_vertex(self, lam, lam_h):
        """delta(1,2) delta(1,3) + lam(1,2;4) [1 + lambda_H]^-1(4,3), with lam_h(1,2;3) = delta(1,2) lambda_H(1;3) and
        the inverse as its series 1 - lambda_H + lambda_H lambda_H - ...."""
        for d in lam_h.terms:
            if d[1][0] != d[1][1]:
                raise ValueError('lam_h must be local in its pair end, lam_h(1,2;3) = delta(1,2) lambda_H(1;3)')
        tail = self._series(lam, lambda term: -self._glue([term, lam_h], joins=[[(0, 2), (1, 0)]],
                                                          slots=[(0, 0), (0, 1), (1, 2)]))
        return self.bare + tail

    def along_map(self, X, legs):
        """[delta X(1,2) / delta G^(0)(4,5)] legs(4,5;3): every line of G^(0) in every diagram of X taken out in turn
        and replaced by legs."""
        if X.nslots != 2:
            raise ValueError(f'along_map differentiates a two-point quantity, got {X!r}')
        if any(probes(d) for d in X.terms):
            raise ValueError('the derivative along the map acts on cycle quantities, which hold no probe line')
        derivative = Sum(4)
        for d, c in X.terms.items():
            for j in range(len(d[2])):
                derivative = derivative + Sum.of(without_line(d, j), c)
        return self._glue([derivative, legs], joins=[[(0, 2), (1, 0)], [(0, 3), (1, 1)]],
                          slots=[(0, 0), (0, 1), (1, 2)])

    def kernel(self, S, G):
        """delta S[G](1,2) / delta G(3,4) at G: at a line without probe lines, the part of S[G + g] with one probe
        line g, taken out. At a line that holds probe lines (a nested derivative), every probe line of S[G] taken out
        in turn (module docstring). Refused: a derivative nested deeper than eps_order, whose diagrams the truncation
        would lose."""
        if G.nslots != 2:
            raise ValueError(f'kernel takes a line, got {G!r}')
        if self.nested >= self.eps_order:
            raise ValueError(f'a derivative nested {self.nested + 1} deep needs eps_order >= {self.nested + 1}, got '
                             f'{self.eps_order}: the probe lines are exhausted, raise eps_order (at least the number '
                             f'of cycles of a cycle-based scheme, as diagram_sets chooses it)')
        self.nested += 1
        try:
            outer = not any(probes(d) for d in G.terms)
            R = S(G + self.probe) if outer else S(G)
            K = Sum(4)
            for d, c in R.terms.items():
                marked = [j for j, line in enumerate(d[2]) if line[2] == PROBE]
                if outer and len(marked) != 1:
                    continue
                for j in marked:
                    K = K + Sum.of(without_line(d, j), c)
            return K
        finally:
            self.nested -= 1


def diagram_sets(scheme, start, cycles, order, lag=True):
    """Sigma^(n) - Sigma^(0), n = 1 .. cycles, of one scheme from one start as Sums of diagrams through the order
    `order` in the interaction: the loop of `schemes.run_cycles` on the symbolic backend, with eps_order the number
    of cycles for the cycle-based schemes and 1 for the others (as `zero_d.counts` chooses it)."""
    validate(scheme, start, cycles, lag)
    eps_order = cycles if scheme in ('cb_gw', 'cb_il') else 1
    alg = SymbolicBackend(order, eps_order)
    hist = run_cycles(alg, scheme, start, cycles, lag)
    return [s - hist.sigmas[0] for s in hist.sigmas[1:]]


#: the routes of the level functionals (schemes.ROUTE) and the lines their kernels are taken at
ROUTES = ('gw', 'il')
KERNEL_LINES = ('start', 'cycle')


def _check_kernels(route, start, depth, line):
    if route not in ROUTES:
        raise ValueError(f'unknown route {route!r}: choose one of {ROUTES}')
    validate('cb_' + route, start, depth)
    if line not in KERNEL_LINES:
        raise ValueError(f'unknown line {line!r}: choose one of {KERNEL_LINES}')


def kernels_of(alg, route, start, depth, line='start'):
    """The kernels of the level functionals S_0 .. S_(depth - 1) of one route on the backend alg, as the loop of
    `schemes` builds them (`kernel_sets`): [K_1, ..., K_depth]. alg needs an eps_order of at least depth (the
    symbolic and the zero-dimensional backend refuse less)."""
    _check_kernels(route, start, depth, line)
    level = gw_level if route == 'gw' else il_level
    levels = [start_level(alg, start)]
    while len(levels) < depth:
        levels.append(level(alg, levels[-1]))
    lines = [alg.line0] * depth
    if line == 'cycle' and depth > 1:
        lines = run_cycles(alg, 'cb_' + route, start, depth - 1).lines
    if route == 'gw':
        return [alg.kernel(S, G) for S, G in zip(levels, lines)]
    return [alg.kernel(lambda g, S=S: alg.sigma_h(g) + S(g), G) for S, G in zip(levels, lines)]


def kernel_sets(route, start, depth, order, line='start'):
    """The kernels of the level functionals of `schemes` (gw_level, il_level) from one start, n = 1 .. depth, as
    Sums of four-slot diagrams through the order `order` in the interaction (the self-energy's slots, then the head
    and the tail of the line taken out):
    - route 'gw': K_n = delta S_(n-1)[G] / delta G, the kernel of the vertex Gamma_n (Hedin's kernel, without the
      Hartree term),
    - route 'il': Xi_n = delta (Sigma_H + S_(n-1))[G] / delta G, the kernel of L_n,
    with S_0 the start's exchange-correlation formula (zero from 'H', Sigma_x from 'HF') and S_n the level functional
    built on S_(n-1). At the start line G^(0) (line='start') K_1 is every scheme's kernel of cycle 1 and K_2 the
    kernel that tests/test_hedin_cycles_bse2.py projects (BSE(2)'s at second order). At the line G^(n-1) of the
    cycle-based scheme of the route (line='cycle') K_n is the kernel its cycle n solves with. eps_order = depth, the
    number of nested derivatives in K_depth."""
    _check_kernels(route, start, depth, line)
    return kernels_of(SymbolicBackend(order, depth), route, start, depth, line)
