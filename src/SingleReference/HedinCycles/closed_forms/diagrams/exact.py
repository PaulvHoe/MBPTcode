"""The exact self-energy's and the exact kernels' diagrams on the start line, by enumeration: the independent sets the
schemes' diagrams are compared with (milestone 3, E2).

At order k in the interaction a self-energy diagram has 2k points, the ends of k interaction lines. Every point has
one departing line but slot 1 and one arriving line but slot 2 (slot 1 = slot 2 for a local diagram), so with a
virtual line from slot 1 to slot 2 the lines form a permutation of the points. `sigma_diagrams` puts slot 1 on point 0
of the interaction line (0, 1) and slot 2 on point 0, 1 or 2 (every other place follows by renumbering the other
interaction lines and their ends), runs over the lines' heads, and keeps, in canonical form (`graph.canonical`), the
diagrams that are
- free of the start's own self-energy as an insertion: from (HF), no bare Hartree insertion (a point whose line closes
  on itself, a tadpole on the end of an interaction line) and no bare Fock insertion (an interaction line between the
  two ends of one line), and from (H) no bare Hartree insertion. The start line holds those insertions already, so
  the exact Sigma - Sigma^(0) on it holds every other diagram once. These lines are skipped as the heads are chosen.
- connected, through lines and interaction lines,
- one-particle irreducible: taking out any one line leaves them connected (the virtual line is no connection), that
  is, no line is a bridge of the graph.
At k = 5 this visits 3 x 9! = 1088640 choices of the heads before the skips.

The exact kernels (`kernel_diagrams`) follow from the exact self-energy. The kernel delta Sigma[G] / delta G at the
exact line takes out one whole dressed line of a skeleton (a self-energy diagram without a self-energy insertion of
any order), so on the start line it is every diagram of the exact Sigma - Sigma^(0) with one line taken out, a line
neither of whose ends lies in a self-energy insertion (`insertion_points`: a line with an end in one lies inside it or
on the chain of a dressed line). At the start line itself the lines are not dressed, and the kernel is every skeleton
with any one line taken out. At first order both are K_x(1,2;3,4) = delta(1,3) delta(2,4) v(1,2), the kernel of the
Fock self-energy, and with the Hartree term v(1,3) delta(1,2) delta(3,4) besides, the kernel of the Hartree
self-energy. The Hartree and Fock diagrams with dressed lines add nothing, since their one line is dressed.
"""
import itertools

from src.SingleReference.HedinCycles.closed_forms.diagrams.graph import LINE, Sum, canonical, roles, without_line

#: the start lines (schemes.STARTS)
STARTS = ('HF', 'H')
#: where an exact kernel is taken: at the exact line, or at the start line
KERNEL_LINES = ('exact', 'start')


def _check(order, start):
    if isinstance(order, bool) or not isinstance(order, int) or order < 1:
        raise ValueError(f'order must be a positive integer, got {order!r}')
    if start not in STARTS:
        raise ValueError(f"unknown start {start!r}: choose 'HF' or 'H'")


def start_insertion(d, start):
    """Whether the diagram d holds the start's self-energy on one of its lines: a bare Hartree insertion (both
    starts) or a bare Fock insertion (from (HF)). Meant for diagrams of order 2 and above, where every such part is an
    insertion."""
    _, _, lines, vs = d
    partner = {}
    for a, b in vs:
        partner[a], partner[b] = b, a
    for h, t, kind in lines:
        if kind != LINE:
            continue
        if h == t and h in partner:
            return True
        if start == 'HF' and h != t and partner.get(h) == t:
            return True
    return False


def _irreducible(n, lines, vs):
    """Whether the graph of n points with the lines (head, tail) and the interaction lines vs is connected and no line
    is a bridge (a depth-first search with low points over the edges, the interaction lines last)."""
    adjacency = [[] for _ in range(n)]
    for e, (a, b) in enumerate(list(lines) + list(vs)):
        adjacency[a].append((b, e))
        adjacency[b].append((a, e))
    removable = len(lines)
    found, low = [-1] * n, [0] * n
    found[0] = low[0] = 0
    time = 1
    stack = [(0, -1, iter(adjacency[0]))]
    while stack:
        p, via, edges = stack[-1]
        for q, e in edges:
            if e == via:
                continue
            if found[q] < 0:
                found[q] = low[q] = time
                time += 1
                stack.append((q, e, iter(adjacency[q])))
                break
            low[p] = min(low[p], found[q])
        else:
            stack.pop()
            if stack:
                parent = stack[-1][0]
                low[parent] = min(low[parent], low[p])
                if low[p] > found[parent] and via < removable:
                    return False
    return time == n


def sigma_diagrams(order, start='HF'):
    """The exact Sigma - Sigma^(0) at order `order` in the interaction on the start line of `start` ('HF' or 'H'), as
    a Sum of its diagrams, each with coefficient 1 (module docstring)."""
    _check(order, start)
    n = 2 * order
    vs = tuple((2 * i, 2 * i + 1) for i in range(order))
    partner = [p ^ 1 for p in range(n)]
    fock = start == 'HF'
    found = set()
    head = [None] * n                       # head[t]: the head of the line departing from t, t = 1 .. n - 1

    for s2 in range(min(n, 3)):
        free = [p != s2 for p in range(n)]  # the points still without an arriving line

        def choose(t):
            if t == n:
                lines = [(head[q], q) for q in range(1, n)]
                if _irreducible(n, lines, vs):
                    found.add(canonical(n, (0, s2), [(h, q, LINE) for h, q in lines], vs))
                return
            for h in range(n):
                if free[h] and h != t and not (fock and h == partner[t]):
                    free[h] = False
                    head[t] = h
                    choose(t + 1)
                    free[h] = True

        choose(1)
    return Sum(2, {d: 1 for d in found})


def _reached(n, slots, lines, vs, skip=()):
    adjacency = [[] for _ in range(n)]
    for j, (h, t, _) in enumerate(lines):
        if j not in skip:
            adjacency[h].append(t)
            adjacency[t].append(h)
    for x, y in vs:
        adjacency[x].append(y)
        adjacency[y].append(x)
    seen, stack = set(slots), list(slots)
    while stack:
        p = stack.pop()
        for q in adjacency[p]:
            if q not in seen:
                seen.add(q)
                stack.append(q)
    return seen


def insertion_points(d):
    """The points of the self-energy diagram d that lie in a self-energy insertion of any order: those that no slot
    reaches (through lines and interaction lines) once some two of its lines are taken out. By fermion number such a
    part is joined to the rest by one arriving and one departing line, a self-energy part."""
    n, slots, lines, vs = d
    inside = set()
    for pair in itertools.combinations(range(len(lines)), 2):
        inside |= set(range(n)) - _reached(n, slots, lines, vs, pair)
    return inside


def sigma_insertion(d):
    """Whether the diagram d holds a self-energy insertion of any order (`insertion_points`). A diagram without one is
    a skeleton."""
    return bool(insertion_points(d))


def complete_sigma(d):
    """Whether every point of the self-energy diagram d holds what it must: an inner point an arriving line, a
    departing line and an interaction end, slot 1 an interaction end and no departing line, slot 2 an interaction
    end and no arriving line, and slot 1 an arriving line and slot 2 a departing one unless they are one point."""
    have = roles(d)
    s1, s2 = d[1]
    for p, (arrive, depart, end) in enumerate(have):
        if p in (s1, s2):
            continue
        if not (arrive and depart and end):
            return False
    if not (have[s1][2] and have[s2][2]) or have[s1][1] or have[s2][0]:
        return False
    return s1 == s2 or (have[s1][0] and have[s2][1])


#: K_x(1,2;3,4) = delta(1,3) delta(2,4) v(1,2), the kernel of the Fock self-energy
EXCHANGE_KERNEL = canonical(2, (0, 1, 0, 1), (), ((0, 1),))
#: v(1,3) delta(1,2) delta(3,4), the kernel of the Hartree self-energy
HARTREE_KERNEL = canonical(2, (0, 0, 1, 1), (), ((0, 1),))


def kernel_diagrams(order, start='HF', hartree=False, line='exact', sigma=None):
    """The exact kernel at order `order` in the interaction on the start line of `start`: delta Sigma_xc[G] / delta G
    (hartree=False, the kernel of the vertex on the Gamma/W route) or delta (Sigma_H + Sigma_xc)[G] / delta G
    (hartree=True, the kernel of L on the I/L route), at the exact line (line='exact') or at the start line
    (line='start'), as a Sum of four-slot diagrams: the self-energy's slots, then the head and the tail of the line
    taken out (`graph.without_line`), each with the number of ways it arises. sigma, if given, is
    sigma_diagrams(order, start), to save its enumeration (module docstring)."""
    _check(order, start)
    if line not in KERNEL_LINES:
        raise ValueError(f'unknown line {line!r}: choose one of {KERNEL_LINES}')
    if order == 1:
        return Sum(4, {EXCHANGE_KERNEL: 1, **({HARTREE_KERNEL: 1} if hartree else {})})
    if sigma is None:
        sigma = sigma_diagrams(order, start)
    out = {}
    for d in sigma.terms:
        inside = insertion_points(d)
        if line == 'start' and inside:
            continue
        for j, (h, t, _) in enumerate(d[2]):
            if h not in inside and t not in inside:
                k = without_line(d, j)
                out[k] = out.get(k, 0) + 1
    return Sum(4, out)
