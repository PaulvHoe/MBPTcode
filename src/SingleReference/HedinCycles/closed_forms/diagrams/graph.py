"""Feynman diagrams on the start line with the bare interaction: graphs with named ends, their canonical forms and
their sums (milestone 3, E2).

A diagram is a set of points joined by lines of the start line G^(0) (f from (HF), h from (H)) and by bare
interaction lines v. A line G^(0)(p, q) runs from its tail q to its head p (Hedin's G(1,2) propagates from 2 to 1). A
point holds at most one arriving line (one whose head it is), one departing line (one whose tail it is) and one end
of an interaction line, and a point that holds all three is complete. The ends of a diagram, its slots, are the
points an object of the Hedin cycles exposes, in the order of the indices in algebra.py: two for a line, a
self-energy, a polarizability or a screened interaction, three for a vertex, a two-particle correlation function L
or a vertex with legs, four for a kernel. Slots may share a point (the bare vertex delta(1,2) delta(1,3), the Hartree
self-energy's delta(1,2)).

A diagram may also hold probe lines, the marked line of a derivative at fixed form (the role of the zero-dimensional
backend's eps): a probe line sits where a line of the argument of a level functional sits, and removing it leaves
the two slots of a kernel.

A diagram is stored in a canonical form, the tuple (n, slots, lines, vs): n points numbered 0 .. n - 1, the slots'
points, the lines as sorted (head, tail, kind) with kind LINE or PROBE, and the interaction lines as sorted pairs.
The points are numbered in the order of a breadth-first walk that starts from the slots, in their order, and leaves
each point by its departing line, its arriving line and its interaction line, in that order. A point has at most one
of each, so the walk makes no choice, and two diagrams have the same form exactly when they are the same graph with
the same slots. Every point must be reached from a slot. A Sum holds diagrams with integer coefficients, in the
counting convention of the zero-dimensional backend (every factor +1, `zero_d`), where a closed fermion loop carries
the loop weight ell and the number of loops is read off the graph (`loops`). A kernel's diagram carries one factor ell
more when the line taken out lay on a closed loop (`kernel_loops`).
"""
from collections import deque

#: the kinds of a line: a line of the start line, or a probe line (the marked line of a derivative at fixed form)
LINE, PROBE = 0, 1
#: the reference to a point that a join adds (NEW, j), against (i, s), slot s of the i-th diagram joined
NEW = -1


def canonical(n, slots, lines, vs):
    """The canonical form of the diagram with n points, slots, lines (head, tail, kind) and interaction lines (a, b).

    Refused: a point with two arriving or two departing lines or two interaction ends, and a point no slot reaches."""
    arrive, depart, partner = [None] * n, [None] * n, [None] * n
    for h, t, _ in lines:
        if arrive[h] is not None or depart[t] is not None:
            raise ValueError(f'a point with two arriving or two departing lines in {lines}')
        arrive[h], depart[t] = t, h
    for a, b in vs:
        if partner[a] is not None or partner[b] is not None or a == b:
            raise ValueError(f'a point with two interaction ends in {vs}')
        partner[a], partner[b] = b, a
    label = [-1] * n
    count = 0
    queue = deque()
    for s in slots:
        if label[s] < 0:
            label[s] = count
            count += 1
            queue.append(s)
    while queue:
        p = queue.popleft()
        for q in (depart[p], arrive[p], partner[p]):
            if q is not None and label[q] < 0:
                label[q] = count
                count += 1
                queue.append(q)
    if count != n:
        raise ValueError(f'{n - count} points of the diagram are not reached from its slots')
    return (n, tuple(label[s] for s in slots),
            tuple(sorted((label[h], label[t], k) for h, t, k in lines)),
            tuple(sorted((min(label[a], label[b]), max(label[a], label[b])) for a, b in vs)))


def order(d):
    """The order of a diagram in the interaction: its number of interaction lines."""
    return len(d[3])


def probes(d):
    """The number of probe lines of a diagram."""
    return sum(1 for _, _, k in d[2] if k == PROBE)


def loops(d):
    """The number of closed fermion loops of a diagram: the closed chains of its lines (of either kind)."""
    n, _, lines, _ = d
    depart = [None] * n
    for h, t, _ in lines:
        depart[t] = h
    seen = [False] * n
    closed = 0
    for p in range(n):
        if seen[p]:
            continue
        path, q = [], p
        while q is not None and not seen[q]:
            seen[q] = True
            path.append(q)
            q = depart[q]
        if q is not None and q in path:
            closed += 1
    return closed


def kernel_loops(d):
    """The power of the loop weight of a kernel diagram (four slots, the last two the head and the tail of the line
    taken out): its closed loops, and one more when that line lay on a closed loop, which the chain of lines from
    slot 3 shows by ending at slot 4. The derivative keeps the weight of the loop it opens, as the zero-dimensional
    backend's does (there d(ell G G Gamma) / dG keeps ell)."""
    n, slots, lines, _ = d
    depart = [None] * n
    for h, t, _ in lines:
        depart[t] = h
    p = slots[2]
    for _ in range(n):
        if depart[p] is None:
            break
        p = depart[p]
    return loops(d) + (p == slots[3])


def reverse(d):
    """The self-energy diagram d with every line turned round and its two slots swapped. With real orbitals and a
    time-ordered line it gives the transpose: its Sigma_pq(omega) is d's Sigma_qp(omega), so a set of diagrams gives a
    symmetric Sigma_pq(omega) when reversal maps it onto itself, and a diagram and its reversal give the same diagonal
    element Sigma_pp(omega). Refused: a diagram without two slots."""
    n, slots, lines, vs = d
    if len(slots) != 2:
        raise ValueError(f'reversal is defined for self-energy diagrams (two slots), got {len(slots)} slots')
    return canonical(n, (slots[1], slots[0]), [(t, h, k) for h, t, k in lines], vs)


def roles(d):
    """For each point of a diagram, (arriving line, departing line, interaction end) as three booleans."""
    n, _, lines, vs = d
    have = [[False, False, False] for _ in range(n)]
    for h, t, _ in lines:
        have[h][0] = True
        have[t][1] = True
    for a, b in vs:
        have[a][2] = have[b][2] = True
    return [tuple(x) for x in have]


def without_line(d, j):
    """The diagram d with its j-th line taken out and that line's head and tail appended to its slots, in canonical
    form: the derivative of d with respect to that line, a kernel's last two slots."""
    n, slots, lines, vs = d
    h, t, _ = lines[j]
    return canonical(n, slots + (h, t), lines[:j] + lines[j + 1:], vs)


def join(diagrams, joins=(), vlines=(), slots=(), new=0):
    """The diagram made of `diagrams` side by side, with the points of each group in `joins` made one, an interaction
    line for each pair in `vlines`, `new` added points and the slots `slots`, in canonical form. A point is given as
    (i, s), slot s of the i-th diagram, or (NEW, j), the j-th added point."""
    offsets, n = [], 0
    for d in diagrams:
        offsets.append(n)
        n += d[0]
    parent = list(range(n + new))

    def point(ref):
        i, s = ref
        return n + s if i == NEW else offsets[i] + diagrams[i][1][s]

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for group in joins:
        root = find(point(group[0]))
        for ref in group[1:]:
            other = find(point(ref))
            if other != root:
                parent[other] = root
    label, count = {}, 0
    for x in range(n + new):
        r = find(x)
        if r not in label:
            label[r] = count
            count += 1

    def at(x):
        return label[find(x)]

    lines, vs = [], []
    for d, off in zip(diagrams, offsets):
        lines.extend((at(off + h), at(off + t), k) for h, t, k in d[2])
        vs.extend((at(off + a), at(off + b)) for a, b in d[3])
    vs.extend((at(point(a)), at(point(b))) for a, b in vlines)
    return canonical(count, tuple(at(point(r)) for r in slots), lines, vs)


class Sum:
    """sum_d c_d d over canonical diagrams d with `nslots` slots and integer coefficients c_d (`terms`, a dict
    {diagram: c_d} without zeros). Sums with the same number of slots add and subtract, and a Sum times an integer
    scales its coefficients."""

    __slots__ = ('nslots', 'terms')

    def __init__(self, nslots, terms=None):
        self.nslots = nslots
        self.terms = {d: c for d, c in (terms or {}).items() if c}

    @classmethod
    def of(cls, d, c=1):
        return cls(len(d[1]), {d: c})

    def _check(self, other):
        if not isinstance(other, Sum) or other.nslots != self.nslots:
            raise ValueError(f'cannot combine a sum of {self.nslots}-slot diagrams with {other!r}')

    def __add__(self, other):
        self._check(other)
        terms = dict(self.terms)
        for d, c in other.terms.items():
            terms[d] = terms.get(d, 0) + c
        return Sum(self.nslots, terms)

    def __neg__(self):
        return Sum(self.nslots, {d: -c for d, c in self.terms.items()})

    def __sub__(self, other):
        return self + (-other)

    def __rmul__(self, c):
        if isinstance(c, bool) or not isinstance(c, int):
            raise TypeError(f'a Sum scales by an integer, got {c!r}')
        return Sum(self.nslots, {d: c * x for d, x in self.terms.items()})

    def __len__(self):
        return len(self.terms)

    def __bool__(self):
        return bool(self.terms)

    def __eq__(self, other):
        return isinstance(other, Sum) and self.nslots == other.nslots and self.terms == other.terms

    def __repr__(self):
        return f'Sum({self.nslots} slots, {len(self.terms)} diagrams)'

    def at_order(self, k):
        """The part of order k in the interaction."""
        return Sum(self.nslots, {d: c for d, c in self.terms.items() if order(d) == k})

    def through(self, k):
        """The part of order k and below."""
        return Sum(self.nslots, {d: c for d, c in self.terms.items() if order(d) <= k})

    def ell_polynomial(self, k):
        """The coefficients of the loop weight's powers at order k: {power: sum of the coefficients}, the count of
        the zero-dimensional backend at that order as a polynomial in ell. The power is a diagram's number of
        closed loops (`loops`), and for a kernel (four slots) `kernel_loops`."""
        power = kernel_loops if self.nslots == 4 else loops
        out = {}
        for d, c in self.terms.items():
            if order(d) == k:
                m = power(d)
                out[m] = out.get(m, 0) + c
        return {m: c for m, c in sorted(out.items()) if c}

    def count(self, k, ell):
        """The count at order k at the loop weight ell: sum_d c_d ell^loops(d)."""
        return sum(c * ell ** m for m, c in self.ell_polynomial(k).items())


def glue(factors, joins=(), vlines=(), slots=(), new=0, max_order=None, max_probes=0):
    """The sum over one diagram from each Sum in `factors` of their join (`join`), each with the product of the
    coefficients, kept up to the order max_order in the interaction (the added `vlines` included) and up to
    max_probes probe lines."""
    lists = [sorted(f.terms.items(), key=lambda dc: order(dc[0])) for f in factors]
    out = {}

    def walk(i, chosen, coefficient, k, p):
        if i == len(lists):
            d = join(chosen, joins, vlines, slots, new)
            out[d] = out.get(d, 0) + coefficient
            return
        for d, c in lists[i]:
            kd = k + order(d)
            if max_order is not None and kd > max_order:
                break
            pd = p + probes(d)
            if pd > max_probes:
                continue
            walk(i + 1, chosen + [d], coefficient * c, kd, pd)

    walk(0, [], 1, len(vlines), 0)
    return Sum(len(slots), out)
