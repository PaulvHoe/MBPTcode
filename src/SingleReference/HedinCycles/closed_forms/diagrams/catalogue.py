"""The catalogue of the diagram sets of the Hedin cycles (milestone 3, step 4): every diagram with an identifier, and
which scheme holds it at which cycle, with its coefficient.

The self-energy's diagrams of order k in the interaction get the identifiers k.0001, k.0002, ... from the exact
Sigma - Sigma^(0) on the line of (H) (`exact.sigma_diagrams`), which holds the one of (HF): first the diagrams of
(HF)'s set, then those of (H)'s set only, in each part the skeletons (diagrams without a self-energy insertion) first,
then by the number of closed loops and by canonical form (`graph.canonical`). So (HF)'s identifiers run without a gap,
and from v^2 on, where the skeletons are the same in both frames, k.0001 .. k.(number of skeletons) are the
skeletons (at v^1 the one diagram from (H) is the Fock diagram, a skeleton). The kernels' diagrams
get K<k>.0001, ... from the exact kernel at the exact line of (H) on the I/L route (`exact.kernel_diagrams`): first
those of the exact kernel at the start line, then those of the exact line of (HF), then the rest, each part by the
power of the loop weight (`graph.kernel_loops`) and then by canonical form. Every set of the catalogue lies inside
these, which `build_catalogue` checks.

The sets are Sigma^(n) - Sigma^(0) of SG-I/L, SG-Gamma/W and the cycle-based scheme from both starts
(`symbolic.diagram_sets`, the cycle-based scheme run on the Gamma/W route, whose sets the I/L route repeats, a check of
tests/test_hedin_closed_forms_diagrams.py), and the kernels K_n of the level functionals on both routes at the start
line and at the cycle-based scheme's line (`symbolic.kernel_sets`). Each set maps an identifier to the diagram's
coefficient c_d, its multiplicity in the counting convention of the zero-dimensional backend (every factor +1, a
closed loop the loop weight ell).
"""
from dataclasses import dataclass, field

from src.SingleReference.HedinCycles.closed_forms.diagrams.exact import (STARTS, kernel_diagrams, sigma_diagrams,
                                                                         sigma_insertion)
from src.SingleReference.HedinCycles.closed_forms.diagrams.graph import (LINE, Sum, canonical, kernel_loops, loops,
                                                                         reverse)
from src.SingleReference.HedinCycles.closed_forms.diagrams.symbolic import (KERNEL_LINES, ROUTES, diagram_sets,
                                                                            kernel_sets)

#: the schemes of the catalogue, in the order of their nesting: 'cb' is the cycle-based scheme, run as cb_gw
SCHEMES = ('sg_il', 'sg_gw', 'cb')
#: where an exact kernel is taken (exact.KERNEL_LINES)
EXACT_KERNEL_LINES = ('exact', 'start')


def first_order_of_its_own(start, cycle):
    """The order in the interaction at which cycle n of every scheme first differs from the exact self-energy: n + 2
    from (HF), n + 1 from (H)."""
    _known_start(start)
    _positive('cycle', cycle)
    return cycle + (2 if start == 'HF' else 1)


def _known_start(start):
    if start not in STARTS:
        raise ValueError(f"unknown start {start!r}: choose 'HF' or 'H'")


def _positive(name, value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f'{name} must be a positive integer, got {value!r}')


def _within(name, value, largest):
    _positive(name, value)
    if value > largest:
        raise ValueError(f'{name} = {value} lies outside the catalogue (1 .. {largest})')


@dataclass
class Catalogue:
    """The diagrams and the sets of the module docstring.
    - sigma and kernels map an identifier to a canonical form,
    - sigma_sets[(start, scheme, n)] and kernel_sets[(route, start, line, n)] map an identifier to its coefficient,
    - exact_sets[start] and exact_kernels[(route, start, line)] are sets of identifiers,
    - order is the highest order of the self-energy's sets, kernel_order that of the kernels, cycles the number of
      cycles."""
    order: int
    kernel_order: int
    cycles: int
    sigma: dict = field(default_factory=dict)
    kernels: dict = field(default_factory=dict)
    sigma_sets: dict = field(default_factory=dict)
    exact_sets: dict = field(default_factory=dict)
    kernel_sets: dict = field(default_factory=dict)
    exact_kernels: dict = field(default_factory=dict)

    def _sigma_key(self, start, scheme, cycle):
        """The key of one scheme's set at one cycle. Refused: a start, scheme or cycle outside the catalogue."""
        _known_start(start)
        if scheme not in SCHEMES:
            raise ValueError(f'unknown scheme {scheme!r}: choose one of {SCHEMES} (the catalogue runs the '
                             f"cycle-based scheme as 'cb')")
        _within('cycle', cycle, self.cycles)
        return start, scheme, cycle

    def ids(self, start, scheme, cycle, order):
        """The identifiers of Sigma^(n) - Sigma^(0) of one scheme at one order in the interaction, a set. Refused: a
        start, scheme or cycle outside the catalogue."""
        return {i for i in self.sigma_sets[self._sigma_key(start, scheme, cycle)] if len(self.sigma[i][3]) == order}

    def exact_ids(self, start, order):
        """The identifiers of the exact self-energy at one order in the interaction, a set. Refused: an unknown
        start."""
        _known_start(start)
        return {i for i in self.exact_sets[start] if len(self.sigma[i][3]) == order}

    def as_sum(self, start, scheme, cycle):
        """Sigma^(n) - Sigma^(0) of one scheme as a graph.Sum. Refused as in ids."""
        return Sum(2, {self.sigma[i]: c for i, c in self.sigma_sets[self._sigma_key(start, scheme, cycle)].items()})

    def kernel_sum(self, route, start, line, n):
        """The kernel K_n of one route as a graph.Sum. Refused: a route, start, line or n outside the catalogue."""
        _known_start(start)
        if route not in ROUTES:
            raise ValueError(f'unknown route {route!r}: choose one of {ROUTES}')
        if line not in KERNEL_LINES:
            raise ValueError(f'unknown line {line!r}: choose one of {KERNEL_LINES}')
        _within('n', n, self.cycles)
        return Sum(4, {self.kernels[i]: c for i, c in self.kernel_sets[(route, start, line, n)].items()})


def _identify(diagrams, key, prefix):
    """Identifiers for the diagrams of one order, numbered in the order of key: {diagram: identifier}."""
    return {d: f'{prefix}.{i:04d}' for i, d in enumerate(sorted(diagrams, key=key), 1)}


def _members(S, index, what):
    out = {}
    for d, c in S.terms.items():
        if d not in index:
            raise ArithmeticError(f'a diagram of {what} lies outside the exact set: {d}')
        out[index[d]] = c
    return out


def build_catalogue(order=5, kernel_order=4, cycles=3):
    """The catalogue (module docstring) of every scheme from both starts at cycles 1 .. cycles through the order
    `order` in the interaction, and of the kernels K_1 .. K_cycles through kernel_order. The defaults hold the design's
    sets (cycle 3 through v^5, the kernels through v^4) and take about 30 s on one thread, most of it the cycle-based
    scheme at v^5."""
    _positive('order', order)
    _positive('kernel_order', kernel_order)
    _positive('cycles', cycles)
    if kernel_order > order:
        raise ValueError(f'kernel_order {kernel_order} needs the exact self-energy through its order, above order '
                         f'{order}')
    cat = Catalogue(order, kernel_order, cycles)
    exact = {(start, k): sigma_diagrams(k, start) for start in STARTS for k in range(1, order + 1)}
    index = {}
    for k in range(1, order + 1):
        hf = set(exact[('HF', k)].terms)
        if not hf <= set(exact[('H', k)].terms):
            raise ArithmeticError(f'the exact set from (HF) at v^{k} is not inside the one from (H)')
        index.update(_identify(exact[('H', k)].terms, lambda d: (d not in hf, sigma_insertion(d), loops(d), d),
                               str(k)))
    cat.sigma = {i: d for d, i in index.items()}
    cat.exact_sets = {start: {index[d] for k in range(1, order + 1) for d in exact[(start, k)].terms}
                      for start in STARTS}
    for start in STARTS:
        for scheme in SCHEMES:
            got = diagram_sets('cb_gw' if scheme == 'cb' else scheme, start, cycles, order)
            for n, S in enumerate(got, 1):
                cat.sigma_sets[(start, scheme, n)] = _members(S, index, f'{scheme} from ({start}), cycle {n}')

    exact_k = {(route, start, where, k): kernel_diagrams(k, start, route == 'il', where, exact[(start, k)])
               for route in ROUTES for start in STARTS for where in EXACT_KERNEL_LINES
               for k in range(1, kernel_order + 1)}
    kindex = {}
    for k in range(1, kernel_order + 1):
        largest = set(exact_k[('il', 'H', 'exact', k)].terms)
        if any(not set(exact_k[(route, start, where, k)].terms) <= largest
               for route in ROUTES for start in STARTS for where in EXACT_KERNEL_LINES):
            raise ArithmeticError(f'an exact kernel at v^{k} lies outside the one at the exact line from (H)')
        first = set(exact_k[('il', 'HF', 'start', k)].terms)
        second = set(exact_k[('il', 'HF', 'exact', k)].terms)
        kindex.update(_identify(largest, lambda d: (d not in first, d not in second, kernel_loops(d), d), f'K{k}'))
    cat.kernels = {i: d for d, i in kindex.items()}
    for (route, start, where, k), S in exact_k.items():
        cat.exact_kernels.setdefault((route, start, where), set()).update(kindex[d] for d in S.terms)
    for route in ROUTES:
        for start in STARTS:
            for line in KERNEL_LINES:
                for n, S in enumerate(kernel_sets(route, start, cycles, kernel_order, line), 1):
                    cat.kernel_sets[(route, start, line, n)] = _members(S, kindex,
                                                                        f'K_{n} ({route}, {start}, {line})')
    return cat


def differences(cat, start, cycle, order=None):
    """The diagrams by which the schemes differ at one cycle and order in the interaction (by default the cycle's
    first order of its own), as three disjoint sorted lists of identifiers: the exact set minus the cycle-based
    scheme's, the cycle-based scheme's minus SG-Gamma/W's, and SG-Gamma/W's minus SG-I/L's. Refused where the sets do
    not nest."""
    if order is None:
        order = first_order_of_its_own(start, cycle)
    _positive('cycle', cycle)
    _positive('order', order)
    if cycle > cat.cycles or order > cat.order:
        raise ValueError(f'cycle {cycle} at v^{order} lies outside the catalogue (cycles 1 .. {cat.cycles}, orders '
                         f'1 .. {cat.order})')
    il, gw, cb = (cat.ids(start, scheme, cycle, order) for scheme in SCHEMES)
    exact = cat.exact_ids(start, order)
    if not il <= gw <= cb <= exact:
        raise ArithmeticError(f'the sets of cycle {cycle} from ({start}) at v^{order} do not nest')
    return sorted(exact - cb), sorted(cb - gw), sorted(gw - il)


def dropped(cat, start, scheme, cycle, order):
    """The identifiers of the diagrams of one order in the interaction that cycle n of one scheme holds and cycle
    n + 1 does not, sorted."""
    _positive('cycle', cycle)
    _positive('order', order)
    if cycle + 1 > cat.cycles or order > cat.order:
        raise ValueError(f'cycles {cycle} and {cycle + 1} at v^{order} lie outside the catalogue (cycles 1 .. '
                         f'{cat.cycles}, orders 1 .. {cat.order})')
    return sorted(cat.ids(start, scheme, cycle, order) - cat.ids(start, scheme, cycle + 1, order))


def reversal(cat):
    """{identifier: identifier of the reversed diagram} for the self-energy's diagrams (graph.reverse), which the
    exact set maps onto itself. Refused: a reversed diagram outside the catalogue."""
    index = {d: i for i, d in cat.sigma.items()}
    out = {}
    for i, d in cat.sigma.items():
        r = reverse(d)
        if r not in index:
            raise ArithmeticError(f'the reversal of {i} lies outside the catalogue')
        out[i] = index[r]
    return out


def _form_json(d):
    n, slots, lines, vs = d
    if any(kind != LINE for _, _, kind in lines):
        raise ValueError(f'a catalogued diagram holds a probe line: {d}')
    return {'points': n, 'slots': list(slots), 'lines': [[h, t] for h, t, _ in lines],
            'interactions': [list(v) for v in vs]}


def _form(data):
    return canonical(data['points'], tuple(data['slots']), [(h, t, LINE) for h, t in data['lines']],
                     [tuple(v) for v in data['interactions']])


def _pairs(members):
    return sorted([i, c] for i, c in members.items())


def catalogue_json(cat):
    """The catalogue as a dict for json: the diagrams with their order, power of the loop weight and, for the
    self-energy, whether they are skeletons and in the exact set of (HF), and the sets, as lists of [identifier,
    coefficient] or of identifiers."""
    hf = cat.exact_sets['HF']
    sets, ksets, kexact = {}, {}, {}
    for (start, scheme, n), members in sorted(cat.sigma_sets.items()):
        sets.setdefault(start, {}).setdefault(scheme, {})[str(n)] = _pairs(members)
    for (route, start, line, n), members in sorted(cat.kernel_sets.items()):
        ksets.setdefault(route, {}).setdefault(start, {}).setdefault(line, {})[str(n)] = _pairs(members)
    for (route, start, where), members in sorted(cat.exact_kernels.items()):
        kexact.setdefault(route, {}).setdefault(start, {})[where] = sorted(members)
    return {
        'order': cat.order, 'kernel_order': cat.kernel_order, 'cycles': cat.cycles,
        'self_energy': {i: {'order': len(d[3]), 'loops': loops(d), 'skeleton': not sigma_insertion(d),
                            'from_HF': i in hf, 'form': _form_json(d)} for i, d in sorted(cat.sigma.items())},
        'kernels': {i: {'order': len(d[3]), 'loops': kernel_loops(d), 'form': _form_json(d)}
                    for i, d in sorted(cat.kernels.items())},
        'exact_sets': {start: sorted(ids) for start, ids in sorted(cat.exact_sets.items())},
        'self_energy_sets': sets,
        'exact_kernels': kexact,
        'kernel_sets': ksets,
    }


def catalogue_from_json(data):
    """The Catalogue back from catalogue_json's dict. Refused: a form that is not canonical."""
    cat = Catalogue(data['order'], data['kernel_order'], data['cycles'])
    for name, target in (('self_energy', cat.sigma), ('kernels', cat.kernels)):
        for i, entry in data[name].items():
            d = _form(entry['form'])
            if _form_json(d) != entry['form']:
                raise ValueError(f'the form of {i} is not canonical')
            target[i] = d
    cat.exact_sets = {start: set(ids) for start, ids in data['exact_sets'].items()}
    for start, schemes in data['self_energy_sets'].items():
        for scheme, cycles in schemes.items():
            for n, members in cycles.items():
                cat.sigma_sets[(start, scheme, int(n))] = {i: c for i, c in members}
    for route, starts in data['exact_kernels'].items():
        for start, wheres in starts.items():
            for where, ids in wheres.items():
                cat.exact_kernels[(route, start, where)] = set(ids)
    for route, starts in data['kernel_sets'].items():
        for start, lines in starts.items():
            for line, ns in lines.items():
                for n, members in ns.items():
                    cat.kernel_sets[(route, start, line, int(n))] = {i: c for i, c in members}
    return cat
