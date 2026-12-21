"""Closed forms of the Hedin cycles, milestone 3, steps 2 and 3: the symbolic backend (`closed_forms.diagrams.symbolic`)
runs the unchanged loop of `schemes.run_cycles` on sums of Feynman diagrams on the start line with the bare
interaction v, and gives every scheme's diagrams, and the kernels of its level functionals, cycle by cycle.

A diagram is a graph of points, lines of the start line G^(0) and interaction lines, with the slots of the object it
belongs to (`closed_forms.diagrams.graph`). Its loop weight ell is the zero-dimensional backend's factor of a closed
fermion loop, Sigma^(n) is the self-energy of cycle n, and a skeleton is a self-energy diagram without a self-energy
insertion of any order. A count is sum_d c_d ell^p(d), with c_d the coefficient of the diagram d and p(d) its number
of closed loops (for a kernel, one more if the line taken out lay on a closed loop, as zero_d keeps that weight). At
v^k a count is a polynomial in ell of degree at most k (each factor ell comes from a polarizability or a Hartree
term, each with its own interaction line), so the six loop weights ELLS fix it through v^5. The checks:

1. The exact sets (`closed_forms.diagrams.exact`, by enumeration): the exact Sigma - Sigma^(0) holds 0, 2, 14, 122 and
   1334 diagrams at v^1 to v^5 from (HF) (TEST_PLAN section 5.3) and 1, 4, 26, 238 and 2732 from (H), with the counts
   of zero_d's cycle that is exact through v^5 (cycle 4 of a cycle-based scheme from (HF), cycle 5 from (H)) at the six
   loop weights. Their skeletons are the same in both frames, 2, 10, 82 and 898 at v^2 to v^5, and every point of
   every diagram holds what it must.
2. The ten against fourteen (TEST_PLAN section 13): the ten third-order diagrams of the notes (Eq. 182 with L replaced
   by L^(0)(1,2,3,4) = -i G(1,4) G(2,3), notes Eq. 5, and Eq. 184) are the ten skeletons at v^3, and the other four
   diagrams of the exact set from (HF) are the Hartree and Fock diagrams with a second-order self-energy on their line.
3. The canonical form: RELABELLINGS random renumberings of the points of every exact diagram at v^5 give its form
   back.
4. The loop (TEST_PLAN section 4, the diagram counts): every scheme from both starts, and SG-Gamma/W with lag=False,
   at cycles 1 to 3 through v^4. The counts equal `zero_d.kappa_series`'s at the six loop weights at every order,
   every coefficient c_d is 1 (no diagram twice), every diagram is one of the exact set's, and cycle n is the exact
   set through v^(n+1) from (HF) and through v^n from (H). The two cycle-based routes give the same set at every
   cycle, and so do SG-Gamma/W with lag=False and SG-I/L. At every cycle and order SG-I/L's set lies inside
   SG-Gamma/W's and that inside the cycle-based one's.
5. Cycle 3 at its first order of its own from (HF), v^5: SG-I/L's and SG-Gamma/W's counts equal zero_d's at the six
   loop weights (704 and 864 of the 1334 at ell = 1), from (H) too, every c_d is 1, every diagram is one of the exact
   set's, and SG-I/L's set lies inside SG-Gamma/W's. The cycle-based schemes at v^5 take 44 s and are measured outside
   this test (m3_dev/step3/ell_cb_k5.txt and membership_v5.txt: 1024 from (HF), the same checks pass).
6. The kernels of the level functionals (`symbolic.kernel_sets`): K_1 to K_3 through v^4, both routes (Gamma/W:
   delta S_(n-1)[G] / delta G, I/L: with the Hartree term), both starts, at the start line and at the cycle-based
   scheme's line. Their counts equal those of the same kernels on the zero-dimensional backend at the six loop
   weights, every c_d is 1, every diagram is one of the exact kernel's (`exact.kernel_diagrams`: at the exact line
   for the cycle-based scheme's line, the skeletons' at the start line), and K_n is exact through v^n from (HF) and
   v^(n-1) from (H). The exact kernels' counts equal zero_d's K_5. At the start line K_2 is what the SG schemes'
   cycle 2 applies once along the map: SG-I/L's tangent along_map(Sigma^(1), L^(1)) is Xi_2 applied to L^(1), and
   SG-Gamma/W's vertex of cycle 2 is the bare vertex plus K_2 applied to the start's legs.
7. Refusals: orders below 1, a derivative along the map of a quantity with a probe line or of more than two slots, a
   vertex term with a non-local Hartree part, sums with different numbers of slots, a kernel of a non-line, a
   diagram with a point no slot reaches or with two arriving lines at a point, the exact sets' and kernels'
   arguments, kernel_sets' route, line and depth, and a derivative nested deeper than eps_order, the
   zero-dimensional backend's bound: the cycle-based scheme's cycle 3 at eps_order 1 (which lost 12 of its 122
   diagrams at v^4 without an error before the review of 2026-12-21) and at eps_order 2 (whose sets come out right
   through v^5, since S_0 is linear in G, but which lies below the bound), and K_3 at eps_order 2.

The kernel at a perturbed line (TEST_PLAN section 10) is checked by the cycle-based counts at cycles 2 and 3 and by
the kernels at the cycle-based scheme's line, and the derivative along the map of earlier derivatives by SG-I/L's
cycle 3, whose Sigma^(2) holds along_map(Sigma^(1), L^(1)).

Measured on one thread (16 s with the imports, 0.22 GB):

| check | measured |
|---|---|
| 1. exact sets at v^1 .. v^5 | 0, 2, 14, 122, 1334 (HF), 1, 4, 26, 238, 2732 (H), = zero_d, skeletons 2, 10, 82, 898 |
| 2. the notes' ten | the ten skeletons at v^3, the other four the Hartree and Fock diagrams with Sigma^(2) inside |
| 3. canonical form under relabelling | 12198 of 12198 |
| 4. the loop, cycles 1 to 3 through v^4 | counts equal at six ells, every c_d = 1, all in the exact set, nested |
| 4. exact through, cycles 1 to 3 | v^2, v^3, v^4 from (HF), v^1, v^2, v^3 from (H) |
| 5. SG cycle 3 at v^5 | 704 and 864 from (HF), 593 and 1032 from (H), equal at six ells, in the exact set |
| 6. kernels K_1 .. K_3 through v^4 | equal zero_d at six ells, in the exact kernels, exact through v^n from (HF) |
"""
import os
import random
import sys
import time
from fractions import Fraction

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from test_hedin_cycles_matsubara import check
from src.SingleReference.HedinCycles.closed_forms.diagrams.exact import (complete_sigma, kernel_diagrams,
                                                                         sigma_diagrams, sigma_insertion,
                                                                         start_insertion)
from src.SingleReference.HedinCycles.closed_forms.diagrams.graph import LINE, PROBE, Sum, canonical
from src.SingleReference.HedinCycles.closed_forms.diagrams.symbolic import (SymbolicBackend, diagram_sets,
                                                                            kernel_sets, kernels_of)
from src.SingleReference.HedinCycles.schemes import run_cycles
from src.SingleReference.HedinCycles.zero_d import ZeroDBackend, kappa_series

#: the loop weights of the counts: six fix a polynomial of degree 5 (module docstring)
ELLS = (0, 1, -1, 2, -2, 3)
#: the runs of check 4: (scheme, lag)
RUNS = (('sg_il', True), ('sg_gw', True), ('sg_gw', False), ('cb_gw', True), ('cb_il', True))
#: the exact sets' sizes at v^1 .. v^5 (TEST_PLAN section 5.3 for (HF)) and their skeletons at v^2 .. v^5
EXACT_SIZES = {'HF': [0, 2, 14, 122, 1334], 'H': [1, 4, 26, 238, 2732]}
SKELETONS = [2, 10, 82, 898]
#: zero_d's cycle of a cycle-based scheme that is exact through v^5
EXACT_CYCLE = {'HF': 4, 'H': 5}
#: the order through which cycle n is exact: n + 1 from (HF), n from (H)
EXACT_THROUGH = {'HF': [2, 3, 4], 'H': [1, 2, 3]}
#: the order through which the kernel K_n is exact: n from (HF), n - 1 from (H)
KERNEL_THROUGH = {'HF': [1, 2, 3], 'H': [0, 1, 2]}
#: random renumberings per diagram in check 3
RELABELLINGS = 3
#: the notes' third-order diagrams (check 2): the lines G(head, tail) and interaction lines v on the points 1 .. 6,
#: slot 1 at point 1 and slot 2 at point 2. The last six terms of Eq. 182 with L -> L^(0), and the four of Eq. 184.
NOTES_TEN = {
    '182 a': ([(1, 4), (4, 3), (3, 2), (5, 6), (6, 5)], [(1, 3), (4, 6), (2, 5)]),
    '182 b': ([(1, 4), (4, 2), (6, 5), (5, 3), (3, 6)], [(1, 3), (4, 6), (2, 5)]),
    '182 c': ([(1, 4), (4, 2), (6, 5), (5, 3), (3, 6)], [(1, 3), (4, 5), (2, 6)]),
    '182 d': ([(1, 4), (6, 5), (5, 2), (4, 3), (3, 6)], [(1, 3), (4, 5), (6, 2)]),
    '182 e': ([(1, 4), (4, 5), (6, 2), (5, 3), (3, 6)], [(1, 3), (4, 6), (5, 2)]),
    '182 f': ([(1, 4), (4, 6), (6, 5), (5, 3), (3, 2)], [(1, 3), (4, 5), (6, 2)]),
    '184 a': ([(1, 2), (4, 5), (5, 4), (6, 3), (3, 6)], [(1, 3), (2, 4), (5, 6)]),
    '184 b': ([(1, 2), (4, 6), (5, 4), (6, 3), (3, 5)], [(1, 3), (2, 4), (6, 5)]),
    '184 c': ([(1, 4), (4, 5), (5, 2), (6, 3), (3, 6)], [(1, 3), (4, 2), (5, 6)]),
    '184 d': ([(1, 4), (4, 6), (5, 2), (6, 3), (3, 5)], [(1, 3), (4, 2), (6, 5)]),
}
#: the Hartree and Fock diagrams with the second-order ring or exchange self-energy on their line, between the points
#: 7 and 8 with 9 and 10 inside: the Fock line runs from 2 through 8 and 7 to 1, the Hartree diagram's point 1 holds
#: both slots and its tadpole runs through 3, 8 and 7
NOTES_FOUR = {
    'Fock, ring': ([(1, 7), (7, 8), (8, 2), (9, 10), (10, 9)], [(1, 2), (7, 9), (10, 8)]),
    'Fock, exchange': ([(1, 7), (7, 9), (9, 10), (10, 8), (8, 2)], [(1, 2), (7, 10), (9, 8)]),
    'Hartree, ring': ([(3, 7), (7, 8), (8, 3), (9, 10), (10, 9)], [(1, 3), (7, 9), (10, 8)]),
    'Hartree, exchange': ([(3, 7), (7, 9), (9, 10), (10, 8), (8, 3)], [(1, 3), (7, 10), (9, 8)]),
}


def exact_sets():
    return {(start, k): sigma_diagrams(k, start) for start in ('HF', 'H') for k in range(1, 6)}


def check_exact(exact):
    """1.: the exact sets' sizes, their counts against zero_d, their skeletons, and every point complete."""
    sizes = {start: [len(exact[(start, k)]) for k in range(1, 6)] for start in ('HF', 'H')}
    zero_d = all([exact[(start, k)].count(k, ell) for k in range(1, 6)]
                 == kappa_series('cb_gw', start, EXACT_CYCLE[start], order=5, loop_weight=ell)[-1][1:]
                 for start in ('HF', 'H') for ell in ELLS)
    skeletons = {start: [{d for d in exact[(start, k)].terms if not sigma_insertion(d)} for k in range(2, 6)]
                 for start in ('HF', 'H')}
    same = all(a == b for a, b in zip(skeletons['HF'], skeletons['H']))
    counted = [len(s) for s in skeletons['HF']]
    complete = all(complete_sigma(d) and (len(d[3]) < 2 or not start_insertion(d, start))
                   for (start, _), S in exact.items() for d in S.terms)
    return check(sizes == EXACT_SIZES and zero_d and counted == SKELETONS and same and complete,
                 '1. the exact sets and their skeletons',
                 f'sizes {sizes}, zero_d at six ells {zero_d}, skeletons {counted} (the same in both frames: {same}), '
                 f'complete {complete}')


def from_notes(lines, vs, local=False):
    """The canonical form of a diagram given on the points 1, 2, ...: slot 1 at point 1, slot 2 at point 2 (at
    point 1 for a local diagram)."""
    points = sorted({p for line in lines for p in line} | {p for v in vs for p in v} | {1})
    index = {p: i for i, p in enumerate(points)}
    slots = (index[1], index[1]) if local else (index[1], index[2])
    return canonical(len(points), slots, [(index[h], index[t], LINE) for h, t in lines],
                     [(index[a], index[b]) for a, b in vs])


def check_notes(exact):
    """2.: the notes' ten third-order diagrams and the four inserted ones against the exact set from (HF)."""
    third = exact[('HF', 3)]
    skeletons = {d for d in third.terms if not sigma_insertion(d)}
    ten = {from_notes(*term) for term in NOTES_TEN.values()}
    four = {from_notes(*term, local=name.startswith('Hartree')) for name, term in NOTES_FOUR.items()}
    return check(len(ten) == 10 and ten == skeletons and four == set(third.terms) - skeletons,
                 "2. the notes' ten are the skeletons at v^3, the other four the inserted Hartree and Fock diagrams",
                 f'{len(ten)} distinct, = skeletons {ten == skeletons}, four {four == set(third.terms) - skeletons}')


def relabelled(d, rng):
    """d with its points renumbered at random, before canonicalization."""
    n, slots, lines, vs = d
    perm = list(range(n))
    rng.shuffle(perm)
    return (n, tuple(perm[s] for s in slots), [(perm[h], perm[t], k) for h, t, k in lines],
            [(perm[a], perm[b]) for a, b in vs])


def check_canonical(exact):
    """3.: the canonical form does not depend on how the points are numbered."""
    rng = random.Random(20261210)
    trials = same = 0
    for start in ('HF', 'H'):
        for d in exact[(start, 5)].terms:
            for _ in range(RELABELLINGS):
                trials += 1
                same += canonical(*relabelled(d, rng)) == d
    return check(same == trials, '3. the canonical form under relabelling', f'{same} of {trials}')


def counts_equal(got, scheme, start, order, lag=True):
    return all([[S.count(k, ell) for k in range(1, order + 1)] for S in got]
               == [row[1:] for row in kappa_series(scheme, start, 3, order=order, loop_weight=ell, lag=lag)]
               for ell in ELLS)


def nested(inner, outer):
    """Whether every cycle's set of `inner` lies inside that of `outer`."""
    return all(set(a.terms) <= set(b.terms) for a, b in zip(inner, outer))


def check_loop(exact):
    """4.: every scheme on the symbolic backend against zero_d, the exact sets and each other."""
    ok = True
    for start in ('HF', 'H'):
        sets = {}
        for scheme, lag in RUNS:
            got = diagram_sets(scheme, start, 3, 4, lag)
            sets[(scheme, lag)] = got
            counts = counts_equal(got, scheme, start, 4, lag)
            ones = all(c == 1 for S in got for c in S.terms.values())
            inside = all(d in exact[(start, len(d[3]))].terms for S in got for d in S.terms)
            through = [max([0] + [k for k in range(1, 5) if all(S.at_order(j) == exact[(start, j)]
                                                               for j in range(1, k + 1))]) for S in got]
            name = f"{scheme}{'' if lag else ' lag=False'} from ({start})"
            ok &= check(counts and ones and inside and through == EXACT_THROUGH[start], f'4. {name}',
                        f'counts at ell=1 {[S.count(4, 1) for S in got]} at v^4, zero_d at six ells {counts}, '
                        f'every c_d = 1 {ones}, in the exact set {inside}, exact through {through}')
        cb = all(a == b for a, b in zip(sets[('cb_gw', True)], sets[('cb_il', True)]))
        ok &= check(cb, f'4. cycle-based Gamma/W and I/L give the same sets from ({start})')
        lag = all(a == b for a, b in zip(sets[('sg_gw', False)], sets[('sg_il', True)]))
        ok &= check(lag, f"4. SG-Gamma/W with lag=False gives SG-I/L's sets from ({start})")
        inner = nested(sets[('sg_il', True)], sets[('sg_gw', True)])
        outer = nested(sets[('sg_gw', True)], sets[('cb_gw', True)])
        ok &= check(inner and outer, f"4. SG-I/L's sets inside SG-Gamma/W's inside the cycle-based ones, ({start})",
                    f'SG-I/L in SG-Gamma/W {inner}, SG-Gamma/W in cycle-based {outer}')
    return ok


def check_fifth_order(exact):
    """5.: the SG schemes' cycle 3 at v^5 against zero_d, the exact set and each other."""
    ok, found = True, []
    for start in ('HF', 'H'):
        sets = {}
        for scheme in ('sg_il', 'sg_gw'):
            got = diagram_sets(scheme, start, 3, 5)
            sets[scheme] = got
            ok &= counts_equal(got, scheme, start, 5)
            ok &= all(c == 1 for S in got for c in S.terms.values())
            ok &= all(d in exact[(start, len(d[3]))].terms for S in got for d in S.terms)
            found.append(f'{scheme} ({start}) {got[2].count(5, 1)}')
        ok &= nested(sets['sg_il'], sets['sg_gw'])
    return check(ok, '5. SG cycle 3 at v^5 equals zero_d at six ells, in the exact set, SG-I/L inside SG-Gamma/W',
                 ', '.join(found))


def zero_d_kernel_counts(route, start, depth, line, ell, order):
    """The counts of the kernels K_1 .. K_depth on the zero-dimensional backend at v^1 .. v^order."""
    out = []
    for q in kernels_of(ZeroDBackend(ell, 0, order, depth), route, start, depth, line):
        row = [Fraction(c) for c in q.series()]
        if any(c.denominator != 1 for c in row) or row[0] != 0:
            raise ArithmeticError(f'a kernel count that is not an integer series from v^1: {row}')
        out.append([int(c) for c in row[1:]])
    return out


def check_kernels(exact):
    """6.: the kernels of the level functionals against zero_d, the exact kernels, and the SG schemes' cycle 2."""
    ok = True
    for route in ('gw', 'il'):
        for start in ('HF', 'H'):
            for line in ('start', 'cycle'):
                where = 'exact' if line == 'cycle' else 'start'
                kernels = {k: kernel_diagrams(k, start, route == 'il', where, exact[(start, k)]) for k in range(1, 5)}
                deep = all([kernels[k].count(k, ell) for k in range(1, 5)]
                           == zero_d_kernel_counts(route, start, 5, line, ell, 4)[-1] for ell in ELLS)
                got = kernel_sets(route, start, 3, 4, line)
                counts = all([[q.count(k, ell) for k in range(1, 5)] for q in got]
                             == zero_d_kernel_counts(route, start, 3, line, ell, 4) for ell in ELLS)
                ones = all(c == 1 for q in list(got) + list(kernels.values()) for c in q.terms.values())
                inside = all(d in kernels[len(d[3])].terms for q in got for d in q.terms)
                through = [max([0] + [k for k in range(1, 5) if all(q.at_order(j) == kernels[j]
                                                                   for j in range(1, k + 1))]) for q in got]
                ok &= check(deep and counts and ones and inside and through == KERNEL_THROUGH[start],
                            f'6. {route} kernels from ({start}) at the {line} line',
                            f'exact kernel sizes {[len(kernels[k]) for k in range(1, 5)]} = zero_d K_5 {deep}, '
                            f'K_3 sizes {[len(got[2].at_order(k)) for k in range(1, 5)]}, zero_d at six ells {counts}, '
                            f'every c_d = 1 {ones}, in the exact kernel {inside}, exact through {through}')
    alg = SymbolicBackend(4)
    for start in ('HF', 'H'):
        hist = run_cycles(alg, 'sg_il', start, 2)
        il = alg.along_map(hist.sigmas[1], hist.l1) == alg.apply_kernel(kernel_sets('il', start, 2, 4)[1], hist.l1)
        hist = run_cycles(alg, 'sg_gw', start, 2)
        gw = hist.vertices[2] == alg.bare + alg.apply_kernel(kernel_sets('gw', start, 2, 4)[1], hist.legs)
        ok &= check(il and gw, f"6. the SG schemes' cycle 2 applies K_2 at the start line once, ({start})",
                    f'SG-I/L {il}, SG-Gamma/W {gw}')
    return ok


def refused(f, kind=ValueError):
    try:
        f()
    except kind:
        return True
    return False


def check_refusals():
    """7.: the refusals."""
    alg = SymbolicBackend(2)
    seeded = alg.line0 + alg.probe
    nonlocal_h = Sum.of(canonical(3, (0, 1, 2), ((0, 2, LINE), (2, 1, LINE)), ()))
    cases = {
        'order 0': lambda: SymbolicBackend(0),
        'order True': lambda: SymbolicBackend(True),
        'eps_order 0': lambda: SymbolicBackend(2, eps_order=0),
        'along_map of a probe': lambda: alg.along_map(seeded, alg.vertex_legs(alg.line0, alg.bare)),
        'along_map of three slots': lambda: alg.along_map(alg.bare, alg.vertex_legs(alg.line0, alg.bare)),
        'non-local lam_h': lambda: alg.sg_vertex(alg.vertex_legs(alg.line0, alg.bare), nonlocal_h),
        'sums of 2 and 3 slots': lambda: alg.line0 + alg.bare,
        'kernel of a vertex': lambda: alg.kernel(alg.sigma_x, alg.bare),
        'a point no slot reaches': lambda: canonical(3, (0, 1), ((0, 1, LINE),), ()),
        'two arriving lines': lambda: canonical(3, (0, 1, 2), ((0, 1, LINE), (0, 2, PROBE)), ()),
        'exact order 0': lambda: sigma_diagrams(0),
        "exact start 'X'": lambda: sigma_diagrams(2, 'X'),
        'unknown scheme': lambda: diagram_sets('gw', 'HF', 1, 2),
        'exact kernel order 0': lambda: kernel_diagrams(0),
        "exact kernel line 'cycle'": lambda: kernel_diagrams(2, 'HF', line='cycle'),
        "exact kernel start 'X'": lambda: kernel_diagrams(2, 'X'),
        "kernel route 'gw_il'": lambda: kernel_sets('gw_il', 'HF', 2, 2),
        "kernel line 'exact'": lambda: kernel_sets('gw', 'HF', 2, 2, 'exact'),
        'kernel depth 0': lambda: kernel_sets('gw', 'HF', 0, 2),
        'cycle-based cycle 3 at eps_order 1': lambda: run_cycles(SymbolicBackend(3, 1), 'cb_gw', 'HF', 3),
        'cycle-based I/L cycle 3 at eps_order 2': lambda: run_cycles(SymbolicBackend(3, 2), 'cb_il', 'H', 3),
        'K_3 at eps_order 2': lambda: kernels_of(SymbolicBackend(3, 2), 'gw', 'HF', 3),
    }
    taken = [name for name, f in cases.items() if not refused(f)]
    return check(not taken, '7. refusals', f'taken {taken}')


def run():
    t0 = time.time()
    exact = exact_sets()
    ok = True
    for f in (check_exact, check_notes, check_canonical, check_loop, check_fifth_order, check_kernels):
        print(f.__name__)
        ok &= f(exact)
    print(check_refusals.__name__)
    ok &= check_refusals()
    print(f'{time.time() - t0:.1f} s')
    print('ALL PASSED' if ok else 'FAILURES DETECTED')
    return ok


def test_hedin_closed_forms_diagrams():
    assert run()


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
