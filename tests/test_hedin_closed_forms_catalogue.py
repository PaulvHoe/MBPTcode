"""Closed forms of the Hedin cycles, milestone 3, step 4: the catalogue of the diagram sets
(`closed_forms.diagrams.catalogue`) and the drawings of its diagrams (`closed_forms.diagrams.render`).

A diagram is a graph of points, lines of the start line G^(0) and bare interaction lines v, with the slots of the
object it belongs to (`closed_forms.diagrams.graph`). Sigma^(n) is the self-energy of cycle n and Sigma^(0) the
start's, a skeleton is a self-energy diagram without a self-energy insertion, ell is the loop weight of the
zero-dimensional backend (a diagram's power of it is its number of closed loops), and K_n is the kernel of the level
functional S_(n-1) of `schemes.py`. The reversal of a self-energy diagram (`graph.reverse`) turns every line round and
swaps the slots: with real orbitals it transposes Sigma_pq(omega), and it leaves Sigma_pp(omega) as it is. The
catalogue is built through v^4 (cycles 1 to 3, kernels through v^3). The checks:

1. The identifiers: k.0001, k.0002, ... at order k, the diagrams of the exact set from (HF) first, so that they run
   without a gap, then those from (H) only, in each part the skeletons first (SKELETONS: at v^1 the Fock diagram, a
   skeleton from (H) only, from v^2 on the same in both frames). The forms
   behind the identifiers (self-energy and kernels) hash to IDENTIFIERS_SHA256, so that the identifiers in the notes
   and figures keep their meaning.
2. The sets: every scheme's set at every cycle and order through v^4 has the sizes of SIZES, every coefficient is 1,
   the sets nest (SG-I/L inside SG-Gamma/W inside the cycle-based scheme inside the exact set), and the kernels' sets
   have the sizes of KERNEL_SIZES (step 3's) and lie inside the exact kernels.
3. The differences at each cycle's first order of its own: the exact set minus the cycle-based scheme's, the
   cycle-based scheme's minus SG-Gamma/W's and SG-Gamma/W's minus SG-I/L's (DIFFERENCES), disjoint, with the union
   the exact set minus SG-I/L's. The last two have the same size and their counts as polynomials in ell differ by one
   factor ell. SG-Gamma/W's cycle 3 drops 3 of its cycle 2's diagrams at v^4 from (H), whose reversals it holds, and
   no other scheme's cycle 3 drops any.
4. Reversal: it maps the catalogue onto itself and the exact sets onto themselves, every scheme's cycle n onto
   itself below its first order of its own, and not at it, except cycle 1 from (H), which has no vertex.
5. The json form of the catalogue reads back equal, and a form that is not canonical is refused.
6. The drawings: every self-energy diagram through v^4 and every kernel diagram through v^3 is drawn with every point
   placed and apart from the others, every line and interaction line once and in its direction, and no point on a
   piece it does not belong to (`render.problems`). The TikZ code holds one draw for each line and interaction line
   and one node for each point, the same on a second call, and a document holds one picture for each item. The check
   finds a point moved onto a line, a point moved onto another and a line left out.
7. Refusals: the catalogue's orders and cycles, differences and drops outside the catalogue, an unknown start, a
   drawing of a vertex (three slots), the reversal of a kernel's diagram, and as ValueErrors (bare KeyErrors before
   the review of 2026-12-21) the lookups of an unknown start, scheme ('cb_gw' for the catalogue's 'cb'), route or
   line, and of a cycle outside the catalogue.

The catalogue through v^5 (cycle 3 at v^5, kernels through v^4, 27 s and 0.78 GB on one thread), the cycle-based I/L
route and SG-Gamma/W with lag=False against it at v^5, and its 3911 drawings are measured outside this test
(hedin_closed_forms_2026-12/m3_dev/step4: build_v5.txt, routes_v5.txt, render_check.txt).

Measured on one thread (4 s with the imports, 0.17 GB):

| check | measured |
|---|---|
| 1. identifiers | skeletons first, (HF) without a gap, forms hash as pinned |
| 2. sets through v^4 | SIZES, every c_d = 1, nested, kernels as step 3's |
| 3. differences | (HF) [10, 0, 0] at v^3, [50, 10, 10] at v^4, (H) [3, 0, 0], [9, 3, 3], [33, 36, 36], ell shift |
| 4. reversal | exact sets closed, schemes closed below their first order of their own only |
| 5. json | equal on reading back, a relabelled form refused |
| 6. drawings | 269 self-energy and 70 kernel diagrams without a problem, planted faults found |
"""
import hashlib
import json
import os
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from test_hedin_cycles_matsubara import check
from src.SingleReference.HedinCycles.closed_forms.diagrams.catalogue import (SCHEMES, build_catalogue,
                                                                              catalogue_from_json, catalogue_json,
                                                                              differences, dropped,
                                                                              first_order_of_its_own, reversal)
from src.SingleReference.HedinCycles.closed_forms.diagrams.exact import sigma_insertion
from src.SingleReference.HedinCycles.closed_forms.diagrams.graph import canonical, loops, reverse
from src.SingleReference.HedinCycles.closed_forms.diagrams.render import document, layout, problems, tikz

#: the sha256 of the forms behind the identifiers through v^4 (self-energy) and v^3 (kernels), check 1
IDENTIFIERS_SHA256 = 'a9d2e9bf5da52aedf4483c03df9d63dd268af4f1a0972d177789a9b4418fe848'
#: the skeletons at v^1 .. v^4 in each frame
SKELETONS = {'HF': [0, 2, 10, 82], 'H': [1, 2, 10, 82]}
#: the sizes of Sigma^(n) - Sigma^(0) at v^1 .. v^4: SIZES[start][scheme][n - 1], and of the exact set
SIZES = {
    'HF': {'exact': [0, 2, 14, 122],
           'sg_il': [[0, 2, 4, 8], [0, 2, 14, 52], [0, 2, 14, 122]],
           'sg_gw': [[0, 2, 4, 8], [0, 2, 14, 62], [0, 2, 14, 122]],
           'cb': [[0, 2, 4, 8], [0, 2, 14, 72], [0, 2, 14, 122]]},
    'H': {'exact': [1, 4, 26, 238],
          'sg_il': [[1, 1, 1, 1], [1, 4, 11, 27], [1, 4, 26, 133]],
          'sg_gw': [[1, 1, 1, 1], [1, 4, 14, 49], [1, 4, 26, 169]],
          'cb': [[1, 1, 1, 1], [1, 4, 17, 86], [1, 4, 26, 205]]},
}
#: the sizes of K_1 .. K_3 at v^1 .. v^3 on the Gamma/W route (step 3), KERNEL_SIZES[(start, line)][n - 1]
KERNEL_SIZES = {('HF', 'start'): [[1, 0, 0], [1, 6, 20], [1, 6, 50]],
                ('HF', 'cycle'): [[1, 0, 0], [1, 6, 20], [1, 6, 50]],
                ('H', 'start'): [[0, 0, 0], [1, 3, 5], [1, 6, 35]],
                ('H', 'cycle'): [[0, 0, 0], [1, 3, 11], [1, 6, 47]]}
#: the sizes of the three differences at each cycle's first order of its own through v^4
DIFFERENCES = {('HF', 1): [10, 0, 0], ('HF', 2): [50, 10, 10],
               ('H', 1): [3, 0, 0], ('H', 2): [9, 3, 3], ('H', 3): [33, 36, 36]}


def identifiers_digest(cat):
    data = catalogue_json(cat)
    names = {'self_energy': {i: e['form'] for i, e in data['self_energy'].items()},
             'kernels': {i: e['form'] for i, e in data['kernels'].items()}}
    return hashlib.sha256(json.dumps(names, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def check_identifiers(cat):
    """1.: the order of the identifiers and the pinned forms."""
    ok = True
    for k in range(1, 5):
        hf = sorted(cat.exact_ids('HF', k))
        h = sorted(cat.exact_ids('H', k))
        gapless = hf == [f'{k}.{j:04d}' for j in range(1, len(hf) + 1)] and h[:len(hf)] == hf
        first = True
        for start, ids in (('HF', hf), ('H', h)):
            m = SKELETONS[start][k - 1]
            first &= all(not sigma_insertion(cat.sigma[i]) for i in ids[:m])
            first &= all(sigma_insertion(cat.sigma[i]) for i in ids[m:])
        ok &= check(gapless and first, f'1. identifiers at v^{k}',
                    f'(HF) without a gap {gapless}, skeletons first in both frames {first}')
    digest = identifiers_digest(cat)
    ok &= check(digest == IDENTIFIERS_SHA256, '1. the forms behind the identifiers', f'sha256 {digest}')
    return ok


def check_sets(cat):
    """2.: sizes, coefficients and nesting of the sets, and the kernels."""
    ok = True
    for start in ('HF', 'H'):
        exact = [len(cat.exact_ids(start, k)) for k in range(1, 5)]
        sizes = {s: [[len(cat.ids(start, s, n, k)) for k in range(1, 5)] for n in (1, 2, 3)] for s in SCHEMES}
        ones = all(c == 1 for (st, _, _), members in cat.sigma_sets.items() if st == start for c in members.values())
        nest = all(cat.ids(start, 'sg_il', n, k) <= cat.ids(start, 'sg_gw', n, k) <= cat.ids(start, 'cb', n, k)
                   <= cat.exact_ids(start, k) for n in (1, 2, 3) for k in range(1, 5))
        ok &= check(exact == SIZES[start]['exact'] and all(sizes[s] == SIZES[start][s] for s in SCHEMES)
                    and ones and nest, f'2. the sets from ({start})',
                    f'exact {exact}, cycle 3 {[sizes[s][2] for s in SCHEMES]}, every c_d = 1 {ones}, nested {nest}')
    for (start, line), want in KERNEL_SIZES.items():
        where = 'start' if line == 'start' else 'exact'
        got, inside, ones = [], True, True
        for n in (1, 2, 3):
            members = cat.kernel_sets[('gw', start, line, n)]
            got.append([sum(1 for i in members if len(cat.kernels[i][3]) == k) for k in range(1, 4)])
            inside &= set(members) <= cat.exact_kernels[('gw', start, where)]
            ones &= all(c == 1 for c in members.values())
        ok &= check(got == want and inside and ones, f'2. K_1 .. K_3 from ({start}) at the {line} line',
                    f'sizes {got}, in the exact kernel {inside}, every c_d = 1 {ones}')
    return ok


def ell_counts(cat, ids):
    return dict(sorted(Counter(loops(cat.sigma[i]) for i in ids).items()))


def check_differences(cat):
    """3.: the differences at the first orders of their own, and SG-Gamma/W's drops."""
    ok = True
    rev = reversal(cat)
    for (start, n), want in DIFFERENCES.items():
        k = first_order_of_its_own(start, n)
        pieces = differences(cat, start, n)
        union = set().union(*map(set, pieces))
        disjoint = sum(map(len, pieces)) == len(union)
        whole = union == cat.exact_ids(start, k) - cat.ids(start, 'sg_il', n, k)
        shifted = {m + 1: c for m, c in ell_counts(cat, pieces[1]).items()} == ell_counts(cat, pieces[2])
        ok &= check([len(p) for p in pieces] == want and disjoint and whole and shifted,
                    f'3. differences from ({start}), cycle {n} at v^{k}',
                    f'sizes {[len(p) for p in pieces]}, disjoint {disjoint}, union = exact - SG-I/L {whole}, '
                    f'ell counts {ell_counts(cat, pieces[1])} and {ell_counts(cat, pieces[2])}')
    drops = {(start, scheme, n, k): dropped(cat, start, scheme, n, k)
             for start in ('HF', 'H') for scheme in SCHEMES for n in (1, 2) for k in range(1, 5)}
    found = {key: len(v) for key, v in drops.items() if v}
    back = all(rev[i] in cat.sigma_sets[('H', 'sg_gw', 3)] for i in drops[('H', 'sg_gw', 2, 4)])
    ok &= check(found == {('H', 'sg_gw', 2, 4): 3} and back, "3. SG-Gamma/W's cycle 3 drops 3 of cycle 2's",
                f'drops {found}, their reversals in cycle 3 {back}')
    return ok


def check_reversal(cat):
    """4.: reversal on the catalogue and the sets."""
    rev = reversal(cat)
    ok = check(all(rev[rev[i]] == i for i in rev) and all(reverse(reverse(d)) == d for d in cat.sigma.values()),
               '4. reversal maps the catalogue onto itself, twice the identity')
    for start in ('HF', 'H'):
        exact = all(rev[i] in cat.exact_sets[start] for i in cat.exact_sets[start])
        rows = {}
        for scheme in SCHEMES:
            for n in (1, 2, 3):
                members = cat.sigma_sets[(start, scheme, n)]
                rows[(scheme, n)] = [k for k in range(1, 5)
                                     if any(rev[i] not in members for i in cat.ids(start, scheme, n, k))]
        want = {(scheme, n): [k for k in range(first_order_of_its_own(start, n), 5)
                              if not (start == 'H' and n == 1)] for scheme in SCHEMES for n in (1, 2, 3)}
        ok &= check(exact and rows == want, f'4. reversal from ({start})',
                    f'exact set closed {exact}, orders not closed {rows}')
    return ok


def check_json(cat):
    """5.: the json form reads back equal, a non-canonical form is refused."""
    text = json.dumps(catalogue_json(cat), sort_keys=True)
    back = catalogue_from_json(json.loads(text))
    same = all(getattr(back, a) == getattr(cat, a) for a in ('order', 'kernel_order', 'cycles', 'sigma', 'kernels',
                                                             'sigma_sets', 'exact_sets', 'kernel_sets',
                                                             'exact_kernels'))
    data = json.loads(text)
    form = data['self_energy']['2.0001']['form']
    last = form['points'] - 1
    swap = {0: last, last: 0}
    form['slots'] = [swap.get(p, p) for p in form['slots']]
    form['lines'] = [[swap.get(p, p) for p in line] for line in form['lines']]
    form['interactions'] = [[swap.get(p, p) for p in v] for v in form['interactions']]
    try:
        catalogue_from_json(data)
        refused = False
    except ValueError:
        refused = True
    return check(same and refused, '5. json', f'read back equal {same}, a relabelled form refused {refused}')


def check_drawings(cat):
    """6.: every drawing through v^4 (kernels v^3) without a problem, the TikZ code, planted faults."""
    ok = True
    for name, table in (('self-energy', cat.sigma), ('kernel', cat.kernels)):
        bad = [i for i, d in sorted(table.items()) if problems(d)]
        ok &= check(not bad, f'6. drawings of the {name} diagrams', f'{len(table)} drawn, with problems {bad[:5]}')
    counts_ok = True
    for i in ('3.0005', '3.0014', '4.0030', 'K1.0002', 'K2.0004', 'K3.0021'):
        d = cat.sigma.get(i) or cat.kernels[i]
        code = tikz(d)
        lines = code.count(r'\draw[fermion]') + code.count(r'\draw[removed]')
        counts_ok &= (lines == len(d[2]) + (len(d[1]) == 4) and code.count(r'\draw[interaction]') == len(d[3])
                      and code.count(r'\node[point]') == d[0] and code == tikz(d)
                      and code.count(r'\draw[removed]') == (len(d[1]) == 4))
    text = document('t', [('a', 'b', [('3.0005', cat.sigma['3.0005']), ('K2.0004', cat.kernels['K2.0004'])]),
                          ('c', 'd', [('3.0014', cat.sigma['3.0014'])], 2)])
    whole = (text.count(r'\begin{tikzpicture}') == 3 and text.count(r'\subsection*{c}') == 1
             and text.rstrip().endswith(r'\end{document}'))
    ok &= check(counts_ok and whole, '6. TikZ code', f'draws and nodes counted {counts_ok}, document {whole}')
    d = cat.sigma['3.0005']
    dr = layout(d)
    a, b = next((a, b) for a, b in dr.vs if (a, b) not in dr.bows)
    p = next(q for q in range(d[0]) if q not in (a, b))
    moved = layout(d)
    moved.pos[p] = ((dr.pos[a][0] + dr.pos[b][0]) / 2, (dr.pos[a][1] + dr.pos[b][1]) / 2)
    onto = layout(d)
    onto.pos[p] = (onto.pos[a][0] + 0.01, onto.pos[a][1])
    missing = layout(d)
    missing.lines = missing.lines[1:]
    found = [problems(d, x) for x in (moved, onto, missing)]
    planted = (any('straight piece' in f for f in found[0]) and any('apart' in f for f in found[1])
               and any('lines drawn' in f for f in found[2]))
    ok &= check(planted, '6. planted faults found',
                f'a point on a line, onto another, a line left out: {[len(f) for f in found]}')
    return ok


def refused(f, kind=ValueError):
    try:
        f()
    except kind:
        return True
    return False


def check_refusals(cat):
    """7.: what is refused."""
    vertex = canonical(1, (0, 0, 0), (), ())
    cases = {
        'order 0': lambda: build_catalogue(0, 1, 1),
        'kernel_order above order': lambda: build_catalogue(2, 3, 1),
        'cycles True': lambda: build_catalogue(2, 1, True),
        'differences at cycle 4': lambda: differences(cat, 'HF', 4, 4),
        'differences at v^5': lambda: differences(cat, 'HF', 3),
        'drops from cycle 3': lambda: dropped(cat, 'HF', 'sg_gw', 3, 4),
        "start 'X'": lambda: first_order_of_its_own('X', 1),
        'cycle 0': lambda: first_order_of_its_own('HF', 0),
        'drawing of a vertex': lambda: layout(vertex),
        "reversal of a kernel's diagram": lambda: reverse(cat.kernels['K2.0001']),
        "ids of 'cb_gw'": lambda: cat.ids('HF', 'cb_gw', 1, 3),
        "drops of 'cb_gw'": lambda: dropped(cat, 'HF', 'cb_gw', 1, 3),
        "differences from 'X' at v^3": lambda: differences(cat, 'X', 1, 3),
        "exact ids from 'X'": lambda: cat.exact_ids('X', 3),
        'ids at cycle 4': lambda: cat.ids('HF', 'sg_il', 4, 3),
        "sum from 'X'": lambda: cat.as_sum('X', 'sg_il', 1),
        "kernel of route 'cb'": lambda: cat.kernel_sum('cb', 'HF', 'start', 1),
        "kernel at line 'exact'": lambda: cat.kernel_sum('gw', 'HF', 'exact', 1),
        'kernel K_4': lambda: cat.kernel_sum('gw', 'HF', 'start', 4),
    }
    taken = [name for name, f in cases.items() if not refused(f)]
    return check(not taken, '7. refusals', f'taken {taken}')


def run():
    t0 = time.time()
    cat = build_catalogue(4, 3, 3)
    print(f'catalogue through v^4 built in {time.time() - t0:.1f} s')
    ok = True
    for f in (check_identifiers, check_sets, check_differences, check_reversal, check_json, check_drawings,
              check_refusals):
        print(f.__name__)
        ok &= f(cat)
    print(f'{time.time() - t0:.1f} s')
    print('ALL PASSED' if ok else 'FAILURES DETECTED')
    return ok


def test_hedin_closed_forms_catalogue():
    assert run()


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
