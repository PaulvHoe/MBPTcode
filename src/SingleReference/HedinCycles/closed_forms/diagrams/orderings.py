"""The value of a self-energy diagram on the start line at T = 0, by time orderings (milestone 3, step 5, the second
code path of E2's evaluator).

Symbols and conventions as in `evaluator`: Sigma_pq(z) in the start's orbitals at complex frequencies z (absolute
energies), the start's levels eps_p, its nocc occupied orbitals (the lowest) and its integrals (pq|rs), a diagram
with n interaction lines (its vertices, one time each) and F closed loops, the factor (-1)^n (-s)^F and the numerator
of `evaluator.Structure`.

At T = 0 the n times run over the whole real axis. The vertex V2 of slot 2 is fixed at 0, and each of the n! orders
of all n vertices is a region of the n - 1 free times. In an order a line whose head's vertex comes after its tail's
runs forward and is an empty orbital, with the factor -1 (G^(0)_p(tau > 0) = -exp(-x_p tau) for an empty p, x_p =
eps_p - mu), a line that runs backward is an occupied orbital with the factor +1 (G^(0)_p(tau < 0) = exp(-x_p tau)),
and a line at equal time is an occupied orbital, G^(0)_p(0^-) = 1. Between consecutive times (n - 1 gaps) the state
holds the lines that cross the gap, with the energy E_k = sum_forward eps_p - sum_backward eps_p, and the integral over
the gap's length gives 1 / E_k (E_k > 0, a gap holds as many forward as backward lines and every forward level lies
above every backward one). The gaps between V2 and the vertex V1 of slot 1 carry the Fourier factor of Sigma's time
difference instead: 1 / (E_k - z) if V1 comes later (a state of one electron more, one forward line more) and
1 / (E_k + z) if it comes earlier (one electron less, one backward line more), which continues i nu + mu -> z. Where V1
is V2, Sigma is static. The orders with the same lines forward and backward share their orbital blocks and are summed
before the contraction with the numerator.

This path keeps every line on its occupied or empty block and has no coincident poles: every denominator is a positive
excitation energy or z minus a pole of Sigma. It shares with `evaluator` the reading of the graph (`Structure`) alone,
and differs from it in the orders (all n! here, (n - 1)! there with V2 first and the wrapped ones carried by the
thermal factors), the weights and the external frequency. The two meet at large beta, where the evaluator's thermal
terms fall as exp(-beta gap / 2) (gap the start's HOMO-LUMO gap).
"""
import itertools

import numpy as np

from src.SingleReference.HedinCycles.closed_forms.diagrams.evaluator import (LETTERS, Structure, frequencies,
                                                                             refuse_static, terms_of)


def _linear_ordering(S, order, levels, nocc, z):
    """(directions, time factor) of one order of all n vertices: the directions 'f', 'b' or 'e' per line and an
    array (frequencies,) + the lines' blocks (empty orbitals for 'f', occupied for 'b' and 'e')."""
    n, L = S.order, len(S.lines)
    pos = {v: i for i, v in enumerate(order)}
    directions = tuple('e' if head == tail else ('f' if pos[head] > pos[tail] else 'b') for head, tail in S.lines)
    blocks = [levels[nocc:] if way == 'f' else levels[:nocc] for way in directions]
    level = [blk.reshape([-1 if i == l else 1 for i in range(L)]) for l, blk in enumerate(blocks)]
    cut = [0.0] * (n - 1)
    for l, ((head, tail), way) in enumerate(zip(S.lines, directions)):
        if way == 'e':
            continue
        lo, hi = sorted((pos[head], pos[tail]))
        for k in range(lo, hi):
            cut[k] = cut[k] + (level[l] if way == 'f' else -level[l])
    p1, p2 = pos[S.v1], pos[S.v2]
    w = z.reshape((-1,) + (1,) * L)
    factor = (-1.0) ** directions.count('f') * np.ones((len(z),) + (1,) * L, dtype=complex)
    for k in range(n - 1):
        if p2 <= k < p1:
            factor = factor / (cut[k] - w)
        elif p1 <= k < p2:
            factor = factor / (cut[k] + w)
        else:
            factor = factor / cut[k]
    shape = (len(z),) + tuple(len(b) for b in blocks)
    return directions, np.broadcast_to(factor, shape)


def sigma(d, start, z, eri=None):
    """Sigma_pq(z) of one self-energy diagram d on the start line at T = 0: an array (len(z), N, N) at the complex
    frequencies z (absolute energies). eri as in evaluator.sigma (the start's full integrals by default)."""
    refuse_static(start)
    S = Structure(d)
    z = frequencies(z)
    levels, nocc = np.asarray(start.e, dtype=float), start.nocc
    eri = start.eri(hf=True) if eri is None else np.asarray(eri)
    occupied, empty = np.arange(nocc), np.arange(nocc, len(levels))
    every = np.arange(len(levels))
    groups = {}
    for order in itertools.permutations(range(S.order)):
        directions, factor = _linear_ordering(S, order, levels, nocc, z)
        groups[directions] = groups.get(directions, 0) + factor
    total = np.zeros((len(z), len(levels), len(levels)), dtype=complex)
    for directions, factor in groups.items():
        ranges = {'p': every, 'q': every}
        for l, way in enumerate(directions):
            ranges[LETTERS[l]] = empty if way == 'f' else occupied
        blocks = [eri[np.ix_(*[ranges[c] for c in four])] for four in S.numerator]
        total += S.contract(np.asarray(factor), blocks)
    return S.prefactor(start.spin) * total


def sigma_sum(diagrams, start, z, eri=None):
    """sum_d c_d Sigma_d(z) at T = 0 over a graph.Sum, a mapping from diagrams to coefficients, or an iterable of
    diagrams."""
    z = frequencies(z)
    total = np.zeros((len(z), start.N, start.N), dtype=complex)
    for d, c in terms_of(diagrams):
        total += c * sigma(d, start, z, eri)
    return total
