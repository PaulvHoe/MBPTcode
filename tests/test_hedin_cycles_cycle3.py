"""Cycle 3 of the Hedin cycles on the Matsubara axis (milestone 5, fast): stage A, the first-order tangent rules for
objects built on a vertex with a part on the vertex box, stage B, the second-order tangents along the map, stage C,
cycle 3 of the SG schemes, and the refusals and memory model of three cycles.

Cycle 3 differentiates cycle-2 objects, whose vertices (SG-Gamma/W's Gamma^(2), SG-I/L's along-map X^(2), the
cycle-based schemes' solved vertices) have a part that depends on nu on the vertex box. The self-energy of such a
vertex, -(1/beta) sum_Omega sum_Q C^Q(Omega) G(nu + Omega) X^Q(nu; Omega), and its polarizability, P(Omega) =
(1/beta) sum_nu G(nu + Omega) X(nu; Omega) G(nu) closed with the factors, then have tangents in which the perturbed
line and the perturbed coupling meet the vertex's box part, and the box part's tail beyond the box (which the
backend sums) has a tangent too. Here the vertex is held fixed (it does not depend on the leaf line), so these terms
alone are tested:

1. On the asymmetric Hubbard dimer (t = 1, U = 1, site energies 0 and 0.4) from both starts, at beta = 5 with 32
   fermion and boson frequencies and a box of 8 by 4, the level functionals S(G) = sigma_gw(G, W[G], Gamma^(2)) with
   W[G] = screen(polarizability(G, Gamma^(2))) (the Gamma/W route) and S(G) = sigma_il(G, X^(2)) (the I/L route), with
   Gamma^(2) and X^(2) the vertices of SG-Gamma/W's and SG-I/L's cycle 2 there: Kernel.apply at Omega = 0 on the
   cycle-1 line G^(1), against central finite differences of S (step 1e-5) for a Hermitian static direction (the
   line's h shifted) and a direction on the vertex box (the line's self-energy shifted there by Y(nu), Y(-nu) =
   Y(nu)^dagger).
2. The same tangents with the transfers -m filled from +m by time reversal (tangents.USE_TRANSFER_SYMMETRY) against
   those computed in full, on every transfer, to 1e-13 (measured 4.6e-16 to 1.4e-15), and the mirror taken.

Stage B (matsubara/second_order.py): at cycle 3 the SG schemes differentiate X2 = along_map(X, legs), the first-order
tangent of a cycle-1 quantity X along the legs' vertex Y, along an outer direction Z of the start line. SecondTangents
gives D^2 X [G0 Y G0, G0 Z G0] + D X [G0 (Z G0 Y + Y G0 Z + D_Z Y) G0] with exact sums of up to four propagators and the
tails of the first-order rules differentiated.

3. The exact weights: square_weights (four propagators, the third divided difference of the Fermi function) against a
   brute-force sum over 40000 fermionic frequencies, and tail_divided (one to three propagators over the tail beyond
   the boson grid, 1 / (i Omega) weighted, asymmetric ranges) through the tails beyond two ranges, whose difference is
   the finite sum between them, confluent points included (degenerate levels, equal shifts), to 1e-10 relative
   (measured 3.2e-13 and 8.1e-13). The square and triangle weights of two occupied levels 1e-6 Ha apart at beta = 5
   (one cluster, HEDIN_CONFLUENT_BETA) against a brute-force sum over 400000 frequencies, to 3e-6 (measured 5.8e-7,
   the brute force's own rounding), where differences of f taken near 1 gave weights of order 1e2. The divided
   differences of f of orders k = 1 to 3 themselves (tangents.fermi_dd2 and _dd3, second_order._dd4) against 60-digit
   decimal ones over 3000 configurations at beta = 5 and 60 (points around deep occupied levels, mu and virtual
   levels, spaced from 1e-10 / beta to 1 / beta, some moved far or to another shift), to 1e-11 beta^k (measured
   1.1e-15 beta, 3.9e-14 beta^2 and 5.8e-13 beta^3, where the code before milestone 5's review missed by up to
   2.0e-8 beta, 4.1 beta^2 and 6.2e8 beta^3, and a cluster's leading term alone at a width of 1e-3 / beta by 9.1e-4
   beta^3), and at the cluster series' worst geometry, three and four points 0.0399 / beta either side of the first
   near beta m = +-0.5 and 0.7, which the samples miss (measured 2.4e-13 beta^2 and 6.2e-12 beta^3).
4. D_Z along_map(X, legs) at the outer transfer O = 0 against fourth-order central differences of along_map(X, legs)
   rerun on the start line with h shifted by eps Z (step 2.5e-4, a complex Hermitian Z = A + A^dagger, A complex,
   which a transposed or conjugated contraction would not survive), the legs and X rebuilt there: SG-I/L
   (X = Sigma^(1), the legs L^(1)) and SG-Gamma/W (X = Sigma_xc^(1), the legs G0 Gamma^(1) G0) from both starts on the
   asymmetric dimer (spin orbitals) and on H2/STO-3G (spatial orbitals), the static part (every inner transfer of the
   boson grid) and the part on the vertex box, to 1e-8 relative (measured up to 3.0e-10: the stencil's error falls as
   the step to the fourth power, 16 times per halving, and 2.9e-12 to 3.3e-11 on the dimer).
5. At O != 0, where no finite difference reaches: with the legs' own response left out and Z = Y the second derivative
   is symmetric in its two directions and transfers, its part on the box and its static part on the box's transfers,
   for both SG schemes from both starts on the dimer, to 1e-14 (measured 1.7e-16 to 1.0e-15). SG-Gamma/W's holds to
   rounding since each perturbed coupling completes its boson sum from its own known range, as the first-order rule
   does (milestone 5's review, issue 1: its tails had read the coupling where it is not known, and it missed by 4e-4
   at m_boson = 32).

Stage C (tangents.py: the tangents of an along-map result, through SecondTangents, and of SG-Gamma/W's vertex, R7,
and a vertex tangent's part on the vertex box in the self-energy and the polarizability):

6. The tangent of Sigma^(2) along a static direction Z of the start line at O = 0, what cycle 3's along_map computes,
   against fourth-order central differences of cycles 1 and 2 rerun on the start line h0 + eps Z (step 2.5e-4, the
   Dyson lines on the shifted line), with the vertex box covering the fermion grid: SG-I/L from (H), SG-Gamma/W from
   (HF), and SG-Gamma/W without its lag (R7's Hartree feedback and the second-order density of G^(1)) from both starts,
   on the asymmetric dimer, along a complex Hermitian Z, to 1e-9 relative (measured 1.4e-12 to 2.0e-12).
7. Cycle 3's along_map of Sigma^(2) with the transfers -m filled from +m by time reversal against the one computed in
   full, SG-I/L from (H) and SG-Gamma/W from (HF), to 1e-13 (measured 5.3e-16 and 7.5e-16), with the mirror taken
   (Tangents._mirrored watched).
8. Tier 1 at cycle 3: SG-Gamma/W without its lag against SG-I/L from (H), at half filling and on the asymmetric dimer,
   to 1e-4 relative to Sigma^(3) - Sigma^(0) (measured 2.3e-5 and 3.5e-5, against cycle-3 changes Sigma^(3) -
   Sigma^(2) of 2.2e-2 and 2.1e-2 on the same scale, and 2.2e-16 and 5.4e-7 at cycle 2, where the shifted sums lose
   the frequencies near the grid's edge). It holds to the transfer box's truncation of R7, which reads Lambda at
   Omega + O, static beyond the box, and falls as the box grows.
9. Cycle 4 of the SG and the cycle-based schemes and the SG schemes' linearized options at cycle 3 are refused before
   any work, each by its own message, and the cycle-based schemes' hartree='linearized' at cycle 3, whose kernels at a
   copy of the line never reach the linearized line, passes validate (cycle 3 of the cycle-based schemes is stage
   D's, tests/test_hedin_cycles_cycle3_kernels.py).
10. The memory model of three cycles on H2/6-31G (N = 4, N_aux = 10) at Tier 2's grids until 2026-12-08: the
   second-order arrays (second_order_bytes, 0.72 GB) and, for a cycle-based scheme, the inner BSE's Krylov basis and
   nested blocks (MatsubaraBackend._inner_gmres_bytes, 0.49 GB: 61 vectors, 0.33 GB, and 0.17 GB of blocks) are
   counted, each asserted at its size (the model's totals are 40, 755 and 1248 MB for two cycles, three SG cycles and
   three cycle-based cycles), check_memory refuses three cycles by them with a message that names the second-order
   part, and a refusal leaves the model at two cycles.
11. The tails where a perturbed coupling's known range ends at w = 0 (the transfer box over the whole boson grid,
   m_vertex = m_boson): tangents.end_tails' cases (both ends sharing the two-sided tail where the range holds w = 0,
   the far side alone with its end's full share where an end lies at w = 0), the one-sided tail weights
   (backend.tail_weights and tail_divided, sides) adding up to the two-sided ones and each side's difference between
   two ranges equal to the finite sum between them, to 1e-10 (measured 9.6e-15), and SG-Gamma/W from (HF) (4 and 4)
   and cycle-based Gamma/W from (H) (2 and 2) completing three cycles, run_cycles' diagnostics included, with
   Sigma^(3) finite, where the second-order coupling's tail ran into psi's poles until its known range was clamped
   to hold w = 0 (ADA job 1264174's m_vertex = m_boson = 128 runs failed on it) and the clamped side still got half
   the far end's continuation until milestone 5's second review split the tail.

Run: python tests/test_hedin_cycles_cycle3.py (43 s on one thread), or under pytest.
"""
import os
import sys
import warnings
from decimal import Decimal, localcontext

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import numpy as np

from test_hedin_cycles_matsubara import check
from src.SingleReference.HedinCycles import run_cycles
from src.SingleReference.HedinCycles.matsubara import tangents
from src.SingleReference.HedinCycles.matsubara.backend import Line, MatsubaraBackend, ThreePoint
import copy

from pyscf import gto, scf

from src.SingleReference.HedinCycles.matsubara.grids import Grids
from src.SingleReference.HedinCycles.matsubara.second_order import SecondTangents, _dd4, square_weights, tail_divided
from src.SingleReference.HedinCycles.matsubara.systems import from_pyscf, hubbard_dimer
from src.SingleReference.HedinCycles.schemes import gw_level, il_level, start_level, validate

GRIDS = Grids(beta=5.0, n_fermion=32, n_vertex=8, m_boson=32, m_vertex=4)
#: the tangents on a vertex with a box part against central differences (step 1e-5), relative (measured 3.8e-10 to
#: 4.4e-9)
FD_TOL = 1e-8
#: the transfers -m filled from +m against those computed in full, relative (rounding: measured up to 1.4e-15)
MIRROR_TOL = 1e-13
#: the exact weights against brute-force and finite sums, relative (measured 3.2e-13 and 8.1e-13)
WEIGHT_TOL = 1e-10
#: the second-order along-map tangent at O = 0 against fourth-order central differences (step 2.5e-4), relative
#: (measured 2.9e-12 to 3.0e-10)
SECOND_FD_TOL = 1e-8
#: the second derivative against its mirror in the two directions, relative, for both SG schemes (rounding: measured
#: 1.7e-16 to 1.0e-15, SG-Gamma/W's since each perturbed coupling has its own tail, milestone 5's review issue 1)
SYMMETRY_TOL = 1e-14
#: the weights of two occupied levels 1e-6 Ha apart (beta x = -25) against a brute-force sum, relative: the brute
#: force's own rounding (terms of 1e-3 cancelling to 1e-10) limits it (measured up to 5.8e-7)
WEIGHT_NEAR_TOL = 3e-6
#: the Fermi divided differences of order k = 1 to 3 against 60-digit ones, relative to beta^k (measured up to 1.1e-15,
#: 3.9e-14 and 5.8e-13 for k = 1, 2, 3 over the samples, and 2.4e-13 and 6.2e-12 for k = 2, 3 at the cluster series'
#: worst geometry, HEDIN_CONFLUENT_BETA)
DIVIDED_TOL = 1e-11
#: cycle 3: the tangent of Sigma^(2) at O = 0 against fourth-order central differences (step 2.5e-4), relative, with
#: the vertex box covering the fermion grid (measured 1.4e-12 to 2.0e-12)
CYCLE_THREE_FD_TOL = 1e-9
#: cycle 3: SG-Gamma/W without its lag against SG-I/L, relative, at beta = 5 with m_vertex = 4 (measured 2.3e-5 at
#: half filling and 3.5e-5 off it from (H), and the bar is about three times the larger)
LAG_THREE_TOL = 1e-4
NAMES = {'sg_il': 'SG-I/L', 'sg_gw': 'SG-Gamma/W'}


def dimer():
    return hubbard_dimer(1.0, 1.0, eps=(0.0, 0.4))


def functionals(alg, start):
    """{route: S}, the level functionals on cycle 2's frequency-dependent vertices, which do not depend on the line
    S is evaluated at: the Gamma/W route on SG-Gamma/W's Gamma^(2), the I/L route on SG-I/L's X^(2)."""
    gamma2 = run_cycles(alg, 'sg_gw', start, 2).vertices[2]
    il = run_cycles(alg, 'sg_il', start, 2)
    x2 = alg.along_map(il.sigmas[1], il.l1)
    assert gamma2.dyn is not None and x2.dyn is not None

    def gw(G):
        return alg.sigma_gw(G, alg.screen(alg.polarizability(G, gamma2)), gamma2)

    def il_route(G):
        return alg.sigma_il(G, x2)
    return {'Gamma/W': gw, 'I/L': il_route}


def directions(alg, G1, rng):
    """{kind: (direction, line(s))}: a Hermitian static direction (h shifted) and one on the vertex box (the line's
    self-energy shifted there), each a ThreePoint of one source at the transfer 0, and the line shifted by s along
    it."""
    g, N, nb = alg.grids, alg.ctx.N, len(alg.grids.boson_m)
    box = slice(g.n_fermion - g.n_vertex, g.n_fermion + g.n_vertex)
    Y = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
    Y = Y + Y.conj().T
    static = np.zeros((nb, 1, N, N), dtype=complex)
    static[g.boson_index(0), 0] = Y
    Yn = rng.normal(size=(2 * g.n_vertex, N, N)) + 1j * rng.normal(size=(2 * g.n_vertex, N, N))
    Yn = Yn + np.conj(np.swapaxes(Yn[::-1], 1, 2))
    dyn = np.zeros((len(g.vertex_m), 1, 2 * g.n_vertex, N, N), dtype=complex)
    dyn[g.m_vertex, 0] = Yn

    def static_line(s):
        return Line(alg.ctx, G1.h + s * Y, G1.dyn)

    def box_line(s):
        d = G1.dyn.copy()
        d[box] += s * Yn
        return Line(alg.ctx, G1.h, d)
    return {'static': (ThreePoint(alg.ctx, False, static, None), static_line),
            'box': (ThreePoint(alg.ctx, False, None, dyn), box_line)}


def check_dynamic_vertex_tangents():
    ok = True
    g = GRIDS
    inbox = g.vertex_n + g.n_fermion
    for start in ('H', 'HF'):
        alg = MatsubaraBackend(dimer(), start, g)
        G1 = run_cycles(alg, 'sg_il', start, 1).lines[1]
        rng = np.random.default_rng(11)
        dirs = directions(alg, G1, rng)
        for route, S in functionals(alg, start).items():
            K = alg.kernel(S, G1)
            for kind, (direction, line) in dirs.items():
                tan = K.apply(direction)
                eta = 1e-5
                fd = (S(line(eta)).at_grid() - S(line(-eta)).at_grid())[inbox] / (2 * eta)
                ours = (0 if tan.static is None else tan.static[g.boson_index(0), 0][None]) + tan.dyn[g.m_vertex, 0]
                err = np.abs(ours - fd).max() / np.abs(fd).max()
                ok &= check(err < FD_TOL, f'({start}) {route} route on a vertex with a box part, {kind} direction: the '
                            f'tangent against finite differences', f'{err:.1e} relative')
    return ok


def check_mirror():
    """The transfers -m filled from +m against those computed in full, for a direction that keeps time reversal (a
    real symmetric one on every transfer), and the mirror taken."""
    g = GRIDS
    ok = True
    for start in ('H', 'HF'):
        alg = MatsubaraBackend(dimer(), start, g)
        G1 = run_cycles(alg, 'sg_il', start, 1).lines[1]
        N, nb = alg.ctx.N, len(g.boson_m)
        Y = np.random.default_rng(5).normal(size=(N, N))
        static = np.broadcast_to(Y + Y.T, (nb, 1, N, N)).astype(complex)
        direction = ThreePoint(alg.ctx, False, static, None)
        for route, S in functionals(alg, start).items():
            K = alg.kernel(S, G1)
            saved = tangents.USE_TRANSFER_SYMMETRY
            taken = []
            spy = tangents.Tangents._mirrored
            try:
                def recording(self, *args):
                    taken.append(spy(self, *args))
                    return taken[-1]
                tangents.Tangents._mirrored = recording
                filled = K.apply(direction)
                tangents.USE_TRANSFER_SYMMETRY = False
                computed = K.apply(direction)
            finally:
                tangents.USE_TRANSFER_SYMMETRY = saved
                tangents.Tangents._mirrored = spy
            err = max(np.abs(filled.dyn - computed.dyn).max() / np.abs(computed.dyn).max(),
                      0.0 if filled.static is None else
                      np.abs(filled.static - computed.static).max() / max(np.abs(computed.static).max(), 1e-300))
            ok &= check(err < MIRROR_TOL and any(taken), f'({start}) {route} route on a vertex with a box part: the '
                        'transfers -m filled from +m equal those computed in full', f'{err:.1e} relative, mirror '
                        f'taken {sum(taken)} of {len(taken)} times')
    return ok


def check_weights():
    """square_weights and tail_divided against brute-force sums, confluent points included."""
    alg = MatsubaraBackend(dimer(), 'HF', GRIDS)
    line, g = alg.line0, GRIDS
    x, beta = line.x, g.beta
    nu = (2 * np.arange(-20000, 20000) + 1) * np.pi / beta
    worst = 0.0
    for shifts in ((3, 1, -2, 0), (0, 0, 0, 0), (2, 2, 0, 0), (1, 0, 1, 0)):
        Q = square_weights(line, [np.array([s]) for s in shifts])[0]
        props = [1.0 / (1j * (nu[:, None] + 2 * np.pi * s / beta) - x[None, :]) for s in shifts]
        brute = np.einsum('na,nb,nc,nd->abcd', *props) / beta
        worst = max(worst, np.abs(Q - brute).max() / np.abs(brute).max())
    ok = check(worst < WEIGHT_TOL, 'square_weights (four propagators) against a brute-force sum, confluent points '
               'included', f'{worst:.1e} relative')
    # the tail beyond (M, L) minus the tail beyond (M2, L2) is the finite sum between them, with no truncation
    (M, L), (M2, L2) = (6, 9), (3000, 2000)
    m = np.concatenate([np.arange(M + 1, M2 + 1), -np.arange(L + 1, L2 + 1)])
    iw = 2j * np.pi * m / beta
    z = [0.3 - 0.7j, 1.1 + 0.2j, 0.3 - 0.7j, -0.4 + 2.1j]
    worst = 0.0
    for pts in ([z[0]], [z[0], z[1]], [z[0], z[2]], [z[0], z[1], z[3]], [z[0], z[2], z[1]], [z[0], z[2], z[0]]):
        ours = complex(tail_divided([np.array(p) for p in pts], beta, M, L)
                       - tail_divided([np.array(p) for p in pts], beta, M2, L2))
        brute = np.sum(np.prod([1.0 / (iw + p) for p in pts], axis=0) / iw) / beta
        worst = max(worst, abs(ours - brute) / abs(brute))
    ok &= check(worst < WEIGHT_TOL, 'tail_divided (one to three propagators over the tail, asymmetric ranges): '
                      'the tails beyond two ranges differ by the finite sum between them, confluent points included',
                f'{worst:.1e} relative')
    # two occupied levels 1e-6 Ha apart (beta x = -25): one cluster, the derivatives at its mean (HEDIN_CONFLUENT_BETA)
    near = Line(alg.ctx, np.diag(np.array([-5.0, -5.0 + 1e-6, 1.0, 2.0]) + alg.ctx.mu))
    nu = (2 * np.arange(-200000, 200000) + 1) * np.pi / beta
    sub = [0, 1]
    worst = 0.0
    for shifts in ((0, 0, 0, 0), (1, 0, 1, 0), (2, 1, 0, 0)):
        Q = square_weights(near, [np.array([s]) for s in shifts])[0][np.ix_(sub, sub, sub, sub)]
        props = [1.0 / (1j * (nu[:, None] + 2 * np.pi * s / beta) - near.x[None, sub]) for s in shifts]
        brute = np.einsum('na,nb,nc,nd->abcd', *props) / beta
        worst = max(worst, np.abs(Q - brute).max() / np.abs(brute).max())
    T = tangents.triangle_weights(near, [np.array([0])] * 3)[0][np.ix_(sub, sub, sub)]
    brute = np.einsum('na,nb,nc->abc', *[1.0 / (1j * nu[:, None] - near.x[None, sub])] * 3) / beta
    worst = max(worst, np.abs(T - brute).max() / np.abs(brute).max())
    ok &= check(worst < WEIGHT_NEAR_TOL, 'square and triangle weights of two occupied levels 1e-6 Ha apart '
                '(beta x = -25) against a brute-force sum', f'{worst:.1e} relative')
    # the divided differences themselves against 60-digit ones, clusters and the recursion across their border
    differences = {1: tangents.fermi_dd2, 2: tangents._dd3, 3: _dd4}
    worst = {1: 0.0, 2: 0.0, 3: 0.0}
    for b in (5.0, 60.0):
        for xs, shifts in divided_configurations(b, np.random.default_rng(7), 1500):
            k = len(xs) - 1
            zs = xs - 2j * np.pi * shifts / b
            args = [v for x, z in zip(xs, zs) for v in (np.array(x), np.array(z))]
            err = abs(complex(differences[k](*args, b)) - fermi_divided_reference(xs, shifts, b)) / b ** k
            worst[k] = max(worst[k], err if np.isfinite(err) else np.inf)
    ok &= check(max(worst.values()) < DIVIDED_TOL, 'the Fermi divided differences of orders 1 to 3 against 60-digit '
                'ones (3000 configurations at beta = 5 and 60, spacings 1e-10 to 1 over beta)',
                f'{worst[1]:.1e} beta, {worst[2]:.1e} beta^2, {worst[3]:.1e} beta^3')
    # the cluster series' worst geometry: three or four points are one cluster when all lie within the width of the
    # first, so they can span twice the width, the first point in the middle, near beta m = +-0.5 where f's eighth
    # derivative (the first one the series leaves out) is largest
    edge = {}
    for b in (5.0, 60.0):
        w = 0.0399 / b
        for centre in (-0.5, 0.5, 0.7):
            m0 = centre / b
            for xs in (np.array([m0, m0 + w, m0 - w]), np.array([m0, m0 + w, m0 - w, m0 + 0.999 * w])):
                k = len(xs) - 1
                shifts = np.zeros(k + 1, dtype=int)
                args = [v for x in xs for v in (np.array(x), np.array(x + 0j))]
                err = abs(complex(differences[k](*args, b)) - fermi_divided_reference(xs, shifts, b)) / b ** k
                edge[k] = max(edge.get(k, 0.0), err if np.isfinite(err) else np.inf)
    return ok & check(max(edge.values()) < DIVIDED_TOL, 'the same at the cluster series\' worst geometry (points '
                      '0.0399 / beta either side of the first, near beta m = +-0.5)',
                      f'{edge[2]:.1e} beta^2, {edge[3]:.1e} beta^3')


def fermi_divided_reference(xs, shifts, beta, digits=60):
    """f[z_0, ..., z_k] at z = x - 2 pi i s / beta with the values f(x) (f is periodic in 2 pi i / beta), by the
    recursion in `digits`-digit decimals, the complex numbers as (real, imaginary) pairs."""
    with localcontext() as context:
        context.prec = digits
        b = Decimal(beta)
        pi = Decimal('3.14159265358979323846264338327950288419716939937510582097494459230781640628620899863')
        values = [(1 / ((b * Decimal(float(x))).exp() + 1), Decimal(0)) for x in xs]
        nodes = [(Decimal(float(x)), -2 * pi * int(n) / b) for x, n in zip(xs, shifts)]
        for level in range(1, len(xs)):
            step = []
            for i in range(len(values) - 1):
                re, im = values[i][0] - values[i + 1][0], values[i][1] - values[i + 1][1]
                dr, di = nodes[i][0] - nodes[i + level][0], nodes[i][1] - nodes[i + level][1]
                size = dr * dr + di * di
                step.append(((re * dr + im * di) / size, (im * dr - re * di) / size))
            values = step
        return complex(float(values[0][0]), float(values[0][1]))


def divided_configurations(beta, rng, count):
    """(levels, shifts) of `count` divided differences of order 1 to 3: points around deep occupied levels, mu and
    virtual levels, spaced from 1e-10 / beta to 1 / beta, about 30 % of them with one point moved by a normal of width
    3 / beta and about 30 % with one point at another shift."""
    out = []
    for _ in range(count):
        k = int(rng.integers(1, 4))
        centre = rng.choice([-30.0, -8.0, -1.0, 0.0, 0.7, 6.0, 25.0]) / beta
        xs = centre + 10.0 ** rng.uniform(-10, 0) / beta * rng.normal(size=k + 1)
        if rng.uniform() < 0.3:
            xs[rng.integers(0, k + 1)] += 3 * rng.normal() / beta
        shifts = np.zeros(k + 1, dtype=int)
        if rng.uniform() < 0.3:
            shifts[rng.integers(0, k + 1)] = rng.integers(1, 3)
        out.append((xs, shifts))
    return out


def cycle_two_pieces(alg, scheme, start):
    """X and the legs of the SG schemes' cycle-2 along_map at the backend's start line: SG-I/L Sigma^(1) and L^(1),
    SG-Gamma/W Sigma_xc^(1) and G0 Gamma^(1) G0."""
    S0, L = start_level(alg, start), alg.line0
    if scheme == 'sg_il':
        return (alg.sigma_h(L) + il_level(alg, S0)(L),
                alg.solve_l(L, alg.kernel(lambda G: alg.sigma_h(G) + S0(G), L)))
    return gw_level(alg, S0)(L), alg.vertex_legs(L, alg.solve_vertex(L, alg.kernel(S0, L)))


def shifted(alg, H):
    """The backend with its start line's h shifted by H (Hermitian), every cycle-1 object rebuilt on it."""
    out = copy.copy(alg)
    out.line0 = Line(alg.ctx, np.diag(alg.e) + H, recipe=('line0',))
    return out


def h2_spatial():
    mf = scf.RHF(gto.M(atom='H 0 0 0; H 0 0 0.74', basis='sto-3g', verbose=0)).run(conv_tol=1e-12)
    return from_pyscf(mf, 'H2/STO-3G', spin_adapted=True)


def check_second_order_fd():
    ok = True
    g = GRIDS
    k0 = g.m_vertex                                  # the outer transfer O = 0
    eta = 2.5e-4
    for name, system in (('dimer', dimer()), ('H2/STO-3G', h2_spatial())):
        for start in ('H', 'HF'):
            alg = MatsubaraBackend(system, start, g)
            N, nb = alg.ctx.N, len(g.boson_m)
            rng = np.random.default_rng(2)
            Z = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
            Z = Z + Z.conj().T                           # Hermitian but not symmetric: a transposed Z would show
            static = np.zeros((nb, 1, N, N), dtype=complex)
            static[g.boson_index(0), 0] = Z
            outer = ThreePoint(alg.ctx, False, static)
            for scheme in ('sg_il', 'sg_gw'):
                X, legs = cycle_two_pieces(alg, scheme, start)
                ours = SecondTangents(alg, legs, outer).along_map(X, ks=[k0])[k0]
                runs = {}
                for s in (eta, -eta, 2 * eta, -2 * eta):
                    a = shifted(alg, s * Z)
                    runs[s] = a.along_map(*cycle_two_pieces(a, scheme, start))
                errs = []
                for part, mine in zip(('static', 'dyn'), ours):
                    def d(s):
                        return getattr(runs[s], part)
                    fd = (8 * (d(eta) - d(-eta)) - (d(2 * eta) - d(-2 * eta))) / (12 * eta)
                    errs.append(np.abs(mine[:, 0] - fd).max() / np.abs(fd).max())
                ok &= check(max(errs) < SECOND_FD_TOL, f'{name} ({start}) {scheme}: the second-order along-map '
                            'tangent at O = 0 against fourth-order central differences', f'static {errs[0]:.1e}, box '
                            f'{errs[1]:.1e} relative')
    return ok


def check_second_order_symmetry():
    ok = True
    g = Grids(beta=5.0, n_fermion=32, n_vertex=4, m_boson=32, m_vertex=2)
    for start in ('H', 'HF'):
        for scheme in ('sg_il', 'sg_gw'):
            alg = MatsubaraBackend(dimer(), start, g)
            X, legs = cycle_two_pieces(alg, scheme, start)
            Y = ThreePoint(alg.ctx, False, np.stack([legs.vertex.static_at(m) for m in g.boson_m]))
            res = SecondTangents(alg, legs, Y, legs_term=False).along_map(X)
            dyn = np.stack([res[k][1] for k in range(len(g.vertex_m))])                # (O, Omega, z, y, n, N, N)
            box = g.boson_index(g.vertex_m)
            static = np.stack([res[k][0][box] for k in range(len(g.vertex_m))])        # (O, Omega, z, y, N, N)
            asym = max(np.abs(dyn - np.transpose(dyn, (1, 0, 3, 2, 4, 5, 6))).max() / np.abs(dyn).max(),
                       np.abs(static - np.transpose(static, (1, 0, 3, 2, 4, 5))).max() / np.abs(static).max())
            ok &= check(asym < SYMMETRY_TOL, f'({start}) {NAMES[scheme]}: the second derivative along the map is '
                        'symmetric in its two directions and transfers (box and static parts)', f'{asym:.1e} relative')
    return ok


def shifted_run(alg, H):
    """shifted() with its Dyson lines on the shifted start line ([G0^-1 - dSigma]^-1 with G0's own h), so that two
    cycles rerun on it are the cycles of the start line h0 + H."""
    out = shifted(alg, H)
    out.dyson = lambda d: Line(alg.ctx, out.line0.h + d.static, d.dyn, ('dyson', d))
    return out


def check_cycle_three_tangent_fd():
    """The tangent of Sigma^(2) along a static direction Z of the start line at O = 0, what cycle 3's along_map
    computes, against fourth-order central differences of the two cycles rerun on h0 + eps Z (step 2.5e-4), with the
    vertex box covering the fermion grid. A smaller box leaves the Dyson line's response beyond it the static part of
    D Sigma^(1) alone (1.7e-4 at a box of 8 of 16 frequencies, unchanged at 32), which the check does not hold."""
    g = Grids(beta=5.0, n_fermion=16, n_vertex=16, m_boson=32, m_vertex=4)
    eta = 2.5e-4
    ok = True
    for start, scheme, lag in (('H', 'sg_il', True), ('HF', 'sg_gw', True), ('H', 'sg_gw', False),
                               ('HF', 'sg_gw', False)):
        alg = MatsubaraBackend(dimer(), start, g)
        N, nb = alg.ctx.N, len(g.boson_m)
        rng = np.random.default_rng(2)
        Z = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
        Z = 0.5 * (Z + Z.conj().T)                       # Hermitian, so that Z + Z^dagger below is 2 Z
        static = np.zeros((nb, 1, N, N), dtype=complex)
        static[g.boson_index(0), 0] = Z + Z.conj().T
        tan = tangents.Tangents(alg, tangents.Seed(alg.line0, ThreePoint(alg.ctx, False, static)))(
            run_cycles(alg, scheme, start, 2, lag=lag).sigmas[2])
        ours = tan.static[g.boson_index(0), 0][None] + tan.dyn[g.m_vertex, 0]
        vals = {s: run_cycles(shifted_run(alg, s * (Z + Z.conj().T)), scheme, start, 2, lag=lag).sigmas[2].at_grid()
                for s in (eta, -eta, 2 * eta, -2 * eta)}
        fd = (8 * (vals[eta] - vals[-eta]) - (vals[2 * eta] - vals[-2 * eta])) / (12 * eta)
        err = np.abs(ours - fd).max() / np.abs(fd).max()
        name = NAMES[scheme] + ('' if lag else ' without its lag')
        ok &= check(err < CYCLE_THREE_FD_TOL, f'({start}) {name}: the tangent of Sigma^(2) at O = 0 against '
                    'fourth-order central differences of cycles 1 and 2', f'{err:.1e} relative')
    return ok


def check_cycle_three_mirror():
    """Cycle 3's along_map of Sigma^(2) with the transfers -m filled from +m against the same computed in full."""
    ok = True
    for start, scheme in (('H', 'sg_il'), ('HF', 'sg_gw')):
        alg = MatsubaraBackend(dimer(), start, GRIDS)
        hist = run_cycles(alg, scheme, start, 2)
        legs = hist.l1 if scheme == 'sg_il' else hist.legs
        saved, spy, taken = tangents.USE_TRANSFER_SYMMETRY, tangents.Tangents._mirrored, []
        try:
            def recording(self, *args):
                taken.append(spy(self, *args))
                return taken[-1]
            tangents.Tangents._mirrored = recording
            filled = alg.along_map(hist.sigmas[2], legs)
            tangents.Tangents._mirrored = spy
            tangents.USE_TRANSFER_SYMMETRY = False
            computed = alg.along_map(hist.sigmas[2], legs)
        finally:
            tangents.USE_TRANSFER_SYMMETRY = saved
            tangents.Tangents._mirrored = spy
        err = np.abs(filled.dyn - computed.dyn).max() / np.abs(computed.dyn).max()
        ok &= check(err < MIRROR_TOL and any(taken), f'({start}) {NAMES[scheme]}: cycle 3\'s along_map of Sigma^(2) '
                    'with the transfers -m filled from +m equals the one computed in full', f'{err:.1e} relative, '
                    f'mirror taken {sum(taken)} of {len(taken)} times')
    return ok


def check_cycle_three_lag_identity():
    """SG-Gamma/W without its lag against SG-I/L at cycle 3 (relative to Sigma^(3) - Sigma^(0)), beside cycle 2's.
    Without the lag, the tangent of Gamma^(2) takes Lambda at Omega + O (R7), which is static beyond the transfer box,
    where SG-I/L needs no such reading: the identity holds to that truncation, which falls as the box grows (measured
    2.6e-5 and 1.4e-5 at half filling from (H), 1.7e-4 and 8.2e-5 off it from (HF), for boxes of 4 and 8 transfers,
    unchanged when the boson grid doubles), where Lambda read at Omega gives 7.6e-4 and R7's Hartree feedback left out
    7.7e-3 (half filling from (H))."""
    g = Grids(beta=5.0, n_fermion=16, n_vertex=8, m_boson=32, m_vertex=4)
    ok = True
    for label, system in (('half filling', hubbard_dimer(1.0, 1.0)), ('eps = (0, 0.4)', dimer())):
        alg = MatsubaraBackend(system, 'H', g)
        il, un = run_cycles(alg, 'sg_il', 'H', 3), run_cycles(alg, 'sg_gw', 'H', 3, lag=False)
        err = []
        for n in (2, 3):
            s_il = il.sigmas[n].at_grid()
            err.append(np.abs(un.sigmas[n].at_grid() - s_il).max() / np.abs(s_il - il.sigmas[0].at_grid()).max())
        change = (np.abs(il.sigmas[3].at_grid() - il.sigmas[2].at_grid()).max()
                  / np.abs(il.sigmas[3].at_grid() - il.sigmas[0].at_grid()).max())
        ok &= check(err[1] < LAG_THREE_TOL, f'dimer {label} (H): SG-Gamma/W without its lag = SG-I/L at cycle 3, to '
                    'the transfer box\'s truncation', f'{err[1]:.1e} relative at cycle 3 ({err[0]:.1e} at cycle 2), '
                    f'the cycle-3 change {change:.1e} on the same scale')
    return ok


def check_cycle_limits():
    """The cycles the engine has no tangents for are refused before any work."""
    alg = MatsubaraBackend(dimer(), 'H', GRIDS)
    refused = []
    for scheme, cycles, kwargs, text in (('sg_il', 4, {}, 'up to cycle 3'), ('cb_gw', 4, {}, 'up to cycle 3'),
                                         ('sg_gw', 3, {'hartree': 'linearized'}, 'run up to cycle 2'),
                                         ('sg_gw', 3, {'screening': 'linearized'}, 'run up to cycle 2')):
        try:
            run_cycles(alg, scheme, 'H', cycles, **kwargs)
            refused.append(False)
        except (NotImplementedError, ValueError) as err:     # the refusal's own message, not a later failure
            refused.append(text in str(err))
    try:                                                     # the cycle-based kernels never reach the linearized line
        validate('cb_gw', 'H', 3, hartree='linearized')
        allowed = True
    except ValueError:
        allowed = False
    return check(all(refused) and allowed, 'SG and cycle-based cycle 4 and the SG schemes\' linearized options at '
                 'cycle 3 are refused before any work, by their own messages, and the cycle-based schemes\' Hartree '
                 'option at cycle 3 is not', f'{sum(refused)} of {len(refused)} refused, cycle-based allowed: '
                 f'{allowed}')


def check_memory_three_cycles():
    """The memory model of three cycles: the second-order arrays (second_order_bytes, 0.72 GB on H2/6-31G at
    beta = 20 / Ha, n_fermion = m_boson = 32, n_vertex = 8, m_vertex = 4, test_hedin_cycles_tier2's grids until
    2026-12-08) and, for a cycle-based scheme, the inner BSE's
    (MatsubaraBackend._inner_gmres_bytes) are counted, check_memory refuses by them, and a refusal leaves the model as
    it was."""
    from src.Base.utils.parallel import memory
    h2 = from_pyscf(scf.RHF(gto.M(atom='H 0 0 0; H 0 0 0.74', basis='6-31g', verbose=0)).run(conv_tol=1e-12),
                    'H2/6-31G', spin_adapted=True)
    tier2 = Grids(beta=20.0, n_fermion=32, n_vertex=8, m_boson=32, m_vertex=4)
    alg = MatsubaraBackend(h2, 'HF', tier2)
    second = alg._second_order_bytes(3) / 1e9
    sizes = [sum(alg._memory_parts(c, f)[:3]) for c, f in ((2, False), (3, False), (3, True))]
    saved = memory.allocation_max_memory_mb
    outcome = []
    try:
        for allowance, scheme in ((0.5 * (sizes[0] + sizes[1]), 'sg_gw'), (0.5 * (sizes[1] + sizes[2]), 'cb_gw'),
                                  (0.5 * (sizes[1] + sizes[2]), 'sg_gw')):
            memory.allocation_max_memory_mb = lambda default=None, a=allowance: a
            try:
                alg.check_memory(3, scheme)
                outcome.append('passed')
            except ValueError as err:
                outcome.append('refused, second order named' if 'second-order' in str(err) else 'refused')
        alg2 = MatsubaraBackend(h2, 'HF', tier2)
        memory.allocation_max_memory_mb = lambda default=None, a=0.5 * (sizes[0] + sizes[1]): a
        try:
            alg2.check_memory(3, 'sg_gw')
        except ValueError:
            pass
        alg2.check_memory(2)                                 # passes: the refusal left the model at two cycles
        kept = alg2._cycles == 2
    finally:
        memory.allocation_max_memory_mb = saved
    inner = alg._inner_gmres_bytes(3, True) / 1e9     # 61 Krylov vectors (0.33 GB) and the nested blocks (0.17 GB)
    ok = check(abs(second - 0.72) < 0.04 and abs(inner - 0.49) < 0.03 and sizes[0] < sizes[1] < sizes[2],
               'the three-cycle memory model adds the second-order arrays (0.72 GB on H2/6-31G) and, at fixed form, '
               'the inner BSE (0.49 GB)', f'{second:.2f} and {inner:.2f} GB, the model {sizes[0]:.0f}, {sizes[1]:.0f}, '
               f'{sizes[2]:.0f} MB in all')
    return ok & check(outcome == ['refused, second order named', 'refused, second order named', 'passed'] and kept,
                      'check_memory refuses three cycles by those arrays (the cycle-based schemes by their inner BSE '
                      'too) and a refusal leaves the model at two cycles', f'{outcome}, model kept: {kept}')


def check_full_transfer_box():
    """Cycle 3 with the transfer box over the whole boson grid (m_vertex = m_boson), where |Omega| + |O| exceeds the
    grid and a perturbed coupling's known range can end at w = 0 (SecondTangents._cyz_range clamped to hold it, and
    the first-order ranges at |O| = m_boson). There tangents.end_tails gives the side whose end is w = 0 no tail and
    the other side its own tail with its end's full share, where both ends share one two-sided tail elsewhere. Checked:
    end_tails' three cases, the one-sided tail weights (backend.tail_weights and tail_divided, sides) adding up to the
    two-sided ones and each side's difference between two ranges equal to the finite sum between them, and SG-Gamma/W
    from (HF) and cycle-based Gamma/W from (H) on the asymmetric dimer completing three cycles at m_vertex = m_boson,
    run_cycles' diagnostics included, with Sigma^(3) finite. Before the clamp the tail weights hit psi's poles:
    SG-Gamma/W failed in the diagnostics' SVD (ADA job 1264174 at m_vertex = m_boson = 128) and cycle-based Gamma/W
    did not finish within 60 s at m_vertex = m_boson = 2."""
    ok = True
    calls = []

    def weights(up, down):
        calls.append((up, down))
        return (up, down)
    cases = {(4, -2): [(4, (True, True), 0.5), (-2, (True, True), 0.5)], (5, 0): [(5, (True, False), 1.0)],
             (0, -3): [(-3, (False, True), 1.0)], (0, 0): []}
    shapes = all(tangents.end_tails(hi, lo, weights) == want for (hi, lo), want in cases.items())
    ok &= check(shapes, 'end_tails: both ends sharing the two-sided tail where the range holds w = 0, the far side '
                'alone with its full share where an end lies at w = 0', f'{len(cases)} cases')
    # one-sided tail weights: the two sides add up to the two-sided weights, and each side's difference between
    # the ranges (M, L) and (M2, L2) is the finite sum between them
    alg = MatsubaraBackend(dimer(), 'HF', GRIDS)
    line, beta, n = alg.line0, GRIDS.beta, np.arange(-3, 3)
    (M, L), (M2, L2) = (5, 7), (900, 700)
    full = alg.tail_weights(line, n, M, L)
    up = alg.tail_weights(line, n, M, L, sides=(True, False))
    down = alg.tail_weights(line, n, M, L, sides=(False, True))
    err = np.abs(up + down - full).max() / np.abs(full).max()
    nu = (2 * n + 1) * np.pi / beta
    for (lo_m, hi_m), T, T2 in (((M + 1, M2), up, alg.tail_weights(line, n, M2, L2, sides=(True, False))),
                                ((-L2, -L - 1), down, alg.tail_weights(line, n, M2, L2, sides=(False, True)))):
        m = np.arange(lo_m, hi_m + 1)
        om = 2 * np.pi * m / beta
        X = line.V @ np.diag(line.x) @ line.V.conj().T                           # the model's levels, from mu
        Gs = np.linalg.inv(1j * (nu[:, None, None, None] + om[None, :, None, None]) * np.eye(len(line.x))
                           - X[None, None])                                       # the model line G(nu + Omega_m)
        finite = (Gs / (1j * om)[None, :, None, None]).sum(axis=1) / beta
        err = max(err, np.abs((T - T2) - finite).max() / np.abs(finite).max())
    zs = [np.array(0.3 - 0.7j), np.array(1.1 + 0.2j)]
    two = tail_divided(zs, beta, M, L)
    sum_sides = tail_divided(zs, beta, M, L, sides=(True, False)) + tail_divided(zs, beta, M, L, sides=(False, True))
    err = max(err, abs(complex(two - sum_sides)) / abs(complex(two)))
    ok &= check(err < WEIGHT_TOL, 'the one-sided tail weights add up to the two-sided ones and each side matches the '
                'finite sum between two ranges', f'{err:.1e} relative')
    for scheme, start, size in (('sg_gw', 'HF', 4), ('cb_gw', 'H', 2)):
        g = Grids(beta=5.0, n_fermion=size, n_vertex=size, m_boson=size, m_vertex=size)
        alg = MatsubaraBackend(hubbard_dimer(1.0, 0.5, eps=(0.0, 0.4)), start, g)
        try:
            finite = bool(np.isfinite(run_cycles(alg, scheme, start, 3).sigmas[3].at_grid()).all())
            detail = f'Sigma^(3) finite: {finite}'
        except np.linalg.LinAlgError as err:
            finite, detail = False, f'{type(err).__name__}: {err}'
        ok &= check(finite, f'({start}) {NAMES.get(scheme, "cycle-based Gamma/W")}: cycle 3 with m_vertex = m_boson = '
                    f'{size} completes with its diagnostics', detail)
    return ok


def run():
    warnings.simplefilter('ignore')
    print('-- 1. the tangents on a vertex with a box part')
    ok = check_dynamic_vertex_tangents()
    print('\n-- 2. the mirrored transfers')
    ok &= check_mirror()
    print('\n-- 3. the exact weights of stage B')
    ok &= check_weights()
    print('\n-- 4. the second-order tangent along the map at O = 0')
    ok &= check_second_order_fd()
    print('\n-- 5. its symmetry at O != 0')
    ok &= check_second_order_symmetry()
    print('\n-- 6. cycle 3: the tangent of Sigma^(2) at O = 0')
    ok &= check_cycle_three_tangent_fd()
    print('\n-- 7. cycle 3: the mirrored transfers')
    ok &= check_cycle_three_mirror()
    print('\n-- 8. cycle 3: the lag identity')
    ok &= check_cycle_three_lag_identity()
    print('\n-- 9. the cycles beyond the engine')
    ok &= check_cycle_limits()
    print('\n-- 10. the memory model of three cycles')
    ok &= check_memory_three_cycles()
    print('\n-- 11. the transfer box over the whole boson grid')
    ok &= check_full_transfer_box()
    print('\nALL PASSED' if ok else '\nFAILURES DETECTED')
    return ok


def test_hedin_cycles_cycle3():
    assert run()


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
