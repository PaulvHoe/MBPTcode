"""Cycle 3 of the Hedin cycles on the Matsubara axis (milestone 5, fast): stage A, the first-order tangent rules for
objects built on a vertex with a part on the vertex box, stage B, the second-order tangents along the map, and stage C,
cycle 3 of the SG schemes.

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
   those computed in full, on every transfer, and the mirror taken.

Stage B (matsubara/second_order.py): at cycle 3 the SG schemes differentiate X2 = along_map(X, legs), the first-order
tangent of a cycle-1 quantity X along the legs' vertex Y, along an outer direction Z of the start line. SecondTangents
gives D^2 X [G0 Y G0, G0 Z G0] + D X [G0 (Z G0 Y + Y G0 Z + D_Z Y) G0] with exact sums of up to four propagators and the
tails of the first-order rules differentiated.

3. The exact weights: square_weights (four propagators, the third divided difference of the Fermi function) against a
   brute-force sum over 40000 fermionic frequencies, and tail_divided (one to three propagators over the tail beyond
   the boson grid, 1 / (i Omega) weighted, asymmetric ranges) through the tails beyond two ranges, whose difference is
   the finite sum between them, confluent points included (degenerate levels, equal shifts), to 1e-10 relative.
4. D_Z along_map(X, legs) at the outer transfer O = 0 against fourth-order central differences of along_map(X, legs)
   rerun on the start line with h shifted by eps Z (step 2.5e-4, a Hermitian Z), the legs and X rebuilt there: SG-I/L
   (X = Sigma^(1), the legs L^(1)) and SG-Gamma/W (X = Sigma_xc^(1), the legs G0 Gamma^(1) G0) from both starts on the
   asymmetric dimer (spin orbitals) and on H2/STO-3G (spatial orbitals), the static part (every inner transfer of the
   boson grid) and the part on the vertex box, to 1e-8 relative (measured up to 2.7e-10: the stencil's error falls as
   the step to the fourth power, 16 times per halving, and 2.2e-12 to 2.3e-11 on the dimer).
5. At O != 0, where no finite difference reaches: with the legs' own response left out and Z = Y the second derivative
   is symmetric in its two directions and transfers. SG-I/L's is, to rounding (below 1e-14), from both starts on the
   dimer. SG-Gamma/W's misses by the boson grid's truncation of its coupling (its tangent known on a range that depends
   on the transfer), which falls with the grid: measured 4e-4 at m_boson = 32 and 1e-4 at 64 from (H), and asserted
   to fall at least threefold when m_boson doubles, where a wrong frequency shift would not fall.

Stage C (tangents.py: the tangents of an along-map result, through SecondTangents, and of SG-Gamma/W's vertex, R7,
and a vertex tangent's part on the vertex box in the self-energy and the polarizability):

6. The tangent of Sigma^(2) along a static direction Z of the start line at O = 0, what cycle 3's along_map computes,
   against fourth-order central differences of cycles 1 and 2 rerun on the start line h0 + eps Z (step 2.5e-4, the
   Dyson lines on the shifted line), with the vertex box covering the fermion grid: SG-I/L from (H), SG-Gamma/W from
   (HF), and SG-Gamma/W without its lag (R7's Hartree feedback and the second-order density of G^(1)) from both starts,
   on the asymmetric dimer, to 1e-9 relative (measured 5.7e-13 to 1.2e-12).
7. Cycle 3's along_map of Sigma^(2) with the transfers -m filled from +m by time reversal against the one computed in
   full, SG-I/L from (H) and SG-Gamma/W from (HF), to 1e-13 (measured 4.8e-16 and 6.6e-16).
8. Tier 1 at cycle 3: SG-Gamma/W without its lag against SG-I/L from (H), at half filling and on the asymmetric dimer,
   to 1e-4 relative (measured 2.6e-5 and 3.5e-5, against cycle-3 changes of 1.2e-2 and 1.1e-2). It holds to the
   transfer box's truncation of R7, which reads Lambda at Omega + O, static beyond the box, and falls as the box grows.
9. Cycle 4 of the SG and the cycle-based schemes and the linearized options at cycle 3 are refused before any work
   (cycle 3 of the cycle-based schemes is stage D's, tests/test_hedin_cycles_cycle3_kernels.py).

Run: python tests/test_hedin_cycles_cycle3.py (35 s on one thread), or under pytest.
"""
import os
import sys
import warnings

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
from src.SingleReference.HedinCycles.matsubara.second_order import SecondTangents, square_weights, tail_divided
from src.SingleReference.HedinCycles.matsubara.systems import from_pyscf, hubbard_dimer
from src.SingleReference.HedinCycles.schemes import gw_level, il_level, start_level

GRIDS = Grids(beta=5.0, n_fermion=32, n_vertex=8, m_boson=32, m_vertex=4)
#: the tangents on a vertex with a box part against central differences (step 1e-5), relative (the kernel at fixed
#: form on G^(1) without such a vertex measures 4e-10 to 1.4e-9 in test_hedin_cycles_matsubara)
FD_TOL = 1e-8
#: the transfers -m filled from +m against those computed in full, relative (rounding)
MIRROR_TOL = 1e-13
#: the exact weights against brute-force and finite sums, relative (measured 3.2e-13 and 8.1e-13)
WEIGHT_TOL = 1e-10
#: the second-order along-map tangent at O = 0 against fourth-order central differences (step 2.5e-4), relative
#: (measured 2.2e-12 to 2.7e-10)
SECOND_FD_TOL = 1e-8
#: SG-I/L's second derivative against its mirror in the two directions, relative (rounding: measured 2.6e-16)
SYMMETRY_TOL = 1e-14
#: cycle 3: the tangent of Sigma^(2) at O = 0 against fourth-order central differences (step 2.5e-4), relative, with
#: the vertex box covering the fermion grid (measured 5.7e-13 to 1.3e-12)
CYCLE_THREE_FD_TOL = 1e-9
#: cycle 3: SG-Gamma/W without its lag against SG-I/L, relative, at beta = 5 with a box of 4 transfers (measured
#: 2.6e-5 at half filling and 3.5e-5 off it from (H), and the bar is three times the larger)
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
    return ok & check(worst < WEIGHT_TOL, 'tail_divided (one to three propagators over the tail, asymmetric ranges): '
                      'the tails beyond two ranges differ by the finite sum between them, confluent points included',
                      f'{worst:.1e} relative')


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
            Z = np.random.default_rng(2).normal(size=(N, N))
            Z = Z + Z.T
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
    asym = {}
    for start in ('H', 'HF'):
        for scheme, mbs in (('sg_il', (32,)), ('sg_gw', (32, 64) if start == 'H' else ())):
            for mb in mbs:
                g = Grids(beta=5.0, n_fermion=32, n_vertex=4, m_boson=mb, m_vertex=2)
                alg = MatsubaraBackend(dimer(), start, g)
                X, legs = cycle_two_pieces(alg, scheme, start)
                Y = ThreePoint(alg.ctx, False, np.stack([legs.vertex.static_at(m) for m in g.boson_m]))
                res = SecondTangents(alg, legs, Y, legs_term=False).along_map(X)
                dyn = np.stack([res[k][1] for k in range(len(g.vertex_m))])            # (O, Omega, z, y, n, N, N)
                asym[start, scheme, mb] = (np.abs(dyn - np.transpose(dyn, (1, 0, 3, 2, 4, 5, 6))).max()
                                           / np.abs(dyn).max())
    for start in ('H', 'HF'):
        ok &= check(asym[start, 'sg_il', 32] < SYMMETRY_TOL, f'({start}) SG-I/L: the second derivative along the map '
                    'is symmetric in its two directions and transfers', f'{asym[start, "sg_il", 32]:.1e} relative')
    a32, a64 = asym['H', 'sg_gw', 32], asym['H', 'sg_gw', 64]
    return ok & check(a64 < a32 / 3, '(H) SG-Gamma/W: its asymmetry, the boson grid\'s truncation of the coupling, '
                      'falls as the grid grows', f'{a32:.1e} at m_boson = 32, {a64:.1e} at 64')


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
        Z = np.random.default_rng(2).normal(size=(N, N))
        static = np.zeros((nb, 1, N, N), dtype=complex)
        static[g.boson_index(0), 0] = Z + Z.T
        tan = tangents.Tangents(alg, tangents.Seed(alg.line0, ThreePoint(alg.ctx, False, static)))(
            run_cycles(alg, scheme, start, 2, lag=lag).sigmas[2])
        ours = tan.static[g.boson_index(0), 0][None] + tan.dyn[g.m_vertex, 0]
        vals = {s: run_cycles(shifted_run(alg, s * (Z + Z.T)), scheme, start, 2, lag=lag).sigmas[2].at_grid()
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
        saved = tangents.USE_TRANSFER_SYMMETRY
        try:
            filled = alg.along_map(hist.sigmas[2], legs)
            tangents.USE_TRANSFER_SYMMETRY = False
            computed = alg.along_map(hist.sigmas[2], legs)
        finally:
            tangents.USE_TRANSFER_SYMMETRY = saved
        err = np.abs(filled.dyn - computed.dyn).max() / np.abs(computed.dyn).max()
        ok &= check(err < MIRROR_TOL, f'({start}) {NAMES[scheme]}: cycle 3\'s along_map of Sigma^(2) with the '
                    'transfers -m filled from +m equals the one computed in full', f'{err:.1e} relative')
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
        change = np.abs(il.sigmas[3].at_grid() - il.sigmas[2].at_grid()).max()
        ok &= check(err[1] < LAG_THREE_TOL, f'dimer {label} (H): SG-Gamma/W without its lag = SG-I/L at cycle 3, to '
                    'the transfer box\'s truncation', f'{err[1]:.1e} relative at cycle 3 ({err[0]:.1e} at cycle 2), '
                    f'the cycle-3 change {change:.1e}')
    return ok


def check_cycle_limits():
    """The cycles the engine has no tangents for are refused before any work."""
    alg = MatsubaraBackend(dimer(), 'H', GRIDS)
    refused = []
    for scheme, cycles, kwargs in (('sg_il', 4, {}), ('cb_gw', 4, {}), ('sg_gw', 3, {'hartree': 'linearized'}),
                                   ('sg_gw', 3, {'screening': 'linearized'})):
        try:
            run_cycles(alg, scheme, 'H', cycles, **kwargs)
            refused.append(False)
        except (NotImplementedError, ValueError):
            refused.append(True)
    return check(all(refused), 'SG and cycle-based cycle 4 and the linearized options at cycle 3 are refused before '
                 'any work', f'{sum(refused)} of {len(refused)} refused')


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
    print('\nALL PASSED' if ok else '\nFAILURES DETECTED')
    return ok


def test_hedin_cycles_cycle3():
    assert run()


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
