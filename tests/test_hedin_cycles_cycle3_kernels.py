"""Cycle 3 of the cycle-based schemes on the Matsubara axis (milestone 5, stage D, fast): the kernels of kernels.

At cycle 3 the cycle-based schemes apply K2 = delta S2 / delta G at G^(2), and S2 holds a vertex solved with the
frequency-dependent K1 = delta S1 / delta G (the Gamma/W route) or K1 applied to L (the I/L route). The tangent of that
vertex along the direction Z of K2's application is (1 - K1 G G) delta x = delta_Z (K1 G Gamma G), with Gamma held
fixed on the right (R4, an inner GMRES, Tangents._solve_vertex_dynamic), and the tangent of K1 G Gamma G is that right-
hand side plus K1 G (delta Gamma) G (R5, Tangents._apply_kernel_dynamic). The right-hand side is the second derivative
of S1 at the line, D^2 S1 [G Gamma G, G Z G] + D S1 [G (Z G Gamma + Gamma G Z) G], which
second_order.GeneralSecondTangents gives on a line with a frequency-dependent self-energy and directions with a part on
the vertex box. A vertex tangent at the outer transfer O meets K1 at the fermion transfer w + O
(Tangents._shifted_apply). The checks, on the asymmetric Hubbard dimer (t = 1, U = 1, site energies 0 and 0.4) at
beta = 5, on its cycle-1 line G^(1):

1. GeneralSecondTangents at O = 0 against fourth-order central differences (step 2.5e-4) of K1.apply(Y) on the line
   shifted along Z (static: h + eps Z, box: the self-energy shifted on the vertex box), for a random inner direction Y
   with a static part on every transfer and a part on the box: the Gamma/W route from (H) and the I/L route from (HF),
   static and box Z, to 1e-8 relative (measured 6.5e-13 to 1.7e-10, and 7e-12 to 4.8e-11 from the other start).
2. At O != 0 its symmetry: with Z = Y the tangent is symmetric in its two directions and transfers, for the I/L route
   (no screened coupling, whose truncation breaks the symmetry) from (H), to 1e-14 (measured 8.8e-17, and 2.4e-16
   from (HF)).
3. The cycle-3 kernel K2 (R4 and R5 with the inner GMRES) applied at Omega = 0 against fourth-order central
   differences of S2 on the shifted line, the BSEs solved to 1e-13: the Gamma/W route from (H) along a static Z and the
   I/L route from (HF) along a box Z, to 1e-9 relative (measured 3.3e-12 to 1.1e-11 over both routes, starts and
   kinds).
4. The cycle-3 kernel along a real symmetric direction on every transfer, with the transfers -m filled from +m by time
   reversal against the same computed in full (which reads R4 and R5 at negative outer transfers), both routes from
   (H), to 1e-13 (measured 2.3e-15 and 9.6e-16, 2.7e-15 and 8.3e-16 from (HF)).
5. The cycle-3 kernel with two forked workers over the transfers (whose nested engines then run in order inside each
   worker, tangents._IN_WORKER) against one worker, bitwise.

Measured outside the file (2026-12-01, one thread, beta = 5, 8 fermion and 32 boson frequencies, a box of 8 by 5):
cycle 3 of cycle-based Gamma/W takes 20 s from (H) and of cycle-based I/L 64 s, against 0.3 s for two cycles. The two
routes differ at cycle 3 by 2.3e-4 relative (6.6e-6 at cycle 2), the transfer box's truncation of the vertex tangents
read at w + O, which ADA is to scan.

Run: python tests/test_hedin_cycles_cycle3_kernels.py (about 60 s on one thread), or under pytest.
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import numpy as np

from test_hedin_cycles_matsubara import check
from src.Base.numerics.numerics import Numerics
from src.SingleReference.HedinCycles import run_cycles
from src.SingleReference.HedinCycles.matsubara import tangents
from src.SingleReference.HedinCycles.matsubara.backend import Line, MatsubaraBackend, ThreePoint
from src.SingleReference.HedinCycles.matsubara.grids import Grids
from src.SingleReference.HedinCycles.matsubara.second_order import GeneralSecondTangents
from src.SingleReference.HedinCycles.matsubara.systems import hubbard_dimer
from src.SingleReference.HedinCycles.schemes import gw_level, il_level, start_level

GRIDS = Grids(beta=5.0, n_fermion=16, n_vertex=8, m_boson=32, m_vertex=4)
#: the small grids of the checks that apply the cycle-3 kernel on every transfer
SMALL = Grids(beta=5.0, n_fermion=8, n_vertex=4, m_boson=16, m_vertex=2)
#: the general second-order engine at O = 0 against fourth-order central differences, relative (measured up to 1.7e-10)
ENGINE_FD_TOL = 1e-8
#: its asymmetry in the two directions for the I/L route, relative (rounding: measured 8.8e-17)
ENGINE_SYMMETRY_TOL = 1e-14
#: the cycle-3 kernel at Omega = 0 against fourth-order central differences of S2, relative (measured up to 1.1e-11
#: with the BSEs solved to 1e-13)
KERNEL_FD_TOL = 1e-9
#: the transfers -m filled from +m against those computed in full, relative (rounding: measured up to 2.7e-15)
MIRROR_TOL = 1e-13
ETA = 2.5e-4


def dimer():
    return hubbard_dimer(1.0, 1.0, eps=(0.0, 0.4))


def first_line(alg, start):
    return run_cycles(alg, 'sg_il', start, 1).lines[1]


def level(alg, start, route, depth):
    """The level functional the kernel of cycle depth + 1 differentiates: S_depth of the Gamma/W route, Sigma_H +
    S_depth of the I/L route."""
    S = start_level(alg, start)
    for _ in range(depth):
        S = gw_level(alg, S) if route == 'gw' else il_level(alg, S)
    if route == 'gw':
        return S
    return lambda G, S=S: alg.sigma_h(G) + S(G)


def outer_direction(alg, G1, kind, rng):
    """A direction Z at the transfer 0 (static: Hermitian, box: Z(-nu) = Z(nu)^dagger) and the line shifted by s along
    it."""
    g, N, nb = alg.grids, alg.ctx.N, len(alg.grids.boson_m)
    nv = g.n_vertex
    box = slice(g.n_fermion - nv, g.n_fermion + nv)
    if kind == 'static':
        Zm = rng.normal(size=(N, N))
        Zm = Zm + Zm.T
        Zst = np.zeros((nb, 1, N, N), dtype=complex)
        Zst[g.boson_index(0), 0] = Zm
        return ThreePoint(alg.ctx, False, Zst, None), (lambda s: Line(alg.ctx, G1.h + s * Zm, G1.dyn))
    Zn = 0.3 * (rng.normal(size=(2 * nv, N, N)) + 1j * rng.normal(size=(2 * nv, N, N)))
    Zn = Zn + np.conj(np.swapaxes(Zn[::-1], 1, 2))
    Zdy = np.zeros((len(g.vertex_m), 1, 2 * nv, N, N), dtype=complex)
    Zdy[g.m_vertex, 0] = Zn

    def line(s):
        d = G1.dyn.copy()
        d[box] += s * Zn
        return Line(alg.ctx, G1.h, d)
    return ThreePoint(alg.ctx, False, None, Zdy), line


def stencil(f):
    """Fourth-order central difference of f(s) at s = 0 with the step ETA."""
    return (8 * (f(ETA) - f(-ETA)) - (f(2 * ETA) - f(-2 * ETA))) / (12 * ETA)


def inner_direction(alg, rng):
    g, N = alg.grids, alg.ctx.N
    nb, nvb, nv = len(g.boson_m), len(g.vertex_m), g.n_vertex
    Ys = 0.3 * (rng.normal(size=(nb, 2, N, N)) + 1j * rng.normal(size=(nb, 2, N, N)))
    Yd = 0.3 * (rng.normal(size=(nvb, 2, 2 * nv, N, N)) + 1j * rng.normal(size=(nvb, 2, 2 * nv, N, N)))
    return ThreePoint(alg.ctx, False, Ys, Yd)


def check_engine_fd():
    ok = True
    for start, route in (('H', 'gw'), ('HF', 'il')):
        alg = MatsubaraBackend(dimer(), start, GRIDS)
        G1 = first_line(alg, start)
        S1 = level(alg, start, route, 1)
        K = alg.kernel(S1, G1)
        rng = np.random.default_rng(4)
        Y = inner_direction(alg, rng)
        k0 = GRIDS.m_vertex
        for kind in ('static', 'box'):
            Z, line = outer_direction(alg, G1, kind, rng)
            ours = GeneralSecondTangents(alg, K.leaf, Y, Z).along_map(K.out, [k0])[k0]
            cache = {}

            def part(s, i):
                if s not in cache:
                    r = alg.kernel(S1, line(s)).apply(Y)
                    cache[s] = (r.static, r.dyn)
                return cache[s][i]
            errs = [np.abs(ours[i][:, 0] - stencil(lambda s: part(s, i))).max()
                    / np.abs(stencil(lambda s: part(s, i))).max() for i in (0, 1)]
            ok &= check(max(errs) < ENGINE_FD_TOL, f'({start}) {route} route, {kind} Z: the general second-order '
                        'engine at O = 0 against fourth-order central differences of K1.apply',
                        f'static {errs[0]:.1e}, box {errs[1]:.1e} relative')
    return ok


def check_engine_symmetry():
    g = Grids(beta=5.0, n_fermion=16, n_vertex=4, m_boson=32, m_vertex=2)
    alg = MatsubaraBackend(dimer(), 'H', g)
    G1 = first_line(alg, 'H')
    K = alg.kernel(level(alg, 'H', 'il', 1), G1)
    Y = inner_direction(alg, np.random.default_rng(8))
    res = GeneralSecondTangents(alg, K.leaf, Y, Y).along_map(K.out)
    dyn = np.stack([res[k][1] for k in range(len(g.vertex_m))])                # (O, Omega, z, y, n, N, N)
    asym = np.abs(dyn - np.transpose(dyn, (1, 0, 3, 2, 4, 5, 6))).max() / np.abs(dyn).max()
    return check(asym < ENGINE_SYMMETRY_TOL, '(H) I/L route: the general engine with Z = Y (box parts in both) is '
                 'symmetric in its two directions and transfers', f'{asym:.1e} relative')


def check_kernel_fd():
    ok = True
    for start, route, kind in (('H', 'gw', 'static'), ('HF', 'il', 'box')):
        alg = MatsubaraBackend(dimer(), start, Numerics(hedin=dict(GRIDS.section(), bse_tol=1e-13)))
        G1 = first_line(alg, start)
        F = level(alg, start, route, 2)
        Z, line = outer_direction(alg, G1, kind, np.random.default_rng(6))
        tan = alg.kernel(F, G1).apply(Z)
        g = alg.grids
        ours = (0 if tan.static is None else tan.static[g.boson_index(0), 0][None]) + tan.dyn[g.m_vertex, 0]
        inbox = g.vertex_n + g.n_fermion
        fd = stencil(lambda s: F(line(s)).at_grid()[inbox])
        err = np.abs(ours - fd).max() / np.abs(fd).max()
        ok &= check(err < KERNEL_FD_TOL, f'({start}) {route} route, {kind} Z: the cycle-3 kernel at fixed form (R4, '
                    'R5) against fourth-order central differences of S2', f'{err:.1e} relative')
    return ok


def symmetric_direction(alg):
    N, nb = alg.ctx.N, len(alg.grids.boson_m)
    Zm = np.random.default_rng(3).normal(size=(N, N))
    return ThreePoint(alg.ctx, False, np.broadcast_to(Zm + Zm.T, (nb, 1, N, N)).astype(complex), None)


def check_kernel_mirror():
    ok = True
    alg = MatsubaraBackend(dimer(), 'H', SMALL)
    G1 = first_line(alg, 'H')
    direction = symmetric_direction(alg)
    for route in ('gw', 'il'):
        K2 = alg.kernel(level(alg, 'H', route, 2), G1)
        saved = tangents.USE_TRANSFER_SYMMETRY
        try:
            filled = K2.apply(direction)
            tangents.USE_TRANSFER_SYMMETRY = False
            computed = K2.apply(direction)
        finally:
            tangents.USE_TRANSFER_SYMMETRY = saved
        err = np.abs(filled.dyn - computed.dyn).max() / np.abs(computed.dyn).max()
        ok &= check(err < MIRROR_TOL, f'(H) {route} route: the cycle-3 kernel with the transfers -m filled from +m '
                    'equals the one computed in full', f'{err:.1e} relative')
    return ok


def check_workers():
    results = []
    for workers in (1, 2):
        alg = MatsubaraBackend(dimer(), 'H', SMALL, n_workers=workers)
        G1 = first_line(alg, 'H')
        K2 = alg.kernel(level(alg, 'H', 'gw', 2), G1)
        saved = tangents.USE_TRANSFER_SYMMETRY
        try:
            tangents.USE_TRANSFER_SYMMETRY = False
            results.append(K2.apply(symmetric_direction(alg)))
        finally:
            tangents.USE_TRANSFER_SYMMETRY = saved
    same = (np.array_equal(results[0].dyn, results[1].dyn)
            and np.array_equal(results[0].static, results[1].static))
    return check(same, '(H) the cycle-3 kernel with two forked workers equals one worker bitwise (the nested engines '
                 'run in order inside each worker)', f'bitwise: {same}')


def run():
    warnings.simplefilter('ignore')
    print('-- 1. the general second-order engine at O = 0')
    ok = check_engine_fd()
    print('\n-- 2. its symmetry at O != 0')
    ok &= check_engine_symmetry()
    print('\n-- 3. the cycle-3 kernel at fixed form at Omega = 0')
    ok &= check_kernel_fd()
    print('\n-- 4. the mirrored transfers')
    ok &= check_kernel_mirror()
    print('\n-- 5. forked workers')
    ok &= check_workers()
    print('\nALL PASSED' if ok else '\nFAILURES DETECTED')
    return ok


def test_hedin_cycles_cycle3_kernels():
    assert run()


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
