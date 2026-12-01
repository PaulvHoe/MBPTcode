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
beta = 5, on its cycle-1 line G^(1), at the grids SMALL (n_fermion = 8 and m_boson = 16: the fermion frequencies nu_n
with -8 <= n < 8 and the transfers |m| <= 16, and a box of 8 fermion frequencies by 5 transfers):

1. GeneralSecondTangents at O = 0 against fourth-order central differences (step 2.5e-4) of K1.apply(Y) on the line
   shifted along Z (static: h + eps Z with a complex Hermitian Z, which a transposed contraction would not survive, box:
   the self-energy shifted on the vertex box), for a random inner direction Y with a static part on every transfer and
   a part on the box: the Gamma/W route from (H) (a bare cycle-1 vertex) and from (HF) (the exchange ladder, whose
   vertex tangents and bare part the self-energy rule then meets) and the I/L route from (HF), static and box Z, to 1e-8
   relative (measured 9.0e-13 to 8.4e-11).
2. At O != 0 its symmetry: with Z = Y the tangent is symmetric in its two directions and transfers, its box part and
   its static part on the box's transfers, for both routes from (H), to 1e-14 (measured 1.8e-16 and 2.1e-16: the
   Gamma/W route too since each perturbed coupling completes from its own range, milestone 5's review issue 1).
3. The cycle-3 kernel K2 (R4 and R5 with the inner GMRES) applied at Omega = 0 against fourth-order central
   differences of S2 on the shifted line, the BSEs solved to 1e-13: the Gamma/W route from (H) and from (HF) along a
   static Z and the I/L route from (HF) along a box Z, to 1e-9 relative (measured 7.7e-12 to 1.6e-11).
4. The cycle-3 kernel along a real symmetric direction on every transfer, with the transfers -m filled from +m by time
   reversal against the same computed in full (which reads R4 and R5 at negative outer transfers), both routes from
   (H), to 1e-13 (measured 2.4e-15 and 2.5e-15), with the mirror taken (Tangents._mirrored watched).
5. The cycle-3 kernel with two forked workers over the transfers against one, bitwise, BLAS at one thread under both,
   and no worker forking again (tangents.fork_ranges made to refuse a call inside a worker). Skipped below two CPUs.
6. Cycle-based Gamma/W against cycle-based I/L at cycles 2 and 3 at the grids TINY (n_fermion = 4, m_boson = 8 and a
   box of 4 fermion frequencies by 3 transfers), which reads R4 and R5 at every outer transfer: within 1e-4 and 1e-3
   relative to Sigma^(n) - Sigma^(0) (measured 3.2e-5 and 2.8e-4, the box's truncation), and Tangents._shifted_apply
   at O = 1 against K.apply on the direction placed at w + O itself (equal bitwise).

Measured outside the file (2026-12-01, one thread, the dimer with site energies 0 and 0.4 at SMALL's grids, from (H)):
cycle 3 of cycle-based Gamma/W takes 20 to 22 s and of cycle-based I/L 55 s (64 s before R5 reused R4's solution),
against 0.3 s for two cycles. The two routes differ at cycle 3 by 2.3e-4 relative to Sigma^(3) - Sigma^(0) (6.6e-6 at
cycle 2), the transfer box's truncation: ADA job 1263876 (at 7972ca7) found it falling with m_vertex (from (H) 2.3e-4,
1.5e-4 and 5.8e-5 for m_vertex = 2, 4 and 8 at n_fermion = 16, n_vertex = 8 and m_boson = 32).

Run: python tests/test_hedin_cycles_cycle3_kernels.py (40 s on one thread), or under pytest.
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import numpy as np

from test_hedin_cycles_matsubara import check
from test_hedin_cycles_speedups import cpus
from src.Base.utils.parallel.threads import blas_single_threaded
from src.Base.numerics.numerics import Numerics
from src.SingleReference.HedinCycles import run_cycles
from src.SingleReference.HedinCycles.matsubara import tangents
from src.SingleReference.HedinCycles.matsubara.backend import Line, MatsubaraBackend, ThreePoint
from src.SingleReference.HedinCycles.matsubara.grids import Grids
from src.SingleReference.HedinCycles.matsubara.second_order import GeneralSecondTangents
from src.SingleReference.HedinCycles.matsubara.systems import hubbard_dimer
from src.SingleReference.HedinCycles.schemes import gw_level, il_level, start_level

#: the small grids of the checks that apply the cycle-3 kernel on every transfer
SMALL = Grids(beta=5.0, n_fermion=8, n_vertex=4, m_boson=16, m_vertex=2)
#: the general second-order engine at O = 0 against fourth-order central differences, relative (measured up to 8.4e-11)
ENGINE_FD_TOL = 1e-8
#: its asymmetry in the two directions, both routes, relative (rounding: measured 2.1e-16)
ENGINE_SYMMETRY_TOL = 1e-14
#: the cycle-3 kernel at Omega = 0 against fourth-order central differences of S2, relative (measured up to 1.6e-11
#: with the BSEs solved to 1e-13)
KERNEL_FD_TOL = 1e-9
#: the transfers -m filled from +m against those computed in full, relative (rounding: measured up to 2.5e-15)
MIRROR_TOL = 1e-13
#: the smallest grids, on which both cycle-based schemes run three cycles in seconds
TINY = Grids(beta=5.0, n_fermion=4, n_vertex=2, m_boson=8, m_vertex=1)
#: cycle-based Gamma/W against cycle-based I/L at cycles 2 and 3 on TINY, relative to Sigma^(n) - Sigma^(0) (measured
#: 3.2e-5 and 2.8e-4: the box's truncation, the bars about three times above)
ROUTES_TOL = (1e-4, 1e-3)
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
        Zm = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
        Zm = Zm + Zm.conj().T                            # Hermitian but not symmetric: a transposed Z would show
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
    for start, route in (('H', 'gw'), ('HF', 'gw'), ('HF', 'il')):
        alg = MatsubaraBackend(dimer(), start, SMALL)
        G1 = first_line(alg, start)
        S1 = level(alg, start, route, 1)
        K = alg.kernel(S1, G1)
        rng = np.random.default_rng(4)
        Y = inner_direction(alg, rng)
        k0 = SMALL.m_vertex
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
    g = Grids(beta=5.0, n_fermion=8, n_vertex=4, m_boson=16, m_vertex=2)        # an identity: any grids will do
    alg = MatsubaraBackend(dimer(), 'H', g)
    G1 = first_line(alg, 'H')
    Y = inner_direction(alg, np.random.default_rng(8))
    ok = True
    for route in ('il', 'gw'):
        K = alg.kernel(level(alg, 'H', route, 1), G1)
        res = GeneralSecondTangents(alg, K.leaf, Y, Y).along_map(K.out)
        dyn = np.stack([res[k][1] for k in range(len(g.vertex_m))])            # (O, Omega, z, y, n, N, N)
        static = np.stack([res[k][0][g.boson_index(g.vertex_m)] for k in range(len(g.vertex_m))])
        asym = max(np.abs(dyn - np.transpose(dyn, (1, 0, 3, 2, 4, 5, 6))).max() / np.abs(dyn).max(),
                   np.abs(static - np.transpose(static, (1, 0, 3, 2, 4, 5))).max() / np.abs(static).max())
        ok &= check(asym < ENGINE_SYMMETRY_TOL, f'(H) {route} route: the general engine with Z = Y (box parts in '
                    'both) is symmetric in its two directions and transfers (box and static parts)',
                    f'{asym:.1e} relative')
    return ok


def check_kernel_fd():
    ok = True
    for start, route, kind in (('H', 'gw', 'static'), ('HF', 'gw', 'static'), ('HF', 'il', 'box')):
        alg = MatsubaraBackend(dimer(), start, Numerics(hedin=dict(SMALL.section(), bse_tol=1e-13)))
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
        saved, spy, taken = tangents.USE_TRANSFER_SYMMETRY, tangents.Tangents._mirrored, []
        try:
            def recording(self, *args):
                taken.append(spy(self, *args))
                return taken[-1]
            tangents.Tangents._mirrored = recording
            filled = K2.apply(direction)
            tangents.Tangents._mirrored = spy
            tangents.USE_TRANSFER_SYMMETRY = False
            computed = K2.apply(direction)
        finally:
            tangents.USE_TRANSFER_SYMMETRY = saved
            tangents.Tangents._mirrored = spy
        err = np.abs(filled.dyn - computed.dyn).max() / np.abs(computed.dyn).max()
        ok &= check(err < MIRROR_TOL and any(taken), f'(H) {route} route: the cycle-3 kernel with the transfers -m '
                    'filled from +m equals the one computed in full', f'{err:.1e} relative, mirror taken '
                    f'{sum(taken)} of {len(taken)} times')
    return ok


def check_workers():
    """Two forked workers against one, bitwise, BLAS at one thread under both as the workers have it, and a nested
    fork inside a worker raising (fork_ranges patched to refuse a call where tangents._IN_WORKER is set)."""
    if cpus() < 2:
        print('  [skip] two workers need two CPUs')
        return True
    results, workers_seen = [], []
    real_fork = tangents.fork_ranges

    def guarded(*args, **kwargs):
        if tangents._IN_WORKER:
            raise RuntimeError('a forked worker forked again')
        return real_fork(*args, **kwargs)
    saved = tangents.USE_TRANSFER_SYMMETRY
    try:
        tangents.fork_ranges = guarded
        tangents.USE_TRANSFER_SYMMETRY = False
        with blas_single_threaded(min_threads=1):
            for workers in (1, 2):
                alg = MatsubaraBackend(dimer(), 'H', SMALL, n_workers=workers)
                G1 = first_line(alg, 'H')
                K2 = alg.kernel(level(alg, 'H', 'gw', 2), G1)
                results.append(K2.apply(symmetric_direction(alg)))
                workers_seen.append(alg.transfer_workers)
    finally:
        tangents.fork_ranges = real_fork
        tangents.USE_TRANSFER_SYMMETRY = saved
    same = (np.array_equal(results[0].dyn, results[1].dyn)
            and np.array_equal(results[0].static, results[1].static))
    return check(same and workers_seen == [1, 2], '(H) the cycle-3 kernel with two forked workers equals one worker '
                 'bitwise, and no worker forks again', f'bitwise: {same}, workers {workers_seen}')


def check_routes_at_cycle_three():
    """Cycle-based Gamma/W against cycle-based I/L at cycles 2 and 3 on the smallest grids (relative to Sigma^(n) -
    Sigma^(0)), which reads R4 and R5 at every outer transfer, and a direct probe of Tangents._shifted_apply at O = 1:
    one vertex tangent at a single transfer w must meet K at w + O, as K.apply on the direction placed at w + O."""
    alg = MatsubaraBackend(dimer(), 'H', TINY)
    gw, il = run_cycles(alg, 'cb_gw', 'H', 3), run_cycles(alg, 'cb_il', 'H', 3)
    err = []
    for n in (2, 3):
        s_il = il.sigmas[n].at_grid()
        err.append(np.abs(gw.sigmas[n].at_grid() - s_il).max() / np.abs(s_il - il.sigmas[0].at_grid()).max())
    ok = check(err[0] < ROUTES_TOL[0] and err[1] < ROUTES_TOL[1], '(H) cycle-based Gamma/W = cycle-based I/L at cycles '
               '2 and 3, to the box\'s truncation', f'{err[0]:.1e} at cycle 2, {err[1]:.1e} at cycle 3 relative')
    # the probe: the vertex tangent at w = 0 (static) and w = 0 (box), the outer transfer O = 1
    g, N = alg.grids, alg.ctx.N
    G1 = first_line(alg, 'H')
    K = alg.kernel(level(alg, 'H', 'gw', 1), G1)
    engine = tangents.Tangents(alg, tangents.Seed(K.line, symmetric_direction(alg)))
    rng = np.random.default_rng(9)
    nb, nvb, nv = len(g.boson_m), len(g.vertex_m), g.n_vertex
    Xs = np.zeros((nb, 1, N, N), dtype=complex)
    Xd = np.zeros((nvb, 1, 2 * nv, N, N), dtype=complex)
    Xs[g.boson_index(0)] = rng.normal(size=(1, N, N))
    Xd[g.m_vertex] = rng.normal(size=(1, 2 * nv, N, N))
    O = 1
    out_s, out_d = engine._shifted_apply(K, Xs, Xd, O)
    Ys, Yd = np.zeros_like(Xs), np.zeros_like(Xd)
    Ys[g.boson_index(O)], Yd[g.m_vertex + O] = Xs[g.boson_index(0)], Xd[g.m_vertex]
    ref = K.apply(ThreePoint(alg.ctx, False, Ys, Yd))
    gap = max(np.abs(out_s[g.boson_index(0)] - ref.static[g.boson_index(O)]).max(),
              np.abs(out_d[g.m_vertex] - ref.dyn[g.m_vertex + O]).max())
    return ok & check(gap == 0.0, 'Tangents._shifted_apply at O = 1 reads K at w + O (against K.apply on the direction '
                      'placed there)', f'difference {gap:.1e}')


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
    print('\n-- 6. the cycle-based routes at cycle 3, and the shift w + O')
    ok &= check_routes_at_cycle_three()
    print('\nALL PASSED' if ok else '\nFAILURES DETECTED')
    return ok


def test_hedin_cycles_cycle3_kernels():
    assert run()


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
