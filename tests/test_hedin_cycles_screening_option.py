"""SG-Gamma/W's screening on the linearized line, run_cycles(..., screening='linearized') (milestone 4, fast).

SG-Gamma/W builds W^(n) from P^(n) = -i G^(n-1) G^(n-1) Gamma^(n), the density response of the Dyson line. The line's
electron number responds from second order in dSigma = Sigma^(n-1) - Sigma^(0) on, so a source induces a net
charge (the charge repair note, 2026-11-27). The option builds W^(n) from P_lin^(n), the density response of the
linearized line G^(0) + G^(0) dSigma G^(0), which conserves charge where dSigma is Phi-derivable in G^(0).

1. P_lin against the bubble on the Dyson line: with G_eps the Dyson line of eps dSigma and Gamma_eps = Gamma^(1) +
   eps (Gamma^(2) - Gamma^(1)), f(eps) = (1/beta) sum_nu G_eps(nu + Omega) Gamma_eps G_eps(nu), and the per-source
   response of the linearized line is f(0) + f'(0) (f' by a fourth-order difference, step 1e-3). On H2/6-31G from
   both starts, at three transfers, to 1e-8 relative (measured 1.0e-10 from 'H' and 1.5e-12 from 'HF').
2. The charge it conserves: on H2/STO-3G at lambda = 0.1 (v -> lambda v) and a box of 32 transfers, the net
   charge of the screening's response (the diagnostic bubble_charge) from 'H' falls to below a tenth of the Dyson
   line's (measured 3.65e-5 to 1.66e-6 of the start bubble's largest induced density, the rest the box's cut),
   and from 'HF' it stays (measured 2.35e-6 both): from 'HF' the linearized line's electron number responds at
   first order, since the cycle-1 self-energy Sigma_TDHF@L_TDHF is not Phi-derivable (at full coupling both
   screenings leak 1.3e-3 to 1.5e-3 at boxes of 16 and 32, where the leak no longer falls with the box).
3. Exactness kept: P_lin - P^(2) scales as dSigma^2 (lambda^2 from 'H', lambda^4 from 'HF', extrapolated slopes),
   and Sigma^(2) changes at lambda^4 from 'H' and lambda^6 from 'HF', beyond cycle 2's exact orders (v^2, v^3)
   (measured 1.97 and 3.97 from 'H', 4.00 and 6.00 from 'HF').
4. With other_hartree: a run with screening='linearized' and hartree='line' turns into the run with both
   linearized (to 1e-12), and the screening is kept.
5. Refusals: an unknown screening, 'linearized' for SG-I/L and the cycle-based schemes and with lag=False, and a
   backend without linearized_polarizability (the 0-D one).

Run: python tests/test_hedin_cycles_screening_option.py (23 s), or under pytest.
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import numpy as np
from pyscf import gto, scf

from test_hedin_cycles_matsubara import check
from test_hedin_cycles_tier2 import LAMBDAS
from src.SingleReference.HedinCycles import other_hartree, run_cycles, zero_d
from src.SingleReference.HedinCycles.matsubara.backend import Legs, MatsubaraBackend, SelfEnergy, ThreePoint
from src.SingleReference.HedinCycles.matsubara.grids import Grids
from src.SingleReference.HedinCycles.matsubara.systems import from_pyscf

SMALL = Grids(beta=20.0, n_fermion=64, n_vertex=8, m_boson=64, m_vertex=4)
#: the box of 32 transfers, where the box's own cut of the leak is small (beta = 40 / Ha)
BOX = Grids(beta=40.0, n_fermion=512, n_vertex=32, m_boson=512, m_vertex=32)
#: the order of a scaling test: within this of its order (extrapolated slope 2 s_2 - s_1)
SLOPE_TOL = 0.15
#: other_hartree against the second run, Sigma^(2) at the four lowest frequencies (measured 2.2e-16)
OTHER_HARTREE_TOL = 1e-12


def molecule(basis):
    mf = scf.RHF(gto.M(atom='H 0 0 0; H 0 0 0.74', basis=basis, verbose=0)).run(conv_tol=1e-12)
    return from_pyscf(mf, f'H2/{basis}', spin_adapted=True)


def slopes(v):
    s1, s2 = np.log2(v[0] / v[1]), np.log2(v[1] / v[2])
    return s1, s2, 2 * s2 - s1


def check_against_the_dyson_bubble():
    ok = True
    for start in ('H', 'HF'):
        alg = MatsubaraBackend(molecule('6-31g'), start, SMALL)
        hist = run_cycles(alg, 'sg_gw', start, 2)
        ds, g1, g2, ctx = hist.sigmas[1] - hist.sigmas[0], hist.legs.vertex, hist.vertices[2], alg.ctx
        s1 = np.stack([g1.static_at(k) for k in ctx.grids.boson_m])
        s2 = np.stack([g2.static_at(k) for k in ctx.grids.boson_m])

        def f(eps, m):
            line = alg.dyson(SelfEnergy(ctx, eps * ds.static, None if ds.dyn is None else eps * ds.dyn))
            vertex = ThreePoint(ctx, False, s1 + eps * (s2 - s1), None if g2.dyn is None else eps * g2.dyn)
            return Legs(line, vertex).pair_density(m)
        worst, h = 0.0, 1e-3
        for m in (0, 1, 3):
            deriv = (8 * (f(h, m) - f(-h, m)) - (f(2 * h, m) - f(-2 * h, m))) / (12 * h)
            taylor = f(0.0, m) + deriv
            worst = max(worst, np.abs(alg.linearized_pair_density(g2, ds, hist.legs, m) - taylor).max()
                        / np.abs(taylor).max())
        ok &= check(worst < 1e-8, f'H2/6-31G ({start}): the linearized line\'s response is f(0) + f\'(0) of the '
                    'bubble on the Dyson line', f'{worst:.1e} relative')
    return ok


def check_conservation():
    base = molecule('sto-3g').scaled(0.1)
    rows = {}
    for start in ('H', 'HF'):
        alg = MatsubaraBackend(base, start, BOX)
        scale = max(np.abs(Legs(alg.line0, ThreePoint(alg.ctx, True)).pair_density(m)).max() for m in (1, 2, 4))
        rows[start] = [run_cycles(alg, 'sg_gw', start, 2, screening=s).diagnostics[2]['bubble_charge'] / scale
                       / alg.ctx.spin for s in ('line', 'linearized')]
    h, hf = rows['H'], rows['HF']
    return check(h[1] < 0.1 * h[0] and abs(hf[1] - hf[0]) < 0.2 * hf[0],
                 "on the linearized line the screening's leak from 'H' falls below a tenth of the Dyson line's, "
                 "and from 'HF' it stays", f'H {h[0]:.1e} to {h[1]:.1e}, HF {hf[0]:.1e} to '
                 f'{hf[1]:.1e} (box of 32, lambda = 0.1)')


def check_exactness():
    ok = True
    base = molecule('sto-3g')
    low = slice(SMALL.n_fermion, SMALL.n_fermion + 4)
    for start, p_order, s_order in (('H', 2, 4), ('HF', 4, 6)):
        dp, ds = [], []
        for lam in LAMBDAS:
            alg = MatsubaraBackend(base.scaled(lam), start, SMALL)
            a = run_cycles(alg, 'sg_gw', start, 2)
            b = run_cycles(alg, 'sg_gw', start, 2, screening='linearized')
            P = alg.polarizability(a.lines[1], a.vertices[2]).data
            P_lin = b.screened[2].recipe[1].data
            dp.append(np.linalg.norm(P_lin - P) / np.linalg.norm(P))
            ds.append(np.linalg.norm(b.sigmas[2].at_grid()[low] - a.sigmas[2].at_grid()[low]))
        sp, ss = slopes(dp), slopes(ds)
        ok &= check(abs(sp[2] - p_order) < SLOPE_TOL and abs(ss[2] - s_order) < SLOPE_TOL,
                    f'({start}) P_lin - P^(2) scales as lambda^{p_order} and Sigma^(2) changes at lambda^{s_order}',
                    f'extrapolated slopes {sp[2]:.2f} and {ss[2]:.2f}')
    return ok


def check_other_hartree():
    alg = MatsubaraBackend(molecule('sto-3g'), 'H', SMALL)
    made = other_hartree(alg, run_cycles(alg, 'sg_gw', 'H', 2, screening='linearized'))
    want = run_cycles(alg, 'sg_gw', 'H', 2, screening='linearized', hartree='linearized')
    low = slice(SMALL.n_fermion, SMALL.n_fermion + 4)
    diff = np.abs(made.sigmas[2].at_grid()[low] - want.sigmas[2].at_grid()[low]).max()
    return check(diff < OTHER_HARTREE_TOL and made.screening == 'linearized' and made.hartree == 'linearized',
                 'other_hartree keeps the linearized screening', f'{diff:.1e}')


def refused(fn, text, kinds=(ValueError, TypeError)):
    try:
        fn()
    except kinds as err:
        return text in str(err)
    return False


def check_refusals():
    alg = MatsubaraBackend(molecule('sto-3g'), 'HF', SMALL)
    ok = check(refused(lambda: run_cycles(alg, 'sg_gw', 'HF', 2, screening='dyson'), 'unknown screening'),
               'an unknown screening is refused')
    ok &= check(all(refused(lambda s=s: run_cycles(alg, s, 'HF', 2, screening='linearized'), "is SG-Gamma/W's")
                    for s in ('sg_il', 'cb_gw', 'cb_il')),
                "screening='linearized' is refused for SG-I/L and the cycle-based schemes")
    ok &= check(refused(lambda: run_cycles(alg, 'sg_gw', 'HF', 2, lag=False, screening='linearized'),
                        'needs lag=True'), "screening='linearized' is refused with lag=False")
    ok &= check(refused(lambda: run_cycles(zero_d.ZeroDBackend(), 'sg_gw', 'H', 2, screening='linearized'),
                        'linearized_polarizability'), 'the 0-D backend refuses it')
    return ok


def run():
    warnings.simplefilter('ignore')
    print('-- 1. against the bubble on the Dyson line')
    ok = check_against_the_dyson_bubble()
    print('\n-- 2. the charge it conserves')
    ok &= check_conservation()
    print('\n-- 3. exactness')
    ok &= check_exactness()
    print('\n-- 4. with other_hartree')
    ok &= check_other_hartree()
    print('\n-- 5. refusals')
    ok &= check_refusals()
    print('\nALL PASSED' if ok else '\nFAILURES DETECTED')
    return ok


def test_hedin_cycles_screening_option():
    assert run()


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
