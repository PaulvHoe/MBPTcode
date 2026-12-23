"""The closed boson sums of the Hedin cycles' Matsubara backend (cost lever 2, Numerics.hedin.closed_boson_sums,
matsubara/dlr.py, fast). Every run here takes the switch on unless it says otherwise. He/cc-pVDZ runs at beta = 30 /
gap with the counts 165,14,M,14 (the fermion grid to 80 Ha, the vertex box twice the level span, Lambda = 89).

1. The sums in closed form against digamma sums in mpmath (60 digits): a pole column's sum over every integer,
   sum_w K(w + t, x) / (i nu_{n+w} - xi) = dlr.fermi_closed at nu_{n-t}, at four betas (11.6 to 1000), x from
   -1000 / beta to 700 / beta with 0 and 2e-4, xi from -1.9 to 2.7 Ha, t in {0, 7, -14} and n in {-30, 0, 12}, to
   CLOSED_TOL of the term scale (beta/2) / |x + i nu_{n-t} - xi|; the constant column's limit -(beta/2) tanh(beta xi /
   2) against its symmetric partial sums; and the tail's pair sums over every w (dlr.pair_tau and the grid's part)
   against three-pole digamma sums, for a pair of levels split by 0 to 0.1 Ha (below and above HEDIN_CONFLUENT_PAIR),
   at the transfers 0 and 3, to CLOSED_TOL of the sum of the terms' moduli.
2. Exactness: Sigma^(1) at m_boson 56 against the closed forms of cycle 1 (closed_forms.Cycle1) at every fermion point,
   to EXACT_TOL of its largest value, where the switch off misses by more than 1e-4; and SG-I/L's Sigma^(2) at m_boson
   56 against the switch off at m_boson 448 and 896 with a Richardson step (8 S(896) - S(448)) / 7 (today's error falls
   as m_boson^-3), to RICHARDSON_LOW_TOL at the lowest ten points and RICHARDSON_TOL over all (the step's own error).
3. The O = 0 identity: the tangent of Sigma^(1) along a static direction of the start line at the transfer 0 against
   central finite differences of the backend's Sigma^(1), both routes, to O0_TOL, with the switch on (the final sums'
   DLR tail, S1's tail and step B together) as with it off.
4. The grid check: at m_boson = 2 m_vertex (28) the backend raises 'hedin_closed_sums_grid', naming the smallest grid
   the check passes, takes no closed sums, and gives the switch-off run of SG-Gamma/W bitwise. The start's diagnostics
   report it (closed_sums False and the check's value), and the switch-off run's carry today's keys alone. At 56 the
   check passes, and step B's nodes lie on the rows where their summands exist (S3: |w| <= m_boson - |O|, S2: w + O on
   the grid).
5. The held-out residual of the final sums: in SG-Gamma/W at n_fermion 40 (nu_max 19 Ha below omega_M 27 Ha) it
   raises 'hedin_dlr_tail_fit', at 165 it stays below HEDIN_DLR_TAIL_FIT_TOL, and in SG-I/L it is rounding.
6. The paths off: the switch off by default (and left out of Numerics' identity there), w_order '1,4' and a run of
   three cycles (the Hubbard dimer at U = t) each sum as the switch off does, bitwise, and a later run of two cycles on
   the same backend takes the closed sums again. From 'H' the sums take the Hartree levels' window, and Sigma^(1)
   matches Cycle1 from 'H' to EXACT_TOL.
7. Workers and time reversal: cycle 2 of SG-Gamma/W with n_workers = 2 equals n_workers = 1 bitwise, with the same
   path counts (kept in the parent) and residual, at one BLAS thread (skipped where this process may run on one CPU);
   and with the transfers -m filled from +m (tangents.USE_TRANSFER_SYMMETRY) Sigma^(2) of both SG schemes matches the
   full box to MIRROR_TOL.
8. The memory model: MatsubaraBackend._closed_bytes is (0, 0) with the switch off and the formula of its docstring with
   it on; a cycle-2 run of SG-Gamma/W holds (tracemalloc's peak) at most the switch-off run's peak plus the model's
   closed-sum terms (step B adds its node weights only, never a copy of the vertex box: the run holds less than the
   switch-off run, measured 38.7 against 72.5 MB, as step B skips the boson grid's chain, 46.0 MB with each of its
   sums computing its own nodes); and at a tile of 2e-6 GB, where step B meets its nodes one position at a time,
   Sigma^(2) is the one-block run's to MIRROR_TOL.
9. The quasiparticles at tier B's ratio (m_boson = 4 m_vertex), the HOMO and LUMO only (lever 2's review, C.7: the
   deep levels' continuation moves them by more than the sums do). In cycle 2 of both SG schemes, Sigma^(2) with the
   switch on at m_boson 56 against 112 at the continuation's points (the HOMO's and LUMO's diagonal at the lowest
   HEDIN_QP_PADE_POINTS Matsubara points) to SIGMA2_GRID_TOL, and in cycles 1 and 2 each level is a quasiparticle,
   with the switch on and off at 56 in cycle 1 and on at 56 and 112 in cycle 2. The quasiparticle energies' shifts are
   printed, not checked: the continuation moves a root by more than Sigma moves (SIGMA2_GRID_TOL's comment), and
   today's sums move cycle 2's HOMO and LUMO on He by 1 to 7 meV between m_boson 56 and 896, with negative-weight and
   instability flags at large m_boson, so they are no reference there.
10. Step B's shared nodes (tangents.SHARED_STEPB_NODES): in cycle 2 of SG-Gamma/W the vertex tangent and its
   triangle compute each position of the union of S2's and S3's nodes once (PerTransfer.at counted where its key
   changes, Tangents._triangle behind the shared triangle's cache), and W's tangents (the screened and the bare
   polarizability's) S2's nodes alone, twice in all, where each sum computing its own meets the vertex tangent at both
   sets. Sigma^(2) matches that run's to MIRROR_TOL. SG-I/L, with S3 alone, computes S3's nodes.
11. A start past an instability, whose response has poles off the real axis. The sum of such a pole's column over every
   integer, simple and double (dlr.off_axis_closed), against digamma sums as in check 1, at poles from 0.3 to 5 boson
   spacings from the axis and one on a boson frequency. The poles MatsubaraBackend.start_off_axis_poles finds: none on
   He, the singlet's pair +-i sqrt(0.21) of a two-level model (two_level) and the exchange ladder's pair of the Hubbard
   dimer at U = 3t, the same in spin orbitals. The O = 0 identity of check 3 on the model, whose singlet poles are
   double there. And Sigma^(2) with the closed sums against the switch off at 4 and 8 times the boson grid with a
   Richardson step: SG-I/L on the model and SG-Gamma/W on the dimer with two unlike sites, each to OFF_AXIS_TOL, where
   real poles alone (start_off_axis_poles returning none) miss by more than OFF_AXIS_MISS. The grid check sees the
   poles: a basis without their columns fails it. Those poles lie 4.4 and more boson spacings from the axis, where F2, BN
   and C2 have theirs at 1.3 to 2.4 spacings. The model at beta = 20 / Ha has them at 1.7: there SG-I/L's Sigma^(2) does
   not move with the boson grid to NEAR_POLE_TOL, and real poles alone miss it by more than NEAR_POLE_MISS. SG-I/L's
   cycle 2 on the model gives the plain run's Sigma^(2) to PATHS_TOL in a target column, on the pairs that carry weight
   (two of its four) and in the blocks of its two irreps, and with one of its three factors cut it does not move with the
   boson grid to PATHS_TOL, where the poles of the whole kernel would miss it by more than NEAR_POLE_MISS.

Run: python tests/test_hedin_cycles_closed_sums.py (about 35 s on one BLAS thread, two forked workers for a second),
or under pytest.
"""
import os
import sys
import tracemalloc
import warnings
from collections import Counter

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import mpmath as mp
import numpy as np
from pyscf import gto, scf

from test_hedin_cycles_matsubara import check
from test_hedin_cycles_speedups import cpus
from src.Base.numerics.constants import HARTREE_TO_EV, HEDIN_DLR_TAIL_FIT_TOL, HEDIN_STEPB_FIT_TOL
from src.Base.numerics.numerics import Numerics
from src.Base.utils.parallel.threads import blas_single_threaded
from src.SingleReference.HedinCycles import run_cycles
from src.SingleReference.HedinCycles.closed_forms.compare import backend_delta_sigma, fermion_points
from src.SingleReference.HedinCycles.closed_forms.cycle1 import Cycle1
from src.SingleReference.HedinCycles.matsubara import dlr, tangents
from src.SingleReference.HedinCycles.matsubara.backend import Context, Line, MatsubaraBackend, ThreePoint
from src.SingleReference.HedinCycles.matsubara.grids import Grids
from src.SingleReference.HedinCycles.matsubara.quasiparticles import quasiparticles
from src.SingleReference.HedinCycles.matsubara.systems import System, from_pyscf, hubbard_dimer, spin_orbital
from src.SingleReference.HedinCycles.matsubara.tangents import Seed, Tangents
from src.SingleReference.HedinCycles.schemes import gw_level, il_level, start_level

#: the closed sums against digamma sums, of the term scale (measured up to 8.4e-16 for the columns and 5.9e-14 for the
#: pair sums at a split of 5e-13 Ha, 1.2e-15 at the other splits, on the prototypes of 2026-12-14)
CLOSED_TOL = 1e-12
#: Sigma^(1) against Cycle1, relative to its largest value (measured 4.8e-13 on the prototype)
EXACT_TOL = 1e-11
#: SG-I/L's Sigma^(2) at m_boson 56 against today's Richardson limit, relative to its largest value, at the lowest ten
#: points and over all (measured 5.7e-11 and 6.7e-8: the second is the Richardson step's own error, 3.6e-6 from 224
#: and 448)
RICHARDSON_LOW_TOL = 1e-9
RICHARDSON_TOL = 1e-6
#: the tangent at O = 0 against central finite differences at eta = 1e-5, relative (the difference's own error:
#: measured 8.8e-11 and 9.2e-11 with the switch on, 8.5e-11 off, and 5e-5 to 1e-4 on the prototype with the sums
#: mixed)
O0_TOL = 1e-8
#: rounding, relative: the mirrored transfers against the full box, step B's nodes in blocks of one position against
#: one block, and step B's shared nodes against each sum's own
MIRROR_TOL = 1e-13
#: cycle 2's Sigma^(2) with the switch on at m_boson 56 against 112 at the continuation's points (the HOMO's and LUMO's
#: diagonal of dSigma^(2) = Sigma^(2) - Sigma^(0) at the lowest HEDIN_QP_PADE_POINTS Matsubara points, as
#: quasiparticles._fit takes them), relative to its largest value there: SG-I/L at step B's accuracy (measured 4.8e-11
#: and 9.1e-11), SG-Gamma/W at the final sums' DLR-tail floor (4.4e-6 and 5.1e-6, check 5's residual). The roots are
#: not checked (until 2026-12-18 they were, to 0.5 meV): the AAA continuation moves them by more than Sigma moves. On
#: He the spread of a root over 20 draws of relative noise 1e-15 on the fit's values reaches 0.41 meV in cycle 1 and
#: 7.6 meV in cycle 2 (SG-I/L's LUMO), and ADA's Sigma^(2), within 4e-14 of the workstation's, moved SG-I/L's LUMO by
#: 0.6 to 0.8 meV (ADA job 1002757, where this check failed at 1.27 meV against 0.15 on the workstation)
SIGMA2_GRID_TOL = dict(sg_il=1e-9, sg_gw=1e-5)
#: Sigma^(2) on an unstable start with the closed sums against the switch off's Richardson limit, relative to its largest
#: value (check 11: measured 6.8e-10 for SG-I/L on the two-level model and 8.3e-7 for SG-Gamma/W on the dimer, where the
#: Richardson limit itself is no better), and what real poles alone miss by at least (measured 4.5e-2 and 4.7e-4)
OFF_AXIS_TOL = 5e-6
OFF_AXIS_MISS = 5e-5
#: the same with the poles 1.7 boson spacings from the axis, at m_boson 96 against 192 (measured 9.9e-14), and what real
#: poles alone miss by at least there (measured 1.0e-9 at 96)
NEAR_POLE_TOL = 1e-11
NEAR_POLE_MISS = 1e-10
#: the same start's Sigma^(2) through the other paths of a run against the plain one, relative to its largest value
PATHS_TOL = 1e-10
#: the tangent at O = 0 on the two-level model against central finite differences at eta = 1e-6, relative (measured 2.1e-9
#: with the closed sums and 1.5e-9 without them, the difference's own error, 1.3e-7 at eta = 1e-5, and 2.2e-4 with
#: real poles alone)
OFF_AXIS_O0_TOL = 1e-7
#: Numerics' identity by default and with hedin=dict(beta=10.0, m_boson=56), as the code without the switch writes
#: them: since the merge of ArnoFoerster/MBPTcode main (c66a10c), whose sections and fields moved every identity, the
#: code of that merge with closed_boson_sums taken out (the default is his main's own)
DEFAULT_IDENTITY = 'a73300b5c5681d4c10e647256712a44c7a3435a805233da7bae3e0e0084aa375'
HEDIN_IDENTITY = '574245289b9edf0c7aea1ec15668f56c8551eded661ad593691736748aa237cc'
HE_COUNTS = dict(n_fermion=165, n_vertex=14, m_vertex=14)
DIMER_GRIDS = dict(beta=10.0, n_fermion=64, n_vertex=8, m_boson=48, m_vertex=4)
_CACHE = {}


def he():
    """He/cc-pVDZ in spatial orbitals and beta = 30 / gap."""
    if 'he' not in _CACHE:
        mf = scf.RHF(gto.M(atom='He 0 0 0', basis='cc-pvdz', verbose=0)).run(conv_tol=1e-12)
        e = mf.mo_energy
        _CACHE['he'] = (from_pyscf(mf, 'He/cc-pVDZ', spin_adapted=True), 30.0 / (e[1] - e[0]))
    return _CACHE['he']


def he_backend(m_boson, closed=True, start='HF', n_fermion=None, factor_cut=None, w_order='4,1', n_workers=1):
    system, beta = he()
    counts = dict(HE_COUNTS, n_fermion=n_fermion or HE_COUNTS['n_fermion'], m_boson=m_boson)
    return MatsubaraBackend(system, start, Numerics(hedin=dict(beta=beta, factor_cut=factor_cut,
                                                               closed_boson_sums=closed, **counts)),
                            w_order=w_order, n_workers=n_workers)


def flags_of(flags):
    return [f['flag'] for f in flags]


def rel(a, b):
    return float(np.abs(np.asarray(a) - np.asarray(b)).max() / np.abs(np.asarray(b)).max())


def same(h1, h2, cycles):
    """Whether two runs' self-energies are bitwise equal at every cycle."""
    return all(np.array_equal(h1.sigmas[c].at_grid(), h2.sigmas[c].at_grid()) for c in range(cycles + 1))


# ---------------------------------------------------------------------------- 1. the sums in closed form
def mp_poles_sum(coef, poles):
    """sum over every integer w of sum_k coef_k / (w + poles_k), for sum_k coef_k = 0: sum_k coef_k [psi(1 - p_k) -
    psi(p_k)]."""
    return sum(c * (mp.psi(0, 1 - p) - mp.psi(0, p)) for c, p in zip(coef, poles))


def mp_nu(n, beta):
    return (2 * mp.mpf(n) + 1) * mp.pi / mp.mpf(beta)


def mp_column_sum(x, t, n, xi, beta):
    """sum_w K(w + t, x) / (i nu_{n+w} - xi) by partial fractions in w: K(w + t, x) = tanh(beta x / 2) beta / (-2 pi i)
    / (w + t + p), p = i beta x / (2 pi), and 1 / (i nu_{n+w} - xi) = beta / (2 pi i) / (w + q), q = n + 1/2 + i beta
    xi / (2 pi). The column x = 0 is beta / 2 at w = -t."""
    beta = mp.mpf(beta)
    if x == 0:
        return beta / 2 / (1j * mp_nu(n - t, beta) - mp.mpf(xi))
    x, xi = mp.mpf(x), mp.mpf(xi)
    p = t + 1j * beta * x / (2 * mp.pi)
    q = mp.mpf(n) + mp.mpf(1) / 2 + 1j * beta * xi / (2 * mp.pi)
    pref = mp.tanh(beta * x / 2) * (beta / (-2j * mp.pi)) * (beta / (2j * mp.pi))
    return pref * mp_poles_sum([1 / (q - p), -1 / (q - p)], [p, q])


def mp_pair_sum(L, n, m, xa, xb, beta):
    """sum_w K(w, L) / ((i nu_{n+w+m} - xa)(i nu_{n+w} - xb)) by partial fractions over three poles in w."""
    beta, L = mp.mpf(beta), mp.mpf(L)
    p = 1j * beta * L / (2 * mp.pi)
    qa = mp.mpf(n + m) + mp.mpf(1) / 2 + 1j * beta * xa / (2 * mp.pi)
    qb = mp.mpf(n) + mp.mpf(1) / 2 + 1j * beta * xb / (2 * mp.pi)
    pref = mp.tanh(beta * L / 2) * (beta / (-2j * mp.pi)) * (beta / (2j * mp.pi)) ** 2
    return pref * mp_poles_sum([1 / ((qa - p) * (qb - p)), 1 / ((p - qa) * (qb - qa)), 1 / ((p - qb) * (qa - qb))],
                               [p, qa, qb])


def check_closed_sums():
    mp.mp.dps = 60
    worst = 0.0
    for beta in (11.598, 55.41, 166.0, 1000.0):
        for x in (-7.9, -1.3, -1e-3, 0.0, 2e-4, 0.4, 3.0, 700.0 / beta, -1000.0 / beta):
            for t in (0, 7, -14):
                for xi in (-1.9, 0.0, 0.4, 2.7):
                    for n in (-30, 0, 12):
                        ours = complex(dlr.fermi_closed(x, xi, dlr.nu_of(n - t, beta), beta))
                        scale = beta / 2 / abs(x + 1j * float(mp_nu(n - t, beta)) - xi)
                        worst = max(worst, abs(ours - complex(mp_column_sum(x, t, n, xi, beta))) / scale)
    const = 0.0
    for beta in (11.598, 166.0):
        for xi in (-1.9, 0.1, 2.7):
            limit = -beta / 2 * np.tanh(beta * xi / 2)
            series = float(mp.nsum(lambda k: -2 * xi / (mp_nu(k, beta) ** 2 + xi ** 2), [0, mp.inf]))
            const = max(const, abs(limit - series) / abs(limit))
    ok = check(worst <= CLOSED_TOL and const <= CLOSED_TOL, 'a pole column\'s sum over every integer (fermi_closed) '
               'and the constant column\'s limit against digamma sums', f'{worst:.1e} of the term scale over 1296 '
               f'cases, the constant column {const:.1e} relative')
    pair = 0.0
    M, base = 8, -0.6
    for beta in (11.598, 55.41):
        g = Grids(beta, 40, 4, M, 2)
        ctx = Context(g, 0.0, np.random.default_rng(3).normal(size=(2, 4, 4)))
        wl, nb = np.array([-2.5, 0.05, 1.7]), np.array([-3, 0, 2])
        for d in (0.0, 1e-14, 5e-13, 2e-12, 1e-9, 1e-3, 0.1):
            G = Line(ctx, np.diag([base, base + d, 0.4, 1.1]))
            xx = G.x
            for m in (0, 3):
                w = np.arange(-M, M + 1)
                Kw = dlr.kernel(w, wl, beta)
                ga = 1.0 / (1j * g.nu(nb[:, None] + w[None, :] + m)[:, :, None] - xx)
                gb = 1.0 / (1j * g.nu(nb[:, None] + w[None, :])[:, :, None] - xx)
                S = dlr.pair_tau(G, nb, m, M, wl, 2) + np.einsum('wl,iwa,iwb->liab', Kw, ga, gb)
                l1 = np.einsum('wl,iwa,iwb->liab', np.abs(Kw), np.abs(ga), np.abs(gb))
                for li, L in enumerate(wl):
                    for ii, n in enumerate(nb):
                        for a, b in ((0, 1), (1, 0), (0, 0), (0, 2), (2, 3)):
                            xa, xb = mp.mpf(float(xx[a])), mp.mpf(float(xx[b]))
                            if m == 0 and xa == xb:
                                xb += mp.mpf('1e-40')
                            ref = complex(mp_pair_sum(float(L), int(n), m, xa, xb, beta))
                            pair = max(pair, abs(S[li, ii, a, b] - ref) / l1[li, ii, a, b])
    return ok & check(pair <= CLOSED_TOL, 'the tail\'s pair sums over every w (pair_tau and the grid\'s part) against '
                      'three-pole digamma sums, a pair split by 0 to 0.1 Ha', f'{pair:.1e} of the terms\' moduli')


# ---------------------------------------------------------------------------- 2. exactness
def check_exactness():
    n = np.arange(HE_COUNTS['n_fermion'])
    errs = {}
    for closed in (True, False):
        alg = he_backend(56, closed)
        ref = Cycle1.from_backend(alg).sigma()(fermion_points(alg, n))
        errs[closed] = rel(backend_delta_sigma(run_cycles(alg, 'sg_il', 'HF', 1), alg, 1, n), ref)
    ok = check(errs[True] <= EXACT_TOL and errs[False] > 1e-4, 'Sigma^(1) at m_boson 56 against the closed forms of '
               'cycle 1 (Cycle1), where the boson grid with today\'s tails misses', f'{errs[True]:.1e} on, '
               f'{errs[False]:.1e} off')
    today = {M: run_cycles(he_backend(M, False, factor_cut=1e-3), 'sg_il', 'HF', 2).sigmas[2] for M in (448, 896)}
    ours = run_cycles(he_backend(56, factor_cut=1e-3), 'sg_il', 'HF', 2).sigmas[2]
    nf = HE_COUNTS['n_fermion']
    rich = {part: (8 * np.asarray(getattr(today[896], part)) - np.asarray(getattr(today[448], part))) / 7
            for part in ('static', 'dyn')}
    dyn = np.asarray(ours.dyn)
    low = rel(dyn[nf:nf + 10], rich['dyn'][nf:nf + 10]) * np.abs(rich['dyn'][nf:nf + 10]).max() / np.abs(
        rich['dyn']).max()
    top, static = rel(dyn, rich['dyn']), rel(ours.static, rich['static'])
    return ok & check(low <= RICHARDSON_LOW_TOL and max(top, static) <= RICHARDSON_TOL, 'SG-I/L\'s Sigma^(2) at '
                      'm_boson 56 against today\'s at 448 and 896 with a Richardson step', f'the dynamic part '
                      f'{low:.1e} at the lowest ten points and {top:.1e} over all, the static part {static:.1e}')


# ---------------------------------------------------------------------------- 3. the O = 0 identity
def o0_errors(alg, eta=1e-5):
    """{route: error} of the tangent of Sigma^(1) along a static direction of the start line at O = 0 against central
    finite differences of Sigma^(1) with the step eta (as test_hedin_cycles_matsubara.tangent_errors)."""
    g, N = alg.grids, alg.ctx.N
    S0 = start_level(alg, 'HF')
    box = g.vertex_n + g.n_fermion
    Y = np.random.default_rng(1).normal(size=(N, N))
    Y = Y + Y.T
    Ys = np.zeros((len(g.boson_m), 1, N, N), dtype=complex)
    Ys[g.boson_index(0), 0] = Y
    out = {}
    for route, level in (('Gamma/W', gw_level), ('I/L', il_level)):
        def full(G):
            return alg.sigma_h(G) + level(alg, S0)(G)
        tan = Tangents(alg, Seed(alg.line0, ThreePoint(alg.ctx, False, Ys)))(full(alg.line0))
        fd = [full(Line(alg.ctx, np.diag(alg.e) + s * eta * Y)).at_grid() for s in (1, -1)]
        fd = (fd[0] - fd[1]) / (2 * eta)
        ours = tan.static[g.boson_index(0), 0][None] + tan.dyn[g.m_vertex, 0]
        out[route] = rel(ours, fd[box])
    return out


def check_o0_identity():
    on, off = he_backend(56), he_backend(56, False)
    e_on, e_off = o0_errors(on), o0_errors(off)
    paths = dict(on.closed_sums_info['paths'])
    return check(max(e_on.values()) <= O0_TOL and max(e_off.values()) <= O0_TOL
                 and paths.get('tangent: closed sums with step B', 0) == 2, 'the tangent at O = 0 is the derivative of '
                 'the final sum, with the closed sums (step B and both tails) as without them',
                 f'on {e_on}, off {e_off}, the tangents\' paths {paths}')


# ---------------------------------------------------------------------------- 4. the grid check
def check_grid():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        bad, off = he_backend(28), he_backend(28, False)
    info = bad.closed_sums_info
    ran_bad, ran_off = run_cycles(bad, 'sg_gw', 'HF', 2), run_cycles(off, 'sg_gw', 'HF', 2)
    named = 'hedin_closed_sums_grid' in flags_of(bad.numerical_flags) and 'by the check' in info.get('off', '')
    ok = check(named and bad.closed_sums() is None and same(ran_bad, ran_off, 2)
               and 'hedin_closed_sums_grid' in flags_of(ran_bad.numerical_flags),
               'at m_boson = 2 m_vertex the grid check flags the backend, which sums as with the switch off, bitwise',
               f"check {info['stepb_fit']:.1e}: {info.get('off', '')[-60:]}")
    keys = {'closed_sums', 'stepb_fit', 'dlr_tail_residual'}
    d_bad, d_off = ran_bad.diagnostics[0], ran_off.diagnostics[0]
    ok &= check(keys <= set(d_bad) and d_bad['closed_sums'] is False and d_bad['stepb_fit'] == info['stepb_fit']
                and not keys & set(d_off), "the start's diagnostics report the closed sums where the switch is on (here "
                'not taken, with the check\'s value), and keep today\'s keys where it is off',
                f"on: closed_sums {d_bad.get('closed_sums')}, stepb_fit {d_bad.get('stepb_fit')}, off: "
                f'{sorted(keys & set(d_off))}')
    good = he_backend(56)
    sums, mb = good.closed_sums(), good.grids.m_boson
    on_grid = True
    for (O, kind), basis in sums._stepb.items():
        w = np.arange(-mb, mb + 1)[basis.nodes]
        on_grid &= bool(np.all(np.abs(w) <= mb - O) if kind == 'S3' else np.all(np.abs(w + O) <= mb))
    return ok & check(sums is not None and sums.fit <= 1e-7 and on_grid and len(sums._stepb) == 30,
                      'at m_boson 56 the check passes and step B\'s nodes lie on the rows of their summands',
                      f'check {sums.fit:.1e}, {len(sums._stepb)} bases, columns up to '
                      f"{good.closed_sums_info['stepb_columns']}, cond up to {good.closed_sums_info['stepb_cond']:.1e}")


# ---------------------------------------------------------------------------- 5. the held-out residual
def check_residual():
    res = {}
    for scheme, nf in (('sg_gw', 40), ('sg_gw', 165), ('sg_il', 165)):
        alg = he_backend(56, n_fermion=nf)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            hist = run_cycles(alg, scheme, 'HF', 2)
        res[scheme, nf] = (alg.closed_sums_info['tail_residual'],
                           'hedin_dlr_tail_fit' in flags_of(hist.numerical_flags))
    fires, quiet, il = res['sg_gw', 40], res['sg_gw', 165], res['sg_il', 165]
    return check(fires[1] and fires[0] > 1e2 * HEDIN_DLR_TAIL_FIT_TOL and not quiet[1]
                 and quiet[0] < HEDIN_DLR_TAIL_FIT_TOL and not il[1] and il[0] < 1e-11,
                 'the final sums\' held-out residual flags SG-Gamma/W where the fermion grid ends below the boson grid',
                 f'SG-Gamma/W {fires[0]:.1e} at n_fermion 40, {quiet[0]:.1e} at 165, SG-I/L {il[0]:.1e}')


# ---------------------------------------------------------------------------- 6. the paths off
def dimer_backend(U, closed, cycles_start='HF'):
    system = hubbard_dimer(t=1.0, U=U, spin_adapted=True)
    return MatsubaraBackend(system, cycles_start, Numerics(hedin=dict(DIMER_GRIDS, closed_boson_sums=closed)),
                            n_workers=1)


def check_paths_off():
    default = Numerics()
    hedin = dict(beta=10.0, m_boson=56)
    ok = check(default.hedin.closed_boson_sums is False and default.identity() == DEFAULT_IDENTITY
               == Numerics(hedin=dict(closed_boson_sums=False)).identity()
               != Numerics(hedin=dict(closed_boson_sums=True)).identity()
               and Numerics(hedin=hedin).identity() == HEDIN_IDENTITY
               == Numerics(hedin=dict(hedin, closed_boson_sums=False)).identity()
               != Numerics(hedin=dict(hedin, closed_boson_sums=True)).identity()
               and he_backend(56, False)._closed is None,
               'the switch is off by default and out of Numerics\' identity there (the identities of the code before '
               'it, with a default hedin section and with one set)', '')
    w14, w14_off = he_backend(56, w_order='1,4'), he_backend(56, False, w_order='1,4')
    ok &= check(w14.closed_sums() is None and w14.closed_sums_info.get('off') == "w_order '1,4'"
                and same(run_cycles(w14, 'sg_gw', 'HF', 2), run_cycles(w14_off, 'sg_gw', 'HF', 2), 2),
                "w_order '1,4' sums as with the switch off, bitwise", '')
    three, three_off = dimer_backend(1.0, True), dimer_backend(1.0, False)
    h3 = run_cycles(three, 'sg_il', 'HF', 3)
    off3 = same(h3, run_cycles(three_off, 'sg_il', 'HF', 3), 3) and three.closed_sums() is None
    before = three.closed_sums_info['paths'].get('final sum: DLR tail', 0)
    run_cycles(three, 'sg_il', 'HF', 2)
    again = three.closed_sums() is not None and three.closed_sums_info['paths'].get('final sum: DLR tail', 0) > before
    ok &= check(off3 and before == 0 and again, 'a run of three cycles sums as with the switch off, bitwise, and a '
                'later run of two cycles takes the closed sums', f"paths {dict(three.closed_sums_info['paths'])}")
    alg = he_backend(56, start='H')
    n = np.arange(HE_COUNTS['n_fermion'])
    err = rel(backend_delta_sigma(run_cycles(alg, 'sg_il', 'H', 1), alg, 1, n),
              Cycle1.from_backend(alg).sigma()(fermion_points(alg, n)))
    span = alg.closed_sums_info['span']
    return ok & check(err <= EXACT_TOL and abs(span - np.ptp(alg.e)) == 0 and alg.closed_sums() is not None,
                      "from 'H' the window is the Hartree levels' and Sigma^(1) matches Cycle1",
                      f'{err:.1e}, span {span:.4f} Ha')


# ---------------------------------------------------------------------------- 7. workers and time reversal
def check_workers_mirror():
    ok = True
    if cpus() < 2:
        print('  [skip] this process may run on one CPU, and the two-worker check needs two')
    else:
        with blas_single_threaded(min_threads=1):
            algs = [he_backend(56, n_workers=k) for k in (1, 2)]
            runs = [run_cycles(a, 'sg_gw', 'HF', 2) for a in algs]
        info = [a.closed_sums_info for a in algs]
        ok &= check(same(*runs, 2) and info[0]['paths'] == info[1]['paths']
                    and info[0]['tail_residual'] == info[1]['tail_residual'], 'two workers give one worker\'s run '
                    'bitwise, with the same path counts and residual', f"paths {dict(info[1]['paths'])}")
    errs = {}
    saved = tangents.USE_TRANSFER_SYMMETRY
    for scheme in ('sg_gw', 'sg_il'):
        try:
            mirrored = run_cycles(he_backend(56), scheme, 'HF', 2).sigmas[2].at_grid()
            tangents.USE_TRANSFER_SYMMETRY = False
            full = run_cycles(he_backend(56), scheme, 'HF', 2).sigmas[2].at_grid()
        finally:
            tangents.USE_TRANSFER_SYMMETRY = saved
        errs[scheme] = rel(mirrored, full)
    return ok & check(max(errs.values()) <= MIRROR_TOL, 'the transfers -m filled from +m match the full box with the '
                      'closed sums', f'{errs}')


# ---------------------------------------------------------------------------- 8. the memory model
def check_memory_model():
    off = he_backend(56, False)
    on = he_backend(56)
    info, g, N = on.closed_sums_info, on.grids, on.ctx.N
    r, p, rank = info['stepb_columns'], info['tail_nodes'], info['tail_rank']
    nn = 2 * g.n_vertex
    fixed = 16 * (p * N ** 4 + (p + rank) * 2 * g.n_fermion * N ** 2)
    transfer = on._closed_bytes()[0]
    ok = check(off._closed_bytes() == (0, 0) and on._closed_bytes()[1] == fixed
               and transfer >= 16 * (3 * r * N * nn + (p + rank) * nn * N ** 2), 'the closed sums\' memory terms: '
               '0 with the switch off, the formula with it on', f'{transfer / 1e6:.3g} MB per transfer, '
               f'{fixed / 1e6:.3g} MB fixed on He')
    peaks = {}
    for closed, alg in ((False, off), (True, on)):
        tracemalloc.start()
        run_cycles(alg, 'sg_gw', 'HF', 2)
        peaks[closed] = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
    extra = sum(on._closed_bytes())
    ok &= check(peaks[True] <= peaks[False] + extra, 'a cycle-2 run with the closed sums holds at most the run without '
                'them plus the model\'s closed-sum terms', f'tracemalloc\'s peaks {peaks[False] / 1e6:.3g} and '
                f'{peaks[True] / 1e6:.3g} MB, the terms {extra / 1e6:.3g} MB')
    system, beta = he()
    small = MatsubaraBackend(system, 'HF', Numerics(hedin=dict(beta=beta, closed_boson_sums=True, m_boson=56,
                                                               **HE_COUNTS), layout=dict(tile_gb=2e-6)), n_workers=1)
    blocks = small._tangent_block()
    err = rel(run_cycles(small, 'sg_gw', 'HF', 2).sigmas[2].at_grid(),
              run_cycles(he_backend(56), 'sg_gw', 'HF', 2).sigmas[2].at_grid())
    return ok & check(err <= MIRROR_TOL and blocks == 1, 'step B\'s nodes in blocks of one position (a tile of 2e-6 '
                      'GB) give the run of one block', f'{err:.1e}')


# ---------------------------------------------------------------------------- 9. the quasiparticles
def fit_values(alg, hist, n, p):
    """dSigma^(n)_pp's frequency-dependent part at the continuation's points, as quasiparticles._fit takes it."""
    g = alg.grids
    i = np.arange(min(g.n_fermion, alg.numerics.hedin.qp_pade_points))
    return (hist.sigmas[n] - hist.sigmas[0]).dyn[i + g.n_fermion, p, p]


def check_quasiparticles():
    on, off, on112 = he_backend(56), he_backend(56, False), he_backend(112)
    orbitals = (on.start.nocc - 1, on.start.nocc)
    ok = True
    for scheme in ('sg_gw', 'sg_il'):
        hist, qp = {}, {}
        for alg in (on, off, on112):
            hist[alg] = run_cycles(alg, scheme, 'HF', 2)
            qp[alg] = {n: quasiparticles(alg, hist[alg], n, orbitals) for n in (1, 2)}

        def shift(a, b, n):
            return '{:+.3f} and {:+.3f} meV'.format(*[(x.energy - y.energy) * HARTREE_TO_EV * 1e3
                                                      for x, y in zip(qp[a][n], qp[b][n])])

        found = all(q.quasiparticle for q in qp[on][1] + qp[off][1])
        ok &= check(found, f'{scheme}, cycle 1: the HOMO and LUMO are quasiparticles with the closed sums and with '
                    'today\'s sums at m_boson = 4 m_vertex', f'the IPs shift by {shift(on, off, 1)} (not checked)')
        err = max(rel(fit_values(on, hist[on], 2, p), fit_values(on112, hist[on112], 2, p)) for p in orbitals)
        found = all(q.quasiparticle for q in qp[on][2] + qp[on112][2])
        ok &= check(found and err <= SIGMA2_GRID_TOL[scheme], f'{scheme}, cycle 2: Sigma^(2) at the continuation\'s '
                    'points with the closed sums at m_boson 56 against 112, the HOMO and LUMO quasiparticles at both',
                    f'{err:.1e}, the IPs shift by {shift(on, on112, 2)} (today\'s sums at 56 by {shift(on, off, 2)}, '
                    'not checked)')
    return ok


# ---------------------------------------------------------------------------- 10. step B's shared nodes
def check_shared_nodes():
    computed, whole = Counter(), Counter()
    at, triangle = tangents.PerTransfer.at, tangents.Tangents._triangle

    def counting(self, k, pos=None):
        key = (k, None if pos is None else np.asarray(pos, dtype=np.int64).tobytes())
        if getattr(self._last, 'key', None) != key:
            (whole if pos is None else computed)[type(self).__name__] += 1 if pos is None else len(pos)
        return at(self, k, pos)

    def counting_triangle(self, t, vertex_static, m, pos=None):
        (whole if pos is None else computed)['triangle'] += 1 if pos is None else len(pos)
        return triangle(self, t, vertex_static, m, pos)

    sigma, counts = {}, {}
    saved = tangents.SHARED_STEPB_NODES
    tangents.PerTransfer.at, tangents.Tangents._triangle = counting, counting_triangle
    try:
        for scheme, shared in (('sg_gw', True), ('sg_gw', False), ('sg_il', True)):
            tangents.SHARED_STEPB_NODES = shared
            alg = he_backend(56)
            computed.clear()
            sigma[scheme, shared] = run_cycles(alg, scheme, 'HF', 2).sigmas[2].at_grid()
            counts[scheme, shared] = dict(computed)
    finally:
        tangents.PerTransfer.at, tangents.Tangents._triangle = at, triangle
        tangents.SHARED_STEPB_NODES = saved
    closed = alg.closed_sums()
    bases = [(closed.stepb(m, 'S2').nodes, closed.stepb(m, 'S3').nodes) for m in range(alg.grids.m_vertex + 1)]
    s2, s3 = sum(len(a) for a, _ in bases), sum(len(b) for _, b in bases)
    union = sum(len(np.union1d(a, b)) for a, b in bases)
    gw, own, il = counts['sg_gw', True], counts['sg_gw', False], counts['sg_il', True]
    err = rel(sigma['sg_gw', True], sigma['sg_gw', False])
    return check(not whole and gw == dict(BosonTangent=2 * s2, VertexTangent=union, triangle=union)
                 and il == dict(VertexTangent=s3, triangle=s3) and own['VertexTangent'] > union and err <= MIRROR_TOL,
                 'step B\'s shared nodes: in SG-Gamma/W the vertex tangent and its triangle at the union of S2\'s and '
                 'S3\'s nodes once and W\'s tangents at S2\'s, Sigma^(2) that of each sum computing its own, SG-I/L at '
                 'S3\'s nodes', f'positions over the transfers: vertex {gw.get("VertexTangent")} and triangle '
                 f'{gw.get("triangle")} (union {union}, each its own {own.get("VertexTangent")} and '
                 f'{own.get("triangle")}), W {gw.get("BosonTangent")} (S2 {s2}, twice), SG-I/L '
                 f'{il.get("VertexTangent")} (S3 {s3}), Sigma^(2) {err:.1e}')


# ---------------------------------------------------------------------------- 11. a start past an instability
def mp_off_axis_sum(lam, t, n, xi, beta, order):
    """sum_w (beta / 2) [d / (lam - i Omega_{w+t})]^order / (i nu_{n+w} - xi), d the distance of lam from the boson
    frequency nearest to it, by partial fractions in w as in mp_column_sum: 1 / (lam - i Omega_{w+t}) =
    i beta / (2 pi) / (w + p) with p = t + i beta lam / (2 pi), and sum_w 1 / (w + p)^2 = psi'(p) + psi'(1 - p)."""
    beta, lam = mp.mpf(beta), mp.mpc(lam)
    spacing = 2 * mp.pi / beta
    d = lam - 1j * spacing * mp.nint(lam.imag / spacing)
    p = t + 1j * lam / spacing
    q = mp.mpf(n) + mp.mpf(1) / 2 + 1j * mp.mpf(xi) / spacing
    a = 1 / (q - p)
    if order == 1:
        total = mp_poles_sum([a, -a], [p, q])
    else:
        total = a * (mp.psi(1, p) + mp.psi(1, 1 - p)) + mp_poles_sum([-a ** 2, a ** 2], [p, q])
    return beta / 2 * (1j * d / spacing) ** order / (1j * spacing) * total


def two_level(mix, spin=2, irreps=None, upper=3.5):
    """Two orbitals i and a with two electrons: h_a - h_i = 0.3, h_ia = mix, (ii|ii) = 3, (aa|aa) = 3.5, (ii|aa) = 2 and
    (ia|ia) = 0.5 Ha. With mix = 0 the Hartree-Fock gap is D = 0.3 + 2 * 2 - 0.5 - 3 = 0.8, the singlet's TDHF matrices
    A - B = D - 2 + 0.5 = -0.7 and A + B = D - 2 + 3 * 0.5 = 0.3 have opposite signs, so that its energies are
    +-i sqrt(0.21), and those of the exchange ladder, A - B = -0.7 and A + B = D - 2 - 0.5 = -1.7, stay real. irreps: the
    two orbitals' irreps, which mix = 0 allows. upper: another (aa|aa), which none of these numbers holds. At 1.35 the
    smallest of the three factors has 0.3 % of the largest one's norm squared."""
    L = np.linalg.cholesky(np.array([[3.0, 2.0], [2.0, upper]]))
    B = np.array([np.diag(L[:, 0]), np.diag(L[:, 1]), np.sqrt(0.5) * np.array([[0.0, 1.0], [1.0, 0.0]])])
    h = np.array([[0.0, mix], [mix, 0.3]])
    if spin == 2:
        return System(h, B, 2, 'two levels', spin=2, irreps=irreps)
    return spin_orbital(h, B, 2, 'two levels')


def unstable_backend(name, m_boson, closed=True, spin=2, mix=0.1, beta=60.0, irreps=None, upper=3.5, **hedin):
    """The two-level model at beta = 60 / Ha unless one is given ('levels') or the dimer at U = 3t, site energies +-0.3 t
    and beta = 20 / t ('dimer'). hedin: more of Numerics.hedin's fields."""
    if name == 'levels':
        system = two_level(mix, spin, irreps, upper)
        grids = dict(beta=beta, n_fermion=200, n_vertex=13, m_vertex=13)
    else:
        system = hubbard_dimer(t=1.0, U=3.0, eps=(0.3, -0.3), spin_adapted=spin == 2)
        grids = dict(beta=20.0, n_fermion=240, n_vertex=14, m_vertex=14)
    hedin = dict(grids, m_boson=m_boson, closed_boson_sums=closed, **hedin)
    return MatsubaraBackend(system, 'HF', Numerics(hedin=hedin), n_workers=1)


def without_off_axis_poles(call):
    """call() with the start's poles off the real axis kept from the closed sums."""
    keep = MatsubaraBackend.start_off_axis_poles
    MatsubaraBackend.start_off_axis_poles = lambda self: np.zeros(0, dtype=complex)
    try:
        return call()
    finally:
        MatsubaraBackend.start_off_axis_poles = keep


def check_unstable_start():
    mp.mp.dps = 40
    worst, cases = 0.0, 0
    for beta in (20.0, 166.0):
        spacing = 2 * np.pi / beta
        for u in (0.3j, -2.56j, 3.45j, 4.99j, 0.4 + 1.2j, -7 - 0.45j):
            for t, n, xi in ((0, 0, -1.9), (7, -30, 0.4), (-14, 12, 2.7), (3, 0, -0.1)):
                for order in (1, 2):
                    lam, nu = u * spacing, dlr.nu_of(n - t, beta)
                    d = dlr.off_axis_parts(lam, beta)[1]
                    ours = complex(dlr.off_axis_closed(lam, xi, nu, beta, order))
                    scale = beta / 2 * (1 + beta * abs(d) / 2) ** order / abs(lam + 1j * nu - xi)
                    worst = max(worst, abs(ours - complex(mp_off_axis_sum(lam, t, n, xi, beta, order))) / scale)
                    cases += 1
    on = 2j * np.pi * 2 / 20.0                                             # a pole on the boson frequency m = 2
    column = dlr.off_axis_kernel(np.arange(-4, 5), np.array([on]), 20.0)[:, 0]
    delta = abs(complex(dlr.off_axis_closed(on, 0.4, dlr.nu_of(5, 20.0), 20.0)) * (1j * dlr.nu_of(7, 20.0) - 0.4) / 10 - 1)
    ok = check(worst <= CLOSED_TOL and delta <= CLOSED_TOL and np.abs(column - 10.0 * (np.arange(-4, 5) == 2)).max()
               <= CLOSED_TOL * 10, 'a column of a pole off the real axis, simple and double, against digamma sums, and '
               'the Kronecker delta of a pole on a boson frequency', f'{worst:.1e} of the term scale over {cases} cases, '
               f'the delta {delta:.1e}')

    def poles(alg):
        z = alg.start_off_axis_poles()
        return np.unique(np.round(z.imag, 9)), float(np.abs(z.real).max(initial=0.0))

    he_poles = he_backend(56).start_off_axis_poles()
    singlet = {s: poles(unstable_backend('levels', 67, False, s, mix=0.0)) for s in (2, 1)}
    ladder = {s: poles(unstable_backend('dimer', 96, False, s)) for s in (2, 1)}
    ok &= check(len(he_poles) == 0 and all(len(z) == 2 and np.abs(np.abs(z) - np.sqrt(0.21)).max() < 1e-8 and re < 1e-8
                                           for z, re in singlet.values())
                and all(len(z) == 2 and re < 1e-8 and np.abs(z - ladder[2][0]).max() < 1e-8 for z, re in ladder.values()),
                'the start\'s poles off the real axis: none on He, +-i sqrt(0.21) Ha in the two-level model and the '
                'exchange ladder\'s pair on the dimer, the same in spatial and in spin orbitals',
                f'{singlet[2][0]} and {ladder[2][0]}')
    levels = unstable_backend('levels', 67, mix=0.0)
    e_with = o0_errors(levels, 1e-6)
    e_real = without_off_axis_poles(lambda: o0_errors(unstable_backend('levels', 67, mix=0.0), 1e-6))
    ok &= check(max(e_with.values()) <= OFF_AXIS_O0_TOL and min(e_real.values()) > 1e3 * OFF_AXIS_O0_TOL,
                'the tangent at O = 0, where the singlet\'s poles are double, is the derivative of the final sum on the '
                'two-level model', f'{e_with}, with real poles alone {e_real}')
    for name, scheme, M in (('levels', 'sg_il', 67), ('dimer', 'sg_gw', 96)):
        def sigma2(m, closed=True):
            alg = unstable_backend(name, m, closed)
            hist = run_cycles(alg, scheme, 'HF', 2)
            assert (alg.closed_sums() is not None) == closed
            return (hist.sigmas[2] - hist.sigmas[0]).at_grid()[alg.grids.n_fermion:][:20], flags_of(hist.numerical_flags)
        ours, flags = sigma2(M)
        real = without_off_axis_poles(lambda: sigma2(M)[0])
        limit = (8 * sigma2(8 * M, False)[0] - sigma2(4 * M, False)[0]) / 7
        ok &= check(rel(ours, limit) <= OFF_AXIS_TOL and rel(real, limit) > OFF_AXIS_MISS
                    and not any(f.startswith('hedin_closed') or f == 'hedin_dlr_tail_fit' for f in flags),
                    f'Sigma^(2) of {scheme} on the {name} with the start\'s poles in step B against the switch off at '
                    f'm_boson {4 * M} and {8 * M} with a Richardson step', f'{rel(ours, limit):.1e}, with real poles alone '
                    f'{rel(real, limit):.1e}')

    def near(m):
        alg = unstable_backend('levels', m, beta=20.0)
        out = run_cycles(alg, 'sg_il', 'HF', 2).sigmas[2].at_grid()
        assert alg.closed_sums() is not None
        return out, np.abs(alg.start_off_axis_poles().imag).max(initial=0.0) * 20.0 / (2 * np.pi)
    (fine, spacings), (ours, _) = near(192), near(96)
    real = without_off_axis_poles(lambda: near(96)[0])
    ok &= check(1.3 < spacings < 2.4 and rel(ours, fine) <= NEAR_POLE_TOL and rel(real, fine) > NEAR_POLE_MISS,
                f'poles {spacings:.2f} boson spacings from the axis: Sigma^(2) of sg_il on the levels at m_boson 96 '
                f'against 192', f'{rel(ours, fine):.1e}, with real poles alone {rel(real, fine):.1e}')

    def path(m, targets=None, **kwargs):
        alg = unstable_backend('levels', m, mix=0.0, **kwargs)
        out = run_cycles(alg, 'sg_il', 'HF', 2, targets=targets).sigmas[2].at_grid()
        assert alg.closed_sums() is not None and len(alg.closed_sums().poles)
        return out if targets is None else out[..., list(targets)], alg
    # at beta = 80 the pairs (i, i) and (a, a) weigh less than HEDIN_PAIR_WEIGHT_CUT of the others
    plain = path(90, beta=80.0)[0]
    paths = {'a target column': path(90, (0,), beta=80.0),
             'the pairs that carry weight': path(90, (0,), beta=80.0, weighted_pairs=True),
             'the blocks of two irreps': path(90, beta=80.0, irreps=[0, 1])}
    errors = {k: rel(out, plain[..., :out.shape[-1]]) for k, (out, _) in paths.items()}
    pairs = paths['the pairs that carry weight'][1]._weighted_pair_count()
    ok &= check(max(errors.values()) <= PATHS_TOL and pairs == 2
                and paths['the blocks of two irreps'][1].pair_blocks_info['blocked'] > 0,
                'Sigma^(2) of sg_il on an unstable start through the other paths of a run against the plain one',
                ', '.join(f'{e:.1e} ({k})' for k, e in errors.items()) + f', {pairs} of 4 pairs')
    cut = dict(beta=30.0, upper=1.35, factor_cut=1e-2)
    (few, alg), (more, _) = path(67, **cut), path(134, **cut)
    whole = unstable_backend('levels', 67, mix=0.0, beta=30.0, upper=1.35).start_off_axis_poles()
    keep = MatsubaraBackend.start_off_axis_poles
    MatsubaraBackend.start_off_axis_poles = lambda self: whole
    try:
        other = path(67, **cut)[0]
    finally:
        MatsubaraBackend.start_off_axis_poles = keep
    ok &= check(alg.ctx.naux == 2 and len(alg.ctx.B_hf) == 3 and rel(few, more) <= PATHS_TOL
                and rel(other, more) > NEAR_POLE_MISS,
                'and with one of three factors cut, at m_boson 67 against 134',
                f'{rel(few, more):.1e}, with the poles of all three factors {rel(other, more):.1e}')
    sums = levels.closed_sums()
    bare = dlr.StepBBasis(5, 'S3', sums.mb, sums.beta, sums.freqs)
    bare.poles = sums.poles
    missed = dlr.stepb_fit(bare, sums.mb, sums.beta, sums.w_max, sums.levels, sums.n_box)
    return ok & check(sums.fit <= HEDIN_STEPB_FIT_TOL < 1e-2 * missed, 'the grid check covers the start\'s poles',
                      f'{sums.fit:.1e}, on a basis without their columns {missed:.1e}')


def run():
    warnings.simplefilter('ignore')
    print('-- 1. the sums in closed form')
    ok = check_closed_sums()
    print('\n-- 2. exactness')
    ok &= check_exactness()
    print('\n-- 3. the O = 0 identity')
    ok &= check_o0_identity()
    print('\n-- 4. the grid check')
    ok &= check_grid()
    print('\n-- 5. the held-out residual')
    ok &= check_residual()
    print('\n-- 6. the paths off')
    ok &= check_paths_off()
    print('\n-- 7. workers and time reversal')
    ok &= check_workers_mirror()
    print('\n-- 8. the memory model')
    ok &= check_memory_model()
    print('\n-- 9. the quasiparticles')
    ok &= check_quasiparticles()
    print('\n-- 10. step B\'s shared nodes')
    ok &= check_shared_nodes()
    print('\n-- 11. a start past an instability')
    ok &= check_unstable_start()
    print('\nALL PASSED' if ok else '\nFAILURES DETECTED')
    return ok


def test_hedin_cycles_closed_sums():
    assert run()


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
