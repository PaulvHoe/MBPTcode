"""Closed forms of the Hedin cycles, milestone 3, step 7: the backend's cycles on the Moller-Plesset scaled System
against the diagram sets, order by order (TEST_PLAN section 5.3, the step-6 note's sections 3 and 8), on H2/STO-3G,
and on linear H4/STO-3G in the slow file test_hedin_closed_forms_backend_orders_h4.py (TEST_PLAN: H2 alone is blind
to half the sign table of the Goldstone engine's diagrams).

Symbols. lambda is the coupling of the MP partition (`closed_forms.mp_system.MPScaling`): the System at lambda has the
one-body part h + (1 - lambda) v_HF[D_HF] and the Coulomb factors sqrt(lambda) B, so that its HF line is f, the HF
line at lambda = 1, at every lambda, and the lambda^k coefficient of a cycle's self-energy is the sum of its diagram
set at v^k on f, v the interaction. Sigma^(n) is the self-energy of cycle n of a scheme from (HF) and Sigma^(0) the
start's. A grid box/m_boson is the backend's vertex box (n_vertex = m_vertex = box) and the reach of its boson grid
(bosonic m in [-m_boson, m_boson]). beta is the backend's inverse temperature and mu its chemical potential, the same
at every coupling and grid. D(lambda) is one quantity of the backend at lambda in the System's basis: its static part
and its frequency-dependent part at z_n = mu + i nu_n, nu_n = (2 n + 1) pi / beta, n in POINTS (the columns). E_k is
the same quantity of the diagram sets at v^k (`closed_forms.diagrams.symbolic.diagram_sets`), each diagram evaluated
at beta by `closed_forms.diagrams.evaluator`, with the static part symmetrized, (S + S^T) / 2, since the backend's
Sigma_H and Sigma_x take the Hermitian part of a line's density (test_hedin_closed_forms_orders.py, check 3). The
residual R(lambda) = D(lambda) - sum_(k=2..4) lambda^k E_k is fitted over the four couplings as
R(lambda) = sum_(j=0..3) delta_(K0+j) lambda^(K0+j), so that delta_k is the backend's deviation from the sets at v^k.
A delta is given per column as its largest element relative to the largest |E_k| of its part (the static part, or the
points together), to the other part's where its own part of E_k vanishes (cycle 1's static part, the scheme
difference's at v^4: in Ha they met a relative bar of 0.2 to 0.7 before the review of 2026-12-21), to the reference
named below where E_k vanishes, and absolute where all vanish.

The quantities, their order K0 and their grids (box/m_boson):
- cycle 1's Sigma^(1) - Sigma^(0) (SG-I/L's run, every scheme's), K0 = 2 (exact at v^2, its first order of its own at
  v^3), over m_boson at box 12 (cycle 1 does not see the box): 12/128, 12/256, 12/512, 12/1024,
- SG-I/L's and SG-Gamma/W's Sigma^(2) - Sigma^(1), K0 = 3 (the exact coefficient minus cycle 1's at v^3, cycle 2's
  first order of its own at v^4), over the box at m_boson 256, then the boson step at the largest box: 32/256,
  48/256, 72/256 and 72/512 on H2, 48/256, 72/256, 108/256 and 108/512 on H4, whose error reaches the box's rate from
  the box 48 on (the step-6 note's section 8.4),
- SG-Gamma/W's Sigma^(2) minus SG-I/L's, K0 = 3 (zero at v^3 in the sets, their 10 diagrams of difference at v^4), on
  the same grids, delta_3 relative to SG-I/L's Sigma^(2) - Sigma^(1) at v^3.

The checks, at v^K0 and v^(K0+1) of every quantity:
1. The fit from v^(K0-1) leaves delta_(K0-1) below BELOW_TOL relative to E_K0: no deviation one order down.
2. The sets: every delta at the last grid (12/1024, and the boson step's grid), in every column, lies SET_MARGIN below
   the smallest diagram of the quantity at that order on the molecule (relative as the delta: at least 0.14 on H2 and
   0.21 on H4, every diagram seen on both). A missing or extra diagram would leave a delta of about its own size at
   every grid (the step-6 note's criterion), and with check 3 the limit lies SET_MARGIN times GAIN below it. H2 cannot
   tell a diagram from its reversal (its Sigma is diagonal by symmetry), so a set with a dynamic diagram swapped for
   its reversal passes on H2. On H4 each such swap in these sets moves E_k by 0.040 to 6.4 of the scale and fails
   check 2, or check 3 where it lies below check 2's bar (planted in the review of 2026-12-21). The static part
   enters symmetrized, so neither molecule sees a static swap, which the orders test checks. Cycle 1 at v^3, which
   check 3 leaves out, has the bar CYCLE1_V3_TOL in place of the margin.
3. The grids: at every point n <= 8 the delta falls along the box (m_boson for cycle 1) at a rate p in RATE, from the
   last three grids (delta = delta_inf + A g^-p, g the varied parameter), and its limit delta_inf by two Richardson
   steps (the terms g^-3 and g^-4) lies GAIN below the delta at the largest of them (72/256 on H2, 108/256 on H4,
   12/1024 for cycle 1), over those points. The box's error approaches its rate 3 from below (H4 at v^4: 2.0 at the
   boxes 32 to 72, 2.4 at 48 to 108), where the two steps undercorrect and the limit errs high. Not for cycle 1 at
   v^3, whose limit is the fit's floor (the v^6 coefficient times the third elementary symmetric polynomial of the
   couplings, 2.3e-4), nor for the scheme difference at v^3, which the boson grid sets (check 4).
4. The boson grid: at the largest box, from m_boson 256 to 512, the static part of both cycle differences at v^3 and
   v^4 and the scheme difference at v^3 at the points n <= 8 fall by more than BOSON_GAIN. A part zero to rounding
   (below VANISHING in Ha at the largest box, the scheme difference's static part at v^4) is skipped.
5. The runs: no numerical flag, beta and mu the same in every run within SAME_BETA, beta relative to its value and
   mu in Ha (measured: beta's spread 1.4e-14 at 44.85 on H2 and 3.6e-14 to 5.7e-14 at 60.93 on H4, mu's 3.3e-16).

Measured on one thread, H2 here (32 s with the imports, 31 s of it the 48 backend runs, 0.13 GB) and H4 in the slow
file (235 s of backend runs in four pieces of one coupling each, 0.36 GB a piece): the delta at the last grid and after
the two steps, the largest over the points n <= 8, the rates there, and the smallest diagram:

| quantity | order | H2: last grid | two steps | rate p | smallest | H4: last grid | two steps | rate p | smallest |
|---|---|---|---|---|---|---|---|---|---|
| cycle 1 | v^2 | 5.3e-7 | 5.7e-9 | 3.00 | 1.0 | 3.9e-6 | 9.5e-9 | 2.99 | 1.4 |
| cycle 1 | v^3 | 5.4e-6 | (floor) | | 3.3 | 9.0e-6 | (floor) | | 3.4 |
| SG-I/L | v^3 | 1.0e-3 | 6.8e-5 | 2.79 - 2.95 | 0.14 | 6.2e-4 | 3.3e-5 | 2.40 - 2.67 | 0.21 |
| SG-I/L | v^4 | 3.0e-4 | 5.5e-5 | 3.05 - 3.79 | 0.26 | 9.2e-4 | 1.5e-4 | 2.76 - 2.99 | 0.25 |
| SG-Gamma/W | v^3 | 1.0e-3 | 7.3e-5 | 2.78 - 2.95 | 0.14 | 6.1e-4 | 1.0e-4 | 2.38 - 2.65 | 0.21 |
| SG-Gamma/W | v^4 | 1.6e-2 | 8.0e-4 | 2.63 - 2.64 | 0.43 | 2.4e-2 | 2.2e-3 | 2.40 | 0.69 |
| difference | v^3 | 1.6e-6 | (boson grid) | | 0.14 | 7.0e-6 | (boson grid) | | 0.21 |
| difference | v^4 | 5.6e-3 | 3.3e-4 | 2.62 - 2.68 | 1.26 | 8.9e-3 | 8.8e-4 | 2.37 - 2.38 | 1.37 |

Along m_boson (check 4) the static part falls from 1.1e-5 to 1.8e-7 at v^3 and from 1.6e-5 to 2.2e-6 at v^4 on H2,
from 1.1e-4 to 2.3e-5 and from 1.3e-4 to 2.0e-5 on H4, the scheme difference at v^3 from 1.4e-5 to 1.6e-6 (H2) and
from 6.9e-5 to 7.0e-6 (H4). Without a deviation one order down (check 1) the fits leave at most 3.7e-8. The H4 values
of cycle 2 equal the step-6 note's section 8.4 at the same grids. The note goes further at cycle 3 on larger grids
(ADA jobs 1002669 and 1003229), which belongs to the heavy tier (TEST_PLAN section 11) and is not a test here.
"""
import sys
import time

import numpy as np
from pyscf import gto, scf

from test_hedin_cycles_matsubara import check
from src.Base.numerics.numerics import Numerics
from src.SingleReference.HedinCycles.closed_forms.diagrams import evaluator
from src.SingleReference.HedinCycles.closed_forms.diagrams.evaluator import Structure
from src.SingleReference.HedinCycles.closed_forms.diagrams.graph import order
from src.SingleReference.HedinCycles.closed_forms.diagrams.symbolic import diagram_sets
from src.SingleReference.HedinCycles.closed_forms.mp_system import MPScaling
from src.SingleReference.HedinCycles.closed_forms.start import Start
from src.SingleReference.HedinCycles.matsubara.backend import MatsubaraBackend
from src.SingleReference.HedinCycles.matsubara.systems import from_pyscf
from src.SingleReference.HedinCycles.schemes import run_cycles

#: the molecules, atoms 1.4 bohr apart as in the other closed-forms tests (H4: the slow file of the same name + _h4)
MOLECULES = {'H2': 'H 0 0 0; H 0 0 1.4', 'H4': 'H 0 0 0; H 0 0 1.4; H 0 0 2.8; H 0 0 4.2'}
#: the couplings of the fits
COUPLINGS = (0.0125, 0.025, 0.05, 0.1)
#: the points n of z_n (the backend's grid error grows beyond n = 8 at these boxes)
POINTS = (0, 1, 2, 4, 8)
#: cycle 1's grids (box, m_boson), and per molecule the cycle-2 grids: the box family at m_boson 256, then the boson
#: step at its largest box (H4's error reaches the box's rate from the box 48 on, the step-6 note's section 8.4)
CYCLE1_GRIDS = ((12, 128), (12, 256), (12, 512), (12, 1024))
BOX_GRIDS = {'H2': ((32, 256), (48, 256), (72, 256)), 'H4': ((48, 256), (72, 256), (108, 256))}
STEP_GRID = {'H2': (72, 512), 'H4': (108, 512)}
#: the bars of the checks (module docstring)
BELOW_TOL = 1e-6
SET_MARGIN = 5.0
RATE = (2.0, 4.5)
GAIN = 3.0
BOSON_GAIN = 3.0
#: beta's spread over the runs relative to beta, and mu's in Ha (check 5)
SAME_BETA = 1e-10
#: cycle 1's delta at v^3 at its last grid, where check 3 stops at the fit's floor (measured 5.4e-6 on H2, 9.0e-6 on
#: H4), in place of check 2's set margin of 0.66 (review M3, B3)
CYCLE1_V3_TOL = 1e-4
#: a scale below this counts as vanishing (Ha), and a delta against it is absolute
VANISHING = 1e-12


def system(name):
    """A molecule of MOLECULES in STO-3G, converged tightly, in spatial orbitals."""
    mf = scf.RHF(gto.M(atom=MOLECULES[name], basis='sto-3g', unit='Bohr', verbose=0))
    mf.conv_tol, mf.conv_tol_grad = 1e-13, 1e-10
    return from_pyscf(mf.run(), name=f'{name}/STO-3G', spin_adapted=True)


def backend(mp, scheme, lam, grid, cycles, log):
    """{n: (1 + len(POINTS), N, N)} of Sigma^(n) - Sigma^(0), n = 1 .. cycles, in the System's basis (the start's
    orbitals C as columns, C Sigma C^T), and the run's beta, mu, flags and time appended to log."""
    t0 = time.time()
    box, m_boson = grid
    alg = MatsubaraBackend(mp.at(lam), 'HF', Numerics(hedin=dict(n_vertex=box, m_vertex=box, m_boson=m_boson)))
    hist = run_cycles(alg, scheme, 'HF', cycles)
    g, C = alg.grids, alg.start.C
    idx = g.n_fermion + np.array(POINTS)
    out = {}
    for n in range(1, cycles + 1):
        d = hist.sigmas[n] - hist.sigmas[0]
        dyn = np.zeros((len(POINTS),) + d.static.shape) if d.dyn is None else d.dyn[idx]
        out[n] = np.concatenate([(C @ d.static @ C.T)[None], np.einsum('ip,wpq,jq->wij', C, dyn, C)])
    log.append((g.beta, float(alg.ctx.mu), [str(f) for f in hist.numerical_flags], time.time() - t0))
    return out


def set_values(mp, sums, beta, mu, name):
    """Every diagram's value (1 + len(POINTS), N, N) at beta in the System's basis: a static diagram's symmetrized
    value in column 0, a frequency-dependent one's at the points in the others."""
    line = mp.line
    C = line.C
    B = np.einsum('ip,Pij,jq->Ppq', C, mp.system.B, C)
    st = Start('HF', line.e, line.mu, line.nocc, B, B, 2, name)
    z = mu + 1j * (2 * np.array(POINTS) + 1) * np.pi / beta
    values = {}
    for S in sums:
        for d in S.terms:
            if d not in values:
                val = np.einsum('ip,wpq,jq->wij', C, evaluator.sigma(d, st, z, beta), C)
                out = np.zeros((1 + len(z),) + val.shape[1:], dtype=complex)
                if Structure(d).v1 == Structure(d).v2:
                    out[0] = 0.5 * (val[0] + val[0].T)
                else:
                    out[1:] = val
                values[d] = out
    return values


def columns(a):
    """The largest |a| over the orbitals, per column."""
    return np.abs(a).max(axis=(-2, -1))


def part_scale(E):
    """Per column, the largest |E| of its part: the static part's, and for every point the largest over the points. A
    part whose E vanishes takes the other part's (cycle 1's static part, the scheme difference's at v^4), so that its
    delta is relative as well (review M3, B3: in Ha it met a relative bar of 0.2 to 0.7)."""
    c = columns(E)
    static, points = c[0], c[1:].max()
    if static <= VANISHING:
        static = points
    elif points <= VANISHING:
        points = static
    return np.concatenate([[static], np.full(len(c) - 1, points)])


def relative(values, scale):
    return np.where(scale > VANISHING, values / np.maximum(scale, VANISHING), values)


def fit(R, lams, K0):
    """delta[j] = delta_(K0 + j) with R(lam) = sum_j delta_j lam^(K0 + j), from R (L, ...) at the L couplings."""
    lams = np.asarray(lams, dtype=float)
    V = np.vander(lams, len(lams), increasing=True)
    Y = R / lams.reshape((-1,) + (1,) * (R.ndim - 1)) ** K0
    return np.linalg.solve(V, Y.reshape(len(lams), -1)).reshape(R.shape)


def rate(d1, d2, d3, g1, g2, g3):
    """Per column, the rate p of d_i = d_inf + A g_i^-p from three grids, by bisection on the ratio of the successive
    differences' largest entries (nan where that ratio admits no p in (0.05, 12))."""
    a, b = columns(d1 - d2), columns(d2 - d3)
    out = np.full(a.shape, np.nan)
    for c in range(a.size):
        if b[c] == 0:
            continue

        def f(p, target=a[c] / b[c]):
            return (g1 ** -p - g2 ** -p) / (g2 ** -p - g3 ** -p) - target
        lo, hi = 0.05, 12.0
        if f(lo) * f(hi) > 0:
            continue
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if f(lo) * f(mid) > 0 else (lo, mid)
        out[c] = 0.5 * (lo + hi)
    return out


def two_steps(d1, d2, d3, g1, g2, g3):
    """d_inf of d_i = d_inf + A g_i^-3 + B g_i^-4 from three grids, element by element."""
    W = np.linalg.inv(np.array([[1.0, g ** -3.0, g ** -4.0] for g in (g1, g2, g3)]))[0]
    return W[0] * d1 + W[1] * d2 + W[2] * d3


class Quantity:
    """One quantity: its diagrams (a graph.Sum), K0, its grids (the family, varied along `varied`, then the last
    grid), the backend's value D(grid, lam) and, where E_k vanishes, the quantity whose E_k scales the deltas."""

    def __init__(self, label, terms, K0, family, varied, last, value, reference=None):
        self.label, self.terms, self.K0 = label, terms, K0
        self.family, self.varied, self.last, self.value, self.reference = family, varied, last, value, reference

    def sets(self, values, k):
        """E_k and the diagrams' (coefficient times value) at v^k."""
        parts = [c * values[d] for d, c in self.terms.terms.items() if order(d) == k]
        E = sum(parts) if parts else np.zeros_like(next(iter(values.values())))
        return E, parts

    def deltas(self, values):
        """{grid: fit from K0} and {grid: fit from K0 - 1}, both (4, 1 + len(POINTS), N, N)."""
        E = {k: self.sets(values, k)[0] for k in (2, 3, 4)}
        out, below = {}, {}
        for grid in dict.fromkeys(self.family + (self.last,)):
            R = np.stack([self.value(grid, lam) - sum(lam ** k * E[k] for k in E) for lam in COUPLINGS])
            out[grid], below[grid] = fit(R, COUPLINGS, self.K0), fit(R, COUPLINGS, self.K0 - 1)
        return out, below

    def scale(self, values, k):
        """Per column, the scale of delta_k, and the smallest diagram at v^k relative to it."""
        E, parts = self.sets(values, k)
        if columns(E).max() <= VANISHING and self.reference is not None:
            return self.reference.scale(values, k)
        sc = part_scale(E)
        smallest = min(relative(columns(p), sc).max() for p in parts)
        return sc, smallest


def quantities(runs, sums, name):
    il1, il2, gw1, gw2 = sums
    boxes, step = BOX_GRIDS[name], STEP_GRID[name]

    def run(scheme, n):
        return lambda grid, lam: runs[(scheme, grid, lam)][n]
    il_cycle = Quantity('SG-I/L, Sigma^(2) - Sigma^(1)', il2 - il1, 3, boxes, 'box', step,
                        lambda g, lam: run('sg_il', 2)(g, lam) - run('sg_il', 1)(g, lam))
    return [
        Quantity('cycle 1, Sigma^(1) - Sigma^(0)', il1, 2, CYCLE1_GRIDS, 'm_boson', CYCLE1_GRIDS[-1],
                 run('sg_il', 1)),
        il_cycle,
        Quantity('SG-Gamma/W, Sigma^(2) - Sigma^(1)', gw2 - gw1, 3, boxes, 'box', step,
                 lambda g, lam: run('sg_gw', 2)(g, lam) - run('sg_gw', 1)(g, lam)),
        Quantity('SG-Gamma/W - SG-I/L at cycle 2', gw2 - il2, 3, boxes, 'box', step,
                 lambda g, lam: run('sg_gw', 2)(g, lam) - run('sg_il', 2)(g, lam), reference=il_cycle),
    ]


def scan(mp, name, couplings=COUPLINGS):
    """The backend's runs {(scheme, grid, lam): {n: ...}} on one molecule and their log."""
    runs, log = {}, []
    for lam in couplings:
        for grid in CYCLE1_GRIDS:
            runs[('sg_il', grid, lam)] = backend(mp, 'sg_il', lam, grid, 1, log)
        for grid in BOX_GRIDS[name] + (STEP_GRID[name],):
            for scheme in ('sg_il', 'sg_gw'):
                runs[(scheme, grid, lam)] = backend(mp, scheme, lam, grid, 2, log)
    return runs, log


def check_runs(log):
    """5.: flags, beta and mu."""
    betas, mus = np.array([r[0] for r in log]), np.array([r[1] for r in log])
    flags = sorted({f for r in log for f in r[2]})
    same = np.ptp(betas) <= SAME_BETA * betas.max() and np.ptp(mus) <= SAME_BETA
    return check(not flags and same, f'5. {len(log)} runs without a numerical flag, beta and mu the same',
                 f'flags {flags}, beta {betas[0]:.6f} within {np.ptp(betas):.1e}, mu within {np.ptp(mus):.1e}, '
                 f'{sum(r[3] for r in log):.1f} s')


def check_quantity(q, values):
    """Checks 1 to 4 of one quantity, and its table."""
    deltas, below = q.deltas(values)
    inside = 1 + np.arange(len(POINTS))
    ok = True
    sc_k0 = q.scale(values, q.K0)[0]
    worst = max(np.nanmax(relative(columns(b[0]), sc_k0)) for b in below.values())
    ok &= check(worst < BELOW_TOL, f'1. {q.label}: no deviation at v^{q.K0 - 1}',
                f'delta_{q.K0 - 1} of the fit from v^{q.K0 - 1} at most {worst:.1e} relative, bar {BELOW_TOL:.0e}')
    for j, k in enumerate((q.K0, q.K0 + 1)):
        sc, smallest = q.scale(values, k)
        last = relative(columns(deltas[q.last][j]), sc)
        floor = q.varied == 'm_boson' and k == q.K0 + 1
        bar = min(smallest / SET_MARGIN, CYCLE1_V3_TOL) if floor else smallest / SET_MARGIN
        ok &= check(np.nanmax(last) < bar, f'2. {q.label}, v^{k}: the sets',
                    f'delta at {q.last[0]}/{q.last[1]} at most {np.nanmax(last):.1e}, smallest diagram '
                    f'{smallest:.2f}, margin {SET_MARGIN:.0f}, bar {bar:.1e}')
        g3 = q.family[-1]
        v1, v2, v3 = (g[0] if q.varied == 'box' else g[1] for g in q.family[-3:])
        d1, d2, d3 = (deltas[g][j] for g in q.family[-3:])
        boson_set = q.reference is not None and k == q.K0
        if not boson_set and not floor:
            p = rate(d1, d2, d3, v1, v2, v3)[inside]
            limit = relative(columns(two_steps(d1, d2, d3, v1, v2, v3)), sc)[inside]
            at3 = relative(columns(d3), sc)[inside]
            ok &= check(np.all((p > RATE[0]) & (p < RATE[1])) and limit.max() * GAIN < at3.max(),
                        f'3. {q.label}, v^{k}: the grid error along the {q.varied}',
                        f'rates {p.min():.2f} to {p.max():.2f} at n <= {POINTS[-1]}, limit {limit.max():.1e} against '
                        f'{at3.max():.1e} at {g3[0]}/{g3[1]}')
        if q.varied == 'box':
            cols = inside if boson_set else np.array([0])
            coarse = relative(columns(deltas[q.family[-1]][j]), sc)[cols].max()
            fine = relative(columns(deltas[q.last][j]), sc)[cols].max()
            if columns(deltas[q.family[-1]][j])[cols].max() > VANISHING:  # in Ha: a part zero to rounding is skipped
                part = 'points' if boson_set else 'static part'
                ok &= check(fine * BOSON_GAIN < coarse, f'4. {q.label}, v^{k}: the {part} along m_boson',
                            f'{coarse:.1e} at {q.family[-1][0]}/{q.family[-1][1]}, {fine:.1e} at '
                            f'{q.last[0]}/{q.last[1]}, gain {BOSON_GAIN:.0f}')
    return ok


def analyze(mp, runs, log, name):
    """Checks 1 to 5 on the runs of one molecule."""
    t1 = time.time()
    (il1, il2), (gw1, gw2) = (diagram_sets(s, 'HF', 2, 4) for s in ('sg_il', 'sg_gw'))
    values = set_values(mp, (il1, il2, gw1, gw2), log[0][0], log[0][1], name)
    print(f'   {name}: {len(log)} backend runs in {sum(r[3] for r in log):.1f} s, {len(values)} diagrams at beta '
          f'{log[0][0]:.4f} in {time.time() - t1:.1f} s')
    ok = check_runs(log)
    for q in quantities(runs, (il1, il2, gw1, gw2), name):
        ok &= check_quantity(q, values)
    return ok


def run(name='H2'):
    t0 = time.time()
    mp = MPScaling(system(name))
    runs, log = scan(mp, name)
    ok = analyze(mp, runs, log, name)
    print(f'{time.time() - t0:.1f} s')
    print('ALL PASSED' if ok else 'FAILURES DETECTED')
    return ok


def test_hedin_closed_forms_backend_orders():
    assert run('H2')


if __name__ == '__main__':
    sys.exit(0 if run('H2') else 1)
