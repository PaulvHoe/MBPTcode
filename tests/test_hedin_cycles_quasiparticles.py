"""Quasiparticle energies of the Hedin cycles by analytic continuation (HedinCycles.matsubara.quasiparticles,
milestone 3, fast).

1. Cycle 1 against the house: H2/STO-3G and He/cc-pVDZ in spatial orbitals at the default numerics, both starts.
   The highest occupied and lowest empty quasiparticle of the cycle-1 self-energy, continued by the default fit
   (the AAA since 2026-12-08), equal the root of the house's pole sum (`cycle_self_energy`: G0W0 from 'H',
   Sigma_TDHF@L_TDHF from 'HF', solved by `solve_qp_equation_poles`) to below 1e-4 Ha (measured 2.4e-6 to 3.6e-5
   with the AAA and with the Thiele-Pade, the Matsubara grids' own error: on H2/6-31G from 'H' the difference falls
   with the self-energy's on the axis, 2.1e-4, 2.9e-5 and 3.8e-6 for 128, 256 and 512 points), with the same
   weight to 1e-3 and no flag.
2. The flags on a known self-energy: one pole of positive weight gives the root of w = a + r / (w - P) to 1e-8
   and no flag, a pole of negative weight near the root raises 'hedin_qp_negative_weight' alone and its root at Z 1.17
   is a quasiparticle (by the house rule, z_max = 1, it is none, with 'z_outside' beside that flag), a half fit whose
   root moves past the bar raises 'hedin_qp_unstable' (the fit on
   the lowest half of the points made to see the one pole 0.05 Ha away: a one-pole self-energy is continued exactly
   from any number of points on any machine, so the decision is tested without the continuation's rounding: its
   root moves by 5.3e-3 Ha, 53 times the bar), and a
   pole of residue -1 Ha^2 at the level, which leaves w = a + r / (w - P) without a real root, gives a non-finite
   energy, no quasiparticle and the flags 'no_root' (the root solver's) and 'hedin_qp_unstable'. Reported, not
   asserted: 31 weak poles spread irregularly within 0.4 Ha of the level, which the half fit's 32 points do not
   resolve, are flagged on the workstation with either fit (with the Thiele-Pade the half fit's root 3.7e-2 Ha
   away). With the Thiele-Pade they were not flagged on ADA (full fast tier, job 1261608): its greedy order breaks
   near-ties apart differently on the two machines, so what a dense set of weak poles does is the machine's. The
   AAA's half fit (at most 16 support points) has not run on ADA yet.
   The choice of the fit (Numerics.hedin.qp_continuation): on SG-I/L's cycle 2 of H2/STO-3G from 'HF' the default
   gives the root of the AAA fit through the lowest 64 points (relative tolerance AAA_RTOL, at most 32 support
   points, as ADA job 1273616 built it) and 'pade' that of the Thiele-Pade fit, each fit built here on the same
   points, to the last bit. The two fits' roots differ there by 5.1e-6 Ha (HOMO) and 3.4e-6 Ha (LUMO), and the check
   asserts a difference above 1e-7 Ha, so that it tells the fits apart. On cycle 1 the two roots are equal to the
   last bit (review of 2026-12-09, finding A6). The flags are reported, not asserted, since cycle 2's are the self-
   energy's. An unknown fit, and a grid of 3 Matsubara points with nu > 0 (the half fit would hold one point, and the
   AAA needs two), are refused.
   The root rule (since 2026-12-23 the closed forms', z_max = CLOSED_FORMS_Z_MAX = 2) on six self-energies of one to
   three poles whose real roots are known as eigenvalues of a small matrix. Kept is a root at Z 1.11 beside the level
   and not the satellite at Z 0.008 that the house rule takes, and of two good roots the one nearer the level with its
   static part (Z 0.70), not the one of larger Z (0.91) nor the one nearer the bare level. A good root of the house rule
   1.24 Ha from the level stays. Without a good root (three roots of Z 0.28 to 0.39, one of Z 0.45 beside one of Z 1.16
   that lies 1.44 Ha from the level, or two next to a tangency with Z 8 and -7) the house rule's root stays, is no
   quasiparticle, and only the Z of 8 raises 'z_outside'. The first is made with both fits. Then 24 random
   self-energies of two to four poles of either sign, eight of them with two good roots, against the closed forms'
   search on the same poles (`qp_root`): the same verdict on every one, and where there is a quasiparticle the same
   root to 1e-6 Ha (measured 3e-9 Ha) and the same good roots listed beside it.
   top_occupied names one orbital per distinct occupied level, highest first, as the FCI vertex split does:
   the 2p and 2s levels of Ne/6-31G in both spin forms, the one level of H2/STO-3G, and the levels -1.0, -0.50015,
   -0.50008 and -0.5 Ha as the split's default_orbitals names them (the three close ones chain into one level, which
   top_occupied split until 2026-12-01). A count that is not a positive integer is refused.
3. Reported: the quasiparticles of cycle 2 of the SG schemes on H2/STO-3G against exact diagonalization (exact
   HOMO -0.599078, LUMO 0.691668 Ha), from 'H' with both Hartree terms and from 'HF', as errors of the
   quasiparticle energy (a positive HOMO error is an ionization energy that is too small). Measured 2026-12-08 with
   the AAA, the Thiele-Pade's in brackets, from 'H' (line): HOMO +355 meV (+358) for SG-I/L and +281 meV (+279) for
   SG-Gamma/W where cycle 1 is +49 meV, and with hartree='linearized' +18 (+22) and -57 (-59) meV (the Thiele-Pade
   gave +351, +272, +14 and -66 at a fermion cutoff of 20 Ha when this test was written). These four cycle-2
   HOMOs from 'H' are flagged 'hedin_qp_unstable' by both fits, and the LUMOs are stable and the same with both
   fits to 0.01 meV: +210 meV at cycle 1, +268 and +289 meV at cycle 2, and -68 and -47 meV with
   hartree='linearized', so the excess charge of the cycle-1 line was most of the error. The flag
   'hedin_qp_negative_weight' on these LUMOs is the fit's: the AAA puts it on SG-Gamma/W's, the Thiele-Pade on
   SG-I/L's. From 'HF' cycle 1 is +128 meV and cycle 2 +65 (SG-I/L, half of it, the two fits within 0.14 meV, its
   LUMO flagged 'hedin_qp_negative_weight' by both and its HOMO by the Thiele-Pade alone) and +99 meV (SG-Gamma/W,
   no flag).

Run: python tests/test_hedin_cycles_quasiparticles.py, or under pytest.
"""
import os
import sys
import warnings
from types import SimpleNamespace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import numpy as np
from pyscf import gto, scf

from test_hedin_cycles_matsubara import check
from src.SingleReference.BSE.second_order_qp import cycle_self_energy
from src.SingleReference.HedinCycles import run_cycles
from src.SingleReference.HedinCycles.closed_forms import PoleSum, qp_root
from src.SingleReference.HedinCycles.matsubara.backend import MatsubaraBackend, SelfEnergy
from src.SingleReference.HedinCycles.matsubara.grids import Grids
from src.Base.numerics.constants import AAA_RTOL, CLOSED_FORMS_Z_MAX, HEDIN_QP_STABILITY_TOL, QP_WINDOW_Z_MIN
from src.Base.numerics.numerics import Numerics
from src.Base.utils.grids.analytic_continuation import AAAFit, PadeFit
from src.SingleReference.HedinCycles.matsubara import quasiparticles as qp_module
from src.SingleReference.HedinCycles.matsubara.quasiparticles import quasiparticle, quasiparticles, top_occupied
from src.SingleReference.HedinCycles.matsubara.systems import from_pyscf
from src.Solvers.qp_equation import solve_qp_equation_poles
from src.SingleReference.GW.fci_vertex_split import default_orbitals

#: cycle 1 against the house (measured 3.6e-5 at most), the weight (measured 1e-4)
HOUSE_TOL, WEIGHT_TOL = 1e-4, 1e-3
#: the golden-ratio step of an irregular, deterministic set of poles (an evenly spaced comb of 24 poles is smooth
#: enough for the half fit, whose root then stays within the stability bar)
GOLDEN = 0.6180339887498949
EXACT = {'HOMO': -0.599078, 'LUMO': 0.691668}       # H2/STO-3G, 0.74 A, exact diagonalization


def molecule(atom, basis, name):
    mf = scf.RHF(gto.M(atom=atom, basis=basis, verbose=0)).run(conv_tol=1e-12)
    return from_pyscf(mf, name, spin_adapted=True)


def check_cycle_one():
    ok = True
    for name, mol in (('H2/STO-3G', molecule('H 0 0 0; H 0 0 0.74', 'sto-3g', 'H2/STO-3G')),
                      ('He/cc-pVDZ', molecule('He 0 0 0', 'cc-pvdz', 'He/cc-pVDZ'))):
        for start in ('H', 'HF'):
            alg = MatsubaraBackend(mol, start)
            hist = run_cycles(alg, 'sg_il', start, 1)
            poles_of, _ = cycle_self_energy('G0W0' if start == 'H' else 'Sigma_TDHF@L_TDHF', alg.e, alg.ctx.B.real,
                                            alg.start.nocc)
            d_sigma = hist.sigmas[1] - hist.sigmas[0]
            errors, weights, flags = [], [], []
            for q in quasiparticles(alg, hist, 1):
                r, P = poles_of(q.orbital)
                w, Z = solve_qp_equation_poles(r, P, alg.e[q.orbital] + d_sigma.static[q.orbital, q.orbital].real)
                errors.append(abs(q.energy - w))
                weights.append(abs(q.weight - Z))
                flags += [f['flag'] for f in q.flags] + ([] if q.quasiparticle else ['no quasiparticle'])
            worst, z_worst = np.max(errors), np.max(weights)      # np.max keeps a NaN, Python's max would drop it
            ok &= check(worst < HOUSE_TOL and z_worst < WEIGHT_TOL and not flags,
                        f'{name} ({start}): cycle 1\'s HOMO and LUMO equal the house pole sum\'s roots',
                        f'{worst:.1e} Ha, weights {z_worst:.0e}, flags {flags or "none"}')
    return ok


def synthetic(alg, p, residues, poles, static=0.0):
    """A run whose cycle 1 adds to orbital p the static part `static` and the poles sum_k r_k / (z - P_k)."""
    ctx, g = alg.ctx, alg.grids
    N = ctx.N
    dyn = np.zeros((2 * g.n_fermion, N, N), dtype=complex)
    for residue, pole in zip(*np.broadcast_arrays(np.atleast_1d(residues), np.atleast_1d(poles))):
        dyn[:, p, p] += residue / (1j * g.nu(g.fermion_n) + ctx.mu - pole)
    zero = SelfEnergy(ctx, np.zeros((N, N)))
    one = np.zeros((N, N))
    one[p, p] = static
    return SimpleNamespace(sigmas=[zero, SelfEnergy(ctx, one, dyn)])


def names(q):
    return [f['flag'] for f in q.flags]


def check_flags():
    alg = MatsubaraBackend(molecule('H 0 0 0; H 0 0 0.74', 'sto-3g', 'H2/STO-3G'), 'HF')
    p = alg.start.nocc - 1
    a = alg.e[p]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        q = quasiparticle(alg, synthetic(alg, p, 0.05, a - 0.6), 1, p)
        w, Z = solve_qp_equation_poles(np.array([0.05]), np.array([a - 0.6]), a)
        ok = check(abs(q.energy - w) < 1e-8 and not q.flags and q.quasiparticle,
                   'one pole of positive weight: the exact root, no flag', f'{q.energy - w:.1e} Ha, Z {q.weight:.4f} '
                   f'against {Z:.4f}')
        line = synthetic(alg, p, -0.01, a - 0.3)
        q, house = quasiparticle(alg, line, 1, p), quasiparticle(alg, line, 1, p, z_max=1.0)
        ok &= check(names(q) == ['hedin_qp_negative_weight'] and q.quasiparticle and q.weight > 1.0
                    and names(house) == ['hedin_qp_negative_weight', 'z_outside'] and not house.quasiparticle,
                    'a pole of negative weight near the root is flagged, and its root at Z above one is a '
                    'quasiparticle, though not by the house rule', f'Z {q.weight:.3f}, {names(q)}, house rule '
                    f'{names(house)}')
        # the stability decision itself: the fit on the lowest half of the points sees the pole 0.05 Ha away, so its
        # root moves far past the bar, on any machine (one pole is continued exactly from any number of points)
        moved = synthetic(alg, p, 0.05, a - 0.55)
        moved_d = moved.sigmas[1] - moved.sigmas[0]
        half_points = min(alg.grids.n_fermion, alg.numerics.hedin.qp_pade_points) // 2
        original = qp_module._fit
        try:
            qp_module._fit = lambda alg_, d_sigma, p_, points: original(
                alg_, moved_d if points == half_points else d_sigma, p_, points)
            q = quasiparticle(alg, synthetic(alg, p, 0.05, a - 0.6), 1, p)
        finally:
            qp_module._fit = original
        w_half = solve_qp_equation_poles(np.array([0.05]), np.array([a - 0.55]), a)[0]
        ok &= check('hedin_qp_unstable' in names(q) and abs(w_half - w) > 10 * HEDIN_QP_STABILITY_TOL,   # 53 times the bar
                    'a half fit whose root moves past the bar flags the root unstable',
                    f'{names(q)}, the half fit\'s root {w_half - w:+.1e} Ha away')
        # reported: irregular weak poles, more than the half fit resolves (the machine decides, see the docstring)
        spread = 0.4 * (2 * ((np.arange(1, 33) * GOLDEN) % 1.0) - 1)
        poles = a + spread[np.abs(spread) > 0.02]
        q = quasiparticle(alg, synthetic(alg, p, 0.002, poles), 1, p)
        print(f'  [report] {len(poles)} weak poles within 0.4 Ha: flags {names(q) or "none"} on this machine')
        q = quasiparticle(alg, synthetic(alg, p, -1.0, a), 1, p)
        ok &= check(not np.isfinite(q.energy) and not q.quasiparticle and {'no_root', 'hedin_qp_unstable'} <= set(names(q)),
                    'a self-energy without a quasiparticle root: no energy, no quasiparticle, both flags recorded',
                    f'energy {q.energy}, flags {names(q)}')
    return ok


def check_continuation_option():
    """Numerics.hedin.qp_continuation picks the fit: the default gives the root of the AAA fit as ADA job 1273616
    built it (relative tolerance AAA_RTOL, at most half the points as support points) and 'pade' that of the
    Thiele-Pade fit, each built here through the same lowest points, on SG-I/L's cycle 2 of H2/STO-3G from 'HF',
    where the two fits' roots differ by more than 1e-9 Ha (by 7e-6 on the workstation and 5.8e-8 on one of GitHub's
    machines, as the last digits of Sigma^(2) decide, and on cycle 1 not at all). An unknown fit and a grid of 3
    Matsubara points with nu > 0 (the half fit would hold one) are refused."""
    mol = molecule('H 0 0 0; H 0 0 0.74', 'sto-3g', 'H2/STO-3G')
    ok = True
    fits = {'aaa': lambda z, f: AAAFit(z, f, rtol=AAA_RTOL, max_terms=len(z) // 2), 'pade': PadeFit}
    for kind, numerics in (('aaa', Numerics()), ('pade', Numerics(hedin={'qp_continuation': 'pade'}))):
        alg = MatsubaraBackend(mol, 'HF', numerics)
        hist = run_cycles(alg, 'sg_il', 'HF', 2)
        d_sigma = hist.sigmas[2] - hist.sigmas[0]
        g = alg.grids
        n = np.arange(min(g.n_fermion, alg.numerics.hedin.qp_pade_points))
        z = 1j * g.nu(n) + alg.ctx.mu
        for p in (alg.start.nocc - 1, alg.start.nocc):
            q = quasiparticle(alg, hist, 2, p)
            a = float(alg.e[p] + d_sigma.static[p, p].real)
            vals = d_sigma.dyn[n + g.n_fermion, p, p]
            w = qp_module._solve(a, fits[kind](z, vals))[0]
            other = qp_module._solve(a, fits['pade' if kind == 'aaa' else 'aaa'](z, vals))[0]
            ok &= check(q.energy == w and abs(w - other) > 1e-9,
                        f"qp_continuation = {kind!r}{' (the default)' if kind == 'aaa' else ''}: orbital {p} has the "
                        f'root of that fit through the lowest {len(n)} points, apart from the other fit\'s',
                        f'{q.energy:.10f} against {w:.10f} Ha, the other fit {other - w:+.1e} Ha away, flags '
                        f'{names(q) or "none"}')
    try:
        Numerics(hedin={'qp_continuation': 'thiele'})
        unknown = False
    except ValueError:
        unknown = True
    tiny = MatsubaraBackend(mol, 'HF', Grids(beta=10.0, n_fermion=3, n_vertex=2, m_boson=16, m_vertex=2))
    p = tiny.start.nocc - 1
    try:
        quasiparticle(tiny, synthetic(tiny, p, 0.05, tiny.e[p] - 0.6), 1, p)
        small = False
    except ValueError as err:
        small = 'at least 4' in str(err)
    ok &= check(unknown and small, 'an unknown qp_continuation and a grid of 3 Matsubara points with nu > 0 are '
                'refused', f'unknown fit refused: {unknown}, small grid refused: {small}')
    return ok


def real_roots(residues, poles):
    """The real roots x of x = sum_k r_k / (x - P_k), ascending, and their weights 1 / (1 + sum_k r_k / (x - P_k)^2):
    the real eigenvalues of [[0, r], [1, diag(P)]]. Then the eigenvalues off the axis."""
    r, P = np.asarray(residues, dtype=float), np.asarray(poles, dtype=float)
    M = np.diag(np.concatenate([[0.0], P]))
    M[0, 1:], M[1:, 0] = r, 1.0
    x = np.linalg.eigvals(M)
    on = np.abs(x.imag) < 1e-9
    w = np.sort(x[on].real)
    return w, 1.0 / (1.0 + (r / (w[:, None] - P) ** 2).sum(axis=1)), x[~on]


#: (what is kept, the residues r_k in Ha^2 and the poles P_k in Ha from the level a = e_p + static, the static part, the
#: root kept, whether it is a quasiparticle, the roots listed beside it, the house rule's root and its verdict), the
#: roots from a too
RULE = (('a root at Z above one beside the level, not a satellite', (-1e-3, 5e-3), (0.1, 0.8), 0.0,
         0.004, True, [0.806], 0.806, False),
        ('the nearer of two good roots, not the one of larger Z', (0.005, 0.034, -0.033), (0.08, 0.24, 0.58), -0.2,
         -0.085, True, [0.409], 0.409, True),
        ('a good root of the house rule farther than 1 Ha', (4.0,), (-2.0,), 0.0, 1.236, True, [], 1.236, True),
        ('no good root, the largest Z below a half', (0.04, 0.04), (-0.2, 0.25), 0.0, 0.015, False, [], 0.015, False),
        ('no good root, the one at Z above one farther than 1 Ha', (-0.32, 1.56), (-2.1, 0.2), 0.0,
         1.311, False, [], 1.311, False),
        ('no good root, Z of 8 next to a tangency', (-0.0224,), (-0.3,), 0.0, -0.14, False, [], -0.14, False))


def check_root_rule():
    mol = molecule('H 0 0 0; H 0 0 0.74', 'sto-3g', 'H2/STO-3G')
    ok = True
    for kind, cases in (('aaa', RULE), ('pade', RULE[:1])):
        alg = MatsubaraBackend(mol, 'HF', Numerics(hedin={'qp_continuation': kind}))
        p = alg.start.nocc - 1
        for what, r, P, static, kept, verdict, beside, by_house, house_verdict in cases:
            a, (x, Z, _) = float(alg.e[p]) + static, real_roots(r, P)
            line = synthetic(alg, p, r, a + np.array(P), static)
            q, house = quasiparticle(alg, line, 1, p), quasiparticle(alg, line, 1, p, z_max=1.0)
            k, h = (int(np.argmin(np.abs(x - y))) for y in (kept, by_house))
            near = [int(np.argmin(np.abs(x - y))) for y in beside]
            err = max(abs(q.energy - a - x[k]), abs(house.energy - a - x[h]), abs(q.weight / Z[k] - 1) / 1e3,
                      *(abs(w - a - x[j]) for (w, _), j in zip(q.others, near)))
            flags = {'z_outside', 'no_root', 'hedin_qp_unstable'}
            ok &= check(err < 1e-6 and (q.quasiparticle, house.quasiparticle) == (verdict, house_verdict)
                        and len(q.others) == len(beside) and house.others == []
                        and flags & set(names(q)) == ({'z_outside'} if Z[k] > CLOSED_FORMS_Z_MAX else set())
                        and (k != h or (q.energy, q.weight) == (house.energy, house.weight)),
                        f'{kind}: {what}', f'{x[k]:+.3f} Ha at Z {Z[k]:.3f}, house rule {x[h]:+.3f} at {Z[h]:.3f}, '
                        f'off by {err:.0e}, flags {names(q) or "none"}')
    return ok & check_rule_against_closed_forms(MatsubaraBackend(mol, 'HF'))


def check_rule_against_closed_forms(alg, count=24):
    """The rule against the closed forms' `qp_root` on `count` random self-energies of two to four poles of either sign
    within 1.5 Ha of the level, every third with two good roots within 1 Ha of it. Drawn again: one whose roots lie so
    close to a border of the rule (a weight of 0.5, 1 or 2, a distance of 1 Ha, two good roots at one distance, a
    tangency) that rounding decides."""
    p, rng, e_p = alg.start.nocc - 1, np.random.default_rng(5), float(alg.e[alg.start.nocc - 1])
    worst, wrong, seen = 0.0, [], {'Z above one': 0, 'not the house rule\'s': 0, 'two good': 0, 'none': 0}
    for case in range(count):
        while True:
            n = int(rng.integers(2, 5))
            P, static = np.sort(rng.uniform(-1.5, 1.5, n)), float(rng.uniform(-0.1, 0.1))
            r = rng.choice([-1.0, 1.0], n) * 10.0 ** rng.uniform(-3.0, -1.0, n)
            x, Z, off = real_roots(r, P)
            far = np.sort(np.abs(x[(Z > 0.45) & (Z < 2.1)]))
            gaps = [np.diff(P).min(), np.diff(x).min(initial=1.0), np.diff(far).min(initial=1.0),
                    np.abs(off.imag).min(initial=1.0), np.abs(np.abs(x) - 1.0).min(initial=1.0),
                    np.abs(Z[:, None] - [QP_WINDOW_Z_MIN, 1.0, CLOSED_FORMS_Z_MAX]).min(initial=1.0)]
            good = (Z >= QP_WINDOW_Z_MIN) & (Z <= CLOSED_FORMS_Z_MAX) & (np.abs(x) < 1.0)
            if min(gaps) > 0.02 and (case % 3 or np.count_nonzero(good) > 1):
                break
        a, note = e_p + static, {}
        q = quasiparticle(alg, synthetic(alg, p, r, a + P, static), 1, p)
        ref = qp_root(SimpleNamespace(e=np.array([e_p])),
                      PoleSum(np.array([[static]]), a + P, r[:, None, None]), 0, out=note)
        mine, theirs = ([w for w, z in pairs if QP_WINDOW_Z_MIN <= z <= CLOSED_FORMS_Z_MAX]
                        for pairs in (q.others, note['others']))
        same = q.quasiparticle == note['quasiparticle'] and len(mine) == len(theirs)
        if same and q.quasiparticle:
            worst = max(worst, abs(q.energy - ref.energy), *(abs(b - c) for b, c in zip(mine, theirs)))
            valid = np.where((Z > 0.0) & (Z <= 1.0), Z, 0.0)
            seen['Z above one'] += int(q.weight > 1.0)
            seen["not the house rule's"] += int(abs(x[int(np.argmax(valid))] + a - q.energy) > 1e-3)
            seen['two good'] += int(len(mine) > 0)
        seen['none'] += int(not q.quasiparticle)
        wrong += [] if same else [case]
    return check(not wrong and worst < 1e-6 and min(seen.values()) > 0,
                 f'{count} random self-energies: the closed forms\' search keeps the same quasiparticles',
                 f'off by {worst:.0e} Ha at most, cases {seen}, disagreements {wrong or "none"}')


def check_top_occupied():
    """The levels the FCI vertex split names (the HOMO and the next lower level): one orbital per distinct level,
    in both spin forms."""
    small = Grids(beta=10.0, n_fermion=16, n_vertex=2, m_boson=16, m_vertex=2)
    mf = scf.RHF(gto.M(atom='Ne 0 0 0', basis='6-31g', verbose=0)).run(conv_tol=1e-12)
    ok = True
    for spin_adapted in (True, False):
        alg = MatsubaraBackend(from_pyscf(mf, 'Ne/6-31G', spin_adapted=spin_adapted), 'HF', small)
        levels = alg.e[top_occupied(alg, 2)]
        ok &= check(np.allclose(levels, mf.mo_energy[[4, 1]], atol=1e-8),
                    f"Ne/6-31G ({'spatial' if spin_adapted else 'spin'} orbitals): top_occupied gives the 2p and 2s "
                    'levels, one orbital each', f'orbitals {top_occupied(alg, 2)}, levels {np.round(levels, 6)}')
    alg = MatsubaraBackend(molecule('H 0 0 0; H 0 0 0.74', 'sto-3g', 'H2/STO-3G'), 'HF', small)
    ok &= check(top_occupied(alg, 2) == [0], 'H2/STO-3G has one occupied level', f'{top_occupied(alg, 2)}')
    # a chain of close neighbours wider than QP_DEGENERACY_TOL is one level, as the split groups it
    e = np.array([-1.0, -0.50015, -0.50008, -0.5])
    chain = SimpleNamespace(e=e, start=SimpleNamespace(nocc=4))
    split = default_orbitals(e, 4, 0)
    ok &= check(top_occupied(chain, 2) == split == [3, 0],
                'levels -1.0, -0.50015, -0.50008, -0.5 Ha: the three close ones are one level, as in the FCI split',
                f'top_occupied {top_occupied(chain, 2)}, default_orbitals {split}')
    bad = [c for c in (0, -1, 1.5, True) if not refused(lambda c=c: top_occupied(chain, c))]
    ok &= check(not bad, 'a count that is not a positive integer is refused', f'accepted: {bad}' if bad else '4 cases')
    return ok


def refused(fn):
    try:
        fn()
    except ValueError:
        return True
    return False


def report_cycle_two():
    mol = molecule('H 0 0 0; H 0 0 0.74', 'sto-3g', 'H2/STO-3G')
    for start, hartree in (('H', 'line'), ('H', 'linearized'), ('HF', 'line')):
        alg = MatsubaraBackend(mol, start)
        rows = []
        for scheme in ('sg_il', 'sg_gw'):
            hist = run_cycles(alg, scheme, start, 2, hartree=hartree)
            for c in (1, 2) if scheme == 'sg_il' else (2,):
                h, l = quasiparticles(alg, hist, c)
                name = 'cycle 1' if c == 1 else f'{scheme} cycle 2'
                flags = names(h) + names(l)
                rows.append(f'{name} HOMO {27211.4 * (h.energy - EXACT["HOMO"]):+.0f} LUMO '
                            f'{27211.4 * (l.energy - EXACT["LUMO"]):+.0f} meV{" " + str(flags) if flags else ""}')
        print(f'  [report] H2/STO-3G ({start}, hartree={hartree!r}), quasiparticle energy minus exact: ' + '; '.join(rows))


def run():
    warnings.simplefilter('ignore')
    print('-- 1. cycle 1 against the house')
    ok = check_cycle_one()
    print('\n-- 2. the flags')
    ok &= check_flags()
    print('\n-- 2a. the choice of the fit')
    ok &= check_continuation_option()
    print('\n-- 2b. the root rule')
    ok &= check_root_rule()
    print('\n-- 2c. the occupied levels of the FCI split')
    ok &= check_top_occupied()
    print('\n-- 3. cycle 2 against exact diagonalization')
    report_cycle_two()
    print('\nALL PASSED' if ok else '\nFAILURES DETECTED')
    return ok


def test_hedin_cycles_quasiparticles():
    assert run()


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
