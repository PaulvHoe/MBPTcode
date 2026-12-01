"""Quasiparticle energies of the Hedin cycles by analytic continuation (HedinCycles.matsubara.quasiparticles,
milestone 3, fast).

1. Cycle 1 against the house: H2/STO-3G and He/cc-pVDZ in spatial orbitals at the default numerics, both starts.
   The highest occupied and lowest empty quasiparticle of the Pade-continued cycle-1 self-energy equal the root
   of the house's pole sum (`cycle_self_energy`: G0W0 from 'H', Sigma_TDHF@L_TDHF from 'HF', solved by
   `solve_qp_equation_poles`) to below 1e-4 Ha (measured 2.4e-6 to 3.6e-5, the Matsubara grids' own error: on
   H2/6-31G from 'H' the difference falls with the self-energy's on the axis, 2.1e-4, 2.9e-5 and 3.8e-6 for
   128, 256 and 512 points), with the same weight to 1e-3 and no flag.
2. The flags on a known self-energy: one pole of positive weight gives the root of w = a + r / (w - P) to 1e-8
   and no flag, a pole of negative weight near the root raises 'hedin_qp_negative_weight' (and the root solver's
   'z_outside', recorded beside it), a half fit whose root moves past the bar raises 'hedin_qp_unstable' (the fit on
   the lowest half of the points made to see the one pole 0.05 Ha away: a one-pole self-energy is continued exactly
   from any number of points on any machine, so the decision is tested without the continuation's rounding: its
   root moves by 5.3e-3 Ha, 53 times the bar), and a
   pole of residue -1 Ha^2 at the level, which leaves w = a + r / (w - P) without a real root, gives a non-finite
   energy, no quasiparticle and the flags 'no_root' (the root solver's) and 'hedin_qp_unstable'. Reported, not
   asserted: 31 weak poles spread irregularly within 0.4 Ha of the level, which the half fit's 32 points do not
   resolve, are flagged on the workstation (the half fit's root 3.7e-2 Ha away) and were not on ADA (full fast tier,
   job 1261608): the Thiele fit's greedy order breaks near-ties apart differently on the two machines, so what a
   dense set of weak poles does is the machine's.
   top_occupied names one orbital per distinct occupied level, highest first, as the FCI vertex split does:
   the 2p and 2s levels of Ne/6-31G in both spin forms, the one level of H2/STO-3G, and the levels -1.0, -0.50015,
   -0.50008 and -0.5 Ha as the split's default_orbitals names them (the three close ones chain into one level, which
   top_occupied split until 2026-12-01). A count that is not a positive integer is refused.
3. Reported: the quasiparticles of cycle 2 of the SG schemes on H2/STO-3G against exact diagonalization (exact
   HOMO -0.599078, LUMO 0.691668 Ha), from 'H' with both Hartree terms and from 'HF', as errors of the
   quasiparticle energy (a positive HOMO error is an ionization energy that is too small). Measured from 'H' (line):
   HOMO +336 meV (SG-I/L) and +282 meV (SG-Gamma/W) where cycle 1 is +49 meV, and with hartree='linearized' -2 and
   -56 meV (at the default fermion cutoff of 80 Ha, +351, +272, +14 and -66 at 20 Ha). These four cycle-2 HOMOs
   from 'H' are flagged 'hedin_qp_unstable', and the LUMOs carry no flag: +210 meV at cycle 1, +268 and +289 meV
   at cycle 2, and -68 and -47 meV with hartree='linearized', so the excess charge of the cycle-1 line was most of
   the error. From 'HF' cycle 1 is +128 meV and cycle 2 +65 (SG-I/L, half of it, both quasiparticles flagged
   'hedin_qp_negative_weight') and +99 meV (SG-Gamma/W, no flag).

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
from src.SingleReference.HedinCycles.matsubara.backend import MatsubaraBackend, SelfEnergy
from src.SingleReference.HedinCycles.matsubara.grids import Grids
from src.Base.numerics.constants import HEDIN_QP_STABILITY_TOL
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
        q = quasiparticle(alg, synthetic(alg, p, -0.02, a - 0.3), 1, p)
        ok &= check('hedin_qp_negative_weight' in names(q), 'a pole of negative weight near the root is flagged',
                    f'{names(q)}')
        # the stability decision itself: the fit on the lowest half of the points sees the pole 0.05 Ha away, so its
        # root moves far past the bar, on any machine (one pole is continued exactly from any number of points)
        moved = synthetic(alg, p, 0.05, a - 0.55)
        moved_d = moved.sigmas[1] - moved.sigmas[0]
        half_points = min(alg.grids.n_fermion, alg.numerics.hedin.qp_pade_points) // 2
        original = qp_module._pade
        try:
            qp_module._pade = lambda alg_, d_sigma, p_, points: original(
                alg_, moved_d if points == half_points else d_sigma, p_, points)
            q = quasiparticle(alg, synthetic(alg, p, 0.05, a - 0.6), 1, p)
        finally:
            qp_module._pade = original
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
    print('\n-- 2b. the occupied levels of the FCI split')
    ok &= check_top_occupied()
    print('\n-- 3. cycle 2 against exact diagonalization')
    report_cycle_two()
    print('\nALL PASSED' if ok else '\nFAILURES DETECTED')
    return ok


def test_hedin_cycles_quasiparticles():
    assert run()


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
