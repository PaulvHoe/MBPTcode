"""Quasiparticle energies of a cycle of the Hedin schemes, by analytic continuation of its self-energy.

The line of cycle n is G^(n)(z) = [z - h0 - dSigma^(n)(z)]^-1, with h0 = diag(e) the start's levels (they hold
Sigma^(0)) and dSigma^(n) = Sigma^(n) - Sigma^(0) known at the Matsubara points z_k = i nu_k + mu. In the diagonal
approximation the quasiparticle energy of the start orbital p solves

    w = e_p + dSigma_pp^static + Re dSigma_pp^dyn(w + i0),

with the static part exact and the frequency-dependent part continued from the lowest Numerics.hedin.qp_pade_points
Matsubara points with nu > 0 (HEDIN_QP_PADE_POINTS by default, a name kept from the Pade for the points of either
fit) by the fit Numerics.hedin.qp_continuation names (HEDIN_QP_CONTINUATION by default):

- 'aaa', the AAA rational fit (`AAAFit`), stopped at the relative error AAA_RTOL or at half the points as support
  points (32 of the default 64), the default since 2026-12-08. On the saved Matsubara values of ADA job 1273616
  (SG-I/L's cycle 2 from the Hartree-Fock start on 16 molecules) it kept every root the Pade keeps and one more,
  and rounding of the values moved its roots about half as much (the reasons of HEDIN_QP_CONTINUATION).
- 'pade', the Thiele-Pade fit in greedy order (`PadeFit`), the backend's until 2026-12-08, which reproduces the
  quasiparticles continued before then.

The root kept. A root w has the weight Z = 1/(1 - d Re dSigma_pp / dw), a dimensionless number, and is a good one
when Z lies in [QP_WINDOW_Z_MIN, z_max], with z_max = CLOSED_FORMS_Z_MAX = 2 by default. The house rule
(`solve_qp_equation_pole_strength`) keeps the root of largest Z in (0, 1]. It presumes a self-energy of positive
spectral weight, whose roots have positive weights that add up to one. A cycle's self-energy can hold negative weight
(its two ends differ). Its quasiparticle can then lie at Z above one, which the house rule rejects for a satellite,
and a second root of large Z can lie far from the level. Since 2026-12-23 the module therefore follows the closed
forms' rule (`closed_forms.sg_il_cycle2.paired_root` with z_max above one), so that both keep the same quasiparticle
of the same self-energy:

- Kept is the good root nearest the level e_p + dSigma_pp^static. The candidates are every root within HEDIN_QP_WINDOW
  of that level and the house rule's root, which its search finds up to 2 Ha away (QP_SEARCH_WINDOW_TIERS).
- Without a good root the house rule's root stays (where no root has Z in (0, 1], the root nearest the level whatever
  its Z), and the orbital has no quasiparticle.
- Quasiparticle.others lists the good roots not kept, and the house rule's root where it was not kept.

A house rule's root that stays is kept bit for bit, and z_max = 1 gives the house rule, the module's until then. On
the 156 rows of the IP benchmark's 21 molecules in 6-31+G* (cycle 1, SG-I/L and SG-Gamma/W) the two rules keep the
same root. No root at all raises 'no_root', and a root kept with Z outside (0, z_max] raises 'z_outside', the root
solver's names. One with Z between 0 and QP_WINDOW_Z_MIN has no flag of its own, only quasiparticle = False. Two checks
of the continuation, made on the chosen fit, each a named flag with a HedinContinuationWarning:

- 'hedin_qp_negative_weight': within HEDIN_QP_WINDOW of the root, the continued dSigma_pp on w + i eta (eta =
  HEDIN_QP_ETA) has a positive Im whose integral is above HEDIN_QP_CAUSAL_TOL of the integral of |Im|. A
  retarded self-energy of positive spectral weight has Im <= 0, so the fit holds negative weight. Vertex
  corrections can give a cycle's self-energy such weight, and a poor fit can too: the flag reports it and leaves
  the root. The integral is taken rather than the largest value: a rational fit (either one) carries spurious
  pole-zero pairs near the real axis whose peaks are sharp but whose weight is small.
- 'hedin_qp_unstable': the root of the same kind of fit on the lowest half of the points differs from the root of
  the full fit by more than HEDIN_QP_STABILITY_TOL, or either fit has no root. (A fit on every other point is no
  check: it drops low frequencies the root depends on, and on H2/STO-3G it moved a stable root of the Pade by
  0.2 eV.)

Every named flag raised for the quasiparticle is kept in Quasiparticle.flags as a {'flag', 'message'} entry. The half
fit's root, by the same rule, only serves the stability check, and what is raised for it is not kept. A grid
of fewer than 4 Matsubara points with nu > 0 is refused, as qp_pade_points below 4 is: the half fit would hold one
point or none, and the AAA needs two.

The orbitals are the start's (occupied first), spin orbitals or the spatial orbitals of a closed shell.
"""
import warnings
from dataclasses import dataclass, field

import numpy as np

from src.Base.numerical_flags import collecting, flag, gathered
from src.Base.numerics.constants import (AAA_RTOL, CLOSED_FORMS_Z_MAX, HEDIN_QP_CAUSAL_TOL, HEDIN_QP_ETA,
                                         HEDIN_QP_STABILITY_TOL, HEDIN_QP_WINDOW, QP_DEGENERACY_TOL,
                                         QP_GRAPHICAL_N_OMEGA, QP_SCAN_ROOT_SAME, QP_SEARCH_WINDOW_TIERS,
                                         QP_WINDOW_Z_MIN)
from src.Base.utils.grids.analytic_continuation import AAAFit, PadeFit
from src.SingleReference.GW.qp_selection import degenerate_blocks
from src.Solvers.qp_equation import (QPNoRoot, QPWeightOutside, SampledEquation, pole_strength, quasiparticle_weight,
                                     solve_qp_equation_pole_strength)


class HedinContinuationWarning(UserWarning):
    """The continued self-energy of a cycle holds negative weight, or its quasiparticle root is unstable."""


@dataclass
class Quasiparticle:
    """The quasiparticle of the start orbital `orbital` in one cycle: its energy (Ha) and its dimensionless
    weight Z, whether the root is a good one (Z in [QP_WINDOW_Z_MIN, z_max], the module's rule), the named flags raised
    for it ({'flag', 'message'} entries, 'no_root' and 'z_outside' included), and the roots not kept, [(root, Z)]: the
    other good ones, nearest the level first, then the house rule's root where it is no good one and was not kept."""
    orbital: int
    energy: float
    weight: float
    quasiparticle: bool
    flags: list = field(default_factory=list)
    others: list = field(default_factory=list)


def _fit(alg, d_sigma, p, points):
    """The fit Numerics.hedin.qp_continuation names through dSigma_pp^dyn at the lowest `points` Matsubara points
    with nu > 0 (all of them when the grid has fewer): the AAA to the relative error AAA_RTOL with at most half the
    points as support points, as ADA job 1273616 built it, or the Thiele-Pade in greedy order."""
    g = alg.grids
    n = np.arange(min(g.n_fermion, points))
    z = 1j * g.nu(n) + alg.ctx.mu
    values = d_sigma.dyn[n + g.n_fermion, p, p]
    if alg.numerics.hedin.qp_continuation == 'pade':
        return PadeFit(z, values)
    return AAAFit(z, values, rtol=AAA_RTOL, max_terms=len(z) // 2)


def continued_sigma(alg, d_sigma, p):
    """The continuation of dSigma_pp^dyn through the lowest Numerics.hedin.qp_pade_points Matsubara points with
    nu > 0 (all of them when the grid has fewer) by the fit Numerics.hedin.qp_continuation names (an AAAFit or a
    PadeFit), a callable of an array of complex frequencies z."""
    return _fit(alg, d_sigma, p, alg.numerics.hedin.qp_pade_points)


def _solve(a, fit, z_max=CLOSED_FORMS_Z_MAX):
    """(root, Z, good, others) of w = a + Re fit(w) by the module's rule, with a the level: the root kept (NaN where
    there is none), its weight, whether it is a good one, and the roots not kept, [(root, Z)]. The scan for good roots
    is as fine as the house search's narrowest window. Nothing is flagged here: what the house search raises speaks of
    its own root, which the rule need not keep."""
    def residual(w):
        return w - a - fit(np.array([w], dtype=complex))[0].real

    def good(Z):
        return bool(QP_WINDOW_Z_MIN <= Z <= z_max)

    with warnings.catch_warnings(), collecting([]) as raised:
        for category in (QPNoRoot, QPWeightOutside):
            warnings.simplefilter('ignore', category)
        house = float(solve_qp_equation_pole_strength(residual, a))
        raised.clear()
    weight = float(pole_strength(residual, house)) if np.isfinite(house) else float('nan')
    if z_max <= 1.0:
        return house, weight, quasiparticle_weight(weight), []
    n_omega = round(QP_GRAPHICAL_N_OMEGA * HEDIN_QP_WINDOW / QP_SEARCH_WINDOW_TIERS[0][1])
    source = SampledEquation(residual, n_omega=n_omega)
    brackets, _ = source.brackets(a - HEDIN_QP_WINDOW, a + HEDIN_QP_WINDOW)
    found = [(w, Z) for bracket in brackets for w, Z in source.solve(bracket)
             if good(Z) and not abs(w - house) <= QP_SCAN_ROOT_SAME * source.tol]    # the house's root once more: out
    if good(weight):
        found.append((house, weight))
    found.sort(key=lambda got: abs(got[0] - a))
    root, Z = found.pop(0) if found else (house, weight)
    if np.isfinite(house) and root != house and not good(weight):
        found.append((house, weight))
    return root, Z, good(Z), found


def _negative_weight(fit, root):
    """The integral of the positive Im of the fit on w + i eta near the root, relative to that of |Im|."""
    w = root + np.linspace(-HEDIN_QP_WINDOW, HEDIN_QP_WINDOW, 4001)
    im = fit(w + 1j * HEDIN_QP_ETA).imag
    total = np.abs(im).sum()
    return 0.0 if total == 0 else float(np.clip(im, 0.0, None).sum() / total)


def quasiparticle(alg, hist, n, p, z_max=CLOSED_FORMS_Z_MAX):
    """The Quasiparticle of start orbital p in cycle n of the run hist on the backend alg, with weights up to z_max
    (z_max = 1: the house rule, the root of largest Z in (0, 1]). A run with targets (run_cycles' targets) holds its
    last cycle's self-energy in their columns alone, and refuses any other p there."""
    targets = getattr(hist, 'targets', None)
    if targets is not None and n % len(hist.sigmas) == len(hist.sigmas) - 1 and p not in targets:
        raise ValueError(f'cycle {n} of this run holds its self-energy in the target columns {list(targets)} alone, '
                         f'not orbital {p}: run it with {p} among the targets')
    d_sigma = hist.sigmas[n] - hist.sigmas[0]
    a = float(alg.e[p] + d_sigma.static[p, p].real)
    if d_sigma.dyn is None:
        return Quasiparticle(p, a, 1.0, True)
    points = min(alg.grids.n_fermion, alg.numerics.hedin.qp_pade_points)
    if points < 4:
        raise ValueError(f'the grid holds {points} Matsubara points with nu > 0, and the continuation\'s stability '
                         f'check fits half of them: at least 4 are needed (a larger n_fermion or nu_cutoff)')
    entries = []
    with collecting(entries):
        fit = continued_sigma(alg, d_sigma, p)
        root, z, good, others = _solve(a, fit, z_max)
        found = np.isfinite(root)
        if not found:
            flag('no_root', f'the continued quasiparticle equation of cycle {n}, orbital {p}, has no root in the '
                 f'widest scan window about {a:.6f} Ha', QPNoRoot)
        elif not 0.0 < z <= z_max:
            flag('z_outside', f'the root of cycle {n}, orbital {p}, at {root:.6f} Ha has Z = {z:.4g}, outside '
                 f'(0, {z_max:g}]: kept as solved, no quasiparticle', QPWeightOutside)
        negative = _negative_weight(fit, root) if found else 0.0
        if negative > HEDIN_QP_CAUSAL_TOL:
            flag('hedin_qp_negative_weight',
                 f'the continued self-energy of cycle {n}, orbital {p}, has Im above zero near its quasiparticle at '
                 f'{root:.6f} Ha ({negative:.1e} of the integral of |Im|): negative spectral weight',
                 HedinContinuationWarning)
        keep = len(entries)
        with warnings.catch_warnings(), collecting([]):
            warnings.simplefilter('ignore')
            half = _solve(a, _fit(alg, d_sigma, p, points // 2), z_max)[0]
        del entries[keep:]
        if not (found and np.isfinite(half) and abs(half - root) <= HEDIN_QP_STABILITY_TOL):
            if not found:
                text = f'the continuation of cycle {n}, orbital {p}, has no quasiparticle root'
            else:
                what = 'has no root' if not np.isfinite(half) else f'moves to {half:.6f} Ha'
                text = (f'the quasiparticle of cycle {n}, orbital {p}, at {root:.6f} Ha {what} when the '
                        f'continuation keeps the lowest {points // 2} Matsubara points of {points}')
            flag('hedin_qp_unstable', text, HedinContinuationWarning)
    return Quasiparticle(p, root, z, good, gathered(entries), others)


def top_occupied(alg, count=2):
    """One start orbital for each of the `count` highest occupied levels, highest first, as the FCI vertex split
    names them (GW.fci_vertex_split.default_orbitals: the HOMO and the next lower level): the occupied orbitals are
    grouped into levels by qp_selection.degenerate_blocks, neighbours closer than QP_DEGENERACY_TOL being one level (a
    degenerate level, the two spins of a level in spin orbitals, or a chain of such neighbours wider than the
    tolerance), and each level's highest orbital stands for it. Fewer when there are fewer occupied levels. Refused:
    a count that is not a positive integer."""
    if isinstance(count, (bool, np.bool_)) or not isinstance(count, (int, np.integer)) or count < 1:
        raise ValueError(f'count = {count!r}: a positive integer')
    nocc = alg.start.nocc
    levels = degenerate_blocks(alg.e[:nocc], range(nocc), QP_DEGENERACY_TOL)
    return [max(level) for level in reversed(levels)][:count]


def quasiparticles(alg, hist, n, orbitals=None, z_max=CLOSED_FORMS_Z_MAX):
    """The Quasiparticles of cycle n for the start orbitals given (by default the highest occupied and the
    lowest empty), with weights up to z_max (`quasiparticle`)."""
    if orbitals is None:
        orbitals = (alg.start.nocc - 1, alg.start.nocc)
    return [quasiparticle(alg, hist, n, p, z_max) for p in orbitals]
