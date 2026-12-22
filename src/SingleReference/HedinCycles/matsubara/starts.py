"""The start lines of the Hedin cycles on a System: self-consistent Hartree ('H') or Hartree-Fock ('HF').

Both are solved at zero temperature by aufbau: the nocc lowest levels of the Fock matrix F = h + s J[D]
(Hartree) or F = h + s J[D] - K[D] (Hartree-Fock) are occupied, with D the density matrix over the system's
orbitals (all spin orbitals for spin = 1, one spin block for spin = 2), s the system's spin (1 for spin
orbitals, 2 for a closed shell in spatial orbitals, where nocc = nelec / 2),
J[D]_pq = sum_P B^P_pq tr(B^P D) and K[D] = sum_P B^P D B^P. The chemical potential mu lies in
the middle of the gap between the highest occupied and the lowest empty level. A start line without a
gap (a degenerate, partly filled level, as the Hartree line of a one-electron system has) cannot be
put on the Matsubara axis at low temperature and is refused.

The SCF begins from the density of the system's reference mean field when it has one (System.reference,
set by from_pyscf), else from the aufbau density of h, from which it can end on another solution (N2/STO-3G:
a symmetry-broken one, 0.37 Ha from the RHF's HOMO). It accelerates by DIIS over the last HEDIN_SCF_DIIS pairs
(F_i, e_i), e_i = F_i D_i - D_i F_i, and stops when the commutator max |F D - D F| of the current density (F built
from D) and the density change of the next step are both below HEDIN_SCF_TOL, so a stalled DIIS cannot end the
SCF. A DIIS step that moves the density by less than HEDIN_SCF_STALL times the commutator has stalled (it gives
the density back) and restarts DIIS from a plain step. The HF start's levels are checked against the
reference's where those are Hartree-Fock levels: a difference above HEDIN_START_REFERENCE_TOL keeps the start
and raises the flag 'hedin_start_off_reference' (HedinStartWarning).

On a system with irreps (System.irreps, cost lever 4) the converged Fock matrix is diagonalized one irrep at a time
(eigh_by_irrep) and the levels sorted, so that every orbital of the start carries one irrep and the backend's static
kernel stays block diagonal over the pair irreps. One eigh would mix the irreps of a degenerate set (Ar's 3p, 4p and
3d) and of levels of different irreps that lie close (CH4's, NH3's and SiH4's at 1e-7 to 1e-6 Ha). The Fock
matrix's elements between irreps, relative to its largest, are dropped up to HEDIN_IRREP_TOL (2.3e-14 on
N2/6-31+G*), and above it the start takes one eigh and runs without irreps, with the flag 'hedin_irreps_broken'.
The levels agree with one eigh's to rounding (1.1e-15 Ha on Ar/6-31+G*), and inside each degenerate set the orbitals
are another basis of the same space.
"""
import numpy as np

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import (HEDIN_GAP_MIN, HEDIN_IRREP_TOL, HEDIN_SCF_DIIS, HEDIN_SCF_DIIS_RCOND,
                                         HEDIN_SCF_STALL, HEDIN_START_REFERENCE_TOL)
from src.Base.numerics.numerics import HedinNumerics
from src.SingleReference.HedinCycles.matsubara.systems import HedinIrrepsWarning, irrep_offset, pair_irreps


class HedinStartWarning(UserWarning):
    """The HF start ended on levels other than those of the mean field its system was built from."""


class StartLine:
    """The converged start: e (levels), C (their orbitals in the system's basis), nocc, mu, gap,
    the Fock matrix F in the system's basis, and from start_line the SCF's iterations and the commutator
    max |F D - D F| of the density D it ended on (None for a line built otherwise). irreps are the irreps of the
    orbitals (the columns of C) where the start was diagonalized one irrep at a time (eigh_by_irrep), else None, and
    irreps_dropped the largest element of F between irreps that it left out, relative to F's largest (None without
    irreps)."""

    def __init__(self, start, e, C, nocc, F, iterations=None, commutator=None, irreps=None, irreps_dropped=None):
        self.start, self.e, self.C, self.nocc, self.F = start, e, C, nocc, F
        self.iterations, self.commutator = iterations, commutator
        self.irreps, self.irreps_dropped = irreps, irreps_dropped
        self.gap = e[nocc] - e[nocc - 1]
        self.mu = 0.5 * (e[nocc] + e[nocc - 1])


def hartree(B, D):
    """J[D]_pq = sum_P B^P_pq tr(B^P D), the traces first (N_aux N^2 products)."""
    return np.tensordot(np.tensordot(B, D, axes=([1, 2], [1, 0])), B, axes=1)


def exchange(B, D):
    """K[D]_pq = sum_P,rs B^P_pr D_rs B^P_sq, B^P D first (N_aux N^3 products)."""
    return np.tensordot(B @ D, B, axes=([0, 2], [0, 1]))


def fock(system, D, start):
    F = system.h + system.spin * hartree(system.B, D)
    if start == 'HF':
        F = F - exchange(system.B, D)
    return F


def eigh_by_irrep(F, irreps):
    """The levels and orbitals of the symmetric matrix F (N x N) over orbitals with the irreps `irreps`, one irrep at a
    time: an eigh of F's block on each irrep, the levels then sorted (stably, so that levels equal to the last bit keep
    the irreps' order). Returns the levels, the orbitals (columns, exact zeros outside their irrep), the orbitals'
    irreps, and the largest element of F between irreps relative to F's largest, which the blocks leave out."""
    F, irreps = np.asarray(F), np.asarray(irreps)
    dropped = irrep_offset(F, pair_irreps(irreps) != 0)
    N = F.shape[0]
    e, C, labels, k = np.empty(N), np.zeros((N, N), dtype=F.dtype), np.empty(N, dtype=np.int64), 0
    for g in np.unique(irreps):
        idx = np.flatnonzero(irreps == g)
        w, U = np.linalg.eigh(F[np.ix_(idx, idx)])
        e[k:k + len(idx)], labels[k:k + len(idx)] = w, g
        C[idx, k:k + len(idx)] = U
        k += len(idx)
    order = np.argsort(e, kind='stable')
    return e[order], C[:, order], labels[order], dropped


def _aufbau(F, nocc):
    """The density of the nocc lowest levels of F."""
    _, C = np.linalg.eigh(F)
    return C[:, :nocc] @ C[:, :nocc].T


def diis(focks, errors):
    """DIIS's Fock matrix sum_i c_i F_i with sum_i c_i = 1 and |sum_i c_i e_i| least, over the pairs (F_i, e_i)
    (the newest last). c solves the least-squares problem on the differences e_i - e_k from the newest error
    vector e_k, with the singular values below HEDIN_SCF_DIIS_RCOND times the largest dropped. Linearly dependent
    errors, as on the Hubbard dimer, whose density has one free parameter, give the minimum-norm c, where the
    bordered normal equations of DIIS would be singular."""
    if len(focks) == 1:
        return focks[0]
    E = np.stack([(e - errors[-1]).ravel() for e in errors[:-1]], axis=1)
    c = np.linalg.lstsq(E, -errors[-1].ravel(), rcond=HEDIN_SCF_DIIS_RCOND)[0]
    return focks[-1] + sum(ci * (f - focks[-1]) for ci, f in zip(c, focks[:-1]))


def start_line(system, start, hedin=None):
    """Solve the start's mean field by aufbau with DIIS (diis) on the commutator FD - DF, until the commutator of
    the current density and the change of the next step are both below hedin.scf_tol, in at most
    hedin.scf_max_iter iterations (a Numerics hedin section, its defaults if None), from the reference density of
    the system if it has one, else from the aufbau density of h. A DIIS step that moves the density by less than
    HEDIN_SCF_STALL times the commutator (a stall) drops the DIIS history and takes the plain step."""
    hedin = HedinNumerics() if hedin is None else hedin
    if start not in ('H', 'HF'):
        raise ValueError(f"unknown start {start!r}: choose 'H' or 'HF'")
    nocc = system.nocc
    reference = getattr(system, 'reference', None)
    if reference is not None:
        D = np.array(reference.density, dtype=float)
    else:
        D = _aufbau(system.h, nocc)
    focks, errors = [], []
    for iteration in range(1, hedin.scf_max_iter + 1):
        F = fock(system, D, start)
        err = F @ D - D @ F
        commutator = np.abs(err).max()
        focks, errors = (focks + [F])[-HEDIN_SCF_DIIS:], (errors + [err])[-HEDIN_SCF_DIIS:]
        D_new = _aufbau(diis(focks, errors), nocc)
        change = np.abs(D_new - D).max()
        if commutator < hedin.scf_tol and change < hedin.scf_tol:
            D = D_new
            break
        if len(focks) > 1 and change < HEDIN_SCF_STALL * commutator:
            focks, errors = focks[-1:], errors[-1:]
            D_new = _aufbau(F, nocc)
        D = D_new
    else:
        raise RuntimeError(f'the {start} start did not converge in {hedin.scf_max_iter} iterations '
                           f'(last commutator {commutator:.1e}, density change {change:.1e})')
    F = fock(system, D, start)
    irreps, dropped = getattr(system, 'irreps', None), None
    if irreps is not None:
        e, C, irreps, dropped = eigh_by_irrep(F, irreps)
        if dropped > HEDIN_IRREP_TOL:
            flag('hedin_irreps_broken',
                 f'the {start} start of {system.name!r} couples orbitals of different irreps at {dropped:.1e} of its '
                 f'Fock matrix\'s largest element, above HEDIN_IRREP_TOL = {HEDIN_IRREP_TOL:g}: its SCF ended on a '
                 f'density that breaks the point group, and the start takes one eigh and runs without irreps',
                 HedinIrrepsWarning)
            irreps, dropped = None, None
    if irreps is None:
        e, C = np.linalg.eigh(F)
    line = StartLine(start, e, C, nocc, F, iteration, float(np.abs(F @ D - D @ F).max()), irreps, dropped)
    if line.gap < HEDIN_GAP_MIN:
        raise ValueError(f'the {start} start of {system.name!r} has no gap ({line.gap:.1e} Ha between the '
                         f'highest occupied and the lowest empty level): the chemical potential cannot be '
                         f'put between them, so the Matsubara cycles at low temperature are refused')
    if start == 'HF' and reference is not None and reference.levels is not None:
        off = float(np.abs(np.sort(e) - np.sort(reference.levels)).max())
        if off > HEDIN_START_REFERENCE_TOL:
            flag('hedin_start_off_reference',
                 f'the HF start of {system.name!r} ended on levels up to {off:.2e} Ha from those of the mean field '
                 f'the system was built from: its SCF found another solution, or the mean field is not converged',
                 HedinStartWarning)
    return line
