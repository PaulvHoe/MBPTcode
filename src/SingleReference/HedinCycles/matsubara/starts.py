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
"""
import numpy as np

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import (HEDIN_GAP_MIN, HEDIN_SCF_DIIS, HEDIN_SCF_DIIS_RCOND, HEDIN_SCF_STALL,
                                         HEDIN_START_REFERENCE_TOL)
from src.Base.numerics.numerics import HedinNumerics


class HedinStartWarning(UserWarning):
    """The HF start ended on levels other than those of the mean field its system was built from."""


class StartLine:
    """The converged start: e (levels), C (their orbitals in the system's basis), nocc, mu, gap,
    the Fock matrix F in the system's basis, and from start_line the SCF's iterations and the commutator
    max |F D - D F| of the density D it ended on (None for a line built otherwise)."""

    def __init__(self, start, e, C, nocc, F, iterations=None, commutator=None):
        self.start, self.e, self.C, self.nocc, self.F = start, e, C, nocc, F
        self.iterations, self.commutator = iterations, commutator
        self.gap = e[nocc] - e[nocc - 1]
        self.mu = 0.5 * (e[nocc] + e[nocc - 1])


def hartree(B, D):
    return np.einsum('Ppq,Prs,sr->pq', B, B, D)


def exchange(B, D):
    return np.einsum('Ppr,rs,Psq->pq', B, D, B)


def fock(system, D, start):
    F = system.h + system.spin * hartree(system.B, D)
    if start == 'HF':
        F = F - exchange(system.B, D)
    return F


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
    e, C = np.linalg.eigh(F)
    line = StartLine(start, e, C, nocc, F, iteration, float(np.abs(F @ D - D @ F).max()))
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
