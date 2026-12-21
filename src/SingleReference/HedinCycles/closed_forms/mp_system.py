"""E0: the Moller-Plesset (MP) scaling of a System, which keeps the Hartree-Fock line f fixed at every coupling lambda
(milestone 3, step 1, TEST_PLAN section 3).

A System holds the one-body Hamiltonian h and the Coulomb factors B, with (pq|rs) = sum_P B^P_pq B^P_rs. Its HF start
line (`matsubara.starts.start_line`) occupies its nocc lowest orbitals, whose projector is the density D_HF, and its
Fock matrix is

    f = h + v_HF[D_HF],   v_HF[D] = s J[D] - K[D],

with J[D]_pq = sum_P B^P_pq tr(B^P D) and K[D] = sum_P B^P D B^P the backend's Hartree and exchange matrices and s = 2
the factor of a closed loop in spatial orbitals (`matsubara.starts.fock`). The MP partition H(lambda) = F + lambda
(H - F), with F the sum of f over the electrons, gives the System at coupling lambda

    h_lambda = h + (1 - lambda) v_HF[D_HF],   B_lambda = sqrt(lambda) B,

whose interaction is lambda v and whose HF potential at D_HF is lambda v_HF[D_HF]. Its Fock matrix at D_HF is f at
every lambda, so D_HF stays its HF solution and the levels eps_p of f stay its HF levels. Every cycle of the Hedin
schemes from (HF) is then a power series in lambda whose coefficients are fixed-order diagrams on f with the bare
interaction, the objects the closed forms give order by order. `System.scaled` (v -> lambda v) reruns the start
instead, so its HF line moves with lambda and its coefficients mix the orders.

The System at lambda is a closed shell in spatial orbitals (`systems.spatial`), in the orbital basis of the System it
scales. Its Reference holds D_HF, where the backend's start begins, and the levels eps of f, which the backend's HF
start must reproduce (it raises the flag 'hedin_start_off_reference' otherwise). The backend cuts its response
factors relative to the largest (`matsubara.backend.leading_factors`), so it keeps the same factors, times
sqrt(lambda), at every lambda. D_HF is the density of the backend's own HF start on the System, converged to its SCF
tolerance (Numerics.hedin.scf_tol), not the mean field's the System was built from, so that f is the backend's HF line
to that tolerance.

A System with a frozen core (`systems.from_pyscf` with ncore > 0) holds the core's mean field in h, and its scaling
acts on the active electrons alone. That is the MP partition of all electrons with the core frozen: there the core's
mean field enters once as part of (1 - lambda) v_HF and once from lambda v at the frozen core's density, and the two
add to the whole of it, which stays in h at every lambda.
"""
import numbers

import numpy as np

from src.Base.numerics.numerics import Numerics
from src.SingleReference.HedinCycles.matsubara.starts import fock, start_line
from src.SingleReference.HedinCycles.matsubara.systems import Reference, spatial


class MPScaling:
    """The MP scaling of a closed-shell System (spin = 2) about its HF start line: system, the System at lambda = 1,
    line, its HF StartLine (`start_line` with the hedin section of `numerics`, its defaults if None), density, D_HF
    (N, N), the projector on the line's nocc lowest orbitals, potential, v_HF[D_HF] (N, N), fock, f = h + v_HF[D_HF]
    as the backend builds it, and levels, the eigenvalues of f in ascending order (its lower triangle, as the
    backend's start reads it). at(lam) gives the System at coupling lam."""

    def __init__(self, system, numerics=None):
        if getattr(system, 'spin', None) != 2:
            raise ValueError(f'the MP scaling takes a closed shell in spatial orbitals (spin = 2), as the closed forms '
                             f'do, got spin = {getattr(system, "spin", None)!r}: build the System with '
                             f'spin_adapted=True')
        hedin = (Numerics() if numerics is None else numerics).hedin
        self.system = system
        self.line = start_line(system, 'HF', hedin)
        C = self.line.C[:, :self.line.nocc]
        D = C @ C.T
        self.density = 0.5 * (D + D.T)
        self.fock = fock(system, self.density, 'HF')
        self.potential = self.fock - system.h
        self.levels = np.linalg.eigh(self.fock)[0]

    def at(self, lam):
        """The System at coupling lam, a real number above 0: h_lam = h + (1 - lam) v_HF[D_HF] and B_lam =
        sqrt(lam) B, with the Reference (D_HF, eps) and the System's irreps (where pyscf ran with symmetry: h_lam and
        B_lam keep them, since v_HF[D_HF] is built from orbitals of one irrep each). At lam = 1 its h and B are the
        System's own, bit for bit."""
        if isinstance(lam, (bool, np.bool_)) or not isinstance(lam, numbers.Real):
            raise ValueError(f'lam = {lam!r}: the coupling must be a real number above 0 (real Coulomb factors '
                             f'sqrt(lam) B)')
        lam = float(lam)
        if not (np.isfinite(lam) and lam > 0):
            raise ValueError(f'lam = {lam!r}: the coupling must be a finite number above 0 (real Coulomb factors '
                             f'sqrt(lam) B, and at lam = 0 no interaction)')
        s = self.system
        return spatial(s.h + (1.0 - lam) * self.potential, np.sqrt(lam) * s.B, s.nelec,
                       f'{s.name}, MP lambda = {lam:.12g}', Reference(self.density, self.levels), irreps=s.irreps)


def mp_system(system, lam, numerics=None):
    """The MP-scaled System of a closed-shell System at coupling lam: MPScaling(system, numerics).at(lam). For
    several couplings make one MPScaling, which runs the HF start once."""
    return MPScaling(system, numerics).at(lam)
