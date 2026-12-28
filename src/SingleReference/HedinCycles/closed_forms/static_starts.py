"""Starts of the closed forms beside Hartree and Hartree-Fock: COHSEX, quasiparticle self-consistent GW (qsGW) and the
PBEh hybrid functionals, as a Start of the kind 'static' (2026-12-28).

Symbols. v is the Coulomb interaction with the integrals (pq|rs) over real orthonormal orbitals, s the factor of a
closed loop (2 for a closed shell in spatial orbitals), D the density matrix of one spin, Sigma_H, Sigma_x and Sigma_HF
the Hartree, the exchange and the Hartree-Fock self-energy. The start's self-energy is that of `start.Start`,

    Sigma^(0)[G] = Sigma_H[G] + Sigma_U[G] + V,   (Sigma_U)_pq = -sum_rs (pr|U|qs) D_rs,

with a static interaction U and a one-body potential V that are held fixed where Sigma^(0) is differentiated with
respect to G. All starts are self-consistent in their orbitals and levels:

- cohsex_start: U = W(0), the static interaction of the random-phase approximation (RPA) at the start's own levels, and
  V its Coulomb hole, V_pq = 1/2 sum_r (pr|W(0) - v|rq). The two are GW's self-energy without the differences of the
  levels in its energy denominators.
- qsgw_start: the orbitals and levels of quasiparticle self-consistent GW, with the static Hermitian self-energy of
  MBPTcode's qsGW (`GW.self_energy.SelfEnergySolver.static_self_energy_matrix`, regularized with the flow
  QSGW_SRG_FLOW) in the place of the correlation. U = W(0) at them, and V is what makes the two agree, so the kernel
  leaves out how that self-energy depends on the levels and through W on the density.
- pbeh_start: the hybrid functional with the fraction a of exact exchange, U = a v and V = (1 - a) PBE exchange + PBE
  correlation at the start's density. a = 0.25 is PBE0 and a = 0 is PBE.

Space. Each start is made from an (HF) Start `hf` and lives in the space of its orbitals. A frozen core stays
Hartree-Fock's: its orbitals always, and its potential too but for the functional's, which pbeh_start takes on the whole
density. As from (HF), the full factors B_hf give the Hartree and exchange self-energies of v, and the cut ones B all
that responds or is screened, W(0) - v and qsGW's self-energy included.

Iterations. The start's Fock matrix F(C, e) = h + s J[D] - K[D] + Y(C, e), with h the one-body Hamiltonian, J and K the
backend's Hartree and exchange matrices (`matsubara.starts`) and Y the start's part beyond Hartree-Fock's, depends on
every orbital C and level e through W(0) and qsGW's self-energy, not on the density alone. So the error of an iteration
is F(C, e) - C diag(e) C^T, the new matrix less the one that gave C and e, for the backend's extrapolation (`diis`)."""
from dataclasses import dataclass

import numpy as np

from src.Base.numerics.constants import (CLOSED_FORMS_START_ACCEPT, CLOSED_FORMS_START_GRID,
                                         CLOSED_FORMS_START_MAX_ITER, CLOSED_FORMS_START_STALL, CLOSED_FORMS_START_TOL,
                                         HEDIN_GAP_MIN, HEDIN_SCF_DIIS, HEDIN_START_REFERENCE_TOL, QSGW_SRG_FLOW)
from src.SingleReference.GW.self_energy import SelfEnergySolver
from src.SingleReference.HedinCycles.closed_forms.sg_il_cycle2 import casida_from_matrices
from src.SingleReference.HedinCycles.closed_forms.start import Start
from src.SingleReference.HedinCycles.matsubara.starts import diis, eigh_by_irrep, exchange, hartree


@dataclass(frozen=True)
class StaticSCF:
    """What a start's iterations did: their number, error, the largest element (Ha) of F(C, e) - C diag(e) C^T at the
    end, and left, the same at the orbitals and levels that the start has, what one more iteration would still move."""
    iterations: int
    error: float
    left: float


def cohsex_start(hf):
    """(Start, StaticSCF) of COHSEX from the (HF) Start hf."""
    def beyond(C, e):
        # with K_U[M]_pq = sum_rs (pr|U|qs) M_rs the screened exchange and the Coulomb hole less the exchange of v are
        # -K_W[D] + (K_W - K_v)[1 / 2] + K_v[D]
        B_x, M = _screened(hf, C, e), 0.5 * np.eye(hf.N) - _density(C, hf.nocc)
        return exchange(B_x, M) - exchange(hf.B, M), B_x
    return _self_consistent(hf, 'COHSEX', beyond)


def qsgw_start(hf, workers=1):
    """(Start, StaticSCF) of qsGW from the (HF) Start hf of a closed shell in spatial orbitals, qsGW's self-energy on
    `workers` threads."""
    _closed_shell(hf, 'qsgw_start')
    no = hf.nocc

    def beyond(C, e):
        B = C.T @ hf.B @ C
        X = B[:, :no, no:].reshape(len(B), -1)
        J = hf.spin * X.T @ X                                                   # the direct RPA's s (ia|jb)
        Om, XpY, _ = casida_from_matrices(np.diag((e[no:][None, :] - e[:no][:, None]).ravel()) + J, J)
        sigma = SelfEnergySolver(e, df_coeff=B, spin_mode='restricted').static_self_energy_matrix(
            no, Om, X @ XpY, flow=QSGW_SRG_FLOW, n_workers=workers)
        return C @ sigma @ C.T, _screened(hf, C, e)
    return _self_consistent(hf, 'qsGW', beyond)


def pbeh_start(hf, mf, ncore, a):
    """(Start, StaticSCF) of PBEh with the fraction a of exact exchange from the (HF) Start hf of a closed shell in
    spatial orbitals. mf is the pyscf mean field whose orbitals above the ncore lowest are the basis of hf's system
    (`matsubara.systems.from_pyscf`)."""
    from pyscf import dft
    _closed_shell(hf, 'pbeh_start')
    if not 0 <= a <= 1:
        raise ValueError(f'the fraction of exact exchange lies between 0 and 1, got {a!r}')
    if hf.C is None:
        raise ValueError('pbeh_start needs the orbitals of the start (Start.from_system keeps them)')
    core, active = mf.mo_coeff[:, :ncore], mf.mo_coeff[:, ncore:]
    if active.shape[1] != hf.N:
        raise ValueError(f'mf has {active.shape[1]} orbitals above {ncore} and the start {hf.N}')
    active = active @ hf.C

    def density(C):
        filled = np.hstack([core, active @ C[:, :hf.nocc]])
        return 2.0 * filled @ filled.T
    dm = density(np.eye(hf.N))
    off = np.abs(active.T @ mf.get_fock(dm=dm) @ active - np.diag(hf.e)).max()
    if off > HEDIN_START_REFERENCE_TOL:
        raise ValueError(f'the Hartree-Fock matrix of mf is {off:.1e} Ha from the levels of the start: they are not of '
                         f'one molecule, frozen core and basis, or mf is no Hartree-Fock mean field')
    grids = dft.gen_grid.Grids(mf.mol)
    grids.level = CLOSED_FORMS_START_GRID
    grids.build()

    def beyond(C, e):
        dm = density(C)
        vxc = dft.numint.NumInt().nr_rks(mf.mol, grids, f'{1.0 - a}*PBE, PBE', dm)[2]
        # the functional's potential in the place of the fraction 1 - a of the exact exchange -K / 2
        return active.T @ (vxc + 0.5 * (1.0 - a) * mf.get_k(dm=dm)) @ active, np.sqrt(a) * hf.B
    return _self_consistent(hf, f'PBEh({a:g})', beyond)


def _closed_shell(hf, what):
    if hf.spin != 2:
        raise ValueError(f'{what} takes a closed shell in spatial orbitals (spin = 2), got spin = {hf.spin!r}')


def _density(C, nocc):
    return C[:, :nocc] @ C[:, :nocc].T


def _screened(hf, C, e):
    """The factors of the static RPA interaction W(0) = sum_PQ B^P [(1 - chi0(0))^-1]_PQ B^Q at the orbitals C over
    those of hf and their levels e, in hf's orbitals: M^(1/2) B with M = (1 - chi0(0))^-1, one pair irrep at a time, so
    that each stays in its own."""
    no, B = hf.nocc, hf.B
    X = (C[:, :no].T @ B @ C[:, no:]).reshape(len(B), -1)
    chi0 = -2.0 * hf.spin * (X / (e[no:][None, :] - e[:no][:, None]).ravel()) @ X.T
    labels = np.zeros(len(B), dtype=int) if hf.factor_irreps is None else hf.factor_irreps
    out = np.empty_like(B)
    for y in np.unique(labels):
        q = np.flatnonzero(labels == y)
        x, U = np.linalg.eigh(np.eye(len(q)) - 0.5 * (chi0 + chi0.T)[np.ix_(q, q)])
        out[q] = np.tensordot((U / np.sqrt(x)) @ U.T, B[q], 1)
    return out


def _self_consistent(hf, what, beyond):
    """(Start, StaticSCF) of the start called `what` (module docstring). beyond(C, e) gives Y and the factors of U, both
    over the orbitals of hf, at the orbitals C over them and the levels e."""
    if hf.kind != 'HF':
        raise ValueError(f'the {what} start is made from an (HF) start, got {hf.kind!r}')
    no = hf.nocc

    def v_hf(C):
        D = _density(C, no)
        return hf.spin * hartree(hf.B_hf, D) - exchange(hf.B_hf, D)
    h = np.diag(hf.e) - v_hf(np.eye(hf.N))

    def fock(C, e):
        if not e[no] - e[no - 1] > HEDIN_GAP_MIN:
            raise ValueError(f'the {what} start of {hf.name!r} has no gap ({e[no] - e[no - 1]:.1e} Ha)')
        Y, B_x = beyond(C, e)
        return h + v_hf(C) + Y, B_x

    def levels(F):
        return (*np.linalg.eigh(F), None) if hf.irreps is None else eigh_by_irrep(F, hf.irreps)[:3]
    e, C, focks, errors, size, best = hf.e, np.eye(hf.N), [], [], [], None
    while True:
        F = fock(C, e)[0]
        focks, errors = (focks + [F])[-HEDIN_SCF_DIIS:], (errors + [F - (C * e) @ C.T])[-HEDIN_SCF_DIIS:]
        size.append(float(np.abs(errors[-1]).max()))
        if size[-1] == min(size):
            best = F
        stalled = len(size) - 1 - int(np.argmin(size)) >= CLOSED_FORMS_START_STALL
        if size[-1] < CLOSED_FORMS_START_TOL or stalled and min(size) < CLOSED_FORMS_START_ACCEPT:
            break
        if len(size) == CLOSED_FORMS_START_MAX_ITER:
            raise RuntimeError(f'the {what} start of {hf.name!r} did not converge in {len(size)} iterations: the last '
                               f'error is {size[-1]:.1e} Ha and the least {min(size):.1e} Ha')
        e, C, _ = levels(diis(focks, errors))
    e, C, irreps = levels(best)
    F, B_x = fock(C, e)
    full = C.T @ (h + v_hf(C)) @ C                                              # Hartree-Fock's on this density
    shift = 0.5 * (full + full.T) - np.diag(e)
    start = Start('static', e, 0.5 * (e[no - 1] + e[no]), no, C.T @ hf.B @ C, C.T @ hf.B_hf @ C, hf.spin, hf.name,
                  irreps, None if hf.C is None else hf.C @ C, C.T @ B_x @ C, shift)
    return start, StaticSCF(len(size), min(size), float(np.abs(C.T @ F @ C - np.diag(e)).max()))
