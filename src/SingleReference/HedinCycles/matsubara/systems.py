"""Systems for the Matsubara backend of the Hedin cycles, in spin orbitals or, for a closed shell, in spatial
orbitals.

A System holds the one-body Hamiltonian h (an N x N matrix over N orbitals), the Coulomb factor vectors B^P
with (pq|rs) = sum_P B^P_pq B^P_rs (each B^P an N x N matrix), the number of electrons and spin, the number
of electrons an orbital takes. With spin = 1 the orbitals are spin orbitals in two blocks: the spatial
orbitals with spin up, then the same ones with spin down (the factors are the same in both blocks). With
spin = 2 they are the spatial orbitals of a closed shell (spin adaptation). Every source of the cycles is a
charge density, so for a closed shell every object of the cycles is the same for both spins (the singlet
channel), and the spatial form holds one spin block with a factor 2 on every closed fermion loop: the Hartree
term, the polarizability and their tangents. The factors are exact: an eigendecomposition of the two-electron
integrals, or the on-site vectors of a Hubbard model. A model Hamiltonian enters through its integral arrays,
so the coupling can be scaled (v -> lambda v) by scaling the factors.

A System built from a mean field (from_pyscf) keeps it as its Reference: the occupied projector over the
system's orbitals (one spin block for spin = 2, both for spin = 1), where the start lines' SCF begins, and, for a
closed-shell Hartree-Fock mean
field, its levels, which the HF start must reproduce. From the core Hamiltonian's aufbau density the SCF can
end on another solution: on N2/STO-3G it converges to a symmetry-broken one whose HOMO and LUMO lie at -0.169
and -0.072 Ha, against the RHF's -0.539 and +0.281 Ha.
"""
from dataclasses import dataclass

import numpy as np

from src.Base.numerics.constants import HEDIN_FACTOR_TOL


@dataclass(frozen=True)
class Reference:
    """The mean field a System was built from: density, the (N, N) occupied projector over the system's orbitals
    (one spin block for spin = 2, both spin blocks for spin = 1), and levels, its N levels where they are the HF
    start's (a closed-shell RHF), else None."""
    density: np.ndarray
    levels: np.ndarray = None


class System:
    """h: (N, N) one-body Hamiltonian, B: (N_aux, N, N) Coulomb factors, nelec: electrons, name, spin: 1 for
    spin orbitals, 2 for a closed shell in spatial orbitals (an even nelec, nelec / 2 orbitals occupied), and
    reference: the Reference of the mean field the system was built from, or None."""

    def __init__(self, h, B, nelec, name='', spin=1, reference=None):
        h, B = np.asarray(h, dtype=float), np.asarray(B, dtype=float)
        if h.ndim != 2 or h.shape[0] != h.shape[1]:
            raise ValueError(f'h must be a square matrix, got shape {h.shape}')
        if B.ndim != 3 or B.shape[1:] != h.shape:
            raise ValueError(f'B must have shape (N_aux, {h.shape[0]}, {h.shape[0]}), got {B.shape}')
        if isinstance(spin, bool) or not isinstance(spin, (int, np.integer)) or spin not in (1, 2):
            raise ValueError(f'spin must be the integer 1 (spin orbitals) or 2 (a closed shell in spatial orbitals), '
                             f'got {spin!r}')
        if not isinstance(nelec, (int, np.integer)) or isinstance(nelec, bool):
            raise ValueError(f'nelec must be an integer, got {nelec!r}')
        if spin == 2 and nelec % 2:
            raise ValueError(f'a closed shell in spatial orbitals needs an even number of electrons, got {nelec}')
        if not 0 < nelec // spin < h.shape[0]:
            raise ValueError(f'nelec must fill between 1 and {h.shape[0] - 1} orbitals of {spin} electron(s) each, '
                             f'got {nelec!r}')
        if reference is not None:
            D = np.asarray(reference.density, dtype=float)
            if D.shape != h.shape or not np.allclose(D, D.T, atol=1e-12) or abs(np.trace(D) - nelec // spin) > 1e-8:
                raise ValueError(f'the reference density must be a symmetric {h.shape} matrix holding the '
                                 f'{nelec // spin} occupied orbitals of the system')
            if reference.levels is not None and np.shape(reference.levels) != (h.shape[0],):
                raise ValueError(f'the reference levels must be {h.shape[0]} numbers, got shape '
                                 f'{np.shape(reference.levels)}')
        self.h, self.B, self.nelec, self.name, self.spin = h, B, int(nelec), name, int(spin)
        self.reference = reference

    @property
    def norb(self):
        return self.h.shape[0]

    @property
    def nocc(self):
        """The number of occupied orbitals (spin orbitals for spin = 1, spatial orbitals for spin = 2)."""
        return self.nelec // self.spin

    def scaled(self, lam):
        """The same system with the interaction scaled, v -> lam v (the factors by sqrt(lam)). The reference
        density stays the SCF's first density, and the reference levels, which hold at lam = 1, are dropped."""
        if lam < 0:
            raise ValueError('a negative coupling scale has no real Coulomb factors')
        reference = None if self.reference is None else Reference(self.reference.density)
        return System(self.h, np.sqrt(lam) * self.B, self.nelec, f'{self.name}, v x {lam}', self.spin, reference)

    def eri(self):
        """(pq|rs) over the system's orbitals, rebuilt from the factors (for small systems and tests)."""
        return np.einsum('Ppq,Prs->pqrs', self.B, self.B)


def spin_orbital(h_spatial, factors_spatial, nelec, name='', reference=None):
    """A System from spatial h (n x n) and spatial factors (N_aux, n, n): both spin blocks. reference, if
    given, is already in spin orbitals."""
    n = h_spatial.shape[0]
    h = np.zeros((2 * n, 2 * n))
    h[:n, :n] = h[n:, n:] = h_spatial
    B = np.zeros((factors_spatial.shape[0], 2 * n, 2 * n))
    B[:, :n, :n] = B[:, n:, n:] = factors_spatial
    return System(h, B, nelec, name, reference=reference)


def spatial(h_spatial, factors_spatial, nelec, name='', reference=None):
    """A closed shell in spatial orbitals (spin = 2): the spin-adapted form of spin_orbital(...)."""
    return System(h_spatial, factors_spatial, nelec, name, spin=2, reference=reference)


def coulomb_factors(eri_spatial):
    """Exact factors B^P_ij of (ij|kl) by eigendecomposition of the (ij),(kl) matrix, keeping the
    eigenvalues above HEDIN_FACTOR_TOL times the largest."""
    n = eri_spatial.shape[0]
    V = eri_spatial.reshape(n * n, n * n)
    w, U = np.linalg.eigh(0.5 * (V + V.T))
    if w.size == 0 or w.max() <= 0:
        return np.zeros((0, n, n))
    keep = w > HEDIN_FACTOR_TOL * w.max()
    return (U[:, keep] * np.sqrt(w[keep])).T.reshape(-1, n, n)


def hubbard_dimer(t=1.0, U=1.0, eps=(0.0, 0.0), nelec=2, spin_adapted=False):
    """Two sites with hopping t, on-site interaction U and site energies eps: h = [[e1, -t], [-t, e2]],
    (ii|ii) = U. The factors are the on-site vectors sqrt(U) |i><i|. spin_adapted=True gives the closed shell
    in spatial orbitals (an even nelec)."""
    if U < 0:
        raise ValueError('a negative U has no real Coulomb factors')
    h = np.array([[eps[0], -t], [-t, eps[1]]], dtype=float)
    B = np.zeros((2, 2, 2))
    B[0, 0, 0] = B[1, 1, 1] = np.sqrt(U)
    name = f'Hubbard dimer t={t} U={U} eps={tuple(eps)} N={nelec}'
    return spatial(h, B, nelec, name) if spin_adapted else spin_orbital(h, B, nelec, name)


def from_pyscf(mf, name='', spin_adapted=False, ncore=0):
    """A molecule in the orthonormal basis of a pyscf mean field's orbitals. spin_adapted=True gives the closed
    shell in spatial orbitals (an even number of electrons). A mean field that carries its occupations (one that
    was run) becomes the system's Reference: spin up where mo_occ > 0 and spin down where mo_occ > 1 are the
    start lines' first density, and the levels of a closed-shell Hartree-Fock mean field (no xc) are the HF
    start's check. Without occupations (orbitals set by hand) there is none.

    ncore > 0 freezes the ncore lowest orbitals, doubly occupied, at the mean field's own density: the system is
    then the active space of every orbital above them, with the core's Hartree-Fock potential in its one-body
    part and the other electrons (pyscf's CASCI effective Hamiltonian, as GW.fci_vertex_split builds the active
    space of its exact references), and its Reference holds the mean field's active occupations and levels.

    Refused: a density-fitted mean field (mf.with_df set), whose active space pyscf's CASCI would build on the
    fitted integrals while ncore = 0 takes the exact ones (GW.fci_vertex_split refuses it too), an mo_occ whose
    length differs from mo_coeff's columns (orbitals dropped without their occupations), spin_adapted=True for
    occupations other than 0 and 2 (spin adaptation needs a closed shell), and an ncore that is not an integer
    with 0 <= ncore and every core orbital doubly occupied below the highest occupied one, that splits a
    degenerate level (levels closer than QP_DEGENERACY_TOL), or that comes with a mean field without
    occupations."""
    from pyscf import ao2mo, mcscf
    from src.Base.numerics.constants import QP_DEGENERACY_TOL
    mol = mf.mol
    if getattr(mf, 'with_df', None) is not None:
        raise ValueError(f'mf.with_df = {type(mf.with_df).__name__}: from_pyscf builds the system on exact '
                         f'integrals, and with a frozen core pyscf would build its active space on the fitted ones: '
                         f'give a mean field without density fitting')
    C = np.asarray(mf.mo_coeff)
    if C.ndim != 2:
        raise ValueError('from_pyscf needs a restricted mean field (one set of orbitals)')
    n_all = C.shape[1]
    occ = getattr(mf, 'mo_occ', None)
    if occ is not None and np.shape(occ) != (n_all,):
        raise ValueError(f'mo_occ has shape {np.shape(occ)} for {n_all} orbitals (the columns of mo_coeff): give the '
                         f'occupations of the same orbitals, or mo_occ = None for orbitals set by hand')
    if isinstance(ncore, (bool, np.bool_)) or not isinstance(ncore, (int, np.integer)) or ncore < 0:
        raise ValueError(f'ncore = {ncore!r}: a non-negative integer')
    name = name or mol.atom.__str__()[:40]
    e = getattr(mf, 'mo_energy', None)
    if ncore:
        if occ is None:
            raise ValueError('a frozen core needs the mean field\'s occupations: give a mean field that was run')
        occ_all = np.asarray(occ, dtype=float)
        nocc = int(np.count_nonzero(occ_all > 0))
        if not (ncore < nocc and np.all(occ_all[:ncore] == 2)):
            raise ValueError(f'ncore = {ncore}: the core must be doubly occupied orbitals below the highest occupied '
                             f'one ({nocc} occupied)')
        if e is not None and abs(float(e[ncore]) - float(e[ncore - 1])) < QP_DEGENERACY_TOL:
            raise ValueError(f'ncore = {ncore} splits the degenerate level at {float(e[ncore]):.6f} Ha')
        n, nelec = n_all - ncore, mol.nelectron - 2 * ncore
        cas = mcscf.CASCI(mf, n, nelec)
        cas.verbose = 0
        h = np.asarray(cas.get_h1eff()[0])
        eri = ao2mo.restore(1, cas.get_h2eff(), n)
        occ = occ_all[ncore:]
        e = None if e is None else np.asarray(e, dtype=float)[ncore:]
    else:
        n, nelec = n_all, mol.nelectron
        h = C.T @ mf.get_hcore() @ C
        eri = ao2mo.restore(1, ao2mo.full(mol, C), n)
    make = spatial if spin_adapted else spin_orbital
    if occ is None:
        return make(h, coulomb_factors(eri), nelec, name)
    occ = np.asarray(occ, dtype=float)
    if spin_adapted and not np.all((occ == 0) | (occ == 2)):
        raise ValueError(f'spin_adapted=True needs a closed shell (every mo_occ 0 or 2), got {sorted(set(occ.tolist()))}')
    up, down = np.diag((occ > 0).astype(float)), np.diag((occ > 1).astype(float))
    closed_hf = (bool(np.all((occ == 0) | (occ == 2))) and getattr(mf, 'xc', None) is None
                 and e is not None and np.shape(e) == (n,))
    e = np.asarray(e, dtype=float) if closed_hf else None
    if spin_adapted:
        return spatial(h, coulomb_factors(eri), nelec, name, Reference(up, e))
    density = np.zeros((2 * n, 2 * n))
    density[:n, :n], density[n:, n:] = up, down
    levels = np.sort(np.concatenate([e, e])) if closed_hf else None
    return spin_orbital(h, coulomb_factors(eri), nelec, name, Reference(density, levels))
