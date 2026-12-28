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

A System may carry its orbitals' irreps (System.irreps, cost lever 4, 2026-12-18): one non-negative integer label
per orbital in an Abelian point group, pyscf's irrep ids, which multiply by XOR, so that irreps[a] ^ irreps[b] is the
irrep of the pair (a, b). A spin orbital's label holds its spin as SPIN_IRREP_BIT (set for spin down), so that a pair
of opposite spins has that bit set. With irreps, the one-body part couples only orbitals of one irrep (up to
HEDIN_IRREP_TOL of its largest element), and each Coulomb factor sits on the pairs of one pair irrep, with exact zeros
elsewhere (pure_coulomb_factors). The start line then diagonalizes its Fock matrix one irrep at a time
(starts.eigh_by_irrep), and the backend's static kernel is exactly block diagonal over the pair irreps of the start's
orbitals, which the vertex solve uses (tangents.PAIR_BLOCKS). from_pyscf gives a system its orbitals' irreps where
pyscf ran with symmetry.
"""
from dataclasses import dataclass

import numpy as np

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import HEDIN_FACTOR_TOL, HEDIN_IRREP_TOL, HEDIN_ORTHONORMAL_TOL

#: The bit of a spin orbital's irrep label that marks spin down (System.irreps). pyscf's irrep ids of the Abelian point
#: groups lie below it, so the labels of two spin orbitals multiply by XOR as their irreps do, with this bit set for a
#: pair of opposite spins, which the static kernel never couples to a pair of equal spins.
SPIN_IRREP_BIT = 8

#: pyscf's Abelian point groups, whose irrep ids (0 to 7) multiply by XOR, and the groups whose ids reduce to theirs
#: modulo 10: an atom's SO3 and a linear molecule's Dooh to D2h, and Coov to C2v (pyscf.symm.basis's id maps and
#: linearmole_symm_descent).
XOR_GROUPS = ('D2h', 'C2h', 'C2v', 'D2', 'Cs', 'Ci', 'C2', 'C1')
DESCENT_GROUPS = ('SO3', 'Dooh', 'Coov')


class HedinIrrepsWarning(UserWarning):
    """A system, start line or vertex solve that was to use the orbitals' irreps runs without them (cost lever 4)."""


def pair_irreps(irreps):
    """The irreps of the orbital pairs, irreps[a] XOR irreps[b], as an (N, N) array."""
    irreps = np.asarray(irreps)
    return irreps[:, None] ^ irreps[None, :]


def irrep_offset(M, across):
    """The largest |M| where the boolean mask `across` holds, relative to the largest |M| (0 for an empty mask or a
    zero M)."""
    M = np.abs(np.asarray(M))
    top = float(M.max()) if M.size else 0.0
    return float(M[across].max()) / top if top > 0 and np.any(across) else 0.0


def factor_irreps(B, irreps):
    """The pair irrep of each Coulomb factor of B (N_aux, N, N) over orbitals with the irreps `irreps`: the one pair
    irrep on whose pairs the factor is nonzero (0 for a factor that is zero everywhere), or None where some factor is
    nonzero on the pairs of two."""
    B = np.asarray(B)
    pair = pair_irreps(irreps).ravel()
    nonzero = B.reshape(len(B), -1) != 0
    hi = np.where(nonzero, pair, -1).max(axis=1)
    lo = np.where(nonzero, pair, np.iinfo(np.int64).max).min(axis=1)
    if np.any((hi >= 0) & (hi != lo)):
        return None
    return np.maximum(hi, 0)


@dataclass(frozen=True)
class Reference:
    """The mean field a System was built from: density, the (N, N) occupied projector over the system's orbitals
    (one spin block for spin = 2, both spin blocks for spin = 1), and levels, its N levels where they are the HF
    start's (a closed-shell RHF), else None."""
    density: np.ndarray
    levels: np.ndarray = None


class System:
    """h: (N, N) one-body Hamiltonian, B: (N_aux, N, N) Coulomb factors, nelec: electrons, name, spin: 1 for
    spin orbitals, 2 for a closed shell in spatial orbitals (an even nelec, nelec / 2 orbitals occupied),
    reference: the Reference of the mean field the system was built from, or None, and irreps: None, or the orbitals'
    irreps (N non-negative integers that multiply by XOR, the module's docstring). With irreps, h and the reference
    density must couple only orbitals of one irrep (up to HEDIN_IRREP_TOL of their largest elements) and each factor
    must sit on the pairs of one pair irrep, with exact zeros elsewhere, or the system is refused."""

    def __init__(self, h, B, nelec, name='', spin=1, reference=None, irreps=None):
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
        if irreps is not None:
            irreps = np.asarray(irreps)
            if (irreps.shape != (h.shape[0],) or not np.issubdtype(irreps.dtype, np.integer)
                    or np.any(irreps < 0)):
                raise ValueError(f'irreps must be {h.shape[0]} non-negative integers (the orbitals\' irreps), got '
                                 f'{irreps!r}')
            irreps = irreps.astype(np.int64)
            across = pair_irreps(irreps) != 0
            for what, M in (('h', h), ('the reference density', None if reference is None else reference.density)):
                off = 0.0 if M is None else irrep_offset(M, across)
                if off > HEDIN_IRREP_TOL:
                    raise ValueError(f'{what} couples orbitals of different irreps ({off:.1e} of its largest element, '
                                     f'above HEDIN_IRREP_TOL = {HEDIN_IRREP_TOL:g})')
            if factor_irreps(B, irreps) is None:
                raise ValueError('a Coulomb factor is nonzero on the pairs of two pair irreps: a system with irreps '
                                 'needs each factor on the pairs of one, with exact zeros elsewhere '
                                 '(pure_coulomb_factors)')
        self.h, self.B, self.nelec, self.name, self.spin = h, B, int(nelec), name, int(spin)
        self.reference, self.irreps = reference, irreps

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
        return System(self.h, np.sqrt(lam) * self.B, self.nelec, f'{self.name}, v x {lam}', self.spin, reference,
                      self.irreps)

    def eri(self):
        """(pq|rs) over the system's orbitals, rebuilt from the factors (for small systems and tests)."""
        return np.einsum('Ppq,Prs->pqrs', self.B, self.B)


def spin_orbital(h_spatial, factors_spatial, nelec, name='', reference=None, irreps=None):
    """A System from spatial h (n x n) and spatial factors (N_aux, n, n): both spin blocks. reference, if
    given, is already in spin orbitals. irreps, if given, are the n spatial orbitals' (integers from 0 to
    SPIN_IRREP_BIT - 1), and the spin orbitals with spin down take SPIN_IRREP_BIT on top of them."""
    n = h_spatial.shape[0]
    h = np.zeros((2 * n, 2 * n))
    h[:n, :n] = h[n:, n:] = h_spatial
    B = np.zeros((factors_spatial.shape[0], 2 * n, 2 * n))
    B[:, :n, :n] = B[:, n:, n:] = factors_spatial
    labels = None
    if irreps is not None:
        irreps = np.asarray(irreps)
        if (irreps.shape != (n,) or not np.issubdtype(irreps.dtype, np.integer) or np.any(irreps < 0)
                or np.any(irreps >= SPIN_IRREP_BIT)):
            raise ValueError(f'irreps must be {n} integers from 0 to {SPIN_IRREP_BIT - 1} (the spatial orbitals\' '
                             f'irreps), got {irreps!r}')
        labels = np.concatenate([irreps, irreps | SPIN_IRREP_BIT])
    return System(h, B, nelec, name, reference=reference, irreps=labels)


def spatial(h_spatial, factors_spatial, nelec, name='', reference=None, irreps=None):
    """A closed shell in spatial orbitals (spin = 2): the spin-adapted form of spin_orbital(...)."""
    return System(h_spatial, factors_spatial, nelec, name, spin=2, reference=reference, irreps=irreps)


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


def pure_coulomb_factors(eri_spatial, irreps):
    """Exact factors of (ij|kl) as coulomb_factors takes them, one pair irrep at a time: the (ij),(kl) matrix's block
    on the pairs of each pair irrep (irreps[i] XOR irreps[j]) diagonalized on its own, with the eigenvalues above
    HEDIN_FACTOR_TOL times the largest of all blocks kept (in ascending order, as coulomb_factors orders them), so
    that each factor sits on the pairs of one pair irrep with exact zeros elsewhere. Returns the factors and the
    largest element of the matrix between two pair irreps relative to its largest element, which they leave out
    (zero for integrals that keep the point group, rounding for pyscf's: 7.3e-12 on N2/6-31+G*, 3.1e-9 on
    SiH4/aug-cc-pVTZ)."""
    n = eri_spatial.shape[0]
    V = eri_spatial.reshape(n * n, n * n)
    V = 0.5 * (V + V.T)
    pair = pair_irreps(irreps).ravel()
    top = float(np.abs(V).max()) if V.size else 0.0
    dropped, blocks = 0.0, []
    for g in np.unique(pair):
        idx, rest = np.flatnonzero(pair == g), np.flatnonzero(pair != g)
        if rest.size and top > 0:
            dropped = max(dropped, float(np.abs(V[np.ix_(idx, rest)]).max()) / top)
        w, U = np.linalg.eigh(V[np.ix_(idx, idx)])
        blocks.append((idx, w, U))
    w_max = max(float(w.max()) for _, w, _ in blocks) if blocks else 0.0
    if w_max <= 0:
        return np.zeros((0, n, n)), dropped
    kept = [(idx, w[w > HEDIN_FACTOR_TOL * w_max], U[:, w > HEDIN_FACTOR_TOL * w_max]) for idx, w, U in blocks]
    w_kept = np.concatenate([w for _, w, _ in kept])
    B = np.zeros((len(w_kept), n * n))
    row = 0
    for idx, w, U in kept:
        B[row:row + len(w), idx] = (U * np.sqrt(w)).T
        row += len(w)
    return B[np.argsort(w_kept, kind='stable')].reshape(-1, n, n), dropped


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


def _orbital_irreps(mf, C):
    """The irreps of a pyscf mean field's orbitals C in an Abelian point group (XOR_GROUPS, an atom's or a linear
    molecule's ids taken modulo 10), None where pyscf ran without symmetry, with the flag 'hedin_irreps_broken' where
    the orbitals cannot be labelled."""
    mol = mf.mol
    if not getattr(mol, 'symmetry', False):
        return None
    group = getattr(mol, 'groupname', None)
    if group not in XOR_GROUPS + DESCENT_GROUPS:
        flag('hedin_irreps_broken', f'pyscf labels the orbitals in {group!r}, whose irrep ids do not multiply by XOR: '
             f'the system is built without irreps', HedinIrrepsWarning)
        return None
    orbsym = getattr(mf.mo_coeff, 'orbsym', None)
    if orbsym is None or np.shape(orbsym) != (C.shape[1],):
        from pyscf import symm
        try:
            orbsym = symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, C)
        except ValueError as exc:
            flag('hedin_irreps_broken', f'pyscf cannot label the orbitals by irrep ({exc}): the system is built '
                 f'without irreps', HedinIrrepsWarning)
            return None
    s = np.asarray(orbsym, dtype=np.int64)
    return s % 10 if group in DESCENT_GROUPS else s


def from_pyscf(mf, name='', spin_adapted=False, ncore=0, irreps=True):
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
    occupations. Refused too, where pyscf ran with symmetry (Mole.symmetry): orbitals that are not orthonormal in the
    atomic orbitals' overlap S, max |C^T S C - 1| above HEDIN_ORTHONORMAL_TOL. pyscf builds its symmetry-adapted
    orbitals without moving the nuclei, so it returns such orbitals wherever the geometry holds its point group only to
    within pyscf's tolerance of 1e-5 Bohr, as for GW100's uracil and sodium hexamer: symmetrize the coordinates first
    (pyscf.geomopt.addons.symmetrize(mol, mol.atom_coords()) gives them in Bohr, in pyscf's symmetry frame), or run
    the SCF without symmetry. Without symmetry pyscf's orbitals are orthonormal to rounding, and from_pyscf does not
    check them, as before 2026-12-18.

    irreps=True (the default) gives the system its orbitals' irreps (System.irreps, cost lever 4) where pyscf ran with
    symmetry (Mole.symmetry): pyscf's irrep ids in the Abelian group it labels them in, an atom's (SO3) and a linear
    molecule's (Dooh, Coov) taken modulo 10, which gives their D2h or C2v irreps. The factors are then built one pair
    irrep at a time (pure_coulomb_factors). Where the integrals or the one-body part couple orbitals of different
    irreps above HEDIN_IRREP_TOL of their largest elements, or pyscf cannot label an orbital, the system is built
    without irreps, with the flag 'hedin_irreps_broken' (HedinIrrepsWarning). A mean field without symmetry gives the
    system of before 2026-12-18, bitwise. With symmetry, active orbitals that all share one irrep, or irreps=False,
    give a system without irreps, after the check of the orbitals above."""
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
    if getattr(mol, 'symmetry', False):
        S = mf.get_ovlp() if hasattr(mf, 'get_ovlp') else mol.intor_symmetric('int1e_ovlp')
        off = float(np.abs(C.T @ np.asarray(S) @ C - np.eye(C.shape[1])).max())
        if off > HEDIN_ORTHONORMAL_TOL:
            raise ValueError(f'the mean field\'s orbitals are not orthonormal (max |C^T S C - 1| = {off:.1e}, above '
                             f'HEDIN_ORTHONORMAL_TOL = {HEDIN_ORTHONORMAL_TOL:g}), and from_pyscf takes them as an '
                             f'orthonormal basis. pyscf ran with symmetry, and it builds its symmetry-adapted orbitals '
                             f'without moving the nuclei, so a geometry that holds its point group only to within '
                             f'pyscf\'s tolerance gives such orbitals: symmetrize the coordinates first '
                             f'(pyscf.geomopt.addons.symmetrize(mol, mol.atom_coords()), in Bohr), or run the SCF '
                             f'without symmetry')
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
    labels = _orbital_irreps(mf, C) if irreps else None
    labels = None if labels is None else labels[ncore:]
    if labels is not None and np.all(labels == labels[0]):
        labels = None
    if labels is None:
        factors = coulomb_factors(eri)
    else:
        factors, dropped = pure_coulomb_factors(eri, labels)
        h_off = irrep_offset(h, pair_irreps(labels) != 0)
        if max(dropped, h_off) > HEDIN_IRREP_TOL:
            flag('hedin_irreps_broken', f'the orbitals of {name!r} are labelled by irrep, but the two-electron '
                 f'integrals couple pairs of different irreps at {dropped:.1e} and the one-body part couples orbitals '
                 f'of different irreps at {h_off:.1e} of their largest elements, above HEDIN_IRREP_TOL = '
                 f'{HEDIN_IRREP_TOL:g}: the system is built without irreps', HedinIrrepsWarning)
            labels, factors = None, coulomb_factors(eri)
    make = spatial if spin_adapted else spin_orbital
    if occ is None:
        return make(h, factors, nelec, name, irreps=labels)
    occ = np.asarray(occ, dtype=float)
    if spin_adapted and not np.all((occ == 0) | (occ == 2)):
        raise ValueError(f'spin_adapted=True needs a closed shell (every mo_occ 0 or 2), got {sorted(set(occ.tolist()))}')
    up, down = np.diag((occ > 0).astype(float)), np.diag((occ > 1).astype(float))
    closed_hf = (bool(np.all((occ == 0) | (occ == 2))) and getattr(mf, 'xc', None) is None
                 and e is not None and np.shape(e) == (n,))
    e = np.asarray(e, dtype=float) if closed_hf else None
    if spin_adapted:
        return spatial(h, factors, nelec, name, Reference(up, e), irreps=labels)
    density = np.zeros((2 * n, 2 * n))
    density[:n, :n], density[n:, n:] = up, down
    levels = np.sort(np.concatenate([e, e])) if closed_hf else None
    return spin_orbital(h, factors, nelec, name, Reference(density, levels), irreps=labels)
