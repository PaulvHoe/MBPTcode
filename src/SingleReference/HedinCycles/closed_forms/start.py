"""The start of the closed forms: the start line's levels and the Coulomb factors in its orbitals, as the Matsubara
backend has them.

The closed forms must sit on the backend's own start to agree with it to rounding: the same start SCF
(`matsubara.starts.start_line`), the same factors rotated to its orbitals, the cut factors B for every response
(kernels, polarizabilities, screening) and the full factors B_hf for the values of the Hartree and exchange
self-energies (`matsubara.backend.Context`). Start.from_backend takes them from a backend, Start.from_system makes
them the way the backend does, without its grids.
"""
import numpy as np
from scipy.special import expit

from src.Base.numerics.numerics import Numerics
from src.SingleReference.HedinCycles.matsubara.backend import leading_factors
from src.SingleReference.HedinCycles.matsubara.starts import start_line
from src.SingleReference.HedinCycles.matsubara.systems import factor_irreps


class Start:
    """The start line in its own orbitals: levels e (sorted), chemical potential mu, nocc doubly or singly occupied
    orbitals, spin the factor of a closed loop (2 for a closed shell in spatial orbitals, 1 in spin orbitals), the
    factors B (N_aux, N, N) of the responses and B_hf of the Hartree and exchange values, all real, with symmetric
    integrals (the factors themselves symmetric only to rounding, `_real`).

    irreps (N,), None without a point group, are the irreps of the orbitals in an Abelian point group, as
    `matsubara.systems.System` labels them (integers that multiply by XOR). Each factor in B then lies in the pairs
    (p, q) of one pair irrep irreps[p] ^ irreps[q], or a ValueError is raised, and factor_irreps (N_aux,) holds it."""

    def __init__(self, kind, e, mu, nocc, B, B_hf, spin, name='', irreps=None):
        if kind not in ('H', 'HF'):
            raise ValueError(f"unknown start {kind!r}: choose 'H' or 'HF'")
        self.kind, self.name = kind, name
        self.e = np.asarray(e, dtype=float)
        if np.any(np.diff(self.e) < 0):
            raise ValueError('the start levels must be sorted')
        self.mu, self.nocc, self.spin = float(mu), int(nocc), spin
        self.B = _real(B, 'B')
        self.B_hf = _real(B_hf, 'B_hf')
        self.N, self.naux = self.B.shape[1], self.B.shape[0]
        self.x = self.e - self.mu
        self.irreps = self.factor_irreps = None
        if irreps is not None:
            self.irreps = np.asarray(irreps, dtype=int)
            if self.irreps.shape != (self.N,) or self.irreps.min(initial=0) < 0:
                raise ValueError(f'irreps holds one label >= 0 for each of the {self.N} orbitals')
            self.factor_irreps = factor_irreps(self.B, self.irreps)
            if self.factor_irreps is None:
                raise ValueError('a Coulomb factor in B lies in the pairs of two pair irreps: with irreps the factors '
                                 'come cut within one pair irrep each (matsubara.backend.leading_factors)')

    @classmethod
    def from_backend(cls, alg):
        ctx = alg.ctx
        return cls(alg.start_name, alg.e, ctx.mu, alg.start.nocc, ctx.B, ctx.B_hf, ctx.spin, alg.system.name,
                   getattr(alg.start, 'irreps', None))

    @classmethod
    def from_system(cls, system, kind, numerics=None):
        hedin = (Numerics() if numerics is None else numerics).hedin
        line = start_line(system, kind, hedin)
        C = line.C
        B = C.T @ system.B @ C
        labels = None if line.irreps is None else factor_irreps(B, line.irreps)
        return cls(kind, line.e, line.mu, line.nocc, leading_factors(B, hedin.factor_cut, labels), B, system.spin,
                   system.name, line.irreps)

    @property
    def gap(self):
        return self.e[self.nocc] - self.e[self.nocc - 1]

    def occupations(self, beta=None):
        """f_p: the Fermi function at beta, or 1 and 0 at T = 0 (beta None)."""
        if beta is None:
            return (np.arange(self.N) < self.nocc).astype(float)
        return expit(-beta * self.x)

    def eri(self, hf=False):
        """(pq|rs) = sum_Q B^Q_pq B^Q_rs of the response factors (hf=False) or the full ones."""
        B = self.B_hf if hf else self.B
        return np.einsum('Qpq,Qrs->pqrs', B, B)


def _real(B, name):
    """B as a real array, refused when it has an imaginary part or makes integrals that are not symmetric,
    (pq|rs) != (qp|rs). The factors themselves need not be symmetric to rounding: those of
    `systems.coulomb_factors` differ from their transposes by up to 1e-9 (LiF/6-31G, in the factors of small
    eigenvalue), while their integrals are symmetric to 2e-15. The asymmetric part of the integrals,
    sum_P A^P_pq B^P_rs with A^P = (B^P - B^P^T) / 2, has the Frobenius norm sqrt(tr(G_A G_B)) with G_A and G_B the
    Gram matrices of A and B over the pair (p, q), which is compared with the integrals' own, sqrt(tr(G_B G_B))."""
    B = np.asarray(B)
    if np.iscomplexobj(B):
        if np.abs(B.imag).max(initial=0.0) > 1e-12 * max(np.abs(B).max(initial=0.0), 1.0):
            raise ValueError(f'the closed forms take real Coulomb factors, and {name} has an imaginary part')
        B = B.real
    B = np.array(B, dtype=float)
    flat = B.reshape(B.shape[0], -1)
    anti = ((B - B.transpose(0, 2, 1)) / 2).reshape(B.shape[0], -1)
    gram = flat @ flat.T
    asym = np.sqrt(abs(np.trace((anti @ anti.T) @ gram)))
    size = np.sqrt(abs(np.trace(gram @ gram)))
    if asym > 1e-10 * max(size, 1e-300):
        raise ValueError(f'the closed forms take factors of symmetric integrals, (pq|rs) = (qp|rs), and those of {name} '
                         f'have an asymmetric part of {asym / size:.1e} relative')
    return B
