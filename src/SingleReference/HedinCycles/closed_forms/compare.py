"""Closed forms on the Matsubara backend's grids: the differences, their rate in a grid size and the Richardson
limit, and the exact roots beside the backend's continued ones.

The backend's points are z = i nu_n + mu for the fermions (n = 0, 1, ... the grid's index from its middle) and
i Omega_m for the bosons. A closed form agrees with the backend to rounding where the backend has no grid error,
and elsewhere the difference falls with the grid at a known rate: m_boson^-3 for Sigma^(1) and G^(1), the boson
grid's cut. With the errors e_1, e_2, e_3 at grids doubling in size, the rate is log2(e_i / e_(i+1)), and one
Richardson step (2^k S(2M) - S(M)) / (2^k - 1) on the backend's values removes the leading term m^-k.
"""
import numpy as np

from src.SingleReference.HedinCycles.closed_forms.realaxis import negative_residues, negative_weight, qp_root


def relative(a, b):
    """max |a - b| / max |b|."""
    a, b = np.asarray(a), np.asarray(b)
    return float(np.abs(a - b).max() / np.abs(b).max())


def fermion_points(alg, n):
    """z = i nu_n + mu at the fermion indices n of the backend alg."""
    return 1j * alg.grids.nu(np.asarray(n)) + alg.ctx.mu


def backend_delta_sigma(hist, alg, cycle, n):
    """The backend's Sigma^(cycle) - Sigma^(0) of the run hist at the fermion indices n, (len(n), N, N)."""
    return (hist.sigmas[cycle] - hist.sigmas[0]).at_grid()[np.asarray(n) + alg.grids.n_fermion]


def rates(errors):
    """log2 of the ratios of errors at grids doubling in size."""
    return [float(np.log2(errors[i] / errors[i + 1])) for i in range(len(errors) - 1)]


def richardson(coarse, fine, order):
    """One Richardson step on values at grids M and 2M with an error falling as M^-order."""
    k = 2.0 ** order
    return (k * np.asarray(fine) - np.asarray(coarse)) / (k - 1)


def qp_row(start, sigma, p, backend_qp=None):
    """The exact quasiparticle of orbital p beside the backend's (a `matsubara.quasiparticles.Quasiparticle`, or
    None): a dict with the root and Z, the negative-weight integral on the exact self-energy, the negative residues
    near the root, and the backend's root, weight and flags. Both keep the root nearest the level among those of weight
    Z between QP_WINDOW_Z_MIN and CLOSED_FORMS_Z_MAX (the backend since 2026-12-23)."""
    root = qp_root(start, sigma, p)
    row = dict(orbital=p, energy=root.energy, weight=root.weight, level=root.level,
               complex_poles=[[float(z.real), float(z.imag)] for z in root.complex_poles])
    if np.isfinite(root.energy):
        count, most, share = negative_residues(sigma, p, root.energy)
        row.update(negative_weight=negative_weight(sigma, p, root.energy), negative_count=count,
                   most_negative=most, negative_share=share)
    if backend_qp is not None:
        row.update(backend_energy=backend_qp.energy, backend_weight=backend_qp.weight,
                   backend_flags=sorted({f['flag'] for f in backend_qp.flags}))
    return row
