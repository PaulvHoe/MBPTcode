"""The real axis of a closed form: quasiparticle roots and weights, the line's poles and spectral function, and the
negative weight of a self-energy, all from the pole sums themselves (no continuation).

For a start orbital p, the diagonal quasiparticle equation of a cycle is the backend's
(`matsubara.quasiparticles`),

    w = a_p + sum_k r_k / (w - z_k),   a_p = e_p + Delta Sigma_pp^static,

with z_k the poles of Delta Sigma and r_k their pp residues. For a stable start at T = 0 (or at finite beta) the
poles are real, and so are the residues (real orbitals), of either sign: the vertex of Sigma^(1) from (HF) gives
some negative ones. `qp_root` solves the equation exactly with `Solvers.qp_equation.solve_qp_equation_poles`
(every root bracketed between neighbouring poles, the one of largest weight Z = 1/(1 - dSigma_pp/dw) kept), after
dropping the residues of rounding size (`diagonal`). A
start whose Casida problem is unstable (a complex TDHF pair, MgO/6-31G) gives complex poles: the root is then
not defined and `qp_root` returns NaN with the complex poles listed.

The negative weight. The backend's flag 'hedin_qp_negative_weight' takes, within HEDIN_QP_WINDOW of the root,
the integral of the positive part of Im Delta Sigma_pp(w + i HEDIN_QP_ETA) relative to that of |Im|, on its
Pade continuation. `negative_weight` takes the same integral on the exact pole sum, and `negative_residues` the
limit it tends to as eta -> 0: the negative residues of the real poles within the window and their share of all real
poles' residues there (a complex conjugate pair adds no imaginary part in that limit, `complex_poles_near`).
"""
from dataclasses import dataclass, field

import numpy as np

from src.Base.numerics.constants import (CLOSED_FORMS_POLE_MERGE, CLOSED_FORMS_REAL_TOL, CLOSED_FORMS_RESIDUE_TOL,
                                         HEDIN_QP_ETA, HEDIN_QP_WINDOW)
from src.Solvers.qp_equation import solve_qp_equation_poles


@dataclass
class Root:
    """The quasiparticle of start orbital p from an exact diagonal self-energy: energy (Ha) and weight Z, NaN
    both where the diagonal element is not real, with complex_poles then holding the poles that are complex or carry a
    complex residue."""
    orbital: int
    energy: float
    weight: float
    level: float
    complex_poles: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=complex))


def diagonal(sigma, p):
    """(static, poles, residues) of the pp element of a PoleSum: poles closer than CLOSED_FORMS_POLE_MERGE merged
    with their residues summed (degenerate excitations, whose eigenvectors the non-Hermitian eigensolver returns
    complex, so that each residue is complex and only their sum real), and then the residues below
    CLOSED_FORMS_RESIDUE_TOL of the largest dropped (symmetry-forbidden poles, whose rounding residues would give
    roots the solver cannot weigh)."""
    s0, z, r = sigma.element(p)
    z, r = _merged(z, r)
    size = np.abs(r)
    keep = size > CLOSED_FORMS_RESIDUE_TOL * size.max(initial=0.0)
    return complex(s0), z[keep], r[keep]


def _merged(z, r):
    """Poles closer than CLOSED_FORMS_POLE_MERGE (a run, each within it of the previous, sorted by real and then
    imaginary part) replaced by their mean with their residues summed."""
    if len(z) == 0:
        return z, r
    order = np.lexsort((z.imag, z.real))
    z, r = z[order], r[order]
    cut = np.flatnonzero(np.abs(np.diff(z)) > CLOSED_FORMS_POLE_MERGE) + 1
    starts = np.concatenate([[0], cut])
    counts = np.diff(np.concatenate([starts, [len(z)]]))
    return np.add.reduceat(z, starts) / counts, np.add.reduceat(r, starts)


def is_real(poles, residues):
    """Whether every pole (Ha) and residue (Ha^2) has an imaginary part of at most CLOSED_FORMS_REAL_TOL."""
    return bool(np.all(np.abs(poles.imag) <= CLOSED_FORMS_REAL_TOL)
                and np.all(np.abs(residues.imag) <= CLOSED_FORMS_REAL_TOL))


def qp_root(start, sigma, p):
    """The Root of start orbital p for the line e + sigma (sigma = Delta Sigma, a PoleSum)."""
    s0, z, r = diagonal(sigma, p)
    level = float(start.e[p] + s0.real)
    if not is_real(z, r):
        bad = z[(np.abs(z.imag) > CLOSED_FORMS_REAL_TOL) | (np.abs(r.imag) > CLOSED_FORMS_REAL_TOL)]
        return Root(p, float('nan'), float('nan'), level, bad)
    w, Z = solve_qp_equation_poles(r.real, z.real, level)
    return Root(p, float(w), float(Z), level)


def sigma_pp(sigma, p, w):
    """Delta Sigma_pp at the points w (complex), from the element's pole sum."""
    s0, z, r = diagonal(sigma, p)
    w = np.asarray(w, dtype=complex)
    return s0 + (r / (w[..., None] - z)).sum(axis=-1)


def negative_weight(sigma, p, root, eta=HEDIN_QP_ETA, window=HEDIN_QP_WINDOW, points=4001):
    """The backend's flag integral on the exact Delta Sigma_pp: the integral of max(Im, 0) on w + i eta, w within
    window of root, relative to that of |Im| (`matsubara.quasiparticles._negative_weight`)."""
    w = root + np.linspace(-window, window, points)
    im = sigma_pp(sigma, p, w + 1j * eta).imag
    total = np.abs(im).sum()
    return 0.0 if total == 0 else float(np.clip(im, 0.0, None).sum() / total)


def negative_residues(sigma, p, root, window=HEDIN_QP_WINDOW):
    """(count, most negative residue, share): the negative pp residues of the real poles within window of root, the
    most negative of them, and their summed size relative to that of all real poles' residues there (the eta -> 0
    limit of negative_weight, as long as the poles are further apart than eta). A pole is real when its imaginary part
    is at most CLOSED_FORMS_REAL_TOL. A complex conjugate pair of poles adds a real function on the real axis and no
    imaginary part as eta -> 0, so it is no spectral weight of either sign and is left out (`complex_poles_near`
    counts them)."""
    _, z, r = diagonal(sigma, p)
    near = (np.abs(z.real - root) < window) & (np.abs(z.imag) <= CLOSED_FORMS_REAL_TOL)
    rr = r.real[near]
    neg = rr[rr < 0]
    total = np.abs(rr).sum()
    return len(neg), float(neg.min()) if len(neg) else 0.0, float(-neg.sum() / total) if total else 0.0


def complex_poles_near(sigma, p, root, window=HEDIN_QP_WINDOW):
    """The number of complex pp poles (imaginary part above CLOSED_FORMS_REAL_TOL) whose real parts lie within window
    of root, the poles `negative_residues` leaves out."""
    _, z, _ = diagonal(sigma, p)
    return int(np.sum((np.abs(z.real - root) < window) & (np.abs(z.imag) > CLOSED_FORMS_REAL_TOL)))


def line_pole(G, p, near, window=HEDIN_QP_WINDOW):
    """(pole, pp residue) of the line G (a PoleSum) with the largest |pp residue| within window of near: the full
    line's counterpart of the diagonal root. Poles closer than CLOSED_FORMS_POLE_MERGE are one pole first, with their
    pp residues summed: a degenerate level gives G as many poles as its degeneracy, and the eigensolver returns an
    arbitrary basis of their eigenspace, so that only the cluster's summed residue is the line's."""
    z, r = _merged(G.poles, G.residues[:, p, p])
    inside = np.flatnonzero(np.abs(z.real - near) < window)
    if len(inside) == 0:
        return complex('nan'), complex('nan')
    k = inside[np.abs(r[inside]).argmax()]
    return complex(z[k]), complex(r[k])


def spectral(G, p, w, eta=HEDIN_QP_ETA):
    """A_pp(w) = -Im G_pp(w + i eta) / pi on the real points w."""
    w = np.asarray(w, dtype=float)
    z, r = G.poles, G.residues[:, p, p]
    g = (r[None, :] / (w[:, None] + 1j * eta - z[None, :])).sum(axis=1)
    return -g.imag / np.pi
