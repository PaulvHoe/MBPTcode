"""The real axis of a closed form: quasiparticle roots and weights, the line's poles and spectral function, and the
negative weight of a self-energy, all from the pole sums themselves (no continuation).

For a start orbital p, the diagonal quasiparticle equation of a cycle is the backend's
(`matsubara.quasiparticles`),

    w = a_p + sum_k r_k / (w - z_k),   a_p = e_p + Delta Sigma_pp^static,

with z_k the poles of Delta Sigma and r_k their pp residues. For a stable start at T = 0 (or at finite beta) the
poles are real, and so are the residues (real orbitals), of either sign: the vertex of Sigma^(1) from (HF) gives
some negative ones. `qp_root` solves the equation exactly by the closed forms' one root search
(`sg_il_cycle2.paired_root`), after dropping the residues of rounding size (`diagonal`), and keeps the root nearest
the level among those of weight Z = 1/(1 - dSigma_pp/dw) between QP_WINDOW_Z_MIN and CLOSED_FORMS_Z_MAX (since
2026-12-23, as the backend does), or with z_max = 1 the root of largest Z in (0, 1], the rule of both until then. A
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

from src.Base.numerics.constants import (CLOSED_FORMS_POLE_MERGE, CLOSED_FORMS_REAL_TOL, CLOSED_FORMS_RESIDUE_MAX,
                                         CLOSED_FORMS_RESIDUE_TOL, CLOSED_FORMS_Z_MAX, HEDIN_QP_ETA, HEDIN_QP_WINDOW)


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
    CLOSED_FORMS_RESIDUE_TOL of the largest, which counts as CLOSED_FORMS_RESIDUE_MAX at most, dropped
    (symmetry-forbidden poles, whose rounding residues would give roots the solver cannot weigh)."""
    s0, z, r = sigma.element(p)
    z, r = _merged(z, r)
    size = np.abs(r)
    keep = size > CLOSED_FORMS_RESIDUE_TOL * min(size.max(initial=0.0), CLOSED_FORMS_RESIDUE_MAX)
    return complex(s0), z[keep], r[keep]


def _piece_groups(s, piece):
    """For poles s in consecutive pieces numbered 0, 1, ... by the ascending array piece: the index of the first pole of
    each pole's piece, and whether its piece has a step of CLOSED_FORMS_POLE_MERGE or more from one pole to the next.
    Where no two poles of different pieces lie within that distance, a piece without such a step is one group of
    pole_groups: each pole reaches the one before it, and with it the group of the piece's first pole."""
    head = np.diff(piece, prepend=-1) != 0
    wide = ~head
    wide[1:] &= ~(np.abs(np.diff(s)) < CLOSED_FORMS_POLE_MERGE)
    return np.flatnonzero(head)[piece], np.isin(piece, piece[wide])


def pole_groups(poles):
    """The group of each pole (an index array) and the number of groups, for poles closer than
    CLOSED_FORMS_POLE_MERGE (Ha) to share one. In the order of the real and then the imaginary part, a pole joins the
    earliest group that has a pole within that distance of it, and otherwise starts a group, so the groups are
    numbered in that order. So the poles of two coincident complex conjugate pairs, which alternate between the half
    planes in that order, give one group in each half plane.

    The poles are not compared pair by pair, since the degenerate levels of an atom put thousands of poles at one energy
    to rounding (up to about 7000 in Ne's list of 6e7 poles in aug-cc-pVTZ, more than 1e10 pairs in all). In that order
    the poles fall into runs, whose real parts follow each other within the distance, and a run into cells, whose
    imaginary parts do so when sorted. Two poles of different runs or cells are never within the distance. A run or a
    cell without a step of the distance or more from one pole to the next is one group (_piece_groups), which leaves the
    cells for runs of complex poles alone, and only a cell with such a step is searched pole by pole."""
    poles = np.asarray(poles)
    order = np.lexsort((poles.imag, poles.real))
    s = poles[order]
    run = np.cumsum(~(np.diff(s.real, prepend=-np.inf) < CLOSED_FORMS_POLE_MERGE)) - 1
    first, open_run = _piece_groups(s, run)     # the sorted index of the first pole of each pole's group
    at = np.flatnonzero(open_run)
    if len(at):
        by_imag = at[np.lexsort((s.imag[at], run[at]))]
        cut = (np.diff(run[by_imag], prepend=-1) != 0) | ~(np.diff(s.imag[by_imag], prepend=-np.inf)
                                                           < CLOSED_FORMS_POLE_MERGE)
        cell = np.empty(len(s), dtype=int)
        cell[by_imag] = np.cumsum(cut) - 1
        at = at[np.argsort(cell[at], kind='stable')]                    # cell by cell, each in the order of s
        cell = cell[at]
        first_in_cell, open_cell = _piece_groups(s[at], cell)
        first[at] = at[first_in_cell]
        for c in np.unique(cell[open_cell]):
            members = at[slice(*np.searchsorted(cell, (c, c + 1)))]
            for k in range(1, len(members)):
                near = np.abs(s[members[:k]] - s[members[k]]) < CLOSED_FORMS_POLE_MERGE
                first[members[k]] = first[members[:k]][near].min() if near.any() else members[k]
    label = np.cumsum(first == np.arange(len(s))) - 1
    group = np.empty(len(s), dtype=int)
    group[order] = label[first]
    return group, int(label.max(initial=-1)) + 1


def _merged(z, r):
    """Poles closer than CLOSED_FORMS_POLE_MERGE (pole_groups) replaced by their mean with their residues summed, in
    the order of the real and then the imaginary part."""
    if len(z) == 0:
        return z, r
    group, n = pole_groups(z)
    count = np.bincount(group, minlength=n)
    zm = np.zeros(n, dtype=np.result_type(z, float))
    np.add.at(zm, group, z)
    rm = np.zeros((n,) + r.shape[1:], dtype=np.result_type(r, float))
    np.add.at(rm, group, r)
    return zm / count, rm


def is_real(poles, residues):
    """Whether every pole (Ha) and residue (Ha^2) has an imaginary part of at most CLOSED_FORMS_REAL_TOL."""
    return bool(np.all(np.abs(poles.imag) <= CLOSED_FORMS_REAL_TOL)
                and np.all(np.abs(residues.imag) <= CLOSED_FORMS_REAL_TOL))


def qp_root(start, sigma, p, z_max=CLOSED_FORMS_Z_MAX, out=None):
    """The Root of start orbital p for the line e + sigma (sigma = Delta Sigma, a PoleSum) by `paired_root`: of the
    roots with Z in [QP_WINDOW_Z_MIN, z_max] the one nearest the level, or with z_max = 1 the one of largest Z in
    (0, 1]. out (a dict) receives its notes, 'quasiparticle' False where no root has such a Z."""
    from src.SingleReference.HedinCycles.closed_forms.sg_il_cycle2 import PairedPoleSum, paired_root
    s0, z, r = diagonal(sigma, p)
    level = float(start.e[p] + s0.real)
    if not is_real(z, r):
        bad = z[(np.abs(z.imag) > CLOSED_FORMS_REAL_TOL) | (np.abs(r.imag) > CLOSED_FORMS_REAL_TOL)]
        return Root(p, float('nan'), float('nan'), level, bad)
    line = PairedPoleSum(np.array([[s0.real]]), z.real, r.real[:, None, None], (np.zeros(0),) * 3)
    return paired_root(p, float(start.e[p]), line, out=out, z_max=z_max)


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
