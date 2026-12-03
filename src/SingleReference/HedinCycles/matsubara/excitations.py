"""Neutral excitation energies of a cycle of the Hedin schemes: the poles of its density response.

Symbols. chi^(n)(i Omega_m) is the density response of cycle n in the whitened Coulomb factors P, the response that
screens Sigma^(n) (MatsubaraBackend.density_response, the singlet channel for a closed shell), with
Omega_m = 2 m pi / beta a bosonic Matsubara frequency at the inverse temperature beta and z a complex frequency. A
response whose excitation energies omega_s are real and whose strengths are positive is

    chi(z) = sum_s c_s [1 / (z - omega_s) - 1 / (z + omega_s)],

c_s a positive semidefinite matrix over the factors (c_s,PQ = rho_sP rho_sQ*, rho_sP the transition density of
excitation s in factor P), so its excitations are the poles of every chi_PP that sees them. The strength of a pole p
is the sum over P of the residues of chi_PP at p (sum_P |rho_sP|^2 for such a response).

The diagonal elements chi_PP are continued together by one set-valued AAA fit (`AAAFit`), whose shared denominator
gives them one set of poles, through the points z = i Omega_m of the transfers -M <= m <= M (both signs: from cycle
2 on the response is not reciprocal, chi(-i Omega) != chi(i Omega)), with

- M = min(m_boson, HEDIN_EXC_TRANSFERS) at cycle 1, whose static kernel leaves the response exact at every transfer,
- M = m_vertex from cycle 2 on: beyond the vertex box the response keeps its vertex's static part alone, a kink
  that no rational function of low degree fits.

An excitation is a pole p with Re p > 0 and |Im p| < Re p whose strength has a modulus of at least
HEDIN_EXC_WEIGHT_MIN of the largest among the fit's poles (spurious pole-zero pairs and the thermal poles of a finite
beta carry less, and a pole at a support point, where the fit's weight has vanished, has no finite strength and is
left out). A pole with |Im p| >= |Re p| and 0 < Im p <= Omega_M that holds as much strength is an imaginary mode,
kept by its Im p: inside the fitted range, where the sign test below sees it too (beyond it the fit's poles near
the imaginary axis are its own, as one at 3.2 Ha on cycle 2 of H2/6-31G, with Omega_M = 1.0 Ha).

Named flags, each with a HedinExcitationWarning:

- 'hedin_exc_sign': at some fitted transfer the Hermitian part of [chi(i Omega_m) + chi(-i Omega_m)] / 2 has
  an eigenvalue above HEDIN_EXC_SIGN_TOL times its largest modulus. A response with real excitation energies and
  positive strengths is negative semidefinite at every Omega, so a mode has turned imaginary or a pole holds
  negative strength. At cycle 1 the response is TDHF's or the RPA's, and the flag means a mode turned imaginary, at
  i gamma: a negative eigenvalue of A + B (A and B the Casida blocks) shows at the transfers with Omega_m < gamma,
  m = 0 among them, one of A - B (a complex instability, as on MgO/6-31G from (HF), gamma = 0.0201 Ha) at those with
  Omega_m > gamma alone, so not at m = 0. From cycle 2 on it is a warning that either holds: from (H) cycle 2 of
  both SG schemes on H2/6-31G raises it (1e-2 at m = 3 and 4) with no imaginary mode in the fit (SG-I/L's fit has a
  pole of negative strength at 0.62 Ha). It takes no continuation.
- 'hedin_exc_soft': the lowest excitation lies below SOFT_MODE_OMEGA_CUT, the cut below which the soft-mode split of
  LinearResponse.soft_mode takes a TDHF mode out of the harmonic ladder (in the triplet block, and in the singlet
  block with soft_mode_singlets).
- 'hedin_exc_unstable': an excitation moves by more than HEDIN_EXC_STABILITY_TOL when the fit keeps the transfers
  |m| <= 3 M / 4 (rounded down), or that fit has no excitation at all. The move is kept per excitation, and it
  measures the error: on cycle 1 of H2O/6-31G it is within a factor of ten of the distance to the Casida root, 2e-9
  Ha for the lowest excitation and 1e-3 to 9e-3 Ha for the seventh to the tenth. The excitations within the bar are
  the determined ones, and the next two flags look at them alone.
- 'hedin_exc_complex': a determined excitation has |Im p| above HEDIN_EXC_IMAG_TOL Re p.
- 'hedin_exc_negative_weight': a determined excitation's strength has a real part below -HEDIN_EXC_WEIGHT_MIN times
  the largest strength of the fit: negative spectral weight, which a vertex-corrected cycle can hold and a poor fit
  can make.

Every flag raised is kept in Excitations.flags as a {'flag', 'message'} entry.
"""
from dataclasses import dataclass, field

import numpy as np

from src.Base.numerical_flags import collecting, flag, gathered
from src.Base.numerics.constants import (HEDIN_EXC_IMAG_TOL, HEDIN_EXC_SIGN_TOL, HEDIN_EXC_STABILITY_TOL,
                                         HEDIN_EXC_TRANSFERS, HEDIN_EXC_WEIGHT_MIN, HEDIN_STATIC_RATIO_RCOND,
                                         SOFT_MODE_OMEGA_CUT)
from src.Base.utils.grids.analytic_continuation import AAAFit


class HedinExcitationWarning(UserWarning):
    """The density response of a cycle has a mode turned imaginary, or an excitation that is soft, complex,
    unstable under the fit or of negative strength."""


@dataclass
class Excitations:
    """The excitations of cycle `cycle` (None for a response handed in directly): energies (Re p, Ha, ascending),
    damping (Im p, Ha), strengths (the sum over the factors of the residues of chi_PP, complex), moved (each
    excitation's move when the fit keeps |m| <= 3 M / 4, Ha, inf where that fit has no excitation), imaginary (the
    Im p of the imaginary modes the fit finds, Ha, ascending), transfers (M), support (the fit's support points),
    sign (the largest positive eigenvalue of the sign test over its largest modulus, 0 when there is none) and
    sign_transfer (the m where it is reached), and the named flags raised ({'flag', 'message'} entries)."""
    cycle: object
    energies: np.ndarray
    damping: np.ndarray
    strengths: np.ndarray
    moved: np.ndarray
    imaginary: np.ndarray
    transfers: int
    support: int
    sign: float
    sign_transfer: int
    flags: list = field(default_factory=list)


def _poles(omega, chi):
    """One set-valued AAA fit of the diagonal of chi through z = i omega: the excitations p (ascending Re p), their
    strengths, the imaginary modes' Im p (ascending) and the number of support points."""
    fit = AAAFit(1j * omega, np.einsum('kpp->kp', chi))
    p = fit.poles()
    if len(p) == 0:
        return np.zeros(0, dtype=complex), np.zeros(0, dtype=complex), np.zeros(0), len(fit.z)
    s = fit.residues(p).sum(axis=1)
    finite = np.isfinite(s)
    if not finite.any():
        return np.zeros(0, dtype=complex), np.zeros(0, dtype=complex), np.zeros(0), len(fit.z)
    held = finite & (np.abs(s) >= HEDIN_EXC_WEIGHT_MIN * np.abs(s[finite]).max())
    real = held & (p.real > 0) & (np.abs(p.imag) < p.real)
    imaginary = held & (np.abs(p.imag) >= np.abs(p.real)) & (p.imag > 0) & (p.imag <= omega.max())
    order = np.argsort(p[real].real)
    return p[real][order], s[real][order], np.sort(p[imaginary].imag), len(fit.z)


def _sign(chi):
    """The sign test over the transfers m = 0 .. M of chi (2 M + 1, N_aux, N_aux): the largest ratio of a positive
    eigenvalue of the Hermitian part of [chi(i Omega_m) + chi(-i Omega_m)] / 2 to its largest modulus, and its m."""
    M = (len(chi) - 1) // 2
    worst, where = 0.0, 0
    for m in range(M + 1):
        h = 0.5 * (chi[M + m] + chi[M - m])
        ev = np.linalg.eigvalsh(0.5 * (h + h.conj().T))
        top = np.abs(ev).max()
        if top > 0 and ev.max() / top > worst:
            worst, where = float(ev.max() / top), m
    return worst, where


def response_excitations(omega, chi, cycle=None):
    """The Excitations of a density response chi (2 M + 1, N_aux, N_aux) at z = i omega, omega the bosonic
    frequencies of the transfers -M .. M in order. Refused: an omega that is not one-dimensional, ascending and
    symmetric about 0 with M >= 2, and a chi whose first axis is not omega's or whose elements are not finite."""
    omega = np.asarray(omega, dtype=float)
    chi = np.asarray(chi)
    if (omega.ndim != 1 or len(omega) % 2 != 1 or len(omega) < 5 or not (np.diff(omega) > 0).all()
            or not np.allclose(omega, -omega[::-1], rtol=0.0, atol=1e-12 * np.abs(omega).max())):
        raise ValueError('response_excitations takes the bosonic frequencies of the transfers -M .. M (M >= 2), '
                         'ascending and symmetric about 0')
    if chi.ndim != 3 or chi.shape[0] != len(omega) or chi.shape[1] != chi.shape[2]:
        raise ValueError(f'response_excitations: a response of shape {chi.shape} for {len(omega)} transfers, where '
                         f'({len(omega)}, N_aux, N_aux) is needed')
    if not np.isfinite(chi).all():
        raise ValueError('response_excitations: the response holds elements that are not finite')
    M = (len(omega) - 1) // 2
    which = f'cycle {cycle}' if cycle is not None else 'the response'
    entries = []
    with collecting(entries):
        p, s, imaginary, support = _poles(omega, chi)
        part = (3 * M) // 4
        q = _poles(omega[M - part:M + part + 1], chi[M - part:M + part + 1])[0]
        moved = np.array([np.abs(q - x).min() if len(q) else np.inf for x in p])
        sign, where = _sign(chi)
        if sign > HEDIN_EXC_SIGN_TOL:
            reading = ('a mode has turned imaginary' if cycle == 1 else
                       'a mode has turned imaginary or a pole holds negative strength')
            flag('hedin_exc_sign',
                 f'{which}: the Hermitian part of [chi(i Omega_m) + chi(-i Omega_m)] / 2 has a positive eigenvalue at '
                 f'm = {where}, {sign:.1e} of its largest modulus: {reading}', HedinExcitationWarning)
        if len(p) and p[0].real < SOFT_MODE_OMEGA_CUT:
            flag('hedin_exc_soft', f'{which}: the lowest excitation, {p[0].real:.6f} Ha, lies below '
                 f'SOFT_MODE_OMEGA_CUT = {SOFT_MODE_OMEGA_CUT} Ha', HedinExcitationWarning)
        determined = moved <= HEDIN_EXC_STABILITY_TOL
        complex_ = determined & (np.abs(p.imag) > HEDIN_EXC_IMAG_TOL * p.real)
        if complex_.any():
            flag('hedin_exc_complex', f'{which}: excitations with |Im| above {HEDIN_EXC_IMAG_TOL:g} of Re: '
                 + ', '.join(f'{x.real:.6f}{x.imag:+.1e}i Ha' for x in p[complex_]), HedinExcitationWarning)
        top = np.abs(s).max() if len(s) else 0.0
        negative = determined & (s.real < -HEDIN_EXC_WEIGHT_MIN * top)
        if negative.any():
            flag('hedin_exc_negative_weight', f'{which}: excitations of negative strength: '
                 + ', '.join(f'{x.real:.6f} Ha ({w.real:+.1e})' for x, w in zip(p[negative], s[negative])),
                 HedinExcitationWarning)
        unstable = ~determined
        if unstable.any():
            flag('hedin_exc_unstable', f'{which}: excitations that move by more than {HEDIN_EXC_STABILITY_TOL:g} Ha '
                 f'when the fit keeps |m| <= {part} of {M}: '
                 + ', '.join(f'{x.real:.6f} Ha ({d:.1e})' for x, d in zip(p[unstable], moved[unstable])),
                 HedinExcitationWarning)
    return Excitations(cycle, p.real.copy(), p.imag.copy(), s, moved, imaginary, M, support, sign, where,
                       gathered(entries))


def excitations(alg, hist, n):
    """The Excitations of cycle n of the run hist on the backend alg, from MatsubaraBackend.density_response:
    M = min(m_boson, HEDIN_EXC_TRANSFERS) at cycle 1 and M = m_vertex from cycle 2 on."""
    chi = alg.density_response(hist, n).data
    g = alg.grids
    M = min(g.m_boson, HEDIN_EXC_TRANSFERS) if n == 1 else g.m_vertex
    ms = np.arange(-M, M + 1)
    return response_excitations(g.omega(ms), chi[g.boson_index(ms)], n)


@dataclass
class StaticRatio:
    """The D(0) proxy of a cycle (static_ratio). values: the eigenvalues r of chi^(n)(0) [chi^(1)(0)]^-1 on the modes
    kept, the largest real part first (real for a real symmetric chi^(n)(0)). basis: the kept eigenvectors of
    -chi^(1)(0) as columns (N_aux, k). weights: their eigenvalues (k,), the largest first."""
    values: np.ndarray
    basis: np.ndarray
    weights: np.ndarray


def static_ratio(chi_n, chi_1, rcond=HEDIN_STATIC_RATIO_RCOND):
    """The D(0) proxy: the eigenvalues r of chi_n chi_1^-1 for two static responses (N_aux, N_aux) in one factor basis,
    chi_1 the start's (cycle 1) and chi_n cycle n's, both at Omega = 0. With -chi_1 (its real part, symmetrized)
    = V diag(s) V^T, the modes kept are those whose s exceeds rcond times the largest (the others, such as the total
    charge of a gapped system at a low temperature, which no static field moves, would give 0 / 0), and r are the
    eigenvalues of R = S^-1/2 V^T (-chi_n) V S^-1/2 over them, S the kept s, so that R is the identity for chi_n =
    chi_1. r = 1 leaves a mode as the start has it, r > 1 is a cycle that softens it (a larger static response: a lower
    excitation or a stronger one) and r < 1 one that stiffens it. For SG-I/L chi^(n) is the closure of D L^(1), with
    D = dG^(n-1)/dG^(0) and L^(1) the start's legs, so r is the spectrum of D(0) seen through the factors. Refused:
    responses that are not square, of one shape and finite, and a chi_1 with no negative static response."""
    chi_n, chi_1 = np.asarray(chi_n), np.asarray(chi_1)
    if (chi_1.ndim != 2 or chi_1.shape[0] != chi_1.shape[1] or chi_n.shape != chi_1.shape
            or not (np.isfinite(chi_n).all() and np.isfinite(chi_1).all())):
        raise ValueError(f'static_ratio takes two finite square responses of one shape, got {chi_n.shape} and '
                         f'{chi_1.shape}')
    m = -chi_1.real
    s, V = np.linalg.eigh(0.5 * (m + m.T))
    s, V = s[::-1], V[:, ::-1]
    if not s[0] > 0.0:
        raise ValueError('static_ratio: chi_1 has no negative static response, so no mode to measure against')
    keep = s > rcond * s[0]
    S, Vk = s[keep], V[:, keep]
    r = np.linalg.eigvals((Vk.T @ (-chi_n) @ Vk) / np.sqrt(np.outer(S, S)))
    return StaticRatio(r[np.argsort(-r.real, kind='stable')], Vk, S)


def static_ratio_of(alg, hist, n, channel='singlet', rcond=HEDIN_STATIC_RATIO_RCOND):
    """static_ratio of cycle n of the run hist on the backend alg, from the run's own responses at Omega = 0:
    MatsubaraBackend.density_response for the channel 'singlet', spin_response (spin orbitals) for 'triplet'."""
    if channel not in ('singlet', 'triplet'):
        raise ValueError(f"static_ratio_of takes the channel 'singlet' or 'triplet', got {channel!r}")
    response = alg.density_response if channel == 'singlet' else alg.spin_response
    m0 = int(alg.grids.boson_index(np.array([0]))[0])
    return static_ratio(response(hist, n).data[m0], response(hist, 1).data[m0], rcond)
