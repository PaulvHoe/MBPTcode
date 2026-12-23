"""Closed forms of the Hedin cycles, milestone 1: cycle 1 (P^(1), W^(1), Sigma^(1) and G^(1)) as pole sums, against
code paths of its own (TEST_PLAN's Tier 1) and against the Matsubara backend (Tier 2).

`closed_forms.Cycle1` builds cycle 1 from the start's Casida problem in pair space (TDHF from (HF), the RPA from
(H)): P^(1) and M^(1) = (1 - P^(1))^-1 as pole sums over the response's poles, and Delta Sigma^(1) = Sigma^(1) -
Sigma^(0) with a pole at e_r - lambda_k for every start level r and response pole k (and at finite beta a confluent
term at e_r). The checks:

Tier 1 (no reference needed)
1. Casida: the Hermitian T = 0 form against the pair-space poles, and X^T X - Y^T Y = 1.
2. Push-through: Gamma^(1) M^(1) B^T built step by step equals (1 - K chi_0)^-1 v in pair space (K the start's
   Hartree and exchange kernel), and T = W Gamma - v, at complex and real frequencies, at T = 0 and finite beta.
3. Cancelled poles: T, and so Sigma^(1), has no pole at the exchange ladder's energies (delta T(lambda_x + delta)
   vanishes with delta while delta chi_x(lambda_x + delta) tends to the ladder's residue).
4. Contour: the pole form of Delta Sigma^(1) at T = 0 against the integral of T(i Omega) G^(0)(z + i Omega) along the
   imaginary axis, at points z = mu + i nu (the line where the integral represents it).
5. Normalization and reality: the residues of G^(1) sum to 1, which holds for every upfolded line (its right and left
   eigenvectors are inverse to each other) and so guards the slicing of `upfold` alone, and Sigma(z*) = Sigma(z)*,
   G(z*) = G(z)*.
6. Spin: the spin-orbital dimer's Sigma^(1) equals the spatial one in each spin block and vanishes between them.
7. Size consistency: two H2 molecules 50 bohr apart give a Sigma^(1) that is block diagonal, and each block is the
   molecule's own.
8. The SOX limit of notes Eqs. 264 to 271: Eqs. 261 and 262 with X = delta, Y = 0 and Omega_S = e_b - e_j give the
   second-order self-energy (direct and exchange), and the pair-space form's lambda^2 coefficient (factors scaled
   by sqrt(lambda), levels kept) gives it too.
9. From (H): Delta Sigma^(1) minus the static exchange is G0W0 on the Hartree levels: `fci_vertex_split`'s RPA rung
   and `quasi_boson`'s pole arrays.
10. Notes Eqs. 261 and 262 (W_0 -> v) against the pair-space residues, from both starts.
11. G^(1) by upfolding against the Dyson equation at Matsubara points.
The real axis: on the symmetric dimer the diagonal roots are poles of G^(1) with Z their residues, Z is the slope of
the pole sum, the spectral function from G^(1)'s poles is the Dyson line's, and the spin-orbital dimer past its
triplet instability keeps a real Sigma^(1). On H2O/6-31G, whose symmetry-forbidden poles carry residues of rounding,
the roots solve the full pole sum near their levels. On He/cc-pVDZ and Ne/6-31G, whose levels are degenerate,
`line_pole`'s residue is the Dyson line's contour residue. By hand: coincident poles with complex conjugate residues
give the root of their merged pole, complex poles or residues give no root, and an unstable two-level start is
refused at T = 0 and has no root at beta = 20/Ha.
Near levels: the backend's fermi_difference and fermi_slope (the pair weights of both codes) against 60-digit values,
and Sigma^(1) and P^(1)(0) on Ne/6-31G at beta = 2/Ha smooth in a split of one level of its occupied 2p shell.

Tier 2 (against the backend)
12. P^(1) and M^(1) at every boson point of the backend's grid, and their pole forms (without the confluent term)
    at every point but Omega = 0. LiH/6-31G joins here: its factors are the most asymmetric, so that B^P_ab at the
    loop's closing end in place of the backend's B^P_ba misses by 3e-12 absolute, 3e-10 relative at the highest boson
    points. The hot dimer stays out: it agrees to 8.8e-14, rounding of its thermal pairs' eigenvectors, too near the
    bar for a stable check.
13. Delta Sigma^(1) and G^(1) at the lowest fermion points against the backend's at m_boson = 128, 256, 512: the
    difference falls as m_boson^-3 (the boson grid's cut), and one Richardson step removes it. The hot dimer (beta =
    1/Ha) is the case where the Bose function matters: its T = 0 step there misses by 1.6e-2 and 0.1.

Measured on one thread (14 s, 0.5 GB), relative to the largest element compared unless said otherwise. The dimer is
the Hubbard dimer at t = 1, U = 2, site energies (0, 0.3), at beta = 10/Ha, the hot dimer the same at beta = 1/Ha, and
the molecules are at beta = 40/Ha:

| check | measured | bar |
|---|---|---|
| 1. Casida poles and normalization | below 2.2e-15 | 1e-12 |
| 2. push-through, T = W Gamma - v | below 2.8e-14 | 1e-12 |
| 3. delta T at the exchange-ladder energies (delta = 1e-7 i) | 2.6e-8 to 5.0e-8 against delta chi_x of 1 to 3.3 | 1e-5 of delta chi_x |
| 4. pole form against the contour | below 2.7e-13 (He, from (HF)), 3.1e-12 on ADA on one and two threads (jobs 1000447 and 1000496) | 1e-10 |
| 5. sum of G^(1)'s residues, Sigma(z*) = Sigma(z)* | below 9.3e-16 | 1e-12 |
| 6. spin orbitals against spatial (U = 1.5) | below 1.7e-15 | 1e-12 |
| 7. two H2 50 bohr apart against the restricted start | 5.3e-9 and 7.8e-9, at 100 bohr 64 times smaller (R^-6) | 2e-8 |
| 8. SOX limit, lambda^2 coefficient | below 4.4e-15, 1.3e-9 to 7.5e-8 | 1e-12, 1e-7 |
| 9. (H) against fci_vertex_split and quasi_boson | below 4.9e-15 | 1e-10 |
| 10. notes Eqs. 261 and 262 | below 7.3e-15 | 1e-12 |
| 11. upfolding against Dyson | below 1.0e-14 | 1e-12 |
| real axis, symmetric dimer: G^(1)'s poles and residues, Z as a slope, the spectral function | 4.4e-16, 7.5e-12, 1.7e-15 | 1e-10, 1e-8, 1e-12 |
| real axis, spin-orbital dimer at U = 3: roots against the spatial ones | equal to 1e-10 | 1e-10 |
| real axis, H2O/6-31G: residual, Z as a slope, distance from the level | 3.5e-17 Ha, 3.6e-12, 0.062 Ha | 1e-10 Ha, 1e-6, 0.2 Ha |
| real axis, line_pole against the contour residue (He/cc-pVDZ, Ne/6-31G) | 7.4e-14, 6.7e-13 | 1e-10 |
| real axis, by hand: merged root, the negative weight 1/3 | equal to 1e-12, 1e-15 and 3e-3 | 1e-12, 1e-15 and 1e-2 |
| near levels: fermi_difference, fermi_slope against 60 digits | 4.6e-14 relative (the plain difference 28) | 1e-12 |
| near levels: Sigma^(1), P^(1)(0) beyond their linear change (splits 1e-12 to 1e-10 Ha) | 1.5e-11, 6.3e-16 (plain 1.0e-6, 1.4e-5) | 1e-10 |
| 12. P^(1), M^(1) at all 257 boson points | below 2.6e-14 | 1e-13 |
| 13. Sigma^(1) at m_boson = 128, 256, 512 | 4.2e-3 (He, (HF), 128) down to 3.9e-10, rates 2.97 to 3.00, Richardson 1.2e-12 to 3.2e-7 | (2.8, 3.2), 1e-6 |
| 13. G^(1) at the same grids | rates 2.97 to 3.00, Richardson 1.9e-14 to 5.0e-9 | (2.8, 3.2), 1e-6 |

Size consistency against the molecule alone differs by 7.0e-6 and 5.8e-6: each molecule's levels sit 1.4e-6 and
1.25e-6 Ha higher in the other's quadrupole potential (R^-3), reported and not asserted. In spin orbitals at the onset
of the dimer's RHF triplet instability (U = 2 with equal site energies, Omega_T = 0) the pair eigenproblem is defective
and Sigma^(1) keeps 5e-10 of its eigenvectors' lost digits, which is why check 6 runs at U = 1.5.

Run: python tests/test_hedin_closed_forms_cycle1.py, or under pytest.
"""
import decimal
import itertools
import os
import sys
import time
import types
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import numpy as np
from pyscf import gto, scf

from test_hedin_cycles_matsubara import check
from src.Base.numerics.numerics import Numerics
from src.SingleReference.GW.fci_vertex_split import casida_residues, casida_rungs, pole_arrays
from src.SingleReference.GW.quasi_boson import QPqb
from src.SingleReference.HedinCycles.closed_forms import Cycle1, PoleSum, Start, UnstableStart, casida_t0, qp_root
from src.SingleReference.HedinCycles.closed_forms.compare import (backend_delta_sigma, fermion_points, qp_row, rates,
                                                                  relative as rel, richardson)
from src.SingleReference.HedinCycles.closed_forms.realaxis import (line_pole, negative_residues, negative_weight,
                                                                   sigma_pp, spectral)
from src.SingleReference.HedinCycles.closed_forms.casida import pair_weights
from src.SingleReference.HedinCycles.matsubara.backend import MatsubaraBackend, fermi_difference, fermi_slope
from src.SingleReference.HedinCycles.matsubara.systems import from_pyscf, hubbard_dimer
from src.SingleReference.HedinCycles.schemes import run_cycles

#: the temperatures of the finite-beta checks: the dimer's start gap is about 2 Ha, the molecules' 0.3 to 2.3 Ha. At
#: these the Bose function of every pole that carries weight equals its T = 0 step to exp(-15), so the hot dimer, the
#: same dimer at beta = 1/Ha, is the case where the backend sees n_B (its T = 0 step there misses by 1.6e-2 to 0.1).
#: The hot dimer joins the Sigma check, not the response check (check 12). LiH/6-31G joins the response check alone:
#: its factors are the most asymmetric (9e-12 at this geometry), so it sees the loop's closing end, B^P_ba against
#: B^P_ab.
BETA = {'dimer': 10.0, 'hot dimer': 1.0, 'H2/6-31G': 40.0, 'He/cc-pVDZ': 40.0, 'LiH/6-31G': 40.0}
#: the boson grids of the backend comparison (n_fermion 16, the vertex box at its smallest: cycle 1 has none)
BOSON_GRIDS = (128, 256, 512)
#: rounding bars (relative to the largest element compared)
ROUNDING_TOL = 1e-12
BACKEND_RESPONSE_TOL = 1e-13
#: the bar of the pole form against the contour integral (check_contour), relative like ROUNDING_TOL. The two agree to
#: rounding, largest from (HF) on He/cc-pVDZ: 2.7e-13 on the workstation and 3.1e-12 in ADA's runs, the same there on
#: one thread and on two (jobs 1000447 and 1000496), where every case's rounding came out about 10 times the
#: workstation's.
CONTOUR_TOL = 1e-10
#: the window of the backend's exponent in m_boson and the bar of its Richardson limit (DESIGN.md section 1.4)
RATE_WINDOW = (2.8, 3.2)
RICHARDSON_TOL = 1e-6
#: the bar of two H2 molecules 50 bohr apart against the start restricted to one (measured 5.3e-9 and 7.8e-9, falling
#: as R^-6 with the coupling of the molecules' excitations)
SIZE_TOL = 2e-8
#: the bar of the lambda^2 coefficient from two scaled factors (its error is of order lambda^2 = 1e-8)
SOX_SCALED_TOL = 1e-7


def molecule(atom, basis):
    mf = scf.RHF(gto.M(atom=atom, basis=basis, verbose=0)).run(conv_tol=1e-12)
    return from_pyscf(mf, name=f'{atom} {basis}', spin_adapted=True)


def systems():
    return {'dimer': hubbard_dimer(1.0, 2.0, eps=(0.0, 0.3), spin_adapted=True),
            'hot dimer': hubbard_dimer(1.0, 2.0, eps=(0.0, 0.3), spin_adapted=True),
            'H2/6-31G': molecule('H 0 0 0; H 0 0 0.74', '6-31g'),
            'He/cc-pVDZ': molecule('He 0 0 0', 'cc-pvdz')}


def matsubara_points(start, beta, n=6):
    beta = 40.0 if beta is None else beta
    return start.mu + 1j * np.pi * (2 * np.arange(n) + 1) / beta


# ----------------------------------------------------------------------------------- Tier 1
def check_casida(cases):
    ok = True
    for (name, kind), st in cases.items():
        t = Cycle1(st, None)
        om, X, Y = casida_t0(st)
        lam = np.sort(t.response.lam.real)
        norm = np.einsum('Sia,Tia->ST', X, X) - np.einsum('Sia,Tia->ST', Y, Y)
        err = max(np.abs(lam[lam > 0] - om).max(), np.abs(lam[lam < 0] + om[::-1]).max(),
                  np.abs(t.response.lam.imag).max())
        ok &= check(err < ROUNDING_TOL and np.abs(norm - np.eye(len(om))).max() < ROUNDING_TOL,
                    f'{name} ({kind}): the Hermitian Casida form = the pair-space poles, X^T X - Y^T Y = 1',
                    f'poles {err:.1e}, normalization {np.abs(norm - np.eye(len(om))).max():.1e}')
    return ok


def push_through_error(c1, w):
    st = c1.start
    F = pair_weights(st, c1.beta, w).ravel()
    n2 = len(F)
    R = np.linalg.solve(np.eye(n2) - c1.response.K * F[None, :], c1.Bvec @ c1.Bvec.T)   # (1 - K chi_0)^-1 v
    gam = c1.vertex_at(w).reshape(st.naux, -1)                                          # (Q, (a, b))
    lhs = gam.T @ c1.M_at(w) @ c1.Bvec.T                                                 # Gamma M B^T
    N = st.N
    R4 = R.reshape(N, N, N, N)                                                           # [s, q, p, r]
    T = np.einsum('rqpr->prq', R4) - np.einsum('Qpr,Qrq->prq', st.B, st.B)
    return rel(lhs, R), rel(c1.T_at(w), T)


def check_push_through(cases):
    ok = True
    for (name, kind), st in cases.items():
        for beta in (None, BETA[name]):
            c1 = Cycle1(st, beta)
            errs = [push_through_error(c1, w) for w in (0.31 + 0.27j, 2.7j, 0.05 + 0.0j, -0.4 + 1e-3j)]
            a, b = max(e[0] for e in errs), max(e[1] for e in errs)
            ok &= check(a < ROUNDING_TOL and b < ROUNDING_TOL,
                        f'{name} ({kind}), beta {beta}: Gamma M B^T = (1 - K chi_0)^-1 v and T = W Gamma - v',
                        f'{a:.1e}, {b:.1e}')
    return ok


def check_cancelled_poles(cases):
    ok = True
    for (name, kind), st in cases.items():
        if kind != 'HF':
            continue
        c1 = Cycle1(st, None)
        lam_x, lam = c1.ladder.lam, c1.response.lam
        far = [l for l in lam_x if np.abs(lam - l).min() > 1e-3]
        worst_T, least_x = 0.0, np.inf
        delta = 1e-7j
        for l in far:
            worst_T = max(worst_T, np.abs(delta * c1.T_at(l + delta)).max())
            least_x = min(least_x, np.abs(delta * c1.ladder.at(l + delta)).max())
        ok &= check(len(far) > 0 and worst_T < 1e-5 * least_x,
                    f'{name} ({kind}): T has no pole at the {len(far)} exchange-ladder energies apart from TDHF\'s',
                    f'|delta T| {worst_T:.1e} against |delta chi_x| {least_x:.1e} at |delta| = 1e-7')
    return ok


def contour_sigma(c1, z, n=1600, c=1.0):
    """Delta Sigma^(1)(z) at T = 0 by Gauss-Legendre on Omega = c tan(theta): static - int dOmega / (2 pi)
    sum_r T[:, r, :](i Omega) / (z + i Omega - e_r)."""
    st = c1.start
    x, wts = np.polynomial.legendre.leggauss(n)
    theta = x * np.pi / 2
    out = np.array(c1.static(), dtype=complex)
    for th, wt in zip(theta, wts):
        Om = c * np.tan(th)
        jac = c / np.cos(th) ** 2 * np.pi / 2
        T = c1.T_at(1j * Om)
        out -= wt * jac / (2 * np.pi) * np.einsum('prq,r->pq', T, 1.0 / (z + 1j * Om - st.e))
    return out


def check_contour(cases):
    ok = True
    for (name, kind), st in cases.items():
        c1 = Cycle1(st, None)
        sig = c1.sigma()
        zs = st.mu + 1j * np.array([0.05, 0.6, 3.0])
        errs = [rel(contour_sigma(c1, z), sig(z)) for z in zs]
        ok &= check(max(errs) < CONTOUR_TOL, f'{name} ({kind}): the pole form = the contour integral at mu + i nu',
                    ', '.join(f'{e:.1e}' for e in errs))
    return ok


def check_normalization_and_reality(cases):
    ok = True
    for (name, kind), st in cases.items():
        for beta in (None, BETA[name]):
            c1 = Cycle1(st, beta)
            sig = c1.sigma()
            G = c1.line(sig)
            z = np.array([0.31 + 0.27j, -1.2 + 0.05j, 2.0 + 1.0j])
            norm = np.abs(G.residues.sum(axis=0) - np.eye(st.N)).max()
            real = max(rel(sig(z.conj()), sig(z).conj()), rel(G(z.conj()), G(z).conj()))
            ok &= check(norm < ROUNDING_TOL and real < ROUNDING_TOL,
                        f'{name} ({kind}), beta {beta}: the residues of G^(1) sum to 1, S(z*) = S(z)*',
                        f'{norm:.1e}, {real:.1e}, {len(G.poles)} poles of G^(1)')
    return ok


def spin_blocks(B):
    """The two spin blocks of a spin-orbital start, from the factors' connectivity."""
    link = np.abs(B).sum(axis=0) > 1e-12
    N = len(link)
    label = -np.ones(N, dtype=int)
    for p in range(N):
        if label[p] < 0:
            label[p] = label.max() + 1
            stack = [p]
            while stack:
                a = stack.pop()
                for b in np.flatnonzero(link[a]):
                    if label[b] < 0:
                        label[b] = label[a]
                        stack.append(b)
    return [np.flatnonzero(label == k) for k in range(label.max() + 1)]


def check_spin():
    """At U = 1.5, below the RHF triplet instability of the symmetric dimer (Omega_T = 0 at U = 2, where the pair
    eigenproblem is defective and the spin-orbital Sigma^(1) keeps 5e-10 of its eigenvectors' lost digits)."""
    ok = True
    for eps, kind in itertools.product(((0.0, 0.3), (0.0, 0.0)), ('H', 'HF')):
        dimers = {s: hubbard_dimer(1.0, 1.5, eps=eps, spin_adapted=s) for s in (True, False)}
        sp = Start.from_system(dimers[True], kind)
        so = Start.from_system(dimers[False], kind)
        blocks = spin_blocks(so.B)
        for beta in (None, BETA['dimer']):
            z = matsubara_points(sp, beta)
            a = Cycle1(sp, beta).sigma()(z)
            b = Cycle1(so, beta).sigma()(z)
            err = max(max(rel(np.diagonal(b[:, k][:, :, k], axis1=1, axis2=2),
                              np.diagonal(a, axis1=1, axis2=2)),
                          rel(np.abs(b[:, k][:, :, k]), np.abs(a))) for k in blocks)
            cross = np.abs(b[:, blocks[0]][:, :, blocks[1]]).max() / np.abs(a).max()
            ok &= check(len(blocks) == 2 and err < ROUNDING_TOL and cross < ROUNDING_TOL,
                        f'dimer eps {eps} ({kind}), beta {beta}: spin orbitals give the spatial Sigma^(1) per spin block',
                        f'{err:.1e}, between the blocks {cross:.1e}')
    return ok


def size_consistency(R):
    """Two different H2 molecules (0.74 and 0.80 Angstrom) R bohr apart in STO-3G, from (HF) at T = 0, the start
    orbitals matched to each molecule's own by their overlap (sign included). The block of each molecule equals
    Sigma^(1) of the start restricted to its orbitals (the pair space separates up to the coupling of the two
    molecules' excitations, of order R^-3, which enters squared). Against the molecule alone it differs by the
    shift of its levels in the other molecule's quadrupole potential (also R^-3), reported."""
    from src.SingleReference.HedinCycles.matsubara.starts import start_line
    x = R * 0.52917721092
    atoms = {'A': 'H 0 0 0; H 0 0 0.74', 'B': f'H {x} 0 0; H {x} 0 0.80'}

    def start_and_orbitals(atom):
        mol = gto.M(atom=atom, basis='sto-3g', verbose=0)
        mf = scf.RHF(mol).run(conv_tol=1e-12)
        system = from_pyscf(mf, name=atom, spin_adapted=True)
        line = start_line(system, 'HF', Numerics().hedin)
        return Start.from_system(system, 'HF'), mf.mo_coeff @ line.C, mol.intor('int1e_ovlp')

    both, C, S = start_and_orbitals(atoms['A'] + '; ' + atoms['B'])
    z = np.array([-0.3 + 0.4j, 0.2 + 1.1j, -1.5 + 0.2j])
    full = Cycle1(both, None).sigma()(z)
    out = {}
    picked = []
    for key, ao in (('A', slice(0, 2)), ('B', slice(2, 4))):
        alone, Ca, Sa = start_and_orbitals(atoms[key])
        ov = C[ao].T @ Sa @ Ca                                   # (orbitals of both, the molecule's orbitals)
        idx = np.abs(ov).argmax(axis=0)
        sign = np.sign(ov[idx, np.arange(Ca.shape[1])])
        block = full[:, idx][:, :, idx] * np.outer(sign, sign)
        part = Start('HF', both.e[idx], both.mu, int(np.sum(idx < both.nocc)), both.B[:, idx][:, :, idx],
                     both.B_hf[:, idx][:, :, idx], both.spin)
        out[key] = (rel(block, Cycle1(part, None).sigma()(z) * np.outer(sign, sign)),
                    rel(block, Cycle1(alone, None).sigma()(z)), both.e[idx] - alone.e)
        picked.append(idx)
    out['between'] = np.abs(full[:, picked[0]][:, :, picked[1]]).max() / np.abs(full).max()
    return out


def check_size_consistency():
    near, far = size_consistency(50.0), size_consistency(100.0)
    ok = True
    for key in ('A', 'B'):
        (err, apart, shift), err2 = near[key], far[key][0]
        ok &= check(err < SIZE_TOL and err / err2 > 40,
                    f'two H2 50 bohr apart: the block of molecule {key} = Sigma^(1) of the start restricted to its '
                    'orbitals, up to the coupling of the excitations (R^-6)',
                    f'{err:.1e}, at 100 bohr {err2:.1e} (ratio {err / err2:.0f}), against the molecule alone {apart:.1e} '
                    f'with its levels shifted by {shift.min():.2e} to {shift.max():.2e}')
    ok &= check(max(near['between'], far['between']) < 1e-12, 'two H2 50 and 100 bohr apart: Sigma^(1) vanishes '
                'between the molecules', f"{near['between']:.1e}, {far['between']:.1e}")
    return ok


def second_order(st, z):
    """The second-order self-energy of the start's levels (direct and exchange), at the points z."""
    eri = st.eri()
    o, v = np.arange(st.nocc), np.arange(st.nocc, st.N)
    e = st.e
    out = np.zeros((len(z), st.N, st.N), dtype=complex)
    for i in o:
        for a in v:
            for b in v:
                num = np.outer(eri[:, a, i, b], 2 * eri[:, a, i, b]) - np.outer(eri[:, a, i, b], eri[:, b, i, a])
                out += num[None] / (z + e[i] - e[a] - e[b])[:, None, None]
    for i in o:
        for j in o:
            for a in v:
                num = np.outer(eri[:, i, j, a], 2 * eri[:, i, j, a]) - np.outer(eri[:, i, j, a], eri[:, j, i, a])
                out += num[None] / (z + e[a] - e[i] - e[j])[:, None, None]
    return out


def check_sox_limit(cases):
    ok = True
    for (name, kind), st in cases.items():
        if kind != 'HF':
            continue
        z = np.array([0.31 + 0.27j, -1.2 + 0.05j, 2.0 + 1.0j])
        ref = second_order(st, z)
        no, nv = st.nocc, st.N - st.nocc
        X = np.eye(no * nv).reshape(-1, no, nv)
        om = (st.e[st.nocc:][None, :] - st.e[:st.nocc][:, None]).ravel()
        bare = Cycle1(st, None).notes_sigma((om, X, np.zeros_like(X)))(z)
        lam = 1e-4
        scaled = []
        for f in (lam, 2 * lam):
            sf = Start('HF', st.e, st.mu, st.nocc, np.sqrt(f) * st.B, np.sqrt(f) * st.B_hf, st.spin)
            scaled.append(Cycle1(sf, None).sigma()(z) / f ** 2)
        c2 = 2 * scaled[0] - scaled[1]
        a, b = rel(bare, ref), rel(c2, ref)
        ok &= check(a < ROUNDING_TOL and b < SOX_SCALED_TOL,
                    f'{name} (HF): the SOX limit, Eqs. 261-262 at X = delta, Y = 0 = the second-order self-energy, '
                    'and so is the lambda^2 coefficient of the pair-space form', f'{a:.1e}, {b:.1e}')
    return ok


def check_hartree_start_is_g0w0(cases):
    ok = True
    for (name, kind), st in cases.items():
        if kind != 'H':
            continue
        sig = Cycle1(st, None).sigma()
        z = np.array([0.31 + 0.27j, -1.2 + 0.05j, 2.0 + 1.0j])
        mine = np.diagonal(sig(z) - sig.static, axis1=1, axis2=2)
        eri = st.eri()
        omega, xpy = casida_rungs(st.e, eri, st.nocc)['rpa']
        w = casida_residues(eri, st.nocc, xpy, np.arange(st.N))
        split = np.empty_like(mine)
        qb = QPqb(st.e, eri, st.nocc, 'rpa')
        boson = np.empty_like(mine)
        for p in range(st.N):
            num, pol = pole_arrays(st.e, st.nocc, w[p], omega)
            split[:, p] = (num[None, :] / (z[:, None] - pol[None, :])).sum(axis=1)
            nh, ph, npp, pp = qb._pole_arrays(p)
            boson[:, p] = [(nh / (x - ph)).sum() + (npp / (x - pp)).sum() for x in z]
        static = sig.static - (-np.einsum('Ppr,r,Prq->pq', st.B_hf, st.occupations(None), st.B_hf))
        a, b = rel(mine, split), rel(mine, boson)
        ok &= check(a < 1e-10 and b < 1e-10 and np.abs(static).max() < 1e-14,
                    f'{name} (H): Delta Sigma^(1) = Sigma_x + G0W0 on the Hartree levels, against fci_vertex_split\'s '
                    'RPA rung and quasi_boson', f'{a:.1e}, {b:.1e}')
    return ok


def check_notes_forms(cases):
    ok = True
    for (name, kind), st in cases.items():
        c1 = Cycle1(st, None)
        z = np.concatenate([matsubara_points(st, None, 3), [0.31 + 0.27j, -1.2 + 0.05j]])
        err = rel(c1.notes_sigma()(z), c1.sigma()(z))
        ok &= check(err < ROUNDING_TOL, f'{name} ({kind}): notes Eqs. 261-262 (W_0 -> v) = the pair-space residues',
                    f'{err:.1e}')
    return ok


def check_upfolding(cases):
    ok = True
    for (name, kind), st in cases.items():
        for beta in (None, BETA[name]):
            c1 = Cycle1(st, beta)
            sig = c1.sigma()
            z = matsubara_points(st, beta)
            err = rel(c1.line(sig)(z), c1.line_at(z, sig))
            ok &= check(err < ROUNDING_TOL, f'{name} ({kind}), beta {beta}: G^(1) by upfolding = the Dyson equation',
                        f'{err:.1e}')
    return ok


def check_real_axis():
    """The symmetric dimer's Sigma^(1) is diagonal (the orbitals have opposite parity), so the diagonal root is a pole of
    the full G^(1) and Z its residue. The spin-orbital dimer at U = 3 from (HF) has an RHF triplet instability (Omega_T =
    +-1.41 i): its triplet poles carry no residue in M - 1, Sigma^(1) keeps real poles, and the roots are the spatial
    ones. The negative-weight integral of two poles of residues 1 and -0.5 is near 1/3."""
    ok = True
    for kind in ('HF', 'H'):
        st = Start.from_system(hubbard_dimer(1.0, 2.0, eps=(0.0, 0.0), spin_adapted=True), kind)
        c1 = Cycle1(st, None)
        sig = c1.sigma()
        G = c1.line(sig)
        worst = slope = 0.0
        for p in range(st.N):
            r = qp_root(st, sig, p)
            zp, rp = line_pole(G, p, r.energy)
            worst = max(worst, abs(zp - r.energy), abs(rp - r.weight))
            h = 1e-5
            d = (sigma_pp(sig, p, r.energy + h) - sigma_pp(sig, p, r.energy - h)).real / (2 * h)
            slope = max(slope, abs(1 / (1 - d) - r.weight))
        ok &= check(worst < 1e-10 and slope < 1e-8, f'symmetric dimer ({kind}): the diagonal roots are poles of G^(1), '
                    'Z their residues, and Z = 1 / (1 - dSigma/dw)', f'{worst:.1e}, slope {slope:.1e}')
    so = Start.from_system(hubbard_dimer(1.0, 3.0, eps=(0.0, 0.3), spin_adapted=False), 'HF')
    sp = Start.from_system(hubbard_dimer(1.0, 3.0, eps=(0.0, 0.3), spin_adapted=True), 'HF')
    try:
        casida_t0(so)
        unstable = False
    except UnstableStart:
        unstable = True
    c1 = Cycle1(so, None)
    sig = c1.sigma()
    lam = c1.response.lam
    a, b = qp_root(so, sig, so.nocc - 1), qp_root(sp, Cycle1(sp, None).sigma(), sp.nocc - 1)
    ok &= check(unstable and np.abs(lam.imag).max() > 1 and np.abs(sig.poles.imag).max() < 1e-12
                and abs(a.energy - b.energy) < 1e-10,
                'spin-orbital dimer at U = 3 (HF): the RHF triplet instability leaves Sigma^(1) real and its root the '
                'spatial one', f'largest |Im Omega| {np.abs(lam.imag).max():.2f}, {c1.dark_poles} poles dark in M - 1, '
                f'roots {a.energy:.10f} and {b.energy:.10f}')
    st = Start.from_system(hubbard_dimer(1.0, 2.0, eps=(0.0, 0.0), spin_adapted=True), 'HF')
    c1 = Cycle1(st, None)
    sig = c1.sigma()
    w = np.linspace(-3.0, 3.0, 13)
    err = max(rel(spectral(c1.line(sig), p, w), -c1.line_at(w + 0.01j, sig)[:, p, p].imag / np.pi) for p in range(st.N))
    ok &= check(err < ROUNDING_TOL, 'symmetric dimer (HF): the spectral function from the poles of G^(1) = from the '
                'Dyson equation at w + i eta', f'{err:.1e}')
    toy = PoleSum(np.zeros((1, 1)), [-0.3, 0.3], [[[1.0]], [[-0.5]]])
    share = negative_residues(toy, 0, 0.0)[2]
    integral = negative_weight(toy, 0, 0.0)
    ok &= check(abs(share - 1 / 3) < 1e-15 and abs(integral - 1 / 3) < 1e-2,
                'the negative weight of residues 1 and -0.5: 1/3 from the residues, near it from the flag integral',
                f'{share:.15f}, {integral:.4f}')
    return ok


def contour_residue(c1, sig, p, z0, radius=1e-4, n=64):
    """The residue of the Dyson line's G_pp at z0: (1 / 2 pi i) times its integral on a circle of the radius around z0
    (the trapezoid rule, exact to (radius / distance to the next pole)^n)."""
    t = np.exp(2j * np.pi * np.arange(n) / n)
    return complex((c1.line_at(z0 + radius * t, sig)[:, p, p] * radius * t).mean())


def check_real_axis_molecules():
    """H2O/6-31G's Sigma^(1) at T = 0 has symmetry-forbidden poles whose residues are rounding (1e-36 to 1e-30): its
    HOMO-1, HOMO and LUMO roots against the full pole sum (the residual, Z = 1 / (1 - dSigma/dw) by a central
    difference, and the root within 0.2 Ha of its level). He/cc-pVDZ and Ne/6-31G have degenerate levels, so that
    G^(1) has a cluster of poles per level: line_pole's residue against the Dyson line's contour residue."""
    ok = True
    st = Start.from_system(molecule('O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692', '6-31g'), 'HF')
    sig = Cycle1(st, None).sigma()
    worst = slope = far = 0.0
    for p in (st.nocc - 2, st.nocc - 1, st.nocc):
        r = qp_root(st, sig, p)
        s0, z, res = sig.element(p)
        f = lambda w: float((s0 + (res / (w - z)).sum()).real)
        h = 1e-6
        worst = max(worst, abs(r.energy - st.e[p] - f(r.energy)))
        slope = max(slope, abs(1 / (1 - (f(r.energy + h) - f(r.energy - h)) / (2 * h)) - r.weight))
        far = max(far, abs(r.energy - r.level))
    ok &= check(worst < 1e-10 and slope < 1e-6 and far < 0.2, 'H2O/6-31G (HF), T = 0: the roots of HOMO-1, HOMO and '
                'LUMO solve the full pole sum, with Z its slope and the roots near their levels',
                f'residual {worst:.1e}, Z {slope:.1e}, largest move {far:.3f} Ha')
    for atom, basis in (('He 0 0 0', 'cc-pvdz'), ('Ne 0 0 0', '6-31g')):
        st = Start.from_system(molecule(atom, basis), 'HF')
        c1 = Cycle1(st, None)
        sig = c1.sigma()
        G = c1.line(sig)
        err = 0.0
        for p in range(st.N):
            zp, rp = line_pole(G, p, qp_root(st, sig, p).energy)
            err = max(err, abs(rp - contour_residue(c1, sig, p, zp)))
        ok &= check(err < 1e-10, f'{atom.split()[0]}/{basis} (HF), T = 0: line_pole\'s residue of each orbital = the '
                    'Dyson line\'s contour residue', f'{err:.1e}')
    return ok


def check_real_axis_synthetic():
    """qp_root and the T = 0 refusal on cases built by hand. Two coincident poles with complex conjugate residues (a
    degenerate level in an arbitrary eigenbasis) are one real pole. A complex pair of poles, or a real pole with a
    complex residue, gives a NaN root with those poles listed. Of a root with Z above one beside the level and a
    satellite, qp_root and qp_row keep the first, and with z_max = 1 qp_root keeps the second. A two-level start, levels
    -0.05 and 0.05 Ha, with one auxiliary function B = [[1, 0.6], [0.6, 1]], is unstable from (HF) (A - B = -0.54 Ha):
    its Casida problem and its T = 0 Delta Sigma^(1) are refused, and at beta = 20/Ha its roots are NaN with the complex
    poles listed."""
    ok = True
    one = types.SimpleNamespace(e=np.zeros(1))
    split = qp_root(one, PoleSum(np.zeros((1, 1)), [-1.0, 0.5, 0.5 + 1e-14],
                                 [[[0.1]], [[0.05 + 0.02j]], [[0.05 - 0.02j]]]), 0)
    whole = qp_root(one, PoleSum(np.zeros((1, 1)), [-1.0, 0.5], [[[0.1]], [[0.1]]]), 0)
    ok &= check(abs(split.energy - whole.energy) < 1e-12 and abs(split.weight - whole.weight) < 1e-10,
                'coincident poles with complex conjugate residues: the root of their merged real pole',
                f'{split.energy:.12f} and {whole.energy:.12f}')
    pair = qp_root(one, PoleSum(np.zeros((1, 1)), [0.3 + 0.02j, 0.3 - 0.02j], [[[0.1]], [[0.1]]]), 0)
    tilt = qp_root(one, PoleSum(np.zeros((1, 1)), [0.3, -0.4], [[[0.1 + 0.01j]], [[0.2]]]), 0)
    ok &= check(np.isnan(pair.energy) and len(pair.complex_poles) == 2 and np.isnan(tilt.energy)
                and np.allclose(tilt.complex_poles, [0.3]),
                'a complex pair of poles, or a complex residue: no root, the poles listed',
                f'{pair.complex_poles}, {tilt.complex_poles}')
    # w = -1e-3 / (w - 0.1) + 0.05 / (w - 2) is a cubic: a root at Z 1.13 beside the level, a satellite at Z 0.01
    poles, res, notes = np.array([0.1, 2.0]), np.array([-1e-3, 0.05]), {}
    line = PoleSum(np.zeros((1, 1)), poles, res[:, None, None])
    got = [qp_root(one, line, 0, out=notes), qp_root(one, line, 0, z_max=1.0)]
    cubic = np.poly1d([1.0, -poles.sum(), poles.prod(), 0.0]) - np.poly1d([res.sum(), -res @ poles[::-1]])
    w = np.sort(cubic.roots.real)
    Z = 1.0 / (1.0 + (res / (w[:, None] - poles) ** 2).sum(axis=1))
    near, house = np.argmin(np.abs(w)), np.argmax(np.where((Z > 0.0) & (Z <= 1.0), Z, 0.0))
    err = max(abs(r.energy - w[k]) + abs(r.weight - Z[k]) for r, k in zip(got, (near, house)))
    row = qp_row(one, line, 0)
    ok &= check(err < 1e-10 and Z[near] > 1.0 and Z[house] < 0.5 and notes['quasiparticle'] and notes['z_above_one']
                and (row['energy'], row['weight']) == (got[0].energy, got[0].weight),
                'a residue of negative sign beside the level: qp_root and qp_row keep the root beside the level at Z '
                'above one, and with z_max = 1 qp_root keeps the satellite',
                f'{err:.1e}, Z {Z[near]:.3f} and {Z[house]:.3f}')
    B = np.array([[[1.0, 0.6], [0.6, 1.0]]])
    st = Start('HF', [-0.05, 0.05], 0.0, 1, B, B, 2, 'unstable two-level start')
    refused = []
    for step in (lambda: casida_t0(st), lambda: Cycle1(st, None).sigma()):
        try:
            step()
            refused.append(False)
        except UnstableStart:
            refused.append(True)
    hot = Cycle1(st, 20.0)
    roots = [qp_root(st, hot.sigma(), p) for p in range(2)]
    ok &= check(all(refused) and all(np.isnan(r.energy) and len(r.complex_poles) for r in roots),
                'unstable two-level start (HF): Casida and the T = 0 Delta Sigma^(1) refused, at beta 20 no root',
                f'response poles {np.round(hot.response.lam, 4)}, complex poles of Sigma_pp '
                f'{[len(r.complex_poles) for r in roots]}')
    return ok


def exact_fermi(x, beta, prec=60):
    """(e, d, s) at prec digits (decimal): e_a = exp(beta x_a), the differences d[a][b] = f(x_b) - f(x_a) =
    (e_a - e_b) / ((e_a + 1)(e_b + 1)) and the slopes s_a = -beta e_a / (e_a + 1)^2, with no cancellation."""
    with decimal.localcontext() as ctx:
        ctx.prec = prec
        B = decimal.Decimal(beta)
        e = [(B * decimal.Decimal(float(v))).exp() for v in x]
        d = [[(ea - eb) / ((ea + 1) * (eb + 1)) for eb in e] for ea in e]
        s = [-B * ea / (ea + 1) ** 2 for ea in e]
    return e, d, s


def check_near_degenerate():
    """Pair weights of near levels. The backend's fermi_difference (f_b - f_a, used by Line.model_pair_weights and
    the closed forms) against 60-digit values on random levels: occupied, empty and mid-gap pairs split by 1e-13 to
    0.1 Ha, and pairs far apart, at beta 1, 11.6, 40 and 200/Ha, and fermi_slope (-beta f (1 - f)) the same way,
    leaving out values below 1e-300, which double precision cannot hold. Then cycle 1 on Ne/6-31G (HF) at beta = 2/Ha
    with one level of the occupied 2p shell raised by delta: Delta Sigma^(1) at the six lowest Matsubara points and
    P^(1)(0) must change smoothly with delta. The plain difference of two Fermi functions near 1 rounded to zero
    there and lost the confluent term (2.5e-6 in Sigma, 2.7e-5 in P(0) at delta = 1e-12)."""
    ok = True
    rng = np.random.default_rng(1)
    worst = 0.0
    tiny = decimal.Decimal('1e-300')
    for beta in (1.0, 11.6, 40.0, 200.0):
        base = np.concatenate([-rng.uniform(0.3, 3, 6), rng.uniform(0.3, 3, 6), rng.uniform(-0.05, 0.05, 6)])
        x = np.concatenate([base, base + 10.0 ** rng.uniform(-13, -1, len(base)), rng.uniform(-5, 5, 6)])
        _, d_ex, s_ex = exact_fermi(x, beta)
        d, s = fermi_difference(x, beta), fermi_slope(x, beta)
        with decimal.localcontext() as ctx:
            ctx.prec = 60
            pairs = [(d[a, b], d_ex[a][b]) for a, b in itertools.product(range(len(x)), repeat=2)]
            for got, ex in pairs + list(zip(s, s_ex)):
                if abs(ex) > tiny:
                    worst = max(worst, float(abs((decimal.Decimal(float(got)) - ex) / ex)))
    ok &= check(worst < 1e-12, 'fermi_difference and fermi_slope against 60 digits (beta 1 to 200, splits 1e-13 to '
                '0.1 Ha, occupied, empty and mid-gap levels)', f'largest relative error {worst:.1e}')
    st0 = Start.from_system(molecule('Ne 0 0 0', '6-31g'), 'HF')
    beta, p = 2.0, st0.nocc - 1
    z = matsubara_points(st0, beta)

    def at(delta):
        e = st0.e.copy()
        e[p] += delta
        c1 = Cycle1(Start(st0.kind, e, st0.mu, st0.nocc, st0.B, st0.B_hf, st0.spin, st0.name), beta)
        return c1.sigma()(z), c1.P_at(0.0)

    s0, p0 = at(0.0)
    s1, p1 = at(1e-6)
    worst_s = worst_p = 0.0
    for delta in (1e-12, 1e-11, 1e-10):
        s, pp = at(delta)
        worst_s = max(worst_s, np.abs(s - s0 - delta * (s1 - s0) / 1e-6).max())
        worst_p = max(worst_p, np.abs(pp - p0 - delta * (p1 - p0) / 1e-6).max())
    ok &= check(worst_s < 1e-10 and worst_p < 1e-10, 'Ne/6-31G (HF), beta 2: Sigma^(1) and P^(1)(0) smooth in a split '
                'delta = 1e-12 to 1e-10 of the occupied 2p shell', f'beyond the linear change {worst_s:.1e} and '
                f'{worst_p:.1e}')
    return ok


# ----------------------------------------------------------------------------------- Tier 2
def backend(system, kind, beta, m_boson):
    return MatsubaraBackend(system, kind, Numerics(hedin=dict(beta=beta, m_boson=m_boson, m_vertex=1, n_vertex=2,
                                                              n_fermion=16)))


def check_backend_responses(mols):
    from src.SingleReference.HedinCycles.schemes import start_level
    ok = True
    for name, system in mols.items():
        for kind in ('HF', 'H'):
            alg = backend(system, kind, BETA[name], BOSON_GRIDS[0])
            c1 = Cycle1.from_backend(alg)
            G0 = alg.line0
            P = alg.polarizability(G0, alg.solve_vertex(G0, alg.kernel(start_level(alg, kind), G0)))
            M = alg.screen(P)
            lamP, resP = c1.P_poles()
            lamM, resM = c1.M_poles()
            eye = np.eye(c1.start.naux)
            direct = poles = 0.0
            for m in alg.grids.boson_m:
                w = 1j * alg.grids.omega(m)
                direct = max(direct, rel(c1.P_at(w), P.at(m)), rel(c1.M_at(w), M.at(m)))
                if m != 0:
                    poles = max(poles, rel(c1.at_poles(lamP, resP, w), P.at(m)),
                                rel(eye + c1.at_poles(lamM, resM, w), M.at(m)))
            ok &= check(direct < BACKEND_RESPONSE_TOL and poles < BACKEND_RESPONSE_TOL,
                        f'{name} ({kind}), beta {BETA[name]:g}: P^(1) and M^(1) = the backend\'s at all '
                        f'{len(alg.grids.boson_m)} boson points, and their pole forms (Omega != 0)',
                        f'{direct:.1e}, pole forms {poles:.1e}')
    return ok


def check_backend_sigma(mols):
    ok = True
    for name, system in mols.items():
        for kind in ('HF', 'H'):
            sig_err, line_err = [], []
            sig_back, line_back = [], []
            for mb in BOSON_GRIDS:
                alg = backend(system, kind, BETA[name], mb)
                n = np.arange(6)
                if mb == BOSON_GRIDS[0]:
                    c1 = Cycle1.from_backend(alg)
                    sig = c1.sigma()
                    z = fermion_points(alg, n)
                    closed, closed_line = sig(z), c1.line_at(z, sig)
                hist = run_cycles(alg, 'sg_il', kind, 1)
                sig_back.append(backend_delta_sigma(hist, alg, 1, n))
                line_back.append(hist.lines[1].at(n))
                sig_err.append(rel(sig_back[-1], closed))
                line_err.append(rel(line_back[-1], closed_line))
            for what, errs, back, ref in (('Sigma^(1)', sig_err, sig_back, closed),
                                          ('G^(1)', line_err, line_back, closed_line)):
                slopes = rates(errs)
                rich = rel(richardson(back[1], back[2], 3), ref)
                ok &= check(all(RATE_WINDOW[0] < r < RATE_WINDOW[1] for r in slopes) and rich < RICHARDSON_TOL,
                            f'{name} ({kind}), beta {BETA[name]:g}: {what} - the backend\'s falls as m_boson^-3, and '
                            'its Richardson limit vanishes', ', '.join(f'{e:.2e}' for e in errs)
                            + f', rates {slopes[0]:.2f} and {slopes[1]:.2f}, Richardson {rich:.1e}')
    return ok


# ----------------------------------------------------------------------------------- run
def run():
    warnings.simplefilter('ignore')
    t0 = time.time()
    mols = systems()
    cases = {(name, kind): Start.from_system(system, kind) for name, system in mols.items() for kind in ('HF', 'H')}
    ok = True
    for f in (check_casida, check_push_through, check_cancelled_poles, check_contour,
              check_normalization_and_reality):
        print(f.__name__)
        ok &= f(cases)
    for f in (check_spin, check_size_consistency, check_real_axis, check_real_axis_molecules,
              check_real_axis_synthetic, check_near_degenerate):
        print(f.__name__)
        ok &= f()
    for f in (check_sox_limit, check_hartree_start_is_g0w0, check_notes_forms, check_upfolding):
        print(f.__name__)
        ok &= f(cases)
    print('check_backend_responses')
    responses = {name: system for name, system in mols.items() if name != 'hot dimer'}
    ok &= check_backend_responses(dict(responses, **{'LiH/6-31G': molecule('Li 0 0 0; H 0 0 1.6', '6-31g')}))
    print('check_backend_sigma')
    ok &= check_backend_sigma(mols)
    print(f'{time.time() - t0:.1f} s')
    print('ALL PASSED' if ok else 'FAILURES DETECTED')
    return ok


def test_hedin_closed_forms_cycle1():
    assert run()


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
