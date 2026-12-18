"""The screened tadpole T_c of G0W0@HF: the one term of order 1/N_f that G0W0@HF leaves out, as a
correction to its quasiparticle energies and a per-state estimate of their error.

    T_c(p) = <p|W_RPA(0)[dD_lin]|p> = sum_rs (pp|W_RPA(0)|rs) dD_lin_rs

dD_lin is the linearized-GW correlation density of Sigma_c alone on G0, spin-summed: the house's
unrelaxed GW density on the RPA screening (`GW.density_matrix.casida_unrelaxed_blocks`),
whose ov block has no static term on a Hartree-Fock reference,

    dD_ij =  -4 sum_s,c w^s_ic w^s_jc / ((e_i - e_c - O_s)(e_j - e_c - O_s))
    dD_ab =   4 sum_s,k w^s_ka w^s_kb / ((e_k - e_a - O_s)(e_k - e_b - O_s))
    dD_ib =   4 [- sum_s,k w^s_ik w^s_kb / (e_k - e_b - O_s)
                 + sum_s,c w^s_ic w^s_bc / (e_i - e_c - O_s)] / (e_i - e_b)

with w^s_pq = sum_P B_P,pq rho_P,s, rho = B_ov (X + Y), the house's RPA transition amplitudes
(the sqrt 2 of a singlet in the factor 4), O_s the RPA excitation energies, and
W_RPA(0) = v - 4 v (A + B)^-1 v the static RPA-screened Coulomb interaction, held as
W_pq,rs = sum_PQ B_P,pq W_PQ B_Q,rs (`LinearResponse.linear_response.static_screened_coulomb_aux`).
So T_c = v dn, dn = (1 - P0(0) v)^-1 dn_bare: the static Hartree response to the linearized-GW
density, screened by the static RPA. In a large-N_f counting (v -> (2 / N_f) v, N_f = 2 the
molecule) the quasiparticle energy on the HF reference through O(1/N_f) is G0W0@HF's plus T_c
(docs/methods/fci-vertex-split.md, the density side), so T_c moves the quasiparticle energy w to
w + T_c and the ionization energy to IP[G0W0] - T_c. On a Kohn-Sham reference the term of that
order is a different one, and is not built here: such a reference is refused.

Beside T_c the record holds its bare part tc_bare = <p|v[dD_lin]|p> = <p|J[dD_lin]|p>, the
unscreened Hartree-exchange shift hx_bare = <p|(J - K/2)[dD_lin]|p> (what Sigma_x and v_H of the
linearized-GW density matrix add to G0W0@HF to first order), and the G0W0@HF quasiparticle root on
the same RPA spectrum: w = e_p + Sigma^c_pp(w), the sum over poles at eta = 0 solved by the one
root finder (`Solvers.qp_equation.solve_qp_equation_poles`), with its linearized solution.

Everything runs on a three-index factor B_P,pq with sum_P B_P,pq B_P,rs = (pq|rs): the caller's
(`df_coeff`), the fit of a density-fitted mean field (mf.with_df), or, for a small system, the
exact factorization of `Base.pyscf.pyscf_interface.get_density_fitting_coefficients`. The RPA
Casida problem is the house's (`GW.density_matrix.casida_screening`, dense, every state), and
the density is summed over its states in blocks of at most SCREENED_TADPOLE_BLOCK_GB, so no array
of the states times nmo^2 is ever held. A frozen core (ncore) removes the ncore lowest orbitals
from the screening, the density and the self-energy alike, as the FCI split's active space does.
Energies are in Hartree inside and in eV in the record.
"""
import time

import numpy as np
from pyscf import scf

from src.Base.environment_seam import NoEnvironment, environment_of
from src.Base.numerical_flags import collecting, gathered
from src.Base.numerics.constants import (FLOAT64_PER_GB, HARTREE_TO_EV,
                                         QP_WINDOW_Z_MIN, SCREENED_TADPOLE_BLOCK_GB,
                                         SCREENED_TADPOLE_EXACT_FACTOR_GB)
from src.Base.orbital_spaces import occupied_count
from src.Base.pyscf.pyscf_interface import get_density_fitting_coefficients, get_spin_factor
from src.SingleReference.GW.density_matrix import casida_screening
from src.SingleReference.GW.fci_vertex_split import (check_core, default_orbitals, level_members,
                                                     pole_arrays)
from src.SingleReference.LinearResponse.linear_response import static_screened_coulomb_aux
from src.Solvers.qp_equation import quasiparticle_weight, secular, solve_qp_equation_poles


def check_reference(mf):
    """The doubly occupied orbital count of mf; refuses (ValueError) a mean field T_c is not
    defined for here: anything but a converged closed-shell RHF (exact or density-fitted
    integrals), in the gas phase (no solvent, no environment but
    `Base.environment_seam.NoEnvironment`), with an aufbau occupation and at least one virtual
    orbital."""
    if not isinstance(mf, scf.hf.RHF) or isinstance(mf, scf.rohf.ROHF):
        raise ValueError(f'mf = {type(mf).__name__}: the screened tadpole needs a closed-shell RHF')
    if getattr(mf, 'xc', None) is not None:
        raise ValueError(f'mf.xc = {mf.xc!r}: the screened tadpole T_c is the O(1/N_f) term of a '
                         'Hartree-Fock reference; a Kohn-Sham one misses a different term')
    solvent = getattr(mf, 'with_solvent', None)
    if solvent is not None:
        raise ValueError(f'mf.with_solvent = {type(solvent).__name__}: the screened tadpole is for '
                         'an isolated molecule')
    environment = environment_of(mf)
    if not isinstance(environment, NoEnvironment):
        raise ValueError(f'mf.with_screening = {type(environment).__name__}: the screened tadpole '
                         'is for an isolated molecule')
    if not getattr(mf, 'converged', False):
        raise ValueError('mf.converged = False: the screened tadpole needs a converged RHF')
    if mf.mol.spin != 0:
        raise ValueError(f'mf.mol.spin = {int(mf.mol.spin)}: the screened tadpole needs a closed '
                         'shell')
    occ = np.asarray(mf.mo_occ)
    nocc = occupied_count(mf)
    if not (np.all(occ[:nocc] == 2) and np.all(occ[nocc:] == 0)):
        raise ValueError('mf.mo_occ: the screened tadpole needs an aufbau closed-shell occupation '
                         f'(2 for the {nocc} lowest orbitals, 0 above)')
    if nocc == occ.size:
        raise ValueError(f'mf.mo_occ: all {nocc} orbitals occupied; the screened tadpole needs a '
                         'virtual orbital to screen with')
    return nocc


def check_arguments(nocc, ncore, orbitals):
    """orbitals as a list of plain ints (None kept); refuses (ValueError) an ncore outside
    0 <= ncore < nocc and orbitals that are not distinct occupied active orbitals (full-MO
    numbering, ncore <= p < nocc)."""
    if isinstance(ncore, (bool, np.bool_)) or not isinstance(ncore, (int, np.integer)) or not (
            0 <= ncore < nocc):
        raise ValueError(f'ncore = {ncore!r}: an integer with 0 <= ncore < nocc = {nocc}')
    if orbitals is None:
        return None
    given = [orbitals] if isinstance(orbitals, (int, np.integer)) else orbitals
    try:
        given = list(given)
    except TypeError:
        given = []
    if (not given or any(isinstance(p, (bool, np.bool_)) or not isinstance(p, (int, np.integer))
                         for p in given)
            or len(set(int(p) for p in given)) != len(given)
            or any(not ncore <= p < nocc for p in given)):
        raise ValueError(f'orbitals = {orbitals!r}: distinct occupied active orbitals in full-MO '
                         f'numbering, {int(ncore)} <= p < {nocc}')
    return [int(p) for p in given]


def three_index_factor(mf, df_coeff):
    """(B, source): the factor B_P,pq (naux, nmo, nmo) in mf's MO basis and where it came from,
    'given' (df_coeff, checked for its shape), 'with_df' (mf's own fit) or 'exact' (the exact
    factorization of `get_density_fitting_coefficients`, an eigendecomposition of the
    nmo^2 x nmo^2 ERI matrix, refused before it is built where that matrix alone would exceed
    SCREENED_TADPOLE_EXACT_FACTOR_GB)."""
    nmo = int(mf.mo_coeff.shape[1])
    if df_coeff is not None:
        B = np.asarray(df_coeff, dtype=float)
        if B.ndim != 3 or B.shape[1:] != (nmo, nmo):
            raise ValueError(f'df_coeff of shape {B.shape}: a factor (naux, {nmo}, {nmo}) in the '
                             f"mean field's MO basis")
        return np.ascontiguousarray(B), 'given'
    if getattr(mf, 'with_df', None) is not None:
        return get_density_fitting_coefficients(mf.mol, mf, representation='spatial'), 'with_df'
    gb = nmo ** 4 / FLOAT64_PER_GB
    if gb > SCREENED_TADPOLE_EXACT_FACTOR_GB:
        raise ValueError(f'df_coeff = None on exact integrals: the exact factor of {nmo} orbitals '
                         f'decomposes a {gb:.3g} GB ERI matrix, above '
                         f'SCREENED_TADPOLE_EXACT_FACTOR_GB = {SCREENED_TADPOLE_EXACT_FACTOR_GB:g}; '
                         'pass a fitted df_coeff or a density-fitted mean field '
                         '(mf.density_fit(auxbasis=...))')
    return get_density_fitting_coefficients(mf.mol, mf, representation='spatial'), 'exact'


def block_states(nocc, nvirt, nstate, budget_gb=None):
    """RPA states per block of `linearized_gw_density`: the most whose working set,
    (2 nocc nvirt + nocc^2) doubles per state, stays within budget_gb (default
    SCREENED_TADPOLE_BLOCK_GB), at least one and at most nstate."""
    budget = SCREENED_TADPOLE_BLOCK_GB if budget_gb is None else budget_gb
    per_state = 2 * nocc * nvirt + nocc * nocc
    return int(max(1, min(nstate, budget * FLOAT64_PER_GB // per_state)))


def transition_densities(B, nocc, xpy):
    """rho (naux, nstate) = B_ov (X + Y): the RPA states' transition densities in the auxiliary
    basis (X + Y of shape (nocc nvirt, nstate), house normalization, ov pairs i-major), from
    which every amplitude w^s_pq = sum_P B_P,pq rho_P,s is built (as
    `GW.transition_amplitudes.AmplitudeGenerator.rho_a_df`)."""
    naux, n = B.shape[0], B.shape[1]
    return np.ascontiguousarray(B[:, :nocc, nocc:]).reshape(naux, nocc * (n - nocc)) @ xpy


def linearized_gw_density(eps, B, nocc, omega, rho, block=None):
    """The spin-summed linearized-GW correlation density dD (n, n) of Sigma_c alone on G0 (the
    module docstring's dD_lin) from the RPA excitation energies omega (nstate) and transition
    densities rho (`transition_densities`), on the factor B (naux, n, n), summed over the states
    in blocks of `block` (default `block_states`); the virtual-virtual contraction of its ov block
    runs over the auxiliary index in chunks of the same budget. Its trace is 0."""
    eps = np.asarray(eps, dtype=float)
    n, naux = len(eps), B.shape[0]
    nv = n - nocc
    o, v = slice(0, nocc), slice(nocc, n)
    gap = eps[o][:, None] - eps[v][None, :]                        # e_i - e_a
    B_ov = np.ascontiguousarray(B[:, o, v]).reshape(naux, nocc * nv)
    B_oo = np.ascontiguousarray(B[:, o, o]).reshape(naux, nocc * nocc)
    omega = np.asarray(omega, dtype=float)
    nstate = rho.shape[1]
    block = block_states(nocc, nv, nstate) if block is None else int(block)
    oo, vv = np.zeros((nocc, nocc)), np.zeros((nv, nv))
    term1, u = np.zeros((nocc, nv)), np.zeros((naux, nocc * nv))
    for s0 in range(0, nstate, block):
        s1 = min(s0 + block, nstate)
        r = rho[:, s0:s1]
        w_ov = (r.T @ B_ov).reshape(s1 - s0, nocc, nv)            # w^s_ia
        w_oo = (r.T @ B_oo).reshape(s1 - s0, nocc, nocc)          # w^s_ik
        t = w_ov / (gap[None, :, :] - omega[s0:s1, None, None])   # w^s_ia / (e_i - e_a - O_s)
        t_flat = t.reshape(s1 - s0, -1)
        oo -= np.tensordot(t, t, axes=([0, 2], [0, 2]))
        vv += t.reshape(-1, nv).T @ t.reshape(-1, nv)
        term1 -= np.tensordot(w_oo, t, axes=([0, 2], [0, 1]))
        u += r @ t_flat
    u = u.reshape(naux, nocc, nv)
    term2 = np.zeros((nocc, nv))
    chunk = int(max(1, SCREENED_TADPOLE_BLOCK_GB * FLOAT64_PER_GB // (nocc * nv + nv * nv)))
    for p0 in range(0, naux, chunk):
        p1 = min(p0 + chunk, naux)
        term2 += np.matmul(u[p0:p1], B[p0:p1, v, v]).sum(axis=0)
    dD = np.zeros((n, n))
    dD[o, o], dD[v, v] = oo, vv
    dD[o, v] = (term1 + term2) / gap
    dD[v, o] = dD[o, v].T
    # spin-summed as the house's density (`GW.density_matrix.casida_density_blocks`): the restricted
    # amplitudes lack a sqrt(2), restored where they enter squared, and the spatial density sums two
    # identical spin channels, one restricted spin factor each
    return get_spin_factor('restricted') ** 2 * dD


def _g0w0_root(eps, nocc, B, rho, omega, p, label):
    """(w, Z, record) of the G0W0 quasiparticle equation w = e_p + Sigma^c_pp(w) of active orbital
    p on the RPA spectrum (rho = B_ov (X + Y), omega): the root of largest weight
    (`solve_qp_equation_poles`) and the linearized solution, one Newton step from e_p."""
    couplings = np.sqrt(2.0) * (B[:, p, :].T @ rho)              # W^s_pq, (n, nstate)
    num, pol = pole_arrays(eps, nocc, couplings, omega)
    w, z = solve_qp_equation_poles(num, pol, eps[p], label=label)
    f, slope = secular(num, pol, eps[p], eps[p])
    w_lin = eps[p] - f / slope
    rec = {'ip_ev': -w * HARTREE_TO_EV, 'z': z,
           'quasiparticle': quasiparticle_weight(z, QP_WINDOW_Z_MIN),
           'ip_linearized_ev': -w_lin * HARTREE_TO_EV, 'z_linearized': 1.0 / slope}
    return w, z, rec


def screened_tadpole(mf, orbitals=None, ncore=0, df_coeff=None, block=None):
    """The screened tadpole T_c of G0W0@HF for occupied orbitals of a closed-shell RHF, with the
    G0W0@HF root it corrects: a JSON-serializable record (eV) with

    method            'screened_tadpole'
    parameters        ncore, the orbitals (full-MO numbering), the factor's source ('given',
                      'with_df' or 'exact', `three_index_factor`), the RPA states per block
    sizes             nmo, nocc, n_act, n_ov, naux
    reference         the RHF energy (Ha)
    screening         the lowest RPA excitation (eV) and the trace of dD_lin (0 to rounding)
    orbitals          per orbital: its level (the degenerate set holding it), its HF energy,
                      T_c ('tc_ev'), its bare part ('tc_bare_ev'), the unscreened
                      Hartree-exchange shift ('hx_bare_ev'), the G0W0@HF root ('g0w0': IP, Z,
                      quasiparticle, the linearized IP and Z) and the corrected
                      IP[G0W0] - T_c ('ip_g0w0_tc_ev'); a shift s moves the quasiparticle energy
                      w to w + s and so the IP to IP - s
    timings_s         wall seconds of each stage
    numerical_flags   a list of {'flag', 'message'}: the root finder's 'no_root' and 'z_outside'

    orbitals: occupied orbitals ncore <= p < nocc in full-MO numbering (default the HOMO and the
    next lower occupied level outside the HOMO's degenerate set, as the FCI split's
    `default_orbitals`). ncore: the lowest orbitals frozen out of the screening, the density and
    the self-energy. df_coeff: a factor B (naux, nmo, nmo) in mf's MO basis; None takes mf's fit
    (mf.with_df) or, on exact integrals, the exact factor (refused above
    SCREENED_TADPOLE_EXACT_FACTOR_GB). block: RPA states per block of the density (default
    `block_states`). A wrong input is refused before any work (ValueError, `check_reference`,
    `check_arguments`, `fci_vertex_split.check_core`, `three_index_factor`). mf is not changed.
    """
    nocc = check_reference(mf)
    orbitals = check_arguments(nocc, ncore, orbitals)
    ncore = int(ncore)
    eps_all = np.asarray(mf.mo_energy, dtype=float)
    check_core(eps_all, nocc, ncore)
    if block is not None and (isinstance(block, (bool, np.bool_))
                              or not isinstance(block, (int, np.integer)) or block < 1):
        raise ValueError(f'block = {block!r}: a positive integer (None for block_states)')
    clock, flags = {}, []
    t_start = time.perf_counter()
    with collecting(flags):
        t0 = time.perf_counter()
        B_full, source = three_index_factor(mf, df_coeff)
        B = np.ascontiguousarray(B_full[:, ncore:, ncore:]) if ncore else B_full
        del B_full
        eps = eps_all[ncore:].copy()
        m, n, naux = nocc - ncore, len(eps), B.shape[0]
        if orbitals is None:
            orbitals = default_orbitals(eps, m, ncore)
        clock['factor'] = time.perf_counter() - t0

        t0 = time.perf_counter()
        omega, X, Y = casida_screening(eps, m, df_coeff=B, polarizability='RPA')
        omega = np.asarray(omega, dtype=float)
        rho = transition_densities(B, m, np.asarray(X, dtype=float) + np.asarray(Y, dtype=float))
        del X, Y
        clock['casida'] = time.perf_counter() - t0

        t0 = time.perf_counter()
        nblock = block_states(m, n - m, len(omega)) if block is None else int(block)
        dD = linearized_gw_density(eps, B, m, omega, rho, nblock)
        d_aux = B.reshape(naux, n * n) @ dD.ravel()                 # sum_rs B_P,rs dD_rs
        clock['density'] = time.perf_counter() - t0

        t0 = time.perf_counter()
        w_d = np.asarray(static_screened_coulomb_aux(eps, B, m)) @ d_aux
        clock['screening'] = time.perf_counter() - t0

        t0 = time.perf_counter()
        per_orbital = []
        for p_mo in orbitals:
            p = p_mo - ncore
            diag = B[:, p, p]
            tc, tc_bare = float(diag @ w_d), float(diag @ d_aux)
            bp = B[:, p, :]
            k_pp = float(np.sum((bp @ dD) * bp))
            w, _, g0w0 = _g0w0_root(eps, m, B, rho, omega, p, f'G0W0@HF orbital {p_mo}')
            per_orbital.append({
                'orbital': int(p_mo), 'active_orbital': int(p),
                'level': [int(i + ncore) for i in level_members(eps, m, p)],
                'eps_hf_ev': float(eps[p]) * HARTREE_TO_EV,
                'tc_ev': tc * HARTREE_TO_EV, 'tc_bare_ev': tc_bare * HARTREE_TO_EV,
                'hx_bare_ev': (tc_bare - 0.5 * k_pp) * HARTREE_TO_EV,
                'g0w0': g0w0, 'ip_g0w0_tc_ev': -(w + tc) * HARTREE_TO_EV})
        clock['orbitals'] = time.perf_counter() - t0
    clock['total'] = time.perf_counter() - t_start
    return {
        'method': 'screened_tadpole',
        'parameters': {'ncore': ncore, 'orbitals': [int(p) for p in orbitals],
                       'factor': source, 'block_states': nblock},
        'sizes': {'nmo': int(eps_all.size), 'nocc': nocc, 'n_act': n, 'n_ov': m * (n - m),
                  'naux': int(naux)},
        'reference': {'e_hf_ha': float(mf.e_tot)},
        'screening': {'min_omega_ev': float(omega.min()) * HARTREE_TO_EV,
                      'trace_dd_lin': float(np.trace(dD))},
        'orbitals': per_orbital,
        'timings_s': {k: float(v) for k, v in clock.items()},
        'numerical_flags': gathered(flags),
    }
