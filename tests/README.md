# Tests

A test file is a pytest file or a script, as its line in the CI tier lists
(`tools/ci/fast.txt`, `slow.txt`, `heavy.txt`, `triage.txt`) says; every
`test_*.py` is in exactly one of them (`test_conventions.py` checks it). A
script has a `__main__` block and no `test_*` function, so pytest collects
nothing from it and `tools/ci/run_tier.py` runs it as `python tests/<file>`:
it runs its calculations, prints a verdict per check and exits non-zero if any
of them failed. Most pytest files run as a script too:

```bash
python tests/test_adc3.py
```

Read the exit code: a script that prints `FAILURES DETECTED` is telling you
something a green summary line would not. Under pytest, a file whose checks
take the molecule or mean field its `__main__` builds names them `check_*`,
moves the `__main__` body into `run()`, and has one argument-free `test_*`
that asserts `run()`; a `test_*` function never takes an argument no fixture
supplies and never returns its verdict. `test_conventions.py` fails on either,
and `conftest.py` makes pytest's warning about a returned value an error.

`test_imports.py` is the cheap one to run first: it imports every module under
`src/` in about a second and separates a missing `src.` module from a missing
optional third-party one.

## What covers what

| area | tests |
|---|---|
| imports, constants, interfaces; the gradient layer below the property layer; module paths named in comments and docstrings | `test_imports`, `test_constants_registry`, `test_base`, `test_layering`, `test_text_names_resolve` |
| a numerical fallback warns with its own class and leaves a named flag | `test_numerical_flags` |
| thread and memory policy | `test_blas_single_threaded`, `test_allocation_memory`, `test_processes` |
| basis sets read from CP2K | `test_cp2k_basis` |
| a per-element or per-atom basis on the photophysics route: the map and its atom labels, each key's auxiliary sets and grid row, a grid level on a map, the stamps and resume refusals, a uniform map bitwise the plain name and a per-atom map bitwise its per-element map, the S1 force of a hybrid basis against its energy | `test_hybrid_basis` |
| the shared symmetric Davidson | `test_davidson_symmetric` |
| active-space solvers: FCI, the determinant basis and DMRG on one interface; CCSDT and CCSDTQ against FCI, on a downfolded Hamiltonian and on a vertex without real-orbital symmetry, and their refusals | `test_active_space_solver`, `test_active_space_cc`, `test_qdpt_perturbative` |
| ADC solvers | `test_adc3`, `test_adc3_restricted`, `test_adc2x_df`, `test_adc3_df_memory_fix`, `test_spin_adapt`, `test_screened_adc2x`, `test_downfolded_seeds`, `test_unrestricted_neon`, `test_bn_unrestricted_excitations` |
| Epstein–Nesbet and static corrections | `test_uhf_static_correction_df`, `test_uhf_ccsd_static_correction`, `test_amplitudes_consistency` |
| coupled cluster | `test_restricted_ccsdt`, `test_ccsdt_lambda`, `test_ccsdt_density_matrix`, `test_eom_ccsdt`, `test_cc_polarizability` |
| MPn densities and Laplace | `test_mp2_density_matrix`, `test_mp3_density_matrix`, `test_mp2_density_df`, `test_mp3_density_df`, `test_mpn_density_restricted`, `test_mpn_density_unrestricted`, `test_mp4_laplace_restricted`, `test_density_matrix_small` |
| response derivatives (finite field) | `test_mp3_finite_field`, `test_uhf_mp2_relaxed_finite_field` |
| GW self-energy and QP equation | `test_self_energy_formulas`, `test_unrestricted_psd_triplets`, `test_unrestricted_spin_flip_open_shell`, `test_tdhf_vertex_is_bare`, `test_self_energy_diagonal_batch`, `test_self_energy_mode_matrix`, `test_analytical_continuation`, `test_aaa_fit`, `test_construct_4d_w_rpa`, `test_rpa_correlation_energy`, `test_static_exchange_reuse` |
| eigenvalue self-consistency | `test_evgw` |
| the screened tadpole T_c of G0W0@HF, the O(1/N_f) term it leaves out: T_c, its bare part and the G0W0@HF IP = the FCI split's ADA panel records (He and H2 in cc-pVDZ and cc-pVTZ, HF/6-31G with a frozen core); the factor route = the split's four-index formulas, the unscreened Hartree-exchange shift included; the linearized-GW density = the house's unrelaxed GW density in any blocks of states; the G0W0 root = `calc_qp_energy`'s; a fitted factor within the RI error, and mf.with_df the same to the bit; the refusals, the mean field untouched | `test_screened_tadpole` |
| the closed-shell parquet driver against Quack's Fortran (its numbers recorded): FLEX TDA and RPA, osPA with and without two-body DIIS, evPA by Quack's Newton (a helper of the tests) and linearized, the SRG and the eta-broadened qsPA, on water and ammonia 6-31G | `test_parquet_restricted_vs_quack` |
| the same, the long runs: evPA with one-body DIIS and linearized at s_1b 50 and 1e8, qsPA to convergence (TDA and full BSEs, the front door's own orthogonalizer) | `test_parquet_restricted_vs_quack_slow` (slow) |
| the spin-orbital parquet driver against Quack's G_evParquet and G_qsParquet (numbers recorded): FLEX, osPA, the linearized evPA and qsPA on water, ammonia and the OH radical (its qsPA on a UHF whose pi hole is pinned on one axis) | `test_parquet_so_vs_quack` |
| the same, the long runs: evPA without DIIS, qsPA to convergence with one-body and two-body DIIS | `test_parquet_so_vs_quack_slow` (slow) |
| the parquet drivers with one occupied or one virtual orbital: the H atom (the proper UHF), H/STO-3G and H2^- against Quack; He, H2 and water cut to six orbitals in the closed-shell driver against G_evParquet and the spin-orbital driver | `test_parquet_small_systems` |
| the closed-shell parquet driver is the spin-orbital one spin-adapted: the spectra, the EcRPA, FLEX and osPA energies and the first linearized evPA iterations at s_1b 1e8, the self-energies' split at s_1b 50 | `test_parquet_spin_adaptation` |
| the parquet quasiparticle equation: the default is the house's find_qp_root, once per orbital solved; a scan of the package's source for the shapes of a root search of its own (loops that can end early or test a magnitude, beyond the parquet iterations, one lookup and the input checks; call cycles; scipy.optimize, run-time imports and house imports not listed) finds none, which shows those shapes absent, not that no search exists (the test names some shapes it misses; others pass it too); a qp_solver function is called as its contract says, in evPA with each iteration's self-energy, and kept; the finder against Quack's Newton, the flags of each route, 'linearized' as eQPlin and Quack's, the root followed from one evPA iteration to the next and a flipped branch reported | `test_parquet_qp_solver` |
| the same, the long runs: evPA to convergence on both routes, the spin-orbital osPA's flags on both routes | `test_parquet_qp_solver_slow` (slow) |
| every named flag of the parquet drivers raised on its event, warned with its class, in result.numerical_flags | `test_parquet_flags` |
| the parquet DIIS against Quack's DIIS_extrapolation: weights and iterates, the history past its size, newest first, NaN, an exactly singular system, size 1 | `test_parquet_diis` |
| every wrong input of the parquet drivers refused: options and references before any work, a vertex hook's outputs as each vertex comes back (the first at the first two-body iteration, before any damping or DIIS), a qp_solver function's at the first one-body step | `test_parquet_refusals` |
| the parquet vertex hook (Quack's vertex through it is the default run, a cached vertex only read, a NaN no kernel reads kept and flagged, the recorded two-body rcond that of the damped errors) and the vertex damping (the defaults, Quack's mixing to the bit, damping 0.4 against Quack) | `test_parquet_vertex_hook` |
| the frequency-averaged parquet vertices: each window's weight against quadrature (the imaginary windows by the Matsubara integral of their weight, the SRG as the principal-value average of its Dawson weight), odd, the bare pole far out, rule H and its roots, the zero-mode taper; the builders of both drivers against an einsum pole sum, 'srg' the static vertex to the bit, a narrow window the static vertex at a huge s_2b; osPA, evPA and qsPA with averaged vertices, the two drivers on a closed shell, one builder for both drivers, H/STO-3G's spin flip forced to zero the same run to the bit with its eh vertex zero and LiH's zero triplet the same energies to rounding; extreme widths and denominators, 'srg' the default's expression at every input; the options record and the refusals | `test_parquet_averaged_vertex` |
| the parquet vertex hook per insertion (a builder with per_insertion = True, the eh vertex crossed into the eh kernel and into the pp kernel, its direct and swapped terms there one tensor, the pp vertex into the eh kernel, each role its own tensor): the static vertex in every role is the default run to the bit without two-body DIIS (osPA under the TDA and full, evPA, qsPA, both drivers) and to rounding with it (closed-shell osPA, evPA and qsPA, spin-orbital osPA), the DIIS weighing an eh vertex's two tensors a half each, each role reaching its own kernels alone, each role its window's vertex and all roles alike `averaged_vertex_builder`'s run, Kauch's transverse window at the iteration's gap converging away from the static and the all-roles runs (closed shell) and the spin-orbital qsPA beside the closed-shell one, the two drivers agreeing with each role windowed, eps and nO handed over, the hook's refusals and flags per role and insertion_vertex_builder's refusals, a functools.partial taking its function's protocol, the spin-orbital two-body loop refusing a state of the other protocol, the memory of the six tensors (three over spin orbitals) | `test_parquet_insertions` |
| the spin-orbital parquet layout: qsPA's spin labels, an RHF's alpha/beta pairs degenerate to the bit through evPA, qsPA on the mean field's own core Hamiltonian | `test_parquet_so_layout` |
| the two parquet drivers' result, options and history layout: qsPA's orbitals and AO self-energy, a UHF's and a GHF's spin and orbital labels | `test_parquet_result_layout` |
| the parquet drivers' blocked contractions, integral set-up, qsPA's dsyev and empty pp branches, no B block under the TDA, the self-energy functions mapped to Quack's routines, the SRG static self-energy on one worker | `test_parquet_internals` |
| the parquet drivers' traced memory peaks, with and without two-body DIIS | `test_parquet_memory` |
| imaginary axis and time | `test_imaginary_axis_gw`, `test_imaginary_axis_gw_dft`, `test_mpi_grid_distribution`, `test_screening_frequency_grid` |
| grids | `test_grids`, `test_minimax_tau_grid`, `test_time_frequency_grid`, `test_matsubara_ir` |
| ISDF factorization | `test_frame_sign_convention`, `test_grid_radii_optimizer`, `test_isdf_fit_timings`, `test_separable_factors_grid_keywords`, `test_isdf_grid_keywords`, `test_metric_root_cache`, `test_isdf_one_grid_call`, `test_isdf_refuses_cartesian`, `test_ao_product_fit` |
| BSE | `test_davidson_casida`, `test_davidson_isdf_bse`, `test_davidson_benzene_bse`, `test_bse_df_driver`, `test_bse_screening_energies`, `test_davidson_triplet`, `test_casida_normalization`, `test_davidson_residual_floor`, `test_davidson_small_pair_space`, `test_casida_subspace_eigen`, `test_davidson_timings`, `test_davidson_preconditioner`, `test_probe_after_davidson`, `test_davidson_trial_space`, `test_davidson_force_policy`, `test_davidson_one_body_lockstep`, `test_qp_hamiltonian_group_span`, `test_qp_hamiltonian_large_group`, `test_bse_force_residual_tolerance`, `test_davidson_warm_start` |
| BSE(2), the second-order kernel of van Hoegaerden and Foerster: the tiled DF kernel against its dense table, the paper Fortran's roots, the dBSE(2) step, QuAcK on the same input, the kernel without its ring terms (`rings=False`) against the dense table and the explicit ring sum, W0 in the first order without them (`first_order='screened', rings=False`) | `test_second_order_bse` |
| the quasiparticle sequences feeding BSE(2) (AMS's cycles and graphical root rule): the rule on model self-energies, the cycles against `calc_qp_energy`, the paper's AMS root lists on H2O/aug-cc-pVTZ, `second_order_bse` on a named sequence, also with the TDA in its final BSE(2) only (`qp_tda=False`) | `test_second_order_qp` |
| the soft-mode split of a closed shell's TDHF triplet instability and the PSD self-energies on its levels: the split's identities (the house Casida root at the harmonic level, mu / M = Omega^2, V''(0) = mu, the solvers on a harmonic V), the harmonic swap = PSD2@TDHF and model=None = `calc_qp_energy`, H2/cc-pVDZ through the instability against FCI, N2, H2CO, ethylene, O3 and H2O against recorded EOM-CCSD, the refusals and flags; the relaxed path (path='relaxed'): its harmonic limit (straight on the quadratic model, V''(0) = mu and M(0) = M), the variable-mass solver against `collective_levels`, H2/STO-3G relaxed = straight, V_relaxed <= V_straight (and below it at mid-path) and twisted ethylene against recorded spin-flip EOM-CCSD, O3's held soft modes, the constrained saddles of H2CO and N2 found and their modes held (N2 on its symmetric branch), the 14 small systems' relaxed levels against their record with closed paths and a true minimum (dense constrained Hessian) for H2CO and O3, its refusals and flags, and a turning point of Q (butadiene/STO-3G, two soft modes: frozen and open without the continuation, a failed continuation leaving the frozen records as they were, the holds carrying no force, continued in arc length to closed paths, minima across them on their slices, at their recorded levels); the generator-coordinate model (model='gcm'): its closed-form kernels against a generic non-orthogonal evaluation, H2/STO-3G = FCI, H2/cc-pVDZ = the two-orbital CI and against FCI, the grid, the Peierls-Yoccoz small-amplitude limit, N2, H2CO, H2O, ethylene and O3 against the audited prototype and EOM-CCSD, its refusals and flags; ethylene's twist and C=C stretch, butadiene and benzene; the polyenes, O3 and the stretch against live (spin-flip) EOM-CCSD | `test_soft_mode_triplet`, `test_soft_mode_triplet_slow` (slow), `test_soft_mode_triplet_full` (heavy, on a cluster) |
| the soft-mode split's relaxed path and generator-coordinate model on the larger cases, beside the straight path: butadiene, benzene, hexatriene, octatetraene, O3 and ethylene's twist and C=C stretch, every level finite, every relaxed path a closed constrained minimum through its antipode, and the relaxed path's mean absolute error against the recorded (spin-flip) EOM-CCSD below the straight path's; BF in aug-cc-pVDZ and aug-cc-pVTZ: the relaxed path a minimum (dense constrained Hessian) below the straight one, and its TDHF harmonic limit (a check of the RHF and the split), and the PSD2/4/7/9 HOMO with the plain TDHF triplets and with each variant, with G0W0@HF and Sigma_TDHF@L_TDHF as controls, printed against CIPSI | `test_soft_mode_variants_full` (heavy, on a cluster) |
| the soft-mode split's sign-aware (Krein) extension to excited (non-aufbau) closed-shell references (`reference='excited'`) and its singlet block (`soft_mode_singlets`): the singlet matrices against the house builder, the aufbau limit (`krein_split` = `soft_split` to the bit, `reference='excited'` = the default, the singlet harmonic level = the house Casida root), the split of H2/6-31G sigma_u^2 (mu / M = Omega^2, the regular modes and the harmonic soft pole against the dense RPA, the signs of M and mu along R), the singlet path and its GCM kernels against a generic non-orthogonal evaluation, H2 sigma_u^2's singlet symmetry breaking (1.2 to 3.0 A) and short-bond triplet (0.2 to 0.34 A) against FCI with the GCM = the two-orbital CI, a maximum-overlap reference, the aufbau singlet block against FCI, the refusals (by class and message) and the flags, a degenerate soft pair with A - B indefinite (N2/6-31G's 3sigma_g^2 -> 3sigma_u^2 singlet: every mode an eigenvector, one mass and one level for the pair), and the reference of a negative mass in a multi-pair GCM picked by overlap (LiH/6-31G 1s^2 1pi_x^2: a de-excitation, the same at every overlap cut), and of a positive mass on an indefinite block (H4/6-31G excited closed shells: the even state of largest overlap over a near-null bottom, the first transition above the kept state) with the near-tie flag | `test_soft_mode_excited` |
| the two-mode generator-coordinate model of a Krein collision in the sign-aware soft-mode split (`collisions='gcm'`): no change without a collision (`krein_pairs` = `krein_split` to the bit), the plane of a quartet and of Krein neighbours, the collision kernels against exact two-electron vectors (orthogonal determinants included) and the generic non-orthogonal rules (two and five occupied orbitals), one occupied orbital = the CI in {u, v_1, v_2} with the plane's TDA roots as its odd levels, H2/6-31G sigma_u^2 around its collision windows (rows 0.755 to 0.775 A and 0.94 to 1.015 A; windows 0.7625 to 0.77 and 0.945 to 1.01 A) against FCI with real poles where TDHF is complex, smooth through the triplet window, the reference picked by overlap and its flag, linear H4 (two occupied; FCI over all its states, the soft mode's krein_gap without the colliding pair), the poles, the refusals and the flags, and the pairing rule next to a degenerate set and for three near-colliding modes (mutual nearest neighbours; synthetic blocks) | `test_soft_mode_collisions` |
| the open-shell soft-mode split (`soft_mode_open_shell`, `noci_levels`): the UHF spin-conserving block against pyscf's TDHF and a closed shell's blocks against its triplet and singlet, a maximum-overlap core hole reordered, the open-shell kernels against exact Fock-space vectors of GHF determinants and the per-spin active space against the complete basis, the collinear and non-collinear paths (V''(0) = mu, D'(0) = 1, a closed shell's triplet path), the closed-shell limit (= `soft_mode_triplets`, 1D and GCM), the spin rotation taken out of the spin-flip block (its zero mode, the reduced spectrum, the RPA equations, the harmonic pole against the dense RPA), He2+/cc-pVDZ's hole localization against FCI (1D, GCM, and the non-orthogonal CI of its localized solutions), He2+/STO-3G's single-spin GCM equal to FCI on its exact span (no few-states flag), square and rectangular H4/6-31G's spin-flip Krein quartet against FCI with collisions='gcm' (no flag but on the stretched square), the refusals (by class and, where a late refusal would hide behind another, message; the spin-flip block with n_alpha = n_beta before any Fock build; the non-orthogonal CI over two bases with the same AO labels, before any work) and the flags, and a complex instability of a ground-state determinant flagged (O2/STO-3G's default triplet UHF) | `test_soft_mode_open_shell` |
| the open-shell soft-mode split on the paper's own open shells (Burth, Kitsaras and Loos): cyclobutadiene's high-spin triplet in cc-pVTZ (its SF-TDA-RPAx energies and its complex SF-RPAx quartet and real roots reproduced, the default's refusal, the two-mode GCM's real levels printed against EOM-SF-CCSD(fT)), N2+ 1s holes in aug-cc-pCVTZ (assembled as cc-pCVTZ plus aug-cc-pVTZ's diffuse shells; Delta-UHF of the localized and symmetric holes, the localized blocks real and the symmetric spin-flip block complex, the NOCI of the hole on either atom against Delta-CVS-FCI) and BF+ F1s (the first solution's complex spin-conserving block, the second reached along its CVS Hessian, real in that block and unstable toward GHF) | `test_soft_mode_open_shell_full` (heavy, on a cluster) |
| the Hedin cycles in zero dimensions (`HedinCycles`): the shared cycle loop on the 0-D backend and the talk's closed-form maps (`hedin_zero_d_oracle`) against the theory repository's reference values (`data/hedin_cycles_reference_values.json`): every count at loop weight 1 (v^1..v^8, cycles 1-5, both starts, all four schemes, the exact rows), the counts as polynomials in the loop weight, kappa^(n) of the loop and of the oracle for the 0-D boson and the Rossi-Werner fermions at two couplings each to 1e-12 (cycles 1-6), the reference's own columns and exact models (the boson through scipy's erfcx), the loop against the oracle exactly in fractions, the two double-counting traps (241 and 27, read from the reference), cycle-based Gamma/W = cycle-based I/L, SG-Gamma/W without its lag = SG-I/L, the SG identities against the BSE with the kernel along the map (L^(n) and the Sigma^(n) closed on it, and Gamma^(n)), cycle 1 the same in every scheme with its closed form at three loop weights, the cycle-2 difference of the SG schemes, the exactness orders and the order of the counts, the refusals | `test_hedin_cycles_zero_d` |
| the Hedin cycles on the Matsubara axis (`HedinCycles.matsubara`, milestone 2): cycle 1 against the house GW pole sums on the diagonal of Sigma (G0W0 on the Hartree levels, Sigma_TDHF@L_TDHF on the HF levels) for the Hubbard dimer and H2/STO-3G, converging with the grids, cycle 1 the same in all four schemes to rounding, the refusals (the gapless one-electron Hartree start, an unknown w_order, a start other than the backend's, a bad hedin section or Grids), the derivative along the map against finite differences and gauge covariance, SG cycle 2 (the difference of the two SG schemes, the lag identity from both starts with W(4,1), the printed W(1,4) breaking it where P^(2) is not symmetric), the kernels at fixed form on the cycle-1 line against finite differences (static directions and directions on the vertex box, both routes and starts), cycle 2 of the cycle-based schemes (Gamma/W equal to I/L), w_order changing neither the cycle-1 tangents nor the kernels, the default temperature and grids, beta_gap and box_span (the temperature in units of the gap, the box in units of the span of the start's levels, the benchmark's rule, on the dimer and on He/cc-pVDZ, whose span is not its gap) and the flag 'hedin_bse_not_converged' in the history, the triangles at Omega != 0 against brute-force sums, and the start line from the reference mean field (N2/STO-3G's HF start equal to the RHF's levels in both spin forms, a reference with wrong levels flagged 'hedin_start_off_reference' in the backend and the history) | `test_hedin_cycles_matsubara` |
| the Hedin cycles on H2/STO-3G (TEST_PLAN Tier 1 on a molecule): the tangents along the map exact against finite differences and gauge covariance, the SG cycle-2 difference and the lag identity from both starts (with W(4,1), the printed W(1,4) breaking it), the kernels at fixed form against finite differences, cycle-based Gamma/W equal to I/L | `test_hedin_cycles_h2` |
| the Hedin cycles' SG shortcut against the BSE with the kernel along the map (TEST_PLAN Tier 1 beyond 0-D): on the dimer the I/L BSE (which reduces at cycle 2 to the start's BSE) and the Gamma/W vertex BSE of SG-Gamma/W without its lag, solved by nested GMRES (the kernel's J^-1 by its own GMRES), on H2/STO-3G the reduced I/L form | `test_hedin_cycles_explicit_bse` |
| the Hedin cycles on the half-filled Hubbard dimer (`HedinCycles.matsubara`, TEST_PLAN Tier 4): the error of cycles 1 and 2 against exact diagonalization scaling as each scheme's first wrong order (G0W0 U^2 from (H), U^3 from (HF), SG-I/L U^4 from both starts, SG-Gamma/W U^3 from (H) and U^4 from (HF)), the coefficients where the dimer report's large box is converged, the SG schemes exact through each cycle's order off half filling, and cycle 2 of every scheme past the RHF triplet instability (asserted crossed) and at large U | `test_hedin_cycles_dimer` |
| the cycle-based schemes on the half-filled Hubbard dimer (slow): cycle 2 of cycle-based Gamma/W with the kernel at fixed form against exact diagonalization, U^3 from (H) and U^4 from (HF), with no GMRES stopped short, and the dimer report's kernel K[G^(1), W[h]] built from the algebra against its large-box coefficient | `test_hedin_cycles_dimer_full` |
| the Hedin cycles' Tier 2 on small molecules (TEST_PLAN Tier 2): the interaction scaled, v -> lambda v at lambda = 0.1, 0.05 and 0.025 with the start rerun, successive cycles apart as lambda^n from (H) and lambda^(n+1) from (HF), read from the slope extrapolated to lambda -> 0, and cycle 2 of two schemes apart as lambda^3 from (H) and lambda^4 from (HF), read from the slope between 0.05 and 0.025 (He's (HF) SG difference reported), the norm over the orbitals of one spin block in spatial orbitals, on H2/STO-3G (the four schemes), H2/6-31G and He/cc-pVDZ (the SG schemes), with no numerical flag. Cycle 3 of the SG schemes on H2/STO-3G at lambda = 0.05, 0.025 and 0.0125: Sigma^(3) - Sigma^(2) as lambda^3 from (H) and lambda^4 from (HF), and the two schemes apart at cycle 3 as lambda^4 and lambda^5 | `test_hedin_cycles_tier2` |
| the Hedin cycles on two-electron molecules against exact diagonalization (slow, TEST_PLAN Tier 5 read as the dimer's Tier 4): the error of [G^(n)]^-1 at v -> lambda v scaling as the cycle's first wrong order, lambda^2 and lambda^3 for cycles 1 and 2 from (H), lambda^3 and lambda^4 from (HF), on H2/STO-3G (cycle-based Gamma/W included) and H2/6-31G at the default box, He/cc-pVDZ on a box of 8 at beta = 30, cycle 2 from (HF) on H2/STO-3G with the error extrapolated to an infinite transfer box (the box's cut is a lambda^3 error) and the box's exponent asserted | `test_hedin_cycles_two_electrons` |
| the Hedin cycles on one-electron systems from (HF) (TEST_PLAN Tier 5): the exact [G]^-1 equal to the start's in the occupied row and column, (asserted below 1e-12, measured 1.4e-16), cycle 1 free of self-screening (the cut of the boson grid falling as its cube to a limit below 1 % of its value at 128, measured 8e-4 and 1.5e-4), the cycle-2 self-screening of SG-I/L and SG-Gamma/W on three boxes reported, and SG-I/L - SG-Gamma/W = -G^(1) (W^(1) - W^(2)) Gamma^(2) on every box, on H/6-31G and H2+/STO-3G | `test_hedin_cycles_one_electron` |
| the Hedin cycles' size consistency (TEST_PLAN Tier 5): two H2/STO-3G 50 bohr apart against one, nothing between the molecules, each molecule's [G^(n)]^-1 the single molecule's after the Hartree potential of the other's density change (SG-I/L every cycle, SG-Gamma/W cycles 0 and 1, both starts), the excess charge of the Dyson lines and the 1/R^2 term of SG-Gamma/W's cycle-2 screening reported, and the charge the bubbles induce (the start's none, SG-Gamma/W's cycle 2 some) | `test_hedin_cycles_size_consistency` |
| the Hedin cycles' per-cycle diagnostics (TEST_PLAN section 8): one dict per line with its keys, empty from the 0-D backend, both start BSEs from both starts (and the triplet channel in spatial orbitals) against min |eig(1 - K chi(0))| and the smallest real eigenvalue (start_bse_lowest) from the integrals and levels alone, the signed value negative on the Hubbard dimer's RHF triplet beyond U = 2t where the modulus is not, dyson_min against 1 / max ||G^(n) [G^(0)]^-1|| from the lines, screening_min against the rebuilt P^(2), the Hartree-feedback factor, the excess charge and the bubble charge on H2/STO-3G, and the thermal flag 'hedin_line_near_mu' at beta = 20 and not at the default beta | `test_hedin_cycles_diagnostics` |
| the Hedin cycles' Hartree term on the linearized density (run_cycles hartree='linearized'): the density holds the electron count where the cycle-1 line does not, two H2 50 bohr apart give one H2's cycle 2 without correction, cycle 2 from (H) exact through v^2 against exact diagonalization, the option changing cycle 2 at lambda^3 from (H) and lambda^5 from (HF) and cycle 1 not at all (its Hartree term the start's in both runs), the refusals, and other_hartree (cycle 2 with the other Hartree source from one run) against a second run both ways for every scheme and start, its numerical flags those of its own Dyson line in a list of its own, with its refusals | `test_hedin_cycles_hartree_option` |
| the Hedin cycles on a frozen-core active space (from_pyscf ncore, milestone 4): H2O/6-31G with ncore = 1 against GW.fci_vertex_split's active Hamiltonian, the HF start reproducing the active levels in both spin forms, cycle 1 on LiH/STO-3G with ncore = 1 against the house pole sums, the refusals (an ncore that is not a non-negative integer, at the occupied orbitals, splitting a degenerate level, or without occupations, and a density-fitted mean field) | `test_hedin_cycles_active_space` |
| the Hedin cycles' screening on the linearized line (run_cycles screening='linearized', SG-Gamma/W, milestone 4): the linearized line's density response against f(0) + f'(0) of the bubble on the Dyson line with eps dSigma, the net charge of the screening's response from (H) at a box of 32 falling below a tenth of the Dyson line's (from (HF) unchanged, a first-order leak of the linearized line itself), P_lin - P^(2) scaling as lambda^2 from (H) and lambda^4 from (HF) and Sigma^(2) changing at lambda^4 and lambda^6, other_hartree keeping the screening, the refusals | `test_hedin_cycles_screening_option` |
| the Hedin cycles' speed-ups (milestone 4): the tangent engine's contractions as matrix products (sandwich, the pair operator) against einsum, leading_factors keeping the integrals' leading eigen-directions (H2O/6-31G, 77 to 53 factors at 1e-4), Numerics.hedin.factor_cut on the responses only (He/cc-pVDZ: the start and Sigma^(0) bitwise those without the cut, cycle 1 the same through both routes, the lag gap unmoved), the transfers over two workers (n_workers = 2) bitwise the serial runs of SG-Gamma/W, SG-I/L and the cycle-based kernel at fixed form at one BLAS thread, as forked processes and as threads where fork is taken away, a transfer that raises in a forked worker (a RuntimeError with the worker's traceback naming its transfers, BLAS restored), transfer_workers (capped by the CPUs this process may run on and the transfers, 1 with a warning where the memory holds one), the refusals (check_memory's message naming its three parts), the transfers -m filled from +m by time reversal against the full box case by case (every SG tangent, some of each cycle-based run, both starts, w_order '1,4', spin orbitals) with a complex direction computed in full and a complex one-body part or complex factors refused, a transfer in several blocks of boson frequencies against one block, the memory model's block the engine's own and the eigenbasis transforms skipped where a line's eigenvectors are the identity | `test_hedin_cycles_speedups` |
| the Hedin cycles' cycle 3 (milestone 5), stage A: the tangents of a self-energy (both routes) and of a polarizability built on a fixed vertex with a part on the vertex box (cycle 2's Gamma^(2) and X^(2)), Kernel.apply at Omega = 0 on the asymmetric dimer's G^(1) against central finite differences for a static and a box direction, from both starts, and the transfers -m filled from +m against those computed in full. Stage B: square_weights and tail_divided against brute-force and finite sums (and the square and triangle weights of two occupied levels 1e-6 Ha apart, and the Fermi divided differences of orders 1 to 3 against 60-digit ones over 3000 configurations and at the cluster series' worst geometry), SecondTangents (the second-order tangent along the map) at O = 0 against fourth-order central differences of cycle 2's along_map on a shifted start line along a complex Hermitian direction (both SG schemes, both starts, the dimer and H2/STO-3G), and at O != 0 the second derivative's symmetry in its two directions, box and static parts, to rounding for both SG schemes. Stage C, cycle 3 of the SG schemes: the tangent of Sigma^(2) at O = 0 against fourth-order central differences of cycles 1 and 2 rerun on a shifted start line (SG-I/L, SG-Gamma/W with and without its lag, the vertex box covering the fermion grid), cycle 3's along_map with the transfers -m filled from +m against the one computed in full (the mirror taken), SG-Gamma/W without its lag against SG-I/L at cycle 3 (to the transfer box's truncation), the refusals of cycle 4 and of the SG schemes' linearized options at cycle 3 by their own messages (the cycle-based schemes' Hartree option at cycle 3 allowed), the three-cycle memory model (second_order_bytes 0.72 GB and the cycle-based inner BSE's 0.49 GB on H2/6-31G, refusals by them, a refused run leaving the model at two cycles), and the tails where a perturbed coupling's known range ends at w = 0 (end_tails' cases, the one-sided tail weights against the two-sided ones and finite sums, SG-Gamma/W and cycle-based Gamma/W at cycle 3 with the transfer box over the whole boson grid completing with finite self-energies) | `test_hedin_cycles_cycle3` |
| the Hedin cycles' cycle 3 of the cycle-based schemes (milestone 5, stage D): GeneralSecondTangents (the second derivative of the cycle-1 level at fixed form on a line with a frequency-dependent self-energy, directions with box parts) at O = 0 against fourth-order central differences of K1.apply on a shifted line (the Gamma/W route from both starts, the I/L route from (HF), a complex Hermitian static direction and a box direction) and its symmetry at O != 0 (box and static parts, both routes), the cycle-3 kernel K2 (the inner GMRES R4 and R5) at Omega = 0 against fourth-order central differences of S2 (the Gamma/W route from both starts, the I/L route from (HF)), its transfers -m filled from +m against those computed in full (the mirror taken), two forked workers against one, bitwise, with BLAS at one thread and no worker forking again, cycle-based Gamma/W against cycle-based I/L at cycle 3 (to the box's truncation), and Tangents._shifted_apply at O = 1 against K.apply on the direction placed at w + O | `test_hedin_cycles_cycle3_kernels` |
| the Hedin cycles against BSE(2)@HF at kernel level (milestone 6, TEST_PLAN section 7): the particle-hole projection of the second-order kernel from (HF) (the derivative of cycle 1 from (HF) with bare legs) at the transfers m = 0, 1, 2 against SecondOrderKernel's dynamic A(2)(+-i Omega_m) and B(2) (rule 'v'), its error falling as M^-3 in the grids and the Richardson step within 1e-5 of the kernel (H2/6-31G on the HF line and a scissor-shifted one, H2O/STO-3G with the O 1s frozen, the triplet in spin orbitals within 5e-4), the TDHF part against A(1) - Delta and B(1), the spin-orbital singlet against the spatial one (both on one RHF run), and both cycle-based schemes' cycle-2 kernels from (HF) minus the second-order kernel scaling as lambda^3 | `test_hedin_cycles_bse2` |
| the Hedin cycles' density responses chi^(n)(i Omega_m) (milestone 6, stage A, MatsubaraBackend.density_response): cycle 1 of every scheme against the Casida forms of TDHF and the RPA (H2/STO-3G and H2/6-31G, both starts), SG-I/L's chi^(2) and chi^(3) from the cycles' tangents against the tangent engine's line tangents, other_hartree's chi^(2) equal to its run's, the refusals, the identities at lambda = 1 (SG-Gamma/W without its lag = SG-I/L, cycle-based Gamma/W = cycle-based I/L, to their truncations, the SG pair's gap falling with the box), and Tier 2: chi^(n) - chi^(n-1) as lambda^(n-1) from (H) and lambda^n from (HF), the schemes' differences at cycle 2 as lambda^2 and lambda^3 | `test_hedin_cycles_responses` |
| the Hedin cycles' excitation energies (milestone 6, stage B, HedinCycles.matsubara.excitations): the poles of one set-valued AAA fit of the diagonal of chi^(n)(i Omega_m), cycle 1 on both routes (SG-I/L and SG-Gamma/W, the latter's fit at the former's support count) against the Casida roots and strengths of TDHF and the RPA (H2/6-31G, H2O/STO-3G with the O 1s frozen, both starts, no flag), MgO/6-31G from (HF) (a degenerate pair of imaginary modes from A - B: 'hedin_exc_sign' above gamma alone, chi(0) without a positive eigenvalue, the imaginary mode and the lowest real excitation against Casida's), every flag on synthetic responses (soft, negative weight, complex with its damping, unstable on a quasi-continuum, the sign test below and above gamma) and the refusals, and cycle 2 on H2/6-31G from (HF): SG-I/L's lowest excitation TDHF's within its move, SG-Gamma/W's shifted by more than ten times its move, the same from (H) reported | `test_hedin_cycles_excitations` |
| the Hedin cycles' excitations on the half-filled Hubbard dimer (milestone 6, stage C, TEST_PLAN Tier 4, MatsubaraBackend.spin_response): singlet (density) and triplet (spin density) responses against a full CI, cycle 1 of every scheme TDHF's and the RPA's poles and strengths with the four schemes equal, cycle 2 of both SG schemes from both starts with chi's error and the centroid of the poles around 2t one order up and the strongest pole at the start's order (except SG-Gamma/W from (H), reported: slope 1.71 in the singlet), SG-I/L's start pole kept with a second pole of -U/4 (singlet) and +U/4 (triplet) of its strength, SG-Gamma/W's spin response equal to SG-I/L's on the asymmetric dimer (site energies 0 and 0.4t) with and without its lag, spin_factors and the refusals of spin_response, and an open shell (one electron from (HF)): the I/L route's chi_s^(1) equal to its chi^(1) and the Gamma/W route refused | `test_hedin_cycles_dimer_excitations` |
| the D(0) proxy of the Hedin cycles on the Hubbard dimer (milestone 6, stage D): excitations.static_ratio, the eigenvalues of chi^(n)(0) [chi^(1)(0)]^-1 on the modes above HEDIN_STATIC_RATIO_RCOND, r^(1) = 1 and the Rayleigh quotient on the symmetric dimer (both by construction), one mode kept per channel, the definition route (chi^(2)(0) times the pseudo-inverse of chi^(1)(0)), synthetic responses with known ratios and an unstable mode ('hedin_static_unstable'), r^(2) - 1 as U^2 from (HF) and as U from (H) for SG-I/L, SG-Gamma/W and cycle-based I/L, and static_ratio_of with its flag 'hedin_static_thermal' | `test_hedin_cycles_static_ratio` |
| the closed forms of the Hedin cycles, milestone 1 (HedinCycles.closed_forms, docs/methods/hedin-closed-forms.md): cycle 1 from (HF) and (H) as pole sums at T = 0 and at finite beta, against code paths of its own (the Hermitian Casida form, (1 - K chi_0)^-1 v built step by step, no pole of Sigma^(1) at the exchange ladder's energies, the contour integral along the imaginary axis, G^(1)'s residues summing to 1, spin orbitals against spatial, two H2 50 and 100 bohr apart, the SOX limit of notes Eqs. 264-271 and the lambda^2 coefficient, G0W0 from (H) against fci_vertex_split and quasi_boson, notes Eqs. 261-262, upfolding against Dyson, the real axis's roots, line poles, spectral function and negative weight, the merge of degenerate poles and the drop of rounding residues on H2O/6-31G, He/cc-pVDZ and Ne/6-31G, complex poles and an unstable start refused at T = 0, the pair weights of near levels against 60-digit values and Sigma^(1) smooth in a split of Ne's occupied 2p shell) and against the backend (P^(1) and M^(1) at all 257 boson points below 1e-13, with LiH/6-31G for the loop's closing end, Sigma^(1) and G^(1) falling as m_boson^-3 to a Richardson limit below 1e-6, with a hot dimer at beta = 1/Ha for the Bose function) on the dimer, H2/6-31G and He/cc-pVDZ | `test_hedin_closed_forms_cycle1` |
| the Hedin cycles' excitations on the Hubbard dimer over U = 0.1, 0.05 and 0.025 (slow, milestone 6, stage C): the cycle-based schemes' poles one order up per cycle (U^3 from (HF), U^2 from (H)) with their two routes equal, cycle-based I/L and both SG schemes on the asymmetric dimer (site energies 0 and 0.4t), the SG schemes' second slopes | `test_hedin_cycles_dimer_excitations_full` |
| the Hedin cycles in spatial orbitals (spin adaptation, System.spin = 2): every scheme from both starts on H2/STO-3G and the asymmetric Hubbard dimer equal to both spin blocks of the spin-orbital run (cycles 0 to 2) with nothing between the spins, hartree='linearized' the same, the diagnostics the same (the spin-orbital start BSE, its modulus and its signed lowest eigenvalue, the smaller of the singlet and triplet), the refusals (an odd electron count, a spin other than the integer 1 or 2, occupations that do not match the orbitals, spin adaptation of an open shell) | `test_hedin_cycles_spin_adapted` |
| the Hedin cycles' quasiparticle energies by analytic continuation, the AAA fit by default and the Thiele-Pade on request (HedinCycles.matsubara.quasiparticles): cycle 1's HOMO and LUMO against the house pole sums (G0W0 from (H), Sigma_TDHF@L_TDHF from (HF)) on H2/STO-3G and He/cc-pVDZ (every root finite), the flags on known self-energies (a positive pole: none, a negative pole: negative weight, a half fit made to see the pole 0.05 Ha away: unstable, a pole that leaves no root: 'no_root' and unstable with a non-finite energy), the choice of the fit (Numerics.hedin.qp_continuation: each fit's root to the last bit of the same fit built in the test, an unknown fit and a grid of 3 Matsubara points refused), top_occupied on Ne/6-31G, H2/STO-3G and a chain of close levels (one level, as the FCI split groups it), a count below 1 refused, cycle 2 of the SG schemes against exact diagonalization reported | `test_hedin_cycles_quasiparticles` |
| the exact FCI vertex split of G0W@HF ionization energies on a frozen-core active space: the FCI rung at full Lanczos depth = the dense Lehmann sum over every FCI state (He, H2), its root = `fci_screened_gw`'s, its linearized solution and lowest excitation the dense ones, and at the default depth the lowest coupled singlet below which rounding seeds a triplet (H2/cc-pVDZ, stretched LiH); the RPA, TDHF and static-BSE rungs = the house routes (QPqb, calc_qp_energy, pyscf's TDHF, solve_bse, an einsum BSE) and their residues' sum rules; the exact hole = a dense diagonalization of the cation, main pole and weight, with its weights summing to D_pp / 2 (H2O/STO-3G; N2/STO-3G's inner-valence 2sigma_g, whose G0W_FCI root is flagged as no quasiparticle and whose half-depth root is the Gauss quadrature of a full-reorthogonalization Lanczos kept off Psi0); the pilot's HF/6-31G and LiH/cc-pVDZ numbers at full precision (`fci_vertex_split_references`); the linearized-GW density = the house's unrelaxed GW density and T_c = the pilot's screened tadpole; the refusals (environments, an ncore that splits a degenerate level and the memory pre-flight included), an FCI rung without a pole, every flag (three real unstable rungs: MgO, stretched N2 and H2), the mean field untouched; the pilot's H2O/6-31G, Ne/cc-pVDZ and NH3/6-31G | `test_fci_vertex_split`, `test_fci_vertex_split_slow` (slow) |
| environment and solvent | `test_environment`, `test_solvent_screening`, `test_ground_state_cavity_check`, `test_solvent_mean_field`, `test_reaction_field`, `test_pcm_cavity_blocks`, `test_pcm_cavity_tiles`, `test_solvated_ground_surface` |
| any medium by eps and n^2, the cavity conventions, their records and resume keys, the gas limit and forces in such a medium | `test_host_medium`, `test_host_medium_loops` (slow) |
| a relaxed excited state in equilibrium with its solvent: full and split equilibrium, the dRPA ground state in both modes | `test_relaxed_equilibrium_solvation`, `test_split_equilibrium`, `test_drpa_equilibrium_solvation` |
| the state models' force of a Kohn-Sham reference carries the motion of its XC grid | `test_state_model_ks_force` |
| the mean-field part of the MP2, ADC(2) and state-model forces is the tiled assembly, the same bits at every rank count | `test_correlated_mean_field_force` |
| the stage pipeline's four named solvent schemes and scheme B: refusals, stamps, external S0 Hessian; forces against their own energy, the stages, their restart, the saddle check | `test_photophysics_scheme_b`, `test_photophysics_scheme_b_run` (slow) |
| analytic gradients: the ISDF fit and its adjoint, the force's pieces in tiles, one SCF per record | `test_skeleton_tiles`, `test_xc_grid_response`, `test_mean_field_force_tiles`, `test_fitted_mean_field_force`, `test_one_fit_adjoint`, `test_fit_adjoint_stability`, `test_one_fit_forces_follow_their_energy`, `test_sop_force_follows_its_energy`, `test_adjoint_grid_tiles`, `test_one_scf_per_record`, `test_row_fit_frozen_layout`, `test_ao_product_fit_adjoint`, `test_ao_product_fit_rows`, `test_isdf_test_sets`, `test_ao_product_isdf_k`, `test_isdf_rows_census`, `test_exchange_skeleton_split`, `test_fitted_exchange_conditioning` |
| several states off one evaluation: one forward pass, one Casida solve per spin | `test_shared_states` |
| couplings, spin-orbit and relaxation records read off one evaluation; a second forward at the reference is the first bit for bit; one sign convention for Casida vectors | `test_shared_evaluation_consumers`, `test_second_forward_bitwise`, `test_casida_phase` |
| a frozen surface along a walk: interpolation frames that turn with the molecule, the mean field's pair layout kept | `test_body_fixed_frames`, `test_scf_frozen_pair_layout` |
| the SCF record and its optional warm start and Newton finish; a relaxation's quasi-Newton Hessian | `test_scf_convergence`, `test_relax_hessian` |
| the quasiparticle energy on the BSE diagonal: the pole model's frozen verdict, the scissors' static terms, the force against its own energy | `test_pole_model_route_frozen`, `test_inside_scissor_static_term`, `test_solvated_outside_scissor`, `test_qp_energy_assembly` (slow) |
| the vertical stage's property set (--properties energies): no spin-orbit pass or coupling, the energies of the full set, its stamp, the stages that read couplings refused | `test_vertical_properties` (slow) |
| R0 as the input geometry (--r0 input): the s0 stage records it with no SCF, the stamps say so and walked runs keep theirs, a later stage takes it unasked | `test_r0_from_input` |
| the photophysics ISDF-K mean field on its own declared fit (--scf-isdf-test-set, --scf-pivot-points): it reaches the handle and the stamp, the factors' fit does not, a handle on another fit is refused, the s0 walk runs on a tabulated and on a pivoted mean field (the reference's selection frozen), the vertical stands on it | `test_isdfk_scf_numerics` (slow) |
| the vertical stage on the analytic continuation (`--residues pade`): its energies beside the pole model's, no derivative in its record, every reverse pass, walk stage, scheme B, quasiparticle Hamiltonian and adaptive set refused, a per-element basis on a pivoted ISDF-K mean field | `test_vertical_continuation` (slow) |
| vibronic band shapes and radiative rates | `test_band_shape`, `test_photoluminescence` |
| bands with Duschinsky rotation and frequency change: the displaced-oscillator limit, a sum over states, the branch of the square root, the model from two Hessians | `test_duschinsky` |
| the Duschinsky guard: a rectilinear model with soft modes turned into stretches (DMABN S1/T1), a sum-rule lambda or a band first moment far from the energies, is refused and the rate chain falls back to displaced oscillators; a rigid pair passes | `test_duschinsky_guard` |
| the curvilinear Duschinsky matrix: the non-orthogonal band against a sum over states, water against the Wilson GF route, the Cartesian overlap at one geometry, a turned methyl kept on its torsion, DMABN S1/T1 soft modes kept out of the stretches | `test_curvilinear_duschinsky` |
| the classical soft-mode block of the Duschinsky bath: a frequency-unchanged soft mode is its quantum band at 300 K, no soft mode is bitwise the quantum bath, DMABN RISC passes the guard at 300 K | `test_duschinsky_soft_modes` |
| the band cumulants of a wide Duschinsky band read the closed-form mean (DMABN rectilinear and curvilinear), a narrow band keeps its first-step bits, a band that never settles is refused | `test_duschinsky_cumulants` |
| the ablation ladder records a rung whose switches make no rate model (the MLJ rung of a gas ladder with a Gaussian width, and the rungs on it) as refused and goes on | `test_rate_ladder_refusals` |
| the Herzberg-Teller band of a curvilinear (non-orthogonal) Duschinsky model against a sum over states, its independence of the expansion point, the rectilinear band at an orthogonal J | `test_herzberg_teller_curvilinear` |
| the ISC/RISC rate chain of any method's minima: every ablation switch moves the rate as its physics says; the Condon, single-T1 and Marcus-Levich-Jortner limits bitwise; one mode set is the displaced oscillator; the gradient route is the displacement route on a harmonic surface; another method's minima through the same protocol; the diabatic two-state mixing of a near-degenerate path: its exact thermal weight against quadrature, the perturbative rate in the weak limit to O(r^2), the switch at the stated ratio, saturation as the gap closes, a manifold that moves coupling and creates none | `test_rate_chain` (about a minute) |
| conformers beyond the torsional grid: ring puckering (Cremer-Pople), pyramidal inversion, mirror degeneracy and free-energy weights, the restrained torsion scan and its barrier, a sweep that halves its increment where the followed state is lost or a point does not converge, the twisted-triplet pairing | `test_conformer_space` (about 4 minutes) |
| Herzberg-Teller intensity: off = Condon, a forbidden transition's false origin, a sum over states with Condon/Herzberg-Teller interference, the dipole derivative, the radiative rate over the band | `test_herzberg_teller` |
| Herzberg-Teller dmu/dq of a BSE@GW state: phase tracking by the transported overlap, a rotated degenerate pair matched as a subspace, a solve without the roots refused, formaldehyde S1 stable under sign flips and step | `test_herzberg_teller_bse` |
| Förster annihilation and transfer: dipoles between two excited states against a full-CI transition density (singlets and triplets), the overlap of many lines of one band by one lattice convolution against the direct sum, C6 against Gaussian bands, the golden-rule radius against the spectroscopic Förster equation and its textbook constant | `test_forster` (about 5 minutes) |
| force constants by differencing the analytic gradient | `test_numerical_hessian`, `test_mode_hessian`, `test_hessian_frozen_pair_layout` |
| fragment-diabatic BSE (Tamm-Dancoff and full) and its analytic gradient | `test_fragment_diabatic` (about an hour) |
| the fragment-diabatic BSE with the quasiparticle Hamiltonian: A_eff does not depend on how a degenerate group's orbitals rotate into each other, the same pair solved diagonally is refused, the root gradient through the partition is the chain's, the element gradients match finite differences (Tamm-Dancoff and full) | `test_fragment_diabatic_qp_hamiltonian` (about 14 minutes) |
| fragment-diabatic ADC(2) (singlets and triplets) and its analytic gradient | `test_fragment_adc2` |
| the fragment partition's checkpoint over ranks: rank 0 reads, every rank gets its verdict and arrays bit for bit | `test_fragment_checkpoint_ranks` (thread-ranks under pytest; `mpirun -n 2` as a script) |
| the triplet fragment partition (GW-BSE and ADC(2)) and the triplet-triplet (Dexter) coupling with its gradient | `test_fragment_triplet_transfer` |
| triplet-triplet annihilation: the triplet-pair configuration model against full CI; golden-rule transfer rates between molecules | `test_tta_coupling`, `test_transfer_rates` |
| an environment from a charged structure file, and the diabatic gradient in it | `test_protein_environment` (unit tests in seconds; the gradient gate about 10 minutes) |
| distributed linear algebra | `test_numroc`, `test_elpa_casida` |
| MPI: the context, `lockstep` and the collectives | `test_mpi_context`, `test_mpi_grid_primitives`, `test_mpi_map`, `test_layering`, `test_ordered_reductions` |
| MPI: the GW/ISDF kernels over ranks | `test_kernel_lockstep`, `test_simulated_ranks`, `test_isdf_fit_ranks`, `test_dyson_over_frequencies`, `test_frequency_rows_serial_shaped`, `test_qp_states_over_ranks`, `test_sliced_factors`, `test_frequency_rounds`, `test_sop_fits_over_ranks` |
| MPI: the BSE Davidson over ranks | `test_block_action_split`, `test_isdf_block_action_rows`, `test_block_action_trims`, `test_davidson_lockstep`, `test_distributed_trial_space` |
| MPI: the distributed SCF | `test_distributed_df`, `test_static_exchange_distributed`, `test_chain_distributed_scf`, `test_distributed_scf_grid`, `test_orbital_response_distributed`, `test_state_pair_force_distributed_ks` |
| MPI: a solvated chain on the row fit and sliced factors, the solvated SCF over ranks | `test_solvated_row_fit`, `test_solvated_sliced_energy`, `test_solvated_scf_ranks`, `test_adaptive_solvated_ranks`, `test_tadf_rank_paths` |
| MPI: surfaces and the optimizer over ranks | `test_surface_comm`, `test_optimize_under_ranks` |
| periodic: GDF integrals, response, W, BSE, self-energy | `test_pbc_df_integrals`, `test_pbc_casida`, `test_pbc_w`, `test_pbc_bse`, `test_pbc_amplitudes`, `test_pbc_self_energy`, `test_pbc_sigma_folding`, `test_pbc_rpa`, `test_pbc_kpath`, `test_pbc_gdf_build` (factors from one open file, and built over ranks), `test_pbc_symmetry` (k-mesh point group) |
| periodic: ISDF / THC | `test_pbc_isdf_gamma`, `test_pbc_isdf_kpts`, `test_pbc_isdf_kindex`, `test_pbc_isdf_symm`, `test_pbc_isdf_rpa`, `test_pbc_isdf_gw`, `test_pbc_isdf_2d`, `test_thc_rank_grids`, `test_thc_metallic_frequency_grid` |
| periodic: metals | `test_pbc_occupations`, `test_metallic_grid_wiring` |
| periodic: slabs | `test_pbc_rpa_damping`, `test_pbc_low_dim_support_wiring`, `test_pbc_2d_head`, `test_pbc_smallq`, `test_pbc_wav`, `test_pbc_solvent_screening` |

The periodic tests run the same way (`python tests/test_pbc_isdf_gw.py`); the
pytest-style ones hand themselves to `pytest.main` and return its exit code.
`test_pbc_isdf_kindex`, `test_pbc_kpath`, `test_pbc_2d_head`,
`test_thc_metallic_frequency_grid`, `test_pbc_df_integrals`, `test_pbc_casida`
and `test_pbc_w` take seconds; the metal and slab tests take minutes.

A file ending in `_quick` is the fast twin of the slow file it names in its
docstring: the same claim at the same bar, on fewer cases. The
force-follows-energy twins take one difference along a seeded direction over
every coordinate (`directional_difference.py`) instead of one per component.
The slow file still runs nightly and keeps every case.

## The ISDF and BSE tests, in the order they build on each other

These four are worth reading as a sequence, because each one guards a property
the next one assumes:

- `test_isdf_jk` — the J/K builder. Structure first (no three-index tensor is
  ever formed, `loop()` refuses), then accuracy against DF.
- `test_frame_sign_convention` — the interpolation grid is placed in per-atom
  frames whose axis SIGNS are pure gauge: negating one permutes grid rows and
  moves no point. Deterministic, continuous through planar geometries, and the
  energy invariant under every sign pattern.
- `test_grid_radii_optimizer` — the radii themselves, against Duchemin & Blase's
  published tables. The objective is multi-modal, so a single descent is
  unreliable; this checks that multi-start fixes it, that `n_start=1` gives a
  single descent, and that recipes coexist in the shipped table.

`test_bse_screening_energies` guards the other half of the same question: not
which basis W is expressed in, but which energies it is screened at. The BSE
diagonal carries the quasiparticle energies while W is screened at the
mean-field ones, and a 4-center solver has to be told that with `eps_screen=`
because it rebuilds the direct term itself. Getting it wrong is worth more than
the auxiliary basis error it looks like, and does not shrink under refinement.

`test_davidson_isdf_bse` is the gauge test of the pair: the matrix-free BSE
action against the dense Casida solver, plus the negative control of pairing
ISDF factors with a cderi-gauge `W_aux`, which stays self-consistent and gives
the wrong spectrum.

## The two tests that assert a failure, and why

Both guard properties that nothing else in the suite would notice going away.

`test_evgw` drives the loop by hand with the quasiparticle equation anchored on
the iterate instead of the mean field, and asserts that it diverges — the gap
opening by more than an eV every cycle. That version still runs and still
prints plausible numbers, so without the assertion, dropping `eps_anchor` would
leave every other check in the file passing.

`test_casida_normalization` hands `oscillator_strengths` a raw pySCF vector and
asserts it is refused by name. pySCF normalizes to ⟨X|X⟩ − ⟨Y|Y⟩ = 1/2 where
this repo uses 1, the difference cancels out of every excitation energy, and
the consumer is quadratic in the vector — so the mistake is a silent factor of
two in every oscillator strength with every root at the right energy.

## The environment seam

`test_environment` pins the rule the three solvent tests rest on: an
environment enters in two places and only one of them is a choice. Whether it
dresses the interaction is asked in exactly one place (`dresses_interaction`),
and the Eq. (18) quasiparticle shift follows from that answer rather than from
a switch of its own. The negative control is `PointCharges`, which does not
respond, therefore screens nothing, and must move the quasiparticle energy
through the mean field alone.

`test_reaction_field` then checks the economy that makes the shift affordable:
ΔW needs one χ₀, the bare screening following from the dressed one by a
congruence in the auxiliary gauge, and the compact contraction that never
builds ΔW must equal the explicit form that does.

## Reference data

`adc_refactor_pins.json` holds pinned numbers several tests compare against. Regenerating a pin is a deliberate act: it changes what
the suite considers correct, so the reason belongs in the commit that does it.

Optimized ISDF grid radii ship in `src/Base/factorization/data/optimized_radii.json`. The
per-machine scratch cache beside it (`src/Base/factorization/data/radii_cache/`) is
gitignored, because the radii optimizer is a numerically differentiated descent
under threaded BLAS and does not reproduce across thread counts — the shipped
table is what makes a clean clone reproduce the suite.

## The multi-rank tests

The MPI rows of the table above are pytest files that also run as scripts
(`python tests/test_kernel_lockstep.py`). They run every rank as a thread of
one process (`simulated_comm.run_simulated`), with the real collectives moving real
bytes, because MPI cannot initialize inside a sandboxed test runner; they gate
the algebra of every split, not the wire. Several compare against a reference
version of the code, extracted with `git archive` from a pinned commit and
run in its own process, so they need the repository's history.

`test_mpi_routes` is the wire check: every distributed route against its
serial reference, inside one `with distributed(comm):`, under real ranks:

```bash
OMP_NUM_THREADS=1 mpirun -n 3 python tests/test_mpi_routes.py
```

Every rank's verdicts are gathered at the end and the script exits non-zero
if any check failed on any rank. Run serially it prints the serial references
and checks the one-rank paths; `run_simulated(main, n)` from
`tests/test_mpi_routes.py` runs the same checks over thread-ranks.

`test_solvated_scf_mpi` is the same kind of script for a solvent continuum:
the solvated mean field on DF and ISDF-K (with and without the Newton
finish) and the production S1 force in PCM, replicated and on the row fit
with sliced factors, against the serial references:

```bash
OMP_NUM_THREADS=1 mpirun -n 2 python tests/test_solvated_scf_mpi.py
OMP_NUM_THREADS=1 mpirun -n 3 python tests/test_solvated_scf_mpi.py
```

`test_exchange_skeleton_mpi` checks the four-centre exchange skeleton with
its atoms split over the ranks against two separate pyscf passes:

```bash
OMP_NUM_THREADS=1 mpirun -n 3 python tests/test_exchange_skeleton_mpi.py
```

`test_df_factor_build_mpi` checks that the DF factors of the tiled MP2 force and
of the folded ADC(2) operator are the same bytes on every rank:

```bash
OMP_NUM_THREADS=1 mpirun -n 2 python tests/test_df_factor_build_mpi.py
```

`test_node_shared_mpi` builds node-shared arrays more often than an MPI
process has communicator contexts, and checks that the node communicator is
split once and that a window is freed only when no rank of the node still
holds its array. Run it on at least two nodes with several ranks per node:

```bash
OMP_NUM_THREADS=1 srun --mpi=pmi2 -N 2 --ntasks-per-node=4 python tests/test_node_shared_mpi.py
```

`test_davidson_warm_start_mpi` checks the warm-started Davidson the same way:

```bash
OMP_NUM_THREADS=1 mpirun -n 2 python tests/test_davidson_warm_start_mpi.py
OMP_NUM_THREADS=1 mpirun -n 3 python tests/test_davidson_warm_start_mpi.py
```

`test_spin_orbit_mpi` checks that the two-electron spin-orbit mean-field term
is built on rank 0 alone and is rank 0's, bit for bit, on every rank:

```bash
OMP_NUM_THREADS=1 mpirun -n 2 python tests/test_spin_orbit_mpi.py
```

`test_elpa_casida` is another script meant for several MPI ranks:

```bash
mpirun -n 4 python tests/test_elpa_casida.py
```

It solves the three Casida branches and ADC's dense matrix once with every rank
taking part and once with the workers parked in `serve_distributed_solves`, and
compares each with the serial solve. On more than one rank a cell that fell back
to `eigh` fails, so a missing `pyelpa` shows as a failure, not as a pass. Run
serially, as the suite does, it checks the comparisons only.
