# GW and linear response

**Screening** — static RPA screened Coulomb interaction W, and the screened
C^(1) block of the screened multichannel Dyson equation, following
Romaniello and Berger, [arXiv:2603.27329](https://arxiv.org/abs/2603.27329).

**GW / linear response** — G0W0 and eigenvalue-self-consistent GW on the
real and imaginary axes, Casida/RPA/BSE, RPA correlation energies.

Three routes reach the same quasiparticle energy and differ only in cost:

| function | how W and Sigma are built | cost |
|---|---|---|
| `calc_qp_energy` | Casida problem solved explicitly | O(N⁶) |
| `solve_qp_energy_imaginary_axis` | quadrature on an imaginary-frequency grid | O(N⁴) |
| `solve_qp_energy_space_time` | pointwise product in imaginary time, on a separable (ISDF) factorization of the ERIs | O(N³) |

All three take an unrestricted (UHF/UKS) reference, with `spin_channel=`
naming the channel: one W from both spins' polarizabilities, the self-energy,
static exchange and continuum shift of the channel asked for. The space-time
route's blocked (`freq_block`, `scratch_dir`) and sliced paths stay
restricted; ROHF/ROKS and fractional occupations are refused.

A correlated density matrix is passed to any of them as
`dm_correction=`.

Each route reaches the real axis by a continuation,
`calc_qp_energy(..., continuation=...)`: `'pade'` (Thiele-Pade of
Sigma_c(i.omega), the default on the imaginary-axis routes, no analytic
gradient); `'cd'` (contour deformation — the omega' contour rotated onto the
imaginary axis, the poles of G it sweeps over collected as residues, no
continuation at all); `'laplace'` (the same residues by a Laplace quadrature,
space-time route); `'sop'` (W modelled by M poles fit on the imaginary axis,
so Sigma_c is closed-form and never evaluated off it, valence states only,
space-time route); and `'spectral'` (the Lehmann sum at omega + i.eta, the
Casida route's only one). `MODE_CONTINUATIONS` is the validity table pairing
modes with the continuations they accept; a keyword another continuation
reads raises `TypeError` naming both.

**The quasiparticle equation** is solved by one root finder on every route
(`src/Solvers/qp_equation.py`): it scans windows that widen outward from the
mean-field level, brackets each root, refines it by safeguarded Newton, and
keeps the root of largest pole strength Z. Along a geometry walk it follows
the root the last accepted geometry kept instead. A root whose Z lies outside
(0, 1] is kept, warned about and flagged (`'z_outside'`), and a state without
any root is a NaN flagged `'no_root'`; neither is refused ([Warnings, flags
and refusals](../warnings.md)).

A dense route (`GW.quasi_boson`, `BSE.quasi_boson_bse`) builds the
same dRPA/BSE amplitudes as an explicit auxiliary-boson diagonalization rather
than a Davidson iteration — bitwise the physics of `casida(eta=0)`, at O(N^6),
and what the dense analytic gradients ([Gradients](gradients.md))
differentiate.

**evGW** — `calc_qp_energy(..., self_consistency='evGW')` drives any of those
three routes to a fixed point: the quasiparticle energies are reinjected into
G and P₀ until the spectrum stops moving, with every eigenvalue updated, DIIS
acceleration and convergence decided on the HOMO and LUMO. The equation stays
anchored on the mean field while the screening follows the iterate — anchored
on the iterate instead, each cycle adds its own correction a second time and
the gap runs away without ever converging. `evgw_eigenvalues` returns the whole
converged spectrum and a record of how it got there; a loop that runs out of
cycles returns its last iterate with `info['converged']` False and warns
(`EvGWNotConverged`). See `examples/12_evgw.py`.
`self_consistency='evGW0'` reinjects them into G alone: the mean field's P₀ and
W stay and only the poles of Σ_c move, on the Casida route.

**qsGW** — `self_consistency='qsGW'` (or `'qsGW0'`, W kept at the mean field)
runs the quasiparticle-self-consistent loop on the Casida route: a static
Hermitian self-energy replaces v_xc, h + J + K + Σ̃ is diagonalized, and the
orbitals and eigenvalues are reinjected until the density and the frontier
eigenvalues stop moving. Σ̃ is the SRG-regularized form of Marie and Loos
([J. Chem. Theory Comput. 19, 3943 (2023)](https://doi.org/10.1021/acs.jctc.3c00281))
at flow s = 100 Ha⁻² (`Numerics(qsgw={'flow': ...})`). Kotani's mode A
(`flow=None`) carries each high virtual's crossing of a pole of Σ into the
occupied–virtual block at size 1/η, so its loop converges at some broadenings
and not at others. `qsgw_eigenvalues`
returns the spectrum, the orbitals and, for a BSE on top, the DF factors and
static W of the result. Restricted or unrestricted
(per-spin Fock and Σ̃ around one W), in the gas phase or a continuum: there
the SCF's PCM potential stays in the Fock matrix every cycle and the solute's
response to its own added charge enters as a static operator from the
screened reaction field ΔW, whose diagonal is Duchemin et al.'s Eq. (18).

**The screened tadpole** — `screened_tadpole(mf, orbitals=None, ncore=0, df_coeff=None)`
(`src/SingleReference/GW/screened_tadpole.py`) returns, for occupied orbitals of a closed-shell
RHF, the one term of order 1/N_f that G0W0@HF leaves out, T_c = ⟨p|W_RPA(0)[δD_lin]|p⟩, beside
the G0W0@HF root it corrects. δD_lin is the linearized-GW correlation density of Σ_c alone (the
house's unrelaxed GW density on the RPA screening, whose ov block has no static term on HF) and
W_RPA(0) the static RPA-screened Coulomb interaction. So T_c = v δn⁽¹⁾ with
δn⁽¹⁾ = (1 − P0(0)v)⁻¹ δn_bare: the static Hartree response to the linearized-GW density,
screened. In a large-N_f counting (v → (2/N_f)v) G0W0@HF + T_c is exact through O(1/N_f)
([FCI vertex split](fci-vertex-split.md), the density side); T_c moves the quasiparticle energy
ω to ω + T_c and the ionization energy to IP[G0W0] − T_c (`ip_g0w0_tc_ev`).

```python
from pyscf import gto, scf
from src.Base.pyscf.pyscf_interface import get_density_fitting_coefficients
from src.SingleReference.GW.screened_tadpole import screened_tadpole

mol = gto.M(atom='O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692', basis='def2-tzvpp')
mf = scf.RHF(mol).run(conv_tol=1e-10)
B = get_density_fitting_coefficients(mol, mf.density_fit(auxbasis='def2-tzvpp-ri'))
rec = screened_tadpole(mf, df_coeff=B)        # the HOMO and the HOMO-1 level
homo = rec['orbitals'][0]
homo['g0w0']['ip_ev'], homo['tc_ev'], homo['ip_g0w0_tc_ev']
```

- **What it is for.** On the FCI split's ADA panel (35 valence levels of 21 molecules in 6-31G
  and cc-pVDZ, frozen core, FCI as exact), the G0W0@HF error follows T_c with slope 1:
  IP[G0W0@HF] − IP_exact = 0.18 eV + 1.01 T_c, r = 0.89, scatter 0.10 eV (slope 0.82 in the
  second basis). T_c is then a per-state error estimate of G0W0@HF as well as a correction to
  it, and whether that holds in realistic bases is open.
- **The record** (eV): per orbital `tc_ev`, its bare part `tc_bare_ev` = ⟨p|J[δD_lin]|p⟩, the
  unscreened Hartree-exchange shift `hx_bare_ev` = ⟨p|(J − K/2)[δD_lin]|p⟩ (what Σ_x and v_H of the
  linearized-GW density matrix add to G0W0@HF to first order), `g0w0` (the root of the sum over
  the RPA poles at η = 0 by the one root finder, its Z, and the linearized solution) and
  `ip_g0w0_tc_ev`; beside them the lowest RPA excitation, the trace of δD_lin (zero), the sizes,
  the timings and the root finder's flags.
- **The factor.** Everything runs on B_P,pq with Σ_P B_P,pq B_P,rs = (pq|rs): `df_coeff`, else the
  fit of a density-fitted mean field (`mf.with_df`), else, for a small system, the exact
  factorization of `get_density_fitting_coefficients`, refused before it is built where the
  nmo⁴ ERI matrix alone exceeds `SCREENED_TADPOLE_EXACT_FACTOR_GB` (1 GB: more than 105
  orbitals). A cc-pvdz-ri fit moves T_c of H2O/cc-pVDZ by at most 3.4·10⁻⁴ eV.
- **Cost.** One dense RPA Casida problem (the house's, every state) is the whole cost; the
  density is summed over its states in blocks of at most `SCREENED_TADPOLE_BLOCK_GB` (0.5 GB),
  so nothing of the states times nmo² is held. C2H4/def2-TZVPP (118 orbitals, n_ov = 880) takes
  0.2 s.
- **What is refused.** Anything but a converged, aufbau, closed-shell RHF in the gas phase: on a
  Kohn-Sham reference the missing O(1/N_f) term is a different one, the starting-point term
  ⟨p|v(δn⁽¹⁾ − δn_X)|p⟩, which is not built. `ncore` freezes the lowest orbitals out of the
  screening, the density and the self-energy alike, as the FCI split's active space does, and may
  not split a degenerate level.
- **Checked** in `tests/test_screened_tadpole.py`: T_c, its bare part and the G0W0@HF IP equal
  the panel's records for He and H2 in cc-pVDZ and cc-pVTZ and frozen-core HF/6-31G (3.4·10⁻¹¹ eV
  at worst); the factor route equals the split's four-index formulas to 2·10⁻¹⁴ relative; δD_lin
  equals the house's unrelaxed GW density in any blocks of states; the root equals
  `calc_qp_energy`'s to 2.4·10⁻⁸ eV.
