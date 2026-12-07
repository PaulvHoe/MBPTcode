# Closed forms of the Hedin cycles

`src/SingleReference/HedinCycles/closed_forms` writes the cycles of [Hedin's equations, cycle by
cycle](hedin-cycles.md) as finite pole sums. Each object is built from the start's levels, its Coulomb integrals
and the eigenpairs of finite matrices, and is valid at every complex frequency. This makes it the exact reference
of the Matsubara backend on its grids, and it gives the real axis (roots, weights, spectral functions, negative
weight) without an analytic continuation.

Status: milestone 1, cycle 1 from both starts (`'H'` and `'HF'`), at T = 0 and at the backend's temperature, in
either of the backend's readings of W (`w_order`), which agree at cycle 1. SG-I/L's cycle 2 (milestone 2), the diagram sets of the schemes
(milestone 3) and the cycle-based cycle 2 as a closed expression (milestone 4) are the next stages.

**Notation.** The start line has the levels e_p (sorted, in Ha), the chemical potential μ (the backend's mid-gap
value), x_p = e_p − μ, the occupations f_p (the Fermi function at the inverse temperature β, or 1 and 0 at T = 0),
and N orbitals, nocc of them occupied. B^Q_pq (Q = 1 … N_aux) are the real Coulomb factors in the start's orbitals,
with (pq|rs) = Σ_Q B^Q_pq B^Q_rs, and B' is B transposed in its orbital indices. s is the factor of a closed loop (2
for a closed shell in spatial orbitals, 1 in spin orbitals). w is a complex boson frequency and z a complex energy,
so that the backend's points are z = iν_n + μ and w = iΩ_m. Ω_S are the start's excitation energies, with amplitudes
X and Y normalized as XᵀX − YᵀY = 1. ΔΣ = Σ^(1) − Σ^(0) is cycle 1's self-energy against the start's. A pole sum is
S(z) = S_∞ + Σ_k R_k / (z − z_k) with constant S_∞, poles z_k and residue matrices R_k.

## Running it

```python
from src.SingleReference.HedinCycles.closed_forms import Cycle1, Start, qp_root

c1 = Cycle1.from_backend(alg)              # the backend's start, beta and reading of W
start = c1.start                           # or Start.from_system(system, 'HF', numerics), then Cycle1(start, beta)
                                           # with beta=None for T = 0
sigma = c1.sigma()                         # Delta Sigma^(1), a PoleSum in absolute energies
G = c1.line(sigma)                         # G^(1) = [z - diag(e) - Delta Sigma^(1)(z)]^-1 by upfolding
root = qp_root(start, sigma, p)            # w = e_p + Delta Sigma_pp(w): root.energy (Ha), root.weight (Z)
```

`Start.from_backend` takes the backend's own start line and factors, `Start.from_system` builds them the way the
backend does (its start SCF, the factors rotated to the start's orbitals, the cut factors B for every response and the
full factors B_hf for the Hartree and exchange values). `Cycle1.P_at`, `M_at`, `vertex_at` and `T_at` evaluate the
cycle's pieces at a point, and `P_poles`, `M_poles` and `T_poles` give them as pole sums.

## Cycle 1

The start's response in pair space (`casida.PairResponse`): a pair (a, b) has the weight
F_ab(w) = (f_b − f_a)/(w + x_b − x_a), and the kernel acts on pair densities as K_x ρ = −Σ_P B^P ρ B^P (exchange,
from `'HF'` only) and (K_H ρ)_ab = s Σ_P B^P_ab Σ_cd B^P_dc ρ_cd (Hartree). The differences f_b − f_a are the
backend's (`matsubara.backend.fermi_difference`), exact to rounding also for two occupied levels a small split apart.
With Δf = diag(f_b − f_a) and
D = diag(x_a − x_b) on the pairs whose weight is not zero, the response is

    χ(w) = (w − H)^−1 Δf,   H = D + Δf K,

whose poles are the eigenvalues λ_k of H: ±Ω_S at T = 0, and at finite β also the energies of pairs on one side of μ.
χ_x is the response with the exchange kernel alone (the exchange ladder, none from `'H'`) and χ the one with both
kernels (TDHF from `'HF'`, the RPA from `'H'`). Then

    Γ^Q(w) = B^Q + K_x χ_x(w) B^Q                       the vertex
    P(w)   = s B'ᵀ χ_x(w) B,   M(w) = (1 − P(w))^−1,   M − 1 = s B'ᵀ χ(w) B
    T_prq(w) = Σ_QP M_QP(w) B^P_pr Γ^Q_rq(w) − (pr|rq)  (= W Γ − v)

with W = Σ_PQ B^P M_PQ B^Q the screened Coulomb interaction and v the bare one, here (pr|rq). Then
ΔΣ_pq(iν) = Σ_x,pq [from `'H'` only] − (1/β) Σ_m Σ_r T_prq(iΩ_m) / (iν + iΩ_m + μ − e_r). T has poles only at
the poles of M − 1, because those of the exchange ladder cancel. Poles of χ with no residue in M − 1 are dark: their
transition densities have no overlap with the factors. In spin orbitals the triplets are dark (they are the ladder's
poles), and in spatial orbitals the combinations of degenerate excitations whose densities cancel, such as an atom's
2p_x → 3p_y minus 2p_y → 3p_x (6 on Ne/6-31G). They are left out, and `Cycle1.dark_poles` counts them once
`T_poles` has run. The residue of T at λ_k is
ρ_k[p, r, q] = Σ_QP Res_k(M − 1)_QP B^P_pr Γ^Q_rq(λ_k), and the Matsubara sum of each pole with each level is closed:

    ΔΣ(z) = Σ_x + Σ_{k,r} ρ_k[:, r, :] [n_B(λ_k) + f_r] / (z − e_r + λ_k),

with n_B the Bose function. At T = 0 the weight is f_r for λ_k > 0 and f_r − 1 for λ_k < 0, so the poles are
e_i − Ω_S for occupied i and e_a + Ω_S for empty a. A pole of χ off the real axis (an unstable start) has no T = 0
limit of n_B, which oscillates with β there, so `Cycle1.sigma` raises UnstableStart at T = 0 and keeps the pole at
finite β. At finite β the pairs of a level with itself (and of exactly
degenerate levels) add the backend's term at Ω = 0 alone, F = −β f (1 − f), which gives a pole at each e_r with the
residue −D0[:, r, :]/β, where D0 is T(0) minus its pole form at 0.

Each pole residue has rank one, while the confluent residues have rank 2 (from `'H'`) or 4 (from `'HF'`) on
H2/6-31G at β = 40/Ha, which upfolding keeps. At T = 0 a pole residue is notes Eq. 261 with W_0 replaced by v: at
e_k − Ω_S,
s (pk|t_S)(t_S|kq) − V_S, with t_S the transition density Σ_ia (X + Y)_ia φ_i φ_a and V_S's right bracket equal to
(pk|t_S), and Eq. 262 at e_c + Ω_S (`Cycle1.notes_residues`, the second code path).

G^(1) is a pole sum too, by upfolding: with R_k = U_k V_kᵀ, the matrix [[diag(e) + S_∞, U], [Vᵀ, diag(z_k)]] has
G^(1)'s poles as its eigenvalues and its residues as the products of its right and left eigenvectors on the first N
rows. The matrix is not Hermitian (ΔΣ from `'HF'` carries its vertex at one end), and its eigenvalues can be complex.

## The real axis

`realaxis.qp_root` solves the diagonal equation w = e_p + ΔΣ_pp(w), as the backend's quasiparticles do, exactly
(`Solvers.qp_equation.solve_qp_equation_poles`, every root bracketed between neighbouring poles, the one of largest
weight Z = 1/(1 − dΔΣ_pp/dw) kept). Before the search it merges poles closer than CLOSED_FORMS_POLE_MERGE (degenerate
excitations come out of the non-Hermitian eigensolver with complex eigenvectors, so that only their summed residue is
real) and drops residues below CLOSED_FORMS_RESIDUE_TOL of the largest (symmetry-forbidden poles carry residues of
rounding size, and the root below each is one whose weight floating point cannot resolve). A start whose Casida
problem is unstable has complex response poles. At finite β the root is then NaN, with the complex poles of ΔΣ_pp (and
the real ones with a complex residue) listed. This NaN root is the closed forms' flag, and no named warning is raised.

`negative_weight` takes the integral of the backend's flag 'hedin_qp_negative_weight' (the positive part of
Im ΔΣ_pp(w + iη) over |Im|, within HEDIN_QP_WINDOW of the root, η = HEDIN_QP_ETA) on the exact ΔΣ_pp, and
`negative_residues` its η → 0 limit, the negative residues near the root and their share. `line_pole` gives the full
G^(1)'s pole with the largest pp residue within HEDIN_QP_WINDOW of a root, after merging the poles of a degenerate
level (the eigensolver returns an arbitrary basis of their eigenspace, so that only their summed residue is the
line's). `spectral` gives the spectral function −Im G_pp(w + iη)/π. `compare.py` puts a closed form beside the
backend: the differences on its grids, their rates, a Richardson step and a row of exact and continued roots.

## Conventions against the notes

| item | notes (real time, T = 0) | the backend and the closed forms | status |
|---|---|---|---|
| frequency | ω real, ± iη | z = iν_n + μ (fermions), iΩ_m (bosons) | definition |
| (pq\|rs) | chemists' order | Σ_Q B^Q_pq B^Q_rs, real orbitals | measured |
| L_0 | −iGG | the pair weights F = i L_0 | P^(1) = s B'ᵀ χ_x B equals the backend's to 1e-14, negative semidefinite at Ω = 0 |
| L^(1) | Eq. 198, −iΣ_S [χ_S χ_S*/(ω − Ω_S + iη) − χ_S χ_S*/(ω + Ω_S − iη)] | M − 1 = s B'ᵀ (i L^(1)) B | the residue of M − 1 at ±Ω_S is ±s t_S t_Sᵀ, t_S^P = Σ_ia B^P_ia (X + Y)_ia (1e-14) |
| amplitudes | X, Y of the singlet | the same, XᵀX − YᵀY = 1 | measured |
| GW term of Σ^(1) | spin factor 2 through √2 per transition density | s G_S | measured |
| vertex term of Σ^(1) | Eqs. 261 and 262 with W_0 → v, the notes' minus sign | −V_S | measured, 1e-14 |
| the vertex's end | q, the exchange end | column q for w_order '4,1' | measured |
| a loop's closing end | | B^P_ba (B'), as the backend | the factors are symmetric only to rounding (1e-9 on LiF/6-31G) |

The kernel's factor i and the I/L closure are milestone 2's rows.

## Checked

`tests/test_hedin_closed_forms_cycle1.py` (fast, 14 s on one thread) on the Hubbard dimer, H2/6-31G and He/cc-pVDZ
from both starts:
- Its own code paths (TEST_PLAN's Tier 1). The Hermitian Casida form against the pair-space poles, (1 − K χ_0)^−1 v
  built step by step, no pole at the exchange ladder's energies, the pole form against the contour integral along the
  imaginary axis, G^(1)'s residues summing to 1 (true of any upfolded line, a check of the slicing), Σ(z*) = Σ(z)*,
  spin orbitals against spatial ones, two H2 molecules
  50 and 100 bohr apart, the SOX limit of notes Eqs. 264 to 271, G0W0 from `'H'` against `fci_vertex_split` and
  `quasi_boson`, notes Eqs. 261 and 262, and upfolding against the Dyson equation. All of these agree to between
  1e-16 and 3e-13. The exceptions are the two H2 molecules (the coupling of their excitations, R⁻⁶, 5e-9 at 50 bohr)
  and the λ² coefficient (1e-7, the extrapolation).
- Against the backend (Tier 2). P^(1) and M^(1) at all 257 boson points to below 3e-14, with LiH/6-31G, whose
  factors are the most asymmetric, for the loop's closing end. Σ^(1) and G^(1) fall as m_boson⁻³ (rates 2.97 to 3.00)
  to a Richardson limit between 2e-14 and 3e-7. The dimer at β = 1/Ha is the case where the Bose function matters
  (its T = 0 step there misses by 1.6e-2 and 0.1).
- The real axis. On the symmetric dimer ΔΣ is diagonal, the diagonal roots are poles of G^(1) with Z their residues,
  and the spectral function from G^(1)'s poles is the Dyson line's. The spin-orbital dimer past its RHF triplet
  instability keeps real poles in Σ^(1). On H2O/6-31G the roots solve the full pole sum, whose symmetry-forbidden
  poles carry residues of rounding. On He/cc-pVDZ and Ne/6-31G `line_pole`'s residue equals the Dyson line's contour
  residue for every orbital. By hand, coincident poles with complex conjugate residues give their merged pole's root,
  complex poles give no root, and an unstable two-level start is refused at T = 0.
- Near levels. `fermi_difference` and `fermi_slope` against 60-digit values (β from 1 to 200/Ha, splits from 1e-13 to
  0.1 Ha) to 5e-14, and Σ^(1) and P^(1)(0) on Ne/6-31G at β = 2/Ha smooth in a split of 1e-12 to 1e-10 Ha of its
  occupied 2p shell. With the plain difference of two Fermi functions they jumped by 1e-6 and 1.4e-5 there.

## The IP panel at cycle 1

Milestone 1's panel note (the project's notes, 2026-12-07) sets the exact cycle-1 roots of the 26 labels of the IP
benchmark (75 rows: HOMO, HOMO−1 and LUMO) beside the backend's continued ones at the panel's settings.
- **Roots.** The backend's roots agree with the exact T = 0 roots to 0.60 meV at most, with a median of 0.08 meV,
  over the 72 rows with a root.
- **Roots at the panel's β.** Against the exact roots at the panel's own β the largest difference is 1.76 meV. At
  that β, ΔΣ_pp holds the confluent pole at each start level, with a residue of order f (1 − f) times squared Coulomb
  integrals. It moves the exact root by up to 1.6 meV, and Z by up to 0.045. The continuation passes it by on 23 of
  the 25 rows where it moves the root by more than 0.3 meV. On He/cc-pVDZ the continuation follows it, and the boson
  grid's error puts the backend near the T = 0 root.
- **The negative-weight flag.** It misses 15 rows whose exact integral is above its bar and raises 5 whose exact
  integral is below it. Applying the backend's continuation to exact Matsubara values reproduces 12 of the misses
  and 2 of the false flags, so these are the continuation's. The misses come from its merging poles closer than the
  Matsubara spacing 2π/β, a negative residue with a larger positive neighbour among them. The 2 false flags
  (HF/6-31G and HF/6-31G* HOMO−1) have no negative residue near the root, so they come from a positive Im of the
  Padé itself. The other 3 misses and 3 false flags come from the boson grid's error in the backend's data.
- **MgO/6-31G.** Its TDHF problem is unstable, with an imaginary pair at ±0.0201i Ha. At the panel's β, Σ^(1)_pp has
  complex poles and no root, while the backend reports flagged roots. At T = 0, ΔΣ^(1) is refused.

## Tolerances

In `src/Base/numerics/constants.py`, each with its reason there:

| constant | value | meaning |
|---|---|---|
| CLOSED_FORMS_CONFLUENT_PAIR | 1e-12 | a pair whose level difference is below this is confluent: no pole, the backend's Ω = 0 term |
| CLOSED_FORMS_POLE_MERGE | 1e-10 | poles closer than this are merged on the real axis (degenerate levels and excitations) |
| CLOSED_FORMS_RANK_TOL | 1e-13 | singular values of a residue kept in upfolding, and the residue of M − 1 below which a pole is dark |
| CLOSED_FORMS_REAL_TOL | 1e-8 | a pole (Ha) or residue (Ha²) with a smaller imaginary part counts as real |
| CLOSED_FORMS_RESIDUE_TOL | 1e-12 | pp residues below this fraction of the largest are dropped before a root search |

## What it leaves out

- Cycle 2 and beyond, and the diagram sets (milestones 2 to 4). At cycle 1 the backend's two readings of W
  (`w_order`) agree, and both are accepted.
- The notes' form (`notes_residues`) needs a stable Casida problem, so a spin-orbital start past a triplet
  instability raises UnstableStart there, while the pair-space form runs. At the onset of such an instability
  (Ω_T = 0) the pair eigenproblem is defective, and Σ^(1) in spin orbitals keeps about 5e-10 of its eigenvectors'
  lost digits.
- Complex Coulomb factors, and factors whose integrals are not symmetric, are refused.
- Roots beyond the diagonal equation on the panel. The diagonal equation leaves out ΔΣ's off-diagonal elements, as
  the backend's quasiparticles do. At the panel's settings the full G^(1)'s pole lies 15.3 meV below the diagonal root
  for Ne/6-31G's HOMO and 14.3 meV below for H2O/6-31G's (2026-12-07), more than any of the backend's errors on the
  panel. The other labels were not checked.
