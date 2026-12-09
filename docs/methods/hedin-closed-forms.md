# Closed forms of the Hedin cycles

`src/SingleReference/HedinCycles/closed_forms` writes the cycles of [Hedin's equations, cycle by
cycle](hedin-cycles.md) as finite pole sums. Each object is built from the start's levels, its Coulomb integrals
and the eigenpairs of finite matrices, and is valid at every complex frequency. This makes it the exact reference
of the Matsubara backend on its grids, and it gives the real axis (roots, weights, spectral functions, negative
weight) without an analytic continuation.

Status: milestone 1, cycle 1 from both starts (`'H'` and `'HF'`), at T = 0 and at the backend's temperature, in
either of the backend's readings of W (`w_order`), which agree at cycle 1. Milestone 2, SG-I/L's cycle 2 from `'HF'`
at T = 0 (Σ^(2) and χ^(2)), with full residue matrices on small systems and one orbital at a time on the IP panel
(the sections below). The diagram sets of the schemes (milestone 3) and the cycle-based cycle 2 as a closed
expression (milestone 4) are the next stages.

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

G^(1) is a pole sum too, by upfolding: with R_k = C̄_k C_k (C̄_k with N rows and C_k with N columns, as many of each
as R_k has singular values above CLOSED_FORMS_RANK_TOL), the matrix [[diag(e) + S_∞, C̄], [C, diag(z_k)]] has G^(1)'s
poles as its eigenvalues and its residues as the products of its right and left eigenvectors on the first N rows.
The matrix is not Hermitian (ΔΣ from `'HF'` carries its vertex at one end), and its eigenvalues can be complex.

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

## SG-I/L's cycle 2

`SGILCycle2(start)` (or `SGILCycle2.from_backend(alg)`) is SG-I/L's cycle 2 from `'HF'` at T = 0. The derivation is in
the project notes (derivation_m2.pdf, in the notation of Bruneval and Förster's G3W2 paper, JCTC 20, 3218 (2024), with
the normalization of the notes' Eq. B4). Symbols beyond the notation above: i, j occupied and a, b virtual orbitals,
u any orbital, S, T and V TDHF excitations, n_S their number, ρ±_S the TDHF transition densities (ρ+_S with X on its
(a, i) elements and Y on its (i, a) ones, ρ−_S the reverse), K the start's kernel,
(K ρ)_pq = Σ_rs [s (pq|rs) − (pr|qs)] ρ_rs, κ^S = K ρ+_S, κ̃^S = K ρ−_S and (pq|S) = Σ_ia (pq|ia) (X + Y)^S_ia.
L^(1) = L^(0) + L^(0) K L^(1) is cycle 1's two-particle (particle-hole) propagator, the TDHF one, with L^(0) the
start's. An end g is a one-body matrix that closes L^(1) at its outer pair: a Coulomb end (pt|··) of an orbital pair
(p, t), a factor B^Q, or one of the matrices that the derivative of L^(1) with respect to the line leaves. δρ[g](w) is
L^(1) closed with g at the transferred frequency w and taken at equal time at its inner pair (a density matrix), and
Γ[g](w) = g + K δρ[g](w) is the vertex it gives.

- Cycle 1 upfolded. One satellite (r, S) per orbital and excitation, at D = e_r − Ω_S for an occupied r and
  e_r + Ω_S for a virtual one, coupled to the orbitals by C̄_(u,(rS)) = (ur|S) on one side and C_((rS),q) = κ^S_rq
  (occupied r) or κ̃^S_rq (virtual r) on the other, the derivation's C̄ and C. H1 = [[diag e, C̄], [C, diag D]] has
  N1 = N (1 + n_S) rows, eigenvalues E_m and right and left eigenvectors R_m and L_m, and G^(1)(z) is the first N rows
  and columns of (z − H1)^−1. `sigma1()` equals `Cycle1.sigma()`. H1 is not
  symmetric (Σ^(1) from (HF) has negative residues), and some E_m come in complex conjugate pairs, far from μ on the
  panel (H2O/6-31G at −73, −54 and +44 eV, |Im| up to 3.7e-3 Ha). They are occupied by Re E_m < μ, the T = 0 limit of
  the Fermi function at a complex energy that the backend's Matsubara sums carry, and Σ^(2) then has complex poles in
  conjugate pairs. A pole of G^(1) with its real part at μ raises ConfluentPoles.
- The vertex of cycle 2. Σ^(1) differentiated with respect to the line G^(0), along the three-point line
  G^(0) Γ[g] G^(0), is R^(1)[g] = R_a + R_b + R_c: R_a = K δρ[g] the static HF rung, R_b the change of the line inside
  Σ^(1)_c and R_c the change of L^(1) inside it. With the outgoing and incoming legs Jout and J of the upfolded line,
  g + R^(1)[g](z, w) = Jout(z + w)ᵀ H(w) J(z), where H is the upfolded vertex of the end g (`Blocks`: Γ[g] in the
  orbital block, the changes of C̄, C and the satellite energies D elsewhere). Its parts with two bosons in flight
  carry factors 1/(w ∓ (Ω_V + Ω_T)). `vertex_at(g, z, w)` gives the three parts, `pole_blocks(g)` writes H as
  H_∞ + Σ_ν H_ν/(w − w_ν) with w_ν in {±Ω_S, ±(Ω_V + Ω_T)}.
- `sigma()` is Σ^(2) − Σ^(0): the change of Σ_H + Σ_x on G^(1)'s density (its Hermitian part, as the backend's
  `Line.density` takes it, with the full factors B_hf) plus the closure term Σ^(2)_c, a pole sum with no static part.
  Its poles are the family F1 at E_m − w_ν (G^(1)'s holes with positive w_ν, its particles with negative ones) and the
  family F3 at the satellites D. `sigma_c_at(z)` evaluates the same sum in its body form.
- `chi()` is χ^(2) in the factors ([P, Q], P the density end), the bubble of the upfolded line closed at Q by the
  upfolded vertex H of the end B^Q: poles at E_m − E_n (one hole, one particle) and at the w_ν, so the TDHF poles stay
  with changed residues and the poles at ±(Ω_V + Ω_T) are new. `chi_at(w)` evaluates the bubble at a point.
- `coupling` scales the integrals by λ (H(λ) = f + λ (H − f), the (HF) start's levels and orbitals kept), complex λ
  included, for the λ-Taylor coefficients.

Counts: F1 holds up to N1 (n_S + n_S (n_S + 1)/2) poles, F3 N n_S, χ^(2) about N1²/2 bubble poles. The full residue
matrices are for small systems (1 s for LiH/STO-3G, N1 = 54, 2112 F1 poles). Partial fractions whose poles lie within
CLOSED_FORMS_CONFLUENT_GAP (Ω_S = Ω_V + Ω_T, E_m − w_ν = D_k, E_m − E_n = w_ν) raise ConfluentPoles whatever the
weight of the pair, since the check is of the gap alone. By the gaps the one-orbital path finds, the full residue
matrices would refuse H2O/6-31G and HCl/6-31G for pairs of weight below 1e-33 (not run, they need several GB there).

One orbital (the IP panel). `sigma_c_diagonal(p)` gives the pp element of Σ^(2)_c without the full residue matrices:
the factors enter only as the N Coulomb ends (pt|··), the vertex's pieces at ±Ω_S are rank one in the end, and the
two-boson poles touch only the satellites of V and T, whose sums are closed by hand. It keeps a pole E_m − w_ν closer
than CLOSED_FORMS_CONFLUENT_GAP to a satellite D_k whole, as a pair term A/((z − a)(z − b)) with a = E_m − w_ν, b = D_k
and A its coefficient, instead of refusing it. On the panel such pairs come in sets that symmetry repeats (2026-12-08):
H2O/6-31G has one per row 9.35e-7 Ha apart with |A| below 2.4e-34 Ha³, HCl/6-31G eight per row 4.8e-7 Ha apart with
|A| below 2.6e-36 Ha³, and PH3/6-31G twelve per row 2.9e-8 to 3.6e-7 Ha apart with |A/(a − b)| up to 1.1e-3 Ha², about
1 % of the row's largest residue. `sigma_diagonal(p)` adds the static part (a 1 × 1 `PairedPoleSum`, whose call
includes the pair terms), and `quasiparticle(p)` solves the diagonal equation w = e_p + (Σ^(2) − Σ^(0))_pp(w)
(`paired_root`):
- A pair term with both poles real goes in as its partial fractions, A/(a − b) at a and −A/(a − b) at b, where these
  stay within the largest simple residue (every pair on the panel). Its poles then join the simple poles they coincide
  with, and the list is the full residue path's pp element. A stiffer pair, or one with a complex pole, stays whole.
- Without complex poles or whole pairs, the root of largest weight Z among all roots of the real poles
  (`solve_qp_equation_poles`, as `realaxis.qp_root`) is final.
- Otherwise the complex poles and the whole pairs form a smooth part S_c, real and finite on the real axis away from
  its singular points, the real parts of its poles within CLOSED_FORMS_PAIR_DISTANCE of the axis. The equation is
  F(w) = w − e_p − S_∞ − S_real(w) − S_c(w) = 0, with S_∞ the static part and S_real the sum over the real poles.
  First the real poles' search runs with the singular points added as real poles that carry the smooth part's
  residues there. Newton's method on F then moves its root within the interval between real poles and singular points
  that holds it, and a scan samples F on the intervals within HEDIN_QP_WINDOW of that root (at most
  CLOSED_FORMS_SCAN_INTERVALS on each side, CLOSED_FORMS_SCAN_NODES Chebyshev points each, and five points from 1e-10
  to 1e-3 of the interval from each end) and refines each bracket of a root (a sign change of F, or a turn of F
  that crosses zero) by brentq. The root of largest Z = 1/F′(w) = 1/(1 − S_real′(w) − S_c′(w)) in (0, 1] among these
  is kept. A whole pair within CLOSED_FORMS_PAIR_DISTANCE of the root raises ConfluentPoles, and so does no root at
  all with whole pairs present.
- Compression (since 2026-12-08). With more than CLOSED_FORMS_COMPRESS_MIN real poles, or with `compress=True`, the
  search above first runs on a shorter list (`compress_far`) about the level e_p + S_∞. The poles within
  CLOSED_FORMS_COMPRESS_WINDOW = 2 Ha of the level stay as they are. The others are grouped by side of the level, by
  the sign of their residue and into geometric bins (d, 1.5 d] of their distance d from the level, starting at
  d = 2 Ha (CLOSED_FORMS_COMPRESS_RATIO = 1.5), and each bin of more than CLOSED_FORMS_COMPRESS_NODES = 12 poles
  becomes the 12-node Gauss rule of its residues taken as a measure (Lanczos with full reorthogonalization, then the
  Jacobi matrix's eigenvalues and first components). Seen from within 1 Ha of the level a bin's sum is smooth, and the
  rule reproduces it to rounding. A root of the short list within 1 Ha of the level is then polished by Newton's
  method on the whole equation, all poles and S_c included, inside its interval between the whole list's real poles
  and singular points. It is kept when the polish moves it by at most CLOSED_FORMS_COMPRESS_TOL = 1e-8 Ha with Z in
  (0, 1]. Otherwise the search runs again on the whole list, and `out['fallback']` says why. `compress=False` searches
  the whole list at once. The short list's root of largest Z decides, so a whole list whose root of largest Z lies
  more than 1 Ha from the level is searched in full only when the short list's choice also lies there.

On the panel (2026-12-07) a row took 0.1 to 114 s on one thread and at most 1.23 GB, with up to 7.5e5 poles. The root
search sets the time, not Σ^(2)_pp: on NH3/6-31G HOMO−1 `sigma_diagonal` took 2.4 s and the real poles' search 112.5 s
on its 494200 poles of both signs. The scan adds about 6 s at 7.5e5 poles (2026-12-08). With the compression the same
root takes 0.22 s on 2721 instead of 195938 real poles. 19 roots of seven labels equal the stored whole-list roots
within 8.9e-16 Ha and their Z within 3.3e-16 (2026-12-08): H2O, NH3, PH3, CH4 and NaF in 6-31G (one root through the
scan), H2/cc-pVDZ with the compression forced at a window of 0.5 Ha, and He/cc-pVDZ, where no pole lies far enough to
compress. The longest short list, 17280 poles on PH3/6-31G, took 1.2 s.

```python
from src.SingleReference.HedinCycles.closed_forms import SGILCycle2

c2 = SGILCycle2.from_backend(alg)          # or SGILCycle2(start) for an 'HF' Start
sigma2 = c2.sigma()                        # Sigma^(2) - Sigma^(0), a PoleSum
root, sigma_pp = c2.quasiparticle(p)       # one orbital: the root (energy, weight) and the pp element
chi2 = c2.chi()                            # chi^(2), a PoleSum over (N_aux, N_aux)
parts = c2.vertex_at(start.B, z, w)        # {'a', 'b', 'c'}: R^(1) for the ends B^Q at z (an array) and w
```

Against the backend (2026-12-07, H2/STO-3G, linear H4/STO-3G and the half-filled Hubbard dimer at β gap/2 from 25 to
32). The static part of X^(1) = `along_map(Σ^(1), L^(1))`, the backend's derivative of Σ^(1) with respect to the line
along L^(1), equals K δρ to rounding off Ω = 0, and to the backend's thermal
confluent term β f (1 − f) at Ω = 0. Its frequency-dependent part falls against R_b + R_c as box⁻³ at every fixed
(ν, Ω) (rates 2.98 to 3.01, box = n_vertex = m_vertex). The closure term differs from Σ^(2)_c almost entirely through
the backend's sum over transfers cut at the box: R_b + R_c falls as 1/Ω, and the closed-form vertex put on the
backend's grids and closed by its own `sigma_il` differs from the backend's Σ^(2)_c by 2.4 to 3.5 orders less than
from the exact one (ratios 280 to 2870 over boxes 36 to 72 at ν_0 and ν_8). That cut converges as box⁻³ only from a
box of about 100 at ν ≈ 2 Ha on the dimer at β = 25 (rates 1.2 to 1.3 between boxes 36 and 72, 2.9 between 144 and
288). χ^(2) falls at rates 2.81 and 2.89 on H2 and 2.68 to 2.89 on the dimer, and H4 is still before its asymptotic
rate at box 60.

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
| kernel | Ĩ = i δΣ_xc/δG, Ξ = i K | the start's K = δΣ_HF/δG (Hartree and exchange), (K ρ)_pq = Σ_rs [s (pq\|rs) − (pr\|qs)] ρ_rs, in L^(1) = L^(0) + L^(0) K L^(1) | measured: M^(1) against the backend at every boson point (milestone 1), the static part of X^(1) equal to K δρ to rounding (milestone 2) |
| I/L closure | Eq. 14, Σ_xc = i v G + i v G I L, I L the derivative of Σ with respect to the line contracted with L | `sigma_il(G, X)` = −v G X with X = R^(1) for the ends B^Q | measured: the closure term against the pole sum at the box's rate |
| L^(1)'s normalization | Eq. 198 carries a factor −i beyond Eq. B4 | B4's: the equal-time L^(1) is δρ | measured: the static part of X^(1) equals K δρ to rounding |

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

`tests/test_hedin_closed_forms_cycle2.py` (fast, 31 s and 0.82 GB on one thread), SG-I/L's cycle 2:
- Its own code paths, all to below 1.3e-13. On linear H4/STO-3G and LiH/STO-3G: the TDHF pole form of δρ against the
  response equations, the upfolded Σ^(1) against `Cycle1`, H's pole form against H at points, and Σ^(2)_c's pole list
  against its body form and against the integral of its closure along the imaginary axis. On H4 alone: χ^(2)'s pole
  list against its bubble form and its integral, and the folded R_b + R_c against the frequency integral of the
  diagrams they come from, without pole form or folding. That integral takes its second-order density from the
  module's `rho2_eom`, which shares the occupied and virtual blocks (`rho2_d`), J_n and K with the code under test, so
  an error there shows in the checks against the backend and the exact self-energy below, not in this one.
- Spin. The spin-orbital dimer equals the spatial one in each spin block. H2/STO-3G and linear H4/STO-3G in spin
  orbitals, where R_c and the Hartree change of the density do not vanish: the eigenvalues of Σ^(2) − Σ^(0), of its
  static part and of χ^(2), and the HOMO and LUMO roots and Z, equal the spatial ones (Σ to 5.8e-12, the rest to
  1.4e-13).
- The one-orbital path against the full pole list's pp element on H4 and LiH, its roots and Z, and Z against a
  four-point difference of the whole pp element at the root, also with the gap raised to 0.02 Ha (52 and 822 pair
  terms, stiff ones in the smooth part on 4 of H4's 4 rows and 2 of LiH's 6): the pp element to 1.7e-13, the roots to
  8.9e-16 Ha, Z to 4.8e-15 and to 5.5e-12 against the difference. `paired_root` on constructed pp elements (a complex
  pair 1e-9 Ha off the axis and one 0.03 Ha off it, a mild and a stiff pair term) against a dense search of the whole
  function, by Newton's method and by the scan alone (roots to 6.9e-17 Ha), and a stiff pair near the root refused.
  The compressed search on 11060 constructed real poles (60 within 1 Ha of zero and 11000 between 1 and 8 Ha from it
  on either side at random, about 30 % of the residues negative) and a complex pair 0.02 Ha off the axis, at three
  levels: `compress_far`'s sum against the whole
  sum within 1 Ha of the level (1.1e-16 Ha), the roots and Z against the whole list (5.6e-17 Ha and 2.2e-16), and the
  fallback taken at a window of 1e-3 Ha (3 of 3).
- A line with complex poles, H2O/STO-3G (all electrons, a pair at −21.38 Ha). G^(1)'s density from the occupation of
  Re E_m < μ against the integral of G^(1) along the imaginary axis through μ, which needs no occupation (2.3e-15),
  Σ^(2)_c against its closure's integral (9.1e-14), and the HOMO and LUMO roots with the complex poles in the smooth
  part, by Newton's method and by the scan alone, against bisection on the full list (3.5e-14 Ha) and their Z against
  the difference (3.0e-13).
- Against the backend. On H2/STO-3G and the dimer: the static part of `along_map(Σ^(1), L^(1))` against K δρ and its
  frequency-dependent part against R_b + R_c (rates 2.99 to 3.00). On H2: Σ^(2)_c and χ^(2) falling with the box
  (rates 2.84 and 2.81). On the dimer: the backend's own vertex error in Σ^(2)_c, the closed-form vertex put on its
  grids and closed by its own `sigma_il` (rate 3.00). On linear H4 only the density's convention: the change of Σ_HF
  on the Hermitian part of G^(1)'s density, not on the density as it stands. H4's vertex rates (2.98 and 3.00) and the
  closure's cut at the box are in the notes' checks (m2_code), not in the test.
- Exact through λ³. The λ² and λ³ coefficients of Σ^(2) (the dynamic part at complex ω and the static part from
  the density) equal those of the exact self-energy in determinant space (`exact_oracle.py`), both by a complex-λ
  circle, to 4e-13 on H2/STO-3G and linear H4/STO-3G, and differ at λ⁴, cycle 2's first order of its own.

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

## The IP panel at cycle 2

Milestone 2's panel note (the project's notes, 2026-12-07) sets SG-I/L's exact cycle-2 roots at T = 0
(`SGILCycle2.quasiparticle`) beside the backend's `sg_il` roots of the same 75 rows at the panel's settings. Here
"the panel's rule" leaves a row out when the backend flags it `hedin_qp_unstable` or finds no root.
- **Roots.** 72 rows have an exact root. On the 67 the backend keeps, its roots agree with the exact ones to 2.2 meV
  on average (median 1.3 meV) and 15.2 meV at most (NaF/6-31G HOMO−1), and its Z to 0.0022. The backend's Padé
  applied to the exact values at its Matsubara points lands within 0.9 meV of the exact root on these rows. So with
  exact data the difference would be below 0.9 meV, and the rest is the error of the backend's data (the transfer
  box, the boson grid and the temperature, not split) seen through its continuation. On the dimer and H2 the box's
  cut of the closure is the largest part of that error (m2_code), on the panel's labels it was not measured.
- **Against FCI.** On the 42 kept rows with an FCI reference the exact cycle 2 has MAE 56.4 meV and MSE +32.9 meV,
  the backend 58.9 and +34.0 meV, and the exact cycle 1 185.9 and −20.1 meV. Cycle 2 is closer to FCI than cycle 1 on
  39 of the 42.
- **The left-out rows.** The rule leaves 8 rows out. On 4 (AlH3/6-31G, Ar/6-31G and Ar/cc-pVDZ HOMO−1, BH3/6-31G HOMO)
  the Padé is stable on exact values, so the backend's data raise the flag. They include the panel's largest
  differences, +44.3 meV on BH3's HOMO and +19.3 meV on Ar/6-31G's HOMO−1. On BeO/6-31G's HOMO−1 the Padé moves on
  exact values too. MgO/6-31G's 3 rows have no T = 0 cycle 2, its start being unstable.
- **Negative residues.** 62 of the 72 rows have negative residues of (Σ^(2) − Σ^(0))_pp within 1 Ha of the root,
  counted on 2026-12-07 on all its poles. Only those on real poles are negative weight (a complex conjugate pair adds
  no imaginary part as η → 0), and `negative_residues` now counts those alone. On the 17 rows recounted that way
  (2026-12-08) no count fell to zero and no share moved by more than 0.001. The recount of the other rows waits for
  the panel's rerun. The negative-weight test sees them on exact values in 39 rows, because the Padé does not
  reproduce small negative poles.
- **Complex poles of G^(1).** 18 of the 26 labels have complex conjugate pairs in cycle 1's line, all 11.5 eV or more
  from μ. 30 rows hold pair terms, all mild enough to enter as partial fractions, the nearest 0.78 Ha from its
  root.
- **Cost.** One thread, 0.1 to 114 s and at most 1.23 GB per row, up to 751080 poles (SiH4/6-31G), before the
  compressed root search. With it the root of the slowest rows takes about 1 s (the section on one orbital above).

## Tolerances

In `src/Base/numerics/constants.py`, each with its reason there:

| constant | value | meaning |
|---|---|---|
| CLOSED_FORMS_COMPRESS_MIN | 10000 | above this many real poles `paired_root` searches a compressed list first |
| CLOSED_FORMS_COMPRESS_NODES | 12 | nodes of the Gauss rule that replaces one bin of far poles |
| CLOSED_FORMS_COMPRESS_RATIO | 1.5 | ratio of the geometric bins of far poles |
| CLOSED_FORMS_COMPRESS_TOL | 1e-8 | the largest move (Ha) of the polish on the whole sum that keeps the compressed root |
| CLOSED_FORMS_COMPRESS_WINDOW | 2.0 | poles within this distance (Ha) of the level stay exact in the compressed list |
| CLOSED_FORMS_CONFLUENT_PAIR | 1e-12 | a pair whose level difference is below this is confluent: no pole, the backend's Ω = 0 term |
| CLOSED_FORMS_CONFLUENT_GAP | 1e-6 | two poles of one of cycle 2's partial fractions closer than this (Ha) are refused (ConfluentPoles), or kept whole as a pair term by the one-orbital path |
| CLOSED_FORMS_PAIR_DISTANCE | 1e-2 | a pair term closer than this (Ha) to a one-orbital root raises ConfluentPoles |
| CLOSED_FORMS_POLE_MERGE | 1e-10 | poles closer than this are merged on the real axis (degenerate levels and excitations) |
| CLOSED_FORMS_RANK_TOL | 1e-13 | singular values of a residue kept in upfolding, and the residue of M − 1 below which a pole is dark |
| CLOSED_FORMS_REAL_TOL | 1e-8 | a pole (Ha) or residue (Ha²) with a smaller imaginary part counts as real |
| CLOSED_FORMS_RESIDUE_TOL | 1e-12 | pp residues below this fraction of the largest are dropped before a root search |

## What it leaves out

- The other schemes' cycle 2, cycle 3 and the diagram sets (milestones 3 and 4). At cycle 1 the backend's two
  readings of W (`w_order`) agree, and both are accepted. SG-I/L's cycle 2 runs at T = 0 from `'HF'` only, so an
  unstable start (MgO/6-31G) has none. Its full residue matrices refuse confluent partial fractions, which the
  one-orbital path keeps whole as pair terms. At complex coupling it refuses degenerate Casida spectra.
- The split of the backend's cycle-2 difference on the panel into the transfer box, the boson grid and the
  temperature. It needs backend runs at larger boxes.
- The notes' form (`notes_residues`) needs a stable Casida problem, so a spin-orbital start past a triplet
  instability raises UnstableStart there, while the pair-space form runs. At the onset of such an instability
  (Ω_T = 0) the pair eigenproblem is defective, and Σ^(1) in spin orbitals keeps about 5e-10 of its eigenvectors'
  lost digits.
- Complex Coulomb factors, and factors whose integrals are not symmetric, are refused.
- Roots beyond the diagonal equation on the panel. The diagonal equation leaves out ΔΣ's off-diagonal elements, as
  the backend's quasiparticles do. At the panel's settings the full G^(1)'s pole lies 15.3 meV below the diagonal root
  for Ne/6-31G's HOMO and 14.3 meV below for H2O/6-31G's (2026-12-07), more than any of the backend's errors on the
  panel. The other labels were not checked.
