# Closed forms of the Hedin cycles

`src/SingleReference/HedinCycles/closed_forms` writes the cycles of [Hedin's equations, cycle by
cycle](hedin-cycles.md) as finite pole sums. Each object is built from the start's levels, its Coulomb integrals
and the eigenpairs of finite matrices, and is valid at every complex frequency. This makes it the exact reference
of the Matsubara backend on its grids, and it gives the real axis (roots, weights, spectral functions, negative
weight) without an analytic continuation.

Status: milestone 1, cycle 1 from both starts (`'H'` and `'HF'`), at T = 0 and at the backend's temperature, in either
of the backend's readings of W (`w_order`), which agree at cycle 1. Milestone 2, SG-I/L's cycle 2 from `'HF'` at T = 0
(Σ^(2) and χ^(2)), with full residue matrices on small systems and one orbital at a time on the IP panel. Milestone 2b,
SG-Γ/W's cycle 2 from `'HF'` at T = 0 (W^(2) and Σ^(2)), as a pole list on small systems and by contour deformation on
all the IP panel's labels, with its linearized re-screening L as an option (the sections below). Milestone 3, the
diagram sets of every scheme from both starts through cycle 3 at v⁵, with each diagram's value at the backend's
temperature and at T = 0, checked order by order from `'HF'` against the exact self-energy, milestones 1 to 2b and the
backend, and from `'H'` by their counts and their place in the exact set (the section The diagram sets). CB-B2's cycle 2
from `'HF'` at T = 0, the cycle-based scheme with the kernel of BSE(2) on cycle 1's quasiparticle line, one orbital at a
time and with full residue matrices on small systems. Since 2026-12-28 both SG schemes' quasiparticles below the
chemical potential also come from the occupied poles of G^(1) alone, for molecules whose eigenproblem is too large (the
section Cycle 2 on the occupied poles alone), and both schemes also start from COHSEX, quasiparticle self-consistent GW
and hybrid functionals (the section Other starts). The cycle-based cycle 2 as a closed expression (milestone 4) is the
next stage.

**Notation.** The start line has the levels e_p (sorted, in Ha), the chemical potential μ (the backend's mid-gap
value), x_p = e_p − μ, the occupations f_p (the Fermi function at the inverse temperature β, or 1 and 0 at T = 0),
and N orbitals, nocc of them occupied. B^Q_pq (Q = 1 … N_aux) are the real Coulomb factors in the start's orbitals,
with (pq|rs) = Σ_Q B^Q_pq B^Q_rs, and B' is B transposed in its orbital indices. s is the factor of a closed loop (2
for a closed shell in spatial orbitals, 1 in spin orbitals). w is a complex boson frequency and z a complex energy,
so that the backend's points are z = iν_n + μ and w = iΩ_m. Ω_S are the start's excitation energies, with amplitudes
X and Y normalized as XᵀX − YᵀY = 1, without a complex conjugate (section Excitations of negative norm). ΔΣ = Σ^(1) −
Σ^(0) is cycle 1's self-energy against the start's. A pole sum is S(z) = S_∞ + Σ_k R_k / (z − z_k) with constant S_∞,
poles z_k and residue matrices R_k.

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

The diagram sets (milestone 3, the section The diagram sets):

```python
from src.SingleReference.HedinCycles.closed_forms import Start
from src.SingleReference.HedinCycles.closed_forms.mp_system import MPScaling
from src.SingleReference.HedinCycles.closed_forms.diagrams import evaluator, orderings
from src.SingleReference.HedinCycles.closed_forms.diagrams.catalogue import build_catalogue
from src.SingleReference.HedinCycles.closed_forms.diagrams.exact import sigma_diagrams
from src.SingleReference.HedinCycles.closed_forms.diagrams.symbolic import diagram_sets
from src.SingleReference.HedinCycles.matsubara.backend import MatsubaraBackend

mp = MPScaling(system)                     # f and D_HF of a closed-shell System
alg = MatsubaraBackend(mp.at(0.1), 'HF', numerics)  # the System at the coupling 0.1, whose HF line is f
il1, il2 = diagram_sets('sg_il', 'HF', 2, 4)  # SG-I/L's Sigma^(n) - Sigma^(0), n = 1, 2, through v^4, as graph.Sums
exact = sigma_diagrams(4, 'HF')            # the exact Sigma - Sigma^(0) at v^4: 122 diagrams
cat = build_catalogue(order=4, kernel_order=3, cycles=3)
ids = cat.ids('HF', 'sg_gw', 2, 4)         # SG-Gamma/W's cycle 2 at v^4: 62 identifiers
d = cat.sigma[min(ids)]                    # one diagram's canonical form
start = Start.from_backend(alg)
value = evaluator.sigma(d, start, z, alg.grids.beta)  # its Sigma_pq at the energies z, at the backend's beta
value0 = orderings.sigma(d, start, z)      # the same at T = 0
```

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
finite β. A start whose excitations all have real energies has the limit, also where one has a negative norm (section
Excitations of negative norm). At finite β the pairs of a level with itself (and of exactly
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

`realaxis.qp_root` solves the diagonal equation w = e_p + ΔΣ_pp(w) of the backend's quasiparticles exactly, by the
closed forms' one root search (`paired_root`, next section). Of the roots whose weight Z = 1/(1 − dΔΣ_pp/dw) lies
between QP_WINDOW_Z_MIN = 0.5 and CLOSED_FORMS_Z_MAX = 2 it keeps the one nearest the level. The backend does so too,
both since 2026-12-23, and `compare.qp_row` sets the two roots side by side. With `z_max=1` it keeps the root of largest
Z in (0, 1], the rule of both until then. Before the search it merges poles closer than CLOSED_FORMS_POLE_MERGE
(degenerate excitations come out of the non-Hermitian eigensolver with complex eigenvectors, so that only their summed
residue is real) and drops residues below CLOSED_FORMS_RESIDUE_TOL of the largest, which counts as
CLOSED_FORMS_RESIDUE_MAX at most (symmetry-forbidden poles carry residues of rounding size, and the root below each is
one whose weight floating point cannot resolve). A start whose Casida problem is unstable has complex response poles. At
finite β the root is then NaN, with the complex poles of ΔΣ_pp (and the real ones with a complex residue) listed. This
NaN root is the closed forms' flag, and no named warning is raised.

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
  family F3 at the satellites D. `sigma_c_at(z)` evaluates the same sum in its body form. The two halves of each
  partial fraction share one denominator, D_k − (E_m − w_ν) from the poles as listed, so that they cancel to
  rounding where E_m − w_ν nears a satellite. Taken twice in two orders, the denominator differed by one rounding
  step (1.1e-16 Ha) in some bases of the factors, and H4/STO-3G's full list then moved by 2.3e-12 of its largest
  element across a pair 1.4e-3 Ha apart (fixed 2026-12-15).
- `chi()` is χ^(2) in the factors ([P, Q], P the density end), the bubble of the upfolded line closed at Q by the
  upfolded vertex H of the end B^Q: poles at E_m − E_n (one hole, one particle) and at the w_ν, so the TDHF poles stay
  with changed residues and the poles at ±(Ω_V + Ω_T) are new. `chi_at(w)` gives it at one frequency from the occupied
  poles of G^(1) alone (section Sums over the poles without their eigenvectors).
- `coupling` scales the integrals by λ (H(λ) = f + λ (H − f), the (HF) start's levels and orbitals kept), complex λ
  included, for the λ-Taylor coefficients.

Counts: F1 holds up to N1 (n_S + n_S (n_S + 1)/2) poles, F3 N n_S, χ^(2) about N1²/2 bubble poles. The list of one
orbital holds about g times fewer with g irreps on the start (lever L4 in the section on the cost levers). The full
residue matrices are for small systems (1 s for LiH/STO-3G, N1 = 54, 2112 F1 poles). Partial fractions whose poles lie
within CLOSED_FORMS_CONFLUENT_GAP (Ω_S = Ω_V + Ω_T, E_m − w_ν = D_k, E_m − E_n = w_ν) raise ConfluentPoles whatever the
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
  (`solve_qp_equation_poles`) is final.
- Otherwise the complex poles and the whole pairs form a smooth part S_c, real and finite on the real axis away from
  its singular points, the real parts of its poles within CLOSED_FORMS_PAIR_DISTANCE of the axis. The equation is
  F(w) = w − e_p − S_∞ − S_real(w) − S_c(w) = 0, with S_∞ the static part and S_real the sum over the real poles.
  First the real poles' search runs with the singular points added as real poles that carry the smooth part's
  residues there. Newton's method on F then moves its root within the interval between real poles and singular points
  that holds it, and a scan samples F on the intervals within HEDIN_QP_WINDOW of that root (at most
  CLOSED_FORMS_SCAN_INTERVALS on each side, CLOSED_FORMS_SCAN_NODES Chebyshev points each, and five points from 1e-10
  to 1e-3 of the interval from each end) and refines each bracket of a root (a sign change of F, or a turn of F
  that crosses zero) by brentq. The root of largest Z = 1/F′(w) = 1/(1 − S_real′(w) − S_c′(w)) in (0, 1] among these
  is kept. A whole pair within CLOSED_FORMS_PAIR_DISTANCE of the root raises ConfluentPoles, unless its own term at the
  root is at most CLOSED_FORMS_COMPRESS_TOL (until 2026-12-22 whatever its weight). So does no root at all with whole
  pairs present.
- Compression (since 2026-12-08, for the rule above, `z_max` = 1). With more than CLOSED_FORMS_COMPRESS_MIN real poles,
  or with `compress=True`, the search first runs on a shorter list (`compress_far`) about the level e_p + S_∞. The poles
  within CLOSED_FORMS_COMPRESS_WINDOW = 2 Ha of the level stay as they are. The others are grouped by side of the level,
  by the sign of their residue and into geometric bins (d, 1.5 d] of their distance d from the level, starting at d = 2
  Ha (CLOSED_FORMS_COMPRESS_RATIO = 1.5), and each bin of more than CLOSED_FORMS_COMPRESS_NODES = 12 poles becomes the
  12-node Gauss rule of its residues taken as a measure (Lanczos with full reorthogonalization, then the Jacobi matrix's
  eigenvalues and first components). Seen from within 1 Ha of the level a bin's sum is smooth, and the rule reproduces
  it to rounding. A root of the short list within 1 Ha of the level is then polished by Newton's method on the whole
  equation, all poles and S_c included, inside its interval between the whole list's real poles and singular points. It
  is kept when the polish moves it by at most CLOSED_FORMS_COMPRESS_TOL = 1e-8 Ha with Z in (0, `z_max`]. Otherwise the
  search runs again on the whole list, and `out['fallback']` says why. `compress=False` searches the whole list at once.
  The complex poles near the axis enter the short search's starting value through the same rule, and only those within
  the window are points of it. S_c itself keeps them all (2026-12-22). Before, each of them was a point, and the search
  took a time that grows as their number to the power 1.8: 36 s in place of 7 s for HF/cc-pVTZ's HOMO with 1.6e5 of
  them, and 22 minutes in aug-cc-pVTZ with about a million. The roots are the same to the last bit on 22 rows. The short
  list's root decides, so a whole list whose own root lies more than 1 Ha from the level is searched in full only when
  the short list's choice also lies there.
- Weights above one (`z_max`, for every closed form's roots: cycle 1, SG-I/L, SG-Γ/W and CB-B2). The rule above takes Z
  in (0, 1], which presumes a self-energy with positive residues. There the weights of the roots are positive and add up
  to one, so at most one root exceeds a half. With negative residues neither holds. The quasiparticle root can have a
  weight above one, and a near-tangency of F, two roots of opposite weights, can put a second root of large Z far from
  the level. With `z_max` > 1 the root kept is therefore the one nearest the level among the good ones, those with Z
  between QP_WINDOW_Z_MIN = 0.5 and `z_max`: the rule's root and every root within HEDIN_QP_WINDOW = 1 Ha of the level.
  The rule's root is kept bit for bit where it wins, and also where there is no good root. The orbital then has no
  quasiparticle on the real axis, and its root is a satellite. `out['quasiparticle']` tells the two cases apart,
  `out['z_above_one']` tells whether the root kept has Z > 1, and `out['others']` lists the roots given up: the other
  good ones, and the rule's root where it was not kept. `paired_root`'s default `z_max` = 1 is the rule above.
  `realaxis.qp_root`, `SGILCycle2.quasiparticle` and `SGGWCycle2.quasiparticles` pass CLOSED_FORMS_Z_MAX = 2
  (2026-12-23). SG-Γ/W's search by route C starts from SG-I/L's root and takes the root it reaches, whatever its Z.
  - The search (`_roots_near`) samples every interval within 1 Ha of the level, without the scan's cap. Beside a
    complex pole x ± ig the function F changes within g, and the points of a wide interval can pass over the roots
    there. Both searches therefore split an interval wider than CLOSED_FORMS_SCAN_RATIO = 5 times g at x − g, x and
    x + g (since 2026-12-23). Before, 42 of 10139 constructed lists with such intervals lost their quasiparticle root,
    and none does now. 101 rows of eight molecules have the same root to the last digit.
    CLOSED_FORMS_SCAN_CELL = 256 neighbouring intervals share one short sum, the poles near the cell as they are and the
    others as a Chebyshev interpolant of degree CLOSED_FORMS_SCAN_DEGREE = 24 (exact to about 2e-14). The brackets of
    a cell are refined together, and each root is polished on the whole equation. It takes 1.8 s on one thread for
    65000 poles within 2 Ha of the level.
  - Runs before this rule (2026-12-22). In the first (ADA job 1004883) a root above one was not taken. In the second
    (1005850) it replaced the rule's root wherever there was one, which gave up LiCl's quasiparticle at Z 0.935 for one
    root of a near-tangency (Z 1.244 and −1.228) 0.46 Ha below its level. In the third (1006012) the root of largest Z
    in (1, 2], sought in 64 intervals on either side of the level, replaced a rule's root with Z below 0.5.
- Long lists (since 2026-12-23). The rule's search over the whole axis takes a time that grows as the number of poles to
  the power 1.8, also on the compressed list, which keeps up to 6e6 poles within 2 Ha of the level (LiCl in
  aug-cc-pVTZ). With `z_max` > 1 a list of more than CLOSED_FORMS_COMPRESS_MIN real poles is therefore searched within 1
  Ha of its level alone (`_level_root`, `out['branch']` = 'near'), in a time proportional to the number of poles there.
  The poles within 2 Ha of the level stay as they are, and the sum of all others, complex poles and whole pairs too,
  enters as its Chebyshev interpolant of degree 24 on the stretch within 1 Ha of the level (`_FarSum`). All roots there
  are found, the root kept follows the rule of the last item, with the root of largest Z in (0, 1] taken among these,
  and it is polished on the whole equation. A quasiparticle more than 1 Ha from its level is found only with
  `compress=False`, and so is a satellite there. On 25 rows of nine molecules in 6-31G and 6-31+G* the roots are those
  of the search before to 9e-16 Ha and 1.5e-14 in Z, in 6 s in place of 33 s, and SiH4/6-31+G*'s HOMO in its published
  geometry takes 1.5 s in place of 80 s.
- Lists that are not held (since 2026-12-23). The same search needs no list of the far poles, only their sum at the 25
  interpolation points. `sigma_near(p)` gives Σ^(2)_pp near its level as a `NearPoleSum`: the poles within 2 Ha of the
  level, and the sum of the others, into which each block of the list goes as it is made, on the forked workers. A
  row of CO2 in aug-cc-pVTZ has 8.9e9 poles, 284 GB at 32 bytes each, of which 2e5 lie that near. `quasiparticle(p)`
  takes it by itself for a list of more than CLOSED_FORMS_LIST_MAX = 1e7 poles (`pole_count(p)` counts them), and
  `near=True` or `near=False` asks for either. It holds within 1 Ha of the level, on the real axis and up to about
  0.1 Ha from it, so the rule with `z_max` = 1, the scan and `compress=False` need the whole list. On Ne in
  aug-cc-pVTZ (6.8e6 poles a row) both ways give the roots of ADA job 1004926 to 2.3e-12 Ha, with 129 and 1180 poles
  held and 0.2 in place of 1.1 GB of memory. The near list's roots solve the equation to 8e-15 Ha, and the whole list's
  to 2e-12, since residues below 1e-12 of its largest are dropped from it. On HF in aug-cc-pVTZ (1.3e8 poles a row)
  this moves the HOMO's root by 1.2e-10 Ha (ADA job 1006006). A contour integral that holds no pole list (route C below
  with `rescreening='none'`) has the near list's root as the right one, to 4e-13 Ha.

The other near coincidence, a TDHF energy Ω_S at a small distance d from a sum Ω_V + Ω_T of two others, stays two poles
on the one-orbital path. They carry residues of opposite sign and about 1/d in size, which cancel in the sum. The
number of such triples grows like n_S³, so in aug-cc-pVTZ about one a molecule lies within 1e-6 Ha by accident (CO, CS,
BeO and LiCl have two to five). With one Ω_S of HF moved onto a sum, the rows stay within 4e-11 Ha of those beside it,
down to d = 1e-9 Ha in 6-31G and 6-31+G* and 1e-8 Ha in aug-cc-pVDZ (2026-12-22). Closer than CLOSED_FORMS_TRIPLE_GAP
the path raises ConfluentPoles.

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

## SG-Γ/W's cycle 2

`closed_forms.sg_gw_cycle2` gives SG-Γ/W's cycle 2 from `'HF'` at T = 0 by two routes, `SGGWCycle2` (route A, a pole
list) and `SGGWContour` (route C, contour deformation). Both build on milestone 2's `SGILCycle2` of the same start and
coupling and leave it unchanged. The derivation is section 11 of the same PDF. Symbols beyond those of the sections
above: χ^(1) is cycle 1's density response in the factors, χ^(1)_PQ(w) = s Σ_ab B^P_ab δρ[B^Q](w)_ab (the first index
at the density end, the second at the vertex), and M^(1) = 1 + χ^(1) is cycle 1's screening there, so that
W^(1) = Σ_PQ B^P M^(1)_PQ B^Q. χ^(2)_IL is SG-I/L's density response at cycle 2 (`SGILCycle2.chi`),
Δχ = χ^(2)_IL − χ^(1) its change from cycle 1, and M_Δ = (1 − Δχ)^−1 the re-screening. f_m = 1 for Re E_m < μ and 0
above is the occupation of the pole E_m of G^(1), w_ν are the poles of SG-I/L's upfolded vertex H, and H_ν[B^Q] is
its residue at w_ν for the end B^Q.

SG-Γ/W's vertex at the end B^P is Σ_Q M^(1)_QP times SG-I/L's vertex at the end B^Q (the derivation's per-end
identity). Its screening at cycle 2 is therefore M^(2) = M^(1) M_Δ, and W^(2) = Σ_PQ B^P M^(2)_PQ B^Q.
Σ^(2) − Σ^(0) is the change of Σ_H + Σ_x on G^(1)'s density, as in SG-I/L, plus SG-I/L's closure term Σ^(2)_c with
the re-screened ends Σ_Q B^Q M_Δ(w)_QP in place of the ends B^P.

Route A, the pole list (`SGGWCycle2`). Δχ is a pole sum, Δχ(w) = Σ_j a_j b_jᵀ / (w − d_j). Its poles closer than
CLOSED_FORMS_POLE_MERGE are merged with their residues summed, each merged residue is factored by its singular values
into vectors a_j at the density end and unit vectors b_j at the vertex end, and singular values below
CLOSED_FORMS_RANK_TOL of the largest of all residues are dropped (residues that vanish by symmetry). The boson matrix
𝔹_ij = d_i δ_ij + b_iᵀ a_j (`boson_matrix()`, n_P × n_P with n_P the number of pairs a_j, b_j) has the eigenvalues
Ω^(2)_x and the right and left eigenvectors r_x and l_x, with l_xᵀ r_y = δ_xy. With p_x = Σ_j (r_x)_j a_j and
q_x = Σ_j (l_x)_j b_j,

    M_Δ(w) = 1 + Σ_x p_x q_xᵀ / (w − Ω^(2)_x),   M^(2)(w) = 1 + Σ_x M^(1)(Ω^(2)_x) p_x q_xᵀ / (w − Ω^(2)_x).

The Ω^(2)_x are the poles of W^(2), SG-Γ/W's neutral excitations at cycle 2, and `screening_poles()` gives M^(2) − 1
as a pole sum over them. By the derivation's lemma, b_jᵀ M_Δ(d_j) = 0 at each pole d_j of Δχ. So M^(2) has no pole at
the TDHF energies ±Ω_S, where M^(1) and Δχ have one, and W^(2) holds no TDHF pole. For the same reason the poles w_ν
of the vertex cancel in Σ^(2)_c (the derivation's family (iii)), provided H_ν[B^Q], as a vector over Q, lies in the
span of the vectors b_j of Δχ's residue at w_ν. The span test checks this at construction: `span_residual` is the part
of the H_ν outside that span relative to the largest H_ν, and above CLOSED_FORMS_SPAN_TOL the system is refused. What
remains of Σ^(2)_c is a pole sum, with the family (i) at E_m − Ω^(2)_x for f_m ≠ h_x (the boson occupation h_x is 1
for Re Ω^(2)_x < 0 and 0 above) and the family (ii) at the satellites D_k. Each Ω^(2)_x needs one vertex H of the end
Σ_Q (p_x)_Q B^Q and its product with the left eigenvectors L_m.

𝔹 is not symmetric and the residues of Δχ have both signs, so some Ω^(2)_x come in complex conjugate pairs, also
where G^(1) has no complex pole: 14 of the 228 on linear H4/STO-3G and 6 of 1082 on LiH/STO-3G, and 102 of 2001 on
H2O/STO-3G, none within 0.6 Ha of zero (2026-12-09). SG-Γ/W's density response at cycle 2, M^(2) − 1, then has no
Lehmann form (real poles with residues of one sign). h_x follows the real part, as f_m does for G^(1), and Σ^(2) has
complex poles in conjugate pairs, which `paired_root` takes as a smooth part on the real axis.

Refused and confluent cases. An Ω^(2)_x within CLOSED_FORMS_POLE_MERGE of a pole w_ν of the vertex, where SG-I/L's
family F1 returns, raises ConfluentPoles, and so does a pole E_m − Ω^(2)_x within CLOSED_FORMS_CONFLUENT_GAP of a
satellite D_k in the full residue matrices (the one-orbital path keeps such a pair whole as a pair term, as SG-I/L's
does). An Ω^(2)_x whose real part lies within CLOSED_FORMS_CONFLUENT_GAP of zero, a pole of W^(2) on the path of the
transferred frequency's integral, raises UnstableScreening. A defective 𝔹, whose eigenvectors' condition number
exceeds CLOSED_FORMS_DEFECTIVE_COND, and a failed span test raise ValueError. Farther from w_ν the residue at
Ω^(2)_x is a ratio of two small numbers that loses about 1e-16/|Ω^(2)_x − w_ν| of its digits. LiH/STO-3G has an
Ω^(2)_x 1.3e-8 Ha from a pair sum Ω_V + Ω_T, and H2O/STO-3G one 1.2e-8 Ha from one.

Unstable screening. The poles of W^(2) are the zeros of D(w) = det(1 − Δχ(w)). At weak coupling each lies close to a
pole of Δχ, on its side of the imaginary axis. Where one has crossed the axis since, W^(2) diverged at an imaginary
frequency (or at zero) on the way from weak coupling, and Σ^(2) is no longer the continuation of weak coupling's. The
transferred frequency's integral, and with it the limit T → 0 of Σ^(2), exists as long as no pole lies on the axis, but
only temperatures far below the real part of the crossed pole come near it. D tends to 1 at infinity and D(−iν) =
D(iν)\*, so the argument principle on the right half plane gives the net number of poles that have crossed into it,

    N = [arg D(0) − arg D(iν → i∞)] / π,

from the turn of the phase of D over route C's nodes, for one pair irrep at a time (`crossed_poles`, since 2026-12-23).
Route A counts the poles of W^(2) and of Δχ with a positive real part on its lists. Both keep the number (`crossed`,
without its sign) and raise the named flag `'hedin_screening_unstable'` where it is not zero. On 490 random four-level
models the two numbers are the same, among them models with the pole on either side. An eigenvalue of Δχ(0) above 1, the
criterion of the first version, is a sign of a crossed pole and no more: of 1390 such models 15 have one with N = 0, and
one has N = 2 without it. At zero alone the sign of D tells whether N is odd. BN/6-31+G\* has N = 1, with the eigenvalue
1.20 and the pole 0.0014 + 0.0167i Ha. N is zero for C2 in 6-31+G\* and aug-cc-pVTZ (largest eigenvalues 0.66 and 0.64),
CH2O/6-31+G\* (0.10), and N2, HF and Ne in aug-cc-pVTZ (0.10, 0.02 and 0.01).

A pole beside the axis also needs a fine grid. The phase of D turns by about π within the pole's distance from the axis,
so the largest turn between two neighbouring nodes (`SGGWContour.phase_step`, in units of π) shows a pole that the grid
does not resolve. Above CLOSED_FORMS_CD_PHASE_STEP = 0.1 the named flag `'hedin_contour_grid_coarse'` says that Σ^(2)
and N can be wrong. On the 490 models the default grid's Σ^(2)_pp is within 1.1e-6 Ha of route A's on the 432 below that
bar, off by more than 1e-6 Ha on 56 of the 58 above it, and by up to 1e-3 Ha where the turn is 0.1 to 0.2.

The turn misses one case. Two turns of π between the same two nodes can add up to 2π, which the nodes do not show, for
instance those of a pole of Δχ and a pole of W^(2) on opposite sides of the axis. N is then wrong by two, and no flag is
raised. On a grid of 35 nodes this happened for 9 of 333 made-up responses without a flag, and for none of 357 whose
complex poles of Δχ keep 0.02 Ha or more from the axis (2026-12-24). In all nine the matrix (1 − Δχ(iν))⁻¹ showed it,
expanded in five Legendre polynomials on each piece of the grid: on one piece the last two coefficients reached 0.05 to
0.2 of the largest. The runs in aug-cc-pVTZ halve a piece where they exceed 0.005.

Ne and Ar, where the span test fails. Ne/6-31G and Ar/6-31G with the IP panel's frozen cores (1s, and 1s to 2p) have a
threefold TDHF multiplet of excitations from the occupied p shell to the virtual one, coupled to the angular momentum 1
(Ω = 1.84643 Ha on Ne and 0.91927 Ha on Ar). With the p orbitals x_i R(r) and x_j R′(r) of the two shells (x_i the
Cartesian coordinates, R and R′ one radial function per shell), its transition density Σ_ij (X + Y)_ij x_i x_j R(r)
R′(r) vanishes at every point, since its amplitudes are antisymmetric in i and j. So W^(1) has no pole at Ω, and Δχ has
no residue at the two-boson energies ±2Ω of the multiplet's six pairs, where the vertex, through its exchange part,
keeps residues of 4.1e-2 to 4.7e-2 (Ne) and 3.0e-2 to 3.1e-2 (Ar) of its largest, the value depending on the run
(on one thread or four, presumably through the basis the eigensolver picks inside degenerate multiplets, not checked).
The span test fails by these amounts, against at most
3.1e-12 on H4, LiH and H2O in STO-3G, and route A refuses both labels. There the vertex's poles stay in Σ^(2), with
their residues re-screened by M_Δ(±2Ω), which route A does not list. Route C makes no assumption on the vertex's poles
and reaches both labels.

Cost. n_P ≤ 2 N1_o N1_v + 2 n_S + 2 n_S (n_S + 1), with N1_o and N1_v the numbers of poles of G^(1) below and above μ.
The dense eigensolver holds about 48 n_P² bytes (the complex matrix and both sets of eigenvectors), 47 GB at n_P = 3.1e4
on one ADA node. That covers the small systems and 8 labels of the IP panel, He/cc-pVDZ, H2/cc-pVDZ, He/cc-pVTZ, and Ar,
Ne, BeH2, HCl and HF in 6-31G. Of these route A refuses Ne, Ar and HF by the span test and HCl by the confluence rule of
milestone 2's χ^(2) (the section on the IP panel at cycle 2). Measured, n_P (its bound) is 228 (248) on H4, 1082 (1456)
on LiH and 2001 (2660) on H2O in STO-3G, 130 (248) on He/cc-pVDZ, 1578 (1998) on H2/cc-pVDZ, 2358 (5486) on He/cc-pVTZ
and 9608 (18520) on BeH2/6-31G, and before their refusal 1090 (9824) on Ne/6-31G and 1102 (9824) on Ar/6-31G. `sigma()`
gives the full residue matrices, for small systems (2280 poles of the family (i) and 16 of (ii) on H4, 25968 and 48 on
LiH). `sigma_diagonals(ps)` gives the pp elements of the orbitals ps in one pass over the Ω^(2)_x, with the N Coulomb
ends (pt|··) in place of the N_aux factors as in SG-I/L's one-orbital path, and `quasiparticles(ps)` their roots by
`paired_root`.

Route C, contour deformation (`SGGWContour`). It gives the pp element of Σ^(2)_c at a real point ω without the boson
matrix, from the closure over the imaginary transferred frequency iν. With G^(1)(z) = Σ_m R_m L_mᵀ / (z − E_m) on its
first N rows and columns,

    (Σ^(2)_c)_pp(ω) = Σ_m ∫ dν/2π N_m(iν) / (ω − E_m + iν) − Σ_m s_m(ω) N_m(E_m − ω),
    N_m(w) = −Σ_Q (B^Q R_m)_p [L_mᵀ Y^Q(w) J(ω)]_p,

with (B^Q R_m)_p = Σ_u B^Q_pu (R_m)_u over the orbital rows u of R_m, Y^Q(w) the vertex H(w) of the re-screened end
Σ_P B^P M_Δ(w)_PQ less the bare end B^Q in its orbital block (that part is Σ_x's), J the incoming leg of the SG-I/L
section, and s_m(ω) = −1 for ω < Re E_m < μ, +1 for μ < Re E_m < ω and 0 otherwise (the poles of G^(1) that the
deformation crosses). The poles of W^(2) do not move with ω and never cross, the complex ones included.

A pole of G^(1) is subtracted when the deformation crosses it or when its real part lies within the larger of
CLOSED_FORMS_CD_NEAR and CLOSED_FORMS_CD_NEAR_RATIO |Im(ω − E_m)| of Re ω. The grid then integrates
[N_m(iν) − N_m(E_m − ω)] / (ω − E_m + iν), and the part taken out joins the residue as N_m(E_m − ω)(f_m − ½) exactly,
since ∫ dν/2π (y + iν)^−1 = sign(Re y)/2 for a complex y as for a real one (a shift of ν by Im y). The code adds
N_m(E_m − ω)[(f_m − ½) − σ(ω − E_m)] to the grid's sum, with σ(y) the grid's value of that integral, so the result is
continuous across the poles of G^(1), the complex ones included, and the grid never resolves a width set by ω − E_m.
The grid (`contour_grid`) is
Gauss–Legendre, with CLOSED_FORMS_CD_TAIL_NODES nodes on [0, ν_lo], CLOSED_FORMS_CD_NODES on each panel of width at
most CLOSED_FORMS_CD_PANEL in ln ν up to ν_hi, and CLOSED_FORMS_CD_TAIL_NODES in ν_hi/ν beyond. ν_lo is
CLOSED_FORMS_CD_NEAR/4 = 0.005 Ha, and ν_hi is twice the largest of the spread of the poles of G^(1) and its
satellites, 2 max Ω_S and CLOSED_FORMS_CD_NEAR, which gives 64 to 88 nodes on the systems of the checks. At a real ω
the integrand's pole of a real E_m lies on the imaginary ν axis, at the distance π/2 from the real axis in ln ν at
every scale, so the error per panel is the same from 0.005 Ha to the core levels. A complex E_m puts it at
ν = Im(E_m − ω) + i Re(ω − E_m), at the angle arctan(|Re(ω − E_m)| / |Im(ω − E_m)|) from the real axis in ln ν, which
the window keeps above arctan 3 = 1.25. On the default grid a pole at the window's edge leaves at most 1.8e-12 of
error in ∫ dν/2π (y + iν)^−1 for |Im E_m| from 0.02 to 3 Ha, while the real distance below CLOSED_FORMS_CD_NEAR alone
leaves 4.1e-7 at |Im E_m| = 0.04 Ha and 6.6e-3 at 0.1 Ha (the review of 2026-12-09, finding A1, which also found that
the window had been the complex distance |ω − E_m| < CLOSED_FORMS_CD_NEAR, blind to a pole with |Im E_m| above it).

Δχ at the nodes is computed once, one χ^(2)_IL (`chi_at`) and one N_aux × N_aux inverse per node. Each point ω costs one
more of each per group of subtracted poles within CLOSED_FORMS_POLE_MERGE of each other (degenerate levels), χ^(2)_IL
then on the workers too (lever L2 in the section on the exact cost levers). `chi_at` meets the vertex with the N1_o
occupied poles of G^(1) alone, in about 2 N_aux N1_o N n_S (N + n_S) operations, over g² with g irreps on the start
(lever L4). The sum over m in the integral is a resolvent, and an orbital takes one pass over the nodes for all points
within CLOSED_FORMS_CD_WINDOW of its level (both in the section Sums over the poles without their eigenvectors).
`contour_grid` and `response_change_at` (Δχ at one frequency) may run outside the class, in parallel over the nodes, and
pass the grid and Δχ at its nodes to `SGGWContour.from_cycle`. That Δχ must belong to the same cycle: it is a matrix in
the Coulomb factors, whose signs and order within a degenerate set another run need not repeat. `with_rescreening`
reuses Δχ at the nodes, the most of the build's cost. The coupling must be real and positive, since M_Δ(−iν) is taken as
the complex conjugate of M_Δ(iν).

`quasiparticle(p)` solves w = e_p + (Σ^(2) − Σ^(0))_pp(w) by Newton's method from SG-I/L's root (`newton_root`). The
element is real at real w, so one evaluation at x + ih, with x real and h = CLOSED_FORMS_CD_NEWTON_STEP, gives its value
at x as the real part and its slope there as the imaginary part over h, both up to order h². A step takes one
evaluation, and Z takes none of its own. From the second point on, the parabola through the last point's value and slope
and the slope at the point before it gives the root, and the cubic that takes in the value there too corrects the slope
at that root, which gives Z. The search ends when this correction changes Z by less than CLOSED_FORMS_CD_NEWTON_TOL of
its value, or when a step is shorter than that number in Ha. Beside a pole of small weight Σ_pp is so steep that either
test can hold where the equation is off by Hartrees, so an end with |Z| below CLOSED_FORMS_CD_NEWTON_Z_MIN counts as
none. The root and Z are NaN then, and without an end after CLOSED_FORMS_CD_NEWTON_MAX_ITER evaluations. No step is
longer than CLOSED_FORMS_CD_NEWTON_REACH, since an evaluation far from the gap takes many re-screenings.
From SG-I/L's root a root of SG-Γ/W took 2 evaluations on the valence levels and 2 to 4 on the inner levels of H4, LiH
and H2O in STO-3G and of Ne and HF in 6-31G (2026-12-22). The secant search with a four-point difference for Z that it
replaced took 8 to 11, with the same roots to 6e-13 Ha, and missed Z by 5e-6 on LiH's Li 1s, close to satellites. Each
evaluation takes one re-screening per group of subtracted poles: one for the HOMO, and more for a lower level, which has
more poles of G^(1) between its root and μ (8 groups for HF/6-31G's 2σ level).

Without a pole list this replaces the root rule of the real axis (the root of largest Z among all roots). The search
assumes no pole of Σ between SG-I/L's root and SG-Γ/W's, which holds for the frontier orbitals of the checks, and no
bracket guards it. Route A checks it where it runs. Route C gives no pole list. A complex pair of W^(2) adds no residue,
but one close to the imaginary axis makes M_Δ(iν) sharper there than the default grid resolves, and only an unstable
screening gives a warning (last section). Route C makes no assumption on the vertex's poles, so it reaches Ne and Ar
unchanged. With `rescreening='none'` (M_Δ = 1) it is SG-I/L's cycle 2 by the same deformation, a
check against milestone 2's exact pole list that keeps every pole of the vertex.

The linearized re-screening L (`rescreening='linear'`, an option of route C). L keeps the first two terms of M_Δ = 1 +
Δχ + Δχ² + …, M_Δ,L = 1 + Δχ. With P^(1) and P^(2) the polarizabilities of cycle 1 and of SG-Γ/W's cycle 2 in the
factors, Δχ = (P^(2) − P^(1)) M^(1), so that W^(2)_L = W^(1) + W^(1) δP W^(1) with δP = P^(2) − P^(1). Everything else
is SG-Γ/W's. W^(2) − W^(2)_L = W^(1) δP W^(1) δP W^(2) is of order λ⁷ from (HF), so L equals SG-Γ/W through λ⁶. L has no
boson matrix and no complex pole that G^(1) does not give it. Its screening M^(1)(1 + Δχ) has a double pole at each ±Ω_S
that SG-Γ/W moves at first order, the first term of the expansion of the moved pole. 1 + Δχ has no zero along Δχ's
residues, so the vertex's poles stay in Σ^(2)_L, as double poles at E_m − w_ν, with simple poles at E_m − d_j for the
other poles d_j of Δχ. Σ^(2)_L is then not a sum of simple poles, and route A does not carry it. Route C needs only
M_Δ,L in place of M_Δ. On H4, LiH and H2O in STO-3G the HOMO root of L less SG-Γ/W's is −0.93, +0.28 and +0.93 meV,
where SG-Γ/W less SG-I/L is +37.5, +48.7 and −16.7 meV, and on eight rows of five IP panel labels (He and H2 in cc-pVDZ,
Ne, BeH2 and HF in 6-31G) L stays within 0.97 meV of SG-Γ/W (2026-12-09). L needs no n_P × n_P eigenproblem, route A's
memory wall, and by route C it costs SG-Γ/W's less one N_aux × N_aux inverse per node.

```python
from src.SingleReference.HedinCycles.closed_forms import SGGWContour, SGGWCycle2, SGILCycle2

il = SGILCycle2.from_backend(alg)            # or SGILCycle2(start) for an 'HF' Start
gw = SGGWCycle2.from_cycle(il)               # route A, also SGGWCycle2(start) or SGGWCycle2.from_backend(alg)
W2 = gw.screening_poles()                    # M^(2) - 1, a PoleSum over (N_aux, N_aux) at the poles of W^(2)
sigma2 = gw.sigma()                          # Sigma^(2) - Sigma^(0), a PoleSum (small systems)
[(root, sigma_pp)] = gw.quasiparticles([p])  # one orbital: the root and the 1 x 1 PairedPoleSum it solved
c = SGGWContour.from_cycle(il)               # route C, rescreening='resummed' (SG-Gamma/W)
root_c, count = c.quasiparticle(p)           # the root from SG-I/L's with its Z, and the evaluations of Sigma
value = c.sigma_at(p, w)                     # (Sigma^(2) - Sigma^(0))_pp at a real point w
lin = c.with_rescreening('linear')           # L on the same grid, reusing dchi at the nodes
```

## The exact cost levers

SG-I/L's pole list of one orbital (`sigma_c_diagonal`), its χ^(2) at one frequency (`chi_at`) and route C carry the
levers of the Christmas sizing's cost note (2026-12-21). L1, L2 and L3 change the order of the sums and nothing else, L4
(2026-12-22) leaves out what the point group sets to zero, and L5 gave way to the occupied poles alone (2026-12-23, the
next section). The whole pole list (`sigma`) and the whole χ^(2) (`chi`) build their arrays as before, without the point
group.

- **L1.** The term of the boson block in the vertex's products, one n_S × n_S matrix per side (occupied or virtual
  satellite orbital), is one matrix product per end and side. numpy's einsum ran it off BLAS, its index r being in both
  operands.
- **L2.** `SGILCycle2(start, coupling, workers)` forks `workers` processes over the pole list's 2 n_S unit poles (the
  TDHF poles w_ν = ±Ω_S, which the pole list takes one at a time), taken in CLOSED_FORMS_FORK_BLOCKS fixed blocks,
  and over the two stages of χ^(2) at one frequency, first the parts of its resolvents (next section), then the chunks
  of ends of L3. Route C (`SGGWContour(..., workers=...)`, or the cycle's `workers`) forks them over its nodes, for Δχ
  and for each orbital's pass, and at a point off the grid over the chunks of the re-screened ends of all irreps
  together (`sg_il_cycle2.each_task` over `processes.fork_ranges`). The nodes and the parts are dealt out in turn, the
  first to worker 1, the second to worker 2 and so on, since the ones that take the most time lie side by side, the
  nodes at the smallest frequencies. A worker never forks again, so a node runs on one worker as a whole, while the
  points off the grid, which the root search takes one after another, have all of them. The children read R and L
  without copying them and write their results into shared memory, each under one BLAS thread. The blocks fix the order
  of the sums whatever the number of workers, and each chunk of ends fills its own rows, so the workers give the serial
  numbers bitwise where the serial run has one BLAS thread too. The serial run holds its eigenvectors in row order as
  the shared arrays do, since some BLAS kernels round a column-ordered array differently.
- **L3.** The blocks of the vertex H are built a chunk of ends at a time (the unit poles, the Coulomb ends (pt|··),
  χ^(2)'s ends Q and route C's re-screened ends) and its left products Lᵀ H taken a chunk of poles m of G^(1) at a
  time, about `chunk_mb` MB each in each process (the cycle's attribute, CLOSED_FORMS_CHUNK_MB by default). The ends of
  χ^(2) and of route C are the tasks of the forked workers, so their chunks take at most CLOSED_FORMS_ENDS_MB = 8 MB
  (since 2026-12-23). With chunks of 256 MB all ends of a pair irrep of Ne in aug-cc-pVTZ were one task. The pole
  list's part Σ_tm R_tm (−f_m) [L_mᵀ H_∞,t]_k, with H_∞,t the vertex of the Coulomb end t at infinite frequency, sums
  over the poles first, W = L diag(−f) R_nᵀ with R_n the orbital rows of R, so that each end t meets its own column of
  W alone.
- **L4.** The point group's blocks (`closed_forms/point_group.py`), where the System carries the irreps of its orbitals
  (`System.irreps`, on the start `Start.irreps`). In an Abelian point group, D2h or one of its subgroups, each orbital p
  has one irrep h(p), an integer label, and labels multiply by XOR (^). In spin orbitals the label holds the spin as one
  more bit. The start cuts the Coulomb factors within each pair irrep, so that each factor F^Q lies on the pairs (p, q)
  of one pair irrep h_Q = h(p) ^ h(q), and refuses factors that do not. The TDHF is then solved one pair irrep at a
  time, and each excitation S has the irrep h(S) of its pairs. The upfolded matrix H1 couples only rows of one irrep,
  h(p) for the orbital p and h(r) ^ h(S) for the satellite (r, S), so its eigenproblem is solved one irrep at a time, on
  the forked workers, and each pole E_m of G^(1) has one irrep h(m). Last, the vertex H of an end on the pair irrep h_g
  couples the rows of an irrep h to the columns of h ^ h_g alone. The sums leave out what this sets to zero:
  - in the pole list of the orbital p the poles at ±Ω_S take only the poles m with h(m) = h(p) ^ h(S), those at
    ±(Ω_V + Ω_T) only those with h(m) = h(p) ^ h(V) ^ h(T), and D_k only the satellites of the irrep h(p). The other
    combinations have no residue and are not listed,
  - χ^(2)_PQ couples only factors of one pair irrep, and in it only the poles m and n with h(n) = h(m) ^ h_Q,
  - a point off route C's grid re-screens only the factors that its subtracted poles meet, those with
    h_Q = h(m) ^ h(p).

  With g irreps of equal size H1's eigenproblem and χ^(2) cost g² times less, and a pole list is g times shorter. A
  molecule without irreps takes the same code with one block, whose list has the order and the length it had. With
  irreps the order of the list depends on `chunk_mb`, the poles do not.
- **L5** (until 2026-12-23). χ^(2)(w) took the sandwich Lᵀ H R only between occupied and empty poles of G^(1), where the
  bubble factor (f_n − f_m) / (w − E_m + E_n) is nonzero, and closed each chunk at once with that factor and the orbital
  rows of R and L. What stays of it is the order of the poles. Those of an irrep are held in three runs, each in the
  order of their real parts: the occupied ones, the empty ones and those that do not reach the orbitals. So a set is a
  slice of R and L, a view rather than a copy for each chunk of ends, in each of route C's workers (the levers' review
  of 2026-12-21, finding A1).

Two choices came with L4 and hold without a point group too, both of them exact:
- The eigenvectors are held in real arithmetic. At a real coupling H1 is a real matrix, and its few complex poles come
  in conjugate pairs. R and L are then real arrays, with the imaginary parts of the vectors of those pairs apart, which
  takes half the memory. A product of a real and a complex matrix is taken as two real ones, half the work of the
  complex product that numpy makes of it.
- A pole of G^(1) whose right and left vectors have no part on the orbitals (below CLOSED_FORMS_RANK_TOL of the largest
  of its irrep) is left out of χ^(2), where it enters with that part as a factor.

The pairs E_m − w_ν = D_k within CLOSED_FORMS_CONFLUENT_GAP are found before the workers start, on the satellite
levels D_k sorted by their real parts and with the dense test's own arithmetic (`near_pairs`), and closed after them.

The merge of coincident poles before a root search (`realaxis.pole_groups`, section The real axis) compares no pairs
either. Sorted by the real and then the imaginary part, the poles fall into runs, whose real parts follow each other
within CLOSED_FORMS_POLE_MERGE, and a run with complex poles into cells, whose sorted imaginary parts do. A run or a
cell in which each pole lies within that distance of the one before it is one group, and only a cell with a wider step
is searched pole by pole. The groups are those of a comparison pair by pair, whose cost grows with the square of an
atom's degenerate sets: Ne's list in aug-cc-pVTZ has about 6e7 poles, up to about 7000 of them at one energy to
rounding, so more than 1e10 pairs, and with that comparison a row took three hours on ADA (job 1004926).

On H2O/6-31+G\* (N1 = 1449, one BLAS thread) the HOMO's pole list took 75.9 s at a peak of 773 MB before the levers,
and with them 28.8 s at 552 MB on one worker and 18.2 s on two, with the same root to 1e-16 Ha. χ^(2) at one point
took 27 s at a peak of 0.5 GB, where the whole sandwich held three arrays of 3.4 GB at once. On Ne/aug-cc-pVDZ
(N1 = 1606, 2.2e6 poles, one BLAS thread) the HOMO's root took 82.5 s with the pairs of poles compared one by one and
11.5 s without, bitwise the same, and χ^(2) at one point for 40 of its ends in 20 chunks took 14.4 s on one worker and
4.5 s on four.

L4 and the choices beside it took these times (in s) on one BLAS thread of a workstation (2026-12-22, χ^(2) still by
L5), before and after, for the TDHF and H1, χ^(2) at one point for all its ends (before, and for HF in aug-cc-pVTZ:
scaled up from 3 to 16 of them), the HOMO's pole list, and the HOMO's rows at one node of route C:

| molecule, basis | N1 | irreps with orbitals | TDHF and H1 | χ^(2) at one point | the HOMO's list | one node | poles listed |
|---|---|---|---|---|---|---|---|
| Ne, aug-cc-pVDZ | 1606 | 7 | 2.45, 0.07 | 38, 0.23 | 10.0, 0.12 | 3.5, 0.04 | 2.1e6, 2.2e5 |
| HF, 6-31+G\* | 1159 | 4 | 0.96, 0.09 | 12.8, 0.49 | 5.9, 0.12 | 2.3, 0.08 | 2.0e6, 4.6e5 |
| N2, cc-pVDZ (frozen core) | 2756 | 8 | 14, 0.30 | 286, 2.1 | –, 0.33 | 27.7, 0.16 | –, 1.7e6 |
| Ne, aug-cc-pVTZ | 7425 | 8 | –, 3.8 | –, 20.6 | –, 1.8 | –, 1.3 | –, 6.9e6 |
| HF, aug-cc-pVTZ | 17476 | 4 | –, 176 | –, 1258 | not run | –, 81 | 1.4e8 by the count |

The HOMO of Ne/aug-cc-pVTZ took 3.0 s with its root, at a peak of 1.1 GB for the four steps, and has the root and the Z
of the same row without the point group (ADA job 1004926) to the 12 and 10 digits printed.

`test_hedin_closed_forms_levers` checks L1 and χ^(2) against the forms they replace, and L2 and L3 against other
settings of the new code: one worker, chunks of one end and one pole, and 3 fork blocks, which put several unit poles in
a block where the default puts one on its molecules. The merge is checked against its rule pair by pair.
`test_hedin_closed_forms_irreps` checks L4 against the dense paths of the same cycle, which use no irrep, and against
one block. The pole list and route C are checked against paths without the chunks and the forks by
`test_hedin_closed_forms_cycle2` (the one-orbital path against the whole pole list's element) and
`test_hedin_closed_forms_sggw` (route C against route A).

## Sums over the poles without their eigenvectors

Since 2026-12-23 the two most expensive sums over the poles E_n of G^(1) take no eigenvector of the upfolded matrix H1
(`closed_forms/resolvent.py`). A sum over all poles is a resolvent. For a vector u on the rows of one irrep, u_P its
part on the orbitals and u_S on the satellites,

    Σ_n R_n (L_nᵀ u) / (z − E_n) = (z − H1)⁻¹ u,   whose orbital part is   M(z)⁻¹ [u_P + C̄ (z − D)⁻¹ u_S],
    M(z) = z − e − C̄ (z − D)⁻¹ C,

with e and D the levels and the satellites and C̄ and C the couplings of H1. M(z), the inverse of G^(1)(z), has as many
rows as the irrep has orbitals. The transposed matrix gives the sums over L_n (R_nᵀ u).

**χ^(2) from the occupied poles alone** (`chi_at`). The bubble runs over the pairs of one occupied and one empty pole.
For an occupied m the sum over the empty n is the one over all n less the one over the occupied n, and the same holds
with m and n exchanged. The two sums over the pairs of occupied poles cancel each other, so that

    χ^(2)_PQ(w) = s Σ_ab F^P_ba Z^Q_ab,
    Z^Q_ab = Σ_(m occ) R_am [L_mᵀ H^Q (E_m − w − H1)⁻¹]_b + Σ_(n occ) [(E_n + w − H1)⁻¹ H^Q R_n]_a L_bn,

with F = √λ B the Coulomb factors at the coupling λ and H^Q the vertex of the end F^Q at the frequency w. The vertex
meets the N1_o occupied poles alone, and the product over the pairs of poles is gone.

This form loses digits near zero frequency if nothing is done. Each occupied pair enters both sums with a term of size
1/(w − E_m + E_n), and the numerical energies carry errors δE of about 1e-13 Ha, which leave δE/|w − E_m + E_n|² where
the two terms should cancel. At w = 1e-4 i, near route C's smallest node, 4e-5 of χ^(2) was wrong on H2O/STO-3G. The
pairs with |w − E_m + E_n| below CLOSED_FORMS_OCCUPIED_GAP = 0.1 Ha are therefore left out of both sums. For a resolvent
this means taking the poles n of these pairs out of the vector before the solve and once more out of the solution, which
removes the rounding that the first step leaves along R_n. Satellites within CLOSED_FORMS_SATELLITE_GAP of z stay
unknowns of the linear system, so that no large inverse distance enters. Against the bubble form the largest error on
H4, LiH and H2O/STO-3G and Ne, HF and H2O/6-31G from 1.3i down to 1e-4 i was 4e-5 without the gap, 4e-9 at 0.01 Ha,
2e-10 at 0.03 Ha and 7e-12 at 0.1 Ha.

The resolvents of one frequency, one for each occupied pole and sum, are built before the ends. Each holds the inverse
of M(z) and the weights of the satellites, `Resolvent.PART` = 32 of them are one task, and the forked workers of L2
share the tasks and write into shared arrays (since 2026-12-23, before that one process built them all). On six workers
of a workstation χ^(2) of one pair irrep at one frequency takes 0.38 s for Ne in aug-cc-pVTZ and 0.36 s for HF in
aug-cc-pVDZ, against 1.33 and 1.25 s on one, bitwise the same. Before, six workers took as long as one.

**SG-Γ/W's element by route C** (`SGGWContour._closed`, `_window`). In the integral over iν the sum over m is the
resolvent at ω + iν,

    Σ_m N_m(iν) / (ω − E_m + iν) = −Σ_t [(ω + iν − H1)⁻¹ Y_t(iν) J(ω)_p]_t,

with t the orbitals, Y_t the vertex Y of the re-screened Coulomb end Σ_PQ F^P M_Δ,PQ F^Q_pt of the pair (p, t) and
J(ω)_p the column p of J(ω). As a function of ω its poles are the E_m ∓ iν of the nodes and the satellites D_k. One pass
over the nodes gives it for all ω within CLOSED_FORMS_CD_WINDOW = 0.25 Ha of a real energy: the poles whose real parts
lie within twice that come with their residues, and the rest is the polynomial of degree CLOSED_FORMS_SCAN_DEGREE
through its values at 25 Chebyshev points. A root search takes one pass, and its evaluations cost the re-screenings of
their subtracted poles alone. Beside a pole E_m ∓ iν of this part, at a distance d of 1e-4 Ha or less, the rounding
error of E_m counts divided by d (1e-9 Ha at worst, for the 1s level of H2O with all electrons).

A complex pair of poles of G^(1) has terms whose imaginary parts cancel at real arguments. In the root search, which
reads the slope from the imaginary part at 1e-7 Ha above the axis, this leaves about 1e-8 in Z on small systems with
such pairs (HF, N2, CO, H2O), in this form as in the sum over eigenvectors. Two evaluations of HF's second level in
aug-cc-pVTZ differ by 1e-7 in Z, and two of CH2O's in 6-31+G\* by 7e-8 (2026-12-23), so a comparison of Z should allow
for 1e-6.

Times on one BLAS thread of a workstation (in s, for all ends of χ^(2) at w = 0.35i and for the HOMO at one node, before
and after):

| molecule, basis | N1 | occupied poles | χ^(2) at one point | the HOMO at one node |
|---|---|---|---|---|
| Ne, aug-cc-pVDZ | 1606 | 152 | 0.23, 0.17 | 0.04, 0.03 |
| HF, 6-31+G\* | 1159 | 215 | 0.49, 0.25 | 0.08, 0.01 |
| N2, cc-pVDZ (frozen core) | 2756 | 473 | 2.1, 0.98 | 0.16, 0.03 |
| Ne, aug-cc-pVTZ | 7425 | 471 | 20.6, 5.3 to 7.1 | 1.3, 0.10 |
| HF, aug-cc-pVTZ | 17476 | 953 | 1258, about 110 | 81, 2.4 |

For HF in aug-cc-pVTZ the pair irreps a₁ and b₁ were timed (40 and 27 s) and the other two counted from them.
`test_hedin_closed_forms_resolvent` checks both forms where they would lose digits.

## Cycle 2 on the occupied poles alone

Since 2026-12-28 both schemes' quasiparticles below μ can be had without the eigenproblem of H1
(`closed_forms/occupied_poles.py` and `closed_forms/occupied_contour.py`). That step limits the size of a molecule: the
block of an irrep with N_h rows takes about 25 N_h³ operations on one thread and several matrices of its size. Route C's
sums over all poles E_m of G^(1) are resolvents already (the section before this one), and the poles that it names one
by one lie between its point and μ or close to the point. For a point below μ all of them are occupied.

```python
from src.SingleReference.HedinCycles.closed_forms import OccupiedContour, OccupiedCycle

il = OccupiedCycle(start, workers=8)                     # an 'HF' Start, all occupied poles
bare = OccupiedContour.from_cycle(il, 'none')            # SG-I/L
found = {}
root, count = bare.quasiparticle(p, out=found)           # p occupied, found['certain'] says how safe the root is
gw = OccupiedContour.from_cycle(il)                      # SG-Gamma/W, chi^(2) from the same poles
root2, count2 = gw.quasiparticle(p, guess=root.energy)

high = OccupiedCycle(start, workers=8, floor=start.e[p] - 0.6)  # for SG-I/L alone: the poles near the level and above
```

**The occupied poles** (`OccupiedCycle`). In one irrep let e_p be the levels of its n orbitals, D_k the energies of its
satellites and H1 = [[e, C̄], [C, D]] its block. The projector on the poles left of a vertical line through the real
point x is

    P(x) = 1/2 + (1/2π) ∫ dν (x + iν − H1)⁻¹ = Σ_(Re E_m < x) R_m L_mᵀ.

The integral converges as fast as route C's and takes the same kind of grid. With the resolvent in the block form of the
section before this one, P(x) is a step function on the satellites plus one product of rank n for each frequency. Let O
be the rows whose zeroth-order energy (e_p of an orbital, D_k of a satellite) lies below μ, and P = P(μ). Where the
poles below μ are as many as the rows O, the columns P[:, O] span their right eigenvectors and the rows P[O, :] the left
ones. The small problem

    (H1 P)[O, O] x = E P[O, O] x,   with X the matrix of its vectors x,
    R = P[:, O] X,   Lᵀ = (P[O, O] X)⁻¹ P[O, :],

then gives the poles E and their vectors with Lᵀ R = 1, exactly but for the integral and rounding. The occupied poles
are 3 to 7 times fewer than the rows of H1 in 6-31G and 6-31+G\* (H2O, NH3, CO, F2 and N2) and 11 and 17 times in
aug-cc-pVTZ (Ne and HF). The largest irrep of CH2O in aug-cc-pVQZ has 2,483 of them on 96,366 rows, all four irreps
together 8,790 on 366,250.

The trace of P(x) is the number of poles left of the line, so each line is tested before it is used. The number must be
that of the zeroth-order energies left of it, to CLOSED_FORMS_COUNT_TOL. At μ another number raises ValueError, since a
pole has then crossed the chemical potential. The cycle with all poles keeps its numbers there and raises the named flag
`'hedin_poles_crossed_mu'`. The vectors are tested too (CLOSED_FORMS_VECTORS_TOL).

`floor` (Ha) asks for the poles above it alone, P = P(μ) − P(x₀), with x₀ in the widest gap of the zeroth-order energies
at most CLOSED_FORMS_CUT_REACH below the floor whose count is right. Where there is none, all occupied poles are held.
`held_from` is the highest x₀ of all irreps. SG-I/L needs the poles from about 0.6 Ha below its lowest level, while
χ^(2), and so SG-Γ/W, needs all occupied ones and refuses a floor. The density of G^(1) is P(μ) on the orbitals, so it
is complete under any floor.

**Route C on them** is `OccupiedContour`. `SGGWContour` needs all poles of G^(1) and refuses a cycle that holds fewer. A
point z keeps CLOSED_FORMS_CD_NEAR, or CLOSED_FORMS_CD_NEAR_RATIO |Im z| if that is larger, from μ and from `held_from`,
and is refused otherwise. The pass over the nodes around a real point m serves all points within its half width of m. It
interpolates by a polynomial what is left once the poles near m are taken out, so no pole that is not held may lie
inside. The half width is therefore at most the distance of m from μ and from `held_from` over
CLOSED_FORMS_CD_WINDOW_ROOM = 1.5, and CLOSED_FORMS_CD_WINDOW as before where that is smaller.
With the fixed half width of 0.25 Ha the first empty level of a small gap lies inside, and the highest levels of Li2 in
6-31+G\* and Na2 in 3-21G are off by 7 and 26 meV. The points are moved together, by at most 0.4 % of the half width,
to where they lie farthest from the poles, and the pass is wider by that much, so that one pass about the level serves a
search over 0.25 Ha on both sides of it.

**SG-I/L's quasiparticle without a pole list.** The rule is `SGILCycle2.quasiparticle`'s, the root nearest the level
among those with Z from 0.5 to 2, for roots within `reach` of the level (0.25 Ha by default, where the pole list is
searched to 1 Ha). Newton's method from cycle 1's quasiparticle gives a root of

    F(w) = w − e_p − (Σ^(2) − Σ^(0))_pp(w) = 0,

and a search then shows that no other good one lies nearer the level. One evaluation of route C gives F and F', and the
occupied poles give the places of all poles of Σ^(2)_pp (`OccupiedCycle.sigma_poles`), though not their residues. The
search takes points CLOSED_FORMS_ROOT_STEP = 0.04 Ha apart on both sides of the level, each moved to the middle of the
widest gap of the poles close by. Between two neighbouring points a and b = a + l there is no good root where F or F' is
too large at both, since beside a root with 1/Z = F' ≤ 2 both stay small: |F| ≤ l (2 + l/d) and F' ≤ 1 + (1 + l/d)² for
positive residues, with d the distance to the nearest pole. Σ^(2) has negative residues as well, so the search asks for
CLOSED_FORMS_ROOT_FAR = 3 times these bounds. Where no pole lies between a and b, or too little weight to matter, the
cubic through the values and slopes at both decides. Where all its slopes are below 1/2 there is no good root, and where
all are above zero F rises and the signs of F at a and b tell. Any other pair is halved. The docstring of
`occupied_contour` derives this. `out` receives `certain`, whether the search has decided every pair out to the root's
distance (without a root, out to the ends of its range), the pairs left open, the stretch searched, the number of poles
in it and the other good roots found. Where large terms of both signs cancel by chance a nearer root can be missed
without a mark. Of 83,000 random sums of poles with residues of both signs one such answer was wrong and 0.03 % were not
certain, and of 3,700 searches on the exact pole lists of eight molecules, from moved levels, none was wrong and 0.8 %
were not certain.

On 22 levels of six molecules in 6-31G and 6-31+G\* every answer was certain and right, after 6 to 28 evaluations at the
18 that have a quasiparticle within `reach` and 78 to 159 at the four that have none, where the search covers the whole
range. Each evaluation costs one closure for every pole of G^(1) between its point and μ, so a deep level of a large
molecule without a quasiparticle can take days. `stop`, a function asked before each evaluation, ends the search where
it returns True, with what it has found and `certain` False.

SG-Γ/W's root is Newton's from SG-I/L's or from `guess`, as in `SGGWContour.quasiparticle`. It is NaN where no `guess`
is given and the search for SG-I/L's root finds none, and where Newton's method leaves the energies whose poles are
held. `reach`, `out` and `stop` go to the search for SG-I/L's root, and `stop` also ends Newton's method.

**Several computers** (`RowFiles`). A pass over the nodes is a sum over 60 to 90 independent frequencies, and most of
the cost of a row. One process on each computer can take its share of them and exchange the results through files in a
folder that all of them see, without MPI:

```python
bare.files = RowFiles(folder, rank, size)                # the same folder for all, this process is rank of size
for p in levels:
    bare.window(p)                                       # shared, asked for in the same order by every process
bare.files = RowFiles(folder)                            # from here on alone, with the passes that are there
root, count = bare.quasiparticle(levels[rank])           # one level for each process
```

Every process builds the same cycle from the same `Start`, for which one process should make the start and the others
read it. Signs and the mixing of degenerate states cancel in the numbers of a file, so computers whose processors round
differently can share a pass. What rounding could still decide, the middle of the window and the poles that it takes
out, process 0 decides and writes to a file too. A file holds one frequency's numbers together with the frequency iν,
the points and the trace of M_Δ(iν) over the Coulomb factors, and files of another start, factor cut, grid or Δχ are
refused. They do not show by which version of the code they were made, so a folder should not outlive a change
of it. A frequency whose file is there is not computed again, so a stopped run goes on where it was. A process that
stops for good leaves the others waiting, so a job should end all of them when one fails (`srun --kill-on-bad-exit=1`).
A waiting process makes and removes an empty file in the folder before each look, since on a network disk a computer
that changes nothing there can take a minute to see a new file.

**Cost.** Times of the TDHF and the poles of H1 on one BLAS thread of a workstation, with the eigenproblem of H1 (the
table of the section on the cost levers) and without it (2026-12-28):

| molecule, basis | rows of H1 | occupied poles | with it (s) | without it (s) |
|---|---|---|---|---|
| N2, cc-pVDZ (frozen core) | 2756 | 530 | 0.30 | 0.1 |
| Ne, aug-cc-pVTZ | 7425 | 660 | 3.8 | 0.5 |
| HF, aug-cc-pVTZ | 17476 | 1028 | 176 | 5.7 |

The passes over the nodes cost what they cost before. `test_hedin_closed_forms_occupied` checks all of this against the
cycle with all poles.

## Excitations of negative norm

The TDHF equations are (A + B)(X + Y) = Ω (X − Y) and (A − B)(X − Y) = Ω (X + Y), with A and B the matrices over the
pairs (i, a), and their Hermitian form needs A − B positive. Along an excitation that softens, one of A − B and A + B
gets a negative eigenvalue first, and Ω is imaginary (MgO/6-31G). Once the other has one there too, Ω is real again, but
the norm XᵀX − YᵀY is negative for real amplitudes. C2 and BN have such an excitation from `'HF'`, a degenerate π pair,
at 1.41 and 0.52 eV in 6-31+G\* and at 1.51 and 0.58 eV in aug-cc-pVTZ (factor cut 1e-4).

The T = 0 limit exists there. χ(w) has the poles ±Ω_S with residues of the opposite sign, and the Bose function of a
real pole goes to its step by the sign of the pole's energy, whatever its residue. The amplitudes of such an excitation
get a factor i (since 2026-12-23), with which XᵀX − YᵀY = 1 holds for them too. Every formula of this page takes the
amplitudes of one excitation in pairs, so all of them hold as they stand, and the residues at real poles stay real.

`casida.signed_casida` solves the problem. With A − B = Q S Qᵀ, S the signs of its eigenvalues, and K = Qᵀ (A + B) Q it
reads S K y = Ω² y, with a vector y per excitation, X + Y = c Q y, X − Y = c Ω Q^−ᵀ S y and the norm XᵀX − YᵀY =
c² Ω yᵀS y, which fixes c. As many excitations have a negative yᵀS y as S has negative signs. The space of those comes
from the eigenvectors of S K, a matrix that is not symmetric. In it and in its S-orthogonal complement the problem is
symmetric and definite, so that the energies come out real and degenerate excitations orthogonal. An energy that is not
real and positive raises UnstableStart, and so do two coupled excitations of opposite norm that lie too close to be told
apart (they meet in a double pole).

Cycle 1, SG-I/L, SG-Γ/W and CB-B2 (its own item in [CB-B2's cycle 2](#cb-b2s-cycle-2)) take these starts, and a start
without such an excitation takes the path it took before, bit for bit. The arithmetic is complex then, which costs SG-I/L
hardly anything: χ^(2) at one frequency takes 1.1 s for C2 and 2.8 s for BN in 6-31+G\*, and 2.1 s for N2 and 4.8 s for
CO, which have about their sizes and point groups (one BLAS thread of a workstation, three runs side by side). One row of
CB-B2 with the dynamic vertex takes 3.6 times as long (C2's HOMO in 6-31+G\*, 1.85 s against 0.52 s with real arrays of
the same sizes).

C2's IP in 6-31+G\* (factor cut 1e-3) against the Matsubara backend, whose β₀ is 30 over the start's gap:

| scheme | T = 0 (eV) | Z | backend at β₀ | backend at 2β₀ |
|---|---|---|---|---|
| SG-I/L | 13.0060 | 0.839 | 13.0323 | 13.0043 |
| SG-Γ/W | 12.7979 | 0.800 | 12.8214 | not run |

Both schemes lie about 25 meV higher at β₀. For SG-I/L that is gone at 2β₀, so it is the temperature. From this factor
cut to 1e-4 C2's root in SG-I/L moves by 9 meV, and from there to 1e-5 by 0.6 meV.

BN runs too but has no row to use in this basis. SG-I/L has the complex pair 13.10 ± 0.80i eV of weight 0.77 in place of
the highest level's quasiparticle, and at the second level only a satellite (12.85 eV with Z = 0.20). SG-Γ/W's screening
is unstable (above). The backend finds no root of SG-I/L with Z above 0.5 for either level, and in SG-Γ/W one for the
highest level alone, 13.54 eV with Z = 0.82, which it flags as unstable. The checks are in
`test_hedin_closed_forms_negative_norm`.

## Other starts

Since 2026-12-28 SG-I/L and SG-Γ/W also take a start whose self-energy is static but not Hartree-Fock's,

    Σ^(0)[G] = Σ_H[G] + Σ_U[G] + V,   (Σ_U)_pq = −Σ_rs (pr|U|qs) γ_rs,

with γ the density matrix of one spin, Σ_H the Hartree self-energy, U a static interaction in the place of v in the
exchange and V a one-body potential. `'HF'` is the case U = v, V = 0. Both are held fixed where Σ^(0) is differentiated
with respect to G, so that the start's kernel is K = s v − U (exchange). `closed_forms/static_starts.py` makes three
such starts from an `'HF'` one, each self-consistent in its orbitals and levels:

| start | U | V |
|---|---|---|
| COHSEX | W(0), the static RPA interaction at the start's own levels | its Coulomb hole, ½ Σ_r (pr\|W(0) − v\|rq) |
| qsGW | W(0) at the levels of quasiparticle self-consistent GW | what is left of that method's static self-energy |
| PBEh(a) | a v | (1 − a) PBE exchange + PBE correlation at the start's density |

```python
from src.SingleReference.HedinCycles.closed_forms import (SGGWContour, SGILCycle2, Start, cohsex_start, pbeh_start,
                                                          qsgw_start)

hf = Start.from_system(system, 'HF', numerics)      # system = from_pyscf(mf, name, spin_adapted=True, ncore=ncore)
start, info = qsgw_start(hf)                        # or cohsex_start(hf), or pbeh_start(hf, mf, ncore, 0.25) for PBE0
                                                    # info: the iterations, their error and what one more would move
il = SGILCycle2(start)                              # from here on as from 'HF'
one = il.cycle1_quasiparticle(p)                    # cycle 1
two, sigma = il.quasiparticle(p)                    # SG-I/L
gw, count = SGGWContour.from_cycle(il).quasiparticle(p, guess=two.energy)  # SG-Gamma/W
```

qsGW's self-energy is MBPTcode's own, the Hermitian one of `SelfEnergySolver.static_self_energy_matrix` with the flow
QSGW_SRG_FLOW. A frozen core stays Hartree-Fock's: its orbitals always, and its potential too but for the functional's,
which is taken on the whole density. Like `'HF'`, a start takes the full factors for the Hartree and exchange
self-energies of v and the cut ones for all that responds or is screened, W(0) − v and qsGW's self-energy included.
qsGW and PBEh need a closed shell in spatial orbitals.

**What changes in the formulas.** The interactions that the schemes write out stay v: the Coulomb ends B^Q and the
couplings (ur|S). U takes the place of v in the exchange of K, and so in the TDHF matrices A and B, whose excitations S
are for U = W(0) those of the static Bethe–Salpeter equation, and in the couplings C. Cycle 1's own static part is
Hartree-Fock's whatever the start. So

    shift = Σ_HF[G^(0)] − Σ^(0)[G^(0)]

joins diag(e) in H1 and the static part of Σ^(2) − Σ^(0), and the change of that part along the map takes the kernel
K_HF of Hartree-Fock: R_a = K_HF δρ, and the upfolded vertex has g + K_HF δρ between orbitals, while its other blocks
keep Γ[g] = g + K δρ. `Start` carries `B_x`, the factors of U, and `shift`. Both routes of SG-Γ/W and the occupied poles
alone take these starts too, with the point group.

**Where such a start fails.** A start can be unstable where Hartree-Fock is not. From qsGW C2 has a squared excitation
energy of −3.2e-4 Ha² in 6-31G and −5.1e-4 Ha² in 6-31+G\*, and BN one of −1.8e-5 and −3.5e-4 Ha², so that
`SGILCycle2` raises `UnstableStart`. From COHSEX both are stable. The shift also moves the poles of G^(1). Where one
crosses μ, cycle 1 loses its electron or gains one, and cycle 2 is not that of the molecule any more. `SGILCycle2` then
raises the named flag `'hedin_poles_crossed_mu'`, from Hartree-Fock too, with the number of such poles in `crossed_mu`,
and `OccupiedCycle` refuses the start. No molecule tried so far has one.

**Orders.** From COHSEX and qsGW cycle 1 misses the exact self-energy first at v³ and cycle 2 of both schemes at v⁴, as
from `'HF'`, since U − v and V begin at v². What K leaves out, the change of W(0) and of the potential with G, begins
there too. A hybrid is wrong at v already, so that its cycles miss it first at v² and v³. On H4/STO-3G, with the
interaction scaled by λ about the Hartree-Fock operator, the error of the highest level against full CI falls between
λ = 0.04 and 0.02 as λ^k:

| start | cycle 1 | SG-I/L | SG-Γ/W |
|---|---|---|---|
| `'HF'` | 3.03 | 4.02 | |
| COHSEX | 2.98 | 3.95 | |
| qsGW | 2.97 | 3.93 | 3.95 |
| half of the exchange and a random potential of first order | 1.98 | 2.97 | 2.97 |

The backend has none of these starts, and `Cycle1` and CB-B2 refuse them. The checks are in
`test_hedin_closed_forms_other_starts`. The evaluators of the diagram sets refuse such a start too, since the sets hold
no diagram of U − v or of V.

## The diagram sets

Milestone 3 lists, for every scheme and both starts, the Feynman diagrams of each cycle's self-energy order by order
in the interaction v, gives each diagram's value, and checks the sets against the exact self-energy, against
milestones 1 to 2b and against the backend. Its code is `closed_forms/mp_system.py` (E0) and `closed_forms/diagrams/`
(E2).

**The MP-scaled System (E0).** `MPScaling(system)` runs the backend's HF start once on a closed-shell System, with the
one-body Hamiltonian h and the Coulomb factors B, and keeps its density D_HF and its Fock matrix f = h + v_HF[D_HF].
Here v_HF[D] = s J[D] − K[D], with J[D] and K[D] the backend's Hartree and exchange matrices. `at(λ)` gives the System
of the Møller–Plesset partition H(λ) = F + λ (H − F), with H the Hamiltonian and F the sum of f over the electrons:

    h_λ = h + (1 − λ) v_HF[D_HF],   B_λ = √λ B.

Its Fock matrix at D_HF is f at every coupling λ, so its HF line stays f, and every cycle from `'HF'` is a power series
in λ whose λ^k coefficient E_k is the sum of the cycle's diagrams with k interaction lines (at v^k) on f.
`System.scaled` (v → λ v) reruns the start instead, so its HF line moves with λ and its coefficients mix the orders.
Within a degenerate level the start's orbitals rotate from one λ to the next, so comparisons over λ take each
self-energy to the System's basis, C Σ Cᵀ, with C the start's orbitals at that λ.

**The sets (E2).** `diagrams/graph.py` stores a diagram as a graph of points joined by lines of the start line G^(0)
and by bare interaction lines, with its slots (the ends the object exposes, two for a self-energy), in a canonical form,
so that two diagrams are equal exactly when their forms are. A `Sum` holds diagrams with integer coefficients in the
counting convention of the zero-dimensional backend (`zero_d`: every factor +1, a closed fermion loop the loop weight
ℓ). `diagrams/symbolic.py` performs the operations of `algebra.py` on such sums, so the unchanged loop of
`schemes.run_cycles` returns each scheme's diagrams cycle by cycle (`diagram_sets`) and the kernels of its level
functionals (`kernel_sets`). `diagrams/exact.py` enumerates the exact Σ − Σ^(0) on the start line (`sigma_diagrams`:
connected, one-particle irreducible and free of the start's own Hartree and Fock insertions) and the exact kernels
(`kernel_diagrams`), the independent sets the schemes are compared with. The sizes of Σ^(n) − Σ^(0) from `'HF'` at
ℓ = 1, at each cycle's first order of its own (the lowest order at which it differs from the exact self-energy):

| cycle | exact through | first order of its own | SG-I/L | SG-Γ/W | cycle-based | exact |
|---|---|---|---|---|---|---|
| 1 | v² | v³ | 4 | 4 | 4 | 14 |
| 2 | v³ | v⁴ | 52 | 62 | 72 | 122 |
| 3 | v⁴ | v⁵ | 704 | 864 | 1024 | 1334 |

Every size equals zero_d's polynomial in ℓ at six loop weights (ℓ = 0, ±1, ±2 and 3), which fix it through v⁵. From
`'HF'` cycle n is exact through v^(n+1), from `'H'` through v^n. Every coefficient is 1 (no diagram arises twice),
every scheme's diagrams lie in the exact set, and the schemes nest: SG-I/L inside SG-Γ/W inside the cycle-based
scheme, at every cycle and order. The two cycle-based routes give the same sets, and so do SG-Γ/W with `lag=False` and
SG-I/L. The exact set holds 0, 2, 14, 122 and 1334 diagrams at v¹ to v⁵ from `'HF'` and 1, 4, 26, 238 and 2732 from
`'H'`, of which 2, 10, 82 and 898 from v² on are skeletons (diagrams without a self-energy insertion) in both frames.
The notes' ten third-order diagrams (Eqs. 182 and 184) are the ten skeletons at v³, and the exact set's other four
from `'HF'` are the Hartree and Fock diagrams with a second-order self-energy on their line. The kernels K_1 to K_3
through v⁴ (K_n = δS_(n−1)[G]/δG, the derivative of the level functional S_(n−1) of `schemes` with respect to the line
G, with the Hartree term on the I/L route, at the start line and at the cycle-based scheme's line, from both starts)
have zero_d's counts and lie in the exact kernels, and the SG schemes' cycle 2 applies the start line's K_2 once.

**The catalogue and the loop map.** `diagrams/catalogue.py`'s `build_catalogue(order, kernel_order, cycles)` gives
every self-energy diagram an identifier k.NNNN (k its order, `'HF'`'s exact set first and without a gap, the skeletons
first) and every kernel diagram one K<k>.NNNN, and records each scheme's set from both starts and the kernels, every
coefficient 1 (through v⁵ with the kernels through v⁴ in 27 s and 0.78 GB on one thread, through v⁴ in 2 s).
`differences` gives the diagrams by which the schemes differ at a cycle and order (the exact set minus the
cycle-based scheme's, that minus SG-Γ/W's, and SG-Γ/W's minus SG-I/L's), `dropped` the diagrams one cycle holds and
the next does not, `reversal` each diagram's reversal, and `catalogue_json` and `catalogue_from_json` write and read
the catalogue. `diagrams/render.py` draws each diagram in plain TikZ with a layout of its own, which tectonic compiles,
and checks every drawing for overlaps and directions. What the catalogue shows:
- From `'HF'` the three differences hold 50, 10 and 10 diagrams at cycle 2's first order of its own, v⁴, and 310, 160
  and 160 at cycle 3's, v⁵. The last two, cb − SG-Γ/W and SG-Γ/W − SG-I/L (cb the cycle-based scheme), have equal
  sizes at cycles 2 and 3, with loop counts one apart. One flip of an interaction line between its direct and its
  exchange form (the two fermion lines that leave its ends swapped) maps the first one to one onto the second and adds
  a closed loop to every diagram. The flipped line is the interaction line at Σ's in-point (slot 2, where the open line
  enters), or the insertion's in a Hartree or Fock diagram dressed by one. cb and SG-Γ/W differ in the line of the
  exchange response, SG-Γ/W and SG-I/L in the line of the direct response, and the flip trades one for the other. The
  map stops at cycle 3: at cycle 4 from `'H'` the zero-dimensional counts give 408 diagrams for SG-Γ/W − SG-I/L against
  366 for cb − SG-Γ/W.
- The exact sets are closed under reversal (every line turned round and the slots swapped, which transposes Σ_pq), and
  no scheme's set is closed under it at its first order of its own (cycle 1 from `'H'` excepted, which has no vertex).
  So a scheme's Σ_pq need not be symmetric from that order on, while a diagram and its reversal give the same Σ_pp.
- SG-Γ/W's cycle 3 drops some of its cycle 2's diagrams where it is not exact: 3 at v⁴ from `'H'`, 10 at v⁵ from
  `'HF'` and 28 at v⁵ from `'H'`. At the first two it holds every dropped diagram's reversal, so Σ_pp is unchanged
  there. The other schemes' cycle 3 holds all of their cycle 2's diagrams.

**The evaluator.** `diagrams/evaluator.py`'s `sigma(d, start, z, beta)` gives a diagram's Σ_pq(z) in the start's
orbitals at complex energies z and the inverse temperature β. A diagram with n interaction lines has n times, one per
interaction line. The interaction line at slot 2 sits at the imaginary time τ = 0 and the others in (0, β), in one
of (n − 1)! orders.
In each order the integral over the gaps between consecutive times is a divided difference of e(x) = exp(−β x) over the
gaps' cut energies, by the Hermite–Genocchi formula. A gap's cut energy is the sum of x_p over the lines that cross it
forward minus the sum over those that cross it backward. e is entire, so coincident cut energies (degenerate levels, or
one level on two lines) are its derivatives, never a 0/0. The Fourier factor of Σ's time difference turns the integral
into two divided differences of one kernel, continued from iν + μ to every complex z, with ν a fermionic Matsubara
frequency. The frequency sums of TEST_PLAN section 3 would leave Bose functions of level differences with a removable 0
times ∞ in every bubble, which this route avoids. The divided differences run over sorted points shifted to be
non-negative, so that e never overflows at large β, by their recurrence where the points lie at least
CLOSED_FORMS_EXP_CLUSTER / β apart and by the cluster's Taylor series through CLOSED_FORMS_EXP_TAYLOR terms below. Every
orbital runs over every line, so the cost grows as N^L, with N orbitals and L lines. `diagrams/orderings.py`'s `sigma(d,
start, z)` gives the value at T = 0 by the n! orders of all the times, with each line on its occupied or empty block and
no coincident poles. The two differ by about 2β exp(−β gap / 2) at large β, with gap the start's HOMO–LUMO gap. At the
backend's β gap = 56 that is 1.5e-10 on step 5's H4 at β = 120, and the exact set's sums from `'HF'` differ by up to
2.4e-10 (H2, β = 44.85) and 2.6e-10 (H4, β = 60.93) at v⁴ on the backend tests' molecules, relative to the order's
largest element. So the comparisons with the backend take the evaluator at the backend's own β. Kernel diagrams have no
evaluator.

**Order by order.** The comparisons, with their tests in the section Checked:
- Against the exact self-energy of `CodeGeneration.diagrammatic.exact_oracle`, which diagonalizes H(λ) in the spaces
  of N_e and N_e ± 1 electrons, with N_e the System's electrons, in place of the Goldstone engine of TEST_PLAN, which is
  not installed. The exact set at v² to v⁵ on H2/STO-3G, linear H4/STO-3G and H2/6-31G equals the λ^k coefficients of
  the oracle's dynamic part and of its static part Σ_∞(λ) = λ Σ_rs ⟨pr‖qs⟩ (γ(λ) − γ_HF)_rs, with ⟨pr‖qs⟩ the
  antisymmetrized integrals, γ(λ) its one-particle density matrix and γ_HF the HF one, to 7.1e-11 relative at most.
- Against milestones 1 to 2b, whose λ^k coefficients come from a circle of complex couplings around 0. Cycle 1 equals
  milestone 1's Σ^(1) − Σ^(0) to 4.1e-14 through v⁵. SG-I/L's cycle 2 equals milestone 2's closed form to 2.4e-12 in
  its static and its dynamic part, and SG-Γ/W's dynamic part equals milestone 2b's route A to 9.8e-11, which checks
  SG-Γ/W at λ⁴ and λ⁵ against an independent reference. SG-Γ/W's static diagrams at cycle 2 are SG-I/L's.
- The Hermitian density. The backend's static Σ_H and Σ_x take the Hermitian part of a line's density
  (`Line.density`), so its static part equals the symmetrized static diagrams (S + Sᵀ)/2, with S their sum. The static
  diagrams as they stand equal milestone 2's static part with G^(1)'s density as it stands, and from v⁴ on they differ
  from the symmetrized ones off the diagonal (at v⁴ by 0.07 of the largest element on H4 and by 0.44 on H2/6-31G).
  The backend's tangents follow the sets as they stand.
- Against the backend on the MP-scaled System. At each grid the residual R(λ) = D(λ) − Σ_k λ^k E_k between a quantity D
  of the backend (a cycle's Σ^(n) − Σ^(n−1), or the difference of two schemes at one cycle) and the sums E_k of its set
  at v^k (through v⁴ in the tests, through v⁵ for cycle 3), evaluated at the backend's β with the static part
  symmetrized, is fitted as a polynomial in λ over four couplings from 0.0125 to 0.1 (five from 0.00625 for cycle 3).
  Its λ^k coefficient δ_k is the backend's deviation from the set at v^k. A set that adds or drops one diagram leaves a
  δ_k of that diagram's size, which does not fall with the grids, while the backend's own errors fall with its vertex
  box (the fermion and boson frequencies of the vertex) at about the rate 3, and with m_boson, the reach of its boson
  grid. The smallest diagram of each quantity the tests check at v² to v⁴ is at least 0.14 of the quantity's largest
  element on H2 and 0.21 on H4, so none hides by its size. The deviations of cycle 1 at v² fall at the boson grid's
  rate along m_boson (128 to 1024 at the box 12), and those of both SG schemes' cycle 2 at v³ and v⁴ and of their
  difference at v⁴ at the backend's rate along the box on H2 (boxes 32 to 72) and H4 (boxes 48 to 108). At the largest
  grid every deviation of cycles 1 and 2 lies at least 25 times below the quantity's smallest diagram. The backend's
  extrapolated deviation lies at least 20 times below every diagram in which the sets differ for the cycle-based
  schemes' cycle 2 at v⁴ and v⁵ on H2 (five couplings, ADA jobs 1000269 and 1002669), and 5 to 14 times for the SG
  schemes' cycle 3 at v⁵ on H2 (boxes 54 to 108, ADA job 1002669). 16 static diagrams per SG scheme at cycle 3 vanish
  on H2 by its symmetry. On H4 (boxes 12 to 30, ADA job 1003229) the static part of the deviation at v⁵ falls with the
  box to 1.4e-5 Ha (SG-I/L) and 1.3e-5 Ha (SG-Γ/W) at box 30, 9 times below the smallest of them (1.19e-4 Ha). So no
  diagram that H2 can see is added to or dropped from the SG schemes' sets through v⁵ or the cycle-based schemes'
  through cycle 2, and the SG schemes' cycle 3 holds the static diagrams at v⁵ that vanish on H2 as it should. The
  cycle-based schemes' cycle 3 is out of the backend's reach. Two runs of cb_gw's cycle 3 at the box 12 and m_boson
  128, one on H2 and one on H4, gave nothing in 24 hours on ADA (at 4cb9a3a). On the workstation, stack samples of a
  run on H2 at the box 2 and m_boson 32 (at a597c20) put its time in the tangent engine's self-energy tangents along
  every transfer and in the second-order map of the start line's static part, and at b31f4a1 such a run does not finish
  within 115 s on one thread.
- What H2 cannot see. H2's Σ is diagonal by symmetry, so a diagram and its reversal (every line turned round, which
  transposes Σ_pq) have the same value there. The backend's static part, built from the Hermitian part of a line's
  density, is symmetric on every molecule, so a static diagram and its reversal enter it alike. On H4 a set with one
  dynamic diagram of cycle 1 or 2 through v⁴ in place of its reversal fails the backend test (by check 2, or by
  check 3 for the two smallest swaps, planted in the review of 2026-12-21), and the orders test pins the SG schemes'
  cycle 2 through v⁵, the static diagrams as they stand included, on H4 and H2/6-31G at T = 0. The nesting carries
  that to the diagrams of the cycle-based cycle 2 whose reversal its set lacks and which SG-Γ/W's cycle 2 holds (11
  dynamic and 4 static at v⁴, 74 and 8 at v⁵). The backend on HeH⁺/STO-3G, with H2's two orbitals and no inversion
  symmetry (boxes to 108, five couplings, ADA job 1005077 at d2a131a), checks the orientation of its other 4 and 72
  such dynamic diagrams, and of the 181 and 161 of the SG schemes' cycle 3 at v⁵ whose reversal the set lacks, the
  reversals of SG-Γ/W's 10 drops of cycle 2 among them. Putting the reversal of one of them in its place moves the
  quantity there by at least 4.4e-3 of its largest element, and by at least 4.5 times the backend's deviation from the
  sets at box 108. Two diagrams of cycle 3, 5.0180 and 5.0593 in the catalogue, are symmetric on HeH⁺. On H4 (ADA job
  1003229) their reversals move the quantity by 0.18 to 0.55 of its largest element, while the antisymmetric part of
  the backend's deviation, all that a reversal changes, falls with the box to 0.004 (SG-I/L) and 0.012 (SG-Γ/W) at box
  30. The 8 and 56 static diagrams of the exact set at v⁴ and v⁵ that vanish on H2 are absent from the cycle-based
  cycle 2, as they should be: on HeH⁺ each is at least 8.7 times the largest element of its symmetrized static part at
  that order, from which the backend deviates by less than 4e-3 of that element. The backend's static part does not
  see the orientation of the 38 static diagrams of each SG scheme's cycle 3 at v⁵ whose reversal the set lacks. The
  orders test does: at T = 0 the static diagrams of cycle 3 as they stand equal the Hartree-Fock potential of G^(2)'s
  density at v³ to v⁵, with G^(2) expanded in λ through milestone 2's and 2b's Σ^(2), to 1.9e-11 of their largest
  element, while the transposed density misses them at v⁵ by 0.16 to 1.1 on H4 and H2/6-31G. Of the 38, 17 move the
  static part by at least 1.4e-2 of its largest element there when their reversal takes their place. The other 21 have
  the value of their reversal on every system with real orbitals, because a Hartree potential is symmetric in p and q:
  19 are one, and 2 are the exchange potential of a line with one inserted.

## CB-B2's cycle 2

`cb_b2_cycle2.CBB2Cycle2` is the cycle-based scheme's cycle 2 from `'HF'` at T = 0 with the kernel of
[BSE(2)](second-order-bse.md): the self-energy that follows a second-cycle BSE(2) calculation. The derivation is the
project's comparison note of the SG and cycle-based schemes (2026-12-15).
- **The self-energy.** Σ^(2) − Σ^(0) = Σ_A + Σ_B on the quasiparticle line G̃ of cycle 1, the BSE(2) paper's
  approximation (i): the start's orbitals and occupations, unit weights and the levels ε̃. G̃ has the start's density,
  so Σ_H + Σ_x do not change unless `density` says so (below). Σ_A = i v G̃ K L is cycle 1's form closed with the
  response L. Σ_B = i v G̃ K_c L adds K_c = i δΣ^(1)_c[G]/δG at G̃, the derivative of cycle 1's correlation self-energy
  Σ^(1)_c = i v G K L_k[G].
- **The options.**
  - `kernel`: L_k = L_0 (`'L0'`, the paper's approximation (ii)) or the TDHF L^(1) (`'L1'`).
  - `response`: L = L_0 on G̃ (`'L0'`), BSE(2)'s (`'L2'`: the Casida problem at ε̃ with K + K_eff, K_eff the static
    kernel of the same choice of kernel, `SecondOrderKernel`'s A^(2) and B^(2) or `FirstCycleKernel`'s blocks at
    ω = 0, rule `'v'`, singlet, symmetrized as `second_order_bse` adds them, built on the start's cut factors B), or
    TDHF at ε̃ (`'TDHF'`, a check).
  - `vertex`: P-dyn (`'dyn'`, the dynamic K_c on every pair of the closure orbital and the external index, closed
    with the response's three-point form) or P-ph (`'ph'`, K_eff at the vertex end on the particle–hole pairs, so that
    Σ^(2) − Σ^(0) is cycle 1's form with the response's bosons and K + K_eff in the residues).
  - `levels`: ε̃, the start's levels by default. `cycle1_levels(start)` gives cycle 1's quasiparticle energies from
    (HF) at T = 0: for each orbital the root of w = e_p + ΔΣ^(1)_pp(w) by the rule of Σ^(2)'s own roots (below), the HF
    level kept where there is no real root.
  - `density`: the density of the static term Σ_H + Σ_x, the start's (`None`, the default) or cycle 1's (`'first'` or
    `'whole'`, or the matrix of its change per spin), the density update below.
- **The closed form.** SG-I/L's, with three changes.
  - The kernel's bosons m are bare pairs (jb) at ε̃_b − ε̃_j (X = e_jb, Y = 0) for `'L0'`, or TDHF at ε̃ for `'L1'`.
    For bare pairs the ends of the boson part are γ^±_m = J_n[Γ, ρ^±_m], without [κ_m, δρ] and K𝒟^±_m (L_0 holds no
    kernel). Their two-boson couplings vanish, so those terms are dropped. K𝒟^±_m stays in the rows (km), q and
    (cm), q, where K is Σ^(1)_c's own vertex end.
  - The seed is the response's bosons S at ±Ω_S. Outside the PP block its fields are K_seed ρ^±_S (0 for L_0,
    K + K_eff for BSE(2)), and the PP block is g + K δρ (g + (K + K_eff) δρ under P-ph). Under P-dyn the K_eff part of
    the fields drops out of the blocks as they act. K_eff ρ_S is particle–hole, so its products with the particle–hole
    ρ_m are hole–hole or particle–particle, which J_n removes from [Γ, ρ_m], and the line block acts only between two
    holes or two particles. So K_eff reaches Σ_B through BSE(2)'s bosons alone.
  - The closure is G̃ with the outgoing leg: the eigenpairs of H̃ = [[diag ε̃, C_b], [0, diag D]] in closed form,
    E = (ε̃_u, D_y), R_u = e_u, R_y = e_y + Σ_t C_b,ty/(D_y − ε̃_t) e_t, L_u = e_u + Σ_y C_b,uy/(ε̃_u − D_y) e_y,
    L_y = e_y, f_y = 1 for a hole satellite. No eigenvalue problem is solved. A satellite within
    CLOSED_FORMS_CONFLUENT_GAP of a level it couples to has no such eigenvectors: the full list raises ConfluentPoles,
    and the diagonal elements keep the two poles as a pair (below). Couplings below CLOSED_FORMS_RANK_TOL
    of the largest |C_b| are rounding and are dropped. SG-I/L's H1 has the incoming coupling C
    in its lower left, and its Dyson line absorbs the outgoing satellites. `closure='dyson'` keeps H1, which with
    `kernel='L1'`, `response='TDHF'` and the start's levels is SG-I/L's cycle 2 (a check).
- **The diagonal elements** (`cb_b2_rows`, since 2026-12-22). `sigma_c_diagonals(ps)` makes the pole lists of a list of
  orbitals p in one pass over the response's bosons S, from the closure's structure and without its N1 × N1 matrices.
  - The left eigenvector of a satellite is a unit vector, so its row of the upfolded vertex is a single row of n + n_S
    numbers. Only the n levels need rows summed over the satellites, and only they carry the poles of two bosons.
  - Every coupling of three bosons is a trace Tr W 𝒟(A, B) with 𝒟 the density matrix of second order, two small matrix
    products (`commutator`) and a product with X ± Y. The Coulomb ends go through the factors B.
  - Two poles closer than CLOSED_FORMS_CONFLUENT_GAP stay whole as a pair term. There are four kinds: (a) a pole
    ε̃_u ∓ Ω_S or D_y ∓ Ω_S on a satellite of the incoming leg, (b) a pole ε̃_u ∓ (Ω_V + Ω_T) on one, (c) a satellite of
    the closure on one of its levels, and (d) Ω_S = Ω_V + Ω_T. The full list refuses (c) and (d). In both, a third pole
    is split from the pair unless that would lose more than CLOSED_FORMS_TRIPLE_LOSS, which refuses the orbital.
  - A refused orbital does not stop the others: `quasiparticles` returns NaN for its root and None for its self-energy,
    with the reason in its `out` dict (`'refused'`) and in the named flag `'cb_b2_row_refused'`. `sigma_c_diagonals` and
    `quasiparticle` raise ConfluentPoles.
- **Double poles.** Where the response's bosons are the kernel's (L_0 with `'L0'`, TDHF with `'L1'`), the closure puts
  the F1 pole ε̃_u − Ω_S exactly on the satellite D_(u,S). The strict expansion has a double pole there, from the
  diagonal of the first-order 2h1p interaction. Both paths keep such pairs whole as pair terms A/((z − a)(z − b)),
  with b set onto a where they lie within `CLOSED_FORMS_POLE_MERGE` (`snap`). The full list is a `PairedPoleMatrix`,
  and `paired_root` takes the pairs in its smooth part. A root within CLOSED_FORMS_PAIR_DISTANCE = 0.01 Ha of a pair's
  pole raises ConfluentPoles, unless the pair has no weight there. The IP panel's rows lie at least 0.13 Ha from them
  (2026-12-21), but inner-valence roots come close: H2O's 2a1 at 6-31G lies 0.016 Ha from one, and in aug-cc-pVTZ most
  of the inner-valence window lies within 0.01 Ha of one. Inner-valence rows may therefore be refused, but only in the
  variants of this item, whose response's bosons are the kernel's.
- **The density update** (`density`, since 2026-12-28, off by default). Cycle 1 changes the density, and approximation
  (i) drops what this does to Σ_H + Σ_x. With the option the static term takes cycle 1's density γ^(1) in place of the
  start's γ_HF, both per spin, on the start's full factors:

      Σ^(2) − Σ^(0) = Δ + Σ_A + Σ_B,   Δ_pq = Σ_rs [2 (pq|rs) − (pr|sq)] (γ^(1) − γ_HF)_rs

  - Σ_A and Σ_B stay as they are: G̃ keeps the start's occupations and its levels ε̃ there. Δ is the same whatever the
    kernel, the response, the vertex and the levels, since cycle 1 from `'HF'` is.
  - SG-I/L and SG-Γ/W have this term (class α of the comparison note). With BSE(2)'s response and P-dyn, Σ_A + Σ_B holds
    10 of the exact self-energy's 14 diagrams at v³, for either kernel. The other four are Δ's.
  - `'first'`, the one to use, is γ^(1) to first order in cycle 1's self-energy: the integral of G^(0) Σ^(1)_c G^(0)
    over the poles below μ, its symmetric part. With the satellites D_y and the couplings C_b (outgoing) and C
    (incoming) of Σ^(1)_c,pq(z) = Σ_y C_b,py C_yq / (z − D_y), holes i, j and particles a, b, the change γ^(1) − γ_HF
    is the symmetric part of the blocks

        ij:  −Σ_(D_y > μ) C_b,iy C_yj / ((D_y − ε_i)(D_y − ε_j))
        ab:   Σ_(D_y < μ) C_b,ay C_yb / ((D_y − ε_a)(D_y − ε_b))
        ia:  [Σ_(D_y > μ) C_b,iy C_ya / (ε_i − D_y) + Σ_(D_y < μ) C_b,iy C_ya / (ε_a − D_y)] / (ε_i − ε_a)

    and ai, which is ia with C_b,ay C_yi in place of C_b,iy C_ya. This is the formula of the GW density
    (`casida_density_blocks`) with cycle 1's couplings. Its trace is zero, so the number of electrons stays. No
    denominator is smaller than the gap. At v² it is the exact second-order density. MP2's unrelaxed density has the
    same blocks ij and ab and leaves ia out.
  - `'whole'` is the density of the whole line G^(1)(z) = [z − ε − Σ^(1)_c(z)]^−1 with its poles left of μ occupied,
    SG-I/L's `density1`. It is taken as the integral of (G^(1) − G^(0))(μ + iw) dw/(2π), without the eigenproblem of H1,
    on Gauss–Legendre grids of CLOSED_FORMS_DENSITY_GRIDS nodes in turn until two agree to CLOSED_FORMS_DENSITY_TOL
    (with frozen cores 40 nodes on 21 molecules in 6-31+G\* and 80 on Ne and HF in aug-cc-pVTZ, with all electrons 80 or
    160). This density does not keep the number of electrons, because Σ^(1) is built on the start's line and not on
    G^(1). H2O gains 0.0023 in 6-31+G\*, the same with the symmetric part of Σ^(1), and 0.0021 with G0W0's self-energy,
    which has no vertex. RuntimeError is raised where no two grids agree, and where the density gains or loses more than
    half an electron (CLOSED_FORMS_DENSITY_TRACE), as it does when a quasiparticle pole of G^(1) has crossed μ.
  - Δ takes the symmetric part of either, and the two Δ differ from the fifth order on. Both densities are unrelaxed: Δ
    does not act back on them. A relaxed density, which ADC can take too, adds Δ_ia / (ε_i − ε_a) to its block ia until
    the two agree (for GW in Bruneval et al., arXiv:2607.15695). There is no option for it.
  - An (n, n) matrix is taken as the change γ^(1) − γ_HF per spin itself, so that several variants can share the one
    that `cycle1_density(start, which)` returns. The density in place of its change is refused, by its trace.
  - Cycle 1's density needs a stable TDHF at the start's levels, whatever the variant and its levels, and raises
    UnstableStart without it. `closure='dyson'` has G^(1)'s density already and refuses the option.
- **The root.** Σ_A and Σ_B close with different ends, so the pp residues of Σ^(2) − Σ^(0) are not squares and can be
  negative. Its quasiparticle root can then carry Z > 1. `quasiparticle` passes `z_max` = CLOSED_FORMS_Z_MAX = 2 to
  `paired_root`, which keeps the root nearest the level among those with Z from 0.5 to 2 (weights above one, in the
  section on SG-I/L's cycle 2). On the IP panel of 2026-12-21 (ADA job 1004883) the rule with Z in (0, 1] kept satellites
  17 to 21 eV away, at Z 0.02 to 0.11, on six rows of NaF and LiF/6-31G whose quasiparticle roots have Z 1.01 to 1.21.
  The cap keeps out the closer near-tangencies, whose weights grow without bound.
  - The level that the rule measures from is e_p + Δ_pp, so it moves with the density update, as in SG-I/L.
  - Cycle 1's Σ^(1) has the vertex at one end only, so its residues can be negative too, and `cycle1_levels` uses the same
    rule since 2026-12-22. Before, the level of CH2O's 1b2 orbital in aug-cc-pVTZ was a satellite at 21.924 eV (Z 0.102)
    in place of its quasiparticle at 17.747 eV (Z 1.146), and in Ne/aug-cc-pVTZ seven empty orbitals had levels 61 eV too
    high.
  - Many empty orbitals have no root with Z above 0.5 at all (21 of CS/aug-cc-pVDZ's 44 orbitals). Their level is a
    satellite by the scheme's own definition of G̃.
- **Excitations of negative norm** (since 2026-12-23, section [Excitations of negative norm](#excitations-of-negative-norm)).
  TDHF at the start's levels (which gives cycle 1's), TDHF at ε̃ (the kernel's L^(1)) and BSE(2)'s response can each have
  them, and all three then get imaginary amplitudes as above.
  - `FirstCycleKernel` works in real numbers. Each of its sums over a boson holds the boson's amplitudes twice, once in
    the coupling t^m or K^C_n, so the sign of the norm goes on those two alone. It takes such a boson only with the solver
    that `static_kernel_blocks` passes on (`signed_casida`). `second_order_bse` passes none and refuses it as before.
  - A response with an imaginary energy has no T = 0 limit. The variants that need it raise UnstableStart, with the
    response's name in the message (`TDHF at the levels` or `BSE(2)'s response`). The others run, unless `density` asks
    for cycle 1's.
  - C2 and BN in aug-cc-pVTZ (factor cut 1e-4) have their lowest excitation, a degenerate π pair, at these energies
    (eV, the norm −1 where marked):

    | response | C2 | BN |
    |---|---|---|
    | TDHF at HF's levels | 1.513 (−) | 0.577 (−) |
    | TDHF at cycle 1's levels | 0.553 (−) | imaginary, Ω² = −4.3e-4 Ha² |
    | BSE(2)'s with L_0 at HF's levels | 0.547 | 0.488 |
    | BSE(2)'s with L_0 at cycle 1's levels | 1.319 | 1.193 |

    So BN has no variant with L^(1) at cycle 1's levels. In 6-31+G\* (the same cut, frozen core) C2 has none either
    (Ω² = −7.0e-5 Ha²), and the lowest energy of BN's BSE(2) response with L^(1) at HF's levels is imaginary there too
    (−3.0e-4 Ha²).
  - Closed with BSE(2)'s response, six of the eight combinations of levels, kernel and vertex exist for C2 in 6-31+G\* and
    four for BN. C2's HOMO lies 530 to 1720 meV above sCI's 12.205 eV over the six, and BN's 21 to 215 meV below sCI's
    11.767 eV over the four.
- **Cost.** n_S = n_o n_v is the number of particle–hole pairs. One pass takes 2 n² n_S² (n_S + N_aux) + 8 n_S⁴ operations
  with the kernel's L^(1) and 2 n² n_S² (N_aux + 2n) with L_0, at 36 GFlop/s on one thread of the workstation. More
  orbitals p add little (three rows of H2O/aug-cc-pVDZ took 1.1 times one). On H2O a HOMO row with L^(1) takes 0.02 s in
  6-31G with all electrons (0.9 s by the path before 2026-12-22, whose time goes as n² n_S⁴), and with a frozen core
  1.2 s in aug-cc-pVDZ and 53 s in aug-cc-pVTZ (n = 91, n_S = 348, 2.2 GB), where its root takes 3.4 s. For CO2 in
  aug-cc-pVTZ (n_S = 1016) a pass is sized at 35 min. The static kernel with L^(1) that shapes BSE(2)'s response then
  costs more than the rows. Under P-ph a row takes milliseconds. The density update takes 11 s for H2O/aug-cc-pVTZ,
  nearly all of it for cycle 1's satellites, and `'whole'` 2 s more.

```python
from src.SingleReference.HedinCycles.closed_forms import CBB2Cycle2
from src.SingleReference.HedinCycles.closed_forms.cb_b2_cycle2 import cycle1_density, cycle1_levels

levels, Z, kept = cycle1_levels(start)                 # cycle 1's quasiparticle energies from (HF)
c2 = CBB2Cycle2(start, levels, kernel='L1', response='L2', vertex='dyn')
root, sigma = c2.quasiparticle(p)                      # w = e_p + (Sigma^(2) - Sigma^(0))_pp(w), e_p the HF level
rows = c2.quasiparticles([p, p - 1])                   # [(root, sigma)] of several orbitals at about the cost of one
root_a, _ = c2.quasiparticle(p, parts=('pp',))         # Sigma_A alone

change = cycle1_density(start)                         # cycle 1's density minus the start's, to first order
c2 = CBB2Cycle2(start, density=change)                 # the static term on it, the same as density='first'
```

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

`tests/test_hedin_closed_forms_cycle2.py` (fast, 34 s and 0.82 GB on one thread), SG-I/L's cycle 2:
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
  fallback taken at a window of 1e-3 Ha (3 of 3). With 500 complex pairs 1e-3 Ha off the axis and 2.5 to 8 Ha away the
  short search has fewer points than there are complex poles and gives the whole list's root.
- A TDHF energy next to the sum of two others, on LiH with one Ω_S moved to within 3e-7, 1e-8 and 2e-9 Ha of a sum
  Ω_V + Ω_T: the roots and Z of all rows against the line through those at ±1e-5 Ha (5.9e-13, 1.1e-11 and 5.0e-10),
  and a distance of 5e-10 Ha refused.
- `quasiparticle`'s root rule on two rows in 3-21G (frozen cores, factor cut 1e-4) where the largest Z up to one keeps
  another root: HF's 2σ level (40.79 eV and not 27.14 eV) and H2O's second empty level (−31.23 eV with Z = 1.17 and not
  −29.04 eV with Z = 0.14). Both roots solve the row's equation to 2.8e-13 Ha.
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

`tests/test_hedin_closed_forms_sggw.py` (fast, 48 s and a peak footprint of 0.61 GB on one thread), SG-Γ/W's cycle 2:
- Its own code paths, on linear H4/STO-3G (spacing 1.4 Bohr) and LiH/STO-3G (bond 1.6 Bohr) with exact factors. Δχ from
  its factors against `chi_at`, det(1 − Δχ(w)) = det(w − 𝔹)/det(w − d) with d = diag(d_j), M_Δ by 𝔹's eigenpairs
  against the inverse of 1 − Δχ, and on H4 the null vector p_x of 1 − Δχ at the 30 real Ω^(2)_x farther than 1e-3 Ha
  from Δχ's poles (2.4e-14 to 1.1e-11). The lemma at ±Ω_S, b_jᵀ M_Δ(±Ω_S) = 0, and M^(2) − 1 by its poles against M^(1)
  M_Δ − 1 (to 4.2e-11). The span test (1.8e-15 and 2.9e-15), and on H4 the vertex's residue at the re-screened ends, Σ_Q
  H_ν[B^Q] M_Δ(w_ν)_QP (9.1e-13). LiH's, 7.4e-9, is not asserted: an Ω^(2)_x lies 1.3e-8 Ha from a pair sum there, where
  M_Δ's pole form loses digits. Σ^(2)_c's pole list against its body form (to 4.9e-15), and on H4 against the closure's
  integral over the imaginary transferred frequency with (1 − Δχ)^−1 by `chi_at`, without the boson matrix and
  with the vertex's poles left in the integrand (8.1e-13). The one-orbital path against the full list's pp elements (to
  8.9e-15), its HOMO and LUMO roots solving the equation on the full list, and Z against a four-point difference.
- Orders on H4. The coupling circle (radius 0.3, 32 points): the λ² and λ³ coefficients of Σ_ΓW − Σ_IL, the
  difference of SG-Γ/W's and SG-I/L's Σ^(2), are 2.7e-12 of Σ^(2)_c's λ² coefficient, and its λ⁴ coefficient is 0.12
  of it, the first order of its own. By route C at μ, Σ_ΓW − Σ_L falls as λ⁷ (slopes 7.17 and 7.09 between λ = 0.4,
  0.2 and 0.1), Σ_ΓW − Σ_IL as λ⁴ (4.06 and 4.03).
- Route C against route A on H4 and LiH. The HOMO and LUMO elements at 10 real points (the route-A roots, 0.05 Ha below
  and above them, −1 Ha, which crosses poles of G^(1), and 1e-4 Ha below and above the HOMO's pole of G^(1)) to
  2.8e-12 relative, and the roots of the occupied levels and the LUMO to 6.3e-13 Ha and Z to 1.2e-11, in 2 evaluations
  and in 4 for LiH's Li 1s (Z = 0.11). Without re-screening, from 0.01 Ha off, milestone 2's exact SG-I/L roots to
  7.4e-15 Ha and Z to 3.5e-11, and on Ne/6-31G, which route A refuses by the span test, the HOMO root to rounding and Z
  to 2.1e-11. L by route C against the same deformation by adaptive quadrature (scipy's `quad_vec` with the dense
  vertex) on H4 (4.0e-13).
- The root search on its own (`newton_root`): on 200 random pole sums against brentq's root and the pole sum's
  derivative, on a cubic that its closing step carries exactly, from a guess that is the root, and without a root. From
  beside a pole of weight 1e-6 it finds the level's root and from beside one of 1e-8 none, where the search without the
  bound on |Z| gave energies that miss the equation by 0.6 and 0.3 Ha. On Ne's 2s level in model form, which has no real
  root, no step is longer than its bound (27 Ha without one).
- Route C at a complex pole of G^(1). On H2O/STO-3G, at the pair E_c with Im E_c = 0.0173 Ha, route C without
  re-screening and with CLOSED_FORMS_CD_NEAR at 0.005 Ha against SG-I/L's exact Σ^(2)_c for the O 1s orbital, at
  Re E_c and 0.01 and 0.04 Ha above it, to 1.1e-12 relative. The rule before the review of 2026-12-09 was off by 0.13
  at Re E_c, and the real distance without the window CLOSED_FORMS_CD_NEAR_RATIO |Im E_c| by 2.2e-5 at 0.01 Ha above.
- Against the backend, on the dimer (two sites, hopping 1, on-site repulsion 1, β 25, boxes 24 and 36) and H2/STO-3G
  (bond 1.4 Bohr, β 50, boxes 36 and 48). The backend's vertex of the end B^R contracted with M^(1) equals milestone 2's
  vertex of B^R at six points inside the box, the difference falling as box⁻³ (rates 2.99 to 3.04), and beyond the box
  its static part (2.9e-11 and 5.9e-14). From the same runs, M^(2) at m = 0 and 1 and Σ^(2) − Σ^(0) at n = 0 fall with
  the box (M^(2) at the rates 2.64 on the dimer and 2.81 on H2, Σ at 5.07 and 2.80). On linear H4 at β 70 and box 16 the
  backend's M^(2) is M^(1) M_Δ, not M_Δ M^(1): their antisymmetric parts differ from the backend's by 0.29 and 3.04 of
  the largest.

`tests/test_hedin_closed_forms_levers.py` (fast, 28 s and 0.15 GB on one thread), the exact cost levers and the merge:
- L1: `Blocks.left` against the dense blocks to 8e-16 (H2O/STO-3G).
- `near_pairs` against the dense test at every w_ν of H4/STO-3G: at the gap 0.02 Ha, and with the gap at its smallest
  distance and one ulp above, where the boundary decides.
- `chi_at` against the bubble form with the whole sandwich to 2.3e-12 (H2O/STO-3G).
- L3: chunks of one end and one pole against the default ones, on the HOMO's pole list with its pair terms (13 on
  H4/STO-3G, 137 on LiH/STO-3G with two-boson ones, to 1e-16), χ^(2) (6e-15) and route C (2e-14). The pole list in 3
  fork blocks, with several unit poles in a block and a chunk, against the default 64 to 1.9e-16.
- L2: two forked workers give one worker's pole list, χ^(2) and route C bitwise, χ^(2) with one fork for its resolvents
  and one for its chunks of ends, and `each_task` runs its tasks in child processes that do not fork again, in ranges
  and in turns. With CLOSED_FORMS_ENDS_MB at 1e-3 MB χ^(2) and route C's closures fork over single ends, though
  `chunk_mb` allows 256 MB.
- The merge: `pole_groups` gives the groups of its rule taken pair by pair on 3000 lists of poles on and around the
  merge distance, many with complex poles, and on the pole lists of H4 and LiH, and 2e5 poles equal to rounding one
  group, in conjugate pairs two.

`tests/test_hedin_closed_forms_irreps.py` (fast, 19 s and 0.4 GB on one thread), the point group's blocks (L4), on
N2/STO-3G (D2h) and CO/STO-3G (C2v) with frozen cores and LiH/STO-3G. Among N2's empty and CO's occupied poles some are
complex, and both have poles that do not reach the orbitals:
- The start gives each Coulomb factor one pair irrep, also after a cut that keeps 22 of 35 of them, and refuses labels
  of a wrong number and factors on two pair irreps. SG-I/L's HOMO and LUMO roots are those of the molecule without its
  point group to 4e-15 Ha.
- H1's eigenvectors, put together from the real arrays, solve H1 R = R E and LᵀR = 1 to 7e-15, and Ω_S, E_m and
  G^(1)'s density are those of one block.
- The vertex by irreps and its products Hᵀ L and H R equal the dense blocks to 6e-15, for the factors, the bare Coulomb
  ends and CO at the coupling 0.8 + 0.3i.
- Against the dense paths of the same cycle: χ^(2) to 2e-14, the HOMO's and the LUMO's pole lists to 8e-15 (LiH's with
  124 pair terms, 48 of them with two bosons), and route C's closures to 2e-14.
- Against the same factors on one block: the roots of both routes to 1.1e-14 Ha and Z to 7e-9 (the noise that complex
  poles leave in route C's slope). The lists have the length counted from the irreps, for N2's HOMO 1530 poles in place
  of 11595.
- Spin orbitals give the lists of spatial ones to 2e-14 and route C's elements to 9e-12 (LiH), and two forked workers
  those of one bitwise (N2).

`tests/test_hedin_closed_forms_near.py` (fast, 25 s and 0.66 GB on one thread), SG-I/L's quasiparticle root from the
poles near its level alone:
- On 240 constructed lists with residues of both signs, complex poles, pair terms and strong far poles, the search of a
  long list keeps the root of the rule, lists the others and gives their weights as the real eigenvalues of the upfolded
  matrix have them, to 1.2e-12, from the whole list and from one whose far poles are only summed. The search over the
  whole axis keeps the same root wherever there is a good one.
- On 166 lists without a real pole within 0.7 Ha of the level and with one to three complex pairs there, the same root
  and Z to 5.2e-15. Without the split of wide intervals 16 of them lose it, and so do the ten lists beside them for the
  rule with Z in (0, 1].
- `sigma_near` gives the whole list's Σ^(2)_pp near the level, its root, Z and other roots to 1.6e-13 for the 34
  orbitals of N2, CO and LiH in STO-3G and H2O/6-31G, also with up to 2e5 pair terms kept whole. Two forked workers give
  the same bits as one.
- `quasiparticle` takes the short list above CLOSED_FORMS_LIST_MAX poles, and the whole one where it is needed.

`tests/test_hedin_closed_forms_resolvent.py` (fast, 13 s and 0.33 GB on one thread), the sums without eigenvectors where
they would lose digits:
- The resolvent on 40 random upfolded matrices with complex eigenvalues, also transposed: with the poles near z left
  out, z on such a pole or 1e-12 to 1e-3 Ha beside it, against the sum over the other eigenpairs (4e-11 at most), and
  with z on a satellite or beside it against a dense linear solve (9e-11).
- `chi_at` against the bubble form at 172 frequencies, to 6e-11 at most: 0, 1e-7 i and 1e-4 i, differences of two
  occupied poles, and where a resolvent's frequency is a satellite, each also 1e-10 and 1e-6 Ha beside (H4, LiH and
  H2O/STO-3G, and CO/STO-3G in C2v with complex occupied poles). Without the gap the value at 1e-4 i is wrong by 4.3e-5.
- Route C's part from the imaginary grid at single points against the dense vertex at ±iν and all poles, to 1e-13 (N2
  and CO), and from one pass around a level against a pass at each of 888 points, to 7e-13 Ha, and to 8e-10 within 3e-4
  Ha of a pole E_m ∓ iν (LiH, H2O with all electrons, CO). A root search takes one pass. Two forked workers give the
  bits of one.

`tests/test_hedin_closed_forms_negative_norm.py` (fast, 16 s and 0.2 GB on one thread), starts whose TDHF has
excitations of norm −1:
- The solver on 300 random problems with a known solution, one to three excitations of norm −1 below, between and above
  the others, some degenerate: energies, equations and norms to 8e-14, and imaginary amplitudes for just those. A stable
  problem gives the bits of the path without them.
- Refused, each with its reason: imaginary and complex energies, two coupled excitations of opposite norm at one
  energy, and a start on its instability.
- A closed shell of four levels whose excitation of norm −1 lies above one of norm 1. The density response equals that
  of the linear response equations, which hold no amplitudes, to 3e-15, and every route gives the same Σ^(2), routes A
  and C to 2e-11.
- The same model against the backend at β = 40/Ha: Σ^(2) − Σ^(0) of SG-I/L and SG-Γ/W to 8.3e-4 and 1.5e-3 at the vertex
  box 36, falling with the box as its power −2.96 and −2.75. With real amplitudes SG-I/L is off by twice its size.
- C2/STO-3G, whose excitation of norm −1 is a degenerate π pair, in D2h and without a point group: every level's list,
  χ^(2) from the occupied poles against all pairs, the short list's root, route C without re-screening against the list
  in the root and Z, and two forked workers against one, bitwise.
- The two named flags of the screening on six four-level starts, some of them with one or two poles of W^(2) that have
  crossed the imaginary axis, to either side. Routes A and C count the same poles and raise
  `hedin_screening_unstable` for just these starts, also where the largest eigenvalue of Δχ(0) says the opposite. Route
  C raises `hedin_contour_grid_coarse` on its default grid for just the four with a pole close to the axis, on a finer
  grid only for the one 0.001 Ha from it, and agrees with route A to 1.1e-8 Ha wherever it does not. Two blocks of Δχ
  with a pole crossed each way count as two, with the larger turn of the two in any order of the blocks and nodes.
  C2/STO-3G has one, which its first node alone shows, and nothing is raised without the re-summation.

`tests/test_hedin_closed_forms_occupied.py` (fast, 48 s and 0.2 GB on one thread), cycle 2 on the occupied poles alone
against the cycle with all poles and its exact pole lists:
- The occupied poles, their projectors, G^(1)'s density and the resolvent with poles left out, to 1.4e-13, for all of
  them and above floors 0.03 to 1.6 Ha below μ, on H2O, CO, N2, C2 and Li2 in STO-3G and BF in 6-31G. χ^(2) from them
  to 4e-11.
- A line whose count of poles is wrong is not taken, and without the count the vectors fail. A chemical potential that a
  pole has crossed, χ^(2) under a floor, every sum over all poles and `SGGWContour` on such a cycle are refused.
- The places of 13,141 poles of Σ^(2)_pp, none of them missed.
- Σ^(2)_pp below μ, on the axis and off it, to 1.6e-10, for SG-Γ/W, its linearization and SG-I/L, also on a grid of
  its own.
- Li2's highest level with the window that leaves its first empty level outside, to 1.2e-14 Ha, and wrong by 2.8e-4 Ha
  with the fixed one. Points close to a floor to 4.4e-14. Points that need poles which are not held are refused.
- The search for SG-I/L's quasiparticle on 3000 random sums with residues of both signs, half of them without a start
  for Newton's method, against the eigenvalues of their arrowhead matrices: no wrong root where it is certain, and at
  most 0.1 % not certain. Eight sums that need one part of its rule each, and some where it has to say that it is not
  certain.
- 22 quasiparticles against the exact lists' or route C's with all poles, to 1.4e-11 Ha and 3.7e-10 in Z, among them
  O 1s of H2O, 0.33 Ha from its level, with a longer reach, and two levels without one.
- Two processes that share a pass through files, also where rounding makes them count different poles as bright, a run
  that goes on after a stop, and two forked workers against one, all bitwise. Files and rows of another calculation are
  refused.

`tests/test_hedin_closed_forms_mp.py` (fast, 4 s and 0.15 GB on one thread), E0 on the Hubbard dimer and seven
molecules at ten couplings from 0.01 to 1:
- The backend's HF start on the System at λ ends on f's levels to 8.9e-15 Ha, from D_HF and from the aufbau density of
  h_λ, without a flag (bar 1e-12 Ha, the SCF tolerance). Its Fock matrix at D_HF is f to 1.8e-15 of the largest
  element.
- The start's level spaces at λ are those at λ = 1 (to 6.5e-15), the factor cut keeps its rank and the cut factors'
  integrals scale with λ (to 6.1e-15), and λ = 1 gives the System bit for bit.
- `System.scaled` misses f's levels by at least 0.10 Ha at every λ < 1, so the first check tells the two scalings
  apart. The refusals.

`tests/test_hedin_closed_forms_diagrams.py` (fast, 17 s and 0.21 GB on one thread), the symbolic backend and the
exact sets:
- The exact sets at v¹ to v⁵ from both starts, with zero_d's counts at six loop weights and the skeletons, the notes'
  ten third-order diagrams, and the canonical form under 12198 random renumberings of the points.
- The loop: every scheme from both starts, and SG-Γ/W with `lag=False`, at cycles 1 to 3 through v⁴, with zero_d's
  counts at every order, every coefficient 1, every diagram in the exact set, cycle n exact through v^(n+1) from
  `'HF'` and v^n from `'H'`, the two cycle-based routes equal and the schemes nested. The SG schemes' cycle 3 at v⁵
  (704 and 864 diagrams from `'HF'`, 593 and 1032 from `'H'`).
- The kernels K_1 to K_3 through v⁴: zero_d's counts, inside the exact kernels, exact through v^n from `'HF'`. The
  refusals.

`tests/test_hedin_closed_forms_catalogue.py` (fast, 3 s and 0.17 GB on one thread), the catalogue through v⁴:
- The identifiers (skeletons first, `'HF'`'s without a gap, the forms' hash pinned), the sets' sizes, coefficients and
  nesting, and the kernels'.
- The differences at each cycle's first order of its own, with the equal sizes one factor ℓ apart, SG-Γ/W's drops,
  the reversal (the exact sets closed, the schemes' sets not at their first order of their own) and the json form
  read back.
- The drawings of 269 self-energy and 70 kernel diagrams without a problem, with three planted faults found. The
  refusals.

`tests/test_hedin_closed_forms_evaluator.py` (fast, 18 s and 0.18 GB on one thread), the evaluator and the orderings:
- The divided differences e[x_0..x_k] against mpmath at 250 digits over 540 sets of 1 to 5 points (to 2.3e-14).
- The Fock diagram, the textbook Σ^(2) by both paths on H2, H4 and N2/STO-3G (N2's degenerate π levels), and its
  finite-temperature form (to 1.9e-15).
- The two paths diagram by diagram through v⁴ on H2 and H4 and through v³ on N2, the evaluator at β gap = 200 (to
  6.2e-14, TEST_PLAN's bar 1e-12), a quadrature over the times at small β (to 5.9e-14), the reversal and the reality
  on H4, β gap up to 1e5 without an overflow, `sigma_sum` and the refusals.

`tests/test_hedin_closed_forms_orders.py` (fast, 19 s and 0.15 GB on one thread), the sets at T = 0 at v² to v⁴ and
cycle 3's static diagrams through v⁵, on H2/STO-3G, linear H4/STO-3G and H2/6-31G (bond and spacing 1.4 Bohr), the
closed forms' λ^k coefficients from a circle of complex couplings:
- The exact set against the oracle's static and dynamic parts (to 9.8e-12 relative, bar 2e-10).
- Cycle 1 against milestone 1 (to 1.1e-14), with no static diagram.
- SG-I/L's cycle 2 against milestone 2: the static diagrams as they stand against the static part with G^(1)'s
  density as it stands, the symmetrized ones against the Hermitian density, and the dynamic part (each to 2.9e-13).
  From v⁴ on the two readings of the density differ by more than 1e-2 of the largest element on H4 and H2/6-31G.
- SG-Γ/W's dynamic part against milestone 2b's route A (to 1.5e-11, bar 1e-9), which checks SG-Γ/W's λ⁴ coefficient
  in the closed forms' own coupling, and its static diagrams equal SG-I/L's as sets.
- Cycle 3's static diagrams at v³ to v⁵ (4, 28 and 112 of SG-I/L, 4, 28 and 132 of SG-Γ/W) as they stand against
  Σ_HF[G^(2)] − Σ_HF[G^(0)], with G^(2)'s density as it stands from milestones 2 and 2b (to 9.5e-13, bar 5e-11, and
  1.9e-11, bar 1e-9). At v⁵ the potential of the Hermitian density misses them by more than 1e-2 of the largest
  element on H4 and H2/6-31G, so the check sees their orientation.

`tests/test_hedin_closed_forms_orders_v5.py` (slow, 62 s and 0.13 GB on one thread), the same checks of the exact set
and of cycles 1 and 2 at v⁵ (1334 exact diagrams, 16 of cycle 1, 188 and 256 of the SG schemes' cycle 2): the exact set
to 7.1e-11, cycle 1 to 4.1e-14, SG-I/L to 2.4e-12 and SG-Γ/W to 9.8e-11.

`tests/test_hedin_closed_forms_backend_orders.py` (fast, 32 s and 0.13 GB on one thread), the backend against the sets
on H2/STO-3G (bond 1.4 Bohr), on E0's System at the couplings 0.0125, 0.025, 0.05 and 0.1, at the Matsubara points
n = 0, 1, 2, 4 and 8 and in the static part. The quantities: cycle 1 (box 12 at m_boson 128 to 1024), and SG-I/L's
and SG-Γ/W's Σ^(2) − Σ^(1) and their difference at cycle 2 (boxes 32, 48 and 72 at m_boson 256, and 72 at 512):
- Below a quantity's first order the fit's coefficient vanishes (below 3.7e-8 relative to the first order's sums,
  bar 1e-6).
- At the last grid each δ_k lies at least SET_MARGIN = 5 times below the quantity's smallest diagram at v^k (25 times
  or more measured), and cycle 1's δ_3 below CYCLE1_V3_TOL = 1e-4 (5.4e-6 measured), each relative to the largest
  element of its part of the sets' value (the static part or the points, the other part where its own vanishes). So
  the sets neither add nor drop a diagram that H2 can see. H2 cannot tell a diagram from its reversal, which the H4
  file checks (the section The diagram sets).
- δ_k falls with the box (with m_boson for cycle 1) at a rate between 2 and 4.5 at every point (2.6 to 3.8 measured),
  and its limit by two Richardson steps lies at least 3 times below its value at the largest box (at m_boson 1024 for
  cycle 1).
- The m_boson step from 256 to 512 at the largest box lowers the static part of the cycle differences at v³ and v⁴,
  and the scheme difference at v³ (zero in the sets) at the points, more than 3 times.
- No numerical flag, and one β and μ at every coupling.

`tests/test_hedin_closed_forms_backend_orders_h4.py` (slow, about 240 s on one thread, 0.36 GB at one coupling), the
same on linear H4/STO-3G (spacing 1.4 Bohr), whose four orbitals see diagrams that H2's two cannot sign apart, at the
boxes 48, 72 and 108 at m_boson 256 and 108 at 512 (rates 2.4 to 3.0, the smallest diagram at least 0.21 of the
largest).

Checked beside the tests, for milestone 3 (the project's notes of 2026-12-10 to 2026-12-21):
- The catalogue through v⁵ (27 s and 0.78 GB on one thread) with its 3911 drawings, the cycle-based I/L route and
  SG-Γ/W with `lag=False` against it at v⁵, and the cycle-based schemes at v⁵ (1024 diagrams from `'HF'`, the checks
  of the diagrams test's cycle 3).
- The divided differences over 1386 sets of 1 to 7 points (to 1.3e-13), and the two paths over β gap from 20 to 1e5,
  which differ by about 2β exp(−β gap / 2) below β gap = 100.
- The backend at larger grids on ADA: H4's SG cycle 2 at the boxes 48 to 108 and H2's cycle-based cycle 2 (jobs
  1000269 at 4cb9a3a and 1002669 at bed5746, the latter for a fifth coupling), H2's cycle 3 at the boxes 54 to 108
  (job 1002669, bed5746) and H4's cycle 3 at the boxes 12 to 30 (job 1003229, bed5746), with the results of the
  section The diagram sets.

Checked beside the test (the project's notes of 2026-12-09):
- H2O/STO-3G (O–H 1.81 Bohr, angle 104.4°) through the derivation's checks, to 3.8e-11 at most, and route C against
  route A on H4, LiH and H2O at 11 real points each, to 1.3e-10 relative at worst, with the HOMO and LUMO roots within
  4.0e-13 Ha. With 10 nodes per panel instead of 12 the worst point is 2.4e-10, and with 8 it is 1.6e-7. On the IP
  panel's He/cc-pVDZ and H2/cc-pVDZ the two routes' roots agree to 4.4e-15 and 2.2e-13 Ha.
- The λ⁴ coefficient of Σ_ΓW − Σ_IL on H2/STO-3G against the backend's, at four Matsubara points. The backend scales the
  Coulomb integrals by λ and solves HF again at each λ, while `coupling` keeps the (HF) start's levels and orbitals, so
  the two series have different λ⁴ coefficients (and none at λ² and λ³). The check therefore puts the closed form at
  full coupling on the backend's own start at each λ and fits both the same way. With the backend's box extrapolated
  from 24, 36 and 54 the two λ⁴ coefficients differ by 9.2e-4 relative, and from 36, 54 and 81 by 4.6e-4.
- L's poles on H4, in the HOMO's element by route C at E_m − Ω_S, with E_m the HOMO's pole of G^(1) and Ω_S = 0.96259
  and 1.57097 Ha: the element grows as δ^−k at the distance δ, with k about 1 for SG-I/L, 0 for SG-Γ/W and 2 for L, the
  double pole above.

`tests/test_hedin_closed_forms_other_starts.py` (fast, 15 s and 0.21 GB on one thread), the starts of the section Other
starts:
- With U = v and V = 0 a static start gives Hartree-Fock's numbers on every route, and to the last bit where neither is
  given.
- On a model of five levels with a random U and V the closed vertex at Ω = 0 equals the derivative of cycle 1's
  self-energy with respect to a one-body perturbation of the self-consistent start, to 1.3e-10 relative.
- On that model and on H2O/STO-3G from the three starts, the excitations are those of the matrices A and B written out,
  and the pole lists, the body form, route C and the occupied poles alone agree (1.4e-13 relative at most), on the model
  and from qsGW also without the point group. There SG-Γ/W's two routes agree as well (1.3e-12). Cycle 1's quasiparticle
  is that of its arrowhead matrix, also with a weight of 1.29, and two forked workers give the bits of one. A shift that
  lifts the highest occupied level above μ is taken while the level's pole stays below μ. Where it does not, the
  occupied poles refuse it and the cycle with all poles raises its flag.
- The orders of the section Other starts against full CI.
- The starts against their definitions on H2O/6-31G, also with 9 of the 77 Coulomb factors, which tells the terms of the
  full factors from those of the cut ones. COHSEX with W(0) from the RPA's excitations, 3e-11 Ha, with the same levels
  in spin orbitals, and in STO-3G the same cycle 1 and SG-I/L energies. qsGW against its self-energy at its own levels,
  6e-11 Ha, and against the levels of `qsgw_eigenvalues`, 4e-8 Ha. PBE0 and PBE against pyscf's levels, 4e-8 Ha, and
  with a frozen core against pyscf's Kohn-Sham matrix, 7e-12 Ha.
- What is refused, C2 from qsGW included, and how the iterations end.

`tests/test_cb_b2_cycle2.py` (fast, 53 s and 0.39 GB on one thread), CB-B2's cycle 2:
- The SG-I/L limit (`closure='dyson'`, `kernel='L1'`, `response='TDHF'`, the start's levels) equals SG-I/L on H4 and
  LiH/STO-3G bit for bit, the full list, the one-orbital path (SG-I/L's own there) and the roots and Z.
- The closure is the eigen-decomposition of H̃ (H̃R = RE, LᵀR = 1, the resolvent) to 5.1e-14. Σ_A of the response L_0
  is GF2 at the levels to 2.6e-15, and P-ph equals its direct form to 6.2e-16.
- For the ten variants on H4 and LiH/STO-3G (LiH's degenerate π levels give 144 and 96 pair terms of double poles), the
  pole list equals the body form (1.5e-14). The one-pass diagonal elements of every orbital equal the list's, for the
  whole vertex and for each of its blocks alone (5.9e-13, on Li's 1s, where the terms cancel to 1/2000 of their size),
  and three orbitals' roots and Z those of the list (1.9e-14). One variant also at a negative coupling, where the
  factors are imaginary. On LiH stretched to 4.4 Bohr an empty orbital has its root of Σ^(2) at Z 1.031, where the rule
  with Z in (0, 1] keeps one at Z 0.284.
- Near-coincident poles, on a bent H4/STO-3G chain without symmetry. With the gap below which a pair stays whole raised
  from 1e-6 to 0.2 Ha, pair terms of all four kinds occur together, with amplitudes up to 4e-3 Ha³, and the diagonal
  elements stay the full list's at the default gap (8.4e-15). With a level moved onto a satellite it couples to, which
  the full list refuses, they equal the limit of the full list from both sides (4e-11, the limit's own error at
  d = 1 mHa, which falls as d⁴). With CLOSED_FORMS_TRIPLE_LOSS lowered until one orbital is refused, `quasiparticles`
  gives NaN and the reason for that one and the same roots as before for the others.
- The bare pairs' two-boson coefficients are exactly zero, and P-dyn's blocks as they act do not move when K_eff
  leaves the seed's fields.
- The λ^2 to λ^4 coefficients of Σ_A and Σ_B at fixed levels (the start's and cycle 1's), from a circle of complex
  couplings, equal the diagram sets of their definitions on the symbolic backend (`sigma_il(G, K L)` and
  `sigma_il(G, K_c L)` with K_c = `kernel(S_c, G)`), evaluated by time orderings, to 1e-15 on H4 (through λ^4) and
  H2O/STO-3G (through λ^3). Σ_B has no λ^4 term with L_0 in both places, and gains one when the kernel keeps L^(1).
- BSE(2)'s Casida matrices equal the static kernel assembled as `second_order_bse` adds it, its bosons equal
  `second_order_bse`'s static roots on the same factors to 1.5e-14, and K_eff maps a random density by A_eff and
  B_eff, real or complex.
- `cycle1_levels` solves the equation of `Cycle1`'s poles and gives the rule's root among all of its roots, on H4,
  H2O/6-31G and LiH at 4.4 Bohr. Two levels are a quasiparticle at Z > 1 where the rule with Z in (0, 1] keeps a
  satellite: Li's 1s in that LiH (Z 1.044 and 0.048), and CH2O's 1b2 orbital in 6-31G (1.749 and 0.117).
- The root rule with `z_max` 1, 2 and 10 on eleven self-energies of one to three poles with negative residues, against
  every root of the equation, the real eigenvalues of [[e_p, cᵀ], [c, diag z]] with c² the residues: a quasiparticle
  above one, near-tangencies near and far from the level, a farther root that the rule with Z in (0, 1] prefers, roots
  on either side of Z = 0.5, two roots 11 µHa apart, and a case without any root with Z in (0, 1]. Nine of them again
  with 200 poles of 1e-12 Ha² about the level, with far poles and the compressed search, and with a complex pair of
  poles. The search itself (`_good_roots`) finds every good root of 150 random lists and no other. A root 7 mHa from a
  double pole is refused, and kept where the double pole has no weight.

`tests/test_cb_b2_negative_norm.py` (fast, 15 s and 0.19 GB on one thread), CB-B2 from starts whose responses have
excitations of norm −1:
- A closed shell of four levels with one such excitation in TDHF, singlet and triplet, and in BSE(2)'s response.
  `FirstCycleKernel`'s four raw blocks equal the backend's kernel δ(Σ_H + Σ^(1))/δG minus TDHF's at three transfers, to
  1.8e-5 (singlet) and 2.8e-5 (triplet) after a Richardson step. With the sign left out they are off by more than their
  size.
- The same model's Σ^(2) − Σ^(0) for the ten variants equals the backend's at β = 40/Ha by their definitions, to 9.3e-4
  with P-dyn and 1.1e-5 with P-ph after a Richardson step over the vertex boxes 24 and 48. The static K_eff is the code's
  own there, for L^(1) the kernel of the first item. With the sign left out the eight variants that hold such an
  excitation are off by 6 to 130 %.
- At the start's and at cycle 1's levels the ten variants equal those at the coupling 1 + 0i to 4.0e-14. The amplitudes
  there come from the complex problem, normalized without a complex conjugate and without `signed_casida`. Both take the
  same K_eff.
- The pole list, the body form and the one-pass diagonal elements agree to 3.4e-13, the roots and Z to 5.8e-14, and the
  response with its linear equations to 5.8e-15, also on C2/STO-3G at 1.36 Å with its π electrons alone, whose
  excitation of norm −1 is a degenerate pair in all three responses.
- Refused, with the unstable response's name: an imaginary energy of TDHF at the levels and of BSE(2)'s response, each
  where A − B is not positive and where only A + B is not. A stable start never calls the solver.

`tests/test_cb_b2_density.py` (fast, 5 s and 0.15 GB on one thread), CB-B2's density update:
- `'whole'` equals SG-I/L's density of G^(1), from the eigenvectors of H1, to 4.4e-15, and the static term SG-I/L's to
  1.6e-15: on H2O/6-31G, also with its response factors cut, C2/STO-3G (excitations of norm −1) and H4/STO-3G at the
  couplings −0.3 and 0.4 + 0.3i. On the same starts `'first'` equals the integral of G^(0) Σ^(1)_c G^(0) on 200 nodes,
  with Σ^(1)_c from its poles, to 2.9e-15, and its trace is zero to 5e-16.
- The static term of a random density equals the explicit sum over the integrals to 2.3e-14, on the start whose response
  factors are cut and so give other integrals.
- The coupling expansion on H4/STO-3G: both densities at λ² are the exact second-order density, from perturbation theory
  in all determinants (1.5e-13), and Δ at λ³ and λ⁴ is the diagram set of its definition for either (7e-16). At λ⁵ the
  two differ. Σ^(2) − Σ^(0) with P-dyn and BSE(2)'s response equals the exact self-energy's diagrams, 2 at λ² and 14 at
  λ³, with either kernel (1.6e-16). Without the update Δ's four are missing.
- For the ten variants at cycle 1's levels on H4 and LiH/STO-3G Δ is the same explicit sum, the pole lists stay the same
  bits, and every form of the self-energy, also of the vertex's parts alone, is the lists plus Δ. The roots solve the
  new equation (6.3e-14), and those of the four variants with BSE(2)'s response are the rule's among all of its roots.
- Without the option, and with a change of zero, the static term is zero and the roots are the same bits. Refused, each
  with its reason, are an unknown name, a matrix of another shape, of words or booleans, with a nan or an imaginary
  part, the density in place of its change, the option with `closure='dyson'`, grids that do not converge, a whole line
  with a pole that has crossed μ, and a start whose TDHF is unstable.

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
- **Against FCI.** On the 42 kept rows with an FCI reference the exact cycle 2 has a mean absolute error (MAE) of 56.4
  meV and a mean signed error (MSE) of +32.9 meV, the backend 58.9 and +34.0 meV, and the exact cycle 1 185.9 and −20.1
  meV. Cycle 2 is closer to FCI than cycle 1 on 39 of the 42.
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

Milestone 2b's panel note (the project's notes, 2026-12-09) adds SG-Γ/W's cycle-2 roots at T = 0 on the same rows, by
route C on all 72 and by route A on the 9 rows of He/cc-pVDZ, H2/cc-pVDZ, He/cc-pVTZ and BeH2/6-31G (ADA jobs 1275373
and 1275374 at d9b51ef).
- **Checks.** Route C minus route A is at most 1.1e-10 Ha on those 9 rows, and route C without re-screening gives
  SG-I/L's exact roots to 3.3e-11 Ha on all 72. Every root search of route C (a secant search at that commit)
  converged, with a residual of at most 1e-10 Ha and Z in (0, 1].
- **Against FCI.** On the 47 FCI rows with a cycle-2 root the MAEs are 67.7 meV for SG-I/L (56.4 on the 42 of them the
  backend keeps, as above), 77.5 for SG-Γ/W and 82.6 for L, against 220.6 for cycle 1 and 209.9 for G0W0@HF. The MSEs
  are +43.4, −10.8, −16.5, +18.0 and +32.7 meV. SG-Γ/W is closer to FCI than SG-I/L on 19 of the 47. On the 20 HOMOs
  outside NaF, LiF, NaCl, LiCl and BeO in 6-31G the MAE moves little, from 33.9 to 36.1 meV. On these five ionic labels
  the re-screening moves the IPs by −77 to −542 meV and overshoots FCI, with the MSE of their 10 rows going from +116.6
  to −133.8 meV. It narrows the HOMO–LUMO gap on 18 of the 25 labels, by up to 0.56 eV (NaF/6-31G) and by 7 meV on
  Ar/6-31G, and widens it by 3 to 57 meV on the other 7 (He and Ne in both bases, Ar/cc-pVDZ, H2/cc-pVDZ and HF/6-31G*).
- **L.** L − SG-Γ/W is at most 3.7 meV outside the five ionic labels and up to 69 meV on them (NaF/6-31G HOMO), so there
  the terms of M_Δ beyond the linear one matter near the root.
- **Against the backend.** On the 58 rows where the backend keeps both its SG-Γ/W and its SG-I/L root, the closed form
  lies 4.4 meV from the backend's SG-Γ/W root on average and 29.2 meV at most (NaF/6-31G LUMO), against 1.7 and 13.6
  meV for SG-I/L. The backend leaves out 11 of
  SG-Γ/W's FCI rows, 7 of them on the ionic labels, and the closed form gives all 11 with Z from 0.78 to 0.94.
- **Cost.** On the labels with N1 = 784, Δχ at 64 to 76 nodes takes 5.1 to 6.0 min on 4 workers of one thread, then each
  SG-Γ/W root 2.3 to 4.4 min on one thread (L's 2.3 to 4.1 min, and SG-I/L's by route C 0.9 to 1.4 min), at most 32 min
  per label in all. The main process peaked at 2.2 to 2.6 GB and each of the 4 workers at 2.1 to 2.5 GB, their sum not
  measured. The panel took 47 min on one ADA node.

## Tolerances

In `src/Base/numerics/constants.py`, each with its reason there:

| constant | value | meaning |
|---|---|---|
| CLOSED_FORMS_CD_NEAR | 0.02 | route C subtracts each pole of G^(1) whose real part lies within this distance (Ha) of the point's, or within CLOSED_FORMS_CD_NEAR_RATIO times their imaginary distance if that is larger, and each pole the deformation crosses |
| CLOSED_FORMS_CD_NEAR_RATIO | 3.0 | route C's window for a complex pole of G^(1), in units of its imaginary distance to the point: it keeps a pole left in the integrand at least arctan 3 = 1.25 from the grid's line in ln ν |
| CLOSED_FORMS_CD_NEWTON_MAX_ITER | 20 | the most evaluations of Σ_pp in route C's root search |
| CLOSED_FORMS_CD_NEWTON_REACH | 0.1 | the longest step (Ha) of that search |
| CLOSED_FORMS_CD_NEWTON_STEP | 1e-7 | the imaginary part h (Ha) of the points at which that search evaluates Σ_pp, for its value and slope at once |
| CLOSED_FORMS_CD_NEWTON_TOL | 1e-8 | the search ends when the cubic changes the parabola's Z by less than this fraction, or when a step is below it (Ha) |
| CLOSED_FORMS_CD_NEWTON_Z_MIN | 1e-3 | an end of that search with a smaller \|Z\| counts as none: beside a pole of small weight its tests hold without a root |
| CLOSED_FORMS_CD_NODES | 12 | Gauss–Legendre nodes on each panel of route C's imaginary grid |
| CLOSED_FORMS_CD_PANEL | 2.0 | the largest width of a panel of route C's grid in ln ν |
| CLOSED_FORMS_CD_TAIL_NODES | 8 | nodes of route C's grid on [0, ν_lo] and beyond ν_hi |
| CLOSED_FORMS_CD_PHASE_STEP | 0.1 | the largest turn of the phase of det(1 − Δχ) between two of route C's nodes, in units of π, without the flag of a coarse grid |
| CLOSED_FORMS_CD_WINDOW | 0.25 | route C takes the imaginary grid's part of an element in one pass over the nodes for all points within this distance (Ha) of a real energy |
| CLOSED_FORMS_CD_WINDOW_ROOM | 1.5 | on the occupied poles alone, the half width of such a pass is at most the distance of its middle from μ, and from the line down to which the poles are held, over this |
| CLOSED_FORMS_CHUNK_MB | 256 | the levers' chunks (L3): the blocks of the ends, the left products, the two-boson arrays, the occupied poles of χ^(2) and route C's re-screened ends are taken in chunks of about this many MB in each process |
| CLOSED_FORMS_COMPRESS_MIN | 10000 | above this many real poles `paired_root` searches near the level alone, or with z_max = 1 a compressed list first |
| CLOSED_FORMS_COMPRESS_NODES | 12 | nodes of the Gauss rule that replaces one bin of far poles |
| CLOSED_FORMS_COMPRESS_RATIO | 1.5 | ratio of the geometric bins of far poles |
| CLOSED_FORMS_COMPRESS_TOL | 1e-8 | the largest move (Ha) of the polish on the whole sum that keeps the compressed root |
| CLOSED_FORMS_COMPRESS_WINDOW | 2.0 | poles within this distance (Ha) of the level stay exact in the compressed list |
| CLOSED_FORMS_CONFLUENT_PAIR | 1e-12 | a pair whose level difference is below this is confluent: no pole, the backend's Ω = 0 term |
| CLOSED_FORMS_CONFLUENT_GAP | 1e-6 | two poles of one of cycle 2's partial fractions closer than this (Ha) are refused (ConfluentPoles), or kept whole as a pair term by the one-orbital paths (E_m − w_ν = D_k, while Ω_S = Ω_V + Ω_T has CLOSED_FORMS_TRIPLE_GAP there), and a pole of W^(2) whose real part lies this close to zero is refused (UnstableScreening) |
| CLOSED_FORMS_COUNT_TOL | 1e-8 | a line of the projector on the occupied poles is used where its count of poles is that of the zeroth-order energies left of it to this. The files of a shared pass must hold the same frequencies, points and traces of the re-screening to this, relative above 1 |
| CLOSED_FORMS_CUT_REACH | 0.25 | the occupied poles are held down to a line at most this far (Ha) below the floor asked for |
| CLOSED_FORMS_DARK_TOL | 1e-10 | an occupied pole from the projector whose right vector on the orbitals is below this fraction of its irrep's largest counts as dark |
| CLOSED_FORMS_DEFECTIVE_COND | 1e10 | a boson matrix whose eigenvectors' condition number in the 1-norm exceeds this is refused as defective (a double pole of W^(2), not carried). Below it a condition number c costs about c × 1e-16 of relative accuracy |
| CLOSED_FORMS_DENSITY_GRIDS | 20, 40, … 640 | nodes of the grids on which the density of cycle 1's whole line (CB-B2's `density='whole'`) is taken in turn |
| CLOSED_FORMS_DENSITY_TOL | 1e-8 | the largest difference of an element between two such grids in a row at which the finer one is taken (itself off by at most 2e-12 for atoms up to Ar, 1e-9 for HBr) |
| CLOSED_FORMS_DENSITY_TRACE | 0.25 | a change of the density whose trace per spin is larger is refused for CB-B2's static term: the density given in place of its change, or a quasiparticle pole of G^(1) that has crossed μ. Cycle 1 changes it by at most 0.013 on 23 molecules |
| CLOSED_FORMS_EXP_CLUSTER | 2.0 | the evaluator's divided differences of exp(−β x) use the recurrence over points at least this over β apart, and the cluster's Taylor series below |
| CLOSED_FORMS_EXP_TAYLOR | 30 | the last term of that Taylor series, whose terms fall as 2^j / j! within a cluster (4e-24 at j = 30) |
| CLOSED_FORMS_ENDS_MB | 8 | the chunks of ends of χ^(2) at one frequency and of route C's closures, which are the tasks of the forked workers, take at most this many MB of vertex |
| CLOSED_FORMS_FORK_BLOCKS | 64 | the pole list takes its unit poles in this many fixed blocks (L2), so that any number of forked workers gives the serial numbers bitwise |
| CLOSED_FORMS_LIST_MAX | 1e7 | SG-I/L's quasiparticle search holds the whole pole list of an orbital up to this many poles, and of a longer one the poles within 2 Ha of the level and the sum of the others |
| CLOSED_FORMS_OCCUPIED_GAP | 0.1 | `chi_at` leaves a pair of occupied poles whose difference lies this close (Ha) to the frequency out of its two sums, where the pair's terms cancel |
| CLOSED_FORMS_ON_POLE | 1e-12 | a resolvent's frequency on a satellite or on a pole left out is moved by this (Ha) |
| CLOSED_FORMS_PAIR_DISTANCE | 1e-2 | a pair term closer than this (Ha) to a one-orbital root raises ConfluentPoles, unless its term at the root is at most CLOSED_FORMS_COMPRESS_TOL |
| CLOSED_FORMS_POLE_MERGE | 1e-10 | poles closer than this are merged on the real axis (degenerate levels and excitations) and in Δχ. Route C's subtracted poles this close share one re-screening, and a pole of W^(2) this close to one of the vertex raises ConfluentPoles |
| CLOSED_FORMS_RANK_TOL | 1e-13 | singular values of a residue kept in upfolding, the residue of M − 1 below which a pole is dark, the singular values of Δχ's residues kept by SG-Γ/W, and the couplings C_b of CB-B2's closure that enter its gap check (relative to the largest) |
| CLOSED_FORMS_REAL_TOL | 1e-8 | a pole (Ha) or residue (Ha²) with a smaller imaginary part counts as real, and so does a squared excitation energy (Ha²) of `signed_casida`, whose equation S K y = Ω² y must hold to this |
| CLOSED_FORMS_RESIDUE_MAX | 1.0 | the largest pp residue (Ha²) counts as this at most in the cut below and in the test of a pair term against it |
| CLOSED_FORMS_RESIDUE_TOL | 1e-12 | pp residues below this fraction of the largest are dropped before a root search |
| CLOSED_FORMS_ROOT_FAR | 3.0 | the search for SG-I/L's quasiparticle without a pole list rules out a pair of points where F or F' exceeds its bound for positive residues by more than this factor at both |
| CLOSED_FORMS_ROOT_LEAST | 1e-5 | a pair of points closer than this (Ha) that is still undecided stays open, and the root is then not certain |
| CLOSED_FORMS_ROOT_POINTS | 400 | the most evaluations of Σ^(2)_pp in that search |
| CLOSED_FORMS_ROOT_SMOOTH | 0.05 | the poles between two of its points count as having little weight where F'(a) + F'(b) and twice the slope of the chord differ by less than this, and the two points are then read as if no pole lay between them |
| CLOSED_FORMS_ROOT_STEP | 0.04 | the distance (Ha) of its first points |
| CLOSED_FORMS_ROW_BATCH | 16 | the response's bosons whose two-boson couplings CB-B2's diagonal elements add up in one matrix product |
| CLOSED_FORMS_ROW_CUT | 1e-18 | residues of CB-B2's diagonal elements below this fraction of the list's largest are left out |
| CLOSED_FORMS_SATELLITE_GAP | 1e-3 | satellites this close (Ha) to a resolvent's frequency stay unknowns of its linear system |
| CLOSED_FORMS_SCAN_CELL | 256 | intervals between poles that share one short sum in the root search with weights above one |
| CLOSED_FORMS_SCAN_DEGREE | 24 | degree of the Chebyshev interpolant that stands for the poles far from such a cell, and for those more than 2 Ha from the level of a long list. Also that of the polynomial in route C's window |
| CLOSED_FORMS_SCAN_RATIO | 5 | a root search splits an interval between poles that is wider than this many times the distance of a complex pole above it from the axis, at the pole's real part and that distance on either side of it |
| CLOSED_FORMS_START_ACCEPT | 1e-7 | iterations of a COHSEX, qsGW or PBEh start that bring no smaller error any more are accepted below this error (Ha) |
| CLOSED_FORMS_START_GRID | 4 | pyscf's level of the grid for the functional of a PBEh start |
| CLOSED_FORMS_START_MAX_ITER | 200 | the most iterations of such a start before RuntimeError |
| CLOSED_FORMS_START_STALL | 12 | the iterations without a smaller error after which it counts as having no better one |
| CLOSED_FORMS_START_TOL | 1e-10 | such a start's iterations end below this error, the largest element (Ha) of the new Fock matrix less the one that gave the orbitals and levels |
| CLOSED_FORMS_SPAN_TOL | 1e-8 | route A refuses a system whose vertex residues leave the span of Δχ's right factors by more than this fraction of the largest |
| CLOSED_FORMS_TRIPLE_GAP | 1e-9 | the one-orbital path of SG-I/L's cycle 2 refuses a TDHF energy Ω_S closer than this (Ha) to a sum Ω_V + Ω_T of two others |
| CLOSED_FORMS_TRIPLE_LOSS | 1e-12 | CB-B2's diagonal elements refuse three coupled poles so close that splitting them would leave more than this (Ha²) of rounding in the residues (ConfluentPoles) |
| CLOSED_FORMS_VECTORS_TOL | 1e-8 | the largest error of the occupied poles' vectors in H1 R = R E, Lᵀ H1 = E Lᵀ (Ha) and Lᵀ R = 1 before ValueError |
| CLOSED_FORMS_Z_MAX | 2.0 | the largest Z of the closed forms' one-orbital roots (cycle 1, SG-I/L, SG-Γ/W's pole list, CB-B2): the root nearest the level among those with Z from QP_WINDOW_Z_MIN = 0.5 to this is kept |

The tests' bars are constants of the test modules, as for milestones 1 to 2b, each with its measured value in the
module's docstring.

## What it leaves out

- The cycle-based schemes' cycle 2 and every scheme's cycle 3 as closed expressions (milestone 4 for the cycle-based
  cycle 2). Their diagram sets are milestone 3's, valued diagram by diagram. At cycle 1 the backend's two
  readings of W (`w_order`) agree, and both are accepted. SG-I/L's and SG-Γ/W's cycle 2 run at T = 0 only, from `'HF'`
  and the static starts of the section Other starts and not from `'H'`,
  so a start with an imaginary excitation energy (MgO/6-31G) has none. Excitations of negative norm with real energies
  are taken (C2 and BN). Their full residue matrices refuse confluent partial fractions. The
  one-orbital paths keep the pairs E_m − w_ν = D_k whole as pair terms, and refuse Ω_S = Ω_V + Ω_T only within
  CLOSED_FORMS_TRIPLE_GAP. At complex coupling both refuse a Casida spectrum with degenerate levels of one irrep, or
  with any without the point group.
- From COHSEX, qsGW and the hybrid functionals the kernel is that of a fixed U and V. How W(0), qsGW's self-energy and
  the functional's potential change with G is left out, for qsGW also how its self-energy depends on the energy. These
  starts run at the coupling 1 alone, without a counterpart in the backend, and leave a frozen core Hartree-Fock's.
- The point group of lever L4 is Abelian, so the partners of a degenerate irrep (an atom's three p-like ones, a linear
  molecule's pi pairs) are solved each on their own. CB-B2 and the full residue matrices take no irreps.
- `sigma_diagonal(p)` holds the pole list of one orbital whole, 32 bytes a pole: 35 GB for F2 in aug-cc-pVTZ and about
  280 GB for CO2, both with their eight irreps. The quasiparticle rows do not need it since 2026-12-23 (`sigma_near`).
  What a row then needs most of are H1's eigenvectors, about 45 GB for CH2O there, and `OccupiedCycle` holds those of
  the occupied poles alone.
- Cycle 2 on the occupied poles alone (`OccupiedCycle`, `OccupiedContour`) gives no electron affinity, no pole list and
  no root above μ, since it does not know the empty poles. Its search for SG-I/L's quasiparticle goes to 0.25 Ha from
  the level, where the pole list is searched to 1 Ha: the 1s level of H2O in STO-3G, whose root lies 0.33 Ha from it,
  gets none by default. A level without a quasiparticle gets NaN, not a satellite's root or the complex pair in its
  place.
- SG-Γ/W's route A lists the families (i) and (ii) only. It refuses a system whose span test fails, among the panel's
  labels Ne/6-31G and Ar/6-31G (the dark multiplet above) and HF/6-31G (one TDHF excitation at 1.45683 Ha whose Coulomb
  end vanishes), where poles of the vertex stay in Σ^(2) with residues re-screened by M_Δ there. Route A also needs
  milestone 2's χ^(2) as a pole list, which refuses a bubble pole within CLOSED_FORMS_CONFLUENT_GAP of a pole of the
  vertex, whatever the pair's weight. On the panel such pairs come by chance: HCl/6-31G is refused at 4.4e-7 Ha, and the
  closest pairs of H2O/6-31G and NaF/6-31G lie 3.7e-8 and 6.7e-8 Ha apart, so route A stays a check on small systems.
  Listing the surviving poles and carrying near-confluent pairs are not built, and route C reaches these systems. A
  defective boson matrix, a pole of W^(2) at zero and a pole of W^(2) at one of the vertex are refused too.
- Route C takes a real positive coupling only, and gives no pole list and no root rule.
  Its root search assumes no pole of Σ between SG-I/L's root and SG-Γ/W's, without a bracket. On a level split among
  satellites it takes more evaluations and may end at another root than that of largest Z, or at none, as the secant
  search before it did. On SG-I/L's exact list of HF's 2σ level, the searches from 1000 points within 5 mHa of the
  root of largest Z took 5 to 6 evaluations in the mean. In cc-pVDZ, where that Z is 0.069, 39 % of them ended at a
  satellite's root with Z = 0.025, and in 6-31+G\*, where it is 0.23, 4 % left the root's neighbourhood. A small Z of
  SG-I/L's root or of this one tells such a level. L has no pole list.
- Route C's default grid does not resolve a pole w of W^(2) close to the imaginary axis. Since 2026-12-23 a flag says so
  (`phase_step`, the section on SG-Γ/W's cycle 2), but the grid is not refined on its own. On random four-level models
  with excitations of negative norm the default grid left errors of Σ^(2)_pp of 1e-10 Ha at |Re w|/|w| = 0.87, 8e-9 and
  7e-7 Ha at about 0.6 and 3e-3 Ha at 0.23, against route A (2026-12-23). A grid of about 940 nodes leaves 1e-11 Ha at
  most there, and halving only the panels concerned leaves 1e-10 Ha with at most 48 nodes more. The stored nodes show
  which panels those are: with the re-screening M_Δ on a panel expanded in Legendre polynomials, the square of the last
  two coefficients over the largest was 7 to 165 times the error. On C2/6-31+G\*, CH2O and Ne these coefficients are
  1.2e-6 at most.
- SG-Γ/W can have no real root for a level at all, whatever the search. Its Σ is no positive sum, and beside a pole of
  negative weight w = e_p + (Σ^(2) − Σ^(0))_pp(w) can have a complex pair in place of a real root. Ne's 2s level is such
  a case (2026-12-22). In aug-cc-pVDZ a pole of weight −5.5e-4 lies at −1.8239 Ha, a scan from −1.850 to −1.780 Ha finds
  no zero, and the pair is −1.81241 ± 0.01760i Ha. In 6-31+G\* the pair is −1.81427 ± 0.02408i Ha. SG-I/L has one real
  root there, −1.80290 and −1.81801 Ha with Z = 0.80. `quasiparticle` gives NaN for such a level, after its 20
  evaluations, or another root on its way. A positive slope Σ_pp' at SG-I/L's root is the warning sign, since only poles
  of negative weight and complex pairs of poles make Σ_pp rise with w.
- SG-I/L can lose a level's quasiparticle the same way, since its Σ has residues of both signs too. `quasiparticle` then
  gives a satellite's root, and `out['quasiparticle']` is False. In 6-31G CH2O's second level has the pair 14.37 ± 0.31i
  eV, whose two zeros carry the weight 2 Re Z = 0.88 together, and gives 16.19 eV with Z = 0.025. CS's third has the
  pair 16.55 ± 0.82i eV of weight 0.63 and gives 17.96 eV with Z = 0.14 (2026-12-22).
- SG-I/L's quasiparticle can have Z above one: CH2O's fourth level in 6-31G lies at 16.87 eV with Z = 1.05. Until
  2026-12-23 `quasiparticle` took the largest Z up to one and gave a satellite at 22.43 eV with Z = 0.14 for it. That
  rule could also take a second good root far from the level: HF/3-21G's 2σ level at 42.28 eV has roots at 40.79 eV with
  Z = 0.857 and at 27.14 eV with Z = 0.867, and without the factor cut of 1e-4 the second has Z = 0.799.
- The Matsubara backend, `realaxis.qp_root` (cycle 1) and `SGGWCycle2.quasiparticles` (SG-Γ/W's pole list) took the
  largest Z up to one too until 2026-12-23. In cycle 1 the two rules differ on 1 of 149 levels of eleven small systems
  (CH2O/6-31G's at 23.77 eV has its root at 22.12 eV, and the largest Z up to one is a satellite at 27.64 eV), in SG-Γ/W
  on none of 28 levels of five in STO-3G.
- Kernel diagrams have no evaluator, so the kernels' sets are checked by their counts and by their place in the exact
  kernels, not against the backend's kernels (TEST_PLAN section 5.3). The toy ladder and the notes' own closed forms
  are not evaluated.
- The backend's checks of cycle 3 are not a test: their runs take hours on ADA (TEST_PLAN's heavy tier), and they stand
  in the project's notes. The cycle-based schemes' cycle 3 is out of the backend's reach, so its 1024 diagrams at v⁵
  are checked by their counts and by their place in the exact set alone. The cycle-based schemes' cycle 2 against the
  backend is not a test either, while TEST_PLAN sections 5.3 and 11 put it in the slow tier: it ran on H2 in ADA jobs
  1000269 and 1002669, 57 to 96 minutes a lane in the first, and on HeH⁺ in job 1005077, 36 to 68 minutes a lane.
- The sets from `'H'` have no check of their values against an independent reference: the orders and backend tests
  build `'HF'` starts only. TEST_PLAN section 6's reference for them, the Hubbard dimer on the Hartree line G_H, is not
  built.
- The evaluator runs every orbital over every line at finite β (a cost N^L for L lines), which keeps it to small
  systems.
- The split of the backend's cycle-2 difference on the panel into the transfer box, the boson grid and the
  temperature. It needs backend runs at larger boxes.
- The notes' form (`notes_residues`) needs excitation energies that are real, so a spin-orbital start past a triplet
  instability raises UnstableStart there, while the pair-space form runs. At the onset of such an instability
  (Ω_T = 0) the pair eigenproblem is defective, and Σ^(1) in spin orbitals keeps about 5e-10 of its eigenvectors'
  lost digits.
- Complex Coulomb factors, and factors whose integrals are not symmetric, are refused.
- Roots beyond the diagonal equation on the panel. The diagonal equation leaves out ΔΣ's off-diagonal elements, as
  the backend's quasiparticles do. At the panel's settings the full G^(1)'s pole lies 15.3 meV below the diagonal root
  for Ne/6-31G's HOMO and 14.3 meV below for H2O/6-31G's (2026-12-07), more than any of the backend's errors on the
  panel. The other labels were not checked.
