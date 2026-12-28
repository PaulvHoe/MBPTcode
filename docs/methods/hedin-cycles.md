# Hedin's equations, cycle by cycle: four vertex schemes

`src/SingleReference/HedinCycles` iterates Hedin's equations for a few cycles with vertex
corrections, in four schemes and from two starts.

**Notation.** A *line* is a one-particle Green's function G. Σ is a self-energy, and Σ_H[G], Σ_x[G]
and Σ_HF[G] = Σ_H[G] + Σ_x[G] are the Hartree, exchange and Hartree–Fock self-energies of the line G.
Σ_xc is the exchange-correlation part of a self-energy, everything but its Hartree term. v is the
bare Coulomb interaction, P a polarizability, W a screened interaction and Γ a vertex. L is the
two-particle correlation function and L_0 = −iGG its non-interacting part. A BSE is a Bethe–Salpeter
equation, and the RPA (random-phase approximation) and TDHF (time-dependent Hartree–Fock) responses
are the BSE's solutions with the Hartree kernel and with the Hartree and exchange kernels.

Every cycle n builds the self-energy Σ^(n) from the line G^(n−1) of the previous cycle, and every
Dyson equation uses the same start line G^(0):

    G^(n) = G^(0) + G^(0) [Σ^(n) − Σ^(0)] G^(n)

Here Σ^(0) is the self-energy of the start line. The schemes come from two choices. The vertex needs
the derivative of Σ^(n−1) with respect to G^(n−1), and it is read either **along the map** that the
cycles compute (through G^(0), which every Σ^(n−1) depends on explicitly) or **at fixed form** (the
previous cycle's formula, differentiated with respect to its own line). The self-energy is closed
either on Hedin's **Γ/W route** or on the **I/L route** of the talk and the group note, which closes
Σ with L and its kernel Ξ:

| scheme | name in the code | derivative | route | solved in each cycle |
|---|---|---|---|---|
| SG-I/L | `'sg_il'` | along the map | I/L | nothing beyond the start's BSE |
| SG-Γ/W | `'sg_gw'` | along the map | Γ/W | a Dyson equation for W and a two-point inversion |
| cycle-based Γ/W | `'cb_gw'` | at fixed form | Γ/W | a BSE for the vertex, and from cycle 3 on a BSE inside every kernel application |
| cycle-based I/L | `'cb_il'` | at fixed form | I/L | a BSE for L, and from cycle 3 on a BSE inside every kernel application |

SG stands for Schindlmayr and Godby (PRL 80, 1702 (1998)). Their construction, extended as described
under "Along the map" below, solves the BSE of the schemes along the map explicitly. There are two
starts:

| start | line G^(0) | Σ^(0) | the start's BSE gives | cycle 1, the same in every scheme |
|---|---|---|---|---|
| `'H'` | h, self-consistent Hartree | Σ_H[h] | L^(1) the RPA, Γ^(1) = 1 | G0W0 on h: GW with the RPA screening of h, evaluated once on h |
| `'HF'` | f, self-consistent Hartree–Fock | Σ_HF[f] | L^(1) the TDHF response, Γ^(1) the exchange ladder | GW with the TDHF vertex and TDHF screening on f |

Status: the cycle loop, its zero-dimensional (0-D) backend, which gives the diagram counts and the 0-D
values of every scheme, and the finite-basis backend on the Matsubara axis, which runs cycles 1 to 3 of
every scheme in spin orbitals, or for a closed shell in spatial orbitals (the Hubbard dimer, H2, He and
one-electron systems are tested). Its quasiparticle IPs at cycles 1 and 2 are benchmarked on the FCI vertex split's
frozen-core active spaces of up to 16 orbitals (milestone 4, the IP benchmark below). Cycle 3 (milestone 5) is
checked on the dimer and H2 and timed on He/cc-pVDZ for the SG schemes, and checked on the dimer's small grids for the
cycle-based schemes. Milestone 6 starts with BSE(2)@HF, whose kernel the cycle-based schemes' cycle-2 kernel from
`'HF'` holds through second order (checked at the level of the kernel, below), and with each cycle's density response
χ^(n)(iΩ_m), whose poles are its neutral excitations (stage A, below), the excitation energies, those poles
continued by a set-valued AAA fit (stage B, below), the spin-density responses, which give the triplets, with Tier 4
of the excitations on the Hubbard dimer against a full CI (stage C, below), and the D(0) proxy (stage D, below). Stage
D's benchmark, the neutral excitations of cycles 1 and 2 against FCI excited states in the FCI panel's active spaces
and cycle 3 on its smallest labels, has not run. Cycle 4 and beyond, refused before any work, and active spaces
beyond 16 orbitals are the next stages.

The cycles' closed forms, finite pole sums that are the backend's exact reference at every complex frequency, have
their own page: [Closed forms of the Hedin cycles](hedin-closed-forms.md).

## Running it

In zero dimensions (section "The zero-dimensional backend" below) the start line is G^(0) = 1, the
coupling is y = v (G^(0))², a closed fermion loop has the weight ℓ (the loop weight), and a cycle is
measured by κ^(n) = G^(0) (Σ^(n) − Σ^(0)), its self-energy relative to the start line. At ℓ = 1 the
coefficient of y^k of κ^(n) is the number of the cycle's self-energy diagrams at order v^k that the
start line does not already hold. The HF line f holds the first-order (Fock) diagram, so the counts
from `'HF'` begin with 0 at v^1:

```python
from src.SingleReference.HedinCycles import zero_d

zero_d.counts('sg_gw', 'H', cycles=3, order=5)
# [[1, 1, 1, 1, 1], [1, 4, 14, 49, 177], [1, 4, 26, 169, 1032]]
zero_d.counts('cb_il', 'HF', cycles=2, order=5, loop_weight=1)
# [[0, 2, 4, 8, 16], [0, 2, 14, 72, 408]]
```

The values of an exact 0-D model at a finite coupling, here the Rossi–Werner spin-1/2 fermions
(ℓ = −2) at the coupling y of their Hartree line:

```python
from decimal import Decimal, localcontext
with localcontext() as ctx:
    ctx.prec = 50
    kappas = zero_d.kappa_at('sg_il', 'H', Decimal('0.1339745962155613532362768'), cycles=6, loop_weight=-2)
# G^(n) = G^(0) / (1 - kappas[n - 1])
```

Any backend with the operations of `algebra.Backend` runs the same loop. On the Matsubara axis, for the
Hubbard dimer (hopping t, on-site interaction U) or a molecule's restricted mean field:

```python
from pyscf import gto, scf
from src.Base.numerics.numerics import Numerics
from src.SingleReference.HedinCycles import run_cycles
from src.SingleReference.HedinCycles.matsubara.backend import MatsubaraBackend
from src.SingleReference.HedinCycles.matsubara.systems import from_pyscf, hubbard_dimer

dimer = MatsubaraBackend(hubbard_dimer(t=1.0, U=0.5), 'HF')        # beta from the gap, default grids
h2 = from_pyscf(scf.RHF(gto.M(atom='H 0 0 0; H 0 0 0.74', basis='sto-3g')).run())
backend = MatsubaraBackend(h2, 'H', Numerics(hedin={'beta': 20.0, 'm_vertex': 8}), w_order='4,1')
history = run_cycles(backend, 'cb_gw', 'H', cycles=2)
history.sigmas[n].at_grid()                # Σ^(n)(iν) on the fermionic grid, n = 0 .. 2
history.lines[n].at(range(4))              # G^(n)(iν_k), k = 0 .. 3
history.numerical_flags                    # the named flags of the run
history.diagnostics[n]                     # the per-cycle diagnostics of cycle n (a dict)
```

## What is computed

### The two routes

Γ/W route, with W met at the vertex's density end first (section "The W ordering" below):

    Σ^(n) = Σ_H[G^(n−1)] + i G^(n−1) W^(n) Γ^(n),    Σ_xc(1,2) = i G(1,3) W(4,1⁺) Γ(3,2;4)
    P^(n) = −i G^(n−1) G^(n−1) Γ^(n),    W^(n) = v + v P^(n) W^(n)
    Γ^(n) = 1 + (δΣ_xc^(n−1) / δG^(n−1)) G^(n−1) G^(n−1) Γ^(n)

I/L route, with Ξ^(n) its kernel and L_0^(n) = −i G^(n−1) G^(n−1):

    Σ^(n) = Σ_HF[G^(n−1)] + i v G^(n−1) Ξ^(n) L^(n)
    L^(n) = L_0^(n) + L_0^(n) Ξ^(n) L^(n)
    Ξ^(n) = i δΣ^(n−1) / δG^(n−1)

### At fixed form

The cycle-based schemes treat the formula of cycle k as a functional of a generic line G, Hedin's
level functional S_k[G], the exchange-correlation part of the formula. On the Γ/W route

    S_k[G] = i G W_k Γ_k,   Γ_k = 1 + (δS_(k−1)/δG) G G Γ_k,   P_k = −i G G Γ_k,   W_k = v + v P_k W_k

and on the I/L route S_k[G] = Σ_x[G] + i v G Ξ_k L_k, with Ξ_k = i δ(Σ_H + S_(k−1))/δG and
L_k = L_0 + L_0 Ξ_k L_k, L_0 = −iGG at the line G. The start sets S_0 = 0 for `'H'` and S_0[G] = Σ_x[G]
for `'HF'`. Cycle n is Σ^(n) = Σ_H[G^(n−1)] + S_n[G^(n−1)], and its kernel δS_(n−1)/δG is taken at
G = G^(n−1). The level functional builds everything from its own argument, so on the Γ/W route that
kernel holds W[G^(n−1)], never the screened interaction of the start line, and on the I/L route its
L_(n−1) is likewise built at G^(n−1).

### Along the map

Every Σ^(n−1) is an explicit functional of G^(0). Its derivative along the map is the derivative with
respect to G^(0), composed with J^(n−1) = δG^(0)/δG^(n−1). Two identities then give the BSE's solution
explicitly. On the I/L route J^(n−1) L^(n) = L^(1), and on the Γ/W route

    J^(n−1) G^(n−1) Γ^(n) G^(n−1) = G^(0) Γ^(1) G^(0) [1 + Λ_H^(n−1)]^(−1)

with Λ_H^(n−1) defined below. The code differentiates along the map with
`along_map(X, legs) = (δX/δG^(0))·legs`: the derivative of X with respect to the start line,
contracted with the pair of lines at one end of `legs` (its other end, where v attaches, stays open).
The legs are L^(1) for SG-I/L and the start's vertex with a start line on each side,
G^(0) Γ^(1) G^(0), for SG-Γ/W:

    SG-I/L:   Σ^(n) = Σ_HF[G^(n−1)] + i v G^(n−1) Ξ̃^(n) L^(1),    Ξ̃^(n) L^(1) = i (δΣ^(n−1)/δG^(0)) L^(1)
    SG-Γ/W:   Γ^(n) = 1 + Λ^(n−1) [1 + Λ_H^(n−1)]^(−1)
              Λ^(n−1)   = (δΣ_xc^(n−1)/δG^(0)) G^(0) Γ^(1) G^(0),       Σ_xc^(n−1) = Σ^(n−1) − Σ_H[G^(n−2)]
              Λ_H^(n−1) = (δ(Σ_H[G^(n−2)] − Σ_H[G^(0)])/δG^(0)) G^(0) Γ^(1) G^(0)

Schindlmayr and Godby's own result is the Γ/W identity with the Hartree term frozen at that of G^(0),
which is Λ_H = 0 and gives their Eq. (7), Γ^(n) = 1 + (δΣ_xc^(n−1)/δG^(0)) G^(0) G^(0) Γ^(1). The group
note extends it to the Hartree update (the factor [1 + Λ_H]^(−1)) and to the I/L route.

The Hartree term inside Σ^(n−1) was built from G^(n−2), not from G^(n−1). Λ_H carries this one-cycle
lag, which is part of SG-Γ/W. Taken with respect to the Hartree term of G^(n−1) itself instead
(`run_cycles(..., lag=False)`), the cycle is SG-I/L exactly. At cycle 2 the lag term vanishes, both SG
schemes share Γ^(2), and they differ only in the screened interaction: SG-I/L closes with W^(1), the
screened interaction of cycle 1, and SG-Γ/W with W^(2), so that their difference is
i G^(1) (W^(1) − W^(2)) Γ^(2).

### The cycle loop and its backends

`schemes.run_cycles` is written against the operations listed in `algebra.py` (the Hartree and
exchange self-energies, the Dyson equation, the polarizability, the screening, the two closures, the
two BSEs, the SG vertex, `along_map` and `kernel(S, G) = δS[G]/δG`) and against sums and differences
of the objects they return. Each operation carries its own factors of i and signs, so the loop holds
none, and every derivative is taken with respect to a line. `algebra.py` gives each operation's
index form and two requirements a backend must meet: `along_map` differentiates through everything,
earlier outputs of `along_map` included, and `kernel` at a perturbed line returns the kernel there.

### The zero-dimensional backend

In zero dimensions every space-time label collapses to one point (Molinari, PRB 71, 113102 (2005)),
the factors i and −1 are absorbed so that every Feynman diagram has weight +1, and a closed fermion
loop has the weight ℓ. With G^(0) = 1 and v = y, every object of a cycle is (G^(0))^a q(y): a power a
of the start line times a series q in y. Hedin's equations do not change under G^(0) → cG^(0),
v → v/c² for any number c, and so the derivative along the map is (a + 2y d/dy) q. For a self-energy
(a = −1) this is θ = 2y d/dy − 1, which multiplies y^k by 2k − 1, the number of lines of a diagram of
order k. The derivative at fixed form evaluates the level functional at G + ε, with ε a second
variable, and reads off the part linear in ε. Adding two objects that carry different powers of
G^(0) is refused, a dimensional check on the loop.

At ℓ = 1 the coefficient of y^k of κ^(n) counts diagrams (section "Running it"), and at a general
integer ℓ it is a polynomial in ℓ whose coefficient of ℓ^j counts the diagrams with j closed loops.
At a finite coupling y_0 the backend expands in Taylor jets about y_0 instead, and each derivative
along the map costs one order of the jet. In two exactly solvable 0-D models, the complex boson
(ℓ = 1) and the Rossi–Werner spin-1/2 fermions (ℓ = −2), this gives κ^(n) and G^(n) = G^(0)/(1 − κ^(n))
for comparison with the exact G.

What the counts show (checked in the test below):
- cycle n is exact through v^n from `'H'` and through v^(n+1) from `'HF'`, relative to the start line,
- beyond that order, coefficient by coefficient, SG-I/L ≤ SG-Γ/W ≤ cycle-based ≤ exact, which the test
  checks at ℓ = 1 for cycles 1 to 5 through v^8 (the group note has it through cycle 10 and v^10, with
  no proof for all orders),
- the two cycle-based schemes have the same 0-D map, so the same counts and 0-D values.

| from `'H'`, ℓ = 1 | v^1 | v^2 | v^3 | v^4 | v^5 |
|---|---|---|---|---|---|
| exact | 1 | 4 | 26 | 238 | 2732 |
| cycle 1, every scheme | 1 | 1 | 1 | 1 | 1 |
| SG-I/L, cycle 2 | 1 | 4 | 11 | 27 | 61 |
| SG-Γ/W, cycle 2 | 1 | 4 | 14 | 49 | 177 |
| cycle-based, cycle 2 | 1 | 4 | 17 | 86 | 469 |

A count above the exact one always means double counting. Two such mistakes are known, and the test
builds both from the same operations. Schindlmayr and Godby's Eq. (7) used literally after the Hartree
update (the SG-Γ/W vertex without its factor [1 + Λ_H]^(−1)) gives 241 diagrams at v^4 in cycle 4 from
`'H'`, where 238 exist. The vertex taken along L^(1) instead of the start's vertex legs,
Γ^(n) = 1 + (δΣ_xc^(n−1)/δG^(0)) L^(1), with W also built from P, gives 27 at v^3 from cycle 3 on, where
26 exist. In 0-D the cycle-2 difference of the SG schemes reads G^(1) (W^(1) − W^(2)) Γ^(2), its i
absorbed with the other factors.

### The Matsubara backend

`matsubara/` holds systems in spin orbitals or, for a closed shell, in spatial orbitals (`systems.py`:
the Hubbard dimer from its integrals, a restricted pyscf mean field, any one-electron Hamiltonian h with
Coulomb factors B), the start lines
(`starts.py`: aufbau SCF with DIIS, Hartree or Hartree–Fock, from the density of the mean field the system
was built from, `System.reference`, else from the aufbau density of h, which on N2/STO-3G ends on a
symmetry-broken solution 0.37 Ha from the RHF's HOMO. The SCF stops when the commutator max |FD − DF| of the
density D with its Fock matrix F and the density change of the next step are both below `HEDIN_SCF_TOL` = 1e-12.
DIIS takes its coefficients by least squares on the differences of its error vectors (`HEDIN_SCF_DIIS_RCOND` =
1e-10), so the dimer's collinear errors, whose bordered DIIS system is singular, give the minimum-norm
coefficients, and a DIIS step that moves the density by less than `HEDIN_SCF_STALL` = 1e-6 times the commutator
(gives it back) restarts DIIS from a plain step. Until 2026-12-04 the commutator needed only to be below 1e-6,
and on some ADA nodes a singular DIIS solve ended the dimer's start at 2e-8. The HF start's levels are checked
against those of a closed-shell RHF reference, and a difference above `HEDIN_START_REFERENCE_TOL` = 1e-4 Ha raises
`'hedin_start_off_reference'`, which reaches every run on that backend), the grids (`grids.py`) and the operations
and their tangents (`backend.py`, `tangents.py`). Everything lives in the start line's orbitals, at the
inverse temperature β, with the chemical potential μ in the middle of the start's gap. ν_n = (2n + 1)π/β
is a fermionic and Ω_m = 2mπ/β a bosonic Matsubara frequency. The Coulomb interaction is factorized,
v = Σ_P B^P B^P over N_aux factors (an exact eigendecomposition of the (ij|kl) matrix), so a polarizability
or a screened interaction is an N_aux × N_aux matrix at each Ω_m in the whitened factors (the basis of the B^P, in
which v is the identity), and W = Σ_PQ B^P M_PQ B^Q with M = (1 − P)^(−1), the screening. `Numerics.hedin.factor_cut`
cuts the factors of every response (see the options).

**Speed.** Every sum of the backend and the tangent engine is a matrix product with a long inner dimension.
A sum over the factors of L^Q T R^Q is one four-index map (`backend.sandwich`, `apply_sandwich`), a pair sum's
part beyond the model line one N² × N² map per transfer, kept with the line, and the term of the perturbed line
in a self-energy's tangent sums its two ends over w and the factors into one N² × N² map per ν before it meets
the static part of the direction (`tangents._pair_operator`), which needs about N/(2 N_aux) of the products of
the earlier form. The transfers of the vertex box are independent and run over workers (`n_workers`, each
on a contiguous range, BLAS at one thread under them): forked processes where the platform forks
(`Base.utils.parallel.processes`), which share what the backend built before the fork and write their rows of one
result in shared memory, else threads, which stop gaining at about two (Ne/6-31G: 181, 112, 89, 114 s on 1, 2, 4, 8
threads, ADA job 1261145). The numbers are the same bitwise at every count where a serial run also holds BLAS at one
thread (a serial run keeps the BLAS threads it is given, whose products may split differently and move the last
bit). A forked worker's named flags reach the run's record, a transfer that fails raises a RuntimeError that carries
the worker's traceback and names the transfers of its range, and the workers of a parent that fails are killed and
reaped (on Linux also when the parent itself is killed). Where time reversal holds (a real Hamiltonian, and a direction
from it, checked to `HEDIN_TRANSFER_SYMMETRY_TOL` = 1e-12 of the largest element), the transfers −m follow from +m,
X(ν_n; Ω_−m) = conj X(ν_{−n−1}; Ω_m), and only m ≥ 0 is computed: every SG derivative along the map, and the
cycle-based kernels' directions where they keep the symmetry. On a line whose model has the identity for
eigenvectors (the start line, in the start's orbitals) the transforms to its eigenbasis are skipped. Within a
transfer the tangents are built one block of boson frequencies at a time (`tangents.transfer_block_size`, the most
frequencies whose array fits `numerics.layout.tile_gb`), each block summed into the result before the next. These
three changes (2026-11-30) leave the numbers as they were to 6e-15 relative, and SG-Γ/W's cycles 1 and 2 on
Ne/6-31G at the IP benchmark's grids (β = 30 over the gap, a box of twice the span of the levels, the cut 1e-4) take
39 s where they took 85 s on one thread, with a peak of 0.54 to 0.69 GB in blocks of 6 to 24 boson frequencies
where one block of all 225 took 1.87 GB.
Measured on one thread (SG-Γ/W, cycles 1 and 2 from `'HF'` at the default grids): He/cc-pVDZ (5 orbitals,
15 factors) 78 s before the rewrite and 13 s after, Ne/6-31G (8 orbitals, 33 factors) about 150 s after,
4.5 s per transfer. A kernel at fixed form (the cycle-based schemes) spent 90 % of its time in triangles on
G^(1), whose part beyond the model line runs over the whole fermion grid, so the cycle-based schemes cost in
proportion to n_fermion (four times as much at the default 80 Ha as at 20 Ha), and the SG schemes, whose
triangles sit on the start's model line, do not. A triangle's sum over ν now runs first, into one N² × N² map per
boson frequency over the line's pair and the direction's, which meets the vertex once (R N⁴ (n + N_aux) products
per frequency in place of R N_aux n N³, with R the sources and n the fermion frequencies): one kernel application
on H2/6-31G (β = 20/Ha, 64 fermion and boson frequencies, a box of 8) takes 1.3 s where it took 3.5 s.

Five exact reorderings (cost lever 1, 2026-12-11, in the engine since 2026-12-14, `tangents.REORDERINGS`) cut the work
where their premise holds. On the start line, which is diagonal, g_b(ν) = 1/(iν − x_b) with x_b its levels relative to
μ, the self-energy tangent's sums with a perturbed coupling or vertex contract the Coulomb factors once per boson
frequency before the line meets them (`'box_sums'`: 2 N_aux² N³ + 2 n_box N_aux N³ per transfer and boson frequency in
place of 2 n_box N_aux² N³), and the static direction's map splits the product of its two lines into partial
fractions, g_b(y + Ω) g_c(y) = [g_c(y) − g_b(y + Ω)]/(iΩ + x_c − x_b), so that its sums over the boson frequencies run
once per call and not once per transfer (`'fractions'`, `Tangents._static_fractions`). The pairs whose denominator
falls below `HEDIN_PARTIAL_FRACTION_GAP` = 0.5 times the boson spacing 2π/β, the diagonal and levels closer than π/β
at Ω = 0, keep the direct product, and a fraction's rounding is about (|x| + |ν|)/|iΩ + x_c − x_b| times the direct
product's (at most 1.8e-14 relative in a synthetic test at β = 55 / Ha). A static vertex's tangent solves X = A⁻¹K
first where the triangles bring more right-hand sides (R N_aux > N², R the tangent's directions), and then forms Θ Xᵀ,
with K χ as K's columns scaled by the pair weights where χ is diagonal (`'solve'`). A static kernel applied to the
pair propagator of the vertex it solves is read as that vertex's tangent, since K (Θ + χ dΓ) = dΓ where (1 − Kχ) dΓ =
K Θ (`'fixed_point'`, which drops SG-I/L's second triangle and the kernel's application), and a triangle asked for
twice in a row on one engine and thread is computed once (`'shared_triangle'`, SG-Γ/W's polarizability and vertex
tangents from `'HF'`). Each keeps the code before it where its premise fails (a line with a self-energy part or a
basis that is not the start's, a dynamic kernel, R N_aux ≤ N², another vertex). On He/cc-pVDZ and on Ne, HF, H2O and
NH3 in 6-31G at n_fermion 100, n_vertex 6, m_boson 24 and m_vertex 6, a prototype whose Σ the engine reproduces
bitwise agreed with the code before them to 3.5e-16 to 1.3e-15 relative in Σ^(2) and ran cycles 1 and 2 faster on one
thread, by 1.9 to 2.2 (SG-Γ/W) and 2.7 to 3.3 (SG-I/L). At Ne/6-31G's point of the IP benchmark (148, 14, 56 and 14),
whose box is larger (the gain grows with n_box), the engine runs them 3.0 (SG-Γ/W) and 4.2 (SG-I/L) times faster, with
Σ^(2) within 7e-16 of the code before them. Its peak footprint is 13 to 14 % higher there, while the arrays alive at
the peak grow by 4 MB (tracemalloc), within the memory model's term for the partial fractions. The IPs carry the
continuation's amplification of that rounding (see Precision under the IP benchmark): Ne/6-31G's LUMO moved by up to
0.2 eV between the two codes, as it does on the old code alone when only its summation blocks change.

Since 2026-12-17 the partial fractions' sums over the boson frequencies run in blocks of their own, the most
frequencies whose arrays fit the tile at `tangents.fraction_block_bytes` = 16 (2 N⁴ + N³) bytes per frequency (the
product of the coupling and the vertex at one frequency, the bare part's product added to it, and one level's copy).
Before, they took a transfer's blocks, sized by its products, which hold one frequency at the IP panel's tier B grids,
so that every frequency streamed the whole of the two summed maps through memory. On synthetic inputs of tier B's
sizes the build fell from 10.4 s to 1.4 s at Ar's grid and from 25.5 s to 3.5 s at HCl's (the workstation, one
thread), and on ADA from 239 s to 16.6 s at NH3's (64 frequencies to a block). That is about 3 % of a run at Ar and 4
to 9 % at NH3 and CH4 on one worker, and more with workers, since the build runs in the parent before the transfers
fork (about 16 % at Ar with 16 workers). The summed maps agree with the one-frequency build to 2e-15 relative, so
results change at rounding, and the IPs carry the continuation's amplification of it as above. The block adds at most
the tile to the memory model's partial fractions (0.10 GB more peak footprint at Ar's grid).

**The closed boson sums (cost lever 2, 2026-12-17, `Numerics.hedin.closed_boson_sums`, off by default).** A run of up
to two cycles may sum three of its sums over the boson transfers over every integer m, in place of the boson grid
|m| ≤ m_boson and a tail model beyond it (`matsubara/dlr.py`): the final self-energy sums' static part beyond the
grid (the DLR tail, `MatsubaraBackend._three_point_sigma`), the same tail in the self-energy tangent's first term S1
(the perturbed line G Y G in place of G, Y the direction), and step B, the tangent's terms S2 (the perturbed coupling)
and S3 (the vertex's tangent) on the start line. Each summand is fitted at a few transfers, the nodes, by a discrete
Lehmann representation (DLR): poles K(m, x) = tanh(βx/2)/(x − iΩ_m) at real frequencies x in a window |x| ≤ w_max,
w_max = `HEDIN_DLR_WINDOW` (2) times the span of the start's levels (from `'H'` the Hartree levels'), and the sum
over every m of each pole against a line's level ξ is known in closed form, β[f(x)f(−ξ) + f(ξ)f(−x)]/(x + iν − ξ)
with f the Fermi function and ν the line's fermionic frequency. The pivoted QR that picks the frequencies keeps those
above `HEDIN_DLR_EPS` = 1e-12 of the largest (18 to 20 at the measured windows, Λ = β w_max from 89 to 438), and the
node weights U = Bn^−T c (Bn the kept columns at the nodes, condition number 1e12 to 4e13, c their closed sums) are
only ever solved, never inverted. The three sums go together or not at all: at the transfer 0 the tangent is then the
derivative of the final sums to rounding (8.8e-11 against finite differences at η = 1e-5, as without them), while a
mix misses by 5e-5 to 1e-4 (the prototype's runs). The backend takes none (it sums as the switch off, bitwise) for
`w_order` `'1,4'` (S2 is written for W(4,1)), for a run of three cycles (the tangents on cycle 2's Dyson lines are not
covered, so cycles 1 and 2 of such a run sum without them too), and for a boson grid too small for step B. A start past
an instability keeps them (below).
A tangent off the start line in a run that takes them raises `'hedin_closed_sums_mixed'` (none of the schemes'
runs of up to two cycles does). `closed_sums_info` counts the paths taken (in the parent, so workers do not lose
them), and `cycle_diagnostics` reports `closed_sums`, `stepb_fit` and `dlr_tail_residual` at n = 0 where the switch
is on (off, a run reports today's keys).

*Step B's grid.* Step B's summands are pole sums in w and w + O at cycle 2 (O the transfer of the vertex box), and
its nodes must lie where the summand exists on the grid (S3: |w| ≤ m_boson − |O|, S2: w + O on the grid). It is exact
only where the grid reaches beyond the shifted family's centre w = −O by about Λ/π transfers, m_boson ≥ 2 m_vertex +
Λ/π (57 for He/cc-pVDZ at β = 30/gap, 133 for Ar/6-31+G*, so the ratio m_boson = 4 m_vertex with a box of twice the
span meets it within a count or two). The backend checks this before any tangent (`dlr.stepb_fit`): every candidate
frequency of the window, in both families of every transfer, summed against the start's levels through the node
weights and in closed form at `HEDIN_STEPB_CHECK_POINTS` = 8 fermionic indices of the vertex box, must agree to
`HEDIN_STEPB_FIT_TOL` = 1e-7 of its column's largest sum, else the run takes no closed sums and raises
`'hedin_closed_sums_grid'` with the smallest m_boson that passes. On He/cc-pVDZ (Λ = 89, m_vertex 14) the check bounds
step B's own error from 2 to 20 times above it (S2 and S3 against the grid at m_boson 224: 0.14, 5.2e-6, 6.8e-9,
2.0e-10 and 1.0e-11 at m_boson 28, 40, 52, 64 and 112, the check 1.7, 9.1e-5, 7.5e-8, 2.7e-9 and 2.4e-11), and it
passes from m_boson 51. At tier B's own grids (6-31+G*, Λ = 209 to 438) it reads 6.7e-9 to 1.6e-8. It costs 2 to 3 s
there, beside about 1 s for step B's bases, which the tangents need anyway.

*A start past an instability (2026-12-22).* Its response has poles λ off the real axis: a pair ±iγ where an excitation
energy of the start's I/L BSE (from `'HF'` the TDHF singlets) or of its Γ/W BSE (the exchange ladder, which for a closed
shell has the triplets' energies) has turned imaginary, or four at ±a ± iγ. Real frequencies hold such a pole the worse
the further out it lies. Counted in boson spacings, m* = βγ/2π, step B misses its sums by 6e-10 of their largest value
at m* = 0.1, 2e-8 at 0.5, 8e-7 at 1.1 and 7e-4 at 2.5, and by all of them from about 4.5 on (tier B's grids). Step B
therefore takes the start's own such poles as columns of its bases (`MatsubaraBackend.start_off_axis_poles`): the
eigenvalues of D + W K further than `HEDIN_OFF_AXIS_POLE` = 0.1 boson spacings from the axis, on the orbital pairs that
carry weight, with D the pairs' energies x_a − x_b, W their weights f_b − f_a and K the BSE's static kernel. A column is
(β/2) d/(λ − iΩ_m), d the pole's distance from the boson frequency nearest to it, taken in w and in w + O, and at O = 0,
where the two families meet, as a simple and a double pole in w. Its sum over every integer is known in closed form too
(`dlr.off_axis_closed`, the continuation of the one above), and the grid check covers it. SG-Γ/W needs the ladder's
poles although its self-energy tangent does not have them: S2 and S3 each hold them, and they cancel only in the sum of
the two, which are summed apart. A stable start has no such column, and its results are bitwise those of the code
before. On a two-level model whose singlet lies at m* = 5.0, SG-I/L's Σ^(2) is within 6.8e-10 of today's Richardson
limit, where real poles alone miss by 4.5e-2, and on the Hubbard dimer at U = 3t with two unlike sites, whose ladder
lies at m* = 4.4, SG-Γ/W's is within 8.3e-7, the limit's own accuracy (4.7e-4 with real poles alone). F2, BN and C2 in
6-31+G* at β = 30/gap have the ladder's poles at m* = 1.3, 2.1 and 2.4 and real singlets. In STO-3G the columns move
SG-Γ/W's Σ^(2) of F2, BN and C2 (at 1.36 Å) by 1.7e-9 to 1.5e-8, so at that temperature they are a safeguard. The final
sums' tail stays without them and keeps its own check: where a pole lies almost on a boson frequency inside the vertex
box, W^(2) is no pole sum beyond it (the two-level model at m* = 5.035 in SG-Γ/W: a held-out residual of 3.4e-3, flagged
`'hedin_dlr_tail_fit'`, and Σ^(2) 6.6e-4 off, against 1.1e-6 and 1.5e-6 at m* = 4.78). Until 2026-12-22 the backend took
no closed sums on a start with an eigenvalue of 1 − Kχ(0) below 0 (flag `'hedin_closed_sums_unstable'`, gone since),
which also left out starts whose poles are real because two modes have crossed 0, as BN's and C2's singlets have.

*The tail and its check.* The final sums' summand is fitted at nodes among the transfers beyond the vertex box,
m_vertex < |m| ≤ m_boson, averaged with the fit at the mirrored nodes, so that time reversal holds to rounding (1.3e-14
against the full box in SG-Γ/W). Its held-out residual (`dlr.TailResidual`: the fit's error at the other transfers
beyond the box, seen through `HEDIN_DLR_TAIL_PROBES` = 4 fixed rank-one probes, relative to the summand's largest
value there) is rounding where the summand is a pole sum in the window (1.1e-13 in SG-I/L) and above
`HEDIN_DLR_TAIL_FIT_TOL` = 1e-5 raises `'hedin_dlr_tail_fit'`. In SG-Γ/W the summand with W^(2) is no pole sum where
the fermion grid ends near or below the boson grid's end: its residual reads 1.1e-6 on He/cc-pVDZ with the fermion
grid's highest frequency ν_max = 80 Ha against the boson grid's ω_M = 2π m_boson/β = 27 Ha, 2.6e-3 at ν_max = 19 Ha,
and 2.7e-5 (flagged) at ω_M = 54 Ha, so keep ν_max well above ω_M (tier B's 80 Ha against about 20 Ha is fine).

*Accuracy.* The closed sums move results by the part of the boson sum that the grid cuts off. On He/cc-pVDZ at
m_boson 56 (Λ = 89, m_vertex 14) Σ^(1) is within 4.8e-13 of the closed forms of cycle 1 (2.0e-14 from `'H'`), where
the grid with today's tails misses by 1.1e-2 of its largest value at its worst point (9.6e-4 at the lowest ten), and
SG-I/L's Σ^(2) is within 8.7e-11 of today's limit (a Richardson step from m_boson 448 and 896) at the lowest ten
points, 6.7e-8 over all (the step's own error) and 2.0e-12 in its static part. SG-Γ/W's Σ^(2) stays 4.2e-7 from that
limit at the lowest points and 2.8e-5 at the fermion grid's end, the residual's W^(2). On Ne/6-31G (Λ = 90, m_vertex
14) SG-I/L's Σ^(2) moves by 4.1e-9 between m_boson 48 and the limit and by 3e-11 at 56, so the accuracy follows step
B's condition and not a fixed m_boson. At tier B's grids the prototype moved Σ^(1) and Σ^(2) by 6e-3 to 1.8e-2
relative just beyond ω_M and the cycle-1 HOMO IPs by 0.16 to 0.33 meV against today's sums, the part of the boson sum
that tier B's records leave out.

*Cost and memory.* At tier B's own grids the prototype, whose Σ the port reproduces (5e-14 in SG-I/L, 2e-10 in SG-Γ/W
where S2 now takes its own rows), ran cycles 1 and 2 3.4 to 6.0 times faster than the reorderings alone on one worker,
and 15 to 24 times faster than the code before both (ADA, 2026-12-16). In SG-Γ/W both of step B's sums meet the vertex
tangent, S2 through W's tangent (whose polarizability meets it at S2's nodes) and S3 directly, at node sets of their
own. They share it (`tangents.SHARED_STEPB_NODES`, 2026-12-18): the nodes run in blocks of the union of the two sets, S2
first, and S3 reads the rows the vertex tangent holds from S2's coupling (`PerTransfer.kept`) and computes it at its
other nodes alone. Each node then meets the vertex tangent and its triangle once, 751 positions over the transfers in
place of 1220 on He/cc-pVDZ at m_boson 56, and 2530 (the union of S2's 2051 and S3's 2045 nodes) on Ar/6-31+G* at its
own grid, where the port's SG-Γ/W spent 223.5 s in the vertex tangent's pair-space solves and 78.2 s in its triangles
(ADA job 1002757, before the change), and Σ^(2) moves at rounding (1.6e-16 on He). W's tangent stays at S2's nodes, and
the triangles drop with the vertex tangent (751 in place of 1220 on He). Step B meets its nodes in the engine's tile
blocks and writes the vertex box's result in place, so a transfer adds only its node weights, 3 r N n_box complex
numbers for r ≤ 2 rank + 1 node columns, and S1's tail weights, (p + rank) n_box N² (n_box = 2 n_vertex, p the tail's
nodes, rank its frequencies), and the run holds p N⁴ and (p + rank) 2 n_fermion N² more
(`MatsubaraBackend._closed_bytes`, in `check_memory`'s model). A cycle-2 run of SG-Γ/W on He/cc-pVDZ held 38.7 MB with
them against 72.5 MB without (tracemalloc), as step B skips the boson grid's chain, and 46.0 MB with each of step B's
sums computing its own nodes.

*Reproducibility.* The bases are built once in the parent, so forked workers read them bitwise and runs over 1 and 2
workers agree bitwise. A pivoted QR may break near ties another way under another BLAS or thread count, which moves
the nodes and the results by the fits' accuracy (about 1e-9 in S2 and S3, below the grid check's bar): results with
the closed sums are reproducible across BLAS libraries to that accuracy, not bitwise. Step B's basis keeps a constant
column beside the poles (`StepBBasis.column_sums`), which sums to the symmetric window's limit −(β/2) tanh(βξ/2)
and fits the summands' rounding alone, since S2's and S3's summands vanish at large |w|.

**The point group's blocks (cost lever 4, 2026-12-18, `tangents.PAIR_BLOCKS`).** A system may carry its orbitals'
irreps (`System.irreps`). `from_pyscf` gives them where pyscf ran with symmetry: pyscf's irrep ids in an Abelian group
whose ids multiply by XOR (D2h and its subgroups), an atom's (SO3) and a linear molecule's (Dooh, Coov) ids taken
modulo 10, which gives their D2h or C2v irreps. In spin orbitals the orbitals with spin down carry `SPIN_IRREP_BIT` =
8 on top of their irrep. A pair (a, b) of orbitals then carries the pair irrep g_a ⊕ g_b, with g_a the irrep of
orbital a and ⊕ the bitwise XOR. The static kernel K couples only pairs of one pair irrep: its Hartree part through
products of factors B^P_ab B^P_cd, and its exchange part through (ac|bd), which vanishes unless g_a ⊕ g_c = g_b ⊕ g_d.
In spin orbitals K also keeps an opposite-spin pair's order, since its Hartree part couples only pairs of one spin and
its exchange part keeps the spins of a and c and of b and d: the pairs (a↑, b↓) and (a↓, b↑) of one pair irrep form
two blocks (`Context.pair_blocks` labels the latter with 2 `SPIN_IRREP_BIT` on top of the pair irrep).
Three steps make these blocks exact, so that every element of K between two pair irreps is a sum of products that
each hold an exact zero.
- `from_pyscf` builds the factors one pair irrep at a time (`systems.pure_coulomb_factors`: an eigendecomposition of
  the integrals' (ij),(kl) block on each pair irrep, with `coulomb_factors`' cut, `HEDIN_FACTOR_TOL` against the
  largest eigenvalue of all). The part of the integrals between pair irreps that this drops is pyscf's rounding: 0 on
  Ne/6-31G, 1.7e-14 of the largest integral on N2/6-31G and 7.3e-12 on N2/6-31+G*, where `coulomb_factors` itself
  misses pyscf's integrals by 7.6e-11.
- The start line diagonalizes its converged Fock matrix one irrep at a time and sorts the levels
  (`starts.eigh_by_irrep`). One eigh would mix the irreps inside a degenerate set (Ar's 3p) and, through the SCF's
  residual, those of two levels of different irreps that lie close (5e-6 Ha apart on CH4/6-31G at the IP panel's
  geometry, which pyscf labels in Cs). The levels agree with one eigh's to 2e-15 Ha, and each degenerate set spans the
  same space.
- The factor cut (`leading_factors`) diagonalizes the factors' Gram matrix one pair irrep at a time, with the same cut
  against the largest eigenvalue of all, so that it keeps as many factors as without irreps.

Where the integrals or the one-body part couple orbitals of different irreps above `HEDIN_IRREP_TOL` = 1e-7 of their
largest elements, or pyscf cannot label an orbital, `from_pyscf` builds the system without irreps and raises
`'hedin_irreps_broken'`. The start line does the same where its Fock matrix couples irreps above that bar (its SCF
then ended on a density that breaks the point group): it takes one eigh and runs without irreps. The bar lies above
pyscf's rounding, which grows with the diffuse functions of the basis: 3.5e-10 on CH4 and 3.1e-9 on SiH4 in aug-cc-pVTZ,
which lost their irreps at the bar of 1e-10 used until 2026-12-28. Random couplings of 1e-7 planted in all these elements
at once and then left out move an IP by at most 0.1 meV on Ne/6-31G and 0.003 meV on H2O/6-31G.

Where pyscf ran with symmetry, `from_pyscf` refuses orbitals that are not orthonormal, max |Cᵀ S C − 1| above
`HEDIN_ORTHONORMAL_TOL` = 1e-10 with C the orbitals and S the atomic orbitals' overlap. pyscf takes a point group
wherever the geometry holds it to its tolerance of 1e-5 Bohr and builds the symmetry-adapted orbitals without moving
the nuclei, so a geometry that holds its group only to within that tolerance gives orbitals off orthonormality by about
its deviation from the group: 8.4e-7 on H2O/6-31G with one H moved 3e-6 Bohr out of its plane, 7.7e-8 and 2.1e-9 on
GW100's uracil and sodium hexamer in STO-3G (the other 100 GW100 structures hold their groups to 1e-13), 7.0e-5 on
CH4/6-31+G* at a tolerance of 1e-3 Bohr. A driver that runs pyscf with symmetry has to symmetrize such a geometry
first, or run that molecule's SCF without symmetry, which then takes the dense solve. pyscf's
`pyscf.geomopt.addons.symmetrize(mol, mol.atom_coords())` symmetrizes it (in Bohr, in pyscf's symmetry frame): it
moves the displaced H2O's atom by 3.0e-6 Bohr and uracil's atoms by up to 3.7e-7 Bohr, after which their orbitals are
orthonormal to 5.8e-15 and 8.5e-14 and `from_pyscf` gives both their irreps. Without symmetry pyscf's orbitals are
orthonormal to rounding (1.2e-11 on C2H2/aug-cc-pVTZ), and `from_pyscf` does not check them.

With K block diagonal, so are A = 1 − K χ and X = A⁻¹K where χ is diagonal, the start line's pair weights F. Where
`'solve'` takes X first on the start line, `Tangents._solve_vertex` takes K's diagonal blocks, K applied to the unit
fields of each block's pairs, which also checks that the blocks hold every pair once and that K is exactly zero
outside them (else `'hedin_pair_blocks_broken'` and the dense solve). It then solves and multiplies block by block:
R N_aux Σ_G n_G² multiply-adds per boson frequency in place of R N_aux N⁴, and LUs of Σ_G n_G³ in place of N⁶, with
n_G the pairs of the block G. Since K has nothing between the blocks, the blocked solve is the dense solve of the same
integrals, at rounding. The blocks are
taken once per vertex tangent, in the parent for the schemes' runs of up to two cycles, and `pair_blocks_info` counts
the blocked and dense solves. They hold one block's columns of K at a time (N² n_G complex numbers) in place of K's N⁴,
so the memory model needs no term. On Ne/6-31G (seven pair blocks of 21, 8, 8, 8, 12, 12 and 12 pairs, a work ratio
N⁴ / Σ_G n_G² of 6.2) Σ^(1) is bitwise the dense solve's and Σ^(2) within 8e-19 (SG-I/L) and 2.1e-16 (SG-Γ/W) of it.
The work ratio is 7.4 on Ar and Ne in 6-31+G* (D2h), 7.6 on N2, 3.6 to 3.7 on the C2v molecules of the IP panel's tier
B and 1.9 on its Cs molecules (the 4-decimal geometries of H2O, CH4, NH3, PH3 and SiH4 hold only a mirror plane at
pyscf's tolerance). Lever 4's prototype on Ar/6-31+G* at small counts realized about half the work ratio in the loop
(17 ms per position against 56 to 58 ms, 3.3 to 3.5 times faster) and ran cycles 1 and 2 1.7 (SG-I/L) and 1.5
(SG-Γ/W) times faster on one thread. Without pyscf's symmetry nothing changes: `from_pyscf` makes no new check, the
start takes one eigh, the context has no pair blocks and the solve stays dense, bitwise as before (He/cc-pVDZ and
Ne/6-31G, both schemes, closed sums on). With symmetry and `irreps=False` the system has no irreps either, after the
orthonormality check. A run gets the blocks only where its driver runs pyscf with symmetry. Runs with and without
irreps then differ at rounding, and at the closed sums' fit accuracy where those are on, since the levels' last bits
move their bases (about 1e-10 in SG-Γ/W's Σ^(2), see Reproducibility above). `cycle_diagnostics` reports
`pair_blocks`, `pair_work_ratio` and `irreps_dropped` at n = 0 where the start carries irreps.

**Target columns (2026-12-21, `run_cycles(..., targets=...)`).** An ionization energy needs the diagonal element Σ_pp of
its orbital p alone. SG-I/L's self-energy is −(1/β) Σ_Ω Σ_Q [B^Q G(ν + Ω) X^Q(ν; Ω)], with B^Q the Coulomb factors and X
the three-point object of the cycle, so its column q reads column q of X alone. Since SG-I/L's coupling is bare, the
tangent of X^(1) along the map that gives cycle 2's X^(2) reads the vertex tangent dΓ in that column too.
`run_cycles(alg, 'sg_il', start, 2, targets=(p, ...))` makes cycle 2 in the target columns alone, n_t of them
(`Tangents(backend, seed, cols=...)`): every pair-indexed array of the engine holds N n_t entries per factor and
frequency in place of N², with N the active orbitals. The vertex tangent is dΓ = X Θ, with X = (1 − Kχ)⁻¹K for the
static kernel K and the start line's diagonal pair propagator χ, and Θ the triangle (the direction's change of the pair
propagator times the static vertex). The target columns need the rows (s, q) of X alone, q a target and s any orbital,
X[rows] = K[rows] (1 − χK)⁻¹: one solve with the transposed matrix for its N n_t right-hand sides, block by block where
the kernel has pair blocks (`Tangents._solve_vertex_targets`). Its product with Θ costs R N_aux N³ n_t multiply-adds per
boson frequency in place of R N_aux N⁴, with R the tangent's directions and N_aux the factors. Θ itself is still needed
in every pair. It costs about 2 R N_aux N³ and is now the largest term. It is built one chunk of factors at a time from
the static vertex at the chunk's own positions (`Tangents._vertex_static_block`), so the engine never copies cycle 1's
vertex whole. Without `weighted_pairs` (below) the run still holds that vertex four times
(`HEDIN_TARGET_VERTEX_COPIES`): the start's L^(1), cycle 1's own solve of the same BSE and its X^(1), which Σ^(1) keeps,
and the seed that `along_maps` stacks. With them it holds it once and small (see One run over several nodes). The
self-energy tangent's sums, the closed boson sums' step B and S1's tail, and the final self-energy sums run in the
target columns as well. Cycle 1 is the run's without targets, and Σ^(1) is bitwise the same.

The history then holds Σ^(2) in the target columns and NaN in the others, `hist.targets` the sorted targets, and no
Dyson line of cycle 2 (`hist.lines[2]` is None). `quasiparticles.quasiparticle` refuses an orbital outside the targets
at the last cycle, `other_hartree` refuses the run, and `cycle_diagnostics` reports `targets`, `sigma_change` over the
target columns and `hartree_charge` at cycle 2. The density response of cycle 2 reads the cycle's tangent along the map in
every column, so `density_response`, `excitations` and the singlet `static_ratio_of` refuse cycle 2 of such a run,
whatever its targets. Cycle 1's response is the one of the run without targets, bitwise, as are both cycles' spin
responses, whose BSE is solved anew. `check_memory(cycles, scheme, targets=...)` models the run with targets
(`MatsubaraBackend._target_memory_parts`): a position holds N n_t in place of N² per factor, the closed sums' summand at
the tail's nodes holds n_t columns, the triangle's chunk is counted, and without the closed sums so are the arrays of the
tails beyond the boson grid (four of N_aux n_box N², n_box the fermion frequencies of the vertex box). The fixed part
holds cycle 1's vertex, four times 16 n_b N_aux N² bytes for the n_b boson frequencies, or with `weighted_pairs` its pair
density once, and cycle 1's self-energies and line on the fermion grid, beside the larger of what the engine's transfers
and a final sum hold, which never meet. On H2O/STO-3G the measured peak of one worker is 0.91 to 1.01 of the model.
`along_maps` sets the model to its own targets, so a later call without them sizes its workers by the whole model.
Targets are refused with SG-Γ/W, whose screened coupling has a tangent that sums the vertex tangent over every pair,
with the cycle-based schemes, which read the vertex tangent in every pair, and with other than two cycles, since cycle 3
differentiates the whole of X^(2) (`tangents.REFUSED_IN_TARGET_COLUMNS`). A run with targets needs the reordering
`'fixed_point'` (on by default), since K L's tangent away from it meets the vertex tangent in every pair, and a dynamic
kernel is refused.

On H2O/STO-3G and N2/6-31G at β = 20 over the gap, a box of 4 and n_fermion 128, with the closed boson sums and the
factor cut 1e-3, the target columns agree with those of the run without targets to 1.4e-16 (H2O) and 4.1e-16 (N2,
8.2e-17 on the diagonal) of their largest element. On N2/6-31G (N = 16 with two core orbitals frozen, 52 factors) at
n_fermion 100, n_vertex 6, m_boson 24, m_vertex 6 and β = 30 over the gap, without the closed sums and without symmetry,
cycles 1 and 2 with the HOMO as the one target took 8.4 s where they took 24.8 s on one thread: the vertex tangent's
solve and product fell from 14.6 to 1.5 s, the self-energy tangent's other sums from 2.8 to 0.26 s, and the triangle
stayed at 6.0 to 6.4 s. On H2O/6-31+G* (N = 21, 71 factors) the same run took 26.7 s, 17.4 s of it in the triangle. The
quasiparticle energies carry the continuation's amplification of rounding (see Precision under the IP benchmark): on
H2O/STO-3G in C2v the cycle-2 HOMO of the two runs differs by 3.2e-8 Ha, where their Σ_pp differ by 1e-18 relative, and
noise of 1e-16 relative on Σ^(2) moves that root by 4.5e-8 to 1.5e-5 Ha over four draws.

**Weighted pairs (2026-12-21, `Numerics.hedin.weighted_pairs`, off by default).** On the start line the pair propagator
is diagonal, with the pair weights F_ab(Ω) = [f(x_b) − f(x_a)]/(iΩ + x_b − x_a) (`model_pair_weights`, f the Fermi
function and x_a the levels relative to μ, −β f(1 − f) in the confluent limit). Where both levels lie far from μ on one
side, the difference of their occupations is exponentially small in β, and at the IP benchmark's β = 30 over the gap
many pairs carry weights below 1e-12 of the largest. `weighted_pairs=True` keeps the pairs P whose |F_ab(Ω)| exceeds
`HEDIN_PAIR_WEIGHT_CUT` = 1e-12 times the largest at that frequency (`tangents.weighted_pairs`) and solves the static
vertex BSE in them by Woodbury's identity, (1 − K diag F)⁻¹ y = y + K[:, P] F_P (1 − K_PP F_P)⁻¹ y_P, with y a
right-hand side, K_PP the kernel's block on P and F_P the kept weights (`tangents.weighted_solve`). The LU is of |P|³ in
place of N⁶. The rows of the target columns are X[rows] = K[rows] + Z K[P, :], with Z (1 − K_PP F_P) = K[rows, P] F_P
(`tangents.weighted_rows`). It applies to every static vertex solve on the start line: cycle 1's vertex
(`MatsubaraBackend.solve_vertex`), the vertex tangent's targeted solves and, through the reordering `'solve'` (on by
default), its dense and blocked solves. Without `'solve'` the vertex tangent outside the target columns takes no
weights, and the run is then the one without them there. The dropped weights move results by about the cut times the
kernel's scale: Σ^(1) by 8.9e-16 and 3.7e-15 and Σ^(2) by 1.8e-14 and 6.1e-14 of their largest elements on H2O/STO-3G
and N2/6-31G at the settings above. At tier B's grids in aug-cc-pVTZ the start's levels keep 21 to 47 % of the N² pairs.
Without it, cycle 1's vertex on the start line now takes K's columns scaled by the pair weights in place of the line's
pair map, bitwise the same product, so a run of SG-I/L keeps no pair map but the diagnostics' at Ω = 0. Left out of the
numerics' identity at False, so records of the code before it keep their identity.

**One run over several nodes (2026-12-22).** SG-I/L's cycle 2 in target columns is estimated at 3.6e3 hours of one
worker for CH4 in aug-cc-pVTZ (N = 137 orbitals, N_aux = 415 factors, 310 transfers, two target columns), and its arrays
did not fit a node. Inside `mpi_grid.distributed(comm)` one run now spreads over MPI ranks, one a node ([Threads and
MPI](../parallel.md#the-hedin-cycles) has the commands). Every rank runs the whole cycle loop on rank 0's settings,
system, start line and factors, also where rounding on another type of CPU gave its own system another number of Coulomb
factors (`backend._rank0_arrays`), and the ranks share the two parts that carry the cost, each rank over its own workers:
the transfers of the vertex box in the self-energy tangent, for every scheme (`Tangents._sigma_terms`, contiguous
shares, every rank ending with every rank's rows verbatim), and in a run with targets the start's vertex over the boson
frequencies (`MatsubaraBackend._pair_vertex`). Every sum over the ranks or workers runs in fixed pieces that are added
in a fixed order, so the numbers are the same bitwise for any number of ranks and workers at one BLAS thread on one type
of CPU. CPUs of two types round the sums that every rank makes whole differently (the final sums with their tails, the
Hartree and exchange terms), so at the end of each cycle every rank takes rank 0's self-energy
(`MatsubaraBackend.agreed`). All ranks refuse a run together where one lies further from rank 0's than
`HEDIN_RANKS_TOL` = 1e-8 of its largest element, where the backend was built outside the ranks' block (`run_comm`) and
where one rank's memory cannot hold it (`check_memory`). From cycle 3 on the engines nested in a transfer stay on their
rank.

The large arrays of a run with targets shrink with it, on one rank too. (1) With `weighted_pairs` the start's vertex
correction c^Q(Ω) = K S^Q(Ω) is held as its pair density S^Q = χ (B^Q + c^Q) on the pairs P that carry weight at some
boson frequency and at Ω ≥ 0 alone, with S(−Ω) = conj S(Ω) since the kernel K and the factors B^Q are real
(`backend.PairVertex`): 36 GB for CH4 above in place of four times 308 GB. It makes c where it is read, one real matrix
product of K's columns on P with S, 2 % of a triangle's time there. The pairs outside P are dropped from the Hartree and
exchange tangents too, which moves them by the cut as the solves' dropped weights do. (2) The part of cycle 2's X on
the vertex box is read once, by the self-energy −v G^(1) X, so the line G^(1) and the bare interaction meet it transfer
by transfer and only their sum is kept (`along_map`'s `line`, `backend.BoxSum`): 5 GB in place of 696 GB. (3) The
partial fractions J_b and J_c are linear in the map's row orbital a, and are made for a few of them at a time after the
transfers, the most that fit the tile (`Tangents._row_pass`): 1 GB a worker in place of 160 GB. (4) The static map of a
transfer is made and met in blocks of the box's frequencies (`Tangents._nu_blocks`). (5) The bare coupling is one array
and not a copy per boson frequency (308 GB, which the memory model had not counted). For every scheme, the final sums on
the diagonal start line no longer form a four-index map (`MatsubaraBackend._diagonal_sigma`, N_aux N³ + n_f N³
multiply-adds per transfer for the n_f fermion frequencies in place of (N_aux + n_f) N⁴), all final sums run over the
workers, and the static kernel's matrix comes from two products of the factors (`Kernel.static_matrix`).

By the memory model CH4 above then holds 89 GB on each of four ranks and 12 GB a worker (138 GB on one rank), and every
molecule of the IP benchmark's list that was sized in aug-cc-pVTZ fits a node of 768 GB with 25 workers or more. Σ^(2)
moves by at most 4.1e-16 of its largest element against the code before (H2O/STO-3G and N2/STO-3G, SG-I/L and SG-Γ/W,
with and without the closed sums, and 1.9e-16 on H2O/6-31G at m_boson 171). At other settings SG-Γ/W with the closed
sums, which amplify rounding, moves by up to 4.8e-12 (N2/STO-3G with two frozen orbitals and the factor cut 1e-3).

**Lines and sums.** A line is G(iν) = [iν + μ − h_G − Σ_dyn(iν)]^(−1). h_G is the static part of its
inverse (for G^(n), the start's levels plus the static part of Σ^(n) − Σ^(0)), and Σ_dyn its
frequency-dependent self-energy, kept on the one-particle grid. Its *model line* is the same with
Σ_dyn = 0. Every sum over all
fermionic frequencies (a density, a pair sum G X G, a triangle of three lines) is the model line's sum,
done exactly through Fermi functions and their divided differences, plus the rest summed where it lives:
on the one-particle grid, where a line differs from its model, and on the vertex box, where a direction
depends on ν.

**Three-point objects.** A vertex, the response of a self-energy and a kernel applied to L carry a pair
end (outgoing ν + Ω, incoming ν) and a density end contracted with a factor B^Q, the source of frequency
Ω. Each is stored as the bare vertex (vertices only), a part independent of ν on every Ω of the boson
grid, and a part on the vertex box (2 n_vertex fermionic frequencies by 2 m_vertex + 1 transfers), zero
outside it.

**Tails.** The self-energy of a three-point object, −(1/β) Σ_Ω C(Ω) G(ν + Ω) X(ν; Ω) with C the coupling
(v or W − v), runs over the boson grid for the static part and over the transfer box for the rest. Beyond
the cutoff m_c (`m_boson` for the static part, `m_vertex` for the rest) the coupling and X side by side
decay as Z_1(ν)/(iΩ). Z_1 is taken from the two ends of the cutoff, where the next order cancels, and G is
replaced by its model line. For a level x of the model line and z = iν − x, the sum
(1/β) Σ_{|m|>m_c} 1/((iΩ_m + z) iΩ_m) is a difference of digamma functions. The frequency-dependent part
of a vertex decays as 1/Ω, so without the tail the transfer box converged as its inverse (on the
half-filled dimer at β = 40/t and U = 0.1t, SG-I/L's cycle-2 error was 3.6e-5, 2.3e-5 and 1.5e-5 for
m_vertex = 8, 16 and 32, against 4.9e-6 converged). With it every cutoff converges as its cube on the dimer.
On H2/STO-3G at β = 72/Ha the transfer box converges more slowly: the box's share of the error of cycle 2
from `'HF'` against exact diagonalization falls as m_vertex^(−2.7) (with m_boson = 8 m_vertex), and with the
two-electron integrals scaled as v → λv, the default box, whose transfers reach 1.4 Ha (1.8 times the start's
gap), cuts 61 % of that error at λ = 0.1. On molecules with more levels the box converges slower still (see
the numerics below). The tail is linear in the summand at the two
ends, so the Γ/W and I/L forms of one self-energy, whose summands agree transfer by transfer, agree with
their tails as well.

**Tangents.** A derivative is a tangent: the response of every object of a cycle to a perturbation
δG(ν; Ω) = G(ν + Ω) Y(ν; Ω) G(ν) of a leaf line, one transfer Ω at a time, for a set of directions Y
(amputated, three-point objects themselves). A Dyson line has Y = Y_0 + δ(Σ − Σ^(0)), with Y_0 the start
line's direction. Every operation has its tangent rule, and the rules carry the tails of their own boson
sums (the line term with a sum of two model lines over 1/(iΩ), minus the divided difference of the
one-line weight). At Ω = 0 a tangent is then the derivative of the discrete self-energy, tails included,
and agrees with finite differences to 1e-9. At Ω ≠ 0 it is the same construction, whose shifted sums
lose the frequencies near the grid's edge: its triangles agree with brute-force sums, and its other
rules are held by the identities between the routes. The vertex and boson tangents are built one
transfer at a time, and the internal sums run in blocks of frequencies that fit
`Numerics.layout.tile_gb`. Along the map the leaf is the start line and Y_0 its legs' vertex. At fixed form the leaf is a copy of the line, and `Kernel.apply(Y)` is the
tangent of the level functional there. The tangent of a self-energy or a polarizability built on a vertex with a part
on the vertex box (cycle 2's vertices, met from cycle 3 on) adds the terms where the perturbed line and the perturbed
coupling meet that part, and the tangents of its tail beyond the box (milestone 5, stage A).

**Second-order tangents (milestone 5, stage B).** At cycle 3 the SG schemes differentiate X2 = along_map(X, legs), the
tangent of a cycle-1 quantity X along the legs' vertex Y, along an outer direction Z of the start line G0 at the outer
transfer O. `matsubara.second_order.SecondTangents` gives D²X[G0 Y G0, G0 Z G0] + DX[G0 (Z G0 Y + Y G0 Z + D_Z Y) G0]:
the second-order Dyson response of X to the two directions read as one-body perturbations of G0, plus the legs' own
response D_Z Y (the start's BSE differentiated). Every object it differentiates is a cycle-1 object on G0, a model line
with static vertices, so each rule is the first-order rule with one more factor perturbed, the sums over ν are exact (up
to four propagators of G0, the third divided difference of the Fermi function f, `second_order.square_weights`), and the
sums over the boson grid are those of the first-order rules differentiated term by term, their tails with them (a line
perturbed twice beyond the grid is a second divided difference of the one-line tail weight,
`second_order.tail_divided`). Poles with the same shift whose levels lie closer than `HEDIN_CONFLUENT_BETA`/β = 0.04/β
are one cluster, and a divided difference over the points of one cluster is the Taylor series of f about their mean
through the seventh derivative (`tangents.fermi_cluster_dd`). Over points farther apart it is the recursion, whose
differences of two occupied levels are formed from 1 − f. The model line's pair weights (`Line.model_pair_weights`)
take f_b − f_a from `backend.fermi_difference`, to full relative precision for near pairs (by expm1) and for occupied
ones, and their confluent limit from `backend.fermi_slope`. Until 2026-12-07 they took the plain difference, which
rounds to zero for two occupied levels split by 1e-12 to about 1e-10 Ha and so lost the confluent term at Ω = 0
(found by the closed forms' review, `hedin-closed-forms.md`). Against 60-digit differences over 3000 configurations of two
to four points, spaced from 1e-10/β to 1/β, the first to third differences then miss by at most 1.1e-15 β, 3.9e-14 β²
and 5.8e-13 β³ over those samples. Three or four points count as one cluster when all lie within the width of the first,
so they can span twice the width, and at that worst geometry (the first point in the middle, βm near ±0.5) the series'
truncation reaches 2.4e-13 β² and 6.2e-12 β³ (milestone 5's second review, now in the check). Until milestone 5's review
they missed by up to 2.0e-8 β, 4.1 β² and 6.2e8 β³, for nearly degenerate occupied levels, as the differences of f were
taken near 1 and only points 1e-9 Ha apart counted as one. The second differences are the triangle weights of cycles 1
and 2. Degenerate levels split by rounding alone (1e-15 Ha on Ne, CH4 and HF/6-31G) were treated as one point and are
unaffected, while a slightly distorted NH3/6-31G, whose levels lie 4e-6 to 4e-4 Ha apart, had its triangle weights off
by 1.1e-7 of the largest at β = 20, far below what the quasiparticles resolve. Inner transfers run over the boson grid
for the static part and over the vertex box for the rest, outer transfers over the vertex box. At O = 0 it is the
derivative of cycle 2's along-map tangent rerun on a shifted start line, to 3e-10. At O ≠ 0 the second derivative alone
is symmetric in its two directions and transfers, to rounding for both SG schemes: each perturbed coupling (the screened
coupling's tangent along Z, along Y, and along both) is summed over the boson frequencies where it is known, its source
on the grid, with its tail beyond that range, as the first-order rule does. Until milestone 5's review the tails of
SG-Γ/W read the coupling at the grid's ends, where it is not known at O ≠ 0, and the symmetry missed by 4e-4 at
m_boson = 32. Where |Ω| + |O| exceeds m_boson (a transfer box beyond half the boson grid) the second-order coupling's
known range can leave out w = 0, and it is clamped to hold it (`SecondTangents._cyz_range`), so that its tail, the
coupling continued as C(e) Ω_e / Ω_w from the range's end e, never divides by Ω_0 = 0. A perturbed coupling's tail
continues it as A / (i Ω_w) beyond its known range, with both ends sharing one two-sided tail and A averaged over the
ends' i Ω_e C(e). Where an end lies at w = 0 (the clamp, or a first-order range at a transfer on the boson grid's edge)
that end is no estimate of A, so that side gets no tail and the other side its own tail with its end's full A
(`tangents.end_tails`). Before the clamp SG-Γ/W's cycle 3 had non-finite entries from m_vertex > m_boson/2 on (ADA job
1264174's m_vertex = m_boson = 128 runs failed on them) and cycle-based Γ/W's inner solves did not finish, and before
the split (milestone 5's second review) the clamped side still got half the far end's continuation over all its
frequencies. Below half the boson grid neither changes anything. Its einsums of three or more factors take a contraction
path (`optimize=True`), which cut its time two to three times on H2/STO-3G.

**Cycle 3 of the SG schemes (milestone 5, stage C).** Every scheme runs three cycles (`MatsubaraBackend.check_cycles`
refuses a fourth before any work). Cycle 3 of the SG schemes differentiates cycle 2 along the map,
and three more rules make that possible. Throughout, Ω is the inner transfer (the vertex's own), O the outer transfer
of the tangent, ν a fermion frequency, Y the legs' vertex and Z the seed of the outer tangent.
- The tangent of an along-map result, SG-I/L's X^(2) = along_map(Σ^(1), L^(1)) and SG-Γ/W's Λ^(1), is
  `SecondTangents.along_map` with the cycle-3 engine's seed as the outer direction and the engine itself as its
  first-order engine (`Tangents._along_map`). It is a vertex tangent with a part on the vertex box
  (`tangents.BoxVertexTangent`), computed a whole outer transfer at a time and kept for that transfer, one per
  worker. The second-order result of each object is kept per outer transfer, so that Σ^(1), which Λ holds both
  directly and, without the lag, through G^(1)'s density, is differentiated once, Λ and Λ_H share one engine
  (`MatsubaraBackend.along_maps`), and an engine drops what it keeps once its top-level call returns
  (`Tangents.release`).
- SG-Γ/W's vertex Γ^Q(ν; Ω) = B^Q + Σ_R Λ^R(ν; Ω) M_RQ(Ω), with M = (1 + D)^−1 and D the Hartree coefficients of
  Λ_H, has the tangent δΓ^Q(ν; Ω | O) = Σ_R δΛ^R(ν; Ω | O) M_RQ(Ω) − Σ_R Λ^R(ν; Ω + O) [M(Ω + O) δD(Ω | O) M(Ω)]_RQ
  (`Tangents._sg_vertex`, R7). δD is stored at its incoming Ω, as the screening's tangent is, and Λ is read at
  Ω + O, static beyond the transfer box. With the lag, D's self-energy at cycle 2 is Σ_H[G^(0)] − Σ_H[G^(0)], which
  holds no term of the start line (`static_coefficients`), so δD is zero and is not computed. Without the lag δD
  comes from the second-order density of the Dyson line G^(1) (`SecondTangents._line_density2`), which the
  first-order engine assembles: its triangles along Z with the inner Dyson direction as the vertex, and its shifted
  pair sums of the inner direction's own response.
- A vertex tangent's part on the vertex box enters the self-energy's tangent as
  −(1/β) Σ_{w in the box} C_d(w) G(ν + w + O) δΓ_d(ν; w | O), with the tail beyond the box from its ends, and the
  polarizability's as the box sum (1/β) Σ_ν G(ν + w + O) δΓ_d(ν; w | O) G(ν), which the backend sums without a tail.

Cycle 3 adds two truncations of its own. Where a Dyson line is perturbed (G^(1) inside Σ^(2)), its direction
Y + δ(Σ^(1) − Σ^(0)) depends on ν only on the vertex box, so beyond the box the line's response carries the static
part of δΣ^(1) alone. In Σ^(2)'s tangent on the asymmetric dimer that is 1.7e-4 relative at n_vertex = 8 with
n_fermion = 16, the same with n_fermion = 32, and nothing once the box covers the fermion grid. More broadly, the box's
fermion extent enters cycle 3 at the fourth order in the interaction: G^(2)'s self-energy holds its vertex's
frequency-dependent part only on the box, and cycle 3 sums G^(2)'s density over every frequency (its Hartree-Fock
term), as it sums the Dyson lines' responses. On the asymmetric dimer at β = 5 (n_fermion = 16), Σ^(3) at n_vertex = 8
minus Σ^(3) at n_vertex = 16 scales as U^3.99 from `'HF'` and U^3.98 from `'H'` between U = 0.1 and 0.05 (8e-10 and
1.6e-9 at U = 0.1), where SG-I/L's cycle 2 does not depend on the box at the lowest frequencies at all (SG-Γ/W's moves
3.3 % between n_vertex = 8 and 64 in the Tier 4 runs below, as U^3.94). From `'H'` that is cycle 3's first wrong order
anyway. From `'HF'` it is not what keeps cycle 3 from its order. The dimer's Tier 4 at cycle 3 (ADA job 1263566 at
0e463be, β = 20, n_fermion = 64, n_vertex = 8, m_boson = 128, m_vertex = 32) gives slopes between U = 0.1 and 0.05 of
3.3 to 4.4 from `'HF'` where 5 is due, and 3.5 to 3.8 from `'H'` (U⁴ leading, with a large U⁵ term of the other sign).
With the box over more of the fermion grid, up to all of it (ADA job 1263876 at 7972ca7, n_vertex = 16, 32 and 64 of
64), the slopes from `'HF'` stay at 3.5 to 4.4, and the U⁴ coefficient a of a fit a U⁴ + b U⁵ through the two points
does not shrink: from 1.0e-3 at n_vertex = 8 to 1.1e-3 at 64 for SG-Γ/W off half filling (here and in the
milestone 3 to 5 sections the asymmetric dimer, site energies 0 and 0.4t, which holds two electrons as the symmetric
one does: the site energies break the particle-hole symmetry, not the filling), 1.2e-3 to 1.3e-3 for
SG-I/L, and 1.0e-3 to 1.4e-3 and 0.9e-3 to 1.3e-3 at half filling. That is a quarter of cycle 2's a for SG-I/L off
half filling, and 0.03 to 0.10 of it in the other three cases. The 0-D counts make cycle 3 exact through v⁴ from
`'HF'` (above), so another truncation keeps it from its order, and a scan of the grids (ADA job 1264174 at 8105465,
from `'HF'` with n_vertex = n_fermion) names the main one: the boson grid. Doubling m_boson to 256 cuts a 8 to 9 times
off half filling (1.14e-3 to 1.30e-4 for SG-Γ/W, 1.29e-3 to 1.54e-4 for SG-I/L) and 3 to 4 times at it, doubling
m_vertex to 64 moves it by at most 7 % of those values, and n_fermion = n_vertex = 128 by at most 1 %. The boson
grid's part is mostly not cycle 3's own. At half filling the errors of cycles 1, 2 and 3 change by the same amount
between m_boson = 128 and 256 (1.38e-8 to 1.39e-8 at U = 0.1 and 3.46e-9 to 3.52e-9 at 0.05, within 1.6 %), as U².
Every cycle from `'HF'` holds the full second-order self-energy, and the boson grid cuts that common U² part, falling
as m_boson⁻³ (cycle 1 locally: 1.03e-7, 1.31e-8, 1.65e-9 and 2.1e-10 between m_boson = 64, 128, 256, 512 and 1024).
It is small beside the errors of cycles 1 and 2 but not beside cycle 3's. Off half filling the changes agree at
U = 0.1 (1.08e-8 to 1.29e-8) but not at 0.05, where cycle 3's (3.9e-9 and 3.6e-9) exceed cycle 1's (3.2e-9): the cut
is complex (its change from m_boson = 128 to 256 turns from −9° to −49° over the four lowest frequencies) and Tier 4
keeps the largest modulus over them, so each cycle sees the cut projected on its own error. ADA job 1264980 (at
18325a8, n_fermion = n_vertex = 64, m_vertex = 32) recorded the complex errors at the four frequencies for
m_boson = 128, 256 and 512. The cut falls as m_boson^−2.99 at every frequency, and removed per frequency by the
Richardson step e(512) + (e(512) − e(256))/7, e the complex error, it leaves cycle 3's error off half filling as U^4.94
(SG-I/L) and U^5.00 (SG-Γ/W), consistent with U⁵ (fitted as aU⁴ + bU⁵, the U⁴ part is 8 % and 0 % of the error at
U = 0.05), with cycles 1 and 2 at U^2.99 and U^4.03 and U^3.98. At half filling the same removal gives U^4.84 and
U^4.83 (a U⁴ part of 21 % and 22 %), and there the transfer box acts at about U⁴: m_vertex = 64 at m_boson = 256 moves
cycle 3 by 6.4e-9 and 4.7e-10 at U = 0.1 and 0.05 (as U^3.76), and with that move the slopes are 4.92 and 4.87 (a U⁴
part of 11 % and 17 %). So at half filling cycle 3 is consistent with U⁵ up to the transfer box, which is not converged
at m_vertex = 64. The vertex box's fermion
extent still enters at U⁴, most cleanly at half filling, where cycle 3's change from n_vertex = 8 to 64 scales as
U^3.96 and U^3.99 with a = 4.0e-4 and 4.1e-4 for the two SG schemes (off half filling as U^4.4, a = 1.0e-4 to
1.2e-4), so the box over the fermion grid and the boson cut removed are both needed. Second, without the lag, R7 reads
Λ at Ω + O, which is static beyond the transfer box where SG-I/L needs no such reading. SG-Γ/W without its lag
therefore equals SG-I/L at cycle 3 only up to that truncation, which falls as the transfer box grows (ADA job 1263566
at 0e463be, β = 5, n_fermion = 16, n_vertex = 8, m_boson = 64, m_vertex = 4 to 32: from `'H'` 3.6e-5 to 1.7e-6 off
half filling and 2.3e-5 to 1.7e-6 at it, from `'HF'` 1.7e-4 to 1.6e-5 off half filling and 1.3e-5 to 1.5e-5 at it).
Most of the flat values from `'HF'` at half filling were SG-Γ/W's coupling tails, which milestone 5's review fixed
(issue 1): on the fixed code the identity there is 1.8e-6 and 2.7e-6 at m_vertex = 4 and 8, and at m_vertex = 32
1.4e-6 and 2.7e-7 for m_boson = 64 and 128 (ADA job 1264174), against 1.4e-5 and 3.2e-6 before, still falling with the
boson grid. At m_vertex = 4 the other cases do not move with the fix (2.2e-5, 3.6e-5 and 1.8e-4 from `'H'` at and off
half filling and from `'HF'` off it, against 2.3e-5, 3.6e-5 and 1.7e-4). Off half filling from `'HF'` the fixed code's
identity falls from 1.8e-4 at m_vertex = 4 to 5.5e-6 at 32, where it is 5.5e-6 for both m_boson = 64 and 128 (1.6e-5
and 5.1e-6 before the fix), and to 1.5e-6 at m_vertex = 64 (m_boson = 128, ADA job 1264980), while a vertex box over
the whole fermion grid (n_vertex = 16) leaves it at 4.8e-6 and 5.5e-6 at m_vertex = 32. So it shows no floor: it is
the transfer box's own truncation, and it keeps falling with that box. Two smaller effects:
time reversal fills the transfers −m from +m at cycle 3 too (to 8e-16), and the gauge direction Y = iΩ at Ω ≠ 0
(cycle 2's check) holds Σ^(2)'s tangent only up to the fermion grid's edge of G^(1), which is its model beyond the
grid while the tangent of Σ^(1) is the functional's (7.3e-5 and 2.1e-5 absolute at 16 and 24 fermion
frequencies, falling as their cube).

Cost, one BLAS thread at β = 20 / Ha, 32 fermion and boson frequencies and a box of 8 by 4
(test_hedin_cycles_tier2's grids until 2026-12-08): on H2/STO-3G (N = 2, N_aux = 3) cycle 3 takes 0.8 s for SG-I/L and
1.4 s for SG-Γ/W, about 40 times cycles 1 and 2 together. On H2/6-31G (N = 4, N_aux = 10) SG-I/L's cycle 3 takes 41 s,
570 times cycles 1 and 2, and raises the peak resident memory from 0.17 to 0.95 GB. 35 of the 41 s go to the
second-order pair densities (`SecondTangents._pair2`), whose products with the four-propagator weights are elementwise
and do not run as matrix products. `check_memory` counts the second-order arrays of a three-cycle run
(`second_order.second_order_bytes`, 0.72 GB on H2/6-31G, with (2 m_vertex + 1)(2 m_boson + 1) N_aux³ N² complex
numbers three times and N_aux⁴ twice the largest), and the workers with them. For the cycle-based schemes it adds R4's
inner GMRES (below): its Krylov basis, `HEDIN_BSE_RESTART` + 1 = 61 vectors of (2 m_boson + 1 + (2 m_vertex + 1) 2
n_vertex) N_aux² N² complex numbers (0.33 GB a worker on H2/6-31G at these grids), and the nested engine's arrays on
N_aux² sources, one of its blocks at a time (`MatsubaraBackend._inner_gmres_bytes`). A refused run leaves the
backend's model as it was.

**Cycle 3 of the cycle-based schemes (milestone 5, stage D).** Cycle 3 applies K2 = δS2/δG at G^(2), and S2 holds a
vertex solved with the frequency-dependent K1 = δS1/δG (the Γ/W route) or K1 applied to L (the I/L route), so each
application of K2 along a direction Z needs the tangent of that vertex: with Γ = B + x and x = K1 G Γ G,

(1 − K1 G G) δx = δ_Z (K1 G Γ G) with Γ held fixed on the right,

an inner GMRES per outer transfer O (R4, `Tangents._solve_vertex_dynamic`, through `backend.bse_gmres`, the solver of
the vertex BSE at fixed form), and the I/L route's K1 L needs that right-hand side plus K1 G (δΓ) G (R5,
`Tangents._apply_kernel_dynamic`). The right-hand side is the second derivative of S1 at the line,
D²S1[G Γ G, G Z G] + DS1[G (Z G Γ + Γ G Z) G], given by `second_order.GeneralSecondTangents`: stage B's engine on a
line with a frequency-dependent self-energy (a copy of G^(2)) and an inner (Γ) and an outer (Z) direction that both
have a part on the vertex box. A chain of up to four propagators is summed as the model line's exact sum with the
directions' static parts, except over the window of frequencies where a propagator differs from its model or a
direction meets its box part, where the chain is summed in full (`GeneralSecondTangents._chain_sum`). A vertex tangent
at the outer transfer O, with w its own transfer, meets K1 as a pair at the fermion transfer w + O, which K1.apply
takes and returns there (`Tangents._shifted_apply`). Where w + O leaves the box but not the boson grid, the
tangent's part on the box, δx_d(ν; w | O), is not a pair K1.apply can take, and K1's static response to its pair
density (1/β) Σ_ν G(ν + w + O) δx_d(ν; w | O) G(ν) is added (its Hartree and exchange terms,
`Tangents._kernel_static_part`), so that only the ν dependence of K1's response beyond the box is lost, as in R7's
reading of Λ at Ω + O. Where w + O leaves the boson grid that part is dropped. Until milestone 5's review the static
response was dropped too. Where L's vertex is solved with K1 itself on the same line, K1 G Γ G is that vertex's x,
and R5 takes R4's tangent. A process forked over the transfers runs the engines nested in its own in order
(`tangents._IN_WORKER`), so that cycle 3's inner solves never fork again.

Checked (`tests/test_hedin_cycles_cycle3_kernels.py`, on the asymmetric dimer's G^(1) at β = 5): the general engine
at O = 0 against fourth-order central differences of K1.apply on the shifted line, for the Γ/W route from both starts
and the I/L route from `'HF'`, along a complex Hermitian static Z and a box Z (9.0e-13 to 8.4e-11), its symmetry in
the two directions at O ≠ 0, box and static parts, for both routes from `'H'` (to 2.1e-16), the cycle-3 kernel at
Ω = 0 against fourth-order differences of S2, for the Γ/W route from both starts along a static Z and the I/L route
from `'HF'` along a box Z, the BSEs solved to 1e-13 (7.7e-12 to 1.6e-11), its transfers −m filled from +m (to
2.5e-15, the mirror taken), two forked workers against one (bitwise, BLAS at one thread, no worker forking again),
cycle-based Γ/W against cycle-based I/L at cycles 2 and 3 on the smallest grids (n_fermion = 4, m_boson = 8, a box of
4 fermion frequencies by 3 transfers: 3.2e-5 and 2.8e-4 relative to Σ^(n) − Σ^(0)), and `_shifted_apply` at O = 1
against K1.apply on the direction placed at w + O (equal). Measured outside the file at 7972ca7: the engine for the I/L
route from `'H'` and the Γ/W route from `'HF'` (7e-12 to 4.8e-11), and the kernel for every route, start and kind of Z
(3.3e-12 to 1.1e-11). End to end, on the asymmetric dimer at β = 5 with n_fermion = 8, m_boson = 16
and a box of 8 fermion frequencies by 5 transfers, from `'H'`: cycle 3 of cycle-based Γ/W takes 20 to 22 s (13 s on
two forked workers at 7972ca7, bitwise the same) and of cycle-based I/L 55 s (64 s before R5 took R4's tangent),
against 0.3 s for two cycles, and the two routes differ at cycle 3 by 2.3e-4 relative to Σ^(3) − Σ^(0) (6.6e-6 at
cycle 2), against a cycle-3 change Σ^(3) − Σ^(2) of 8.9e-3 on the same scale. Keeping K1's static response beyond the
box (above) left that difference unchanged. Like the SG lag identity at cycle 3, it is read against the transfer box,
which the vertex tangents leave at w + O. ADA job 1263876 (at 7972ca7, before that fix) scanned it at β = 5,
n_fermion = 16, n_vertex = 8 and m_boson = 32 for m_vertex = 2, 4 and 8: from `'H'` 2.3e-4, 1.5e-4 and 5.8e-5 off half
filling (2.1e-4, 1.5e-4 and 5.9e-5 at it), and from `'HF'` off half filling 1.4e-3, 4.4e-4 and 9.2e-5, the transfer
box's truncation (from `'H'` it falls only 1.5 and 2.5 times per doubling and is not converged at m_vertex = 8). From
`'HF'` at half filling it grows instead, from 2.2e-5 to 5.4e-5, while the routes' cycle-2 difference there grows 22
times (1.2e-8 to 2.6e-7). A truncation that grows with the number of transfers is not the transfer box's own. With
the vertex box over the whole fermion grid (n_vertex = n_fermion = 16, m_vertex = 8, ADA job 1264980 at 18325a8) the
difference is 1.8e-5 at cycle 3, 2.9 times below its value at n_vertex = 8 and below its m_vertex = 2 value, so cycle
3's growth is the fermion box's. At cycle 2 it is 9.1e-8, 2.8 times below its value at n_vertex = 8 but still 7.8
times its m_vertex = 2 value (1.18e-8), so the fermion box explains only part of cycle 2's growth. Rows with the full
fermion box at m_vertex = 2 and 4 have not run.
Two thirds of the time go to the general engine's chains over the window, which are many small matrix products.

**The BSEs.** A static kernel (Hartree and exchange, the start's) makes the BSE a pair-space solve at
every Ω. A kernel at fixed form depends on frequency: Γ^Q = B^Q + x^Q with x = K G (B + x) G is solved by
GMRES for every source and transfer at once, each iteration one kernel application. On the dimer it
takes 8 applications at U = 0.1t, 16 to 21 from (HF) at U = 1.9t to 3t, and 11 from (H) at 6.5t to 8t.

**The W ordering.** A truncated cycle's P^(n) = G G Γ^(n) carries its vertex at one end only, so P^(n)
and W^(n) are not symmetric in general. Hedin's derivation gives W(4,1), with the vertex end first,
before the symmetry W(1,4) = W(4,1) of the exact theory is used. That order keeps the Γ/W route an exact
rewriting of the I/L route when the vertex is a response of the line, so SG-Γ/W without its lag equals
SG-I/L and the two cycle-based schemes coincide. The printed form W(1,4) holds the mirror-image diagrams,
with the same counts and the same 0-D values. The two agree wherever P is symmetric: in 0-D, at cycle 1,
on the particle-hole symmetric half-filled Hubbard dimer, and at cycle 2 of the cycle-based schemes from
`'H'` (whose kernel is a second derivative of the GW functional) up to the vertex box. A molecule has no
such symmetry: H2/STO-3G, though half filled, has an asymmetric P^(2). `w_order` chooses.

**Instabilities.** Where an eigenvalue of K χ(Ω = 0) crosses 1, with χ the pair propagator, the BSE
matrix becomes singular (the RHF triplet instability of the dimer crosses between U = 2.0t and 2.0002t at
β = 10/t). The density sources of the vertex and of L drive only the charge channel, so the cycles run
through such a crossing and beyond it, finite, where they describe an unstable reference. The diagnostics give,
for the start's BSEs, the smallest modulus (`start_bse_min`) and the smallest real part (`start_bse_lowest`, signed,
negative beyond such a crossing) of the eigenvalues of 1 − K χ(0) (see the IP benchmark's MgO/6-31G). Their
treatment by the soft-mode split is a later stage. Near a crossing in a channel the sources do drive,
only the GMRES of a kernel at fixed form is checked: it slows and is flagged when it stops short. The
static pair-space solves (the start's BSE, the SG cycles, the static vertex tangents) have no check, so
there they return the inverse of a nearly singular matrix, unflagged.

## Options

`run_cycles(alg, scheme, start, cycles, lag=True, hartree='line', screening='line', targets=None)`:
- `scheme`: `'sg_il'`, `'sg_gw'`, `'cb_gw'` or `'cb_il'`,
- `start`: `'H'` or `'HF'`,
- `cycles`: a positive integer,
- `lag=False`: SG-Γ/W with its vertex taken with respect to the Hartree term of G^(n−1) itself, which
  is SG-I/L (refused for the other schemes),
- `hartree`: the density the Hartree term of cycle n is built on. `'line'` (the default) takes that of
  G^(n−1). `'linearized'` takes, from cycle 2 on, the linearized density ρ^(0) + (1/β) Σ_ν G^(0)(Σ^(n−1) −
  Σ^(0))G^(0), the start's density ρ^(0) plus its first-order response, summed over every frequency
  (`backend.linearized_line`). The Dyson lines keep the start's chemical potential and need not hold the
  electron count (see the properties below), and the linearized density does, up to the cut of the fermion
  grid: its frequency-dependent part is summed on the grid without a tail, so its count moves as ν_max⁻³, with
  ν_max the grid's largest frequency. On H2/STO-3G from `'H'` its trace moves by 1e-11 at β = 80/Ha where the
  cycle-1 line's moves by +0.019. From `'HF'` at 20 Ha it moves by −1.4e-5 electrons on H2/6-31G and −6.0e-5
  on He/cc-pVDZ, and at the default 80 Ha by −2.1e-7 and −8.2e-7, where the converged line's moves by +1.8e-4
  and +1.3e-4. The line's own density has a cut of the same kind (He/cc-pVDZ: +6.6e-5 at 20 Ha). With the
  two-electron integrals scaled as v → λv, the linearized density differs from the line's at second order in
  Σ^(n−1) − Σ^(0), that is at λ² from `'H'` and λ⁴ from `'HF'`, so cycle 2 changes at λ³ from `'H'` and at
  λ⁵ from `'HF'` and keeps its order of exactness. A chemical potential cannot do this: the extra charge sits in
  satellite weight of the empty orbitals below μ, so inside the gap the line's count does not move, and a
  level shift against the fixed Σ^(1) reaches the electron count only at −0.43 Ha. `'linearized'` needs the
  Matsubara backend and `lag=True` (the tangent of the linearized density is not written), and
  `CycleHistory.hartree_lines[n]` holds each Hartree term's source (and `CycleHistory.hartree` and `.lag` the
  run's options). At cycle 2 the two runs differ only in the static Hartree term, which nothing else in the
  cycle sees, so `schemes.other_hartree(alg, hist)` turns a two-cycle run into the run with the other source,
  both ways, at the cost of one Hartree term and one Dyson line (equal to the second run to 5e-15). It
  refuses a run of other than two cycles and one with `lag=False`, whose vertex holds the Hartree term of
  G^(1).
- `screening`: the line whose density response builds SG-Γ/W's screening W^(n). `'line'` (the default) takes
  P^(n) = −i G^(n−1) G^(n−1) Γ^(n), the response of the Dyson line. Its electron number responds from second
  order in ΔΣ = Σ^(n−1) − Σ^(0) on, so a source induces a net charge there (see the properties below).
  `'linearized'` takes P_lin^(n), the density response of the linearized line G^(0) + G^(0) ΔΣ G^(0), the line
  `hartree='linearized'` takes its density from (`backend.linearized_polarizability`). Since Γ^(n) is the
  start's vertex plus the tangent of ΔΣ along the map, P_lin^(n) = G^(0) Γ^(n) G^(0) + (G^(0) ΔΣ G^(0)) Γ^(1)
  G^(0) + G^(0) Γ^(1) (G^(0) ΔΣ G^(0)), summed over the frequencies (the static part of ΔΣ exactly on the start's
  levels, its frequency-dependent part on the fermion grid), with the first-order terms taken through the
  vertex's lag factor. It equals P^(n) through first order in ΔΣ and conserves charge where ΔΣ is Φ-derivable
  in G^(0) (cycle 2 from `'H'`): the net charge of the screening's response, over the largest density the
  start's bubble induces, falls from 3.65e-5 to 1.66e-6 on H2/STO-3G at λ = 0.1, β = 40/Ha and a box of 32
  (the rest is the box's cut), and from `'HF'` it stays at 2.35e-6. At full coupling (H2/STO-3G, β = 40/Ha) the
  Dyson line's leak from `'H'` is 9.6e-3 at boxes of 8, 16 and 32, and the linearized line's falls with the box,
  5.9e-3, 8.4e-4 and 1.2e-4, the box's cut. From `'HF'` the two screenings leak alike, 5.9e-3 at a box of 8 and
  1.3e-3 to 1.5e-3 at 16 and 32, where the leak no longer falls: the linearized line's electron number responds
  at first order there, since the cycle-1 self-energy from `'HF'` (Σ_TDHF@L_TDHF) is not Φ-derivable, so the
  option repairs nothing from `'HF'`. P_lin − P^(2) scales as λ² from `'H'` and λ⁴ from `'HF'`, so Σ^(2) changes at λ⁴ and λ⁶, beyond
  cycle 2's exact orders. The self-energy keeps the Dyson line and the vertex, and
  `CycleHistory.screening` holds the option. SG-Γ/W with `lag=True` only, on the Matsubara backend: SG-I/L
  builds no screening of its own, the cycle-based schemes build theirs inside the level functional at
  G^(n−1), where the response of the linearized line is not written, and a run with `lag=False` is the check
  that SG-Γ/W without its lag equals SG-I/L, which the option would break. The derivation is in the charge
  repair note of 2026-11-27.
- `targets`: start orbitals, distinct, at least one. SG-I/L with two cycles on the Matsubara backend then makes
  cycle 2 in these columns alone (see Target columns under The Matsubara backend): Σ^(2) holds them and NaN in the
  other columns, `CycleHistory.targets` the sorted targets and `lines[2]` None. Refused for the other schemes and
  cycle counts (ValueError) and on a backend without `takes_targets` (TypeError).

`zero_d.ZeroDBackend(loop_weight=1, coupling=0, order=8, eps_order=1)`:
- `loop_weight`: ℓ,
- `coupling`: the point y_0 of the expansion, 0 for exact power series,
- `order`: the truncation in y, which at a finite coupling must be at least the number of
  derivatives along the map (cycles − 1 for the SG schemes),
- `eps_order`: the order of the fixed-form variable ε, at least the number of cycles of a
  cycle-based scheme and at least 1.

`matsubara.backend.MatsubaraBackend(system, start, numerics=None, w_order='4,1', n_workers=None)`:
- `system`: a `systems.System` (`hubbard_dimer(t, U, eps, nelec, spin_adapted=False)`,
  `from_pyscf(mf, spin_adapted=False, ncore=0, irreps=True)`, `spin_orbital(h, factors, nelec, reference=None,
  irreps=None)`, `spatial(h, factors, nelec, reference=None, irreps=None)`). `irreps=True` carries the orbitals' irreps
  where pyscf ran with symmetry, and `irreps` of `spin_orbital` and `spatial` are the spatial orbitals' (cost lever 4,
  see The Matsubara backend). `from_pyscf` keeps the mean field as the system's
  `Reference`, its occupied density and, for a closed-shell RHF, its levels, which the start uses (see the
  Matsubara backend above). `ncore` > 0 freezes the ncore lowest orbitals at the mean field's density: the
  system is the active space of every orbital above them, with the core's Hartree–Fock potential in its
  one-body part (pyscf's CASCI effective Hamiltonian), the same Hamiltonian on which `GW.fci_vertex_split`
  computes its exact ionization energies, so that the cycles and that panel compare on one active space.
  `System.spin` is 1 for spin orbitals and 2 for a closed shell in spatial orbitals (spin adaptation, an
  even electron count). Every source of the cycles is a charge density, so for a closed shell every object
  of the cycles is the same for both spins, the singlet channel. The spatial form holds one spin block and
  puts a factor 2 on every closed fermion loop: the Hartree term (Σ_H, the Hartree part of a static kernel
  and its tangent) and the polarizability (and its tangent). It reproduces the spin-orbital runs of every
  scheme to 1.3e-12 and runs 6 to 7 times faster (He/cc-pVDZ: SG schemes 2 s and 7 s from `'H'` and `'HF'`
  against 13 s and 48 s, cycle-based Γ/W 26 s and 47 s, at β = 20/Ha and n_fermion = m_boson = 32,
  n_vertex = 8, m_vertex = 4),
- `start`: `'H'` or `'HF'`,
- `numerics`: a `Numerics`, whose `hedin` section gives `beta` (1/Hartree, None for `beta_gap` over the
  start's gap, `beta_gap` being `HEDIN_BETA_GAP` = 56 by default, so that the distance to T = 0, of order
  exp(−β·gap/2), is 7e-13), the grids as energies, their counts following from β: `nu_cutoff` (Ha,
  `HEDIN_NU_CUTOFF` = 80, the one-particle grid, n_fermion the least with (2 n_fermion + 1)π/β ≥ it),
  `omega_cutoff` (Ha, `HEDIN_OMEGA_CUTOFF` = 15, the boson grid, m_boson the least with 2π m_boson/β ≥ it)
  and `box_gap` (`HEDIN_BOX_GAP` = 1.8, the vertex box, whose transfers reach that many times the start's
  gap: m_vertex = n_vertex = round(β·box_gap·gap/2π), 16 at the default β), or `box_span` (None by default),
  which sets the box to that many times the span of the start's levels (its highest level minus its lowest)
  in place of `box_gap`. m_boson is kept at `boson_box_ratio` times m_vertex at least (`HEDIN_BOSON_BOX_RATIO` = 8
  by default, since on H2 the routes' identities lose a factor 10 when the box is a quarter of the boson grid. For
  the quasiparticles 4 is the floor measured: it moved those of cycle 2 by at most 1.4 meV on He/cc-pVDZ and 0.5
  meV on Ne/6-31G at half the time, while the 15 Ha cutoff alone moved Ne's HOMO−1 by 15 meV. On the IP panel,
  the HOMO and HOMO−1 of 26 labels, it moved the cycle-2 IPs counting at both ratios by a median 0.12 and 0.13
  meV and at most 4.1 and 2.5 meV (SG-I/L, SG-Γ/W), and changed the verdict of `hedin_qp_unstable` on 3 and 2 of
  the 49 rows, against 4 and 8 between two commits at the panel's own grid), and n_fermion at n_vertex at least.
  `n_fermion`, `n_vertex`, `m_boson` and `m_vertex` given as
  counts override the cutoffs and are taken as given, so the two rules then hold only between the counts
  that follow the cutoffs, and a box from `box_gap` or `box_span` that does not fit an explicit grid is
  refused (`Grids.from_section` also refuses `box_span` without the span, which the backend always gives). Keep
  n_vertex ≥ m_vertex when setting the box (mirroring a vertex shears its box by up to m_vertex, and a box
  narrower in ν than in Ω breaks the symmetry of P^(2)). Then `bse_tol` and `bse_max_iter` (the GMRES of a
  kernel at fixed form, 1e-10 relative in at most 300 inner iterations, in restart cycles of
  `HEDIN_BSE_RESTART` = 60), `scf_tol` and `scf_max_iter` (the start's SCF), `qp_pade_points` (the
  Matsubara points of the quasiparticle continuation, `HEDIN_QP_PADE_POINTS` = 64, for either fit),
  `qp_continuation` (its fit, `HEDIN_QP_CONTINUATION` = `'aaa'`, the AAA rational fit, or `'pade'`, the
  Thiele–Padé fit of the results before 2026-12-08, see Quasiparticle energies), and `factor_cut` (None,
  every factor, by default). A fraction in (0, 1) keeps, for every response (the kernels, the polarizabilities
  and the screening, the vertex's sources and every tangent), the factors whose eigenvalue of the integrals'
  (pq),(rs) matrix is above it times the largest (`backend.leading_factors`, the best approximation of that
  rank), while the start line and the values of the Hartree and exchange self-energies keep every factor
  (`Context.B_hf`). The responses carry the cost, as N_aux² per transfer. On the panel's active spaces
  (6-31G, frozen core) 1e-4 keeps 53 of 77 factors on H2O, 66 of 104 on NH3 and 65 of 126 on LiF, and 1e-6
  keeps 70, 89 and 92. Cut everywhere, start included, the factors at 1e-4 would move the HF start's levels by
  up to 4.8 meV (Ne/6-31G's 2s, He/cc-pVDZ's 1s), at 1e-6 by at most 0.08 meV, so the cut leaves the mean field
  alone. On He/cc-pVDZ (14 of 15 factors at 1e-4) it moves the cycle-2 HOMO of SG-Γ/W by +0.34 meV and the
  LUMO by +0.05 meV, and 1e-6 moves nothing. The cut leaves the identities of the two routes as they are, and
  the tangent of a Hartree or exchange term is that of its value on the cut factors, so finite differences of
  the values test the tangents only without a cut. `closed_boson_sums` (`HEDIN_CLOSED_BOSON_SUMS` = False):
  True sums a run's final self-energy sums' tail and its self-energy tangents' boson sums on the start line over
  every integer transfer (cost lever 2, see The Matsubara backend), which wants m_boson ≥ 2 m_vertex + Λ/π (Λ =
  β times twice the span of the start's levels). Left out of the numerics' identity at False, so records of the
  code before it keep their identity. `weighted_pairs` (`HEDIN_WEIGHTED_PAIRS` = False): True solves the static
  vertex BSE on the start line in the pairs whose weight exceeds `HEDIN_PAIR_WEIGHT_CUT` = 1e-12 of the largest
  (see Weighted pairs under The Matsubara backend), also left out of the identity at False. The cutoffs aim at
  about 10 meV in the self-energy at full
  coupling. Measured in milestone 3 on dΣ_pp(iν_0), the change of the HOMO's and LUMO's self-energy at the
  lowest Matsubara frequency, cycles 1 and 2 of both SG schemes, on H2/STO-3G, H2/6-31G, He/cc-pVDZ and
  H2O/STO-3G (spatial orbitals, the default β, each scan against its limit from a power-law tail):
  - the one-particle grid moves only cycle 2, as its cutoff^(−2.7 to −3): by 10 meV at 10 Ha on He/cc-pVDZ
    from `'HF'` and by 1.6 meV at 20 Ha, at almost no cost. The quasiparticle energies of cycle 2 move more:
    on He/cc-pVDZ with a 2 Ha box by 13 and 33 meV (HOMO and LUMO) from 20 Ha to the limit, by 0.14 meV from
    40 Ha and by 0.015 meV from 80 Ha, at the same run time (H2/6-31G: 0.28, 0.03 and 0.003 meV, 20 % slower at
    80 Ha than at 20), so the default is 80 Ha,
  - the boson grid converges as its cutoff⁻³, and 15 Ha leaves under 0.5 meV on the two H2 molecules, 5 to
    6 meV on He/cc-pVDZ and about 3 meV on H2O/STO-3G (its tail slowed by the core),
  - the box decides cycle 2 and misses the target. At 1.8 times the gap it leaves about 20 meV on H2/STO-3G
    from `'HF'` and 35 to 110 meV on He/cc-pVDZ, H2/6-31G and H2O/STO-3G (H2O moves by 28 meV from a 2 to a
    3 Ha box). The transfer tail is not the cause: without it cycle 2 of H2/6-31G moves by 2.5 and 0.8 meV
    at 4 and 8 transfers, while doubling the box moves it by 38 and 22 meV. Most likely the vertex reaches
    its 1/Ω decay, which the tail assumes, only beyond about twice the span of the levels (H2/STO-3G, span
    1.25 Ha, converges as the box^(−2.5) from about 3 Ha). Milestone 4 measured it on the quasiparticles of
    the FCI split's frozen-core active spaces (ADA, 2026-11-30, cycle 2 of both SG schemes from `'HF'` at
    β = 30 over the gap, against each molecule's largest box, 12 Ha on He, Ne and Ar and 4 Ha on HCl and HF).
    At the default box (1.8 times the gap, 1.88 after rounding to whole transfers) cycle 2 moves by 2 to
    21 meV on the stable rows of He/cc-pVDZ, Ne/6-31G and Ar/6-31G (up to 179 meV on rows flagged unstable),
    by 47 meV on HCl/6-31G's HOMO and by 136 to 153 meV on HF/6-31G's (both stable), and the scan's 2 Ha
    boxes, 0.84 times the gap on He and Ne, move it by 90 to 165 and 167 to 537 meV. About twice the span of
    the start's levels brings most rows within about 10 meV: He within 2.5 to 4.4 meV at 8.2 Ha (2.4 times
    its span of 3.4 Ha), Ne within 4 to 10 meV at 8.1 Ha (2.1 times its span of 3.9 Ha) and Ar's HOMO within
    4 meV at 4.1 Ha (2.0 times its span of 2.0 Ha), while Ar's HOMO−1 is still about 21 meV off there. Small
    boxes also leave most quasiparticles flagged `'hedin_qp_unstable'`, converged ones rarely. The
    convergence is not a clean power law (SG-Γ/W's Ar HOMO−1 moved by 21 meV from 4 to 8 Ha against 6 meV from
    2 to 4, while SG-I/L's moved by 150 and then 22 meV), so the box is not extrapolated. The IP benchmark runs
    β = 30 over the gap, a box of about twice the span and `factor_cut=1e-4` (see there for how its runs set
    them): the cut moved stable quasiparticles by under 2 meV against 1e-6, and β = 30 over the gap halves
    every count against 56 (on He, Ne and Ar the benchmark also runs 56 at nearly the same box). The default
    stays at 1.8 times the gap for the tests: twice the span cost both SG schemes 2.3 to 15.2 hours on 14
    forked workers on the panel's 16-orbital ionic active spaces (about 1 to 8 node-hours each).

  The counts grow with β, so a small start gap makes every cutoff expensive (H2/6-31G from
  `'H'`: β = 166, n_fermion = 2111 and m_boson = 396). A `Grids` is read as a `hedin` section with
  those counts and every other setting at its default. The tangent engine's working set follows
  `numerics.layout.tile_gb` (0.25 GB when it is None).
- `w_order`: `'4,1'` (the default) reads Σ_xc with W(4,1), `'1,4'` with the printed W(1,4).
- `n_workers`: workers over the transfers of the vertex box (`MatsubaraBackend.transfer_workers`), forked
  processes where the platform forks and threads elsewhere. None takes `OMP_NUM_THREADS`, and 1 where it is unset,
  so a run that sets neither is serial. Never more than the CPUs this thread may run on or the transfers
  (`threads.resolve_workers`), nor than the job's memory holds at one transfer per worker (a request the memory
  cuts warns). Every number is the same bitwise at any count where BLAS runs at one thread (the workers hold it, a
  serial run keeps the BLAS threads it is given). Each worker holds its own transfer's tangent arrays, one block of
  boson frequencies. Inside `mpi_grid.distributed(comm)` each rank has workers of its own over its share of the
  transfers.

The helpers:
- `zero_d.counts(scheme, start, cycles, order=8, loop_weight=1)`: the counts at v^1 .. v^order,
- `zero_d.kappa_series(scheme, start, cycles, order=8, loop_weight=1, lag=True)`: the coefficients of
  κ^(n) at y^0 .. y^order,
- `zero_d.kappa_at(scheme, start, coupling, cycles, loop_weight=1, lag=True)`: κ^(n) at a coupling.

`counts` and `kappa_series` take `order` from the caller and choose `eps_order` from the cycles.
`kappa_at` chooses both. The counts need an integer ℓ. At a finite coupling a `decimal.Decimal` works
to the precision of its context, and a `fractions.Fraction` is exact but slow beyond four cycles. The
two number types do not mix.

## Results and refusals

`run_cycles` returns a `CycleHistory` with `lines[n]` = G^(n) and `sigmas[n]` = Σ^(n) for
n = 0 .. cycles. For SG-Γ/W it also holds `vertices[n]` = Γ^(n) and `screened[n]` = W^(n) from cycle 2
on, and `legs` = G^(0) Γ^(1) G^(0). For SG-I/L it holds `l1` = L^(1). It refuses, before any work, an
unknown scheme or start, a cycle count that is not a positive integer, `lag=False` outside SG-Γ/W, and
a backend that lacks an operation, an unknown `hartree`, `hartree='linearized'` with `lag=False`,
`hartree='linearized'` on a backend without `linearized_line` (a TypeError), an unknown `screening`,
`screening='linearized'` outside SG-Γ/W or with `lag=False`, `screening='linearized'` beyond cycle 2 and
`hartree='linearized'` beyond cycle 2 in the SG schemes (whose cycle 3 would differentiate the linearized line or
polarizability along the map, which the cycle-based schemes' kernels, at a copy of the line, never reach), and
`screening='linearized'` on a backend without `linearized_polarizability` (a TypeError). The helpers refuse the same,
and a non-integer ℓ or an order below 1 for the counts, before any cycle. The 0-D backend refuses a sum
of objects that carry different powers of G^(0) and a jet too short for the derivatives asked of it. A
`System` refuses a spin other than the integer 1 or 2, an odd electron count with spin 2, and a reference
density or levels of the wrong shape, symmetry or trace, and `from_pyscf` refuses a density-fitted mean field (`mf.with_df`, whose active space pyscf would build on the
fitted integrals), occupations that do not
match the mean field's orbitals and spin adaptation of an open shell, and an `ncore` that is not a
non-negative integer, that reaches the highest occupied orbital or a core orbital not doubly occupied, that
splits a degenerate level (closer than `QP_DEGENERACY_TOL`), or that comes with a mean field without
occupations. The Matsubara backend refuses an
unknown `w_order`, an `n_workers` that is not None or a positive integer, a `hedin` section (or `Grids`)
with a non-positive or non-finite β, cutoff or count, a `factor_cut` outside (0, 1), a `boson_box_ratio` that is
not a positive whole number, a vertex box outside its grids, fewer than 4 `qp_pade_points` or a `qp_continuation`
other than `'aaa'` and `'pade'`, a `run_cycles` start other than the one it
was built on, and a start without a gap (the Hartree start of a one-electron system, whose level is
degenerate and half filled), and through `check_cycles` the cycles it has no tangents for (any scheme beyond
cycle 3, a `NotImplementedError`), before any cycle. Before a run of two or
more cycles, `run_cycles` calls
`MatsubaraBackend.check_memory`, which refuses a run whose tangent engine would not fit this job's memory
at one transfer at a time: per transfer up to `HEDIN_MEMORY_ARRAYS` = 10 arrays of one block of boson
frequencies, N_aux² N² complex numbers per frequency (measured on Ne/6-31G, 8.3 MB a frequency of the block against
0.86 MB an array), with N_aux the number of Coulomb factors (after `factor_cut`) and N of orbitals, and the
working arrays of the self-energy tangent's sums on the vertex box (`tangents.sigma_working_bytes`: two maps of
2 n_vertex N⁴ complex numbers, and the products of one block of boson frequencies, which the tile bounds unless one
frequency exceeds it, 0.85 GB a transfer on MgO/6-31G at the IP benchmark's box), plus three pair maps of N⁴ per
boson frequency (the start line's, and a line with a frequency-dependent self-energy's map and its part beyond the
model), the self-energy tangent's partial fractions on the start line, which every transfer reads
(`tangents.fraction_bytes`: (4 n_vertex + 2 m_vertex) N⁴ complex numbers, and N² per boson frequency for each pair of
start levels that keeps the direct product, since 2026-12-14, with one block of their build, at most the tile,
`tangents.fraction_build_bytes`, since 2026-12-17), and a tangent's part on the vertex box twice ((2
m_vertex + 1) N_aux 2 n_vertex N² complex numbers), against the job's SLURM share, else `HEDIN_MAX_MEMORY_MB` = 4000.
A run of three cycles adds to each transfer the second-order tangents' arrays (`second_order.second_order_bytes`) and,
for the cycle-based schemes, the inner BSE's (`MatsubaraBackend._inner_gmres_bytes`), and a refused run leaves the
model as it was (until milestone 5's review it kept the refused count). The refusal names the three parts, and
suggests a smaller tile only where the fixed parts leave room for one transfer at blocks of one frequency. More
workers are taken only as far as that memory holds them, and a request the memory cuts warns. At the default tile a
transfer's tangent arrays take at most about 2.7 GB (2.5 GiB), unless one boson frequency's array alone exceeds the
tile (N_aux N above 4096, 8.3 GB a transfer at N = 40 and N_aux = 180). The whole boson grid at once (before
2026-11-30) took 231 GB a transfer on MgO/6-31G at a box of twice its level span. A start whose SCF does not converge
raises.

`CycleHistory.numerical_flags` holds the named flags raised during the run and those the backend raised as
it was built (its `numerical_flags`): the start's `'hedin_start_off_reference'` (`HedinStartWarning`), when
the HF start's levels miss those of the closed-shell RHF the system was built from by more than
`HEDIN_START_REFERENCE_TOL` = 1e-4 Ha. The Matsubara backend raises
`'hedin_bse_not_converged'` (`HedinBSEWarning`) when the GMRES of a kernel at fixed form stops above
`bse_tol`, and keeps its last iterate. It raises `'hedin_line_near_mu'` (`HedinThermalWarning`) when a
cycle's line has a model level so near the chemical potential that β leaves it occupied by more than
`HEDIN_THERMAL_TOL` = 1e-6 and more than `HEDIN_THERMAL_FACTOR` = 10 times the start's nearest level: the
cycles can bring a level nearer μ than the start has it (H2/STO-3G from `'H'`: the cycle-1 line's lowest
empty level 0.197 Ha from μ against the start's 0.378, occupied by 0.019 at β = 20 and 4.6e-7 at the
default 74), and a larger β removes it. The 0-D backend raises none. `line_flags[n]` and `sigma_flags[n]` hold
cycle n's own entries, those of its Hartree source and Dyson line and the rest, from which `other_hartree`
rebuilds the flags of the run it returns, with its own Dyson line's in place of the source run's.

`CycleHistory.diagnostics[n]` holds the per-cycle diagnostics of TEST_PLAN section 8 for cycle n, reported
and not asserted, from `MatsubaraBackend.cycle_diagnostics` (the 0-D backend gives empty dicts). Each is the
worst over its grid:
- `excess_charge`: tr ρ(G^(n)) minus the electron count (the Dyson lines need not conserve it, see below),
- `mu_distance`: the distance of the line's model level nearest the chemical potential (the start's for
  n = 0),
- `hartree_charge`: the excess charge of the density cycle n's Hartree term is built on, G^(n−1) or with
  `hartree='linearized'` its linearized density (n ≥ 1),
- `sigma_change`: max |Σ^(n) − Σ^(n−1)| (n ≥ 1),
- `dyson_min`: the smallest singular value of 1 − G^(0)(Σ^(n) − Σ^(0)), how close the cycle's Dyson equation
  comes to singular (n ≥ 1),
- `screening_min`: the smallest |eigenvalue| of 1 − P^(n)(Ω), where the run keeps W^(n) (SG-Γ/W from
  cycle 2),
- `hartree_feedback_min`: the smallest |eigenvalue| of 1 + Λ_H, the Hartree-feedback factor that SG-Γ/W's
  vertex inverts (1 at cycle 2 with the lag, where Λ_H vanishes). TEST_PLAN's chain-rule factor, the smallest
  eigenvalue of δG^(n−1)/δG^(0), which vanishes where the map from G^(0) to G^(n−1) folds, is not logged,
- `bubble_charge`: the largest charge tr(G^(n−1) Γ^Q G^(n−1)) that a source Q induces at Ω_m ≠ 0, zero for a
  bubble that conserves charge (SG-Γ/W from cycle 2), and with `screening='linearized'` that of the linearized
  line's response,
- `start_bse_min` (n = 0): the smallest |eigenvalue| of 1 − K χ(0) for the start's I/L and Γ/W BSEs, formed
  densely up to `HEDIN_DIAGNOSTICS_MAX_N` = 40 orbitals, over every spin channel in spin orbitals and in the
  singlet channel in spatial orbitals,
- `start_bse_min_triplet` (n = 0, spatial orbitals): the same in the triplet channel, where the Hartree term
  drops out (the smaller of the two is the spin-orbital value).
The BSE of a kernel at fixed form is solved by GMRES, and its spectrum is not formed.

## Checked in `tests/test_hedin_cycles_zero_d.py`

Against `tests/data/hedin_cycles_reference_values.json` (the theory repository's reference values,
from its own 0-D module at 40 digits) and the independent closed-form maps of
`tests/hedin_zero_d_oracle.py`:
1. every count at ℓ = 1, v^1 to v^8, cycles 1 to 5, both starts, all four schemes, and the exact series,
2. the counts as polynomials in ℓ, v^1 to v^6, cycles 1 to 3, from runs at ℓ = 0 to 8,
3. κ^(n) of the loop and of the oracle at two couplings of each exact model, cycles 1 to 6, to 1e-12
   relative (both agree to 1e-24 at 50 digits), the relative error of G to its six printed digits, the
   reference's own columns and exact models (the boson's closed form through scipy's `erfcx`), and
   the loop against the oracle exactly in fractions at the coupling −1/10,
4. the two double-counting traps (241 and 27, read from the reference file),
5. the 0-D part of the test plan's Tier 1: cycle-based Γ/W = cycle-based I/L, SG-Γ/W without its lag
   = SG-I/L, the SG identities against the BSE with the kernel along the map (for SG-I/L both L^(n)
   and the Σ^(n) closed on it, for SG-Γ/W the vertex Γ^(n)), cycle 1 the same in every scheme with its
   closed form at ℓ = −2, 1 and 3, and the cycle-2 difference of the SG schemes,
6. the exactness orders and the order of the counts,
7. the refusals.

The whole file runs in 0.6 s as a script and in about 2 s under pytest.

## Checked in the Matsubara tests

`tests/test_hedin_cycles_matsubara.py` (fast, 22 s): cycle 1 against the house pole sums of
`BSE.second_order_qp.cycle_self_energy` (G0W0 on the Hartree levels, GW with the TDHF vertex and screening
on the HF levels) for the dimer and H2/STO-3G, on the diagonal of Σ (on these systems the off-diagonal
elements vanish by symmetry), converging as the cube of the grids, cycle 1 the same in all four schemes
(to 2e-15), the refusals, the tangents along the map against finite differences (to 1e-9) and gauge
covariance (to 1e-16), the SG cycle-2 difference (in either reading of W) and the lag identity from both
starts (with W(4,1), and the printed W(1,4) breaking it wherever P^(2) is not symmetric), the kernels at
fixed form against finite differences (to 2e-9), cycle-based Γ/W equal to cycle-based I/L at cycle 2,
`w_order` changing neither the cycle-1 tangents nor the kernels at fixed form, the `hedin` section (`box_span`
on He/cc-pVDZ too, whose span of 3.44 Ha is not its gap of 2.31 Ha, and `boson_box_ratio` 4 with its refusals) and the flag, the triangles at Ω ≠ 0 on the cycle-1 line against brute-force sums (to 1e-9, limited by
the brute force's window), and the start from the reference mean field (N2/STO-3G's HF start equal to the
RHF's levels to 8e-14 Ha in both spin forms, where the core Hamiltonian's aufbau density leads the same SCF to
a symmetry-broken solution, and a reference with wrong levels raising `'hedin_start_off_reference'` in the
backend and the history). The refusals include a non-positive, non-finite or missing cutoff, a box from
`box_gap` that does not fit an explicit grid, and the memory pre-flight (two cycles refused in a 2 MB
allocation, cycle 1 run).

`tests/test_hedin_cycles_h2.py` (fast, 14 s): the same Tier-1 checks on H2/STO-3G, the lag identity from
both starts included, whose Coulomb factors are not diagonal in one basis, so that the tails of the boson
sums do not cancel as on the dimer.

`tests/test_hedin_cycles_explicit_bse.py` (fast, 11 s): the SG shortcuts against the BSEs with the kernel
along the map, K^(2) = (δΣ^(1)/δG^(0)) J^(−1), with J the map of a start-line direction to the cycle-1
line, solved on the dimer by GMRES with a GMRES for J^(−1) inside every kernel application. On the I/L
route (7e-14) this reduces exactly at cycle 2 to the start's BSE in the form the tangents apply it, so it
checks the start's L^(1) and the solver. The Γ/W vertex of SG-Γ/W without its lag (1.3e-13) does not
reduce: J, the Hartree response Λ_H and the factor (1 + Λ_H)^(−1) all enter. On H2/STO-3G the reduced I/L
form holds at the L^(1) of the pair-space solve (5e-16).

`tests/test_hedin_cycles_dimer.py` (fast, 21 s) and `tests/test_hedin_cycles_dimer_full.py` (slow, about 4
minutes, on ADA): exactness against exact diagonalization on the half-filled dimer (the dimer report is
AutomaticEquationGenerator's notes/rw_branch_test_data/dimer/convergence/REPORT.md), whose exact
self-energy on its Hartree line is purely second order, (U²/4)/(iν − 3t) in the bonding orbital. The
error of [G^(n)]^(−1) in the bonding orbital at the four lowest frequencies (β = 20/t, U = 0.1 and 0.05):

| scheme | from `'H'` | from `'HF'` |
|---|---|---|
| cycle 1 | 0.069 U², slope 1.86 | 0.033 U³, slope 2.97 |
| SG-I/L, cycle 2 | 0.049 U⁴, slope 3.90 | 0.0110 U⁴, slope 3.89 |
| SG-Γ/W, cycle 2 | 0.054 U³, slope 2.81 | 0.0301 U⁴, slope 3.90 |
| cycle-based Γ/W, cycle 2 | 0.026 U³, slope 2.79 | 0.021 U⁴, slope 3.92 |

The slopes carry each scheme's next order (SG-I/L from `'H'` has a U⁵ term of about −0.06 U⁵) and two remainders
of the grids, which the coefficient fits of `tests/coupling_orders.py` separate in the `'HF'` rows (2026-12-08, seven
U from 0.15 to 0.025). The boson grid's U², at most 6e-9 at U = 0.05, bends those slopes by 0.02 to 0.12 (at
m_boson = 512 they read 3.95 and 3.92 at half filling), and the transfer box's U³, at most 1e-9, moves them by under
0.02. SG-Γ/W
from `'H'`, both SG schemes from `'HF'` and the dimer report's own cycle-based kernel K[G^(1), W[h]] (W
from the start line, built in the test from the algebra) agree with the report's large box to 2 %. SG-I/L
from `'H'` gives 0.049 U⁴ where the report has 0.034 U⁴. Here it is converged in every cutoff and at
β = 20/t and 40/t, while the report's value halved between its two boxes and sums the vertex without a
tail. Off half filling (site energies 0 and 0.4t) the SG schemes are exact through each cycle's order
(slopes 1.89, 3.50 and 2.87 from `'H'`, 2.98, 3.91 and 3.94 from `'HF'`). SG-I/L's extra order is special
to half filling: here it keeps a small U³ term. The dimer file also runs cycle 2 past the instabilities:
every scheme just past the RHF crossing (U = 2.0002t, with the largest eigenvalue of K χ(0) asserted below
1 at 2.0t and above it there) and at 3t from `'HF'`, every scheme at 8t and both SG schemes at 16t from
`'H'`. The slow file also asserts that no GMRES stopped short.

`tests/test_hedin_cycles_tier2.py` (fast, 38 s, in spatial orbitals): TEST_PLAN's Tier 2 on small
molecules, which needs no reference. The two-electron integrals are scaled, v → λv, the start is rerun at
λ = 0.1, 0.05 and 0.025, and ‖X‖ is the Frobenius norm of X over the four lowest frequencies and all
orbitals of the run (the spatial orbitals of one spin block, 1/√2 of the spin-orbital norm) (the largest element is not smooth in λ once the element that holds it changes). Then
‖Σ^(n) − Σ^(n−1)‖ must scale as λ^n from `'H'` and as λ^(n+1) from `'HF'` (n = 1, 2), and cycle 2 of two
schemes must differ as λ³ from `'H'` and as λ⁴ from `'HF'`, where the 0-D counts of every scheme agree with
the exact ones through v² and v³. The two cycle-based schemes are equal at cycle 2 and are not paired.
With s₁ the slope of log ‖X‖ against log λ between 0.1 and 0.05 and s₂ the slope between 0.05 and 0.025,
the extrapolated slope 2s₂ − s₁ removes the next order, and the successive cycles are read from it (within
0.01 on H2/STO-3G and H2/6-31G). The scheme differences are read from s₂ alone, with a bar that still
separates their power from the one below. The boson grid's cut enters the `'HF'` differences one order early,
and from `'H'` SG-I/L against the cycle-based schemes nears λ³ slowly (s₁ = 2.84, s₂ = 2.71, 2s₂ − s₁ = 2.59).
Its slope between neighbouring λ falls to 2.68 and rises again to 2.86 between λ = 0.0175 and 0.0125, and the
coefficient fits find no λ² part above 1 % of it: fitted element by element from λ² on λ = 0.075 to 0.0125
(m_boson = 32), it reads the order, with c₂ at 0.13 % of the difference at λ = 0.0125 and 3.7 standard errors. On
those λ its norm is Kλ³(1 + aλ + bλ²) within 5e-4, with K = 1.29e-2, a = −9.9 and b = 57, and a λ² term fitted beside
these
three takes −0.45 % of the fitted norm at λ = 0.0125, a sign that a norm's lowest order cannot have. Over all eleven
couplings from 0.15 that norm fit misses by up to 2 % and its λ² term takes +6.2 %, and on the seven couplings from
0.15 the element fit reads 'unresolved' (c₂ at 1.1 % and 4 standard errors).
The measured s₂ run from 2.71 to 2.96 from `'H'` and from 3.93 to 4.01 from `'HF'`. The grids are β = 20 / Ha,
n_fermion = 32, a vertex box of 8 by 4 and m_boson = 64, or 128 on He/cc-pVDZ. There the `'HF'` difference of the
SG schemes carries the boson grid's λ³ cut, which falls 9.8 and 8.7 times from m_boson = 32 to 64 and 128 and holds
27 %, 3.6 % and 0.4 % of the difference at λ = 0.025, by the coefficient fits of `tests/coupling_orders.py`
(2026-12-08). At 128 the fit reads λ⁴ (s₂ = 3.98), and the row is asserted. At m_boson = 32 it was reported
(slopes 3.93 and 3.88) and blamed on the transfer box, from an ADA scan that grew m_boson with the box. On
H2/6-31G the same cut holds 1.6 % at m_boson = 32 and 0.2 % at 64. On ADA the cycle-based schemes on H2/6-31G and
He/cc-pVDZ follow the same orders (largest element: successive cycles within 0.01, differences extrapolated to 2.96 to
3.01 and 4.00 to 4.03). Cycle 3 of the SG schemes on H2/STO-3G (milestone 5) runs at λ = 0.05, 0.025 and 0.0125:
‖Σ^(3) − Σ^(2)‖ scales as λ³ from `'H'` (extrapolated 2.98 for SG-I/L and 3.00 for SG-Γ/W) and as λ⁴ from `'HF'` (4.00
and 4.00), and the two schemes differ at cycle 3 one order above cycle 2, as λ⁴ from `'H'` (s₂ = 3.93) and λ⁵ from
`'HF'` (s₂ = 4.97 at m_boson = 64, where the routes' λ³ cut of the boson grid holds 6.5 % of the difference at λ =
0.0125, against 37 % and s₂ = 4.80 at m_boson = 32, so that the fit from λ³ reads `'lower 3'` on the test's grid. At
m_boson = 128 that fit reads the order, with the cut at 0.7 % and 9 standard errors and s₂ = 4.96). SG-I/L's cycle-3
change from `'H'` carries a large λ⁴ part (about
−4λ relative), so that at cycles 1 and 2's λ it extrapolates to 2.90, and to 2.98 and 2.99 at the smaller pairs. A
vertex box of 32 frequencies in place of 8 leaves it unchanged to three digits. All four schemes ran to cycle 3 at
these λ on ADA (job 1263876 at 7972ca7, the largest element at the four lowest frequencies): every successive cycle
extrapolates to its power (cycle 3 from 2.98 to 3.00 from `'H'` and from 3.99 to 4.00 from `'HF'`), the cycle-based
schemes differ from the SG schemes at cycle 3 one order above cycle 2 (s₂ = 3.92 from `'H'` and 4.95 and 5.00 from
`'HF'`), and the two cycle-based routes differ at cycle 3 by 1.5e-10 to 1.6e-12 as λ³ (s₂ = 3.12 and 3.17), as they do
at cycle 2, the vertex box's truncation (on the fixed code s₂ = 3.00 and 3.01). The SG pair's cycle-3 difference from
`'HF'` has there, on the largest element, s₁ = 4.76 and s₂ = 4.36, and the same rows on the fixed code (ADA job
1264980 at 18325a8) give the same to two digits (4.77 and 4.36), so the coupling tails were not the cause. The pair is
two parts. The lag's own effect, SG-Γ/W without its lag minus with it, is λ⁵ (extrapolated 5.00 for both norms at
m_vertex = 4 and 8, measured on the workstation). The other part is SG-I/L minus SG-Γ/W without its lag, which the two
routes give equal but for their truncations: it scales as λ³ (9.6e-11 to 1.5e-12 on the largest element at m_vertex =
4), falls 8 times when m_boson doubles to 64 and doubles when m_vertex doubles at m_boson = 32, so it is the boson
grid's cut, met differently by the two routes and growing as the shifted transfers near the grid's edge. At m_boson =
32 and below λ = 0.025 that cut is as large as the λ⁵ part, which is what bent the pair's slope. A vertex box of 16 or
32 fermion frequencies in place of 8 leaves the pair unchanged to three digits. Cycle-based cycle 3 takes 84 to 312 s
there on 7 workers, about 1 s for the SG schemes.

`tests/test_hedin_cycles_two_electrons.py` (slow, 805 s on ADA, job 1274025): two-electron molecules against
exact diagonalization, the dimer's Tier 4 on molecules, in spatial orbitals (the exact problem is set up in
spin orbitals and one spin block taken). The interaction is scaled as in Tier 2, and the
error of a cycle is E^(n) = [G^(n)]^(−1) − [G_exact]^(−1) at the four lowest frequencies, with G_exact the
T = 0 Lehmann G, carried to the system's orbitals (C X Cᵀ with C the start's orbitals, which move with λ).
It must scale as the cycle's first wrong order p: λ² (cycle 1) and λ³ (cycle 2) from `'H'`, λ³ and λ⁴ from
`'HF'`. The file reads p from coefficients (`tests/coupling_orders.py`): E^(n) at seven couplings from 0.15 to
0.025 is fitted element by element as Σ_k c_k λ^k over k = p − 1 to p + 3, and the check passes only on the
verdict `'order'`. No order below p may make more than 1 % of E^(n) at λ = 0.025 (a significant one, above 31.6
standard errors, and stable reads `'lower k'`, any other `'unresolved'`, and both fail, with the floor model's c₀ and
c₁, the same fit over the orders 0 to 4, counted when that model fits better), no order above p may lead, and c_p
must be significant and moved by less than 5 %. The slopes of the Frobenius norm, which the file read until
2026-12-08, missed a λ² part of 11.8 % in
He's cycle 1 from `'HF'` at m_boson = 128 that lay nearly at right angles to its λ³ part over the elements.
That part, and the λ² parts of 2 % to 8 % in eight more rows, are the boson grid's cut: c_2 falls about 8 times per
doubling of m_boson, and at m_boson = 512, the file's grid on every molecule, the order below p makes 0.01 % to
0.21 % (ADA job 1273563). The dynamic part of the cycle-2 vertex is second order, so
the transfer box cuts a λ³ term, the order that cycle 2 from `'HF'` must get right. At the default box
cycle 2 from `'HF'` on H2/STO-3G therefore scales as λ³ (extrapolated slopes 2.84 and 2.94 for the two SG
schemes), and with the error extrapolated to an infinite box from the boxes 24, 36 and 54 (Richardson with
the measured exponent, 2.7) it scales as λ⁴, read from the extrapolated slope over λ = 0.1, 0.05 and 0.025
(4.02 and 4.01). The Richardson step removes only the box's leading part, so the coefficient fits still find a λ³
part of 2.3 % (SG-I/L) and 1.3 % (SG-Γ/W) of that error at λ = 0.025. On the boxes 36, 54 and 81 it falls ten times
(0.23 % and 0.13 %) and the fit reads λ⁴, at about three times the boxes' cost (ADA job 1273663), so the file keeps
the boxes and the slopes. The file checks cycles 1 and 2 from `'H'` and cycle 1 from `'HF'` at the default box (16
transfers) on H2/STO-3G (cycle-based Γ/W included) and H2/6-31G, on a box of 8 at β = 30/Ha on He/cc-pVDZ,
and cycle 2 from `'HF'` on H2/STO-3G on the extrapolated box. With m_boson = 64, He's cycle 1 from `'HF'`
missed its order even by the slopes (extrapolated 2.41 where 3 is due).

`tests/test_hedin_cycles_one_electron.py` (fast, 44 s): H/6-31G and H2+/STO-3G from `'HF'` at
β = 90/Ha, at full coupling (the start's gap closes with the interaction, so these systems are not scaled).
With one electron in the occupied spin orbital o, o can take no second electron, so the exact G has no
element between o and the other spin orbitals and its oo element is the start's single pole. The occupied
row and column of [G^(n)]^(−1) − [G^(0)]^(−1) is then the cycle's self-screening error (zero in the exact
theory, asserted below 1e-12 against exact diagonalization, measured 1.4e-16). Cycle 1 has none: TDHF is
exact for one electron, and the error falls with the boson grid as its cube to a limit below 1 % of its value
at 128 (asserted, measured 8e-4 and 1.5e-4). Cycle 2 has
some, reported: SG-I/L 5.9e-5 (H) and 1.5e-5 (H2+) extrapolated in the box. SG-Γ/W's moves with the box
through its lag, while SG-I/L − SG-Γ/W = −G^(1)(W^(1) − W^(2))Γ^(2) holds on every box (asserted).

`tests/test_hedin_cycles_size_consistency.py` (fast, 11 s): two H2/STO-3G molecules 50 bohr
apart against one, at β = 40/Ha, in the basis of each molecule's own orbitals. Nothing couples the
molecules in [G^(n)]^(−1) (2e-16), and on each molecule the pair gives the single molecule's once the
Hartree potential of the other molecule's density change is taken off: SG-I/L to 3e-9 at every cycle, and
SG-Γ/W at cycles 0 and 1. Two terms are reported (see the properties below): the excess charge of the
Dyson lines, and the 1/R² term of SG-Γ/W's cycle-2 screening.

`tests/test_hedin_cycles_hartree_option.py` (fast, 16 s): `hartree='linearized'` on H2/STO-3G. Its density
holds the electron count (1e-11 against +0.019 for the line), two H2 50 bohr apart give one H2's cycle 2
without correction (2.7e-7 against 3.8e-4), cycle 2 from `'H'` stays exact through v² against exact
diagonalization (on a boson grid of m_boson = 256, where 128 left a λ² cut of 3.4 % of SG-I/L's error at
λ = 0.025 by the coefficients of `tests/coupling_orders.py`, 0.42 % at 256), the option changes cycle 2 at λ³ from
`'H'` and λ⁵ from `'HF'` and cycle 1 not at all,
the refusals, and `other_hartree` against the second run, both ways, for every scheme from both starts (to
5e-15), its numerical flags the second run's (its own Dyson line's: until 2026-12-01 the 8 cases from `'H'` kept the
source run's), with its refusals. On H2/6-31G, where each irrep holds two orbitals and the matrices no longer
commute, the linearized density's change is the derivative of the Dyson line's density along ΔΣ^(1) (3.8e-10 by a
central difference).

`tests/test_hedin_cycles_screening_option.py` (fast, 23 s): `screening='linearized'` on H2: the linearized
line's density response against f(0) + f′(0) of the bubble on the Dyson line with εΔΣ, ε the scale of the
self-energy change (1.0e-10 from `'H'`, 1.5e-12 from `'HF'`), the net charge of the screening's response from
`'H'` falling below a tenth of the Dyson line's at a box of 32, P_lin − P^(2) scaling as λ² and λ⁴ and Σ^(2)
changing at λ⁴ and λ⁶ (extrapolated slopes 1.97, 3.97, 4.00 and 6.00), `other_hartree` keeping the screening, and
the refusals.

`tests/test_hedin_cycles_speedups.py` (fast, 24 s): the contractions as matrix products against einsum, the
cut keeping the leading eigen-directions of the integrals (H2O/6-31G, 77 to 53 factors at 1e-4, to 1e-15), the cut
on the responses only (He/cc-pVDZ: the start's levels and Σ^(0) bitwise those without the cut and no flag,
cycle 1 the same through both routes to 1e-16, and the grid-edge gap of 3.6e-7 between SG-Γ/W without its lag
and SG-I/L moved by 1.8e-9 where the cut moves Σ^(2) by 2.9e-6), the transfers over two workers bitwise the serial
runs at one BLAS thread (SG-Γ/W, SG-I/L and a cycle-based kernel at fixed form on H2/6-31G, as forked processes and,
with fork taken away, as threads), a transfer that raises in a forked worker (a RuntimeError with the worker's
traceback naming the transfers of its range, the BLAS threads restored), `transfer_workers` (1 without
`OMP_NUM_THREADS`, the CPUs this process may run on or the transfers where fewer, and 1 with a warning where the
memory holds one transfer), the refusals (`check_memory`'s naming its three parts and suggesting a smaller tile only
where that can help), the transfers −m filled from +m against the full box to 1e-13 case by case (measured 5.6e-15:
every tangent of SG-Γ/W and SG-I/L from both starts, with w_order '1,4' and in spin orbitals, and 8 or 9 of the 14
or 15 kernel applications of both cycle-based schemes on the dimer), a complex random direction computed in full,
a complex Hermitian one-body part and complex factors refused by the mirror, a transfer built in several blocks of
boson frequencies against one block (2e-16), the memory model's block the engine's own, the eigenbasis
transforms skipped only where a line's eigenvectors are the identity, and the reorderings (`tangents.REORDERINGS`):
cycle 2 with all five against none and each alone against none to 1e-12 (measured 2.0e-15, SG-Γ/W and SG-I/L on
H2/6-31G from both starts, each run taking its reorderings), the partial fractions with degenerate pairs and pairs
1.001 times the gap apart (He/cc-pVDZ at β = 2.79 / Ha, 3.1e-15), the fallbacks bitwise (the cycle-based Γ/W kernel on
the dimer from `'H'`, and the TDHF vertex's tangent along one direction on H2/6-31G), engines made and released in turn
never handed another's triangle, the partial fractions built in blocks of one, seven and all boson frequencies
against each other on random inputs (8.9e-16) and a run's build in the blocks of `tangents.fraction_block_bytes` (two
frequencies where a transfer's products take one, at a tile of 2e-5 GB), and the memory model's partial fractions
with one block of their build, the fractions themselves held exactly by a run without the mirror.
`tests/test_processes.py` (fast, 2 s) holds
the forked workers: the ranges, the children's rows bitwise the serial ones at 1 to 3 workers, a child that fails in
any of three ranges raising in the parent at once, with its traceback and its tasks, and the two still at work killed and
reaped, a child that fails after the others have ended, a child killed by a signal reported so, the children's named
flags reaching the caller's record, and the child of a fork that fails partway killed and reaped.
`tests/test_hedin_cycles_closed_sums.py` (fast, 45 s) holds the closed boson sums (cost lever 2): a pole column's sum
over every integer and the tail's pair sums against digamma sums in mpmath (8.4e-16 and 5.9e-14 of the terms' scale, a
pair of levels split by 0 to 0.1 Ha), Σ^(1) on He/cc-pVDZ at m_boson 56 against the closed forms of cycle 1 (4.8e-13,
1.1e-2 with the switch off) and SG-I/L's Σ^(2) against today's Richardson limit (8.7e-11 at the lowest ten points), the
tangent at the transfer 0 against finite differences with and without them (8.8e-11 and 8.5e-11), the grid check
flagging m_boson = 2 m_vertex with the switch-off run bitwise and step B's nodes on their summands' rows, the held-out
residual flagging SG-Γ/W at n_fermion 40 (2.6e-3, 1.1e-6 at 165), the paths off bitwise (the default and its identity,
`w_order` `'1,4'`, three cycles and a later two-cycle run taking them again), the `'H'` start's window, two workers
bitwise one, the mirrored transfers against the full box (1.3e-14), the memory model's terms with tracemalloc's peak
and step B's nodes in blocks of one position, the HOMO and LUMO at m_boson = 4 m_vertex, and step B's shared nodes (751
positions of the vertex tangent and of its triangle in place of 1220 in SG-Γ/W, W's tangents at S2's 628 nodes, Σ^(2)
within 1.6e-16 of each sum computing its own). It also holds the start past an instability: the sums of the simple and
the double pole off the real axis against digamma sums, the poles found on He (none), on a two-level model with an
imaginary singlet and on the Hubbard dimer with an imaginary ladder, in spatial and in spin orbitals, the tangent at
the transfer 0 on the model against finite differences, both schemes' Σ^(2) against today's Richardson limit with the
poles' columns and without them, and the grid check on the poles. With the poles as near the axis as those of F2, BN and
C2 (1.7 boson spacings) SG-I/L's Σ^(2) does not move with the boson grid (9.9e-14, with real poles alone 1.0e-9), nor does
it with a factor cut (1.6e-13, with the poles of the uncut kernel 1.8e-10), and a target column, the pairs that carry
weight and the blocks of two irreps give the plain run's (2.3e-13 at most). For the HOMO and LUMO it checks cycle 2's Σ^(2) at
the continuation's points against the closed sums at m_boson 112 (9.1e-11 in SG-I/L, 5.1e-6 in SG-Γ/W, the final sums'
tail floor) and that the levels are quasiparticles in both cycles, and it prints their energies' shifts without a bar.
The AAA continuation moves a root by more than Σ moves: on He relative noise of 1e-15 on the fit's 64 values spreads a
root by up to 0.41 meV in cycle 1 and 7.6 meV in cycle 2 (SG-I/L's LUMO), and ADA's Σ^(2), within 4e-14 of the
workstation's, moved that LUMO by 0.6 to 0.8 meV (ADA job 1002757, which failed the bar of 0.5 meV on the roots that
the check held until 2026-12-18). Cycle 2 is not compared with the switch off, since on He today's sums move its HOMO
and LUMO by 1 to 7 meV between m_boson 56 and 896, with negative-weight and instability flags at large m_boson.

`tests/test_hedin_cycles_point_group.py` (fast, 36 s) holds the point group's blocks (cost lever 4): the factors by
pair irrep against `coulomb_factors`' on Ne, H2O and N2 in 6-31G (as many factors, their eigenvalues within 1.4e-15
of the largest, the dropped part between pair irreps 0 to 1.7e-14), Ne's SO3 ids and N2's Dooh ids modulo 10 against
pyscf's D2h labels level by level, the refusals (h or a factor across irreps, irreps at the spin bit, orbitals that
are not orthonormal where pyscf ran with symmetry), integrals that couple irreps by rounding (3.1e-9, the factors of
integrals without the coupling) and by ten times the bar, and orbitals labelled wrongly (`'hedin_irreps_broken'`, no
irreps), the start line by irrep against one eigh (levels 2e-15 Ha, degenerate projectors 2e-14) and its fallback
with the flag, CH4/6-31G at the panel's geometry in Cs (levels of two irreps 5e-6 Ha apart, K still exactly block
diagonal), K exactly zero between Ne's pair blocks (singlet and triplet, also with factor_cut 1e-2), the blocked solve
against the dense one in cycles 1 and 2 (Ne SG-I/L and SG-Γ/W, H2O/STO-3G SG-I/L, N2/STO-3G SG-I/L on an active
space with ncore = 2 and He SG-Γ/W with the closed sums at m_boson 56: Σ^(1) bitwise and Σ^(2) within 2.1e-16, and
H2O/STO-3G in spin orbitals with twelve blocks, the opposite-spin pairs split by their order: Σ^(2) within 1.8e-17),
two workers bitwise one, the diagnostics' keys with and without irreps, and partitions that split a pair irrep or leave
a pair out (`'hedin_pair_blocks_broken'`, the dense solve, bitwise).

`tests/test_hedin_cycles_targets.py` (fast, 30 s) holds the target columns and the weighted pairs, on H2O/STO-3G without
symmetry (the dense solves) and N2/STO-3G in D2h (the pair blocks) at β = 30 over the gap: SG-I/L's cycles 1 and 2 with
the targets (HOMO,) and (HOMO − 1, HOMO, LUMO) against the run without targets (Σ^(1) bitwise, Σ^(2) in the target
columns to 1e-12 of their largest element, measured 1.1e-16 to 3.4e-16, NaN elsewhere, no Dyson line of cycle 2),
through the pair blocks on N2, with the reorderings reduced to `'fixed_point'`, with the pair blocks off and with the
closed boson sums (1.4e-16 to 3.6e-15), and the refusal without `'fixed_point'`. The runs that a check compares share one
system: with frozen orbitals two calls of `from_pyscf` can give an h that differs in its last digit, since pyscf's threads
add their parts of a Fock build in whatever order they end, and the closed sums amplify that to 1.3e-12 on this small
grid. The HOMO's cycle-2 quasiparticle agrees to 1e-4
Ha (measured 1.9e-8 Ha), a bar set by the continuation's amplification of rounding, and an orbital outside the targets
is refused, also when the cycle is given as −1. The Woodbury solves agree with dense ones where the dropped weights are
exact zeros (1.3e-15), and SG-I/L with `weighted_pairs` agrees with the run without to 1e-10 through each branch that
takes the weights, which the check counts by its caller: the dense and the blocked rows of A⁻¹K without targets, the
target rows on both, and the solve with right-hand sides of a vertex tangent along one direction (measured 4.9e-16 to
3.5e-14, 45 of 49 pairs kept on H2O and 90 of 100 on N2). Cycle 1's vertex from the pair weights is bitwise the product
with the line's pair map. The refusals (the other schemes, one or three cycles, bad targets, the zero-dimensional
backend, `other_hartree`, a Dyson line in the engine, tangents in different columns), one orbital given as a Python or
numpy integer, the memory model with targets below the whole model, the four copies of cycle 1's vertex that a run with
targets holds as cycle 2's engine is built, or with `weighted_pairs` its one pair density (counted over the objects the
garbage collector tracks, less those of the other checks' runs), `along_maps` setting the model to its own targets, the
refusal naming its parts and `weighted_pairs`, the measured peak of a run between 0.75 and 1.1 of the model at two tiles,
with every pair, with weighted pairs and with the closed sums (0.91 to 1.01), the diagnostics' keys with targets, and the
responses (cycle 2's density response, excitations and static ratio refused with one, two or all orbitals as targets,
cycle 1's response and the spin responses bitwise those of the run without) complete it.

`tests/test_hedin_cycles_ranks.py` (fast, 36 s) holds one run split over ranks, workers and blocks of memory. SG-I/L
with a target, weighted pairs and the closed sums on H2O/STO-3G over 2, 3 and 9 simulated ranks (more than its 7
transfers), without the closed sums on N2/STO-3G over 2, and SG-Γ/W on H2O over 2 give the run on one rank bitwise on
every rank, though each rank brings orbitals of other signs, every other rank one Coulomb factor fewer, and a β that
differs in its last digits. So do two forked
workers, and over 2 ranks, on H2 and LiH in STO-3G at small grids, the cycle-based schemes, cycle 3 with and without the
lag, targets with every pair, from the start `'H'`, with a factor cut and in spin orbitals, SG-Γ/W with both linearized
options and with the closed sums, and cycle 2's density response, `other_hartree`'s run and a quasiparticle, each read by
every rank. A self-energy that a factor 1 + 1e-13 moves on one rank ends as rank 0's on both, and a factor 1 + 1e-6 is
refused on both, as are a backend built before the ranks' block and a run that one rank's memory cannot hold, after which
the ranks make the next run together. A rank whose factor cut keeps another number of factors, whose system or start has
no irreps or whose closed sums fail their grid's check takes rank 0's, and ranks that hold two molecules are refused. At a
tile that leaves one row orbital and two box frequencies to a block, Σ^(2) agrees to 1.8e-16, and over 2
ranks bitwise. At a tile between, every rank takes two row orbitals at a time, whatever its share of the transfers, and
2 ranks again give the run on one bitwise. The new parts are held against their plain forms: the start's vertex on its pairs against the dense solve
in every way the code reads it (4.8e-16), the kernel's matrix against the kernel applied to every unit pair, the final
sums on the diagonal line against the general ones (1.8e-16, with the same held-out residuals), and the vertex box met
by the line against the box held (5.2e-16, and 2.6e-15 with every transfer computed or its mirror image met on its own).
Four refusals complete it. Errors planted in these parts, in the ranks' agreement and in the joint memory check each made
the test fail.
`tests/test_hedin_cycles_ranks_mpi.py` runs the same three runs on MPI ranks that fork their workers (heavy tier).

`tests/test_hedin_cycles_cycle3.py` (fast, 43 s, milestone 5): stages A to C of cycle 3, its refusals and its
memory model. Stage A, the tangents of objects built on a vertex with a part on the vertex box (cycle 2's Γ^(2) and
X^(2), held fixed). The self-energy of such a vertex (both routes) and its polarizability, with the perturbed line and
the perturbed coupling meeting the box part and the tangents of the box part's tail beyond the box: `Kernel.apply` at
Ω = 0 on the asymmetric dimer's G^(1) against central finite differences for a static and a box direction from both
starts (to 1e-8, measured 3.8e-10 to 4.4e-9, and 2e-3 to 5e-3 with the polarizability's box triangle left out), and
the transfers −m filled from +m against those computed in full (to 1e-13, measured 4.6e-16 to 1.4e-15, the mirror
taken). Stage B, the second-order tangent along the map: `square_weights` against a brute-force sum and
`tail_divided` through the finite sum between two tails (3.2e-13 and 8.1e-13), the square and triangle weights of two
occupied levels 1e-6 Ha apart against a brute-force sum (to 3e-6, measured 5.8e-7, the brute force's own rounding),
the first to third divided differences of f against 60-digit ones over 3000 configurations (to 1e-11 β^k, measured
1.1e-15 β, 3.9e-14 β² and 5.8e-13 β³) and at the cluster series' worst geometry (2.4e-13 β² and 6.2e-12 β³),
`SecondTangents` at O = 0 against fourth-order central differences of cycle 2's `along_map` rerun on a start line
shifted along a complex Hermitian Z (step 2.5e-4), SG-I/L and SG-Γ/W from both starts on the asymmetric dimer and
H2/STO-3G in spatial orbitals (to 1e-8, measured 2.9e-12 to 3.0e-10, falling 16 times per halving of the step), and at
O ≠ 0 the second derivative's symmetry in its two directions and transfers, box and static parts, for both SG schemes
from both starts (to 1e-14, measured 1.7e-16 to 1.0e-15). Stage C, cycle 3 of the SG schemes: the tangent of Σ^(2)
along a static complex Hermitian direction at O = 0, what cycle 3's `along_map` computes, against fourth-order central
differences of cycles 1 and 2 rerun on the shifted start line, with the vertex box covering the fermion grid, for
SG-I/L, SG-Γ/W and SG-Γ/W without its lag (to 1e-9, measured 1.4e-12 to 2.0e-12). Cycle 3's `along_map` with the
transfers −m filled from +m against the one computed in full (to 1e-13, measured 5.3e-16 and 7.5e-16, the mirror
taken). SG-Γ/W without its lag against SG-I/L at cycle 3 from `'H'` (to 1e-4 relative to Σ^(3) − Σ^(0), measured
2.3e-5 at half filling and 3.5e-5 off it, against cycle-3 changes Σ^(3) − Σ^(2) of 2.2e-2 and 2.1e-2 on the same
scale, and 2.2e-16 and 5.4e-7 at cycle 2, where the shifted sums lose the frequencies near the grid's edge). The
refusals of cycle 4, of the SG and of the cycle-based schemes, and of the SG schemes' linearized options at cycle 3,
each by its own message, and `hartree='linearized'` allowed at cycle 3 of the cycle-based schemes. The memory model of
three cycles on H2/6-31G at Tier 2's grids until 2026-12-08 (m_boson = 32): `second_order_bytes` 0.72 GB and the inner
BSE's term 0.49 GB (61 Krylov vectors, 0.33 GB, and the nested blocks), the model's totals 40, 755 and 1248 MB for two
cycles, three SG cycles and three cycle-based cycles, `check_memory` refusing three cycles by them and naming the
second-order part, and a refused run leaving the model at two cycles. The tails where a known range ends at w = 0:
`end_tails`' cases, the one-sided tail weights adding up to the two-sided ones and matching the finite sums between
two ranges (to 1e-10, measured 9.6e-15), and SG-Γ/W from `'HF'` and cycle-based Γ/W from `'H'` at cycle 3 with the
transfer box over the whole boson grid (m_vertex = m_boson = 4 and 2), completing with their diagnostics and a finite
Σ^(3) (they did not before the second-order coupling's range was clamped to hold w = 0). Measured outside the file at
7972ca7: the lag identity at cycle 3 falls as the transfer box grows (2.6e-5 to 1.4e-5 at half filling from `'H'`,
1.7e-4 to 8.2e-5 off it from `'HF'`, for m_vertex = 4 and 8) and at those boxes does not move when the boson grid
doubles off half filling (at m_vertex = 32 it fell from 1.6e-5 to 5.1e-6 when m_boson doubled to 128). Reading Λ at Ω
in place of Ω + O in R7 gives 7.6e-4, and leaving out R7's Hartree feedback 7.7e-3.

`tests/test_hedin_cycles_cycle3_kernels.py` (fast, 40 s, milestone 5, stage D): the cycle-based schemes' kernels of
kernels on the asymmetric dimer's G^(1) at β = 5. `GeneralSecondTangents` at O = 0 against fourth-order central
differences (step 2.5e-4) of K1.apply(Y) on the line shifted along Z, for an inner direction Y with a static and a box
part, the Γ/W route from both starts and the I/L route from `'HF'`, a complex Hermitian static Z and a box Z (to 1e-8,
measured 9.0e-13 to 8.4e-11), and its symmetry in the two directions and transfers with Z = Y at O ≠ 0, box and static
parts, for both routes from `'H'` (to 1e-14, measured 1.8e-16 and 2.1e-16). The cycle-3 kernel K2 at Ω = 0 against
fourth-order central differences of S2 with the BSEs solved to 1e-13, the Γ/W route from both starts along a static Z
and the I/L route from `'HF'` along a box Z (to 1e-9, measured 7.7e-12 to 1.6e-11). The cycle-3 kernel along a real
symmetric direction with the transfers −m filled from +m against the same computed in full, both routes from `'H'`
(to 1e-13, measured 2.5e-15 and 2.4e-15, the mirror taken), and with two forked workers against one, bitwise, with
BLAS at one thread and no worker forking again (skipped below two CPUs). Cycle-based Γ/W against cycle-based I/L at
cycles 2 and 3 on the smallest grids (n_fermion = 4, m_boson = 8, a box of 4 fermion frequencies by 3 transfers: to
1e-4 and 1e-3 relative to Σ^(n) − Σ^(0), measured 3.2e-5 and 2.8e-4), which reads R4 and R5 at every outer transfer,
and `Tangents._shifted_apply` at O = 1 against K1.apply on the direction placed at w + O (equal bitwise).

`tests/test_hedin_cycles_bse2.py` (fast, 53 s, milestone 6): the cycle-2 kernel from `'HF'` against BSE(2)@HF at the
level of the kernel (the section on BSE(2)@HF below). The particle-hole projection of the TDHF part,
δ(Σ_H + Σ_x)/δG, at m = 0, 1, 2 against A(1) − Δ and B(1) (Δ the diagonal of the level differences) on H2/6-31G in
spatial and spin orbitals, singlet and triplet (to 1e-11 of the largest entry, measured 8.0e-13, the HF line
off-diagonal by 5.9e-13 in the system's orbitals, where the pairs are labelled). The projection of δΣ_c^(2)/δG against
`SecondOrderKernel`'s A(2)(±iΩ_m) and B(2) (rule `'v'`) at m = 0, 1, 2, on grids with n_vertex = n_fermion and
m_boson = 2 n_fermion: its largest error falls as n_fermion⁻³ (exponent within 0.3 of 3, measured 2.87 to 2.98), and the
Richardson step from the last two boxes leaves 1.4e-6 and 1.9e-6 of the largest entry on H2/6-31G (singlet, β = 60/Ha,
n_fermion = 64, 128, 256) on the HF line and on a line with its levels moved apart (occupied down 0.05 Ha, empty up
0.1 Ha), 2.2e-6 on H2O/STO-3G with the O 1s frozen (β = 40/Ha, n_fermion = 32, 64, 128) and 1.0e-4 for the triplet
(H2/6-31G in spin orbitals, β = 60/Ha, n_fermion = 32, 64, 128), against bars of 1e-5, 1e-5 and 5e-4, and the
spin-orbital singlet equals the spatial one at n_fermion = 64 and 128 (6.8e-17). Every system the file builds on a
molecule comes from one RHF run, as the pairs are labelled in its orbitals, whose signs two RHF runs need not share: ADA
job 1266733, on two threads, returned one of H2/6-31G's two orbitals that are odd under inversion with the other sign in
a second run, and this comparison missed by 2.8e-2, twice the largest entry. Both cycle-based schemes' cycle-2 kernels
from `'HF'`, δ(Σ_H + S_1)/δG on the I/L route and on the Γ/W route, minus the second-order kernel δ(Σ_HF + Σ_c^(2))/δG
on H2/6-31G at λ = 0.1, 0.05 and 0.025 (System.scaled), at n_fermion = 32 on a boson grid of m_boson = 128:
extrapolated slope 3.00 for both, where λ³ is due (within 0.12). At m_boson = 64 the slopes were the same, while the
boson grid's cut left a λ² part of 5.2 % in the Γ/W route's difference at λ = 0.025 by the coefficients of
`tests/coupling_orders.py` (0.73 % at 128). The two routes differ at λ² by that cut, 1.8e-8 at λ = 0.1 (6.9e-5 of
the second-order part), against 1.3e-7 (5.1e-4) at m_boson = 64.

`tests/test_hedin_cycles_responses.py` (fast, 40 s, milestone 6, stage A): the density responses χ^(n)(iΩ_m) (the
section on density responses below). Cycle 1 of every scheme against the Casida forms of TDHF from `'HF'` and the RPA
from `'H'`, χ_PQ(iΩ) = −4 B_P^T [(A + B) + Ω²(A − B)⁻¹]⁻¹ B_Q with A and B the Casida blocks on the start's levels, at
m = 0 to 5 on H2/STO-3G and H2/6-31G at β = 300/Ha (to 1e-13 of the largest entry, measured 2.3e-16 to 4.2e-15, where
at β = 120/Ha the start from `'H'` of H2/6-31G, its levels 0.17 Ha from the chemical potential, leaves 5.7e-7 by its
intraband terms). SG-I/L's χ^(2) and χ^(3) from the cycles' tangents against the tangent engine's own tangents of the
Dyson lines (to 1e-14, measured 1.9e-16), `other_hartree`'s χ^(2) equal to its run's (bitwise), and the refusals. At
λ = 1 on H2/STO-3G (β = 60/Ha, n_fermion = m_boson = 32) over m = 0 to 3, relative to χ^(2) − χ^(1): SG-Γ/W without its
lag against SG-I/L (4.3e-4 from `'H'` and 1.4e-3 from `'HF'` at a box of 8 by 4, falling to 2.7e-4 and 9.1e-4 at 16 by
8) and cycle-based Γ/W against cycle-based I/L (6.3e-5 and 9.4e-4), below 3e-3, with SG-I/L 0.22 and 0.13 away from
cycle-based I/L. Tier 2 on H2/STO-3G at λ = 0.1, 0.05 and 0.025 over m = 0 to 3 (β = 20/Ha, n_fermion = 32 and
m_boson = 64, where 32 left a λ² cut of 0.84 % in the (HF) difference of SG-I/L and cycle-based Γ/W at λ = 0.025
by the coefficients of `tests/coupling_orders.py`, 0.11 % at 64), χ in the whitened factors divided by λ:
χ^(n) − χ^(n−1) as λ^(n−1) from `'H'` and λ^n from `'HF'` for cycle 2 of every scheme and cycle 3 of the SG schemes
(extrapolated slopes 0.99, 1.99 and 2.00 from `'H'`, 2.00 and 3.00 from `'HF'`), the schemes' differences at cycle 2 as
λ² and λ³ (1.98 to 2.00 and 3.00), and the cycle-based routes' difference reported (λ² by the slopes, 1.3e-7 of the
change at λ = 0.1, a cut of the boson grid that falls 8 times per doubling of m_boson toward the noise of the runs).

`tests/test_hedin_cycles_excitations.py` (fast, 10 s, milestone 6, stage B): the excitation energies (the section on
excitation energies below). Cycle 1 of SG-I/L and SG-Γ/W (the two routes' reading of the same response) against the
Casida roots and strengths of TDHF from `'HF'` and the RPA from `'H'` on H2/6-31G (β = 100/Ha) and H2O/STO-3G with
the O 1s frozen (β = 200/Ha): every root, the energies to 1e-6 Ha (measured 4.2e-14 to 2.2e-8), the strengths to
1e-5 of the largest (1.0e-13 to 3.5e-7), no flag, and the Γ/W route's fit at the I/L route's support count (7, 12,
17 and 20).
MgO/6-31G from `'HF'`: TDHF's degenerate pair of modes at iγ from A − B, `'hedin_exc_sign'` at a transfer above γ
(m = 1, 0.10 of the largest modulus) with χ(0) free of positive eigenvalues (1e-16), the imaginary mode within 1e-5 Ha
of γ (2.4e-6) and the lowest real excitation within 1e-6 Ha of Casida's (5.3e-8). Synthetic responses over three
factors at β = 50/Ha and M = 16: four poles given back to 1e-8 with their strengths (7.0e-13 and 5.3e-13) and no flag,
each flag raised by its case (a pole at 0.03 Ha, one of negative strength, one at 0.52 − 0.003i Ha with its damping
given back, a quasi-continuum of 60 poles, and a mode at iγ, flagged below γ with m = 0 among them for a negative
eigenvalue of A + B and above γ alone for one of A − B, the fit holding γ), and the refusals. Cycle 2 on H2/6-31G
(β = 100/Ha, n_fermion = m_boson = 64, a box of 32 by 16) from `'HF'`: SG-I/L's lowest excitation TDHF's within its
move (0.551960 against 0.551961 Ha, moved 5.3e-5 Ha), SG-Γ/W's shifted by more than ten times its move (9.4e-3 against
4.2e-4 Ha), and the same from `'H'` reported.

`tests/test_hedin_cycles_dimer_excitations.py` (fast, 24 s, milestone 6, stage C): Tier 4 of the excitations on the
half-filled Hubbard dimer (the section on spin responses and Tier 4 below), in the singlet (χ^(n)) and the triplet
(the spin response χ_s^(n)) channels, against a full CI of the dimer, at β = 20/t, n_fermion = 64, m_boson = 128 and a
vertex box of 32 by 32, with U = 0.1 and 0.05. Cycle 1 of every scheme: the poles of TDHF (√(4 + 2U), √(4 − 2U)) and
of the RPA (√(4 + 4U), 2) to 1e-8 (measured up to 3.9e-10) with the strength 2U/Ω of Casida's one pair, the four
schemes' responses equal, the errors of the pole and of χ as U² from `'HF'` and U from `'H'`. Cycle 2 of both SG
schemes: the errors of χ and of the centroid of the cluster of poles around 2t one order up (U³ from `'HF'`, U² from
`'H'`, slopes within 0.25), the strongest pole at the start's order (except SG-Γ/W from `'H'`, reported: its singlet
pole moves near the exact one, slope 1.71), SG-I/L's start pole kept to 1e-6 (3.4e-8 and 4.2e-8), and from
`'HF'` SG-I/L's second pole holding −U/4 of the start pole's strength in the singlet and +U/4 in the triplet (within
10 %, measured 0.6 % and 3 % at U = 0.05). SG-Γ/W's spin response equal to SG-I/L's at cycle 2 on the asymmetric
dimer (site energies 0 and 0.4t), with and without its lag (1.4e-16 relative). `spin_factors` against the system's
spin density and the refusals of `spin_response`. An open shell, the dimer with one electron at U = t = 1 from `'HF'`
(β = 90/t): the I/L route's χ_s^(1) equal to its χ^(1) to 1e-8 (3.4e-10), and the Γ/W route refused. The same from
`'H'` reported: the SG schemes' singlet strength split in two halves, their spin responses with a near double pole
at 2t.

`tests/test_hedin_cycles_dimer_excitations_full.py` (slow, 2019 s on ADA, job 1266733, milestone 6, stage C): the same
at U = 0.1, 0.05 and 0.025 for the cycle-based schemes at half filling (the strongest pole's error as U³ from `'HF'`
and U² from `'H'`, both slopes within 0.25, and cycle-based Γ/W's χ^(2) equal to cycle-based I/L's to 1e-4 of the
cycle-2 change), for cycle-based I/L and both SG schemes on the asymmetric dimer (site energies 0 and 0.4t), and for
the SG
schemes' second slopes at half filling, each row with the slope of χ's error from U = 0.1 to 0.05 within 0.35.

`tests/test_hedin_cycles_static_ratio.py` (fast, 39 s, milestone 6, stage D): the D(0) proxy `static_ratio` on
the Hubbard dimer at β = 20/t (n_fermion 32, n_vertex 16, m_boson 64, m_vertex 4), symmetric (site energies 0 and 0)
and asymmetric (site energies 0 and 0.4t), in both channels. r^(1) = 1 in every scheme from both starts (3.3e-16),
one mode kept in each channel (the total charge or spin at 9.1e-8 and 6.8e-8 of the staggered mode, below
`HEDIN_STATIC_RATIO_RCOND`), and on the symmetric dimer the staggered factor vector with r^(2) its Rayleigh quotient
(4.2e-16). These two hold by construction (with one mode kept, the whitened 1 × 1 matrix is that quotient), so they
guard the plumbing. The independent routes: r^(2) by its definition, the nonzero eigenvalues of χ^(2)(0) times
numpy's pseudo-inverse of χ^(1)(0) (6.4e-16), and synthetic responses built with known ratios on three modes beside a
near-null one and an unstable one (6.7e-16 and 1.3e-15), where the unstable mode is left out and flagged. Then r^(2) − 1
as U² from `'HF'` and as U from `'H'` for SG-I/L, SG-Γ/W and cycle-based I/L at U = 0.1, 0.05 and 0.025 (slopes within
0.25, measured 1.90 to 2.02 and 0.88 to 1.01), and `static_ratio_of` equal to `static_ratio` of a run's responses,
with `'hedin_static_thermal'` raised at β = 10/t (β gap = 20, two modes kept) and not at β = 20/t. Reported: r^(n)
against the exact ratio, which from `'HF'` misses by U² at cycle 1 and by slopes 2.03 to 2.87 at cycle 2, where the
vertex box's fermion side (n_vertex = 16) leaves a U² part. Its coefficient, 1.1e-3 in every scheme and channel at
half filling (9.8e-4 and 1.2e-3 in the singlet and the triplet with site energies), falls 4.1 to 6.3 times per doubling
of n_vertex, and at half filling it lies under the fit's bar at n_vertex = 64 (the coefficient fits of 2026-12-08, from
U²).

`tests/test_aaa_fit.py` (fast, under a second): `AAAFit` on six pole pairs shared by five columns (the poles to
3.4e-12, the residues to 2.0e-11 of the largest, the values off the samples to 4.3e-12, the support points exact),
one column, `max_terms` and the refusals.

`tests/test_hedin_cycles_active_space.py` (fast, 2 s): the frozen-core active space of `from_pyscf(...,
ncore=k)` against `GW.fci_vertex_split`'s on H2O/6-31G with ncore = 1 (one-body matrix and integrals equal, to
0 and 1.3e-15), the HF start reproducing the active levels mo_energy[1:] (7.2e-10 Ha) in both spin forms,
cycle 1 on LiH/STO-3G with ncore = 1 against the house pole sums on the active space (1.1e-5 Ha), and the
refusals (a density-fitted mean field among them).

`tests/test_hedin_cycles_spin_adapted.py` (fast, 8 s): the spatial form against the spin-orbital one,
every scheme from both starts on H2/STO-3G and the asymmetric dimer (Σ^(n), n = 0, 1, 2, equal to both spin
blocks to 3.4e-16 at most, asserted below 1e-13 with the starts converged to an SCF tolerance of 1e-14,
nothing between the spins), `hartree='linearized'` the same, the diagnostics the same (the spin-orbital start
BSE, its modulus and its signed lowest eigenvalue, the smaller of the singlet and triplet), and the
refusals (an odd electron count in spatial orbitals, a spin other than the integer 1 or 2, occupations that
do not match a mean field's orbitals, spin adaptation of an open shell).

`tests/test_hedin_cycles_quasiparticles.py` (fast, 9 s): cycle 1's quasiparticles against the house pole
sums on H2/STO-3G and He/cc-pVDZ from both starts (to 1e-4 Ha, measured 3.6e-5 at most with either fit, every
root finite), the flags on a known self-energy (one pole of positive weight: the exact root to 1e-8 and no flag, one of
negative weight near the root: flagged, with its root at Z = 1.17 a quasiparticle, a half fit made to see the pole
0.05 Ha away: unstable, and a pole
that leaves no root: a non-finite energy with `'no_root'` and `'hedin_qp_unstable'`), the root rule (on six
self-energies whose real roots are the eigenvalues of a small matrix, among them one with two good roots and one whose
house rule's root is a satellite, and on 24 random ones against the closed forms' `qp_root`: the same verdict on all and
the same quasiparticles to 3e-9 Ha), and the choice of the fit
(the default gives the root of the AAA fit as ADA job 1273616 built it and `qp_continuation='pade'` that of the
Thiele–Padé, each to the last bit of the fit built in the test, and an unknown fit and a grid of 3 Matsubara points
with ν > 0 are refused). 31 weak poles spread
irregularly within 0.4 Ha are reported, not asserted: flagged unstable on the workstation with either fit, and with
the Thiele–Padé not on ADA, because that continuation (greedy order, double precision) amplifies rounding, and its
greedy order breaks near-ties apart differently on the two machines (the AAA has not run there yet). With the
Thiele–Padé the same amplification moves the cycle-2 quasiparticles by up to about 1 meV
at the benchmark's grids when Σ^(2) changes by rounding (1e-16 relative), and by tens of meV on roots flagged
unstable. `top_occupied` on
Ne/6-31G (the 2p and 2s levels, in both spin forms), H2/STO-3G and a chain of close levels wider than
`QP_DEGENERACY_TOL` (one level, as the FCI split groups it), a count below 1 refused, and cycle 2 of the SG
schemes on H2/STO-3G against exact diagonalization, reported.

`tests/test_hedin_cycles_diagnostics.py` (fast, 2 s): the diagnostics on H2/STO-3G against numbers built
another way: both start BSEs from both starts (and the triplet channel in spatial orbitals) against
min |eig(1 − K χ(0))| and the smallest real eigenvalue from the integrals and the start's levels alone, the signed
value negative on the Hubbard dimer's RHF triplet beyond its crossing at U = 2t, where the modulus is not,
`dyson_min` against
1 / max ‖G^(n) [G^(0)]⁻¹‖ from the lines, `screening_min` against the rebuilt P^(2), the Hartree-feedback
factor 1 at cycle 2 with the lag and not without it, the excess charge, the bubble charge, and the thermal
flag `'hedin_line_near_mu'` at β = 20/Ha but not at the default β.

## Quasiparticle energies

`matsubara.quasiparticles.quasiparticles(alg, hist, n, orbitals=None)` gives the quasiparticles of cycle n
of a run (by default the highest occupied and lowest empty start orbital, and `top_occupied(alg, count=2)`
names one orbital for each of the highest occupied levels, neighbours closer than `QP_DEGENERACY_TOL`
(degenerate orbitals, the two spins of a level, or a chain of such neighbours) counted as one level, as the FCI
vertex split groups them and names the HOMO and the next lower level), each a `Quasiparticle` with its
energy in Ha, its dimensionless weight Z, whether that root is a quasiparticle by the rule below, its flags as
{'flag', 'message'} entries and the roots not kept (`others`). In the diagonal approximation the energy of orbital p
solves w = e_p + ΔΣ_pp(w), with e_p the start's level, ΔΣ = Σ^(n) − Σ^(0), its static part exact and its
frequency-dependent part continued from the lowest `Numerics.hedin.qp_pade_points` Matsubara points with ν > 0
(`HEDIN_QP_PADE_POINTS` = 64, a name kept from the Padé for the points of either fit) by the fit
`Numerics.hedin.qp_continuation` names. The default (`HEDIN_QP_CONTINUATION` = `'aaa'`, since 2026-12-08) is the
AAA rational fit (`AAAFit`, stopped at the relative error `AAA_RTOL` = 1e-13 or at half the points, 32, as support
points). `qp_continuation='pade'` gives the Thiele–Padé fit in greedy order (`PadeFit`), which the backend used
before and which reproduces those results: `Numerics(hedin={'qp_continuation': 'pade'})`. ADA job 1273616 chose
the AAA. On the saved Matsubara values of SG-I/L's cycle 2 from `'HF'` on 16 labels of the panel below (46 rows:
the HOMO, the next lower level and the LUMO), both fits through the same 64 points, the AAA kept the 44 rows the
Padé keeps and Ar/cc-pVDZ's next lower level (HOMO−1, 0.85 meV from the exact root, the closed form of the cycle
at T = 0 in [hedin-closed-forms.md](hedin-closed-forms.md)), the mean absolute error against the exact roots on the
44 rows was 1.7 meV for the AAA and 1.8 meV for the Padé, and relative noise of 1e-14 on the values moved the
AAA's kept roots by a median 0.004 meV (at most 0.29 meV) against the Padé's 0.008 meV (at most 0.46 meV). The
numbers in this
document measured before 2026-12-08, the panel's among them, come from the Thiele–Padé.

The root kept (since 2026-12-23) is the one nearest the level a_p = e_p + ΔΣ_pp^static among the good ones, those with
Z = 1/(1 − d Re ΔΣ_pp/dw) between `QP_WINDOW_Z_MIN` = 0.5 and `CLOSED_FORMS_Z_MAX` = 2. The candidates are every root
within `HEDIN_QP_WINDOW` = 1 Ha of a_p and the root of largest Z in (0, 1] (`solve_qp_equation_pole_strength`, the rule
until then, whose search reaches 2 Ha). Without a good root that one stays, and the orbital has no quasiparticle. This is the closed forms' rule ([hedin-closed-forms.md](hedin-closed-forms.md)), so the two methods can
be compared root by root. A ΔΣ_pp with negative spectral weight, which a cycle's vertex can give, may have its
quasiparticle at Z above one (CH₂O's 1b₂ level of cycle 1 in aug-cc-pVTZ at Z = 1.146), which the older rule gives up
for a satellite, or a second root of large Z far from the level. On the 156 rows of the benchmark's 21 molecules in
6-31+G* (cycle 1, SG-I/L and SG-Γ/W, one row per IP) both rules keep the same root, bit for bit. In one of their half
fits (below) the older rule took a satellite at 37.22 eV with Z = 0.017 where the root lies at 14.31 eV with Z = 1.11
(CH₂O's second IP in SG-Γ/W with the Padé). `z_max=1` gives the older rule. No root at all raises `'no_root'`, and a
root kept with Z outside (0, `z_max`] raises `'z_outside'`. One with Z between 0 and 0.5 has no flag of its own.

Two checks of the chosen fit raise named flags (`HedinContinuationWarning`): `'hedin_qp_negative_weight'`, a positive
Im of the continued ΔΣ_pp on w + iη near the root, as integrated weight, with η = `HEDIN_QP_ETA` = 0.01 Ha, which a
cycle's vertex can hold and a poor fit can make, and `'hedin_qp_unstable'`, when the root moves by more than
`HEDIN_QP_STABILITY_TOL` = 1e-4 Ha as the same kind of fit keeps the lowest half of its points (the half fit, its root
by the same rule), or either fit has no root. A grid of fewer than 4 Matsubara points with ν > 0 is refused (the half
fit would hold one point, and the AAA needs two).
Cycle 1 equals the house pole sums' roots (G0W0 from `'H'`, Σ_TDHF@L_TDHF from `'HF'`) to the Matsubara grid's
own error (2.4e-6 to 3.6e-5 Ha on H2/STO-3G and He/cc-pVDZ at the defaults, with either fit). Against exact
diagonalization on H2/STO-3G (measured 2026-12-08 with the AAA, the Padé's in brackets where it differs by more than
0.5 meV), the errors of the HOMO quasiparticle energy (a positive error is an ionization energy that is too
small) are, from `'HF'`, +128 meV at cycle 1 and +65 meV (SG-I/L, half of it) and +99 meV (SG-Γ/W) at cycle 2.
From `'H'` cycle 2 is worse than cycle 1 with the default Hartree term (+49 meV to +355 (+358) and +281 (+279)
meV), and `hartree='linearized'` takes it to +18 (+22) and −57 (−59) meV. Each of these four cycle-2 HOMOs from
`'H'` is flagged `'hedin_qp_unstable'` by both fits, so they are not results. The LUMOs (a positive error is an
electron affinity that is too small) are stable, equal with both fits to 0.01 meV, and say the same: +210 meV at
cycle 1, +268 and +289 meV at cycle 2 with the default Hartree term, −68 and −47 meV with `hartree='linearized'`.
So the excess charge of the cycle-1 line was most of the error. The negative-weight flag on these LUMOs is the
fit's (the AAA puts it on SG-Γ/W's, the Padé on SG-I/L's). From `'HF'` SG-I/L's cycle-2 LUMO raises the
negative-weight flag with both fits (its HOMO with the Padé alone), SG-Γ/W's none.
`screening='linearized'` moves SG-Γ/W's cycle-2 quasiparticles from `'HF'` by 1.2 meV (HOMO +100.0, LUMO
−102.0 meV), and from `'H'` its LUMO by +55 meV (+344 meV, and +8 meV together with `hartree='linearized'`).

## Properties found on molecules

- The Dyson lines keep the start's chemical potential, so they do not conserve the particle number. From
  `'H'` the cycle-1 line of H2/STO-3G holds 2.0186 electrons at low temperature (from `'HF'` 2.0000). The
  Hartree term of the next cycle, Σ_H[G^(n−1)], then holds the excess charge dN of every molecule: two
  molecules R apart raise each other's levels by +dN/R (+3.8e-4 Ha at 50 bohr, [G]⁻¹ moving by −dN/R), a term
  that grows with the number of molecules. Cycle 2 from `'H'` is therefore not size consistent in any scheme with the default
  `hartree='line'`. With `hartree='linearized'` SG-I/L matches the single molecule to 2.7e-7 without any
  correction.
- SG-Γ/W's cycle-2 polarizability P^(2) = G^(1) G^(1) Γ^(2) does not conserve charge: a source induces a
  charge 1.1e-2 (`'H'`) and 4.0e-3 (`'HF'`) at Ω ≠ 0 on H2/STO-3G, where the start's bubble induces none.
  Each molecule's charge then fluctuates in W^(2), and two molecules R apart couple as 1/R² (1.7e-6 Ha at
  50 bohr). Cycle-based Γ/W builds its cycle-2 screening on G^(1) as well and couples the same way (6.4e-6
  Ha at 50 bohr, 1.6e-6 at 100, from `'H'`), and so does cycle-based I/L, equal to it at cycle 2. SG-I/L
  keeps the start's L^(1) and has no such term. With `screening='linearized'` SG-Γ/W's leak from `'H'` falls
  to the box's cut (see the option above), which at the size-consistency test's box of 8 is as large as the
  Dyson line's leak: two H2 50 and 100 bohr apart still couple as R^−2, by 2.1e-6 and 5.1e-7 from `'H'` (1.7e-6
  and 4.2e-7 with the Dyson line) and 1.1e-6 and 2.8e-7 from `'HF'` (1.1e-6 and 2.7e-7). From `'HF'` the option
  leaks as the Dyson line does at any box (see the option above).
- At finite temperature each molecule's electron number fluctuates by the f(1 − f) of its levels, f the
  Fermi occupation of a level at the run's β, which
  couples molecules as 1/R² as well. The cycles' lines can bring a level closer to the chemical potential
  than the start has it (H2/STO-3G from `'H'`: the cycle-1 line's lowest empty level is 0.2 Ha above μ), so a
  temperature set by the start's gap alone can leave the cycles thermally occupied (2.0422 electrons at
  β = 20/Ha against 2.0186 at 80). The flag `'hedin_line_near_mu'` reports it.
- The transfer box cuts a λ³ term from cycle 2 (see the two-electron test above), and the default box,
  whose transfers reach 1.8 times the start's gap, is too small for cycle 2's vertex (see the numerics above).
- The linearized density's count and the line's density both carry the cut of the fermion grid, as ν_max⁻³
  (see the `hartree` option).

## The IP benchmark (milestone 4)

**The panel.** The ionization energies (IPs) of the highest occupied level (HOMO) and the next lower one (HOMO−1),
minus the quasiparticle energies of `top_occupied`, against the exact IPs of the FCI vertex split's panel
(`GW.fci_vertex_split`) on the same frozen-core active spaces (`from_pyscf(..., spin_adapted=True, ncore)`), beside
G0W0@HF on those spaces from the same records. 26 labels of 5 to 16 active orbitals: Ne, Ar, HF, HCl, H2O, H2S, NH3,
PH3, CH4, SiH4, BH3, AlH3, BeH2, LiCl, NaCl, LiF, NaF, BeO and MgO in 6-31G, and He/cc-pVDZ, He/cc-pVTZ, Ne/cc-pVDZ,
Ar/cc-pVDZ, H2/cc-pVDZ, HF/6-31G* and HCl/6-31G*. Cycles 1 and 2 from `'HF'` in spatial orbitals: both SG schemes
with both Hartree terms (`other_hartree`) on every label, SG-Γ/W with `screening='linearized'` on the seven cheapest
labels (He/cc-pVDZ, Ne/6-31G, Ar/6-31G, HCl/6-31G, HF/6-31G, Ar/cc-pVDZ and Ne/cc-pVDZ), and the cycle-based schemes
on He/cc-pVDZ, Ne/6-31G and Ar/6-31G only. A row counts unless its quasiparticle is flagged `'hedin_qp_unstable'` or
is not found. MAE and MSE are the mean absolute and mean signed error of the IP against the exact one (a positive
error is an IP too large).

**The grids.** β = 30 over the start's gap, a vertex box of about twice the span of the start's levels (its highest
level minus its lowest) and the factor cut 1e-4. The runs passed β and the box (`box_gap`, from twice the span
rounded to 0.1 Ha) explicitly, which puts m_vertex, the transfers on each side of zero, one off the rule
`Numerics(hedin=dict(beta_gap=30, box_span=2, factor_cut=1e-4))` on six labels (Ar/cc-pVDZ ran 17 against the
rule's 16, BeO 85 against 86, LiCl 50 against 51, MgO 99 against 98, NaCl 54 against 53 and PH3 35 against 36), so
the boxes are 1.95 to 2.07 times the span. A grid scan on the eight smallest labels (ADA 2026-11-30, six of them with
a column of boxes, up to 12 Ha on He, Ne and Ar and 4 Ha on H2, HCl and HF) set them. At the default box (1.8 times
the gap, 1.88 after rounding to whole transfers) cycle 2 moved against each label's largest box by 2 to 21 meV on
the stable rows of He, Ne and Ar (up to 179 meV on rows flagged unstable), by 47 meV on HCl/6-31G's HOMO and by 136
to 153 meV on HF/6-31G's (both stable). At the panel's boxes the cycle-2 IPs lie within 5 to 8 meV of the largest
scanned box on He's HOMO, within 5 to 15 meV on Ne's 2p and 2s and within 3 to 4 meV on Ar's 3p, and about 20 meV
off on Ar's 3s, a row SG-Γ/W counts. Only He, Ne and Ar were scanned beyond twice the span, so the box leaves the
panel's most box-sensitive rows an error of order 10 to 20 meV. β = 56 over the gap moves the stable quasiparticles
of He, Ne and Ar by a median 0.5 meV over 38 rows (23 IPs, median 0.54 meV and at most 14 meV on Ar's 3s, and 15
LUMOs) of cycle 1 and both SG schemes with both Hartree terms. Its boxes, rounded to whole transfers at that β,
differ from the panel's by about 3 %, so this check does not separate β from the box. The cut 1e-6 moves the scan's
stable quasiparticles by under 2 meV against 1e-4.

**Accuracy, each variant on the rows it keeps** (IP errors in meV, G0W0@HF on the same rows, and in brackets after
the rows the number of them flagged `'hedin_qp_negative_weight'`):

| variant | HOMO rows | HOMO MAE (MSE) | G0W0@HF | HOMO−1 rows | HOMO−1 MAE | G0W0@HF |
|---|---:|---|---:|---:|---:|---:|
| cycle 1 (Σ_TDHF@L_TDHF) | 26 (10) | 169 (−65) | 181 | 22 (7) | 305 | 263 |
| SG-I/L | 24 (13) | 52 (+24) | 161 | 18 (6) | 68 | 213 |
| SG-Γ/W | 20 (12) | 37 (−10) | 134 | 16 (4) | 96 | 251 |

The quasiparticle rule leaves out mostly hard rows (SG-Γ/W six HOMOs, SG-I/L two), which favours the variant that
loses more of them. On the 34 rows where both SG schemes keep a quasiparticle every variant is compared on the same
rows: MAE (MSE) cycle 1 156 (+18), SG-I/L 43 (+13), SG-Γ/W 50 (−4), G0W0@HF 161 (+47) meV, and on the 20 HOMOs among
them 119, 37, 37 and 134 meV. The flag `'hedin_qp_negative_weight'` (non-causal weight of the continued self-energy
near the root, which a poor fit or the vertex can give) sits on about half of these rows: on 13 (cycle 1), 15
(SG-I/L) and 16 (SG-Γ/W) of the 34, 17 in one SG scheme or the other, and on 18 of cycle 1's 49 rows. On Ar/6-31G it
comes and goes with β (cycle 1's two IPs are unflagged at 30 over the gap and flagged at 56), which points to the
fit. Without the 17 rows the MAE is 192 (cycle 1), 46 (SG-I/L), 54 (SG-Γ/W) and 192 meV (G0W0@HF), and on the 13 rows
flagged neither in an SG scheme nor in cycle 1 it is 210, 49, 56 and 202 meV. So where the continuation is stable,
cycle 2 of the SG schemes is about three and a half times as accurate as cycle 1 and as G0W0@HF, on the flagged rows
and on the others, with no systematic shift. The Hartree term on the linearized density (`hartree='linearized'`)
raises the MAE on the 34 common rows by 1.7 (SG-I/L) and 2.2 meV (SG-Γ/W) and the MSE by about 9 meV, while on
SG-I/L's own 24 HOMO rows it lowers the MAE by 3.9 meV (52 to 48). The linearized screening moves SG-Γ/W by up to
3 meV (0.07 to 3.1 meV over its 13 IP rows).

**The cycle-based schemes** on the three labels they ran on (IP errors in meV, `*` unstable):

| row | SG-I/L | SG-Γ/W | cycle-based Γ/W | cycle-based I/L | G0W0@HF |
|---|---:|---:|---:|---:|---:|
| He/cc-pVDZ HOMO | −29 | +1 | +11 | +12 | +34 |
| Ne/6-31G HOMO | +51 | +74 | +128 | +128 | −114 |
| Ne/6-31G HOMO−1 | +18 | +45 | +113* | +113 | −178 |
| Ar/6-31G HOMO | −2 | −4 | +27 | +27 | −70 |
| Ar/6-31G HOMO−1 | −20* | −27 | +28* | +24 | −232 |

They are no better than the SG schemes here (they make the IPs larger), at about 80 to 220 times the cost
(Ar/6-31G: 10 and 14 s for the SG schemes, 2990 and 1714 s for the cycle-based ones, on 14 workers). The two have
the same Σ^(2) at cycle 2 to the BSE's tolerance, as they must with W(4,1), and their roots agree to 1 meV where
stable (3.7 meV on Ar's 3s, flagged in one of them), yet they take opposite stability decisions on Ne's 2s (roots
equal to 0.01 meV) and on Ar's 3s.

**Where it fails.** The six ionic labels (LiCl, NaCl, LiF, NaF, BeO, MgO, gaps of 7 to 12 eV) are where cycle 2 breaks
down: cycle 1 and G0W0@HF make their IPs 0.1 to 0.7 eV too small, SG-I/L overcorrects (HOMO errors +31 to +233
meV), SG-Γ/W's roots are often unstable, and only 3 of their 12 rows keep both SG schemes. NaF's SG-Γ/W HOMO (error
−1.4 meV) is left out by the quasiparticle window, not for instability: its weight Z = 0.494 lies below
`QP_WINDOW_Z_MIN` = 0.5, and no named flag says so. SG-Γ/W also loses every row of AlH3 and BH3 (gaps 12.4 and 15.8
eV), all four flagged `'hedin_qp_unstable'`, 4 of its 13 left-out rows. MgO/6-31G's reference is unstable: the FCI
split flags its singlet TDHF response (`'fci_split_rung_unstable'`, ω² = −4.0e-4 Ha² for the excitation energy ω of
its Casida problem), and its RHF is unstable towards a complex and an unrestricted solution (lowest Hessian
eigenvalues −0.013 and −0.20 Ha in the split's record). Cycle 1 from `'HF'` and both SG schemes build on that
response (the start's levels equal the split's to 6e-8 eV), so there the cycles describe an unstable reference (see
Instabilities): `start_bse_lowest` reads −0.032 for the I/L BSE and −0.66 in the triplet channel, where
`start_bse_min` reads 0.032. Every variant fails on MgO: cycle 1's HOMO−1 has no quasiparticle, SG-Γ/W's HOMO lands
15.9 eV off, flagged, and MgO is the only label whose SG runs raise `'hedin_line_near_mu'`. Its cycle-1 HOMO (−743
meV, flagged only for negative weight) counts in the table above: without it cycle 1's HOMO MAE (MSE) is 146 (−37)
meV against 169 (−65), and G0W0@HF's on the same rows 163 (+13) against 181 (−11). MgO is not among the 34 common
rows. The largest errors that survive the rule are inner-valence HOMO−1 levels with strong satellites (Ar/cc-pVDZ's
3s: SG-Γ/W +561 meV against +1622 for cycle 1 and +984 for G0W0@HF, and SiH4/6-31G's inner-valence a1 level below its
t2 HOMO, a1 and t2 naming the levels by their symmetry in the tetrahedral group: SG-Γ/W +268 and SG-I/L +304 meV
against +705 for cycle 1 and +674 for G0W0@HF), where a diagonal quasiparticle is a poor picture for every method.

**Precision.** The continuation (Thiele–Padé, greedy order, double precision) amplifies rounding: on He/cc-pVDZ two
runs whose Σ^(2) agree to 1e-16 relative give stable cycle-2 roots up to about 1 meV apart at these grids, and roots
near the instability bar can enter or leave the rule. That happens on this panel too: the two cycle-based schemes
decide oppositely on two rows (above), and SG-Γ/W on Ar/6-31G's grid flagged its 3s in the scan (at 4f6577b) and not
in the panel (at b12ade0). The panel's numbers carry that much noise. The panel ran on the Thiele–Padé. Under
relative noise of 1e-14 the roots of the AAA, the default since 2026-12-08, move about half as much (ADA job 1273616,
see Quasiparticle energies), and the panel has been continued again with it only for SG-I/L's cycle 2 on 16 of its
labels, in that job.

**Cost.** Both SG schemes on 14 forked workers took seconds for He/cc-pVDZ, 53 minutes for CH4/6-31G and BH3/6-31G,
and 15.2 and 12.8 hours for MgO/6-31G and BeO/6-31G (m_vertex 99 and 85, so 100 and 86 transfers computed). The
forked processes scale to 8.0 times on 14 workers on HCl/6-31G (33 transfers, 1226 s on one) and to 5.2 times on
Ne/6-31G (15 transfers, 46 s on one), where threads on Ne/6-31G at the default grids gave 2 (ADA 1261145, before the
cost reduction).

**How the cost scales.** Counted from the code (leading multiply-adds), with N the active orbitals, N_aux the
Coulomb factors kept by `factor_cut` (2.8 to 4.8 times N on the panel), n_b = 2 m_boson + 1 the boson frequencies,
n_box = 2 n_vertex the fermion frequencies of the vertex box, n_f = 2 n_fermion those of the line, T = m_vertex + 1
the transfers computed and N_it the GMRES iterations of a BSE at fixed form:

| step | multiply-adds | power of N at fixed grids |
|---|---|---|
| cycle 1 from `'H'` (G0W0 on h) | n_b (N_aux + n_f) N⁴ | N⁵ |
| cycle 1 from `'HF'` (the TDHF vertex) | adds n_b N⁶, a dense N² × N² pair-space solve per boson frequency | N⁶ |
| SG cycle 2 from `'HF'`, before 2026-12-14 | T n_b [2 n_box N_aux N³ (N_aux + N) + 2 N_aux² N⁴ + 1.3 N⁶] | N⁶ |
| SG-Γ/W cycle 2 from `'HF'` with the reorderings | T n_b [2 N_aux N³ (2 N_aux + n_box) + N_aux² N⁴ + 2 N_aux³ N² + 1.3 N⁶] + T n_box N_aux N⁴ | N⁶ |
| SG-I/L cycle 2 from `'HF'` with the reorderings | T n_b [N_aux N³ (3 N_aux + n_box) + N_aux² N⁴ + 1.3 N⁶] + T n_box N_aux N⁴ | N⁶ |
| SG cycle 2 from `'H'` | the same without the two pair-space terms (Γ^(1) = 1) | N⁵ |
| cycle-based cycle 2 | about N_it T n_b (8 n_f N_aux N⁴ + the SG terms), up to twice that where a direction breaks the mirror | N⁶ |

In SG cycle 2 the N⁶ terms come from the tangent of the TDHF vertex (a pair-space solve with N_aux² right-hand sides,
and its LU factorization). Before the reorderings of 2026-12-14 the self-energy tangent's sums over the vertex box
(n_box N_aux² N³ and n_box N_aux N⁴) dominated until N exceeded about n_box (28 to 198 on the panel). With them the
box sums lose the factor n_box on N_aux² N³, the static map is applied once per transfer (T n_box N_aux N⁴), and the
vertex tangent's Θ Xᵀ (N_aux² N⁴) leads (the rows above leave out the screening's 2 N_aux⁴ and SG-Γ/W's small
products). By the count, on the eleven molecules of the Marie–Loos set in 6-31+G* with frozen cores (17 to 25
orbitals, 59 to 78 factors, boxes of 66 to 140 fermion frequencies, at the grids of the lever check of 2026-12-10)
the reorderings cut the work by 6.5 to 10.6 for SG-Γ/W and 5.8 to 8.8 for SG-I/L. For SG-Γ/W on NH3 (23 orbitals, a
box of 140) 56 % of the work left is Θ Xᵀ, 16 % the polarization's and coupling's products (2 N_aux³ N²), 14 % the
box sums, 7 % the LU, 5 % the triangle and 2 % the screening. On the five labels of the speed-ups (Matsubara
backend) the engine's measured gain was 74 to 90 % of the count's. The measurements below are of the code before the
reorderings. Memory grows as n_b N⁴ (the pair maps), plus a block per worker that the tile bounds and the partial
fractions' (4 n_vertex + 2 m_vertex) N⁴ on the start line. Counted in orbitals at fixed grids, cycle 2 from `'HF'` is
O(N⁶), the power usually quoted for CCSD, but at the panel's sizes it behaves as N⁵ times a large frequency factor.
Under the panel's grid rule m_vertex ≈ 9.5 span/gap, so T n_b n_box ≈ 32 m_vertex³ grows as (span/gap)³ (9.4e4 to
3.1e7 on the panel, a spread of 330, against 32 for N⁵ between 8 and 16 orbitals), and n_f grows as 1/gap. Measured on
the 25 panel labels beyond He/cc-pVDZ (SG-Γ/W, one-core times estimated from the 14-worker runs as upper bounds): the
log of the time against the log of the count has slope 0.92 over four decades of work, at 1.7 to 4.4 G multiply-adds
per second per core, the time per transfer, boson and box frequency grows as N^4.5 between 8 and 16 orbitals, and the
N⁶ terms are 6 to 21 % of the work. HCl/6-31G* (8 electrons in 15 active orbitals) took about 1e14 multiply-adds
(about 12 core-hours), where CCSD in the same space needs of order 1e7 and FCI of order 1e11 (estimates, not runs).
The lever is therefore the frequency factor, not N: compact frequency bases (intermediate or discrete Lehmann
representations), whose size grows as log(β box) per axis, would cut it by about two orders of magnitude at these
sizes (a compression study of 2026-11-30 kept 3 to 14 functions of 225 on the boson axis, and 34 of 812 on the vertex
box, at 1e-4).

## BSE(2)@HF as the cycle-2 kernel (milestone 6)

BSE(2)@HF (`BSE.second_order_bse`, van Hoegaerden and Foerster) adds to the TDHF blocks A(1) and B(1) the
second-order kernel of `LinearResponse.second_order_kernel.SecondOrderKernel` with rule `'v'`: A(2)(ω), twelve terms
over the particle-hole, particle-particle and hole-hole channels, each over a denominator D − ω (D a sum of empty
levels minus occupied ones), and B(2), independent of ω. In the cycles the same kernel is the second-order part of
the cycle-based schemes' kernel at cycle 2 from `'HF'`, K = δ(Σ_H + S_1)/δG, with S_1 = Σ_x − vG(K_HF L_1) the level
functional of cycle 1 from `'HF'` (K_HF the TDHF kernel, L_1 = L_0 + L_0 K_HF L_1 the TDHF legs, L_0 the bare ones). To
second order in v, L_1 is L_0 and S_1 is Σ_x + Σ_c^(2), with Σ_c^(2) = −vG(K_HF L_0) the second-order self-energy, direct
and exchange.

The correspondence is exact under a particle-hole projection. For a line G, diagonal with levels e_p, apply K to
G(ν + Ω_m) e_rs G(ν) at the transfer Ω_m, with e_rs the matrix with a single 1 at (r, s), and project its output
X^(rs) back with the pair weights χ0_pq(Ω_m) = (1/β) Σ_ν G_p(ν + Ω_m) G_q(ν):

    K̃_pq,rs(Ω_m) = (1/β) Σ_ν [G(ν + Ω_m) X^(rs)(ν; Ω_m) G(ν)]_pq / (χ0_pq(Ω_m) χ0_rs(Ω_m))

so that the pair density's response to a perturbation Z is χ0 Z + χ0 K̃ χ0 Z to first order in K, and K̃ = K for a
static kernel. At T = 0, with i, j occupied and a, b empty, partial fractions in the two fermionic sums give for the
second-order part

    K̃_(ai),(bj)(Ω_m) = A(2)(iΩ_m)_(ia),(jb),    K̃_(ia),(jb)(Ω_m) = A(2)(−iΩ_m)_(ia),(jb),
    K̃_(ai),(jb)(Ω_m) = K̃_(ia),(bj)(Ω_m) = B(2)_(ia),(jb),

the pair (pq) holding p at ν + Ω_m and q at ν. In the screened-exchange term, −v χ0(ν − ν′) v with ν′ the second
fermionic frequency, each of the two poles of χ0's (k, c) pair (k occupied, c empty) leaves one of BSE(2)'s two
particle-hole resolvents, 1/(e_b − e_i + e_c − e_k − iΩ_m) and 1/(e_a − e_j + e_c − e_k − iΩ_m). The
particle-particle and hole-hole terms leave 1/(e_a + e_b − e_k − e_l) and 1/(e_c + e_d − e_i − e_j) at Ω = 0 (k, l
occupied, c, d empty). BSE(2)'s dynamical kernel, continued to ω = ±iΩ_m, is thus the first-order particle-hole
content of δΣ_c^(2)/δG. The sign of ω follows the order of the pair, as in dBSE(2), the dynamical correction
of BSE(2) (`BSE.second_order_bse`: one Newton step from each static root Ω, with X and Y its excitation and
de-excitation amplitudes), where A(2)(+Ω) meets X and A(2)(−Ω) meets Y, and B(2)'s independence of ω holds for the
projection too. The identity holds at any diagonal line, the HF line or the quasiparticle energies BSE(2)@HF takes its
kernel at.

It is an identity of kernels, not of excitation energies. L^(2) of the cycles solves a BSE with the kernel's full
dependence on two fermionic frequencies, while BSE(2) solves a particle-hole problem with A(2)(ω), and the two agree
through second order in v, not beyond. BSE(2)@GW (rule `'2sosex'`, W0 in the kernel's slots) has no counterpart
checked here.

Checked in `tests/test_hedin_cycles_bse2.py`, with Σ_c^(2) built from the backend's own pieces (cycle 1 from `'HF'`
with the legs of a kernel of S = 0, which are the bare ones): the projection converges to A(2)(±iΩ_m) and B(2) as
n_fermion⁻³ on grids with n_vertex = n_fermion and m_boson = 2 n_fermion, to 1.4e-6 to 2.2e-6 of the kernel's largest
entry after one Richardson step for the singlet and 1.0e-4 for the triplet, and both cycle-based schemes' cycle-2
kernels from `'HF'` differ from the second-order kernel at λ³. The numbers are under "Checked in the Matsubara tests".

## Density responses (milestone 6, stage A)

`MatsubaraBackend.density_response(hist, n)` gives χ^(n)(iΩ_m), the density response of cycle n of a run in the
Coulomb factors B^P, the response that screens Σ^(n), as a `Boson` of kind `'chi'` on the boson grid. It is indexed
[P, Q] with P the density end and Q the source, in the convention of the polarizability, so that W = v + vχv and
χ = M − 1 in the whitened factors, negative at Ω = 0. For a closed shell it is the singlet channel. Its poles are the
neutral excitations of cycle n. It is read from what cycle n built, with nothing solved again:

- the Γ/W route: χ^(n) = P^(n)(1 − P^(n))⁻¹ = M − 1, from the W^(n) that Σ^(n) holds, computed as M P^(n), with
  M = (1 − P^(n))⁻¹ the screening W^(n) holds and P^(n) the polarizability it screens. M − 1 equals it but cancels
  the identity, which leaves rounding of order 10⁻¹⁵ of M in every element and so a relative error in the weakest
  diagonal elements, which the excitations' AAA fit scales to their own size: up to 3e-12 on H2/6-31G and
  H2O/STO-3G, where the fit then ran to its 64 support points and missed the Casida roots by up to 1e-5 Ha (H2O from
  `'H'`), and 5.5e-6 on MgO/6-31G from `'HF'`, whose weakest element lies at 1.8e-11 of the largest, where it moved the
  lowest real excitation by 2e-4 Ha. M P^(n) carries rounding relative to each column (at most 1.1e-13 there), and
  the Γ/W route's fit stops where the I/L route's does.
- the I/L route: L^(n) closed with the factors as `polarizability` closes legs, the legs that cycle n solved for cycle
  1 and the cycle-based schemes. SG-I/L solves no L^(n) from cycle 2 on, and its L^(n) is the solution of
  J^(n−1) L^(n) = L^(1) (the section on the schemes), L^(n) = (δG^(n−1)/δG^(0)) L^(1) =
  G^(n−1)[Γ^(1) + δΣ^(n−1) − δΣ^(0)]G^(n−1): the tangent along the map of the Dyson line G^(n−1), seeded with the
  start's L^(1), whose vertex is Γ^(1). δΣ^(n−1) is the tangent along the map that cycle n took, and δΣ^(0) the
  start's, a static one. Where the line is not the Dyson line of exactly Σ^(n−1) − Σ^(0), the tangent engine takes
  the line's tangent itself.

It reads the one closure term (`sigma_gw` or `sigma_il`) among the sums of Σ^(n), so a history of `other_hartree`,
whose cycle 2 shares its screening with the run it comes from, gives the same χ^(2). χ^(1) is TDHF from `'HF'` and the
RPA from `'H'`, exact on the start's model line at every transfer. Each cycle's response is right one order below its
self-energy: χ^(n) − χ^(n−1) scales as λ^(n−1) from `'H'` and λ^n from `'HF'` in the orbital pairs (the whitened
factors add one power of λ), since cycle 1's RPA from `'H'` misses the exchange at first order. The schemes' χ^(2)
differ at λ² from `'H'` and λ³ from `'HF'`, and the identities of the self-energies hold for χ^(2) too, to the
truncations: SG-Γ/W without its lag equals SG-I/L (to the box's), and cycle-based Γ/W equals cycle-based I/L (to the
routes' truncation of their internal boson sums, which enters at λ²). Checked on H2/STO-3G for cycle 2 of every
scheme and cycle 3 of the SG schemes (`tests/test_hedin_cycles_responses.py`, above). The cycle-based schemes' χ^(3)
is read the same way and has not been checked. The triplet channel, the response of the spin density, is not given by
χ: `spin_response` gives it (the section on spin responses below).

## Excitation energies (milestone 6, stage B)

`matsubara.excitations.excitations(alg, hist, n)` gives the neutral excitations of cycle n of a run, the poles of its
density response χ^(n) (the section above), as an `Excitations` record. One set-valued AAA fit (`AAAFit` in
`Base.utils.grids.analytic_continuation`: Nakatsukasa, Sète and Trefethen, SIAM J. Sci. Comput. 40, A1494 (2018), in
the set-valued form of Lietaert, Pérez, Vandereycken and Meerbergen, arXiv:1801.08622) continues the diagonal elements
χ_PP(iΩ_m), P a whitened factor, through the points z = iΩ_m of the transfers −m_fit ≤ m ≤ m_fit. Its rational functions
N_P(z)/Q(z) share the denominator Q, so the factors share one set of poles, the zeros of Q, and the strength of a pole
p is the sum over P of the residues of χ_PP at p. m_fit is min(m_boson, `HEDIN_EXC_TRANSFERS` = 64) at cycle 1, whose
static kernel leaves χ^(1) exact at every transfer, and m_vertex from cycle 2 on: beyond the vertex box χ^(n) keeps its
vertex's static part alone, a kink that no rational function of low degree fits. Both signs of m are fitted, as from
cycle 2 on χ(−iΩ) ≠ χ(iΩ) (a truncated cycle carries its vertex at one end). `response_excitations(omega, chi)` does
the same for a response handed in at the transfers −m_fit to m_fit.

An excitation is a pole p with Re p > 0 and |Im p| < Re p whose strength has a modulus of at least
`HEDIN_EXC_WEIGHT_MIN` = 1e-6 of the largest. The bar leaves out spurious pole–zero pairs (1e-12 of the largest and
less) and the thermal poles of a finite β (3e-7 and 2e-8 on H2/6-31G from `'H'` at β = 100/Ha). A pole with
|Im p| ≥ |Re p| and 0 < Im p ≤ Ω_(m_fit) that holds as much strength is an imaginary mode, kept by its Im p. A second
fit on the transfers |m| ≤ 3 m_fit/4 gives each excitation's move, the continuation's stability on the data it is given.
At cycle 1, whose response is exact on the axis, the move follows the error: on H2O/6-31G (O 1s frozen, 32 excitations)
the six lowest move by 2e-9 to 1e-6 Ha at errors of 2e-10 to 3e-6 Ha, the next four by 1e-3 to 9e-3 Ha at errors of
7e-4 to 1e-2 Ha. More transfers do not help there: at 96 or 128 the fit stops at the same 36 to 43 support points as
at 64, by rounding. From cycle 2 on both fits read the same response, which the vertex box truncates, and a
truncation error smooth in Ω_m shifts both alike. A small move then says that the data determine the pole, not that
the data are right, which needs the excitation at a larger box (the per-root acceptance rule planned for the stage D
benchmark is to add that check). The excitations that move by at most `HEDIN_EXC_STABILITY_TOL` = 1e-4 Ha are the
determined ones. Named flags, each with a `HedinExcitationWarning`, are kept in the record as {'flag', 'message'}
entries:

- `'hedin_exc_sign'`, which takes no continuation. A response whose excitation energies are real and whose strengths
  are positive is negative semidefinite at every Ω, so the flag is raised where the Hermitian part of
  [χ(iΩ_m) + χ(−iΩ_m)]/2 has an eigenvalue above `HEDIN_EXC_SIGN_TOL` = 1e-8 of its largest modulus at some fitted
  transfer: a mode has turned imaginary (at cycle 1, TDHF's or the RPA's), or, from cycle 2 on, a pole holds negative
  strength. With A and B the start's Casida blocks and iγ the imaginary mode, a negative eigenvalue of A + B shows at
  the transfers with Ω_m < γ, m = 0 among them, and one of A − B (a complex instability) at those with Ω_m > γ alone,
  so Ω = 0 is not enough. MgO/6-31G from `'HF'` (Mg 1s2s2p and O 1s frozen), whose TDHF has a degenerate pair of π
  modes at γ = 0.0201 Ha from A − B, has no positive eigenvalue at m = 0 and 0.10 of the largest modulus at m = 1
  (β = 100/Ha).
- `'hedin_exc_soft'`: the lowest excitation lies below `SOFT_MODE_OMEGA_CUT` = 0.05 Ha, the cut of the soft-mode split
  (below).
- `'hedin_exc_unstable'`: an excitation moves by more than `HEDIN_EXC_STABILITY_TOL`, or the smaller fit has no
  excitation.
- `'hedin_exc_complex'`: a determined excitation has |Im p| above `HEDIN_EXC_IMAG_TOL` = 1e-3 of Re p. Cycle 1 gives
  1e-13 to 1e-7 of Re p, the lowest excitation of cycle 2 on H2/6-31G 9e-7 to 1.3e-5.
- `'hedin_exc_negative_weight'`: a determined excitation's strength has a real part below −`HEDIN_EXC_WEIGHT_MIN` of
  the largest strength among the excitations (the poles with Re p > 0 and |Im p| < Re p that the fit holds).

Cycle 1 gives the Casida roots of TDHF from `'HF'` and of the RPA from `'H'` with their strengths, every root and no
flag: to 5.2e-14 Ha from `'HF'` and 2.2e-8 Ha from `'H'` (the temperature) on H2/6-31G at β = 100/Ha, and to 2.2e-9 Ha
on H2O/STO-3G (O 1s frozen) at β = 200/Ha. On MgO/6-31G the fit holds the imaginary mode 2.4e-6 Ha from γ and the
lowest real excitation, 0.0896248 Ha, 5.3e-8 Ha from Casida's. At cycle 2 on H2/6-31G (β = 100/Ha,
n_fermion = m_boson = 64, a vertex box of 32 by 16, so m_fit = 16) from `'HF'`, SG-I/L's lowest excitation is TDHF's
(0.551960 against 0.551961 Ha, moved 5e-5 Ha). Its L^(2) = D(Ω) L^(1), with D(Ω) = δG^(1)/δG^(0) the tangent of the
line at the transfer Ω (the section above), and D is regular at L^(1)'s poles, so SG-I/L keeps the start's excitation
energies at every cycle, with new strengths and D's own poles added. SG-Γ/W without its lag, equal to SG-I/L, does the
same. SG-Γ/W with its lag moves the lowest excitation to 0.542525 Ha (by 9.4e-3 Ha, where the fit moves it by
4.2e-4 Ha, so it is flagged unstable), and cycle-based I/L, which solves a new BSE at G^(1), to 0.570207 Ha (moved
8e-6 Ha). From `'H'` SG-I/L's lowest is the RPA's again (0.457275 against 0.457270 Ha) and SG-Γ/W's 0.431628 Ha, both
flagged unstable and `'hedin_exc_sign'` (SG-I/L's fit holds a pole of negative strength at 0.62 Ha). The higher
excitations of cycle 2 move by 5e-3 Ha and more: the data inside the box carry the fermion box's truncation (n_vertex
32 against 64 moves χ^(2) by 2 % of the cycle's change), which limits what 33 transfers determine.

**The soft-mode split.** The flags name a soft or unstable mode, they do not remove it. The soft-mode split of
`LinearResponse.soft_mode` ([Soft-mode triplet instabilities](soft-mode-triplets.md)) does: a soft TDHF mode leaves
the harmonic ladder, and the quantum levels of a collective coordinate along its orbital rotation, with the
Thouless–Valatin mass and the Hartree–Fock energy along the rotation as its potential, go back as poles. It acts on the
triplet block, and with `soft_mode_singlets` on the singlet block, of references whose A − B is positive definite, on
the lowest mode and every mode below `SOFT_MODE_OMEGA_CUT`, with the rest of their degenerate sets. χ^(n) is the
singlet density response. The triplets, where the split was built, come from the spin response of the next section
(`spin_response`), and MgO's mode, from A − B, is outside the split. A start whose L^(1) holds the split's levels in
place of a soft TDHF pole would carry them into every cycle of SG-I/L. It is not written.

Checked in `tests/test_hedin_cycles_excitations.py` and `tests/test_aaa_fit.py` (above). Not checked here: the
cycle-based schemes (cycle-based I/L's lowest excitation from `'HF'`, 0.570207 Ha, was measured outside the test),
cycle 3, and systems beyond H2, H2O and MgO. The triplets and the dimer's exact excitations follow in the next
section.

## Spin responses and Tier 4 of the excitations (milestone 6, stage C)

`MatsubaraBackend.spin_response(hist, n)` gives χ_s^(n)(iΩ_m), the spin-density response of cycle n, as a `Boson` of
kind `'chi_spin'` indexed like χ^(n): the response of the spin density s^P = Σ_pq F^P_pq ρ_pq to a source coupled to
s^Q. `spin_factors()` gives F^P = S B^P in the start's orbitals, with S = C^T σ C, σ = +1 on the system's up block and
−1 on its down block, and C the start's orbitals (σ commutes with every B^P, as both spin blocks carry the same
factors). For a closed shell χ_s^(n) is the triplet channel. It needs spin orbitals: a closed shell in spatial
orbitals holds the singlet channel alone, and `spin_response` refuses it. On both routes χ_s^(n) is cycle n's vertex
solved again with the source F^Q in place of B^Q (`solve_vertex`'s `source`), with the kernels and tangents that cycle
n used, on cycle n's legs and closed with F (`polarizability`'s `factors`):

- a solved vertex (cycle 1 of every scheme, every cycle of the cycle-based schemes): the same kernel at the same line.
- SG-Γ/W from cycle 2 on: F^Q + Σ_R Λ_s^R [(1 + D_s)⁻¹]_RQ, with Λ_s and Λ_H,s the tangents of its two pieces along
  the start's spin legs G^(0) Γ_s^(1) G^(0), and D_s their Hartree coefficients (`screening='linearized'` is
  refused).
- SG-I/L from cycle 2 on: L_s^(n) = (δG^(n−1)/δG^(0)) L_s^(1), as for χ^(n) with the start's spin legs.

The Coulomb interaction v couples to the total density alone. From a spin-symmetric start (its Fock matrix the same
in both spin blocks, as for every closed shell) the total density does not respond to a spin source, so nothing
screens χ_s and every Hartree term, D_s too, vanishes on a direction odd in the spin. A spin-polarized start (an open
shell from `'HF'`) couples the two channels: χ_s = P_ss + P_sc v (1 − P_cc v)⁻¹ P_cs, with P_ss, P_sc, P_cs and P_cc
the spin (s) and charge (c) blocks of the proper response. The I/L route solves with the whole kernel, its Hartree term
included, and holds the coupling. The Γ/W route's vertex holds Hedin's kernel without its Hartree term, and its W
screens the total density alone, so it gives P_ss. `spin_response` therefore refuses a Γ/W run from a start whose
Fock matrix F has an element of F_uu − F_dd or F_ud above `HEDIN_SPIN_SYMMETRY_TOL` = 10⁻⁸ Ha (u the up block, d the
down block): measured 0 for the closed shells and 0.50 to 0.63 Ha for the open shells (the dimer with one or three
electrons at U = t = 1, H/6-31G and H2+/STO-3G). With one electron the exact χ_s equals χ, since the down levels are
empty and both sources move the up density alike. On H/6-31G from `'HF'` the Γ/W route's χ_s^(1) was 48 % off χ^(1)
before the refusal. On the dimer with one electron at U = t = 1 the I/L route holds the identity at cycle 1 to 3.4e-10
(`tests/test_hedin_cycles_dimer_excitations.py`, check 5), and SG-I/L's cycle 2 misses it by the vertex box's cut
(3.8e-3, 8.2e-4 and 2.1e-4 at n_vertex = 16, 32 and 64, not asserted). Closing the Γ/W route with the coupling is left
for later, as nothing planned needs open shells.

From a spin-symmetric start Γ_s^(1) = F + δΣ^(0) along the spin legs, so the SG-I/L vertex Γ_s^(1) + δΣ^(n−1) − δΣ^(0)
is F + δΣ^(n−1), which is SG-Γ/W's spin vertex with D_s = 0: at cycle 2, where both hold the same Σ^(1), their spin
responses are equal, with or without the lag (1.4e-16 relative on the asymmetric dimer, where the singlet responses
differ by 9.6e-5 with the lag).
Cycle 1 is TDHF's triplet from `'HF'` and the bare pair energies from `'H'` (the RPA's triplet kernel vanishes).

**Tier 4 on the Hubbard dimer.** The dimer (t = 1, site energies 0 and 0 or 0 and 0.4t) against a full CI, both
starts, both channels, U = 0.1, 0.05 and 0.025, β = 20/t, n_fermion = 64, m_boson = 128, a vertex box of 32 by 32. At
half filling the density reaches one singlet, at (U + c)/2 with c = √(U² + 16), and the spin density one triplet, at
(c − U)/2. TDHF misses both by U²/8 (√(4 ± 2U) against 2 ± U/2 + U²/16) and the RPA by U/2. What a cycle's error
means depends on the scheme:

- The cycle-based schemes solve a new BSE at G^(1), so their poles move. The error of the strongest pole is U³ from
  `'HF'` and U² from `'H'` at cycle 2, one order above cycle 1's: slopes 2.96 to 3.02 from `'HF'` and 1.84 to 1.97 from
  `'H'` (cycle-based I/L in both channels on the symmetric dimer, both cycle-based schemes in the singlet on the
  symmetric and the asymmetric dimer), and their two routes' singlet responses agree to 1.3e-6 of the cycle-2 change.
- The SG schemes keep the start's poles (stage B), SG-I/L exactly and SG-Γ/W to the start's order, so the strongest
  pole of SG-I/L from both starts and of SG-Γ/W from `'HF'` keeps the start's error (SG-Γ/W's singlet pole from `'H'`
  moves near the exact one, slope 1.71, reported). Their χ^(n) is still right through the next order at every iΩ_m, and
  the missing shift sits on poles near the pair energies of G^(1), 2t + O(U²) on the symmetric dimer. From `'HF'`
  SG-I/L's second pole holds −U/4 of the start pole's strength in the singlet and +U/4 in the triplet: the shift U²/8
  over the distance U/2 between the poles. The first moment of the cluster of poles around 2t, Re[Σ s_k p_k / Σ s_k]
  over the poles p_k and strengths s_k, is then exact through the cycle's order. Its error is U³ from `'HF'` (slopes
  2.86 to 3.00) and U² from `'H'` (1.86 to 2.06). The poles themselves are not the exact excitation's.
- From `'H'` the SG schemes' cycle-2 spectra are far from one pole: SG-I/L splits the singlet's strength into two
  halves (at the RPA's pole and at the pair energy), SG-Γ/W into a complex pair between them (`'hedin_exc_complex'`),
  and in the triplet both hold a near double pole at 2t whose two strengths nearly cancel (41 U and −40 U at
  U = 0.05, `'hedin_exc_negative_weight'`), since the RPA's triplet pole and the pair energy of G^(1) are both 2t + O(U²).
- χ's error at |m| ≤ 3, divided by U (each factor carries √U), falls one order per cycle in every scheme. The grids
  leave a U² part in χ^(2) that falls as the box grows (SG-I/L's singlet slope from `'HF'` 2.1, 2.5, 2.8 and 2.9 at
  n_vertex = 8, 16, 32 and 64), so the box of 32 is the smallest that shows the order. The coefficient fits of
  2026-12-08 tie it to n_vertex alone: its coefficient in that d_chi is 2.7e-3, 4.4e-4, 9.9e-5 and 1.5e-5 at
  n_vertex = 16, 32, 64 and 128 (the fit from U²), n_fermion, m_vertex and m_boson move it by 9 % at most, and at
  n_vertex = 32 it holds 26 % of d_chi at U = 0.025.

So "each cycle's error one order up" holds for the excitation energies of the cycle-based schemes and for the first
moment of the SG schemes' strength, not for the SG schemes' poles. Checked in
`tests/test_hedin_cycles_dimer_excitations.py` and, for the cycle-based schemes, the asymmetric dimer and the third U,
in
`tests/test_hedin_cycles_dimer_excitations_full.py` (above). Not checked: cycle 3 (SG-I/L's cycle 3 at these grids
takes more than two minutes on one thread), the spin response of `hartree='linearized'` runs and of `other_hartree`'s
histories, and molecules (the FCI panel is stage D).

## The D(0) proxy (milestone 6, stage D)

`excitations.static_ratio(chi_n, chi_1)` gives the eigenvalues r of χ^(n)(0) [χ^(1)(0)]⁻¹, with χ^(n)(0) cycle n's
static response in the factor basis (`density_response` for the singlet, `spin_response` for the triplet, at Ω = 0) and
χ^(1)(0) the start's. With −χ^(1)(0) = V diag(s) V^T and s_max the largest absolute s, the modes kept are those
whose s exceeds `HEDIN_STATIC_RATIO_RCOND` times s_max, and r are the eigenvalues of S^(−1/2) V^T (−χ^(n)(0)) V S^(−1/2)
over them (S the kept s), so that r = 1 at cycle 1. r > 1 marks a cycle that softens a mode (a larger static response,
from a lower excitation or a stronger one), r < 1 one that stiffens it. For SG-I/L, χ^(n) is the closure of D L^(1),
with D = dG^(n−1)/dG^(0) and L^(1) the start's legs, so r is the spectrum of D(0) seen through the factors. D(0) is the
zero-transfer Jacobian of the map from the start to cycle n − 1, and its eigenvalues above 1 are the directions the
SG cycles amplify. r is its cheap form: it costs the two responses and an eigenvalue problem of the factors' size.
`static_ratio_of(alg, hist, n, channel)` reads both responses of a run.

Two kinds of mode are left out. A mode that no static field moves (the total charge, or the total spin, of a gapped
system at a low temperature) has s near 0 and would give 0/0. It keeps a thermal remnant of about x exp(−x/2) of the
largest mode, with x = β gap (β the inverse temperature, gap the start's gap), as the levels lie half a gap from the
chemical potential: 9.1e-8 on the dimer at x = 40, where the estimate gives 8.2e-8. The cut drops it only for x above
about 35. The default x = `HEDIN_BETA_GAP` = 56 leaves 4e-11, but milestone 4's IP benchmark ran x = 30, where the
remnant is about 9e-6 and would be kept, so `static_ratio_of` raises `'hedin_static_thermal'` wherever the estimate
exceeds the cut. And a stable start's −χ^(1)(0) is positive semidefinite, so a mode with s below
−`HEDIN_STATIC_RATIO_RCOND` s_max lies past an instability of the start (a mode of TDHF turned imaginary through a
negative eigenvalue of A + B, A and B the Casida blocks). Its ratio is not measured: it is left out, counted in
`StaticRatio.unstable` and flagged `'hedin_static_unstable'`. Checked in `tests/test_hedin_cycles_static_ratio.py`
(above). Not checked: molecules, cycle 3, a real start past an instability (only synthetic responses), and how r
behaves near a soft mode.

## What it leaves out

- Cycle 3's Tier 4 from `'HF'` as a test: at the dimer test's grids the boson grid's cut of the second-order
  self-energy (U², as m_boson⁻³) hides cycle 3's U⁵ error. With the cut removed per frequency (m_boson up to 512) and
  the vertex box over the fermion grid it is U⁵ on the asymmetric dimer (slopes 4.94 and 5.00, ADA job 1264980), and on
  the symmetric dimer U⁵ up to the transfer box, which acts there at about U⁴ and is not converged at m_vertex = 64
  (slopes 4.92 and 4.87). A test would need those grids, and test_hedin_cycles_dimer asserts cycles 1 and 2.
- Cycle 4 and beyond on the Matsubara axis, refused before any work. Cycle 3 of every scheme is written (stages A
  to D) but has not run beyond the two-orbital models, H2/6-31G and He/cc-pVDZ (6 to 11 minutes on 7 cores at the Tier
  2 grids, 1500 to 3100 times cycles 1 and 2, ADA job 1263566): the SG schemes' second-order pair densities make
  it about 570 times cycles 1 and 2 on H2/6-31G, and the cycle-based schemes' nested solves 70 to 180 times on the
  dimer's small grids and about 100 to 300 times the SG schemes' cycle 3 on H2/STO-3G (84 to 312 s on 7 workers). ADA
  job 1263876 ran the dimer's Tier 4 at cycle 3 with the box over the fermion grid, the two identities at cycle 3 on
  larger boxes and Tier 2 of the cycle-based schemes at cycle 3, at 7972ca7, before milestone 5's review fixes. Job
  1264174 reran its Tier 4 rows from `'HF'` at n_vertex = 64 and the SG lag identity at m_vertex = 32 on the fixed
  code, and job 1264980 the Tier 2 rows of all four schemes and the runs that settled the readings above (m_boson =
  512 with the complex errors per frequency, m_vertex = 64 on the symmetric dimer, the lag rows at m_vertex = 64 and
  with the vertex box over the fermion grid, the cycle-based routes with that box at m_vertex = 8). Still to run on the
  fixed code: SG-Γ/W's Tier 4 rows at n_vertex = 16 and 32 and from `'H'`, the cycle-based routes with the full fermion
  box at m_vertex = 2 and 4, and a larger transfer box on the symmetric dimer.
- Open shells in spatial orbitals (spin adaptation is for closed shells, open shells run in spin orbitals), the
  spin response of an open shell on the Γ/W route (refused, the section on spin responses), active spaces beyond 16
  orbitals, quasiparticles beyond the diagonal approximation, the comparison with explicit second- and third-order
  self-energies, and the comparison with BSE(2) beyond its kernel (its excitation energies, and BSE(2)@GW).
- Stage D's benchmark of the excitations against FCI excited states on the FCI panel, and a per-root rule that
  accepts an excitation only when it is stable under the fit and under a larger box.
- The whole IP panel continued again with the AAA, the default since 2026-12-08 and better conditioned than the
  Thiele–Padé, whose rounding the panel's quasiparticles carry at about 1 meV (ADA job 1273616 did SG-I/L's cycle 2
  on 16 labels), and a cycle 2 that holds on small-gap ionic molecules (the SG schemes
  overcorrect or lose their roots there, and MgO/6-31G, whose reference is unstable, fails).
- A Dyson line that holds the electron count (the options `hartree='linearized'` and `screening='linearized'`
  put the count right in the Hartree term and in SG-Γ/W's screening only), the tangent of the linearized
  density (so `lag=False` and the SG schemes' cycle 3 refuse it), and a screening that conserves charge in the
  cycle-based schemes.
- The treatment of instabilities: the cycles run through them, and an unstable density channel is flagged
  (`'hedin_exc_sign'`), but it is not replaced. A start with the soft-mode split's levels is not written.
- Counts say how many diagrams a cycle holds, not which ones, and nothing about accuracy, signs,
  cancellations or convergence at finite coupling.
- The Hartree–Fock start with its exchange self-energy held fixed (G0W0@HF as cycle 1) is not a start
  here.
