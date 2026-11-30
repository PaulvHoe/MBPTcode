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
values of every scheme, and the finite-basis backend on the Matsubara axis, which runs cycles 1 and 2 of
every scheme in spin orbitals, or for a closed shell in spatial orbitals (the Hubbard dimer, H2, He and
one-electron systems are tested). Cycle 3 and beyond and larger molecules are the next stages.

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
symmetry-broken solution 0.37 Ha from the RHF's HOMO. The HF start's levels are checked against those of a
closed-shell RHF reference, and a difference above `HEDIN_START_REFERENCE_TOL` = 1e-4 Ha raises
`'hedin_start_off_reference'`, which reaches every run on that backend), the grids (`grids.py`) and the operations
and their tangents (`backend.py`, `tangents.py`). Everything lives in the start line's orbitals, at the
inverse temperature β, with the chemical potential μ in the middle of the start's gap. ν_n = (2n + 1)π/β
is a fermionic and Ω_m = 2mπ/β a bosonic Matsubara frequency. The Coulomb interaction is factorized,
v = Σ_P B^P B^P over N_aux factors (an exact eigendecomposition of the (ij|kl) matrix), so a polarizability
or a screened interaction is an N_aux × N_aux matrix at each Ω_m, and W = Σ_PQ B^P M_PQ B^Q with
M = (1 − P)^(−1). `Numerics.hedin.factor_cut` cuts the factors of every response (see the options).

**Speed.** Every sum of the backend and the tangent engine is a matrix product with a long inner dimension.
A sum over the factors of L^Q T R^Q is one four-index map (`backend.sandwich`, `apply_sandwich`), a pair sum's
part beyond the model line one N² × N² map per transfer, kept with the line, and the term of the perturbed line
in a self-energy's tangent sums its two ends over w and the factors into one N² × N² map per ν before it meets
the static part of the direction (`tangents._pair_operator`), which needs about N/(2 N_aux) of the products of
the earlier form. The transfers of the vertex box are independent and run over workers (`n_workers`, each
on a contiguous range, BLAS at one thread under them, the same numbers bitwise at every count): forked processes
where the platform forks (`Base.utils.parallel.processes`), which share what the backend built before the fork and
write their rows of one result in shared memory, else threads, which stop gaining at about two (Ne/6-31G: 181, 112,
89, 114 s on 1, 2, 4, 8 threads, ADA job 1261145). Where time reversal holds (a real Hamiltonian, and a direction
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
tangent of the level functional there.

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
through such a crossing and beyond it, finite, where they describe an unstable reference. Their
treatment by the soft-mode split is a later stage. Near a crossing in a channel the sources do drive,
only the GMRES of a kernel at fixed form is checked: it slows and is flagged when it stops short. The
static pair-space solves (the start's BSE, the SG cycles, the static vertex tangents) have no check, so
there they return the inverse of a nearly singular matrix, unflagged.

## Options

`run_cycles(alg, scheme, start, cycles, lag=True, hartree='line')`:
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

`zero_d.ZeroDBackend(loop_weight=1, coupling=0, order=8, eps_order=1)`:
- `loop_weight`: ℓ,
- `coupling`: the point y_0 of the expansion, 0 for exact power series,
- `order`: the truncation in y, which at a finite coupling must be at least the number of
  derivatives along the map (cycles − 1 for the SG schemes),
- `eps_order`: the order of the fixed-form variable ε, at least the number of cycles of a
  cycle-based scheme and at least 1.

`matsubara.backend.MatsubaraBackend(system, start, numerics=None, w_order='4,1', n_workers=None)`:
- `system`: a `systems.System` (`hubbard_dimer(t, U, eps, nelec, spin_adapted=False)`,
  `from_pyscf(mf, spin_adapted=False, ncore=0)`, `spin_orbital(h, factors, nelec, reference=None)`,
  `spatial(h, factors, nelec, reference=None)`). `from_pyscf` keeps the mean field as the system's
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
  in place of `box_gap`. m_boson is kept at `HEDIN_BOSON_BOX_RATIO` = 8 times
  m_vertex at least (on H2 the routes' identities lose a factor 10 when the box is a quarter of the boson
  grid), and n_fermion at n_vertex at least. `n_fermion`, `n_vertex`, `m_boson` and `m_vertex` given as
  counts override the cutoffs and are taken as given, so the two rules then hold only between the counts
  that follow the cutoffs, and a box from `box_gap` or `box_span` that does not fit an explicit grid is
  refused (`Grids.from_section` also refuses `box_span` without the span, which the backend always gives). Keep
  n_vertex ≥ m_vertex when setting the box (mirroring a vertex shears its box by up to m_vertex, and a box
  narrower in ν than in Ω breaks the symmetry of P^(2)). Then `bse_tol` and `bse_max_iter` (the GMRES of a
  kernel at fixed form, 1e-10 relative in at most 300 inner iterations, in restart cycles of
  `HEDIN_BSE_RESTART` = 60), `scf_tol` and `scf_max_iter` (the start's SCF), `qp_pade_points` (the
  Matsubara points of the quasiparticle continuation, `HEDIN_QP_PADE_POINTS` = 64), and `factor_cut` (None,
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
  the values test the tangents only without a cut. The cutoffs aim at about 10 meV in the self-energy at full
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
    β = 30 over the gap, against each molecule's largest box): at 1.8 times the gap cycle 2 moves by 90 to
    165 meV on He/cc-pVDZ, 167 to 537 meV on Ne/6-31G and 17 to 172 meV on Ar/6-31G, and twice the span of
    the start's levels brings it within about 10 meV (He within 2.5 to 4.4 meV at 8.2 Ha, span 3.4 Ha, Ne
    within 4 to 10 meV at 8.1 Ha, span 3.9 Ha, Ar's HOMO within 4 meV at 4.1 Ha, span 2.0 Ha). Small boxes
    also leave most quasiparticles flagged `'hedin_qp_unstable'`, converged ones rarely. The convergence is
    not a clean power law (Ar's HOMO−1 moved more from 4 to 8 Ha than from 2 to 4), so the box is not
    extrapolated. The benchmark runs `beta_gap=30`, `box_span=2` and `factor_cut=1e-4`: the cut moved stable
    quasiparticles by under 2 meV against 1e-6, and β = 30 over the gap halves every count against 56 (on
    He, Ne and Ar the benchmark also runs 56 at the same box). The default stays at 1.8 times the gap for the
    tests: twice the span costs the panel's 16-orbital ionic active spaces 30 to 1200 node-hours each.

  The counts grow with β, so a small start gap makes every cutoff expensive (H2/6-31G from
  `'H'`: β = 166, 2111 fermionic and 396 bosonic frequencies). A `Grids` is read as a `hedin` section with
  those counts and every other setting at its default. The tangent engine's working set follows
  `numerics.layout.tile_gb` (0.25 GB when it is None).
- `w_order`: `'4,1'` (the default) reads Σ_xc with W(4,1), `'1,4'` with the printed W(1,4).
- `n_workers`: workers over the transfers of the vertex box (`MatsubaraBackend.transfer_workers`), forked
  processes where the platform forks and threads elsewhere. None takes `OMP_NUM_THREADS`, and 1 where it is unset,
  so a run that sets neither is serial. Never more than the CPUs this thread may run on or the transfers
  (`threads.resolve_workers`), nor than the job's memory holds at one transfer per worker. Every number is the
  same bitwise at any count. Each worker holds its own transfer's tangent arrays, one block of boson frequencies.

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
`screening='linearized'` outside SG-Γ/W or with `lag=False`, and `screening='linearized'` on a backend
without `linearized_polarizability` (a TypeError). The helpers refuse the same,
and a non-integer ℓ or an order below 1 for the counts, before any cycle. The 0-D backend refuses a sum
of objects that carry different powers of G^(0) and a jet too short for the derivatives asked of it. A
`System` refuses a spin other than the integer 1 or 2, an odd electron count with spin 2, and a reference
density or levels of the wrong shape, symmetry or trace, and `from_pyscf` refuses occupations that do not
match the mean field's orbitals and spin adaptation of an open shell, and an `ncore` that is not a
non-negative integer, that reaches the highest occupied orbital or a core orbital not doubly occupied, that
splits a degenerate level (closer than `QP_DEGENERACY_TOL`), or that comes with a mean field without
occupations. The Matsubara backend refuses an
unknown `w_order`, an `n_workers` that is not None or a positive integer, a `hedin` section (or `Grids`)
with a non-positive or non-finite β, cutoff or count, a `factor_cut` outside (0, 1), a
vertex box outside its grids, or fewer than 4 `qp_pade_points`, a `run_cycles` start other than the one it
was built on, and a start without a gap (the Hartree start of a one-electron system, whose level is
degenerate and half filled), before any cycle. Before a run of two or more cycles, `run_cycles` calls
`MatsubaraBackend.check_memory`, which refuses a run whose tangent engine would not fit this job's memory
at one transfer at a time: per transfer up to `HEDIN_MEMORY_ARRAYS` = 10 arrays of one block of boson
frequencies, N_aux² N² complex numbers per frequency (measured on Ne/6-31G, 8.3 MB a frequency of the block against
0.86 MB an array), with N_aux the number of Coulomb factors (after `factor_cut`) and N of orbitals, plus three
pair maps of N⁴ per boson frequency (the start line's, and a line with a frequency-dependent self-energy's map
and its part beyond the model) and a tangent's part on the vertex box twice ((2 m_vertex + 1) N_aux 2 n_vertex N²
complex numbers), against the job's SLURM share, else `HEDIN_MAX_MEMORY_MB` = 4000. More workers are taken only
as far as that memory holds them. At the default tile a transfer holds at most about 2.5 GB, where the whole boson
grid at once (before 2026-11-30) took 231 GB a transfer on MgO/6-31G at a box of twice its level span. A start
whose SCF does not converge raises.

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
default 74), and a larger β removes it. The 0-D backend raises none.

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
`w_order` changing neither the cycle-1 tangents nor the kernels at fixed form, the `hedin` section and
the flag, the triangles at Ω ≠ 0 on the cycle-1 line against brute-force sums (to 1e-9, limited by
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

The slopes carry each scheme's next order (SG-I/L from `'H'` has a U⁵ term of about −0.06 U⁵). SG-Γ/W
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

`tests/test_hedin_cycles_tier2.py` (fast, 19 s, in spatial orbitals): TEST_PLAN's Tier 2 on small
molecules, which needs no reference. The two-electron integrals are scaled, v → λv, the start is rerun at
λ = 0.1, 0.05 and 0.025, and ‖X‖ is the Frobenius norm of X over the four lowest frequencies and all
orbitals of the run (the spatial orbitals of one spin block, 1/√2 of the spin-orbital norm) (the largest element is not smooth in λ once the element that holds it changes). Then
‖Σ^(n) − Σ^(n−1)‖ must scale as λ^n from `'H'` and as λ^(n+1) from `'HF'` (n = 1, 2), and cycle 2 of two
schemes must differ as λ³ from `'H'` and as λ⁴ from `'HF'`, where the 0-D counts of every scheme agree with
the exact ones through v² and v³. The two cycle-based schemes are equal at cycle 2 and are not paired.
With s₁ the slope of log ‖X‖ against log λ between 0.1 and 0.05 and s₂ the slope between 0.05 and 0.025,
the extrapolated slope 2s₂ − s₁ removes the next order, and the successive cycles are read from it (within
0.01 on H2/STO-3G and H2/6-31G). The scheme differences are read from s₂ alone, with a bar that still
separates their power from the one below, since the two routes' cut enters them one order early: from
`'H'` SG-I/L against the cycle-based schemes carries a λ² part 1.6e-3 of the cycle's own λ² change on the
file's grids (s₁ = 2.84, s₂ = 2.71). The measured s₂ run from 2.71 to 2.96 from `'H'` and from 3.93 to 4.01
from `'HF'`. On He/cc-pVDZ the `'HF'` difference of the SG schemes carries a λ³ part (slopes 3.93 and 3.88),
reported and not asserted: the transfer box cuts a λ³ term from both schemes
(next paragraph), and He's box of 4 transfers reaches 1.26 Ha, below its lowest excitation at 1.96 Ha.
Boxes of 8 and 12 take its extrapolated slope from 3.72 to 3.91 and 3.96 (largest element, on ADA). On ADA the cycle-based schemes on H2/6-31G and He/cc-pVDZ follow the same orders
(largest element: successive cycles within 0.01, differences extrapolated to 2.96 to 3.01 and 4.00 to
4.03).

`tests/test_hedin_cycles_two_electrons.py` (slow, about 7 minutes, on ADA): two-electron molecules against
exact diagonalization, the dimer's Tier 4 on molecules, in spatial orbitals (the exact problem is set up in
spin orbitals and one spin block taken). The interaction is scaled as in Tier 2, and the
error of a cycle is the Frobenius norm of [G^(n)]^(−1) − [G_exact]^(−1) at the four lowest frequencies,
with G_exact the T = 0 Lehmann G. It must scale as the cycle's first wrong order: λ² (cycle 1) and λ³
(cycle 2) from `'H'`, λ³ and λ⁴ from `'HF'`. The dynamic part of the cycle-2 vertex is second order, so
the transfer box cuts a λ³ term, the order that cycle 2 from `'HF'` must get right. At the default box
cycle 2 from `'HF'` on H2/STO-3G therefore scales as λ³ (extrapolated slopes 2.84 and 2.94 for the two SG
schemes), and with the error extrapolated to an infinite box from the boxes 24, 36 and 54 (Richardson with
the measured exponent, 2.7) it scales as λ⁴. The file checks cycles 1 and 2 from `'H'` and cycle 1 from
`'HF'` at the default box (16 transfers) on H2/STO-3G (cycle-based Γ/W included) and H2/6-31G, on a box of 8
at β = 30/Ha on He/cc-pVDZ, and cycle 2 from `'HF'` on H2/STO-3G on the extrapolated box. Every extrapolated slope comes within 0.06 of its order.
He needs a larger boson grid than H2 (m_boson = 128 at β = 30/Ha): with 64, cycle 1 from `'HF'` carries a λ²
cut of 1.2 % of its second-order self-energy (extrapolated slope 2.41 where 3 is due).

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
diagonalization, the option changes cycle 2 at λ³ from `'H'` and λ⁵ from `'HF'` and cycle 1 not at all,
the refusals, and `other_hartree` against the second run, both ways, for every scheme from both starts (to
5e-15), with its refusals.

`tests/test_hedin_cycles_screening_option.py` (fast, 23 s): `screening='linearized'` on H2: the linearized
line's density response against f(0) + f′(0) of the bubble on the Dyson line with εΔΣ, ε the scale of the
self-energy change (1.0e-10 from `'H'`, 1.5e-12 from `'HF'`), the net charge of the screening's response from
`'H'` falling below a tenth of the Dyson line's at a box of 32, P_lin − P^(2) scaling as λ² and λ⁴ and Σ^(2)
changing at λ⁴ and λ⁶ (extrapolated slopes 1.97, 3.97, 4.00 and 6.00), `other_hartree` keeping the screening, and
the refusals.

`tests/test_hedin_cycles_speedups.py` (fast, 20 s): the contractions as matrix products against einsum, the
cut keeping the leading eigen-directions of the integrals (H2O/6-31G, 77 to 53 factors at 1e-4, to 1e-15), the cut
on the responses only (He/cc-pVDZ: the start's levels and Σ^(0) bitwise those without the cut and no flag,
cycle 1 the same through both routes to 1e-16, and the grid-edge gap of 3.6e-7 between SG-Γ/W without its lag
and SG-I/L moved by 1.8e-9 where the cut moves Σ^(2) by 2.9e-6), the transfers over two workers (forked
processes) bitwise the serial runs (SG-Γ/W, SG-I/L and a cycle-based kernel at fixed form on H2/6-31G),
`transfer_workers` (1 without `OMP_NUM_THREADS`, at most the transfers, and 1 where the memory holds one
transfer), the refusals, the transfers −m filled from +m against the full box to 1e-13 (measured 5.6e-15: SG-Γ/W
and SG-I/L from both starts, w_order '1,4', spin orbitals, both cycle-based schemes on the dimer), a complex random
direction computed in full, blocks of a few boson frequencies against one block (2e-16), the memory model's block,
and the eigenbasis transforms skipped only where a line's eigenvectors are the identity. `tests/test_processes.py`
(fast, 1 s) holds the forked workers: the ranges, the children's rows bitwise the serial ones at 1 to 3 workers,
and a failing child raising in the parent with its traceback.

`tests/test_hedin_cycles_active_space.py` (fast, 2 s): the frozen-core active space of `from_pyscf(...,
ncore=k)` against `GW.fci_vertex_split`'s on H2O/6-31G with ncore = 1 (one-body matrix and integrals equal, to
0 and 1.3e-15), the HF start reproducing the active levels mo_energy[1:] (7.2e-10 Ha) in both spin forms,
cycle 1 on LiH/STO-3G with ncore = 1 against the house pole sums on the active space (4e-6 Ha), and the
refusals.

`tests/test_hedin_cycles_spin_adapted.py` (fast, 8 s): the spatial form against the spin-orbital one,
every scheme from both starts on H2/STO-3G and the asymmetric dimer (Σ^(n), n = 0, 1, 2, equal to both spin
blocks to 1.3e-12 at most, asserted below 1e-11, nothing between the spins), `hartree='linearized'` the
same, the diagnostics the same (the spin-orbital start BSE the smaller of the singlet and triplet), and the
refusals (an odd electron count in spatial orbitals, a spin other than the integer 1 or 2, occupations that
do not match a mean field's orbitals, spin adaptation of an open shell).

`tests/test_hedin_cycles_quasiparticles.py` (fast, 12 s): cycle 1's quasiparticles against the house pole
sums on H2/STO-3G and He/cc-pVDZ from both starts (to 1e-4 Ha, measured 3.6e-5 at most, every root finite),
the flags on a known self-energy (one pole of positive weight: the exact root to 1e-8 and no flag, one of
negative weight near the root: flagged, a half fit made to see the pole 0.05 Ha away: unstable, and a pole
that leaves no root: a non-finite energy with `'no_root'` and `'hedin_qp_unstable'`). 31 weak poles spread
irregularly within 0.4 Ha are reported, not asserted: flagged unstable on the workstation and not on ADA, because
the continuation (Thiele, greedy order, double precision) amplifies rounding, and its greedy order breaks near-ties
apart differently on the two machines. The same amplification moves the cycle-2 quasiparticles by up to about 1 meV
at the benchmark's grids when Σ^(2) changes by rounding (1e-16 relative), and by tens of meV on roots flagged
unstable. `top_occupied` on
Ne/6-31G (the 2p and 2s levels, in both spin forms) and H2/STO-3G, and cycle 2 of the SG schemes on
H2/STO-3G against exact diagonalization, reported.

`tests/test_hedin_cycles_diagnostics.py` (fast, 2 s): the diagnostics on H2/STO-3G against numbers built
another way: both start BSEs from both starts (and the triplet channel in spatial orbitals) against
min |eig(1 − K χ(0))| from the integrals and the start's levels alone, `dyson_min` against
1 / max ‖G^(n) [G^(0)]⁻¹‖ from the lines, `screening_min` against the rebuilt P^(2), the Hartree-feedback
factor 1 at cycle 2 with the lag and not without it, the excess charge, the bubble charge, and the thermal
flag `'hedin_line_near_mu'` at β = 20/Ha but not at the default β.

## Quasiparticle energies

`matsubara.quasiparticles.quasiparticles(alg, hist, n, orbitals=None)` gives the quasiparticles of cycle n
of a run (by default the highest occupied and lowest empty start orbital, and `top_occupied(alg, count=2)`
names one orbital for each of the highest occupied levels, degenerate orbitals and the two spins of a level
counted once, as the FCI vertex split names the HOMO and the next lower level), each a `Quasiparticle` with its
energy in Ha, its dimensionless weight Z, whether a finite root with Z in (`QP_WINDOW_Z_MIN`, 1] was found,
and its flags as {'flag', 'message'} entries. In the diagonal approximation the energy of orbital p solves
w = e_p + ΔΣ_pp(w), with e_p the start's level, ΔΣ = Σ^(n) − Σ^(0), its static part exact and its
frequency-dependent part continued from the lowest `Numerics.hedin.qp_pade_points` Matsubara points with ν > 0
(`HEDIN_QP_PADE_POINTS` = 64) by a Thiele–Padé fit (`PadeFit`). The root of largest weight is kept
(`solve_qp_equation_pole_strength`, whose `'no_root'` and `'z_outside'` are recorded with the others). Two
checks raise named flags (`HedinContinuationWarning`): `'hedin_qp_negative_weight'`, a positive Im of the
continued ΔΣ_pp on w + iη near the root, as integrated weight, with η = `HEDIN_QP_ETA` = 0.01 Ha, which a
cycle's vertex can hold and a poor fit can make, and `'hedin_qp_unstable'`, when the root moves by more than
`HEDIN_QP_STABILITY_TOL` = 1e-4 Ha as the fit keeps the lowest half of its points, or either fit has no root.
Cycle 1 equals the house pole sums' roots (G0W0 from `'H'`, Σ_TDHF@L_TDHF from `'HF'`) to the Matsubara grid's
own error (2.4e-6 to 3.6e-5 Ha on H2/STO-3G and He/cc-pVDZ at the defaults). Against exact diagonalization on
H2/STO-3G, the errors of the HOMO quasiparticle energy (a positive error is an ionization energy that is too
small) are, from `'HF'`, +128 meV at cycle 1 and +65 meV (SG-I/L, half of it) and +99 meV (SG-Γ/W) at cycle 2.
From `'H'` cycle 2 is worse than cycle 1 with the default Hartree term (+49 meV to +336 and +282 meV), and
`hartree='linearized'` takes it to −2 and −56 meV. Each of these four cycle-2 HOMOs from `'H'` is flagged
`'hedin_qp_unstable'`, so they are not results. The LUMOs (a positive error is an electron affinity that is
too small) carry no flag and say the same: +210 meV at cycle 1, +268 and +289 meV at cycle 2 with the default
Hartree term, −68 and −47 meV with `hartree='linearized'`. So the excess charge of the cycle-1 line was most
of the error. From `'HF'` SG-I/L's cycle-2 continuations raise the negative-weight flag, SG-Γ/W's none.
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

## What it leaves out

- Cycle 3 and beyond on the Matsubara axis: the tangent of a self-energy built on a frequency-dependent
  vertex, and the kernels of a kernel, are not written yet (`NotImplementedError`).
- Open shells in spatial orbitals (spin adaptation is for closed shells, open shells run in spin orbitals),
  molecules beyond He/cc-pVDZ, quasiparticles beyond the diagonal approximation, excitation energies, the
  comparison with explicit second- and third-order self-energies, and the comparison with the BSE(2) routes.
- A Dyson line that holds the electron count (the options `hartree='linearized'` and `screening='linearized'`
  put the count right in the Hartree term and in SG-Γ/W's screening only), the tangent of the linearized
  density (so `lag=False` and cycle 3 refuse it), and a screening that conserves charge in the cycle-based
  schemes.
- The treatment of instabilities: the cycles run through them, but an unstable channel is not replaced.
- Counts say how many diagrams a cycle holds, not which ones, and nothing about accuracy, signs,
  cancellations or convergence at finite coupling.
- The Hartree–Fock start with its exchange self-energy held fixed (G0W0@HF as cycle 1) is not a start
  here.
