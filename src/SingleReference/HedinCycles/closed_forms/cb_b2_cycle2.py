"""Cycle 2 of the cycle-based scheme from (HF) with the kernel of BSE(2) (CB-B2) at T = 0 in closed form: Sigma^(2) as
a finite pole sum, the self-energy that follows the second-cycle BSE(2) of van Hoegaerden and Foerster.

The derivation is ~/Documents/Soft mode GW/sg_vs_cycle_based_2026-12/COMPARISON.md (sections 2 and 3, Eqs. E5c to E16
and its Table 1), built on SG-I/L's closed form (`sg_il_cycle2`), whose symbols, conventions and machinery this module
keeps. In short,

    Sigma^(2) = Sigma_HF[G~] + Sigma_A + Sigma_B,      Sigma_A = i v G~ K L,      Sigma_B = i v G~ K_c L,

with
- G~ the quasiparticle line of cycle 1, the paper's approximation (i): the start's orbitals and occupations, unit
  weights and the levels eps~ (`levels`), the quasiparticle energies of cycle 1 from (HF), the paper's
  Sigma_TDHF@L_TDHF (`cycle1_levels`). Its density is the start's, so Sigma_HF[G~] = Sigma^(0) and Sigma^(2) -
  Sigma^(0) = Sigma_A + Sigma_B has no static part, unless the density of Sigma_HF is updated (`density`, below).
- K the start's (HF) kernel and K_c = i delta Sigma^(1)_c[G] / delta G at G~, the derivative of cycle 1's correlation
  Sigma^(1)_c[G] = i v G K L_k[G] with its response L_k the bare L_0 (kernel='L0', the paper's approximation (ii)) or
  cycle 1's TDHF L^(1) kept (kernel='L1'). Approximation (iii) is void from (HF).
- L the response that closes Sigma^(2) (`response`): the bare L_0 on G~ ('L0'), or BSE(2)'s ('L2'): the Casida
  problem at eps~ with the kernel K + K_eff, K_eff the static effective kernel (approximation (iv)) of the same choice
  of kernel, the paper's A(2) and B(2) for 'L0' and `FirstCycleKernel`'s blocks at w = 0 for 'L1', built by MBPTcode on
  the start's response factors (`static_kernel_blocks`). 'TDHF' (the kernel K alone at eps~) is a check.
- the vertex end (`vertex`). The pair (t, q) of the closure orbital t and the external index q is general, and K_c
  acts on it at fermion frequencies, where the paper's kernel is particle-hole and static. 'dyn' (P-dyn, COMPARISON.md
  section 3.3): the dynamic K_c on every pair, closed with the response's three-point form, Sigma_B = i v G~
  (delta Sigma^(1)_c / delta G)[G~ Gamma G~], Gamma = g + Kseed drho the vertex of the response's seed (Kseed = 0 for
  L_0, K + K_eff for BSE(2)). 'ph' (P-ph, Eq. E12): K_eff at the vertex end on the particle-hole pairs, so that
  Sigma^(2) - Sigma^(0) is cycle 1's form with the response's bosons and K + K_eff in the residues.

The closed form is SG-I/L's with COMPARISON.md's Table 1:
- The kernel's bosons m (the satellites of the legs, the inner bosons of the derivative): the bare pairs (jb) at
  eps~_b - eps~_j with X = e_jb and Y = 0 (kernel 'L0'), or TDHF at eps~ (kernel 'L1'). For bare pairs the ends of
  the boson part are gamma+-_m = J_n [Gamma, rho+-_m], without [kappa_m, drho] and K D+-_m (no kernel inside L_0),
  and the two-boson terms vanish (their couplings <V|gamma-_T> and <V~|gamma+_T> are zero for any seed), so they are
  not carried. K D+-_m stays in the rows (km), q and (cm), q, where K is Sigma^(1)_c's own vertex end.
- The seed: the response's bosons S (Omega_S, X^S, Y^S, `sOm`, `sX`, `sY`) in drho and in the poles +-Omega_S of the
  vertex, with the fields Kseed rho+-_S in the blocks other than PP. The PP block is g + K drho under 'dyn' (Sigma_x
  and Sigma_A: the vertex end holds K_c there, not K_eff) and g + (K + K_eff) drho under 'ph'. With BSE(2)'s seed under
  'dyn' only the hole-hole and particle-particle elements of the fields reach the other blocks (through J_n and the
  line block), so K_eff enters Sigma_B through BSE(2)'s bosons alone.
- The levels eps~ in the satellites, the legs and the closure.
- The closure: G~ with the outgoing leg (Eq. E15), the eigenpairs of H~ = [[diag eps~, Cb], [0, diag D]] in closed
  form: E = (eps~_u, D_y), R_u = e_u, R_y = e_y + sum_t Cb_t,y / (D_y - eps~_t) e_t, L_u = e_u + sum_y Cb_u,y /
  (eps~_u - D_y) e_y, L_y = e_y, f_u = 1 for an occupied u and f_y = 1 for a hole satellite (2h1p). SG-I/L's closure
  is H1 = the same with the incoming coupling C in its lower left, whose Dyson line absorbs the outgoing satellites;
  here they stay. closure='dyson' keeps H1, which with kernel 'L1' at the start's levels is SG-I/L's line (a check).

Pole families of Sigma_B under 'dyn' (COMPARISON.md section 3.5): A at eps~_u -+ Omega_S, B at D_y -+ Omega_S (the
outgoing satellites, not absorbed), C at D_y (the incoming ones), and with kernel 'L1' the two-boson poles at
E -+ (Omega_V + Omega_T). Under 'ph' only A. With response 'L0' the Omega_S are the bare pairs and Sigma_A is GF2 on
the quasiparticle line.

The density update (`density`, off by default). Sigma_HF then takes cycle 1's density gamma^(1) in place of G~'s:

    Sigma^(2) - Sigma^(0) = Delta + Sigma_A + Sigma_B,
    Delta_pq = sum_rs [2 (pq|rs) - (pr|sq)] (gamma^(1) - gamma_HF)_rs,

per spin and on the start's full factors, as SG-I/L has it. Nothing else changes: G~ keeps the start's occupations and
its levels eps~ in Sigma_A and Sigma_B. The third-order diagrams of Delta are the four that Sigma_A + Sigma_B with
BSE(2)'s response under P-dyn lack (class alpha of COMPARISON.md), so that all 14 are then there. `cycle1_density`
gives gamma^(1) to first order in Sigma^(1) ('first', the one to use), which keeps the number of electrons, or that of
the whole line G^(1) ('whole', SG-I/L's), which does not. They differ from the fifth order of Delta on. Either is an
unrelaxed density: Delta does not act back on it. Delta is the same for all kernels, vertices, responses and levels,
since cycle 1 from (HF) is.

Spin. Closed shells in spatial orbitals (s = 2) with singlet bosons, as `sg_il_cycle2`, and MBPTcode's singlet static
kernel. The closure has N1 = n (1 + n_S) poles, n_S = n_o n_v for either kernel. The full residue matrices (`sigma_c`)
hold N1^2 numbers and are for small systems and the checks. The quasiparticles take the diagonal elements alone, which
`cb_b2_rows` makes from the closure's structure at n^2 n_S^3 (kernel 'L1') or n^3 n_S^2 ('L0') operations for a whole
list of orbitals (`sigma_c_diagonals`, `quasiparticles`, and for one orbital `sigma_c_diagonal`, `quasiparticle`).

Negative norm. TDHF at the levels and BSE(2)'s response may have excitations with a real energy and X^T X - Y^T Y = -1
(those of C2 and BN do). Both then get imaginary amplitudes, as in `sg_il_cycle2` (`casida.signed_casida`), and
`static_kernel_blocks` passes that solver on to `FirstCycleKernel`, which keeps real amplitudes and a sign. A response
with an imaginary energy has no T = 0 limit and raises UnstableStart with its name (NAMES).

The root. Sigma^(2) - Sigma^(0) has negative residues: Sigma_A and Sigma_B close with different ends, so a pp residue
is no square. Its quasiparticle root can then carry Z > 1, which the house rule (the largest Z in (0, 1],
`quasiparticle_weight`) rejects for a satellite, and a second root with a large Z can lie far from the level.
`quasiparticle` therefore keeps the root nearest the level among those with Z from QP_WINDOW_Z_MIN = 0.5 to
CLOSED_FORMS_Z_MAX = 2 (`paired_root` with z_max). Where there is none, the row has no quasiparticle on the real axis:
the house rule's root, a satellite, is returned with out['quasiparticle'] False. Cycle 1's self-energy has the vertex at
one end only, so the same holds for cycle 1's levels (`cycle1_levels`).
"""
from functools import cached_property, partial

import numpy as np

from src.Base.numerical_flags import flag
from src.Base.numerics.constants import (CLOSED_FORMS_CONFLUENT_GAP, CLOSED_FORMS_DENSITY_GRIDS,
                                         CLOSED_FORMS_DENSITY_TOL, CLOSED_FORMS_DENSITY_TRACE, CLOSED_FORMS_RANK_TOL,
                                         CLOSED_FORMS_Z_MAX)
from src.Base.utils.grids.grids import gauss_legendre_grid
from src.SingleReference.HedinCycles.closed_forms.casida import UnstableStart, signed_casida
from src.SingleReference.HedinCycles.closed_forms.cb_b2_rows import DiagonalRows, snap
from src.SingleReference.HedinCycles.closed_forms.poles import PoleSum
from src.SingleReference.HedinCycles.closed_forms.realaxis import Root
from src.SingleReference.HedinCycles.closed_forms.sg_il_cycle2 import (Blocks, ConfluentPoles, PairedPoleSum,
                                                                       SGILCycle2, casida_from_matrices, gap_check,
                                                                       paired_root)

#: the kernel's response inside Sigma^(1)_c: L_0 (approximation (ii)) or L^(1) kept
KERNELS = ('L0', 'L1')
#: the response that closes Sigma^(2): L_0, BSE(2)'s, or TDHF at the levels (a check)
RESPONSES = ('L0', 'L2', 'TDHF')
#: the vertex end: the dynamic kernel on every pair (P-dyn) or the static one on particle-hole pairs (P-ph)
VERTICES = ('dyn', 'ph')
#: the closure line: the quasiparticle line (CB-B2) or SG-I/L's Dyson line (a check)
CLOSURES = ('qp', 'dyson')
#: cycle 1's density for the static term: to first order in Sigma^(1), or of the whole line G^(1)
DENSITIES = ('first', 'whole')
#: the blocks of the vertex under each prescription
PARTS = {'dyn': ('pp', 'b', 'c'), 'ph': ('pp',)}
#: the responses by name where one is refused (UnstableStart)
NAMES = {'TDHF': 'TDHF at the levels', 'L2': "BSE(2)'s response"}


def static_kernel_blocks(levels, B, nocc, kernel):
    """(A_eff, B_eff), each (n_o n_v, n_o n_v) in the pair order ia = i n_v + a: the singlet static correlation kernel
    of BSE(2)@HF at the levels on the response factors B (N_aux, n, n), (pq|rs) = sum_Q B^Q_pq B^Q_rs. kernel 'L0':
    `SecondOrderKernel`'s A(2)(0) and B(2) with the rule 'v' (the paper's). 'L1': `FirstCycleKernel`'s mirror-averaged
    blocks at w = 0 (L^(1) kept), real parts. Each symmetrized, (M + M^T) / 2, as `second_order_bse` adds them. For the
    kernel at a coupling lambda > 0 the factors are B sqrt(lambda). Complex ones, a negative or a complex coupling, are
    refused. For 'L1' a TDHF at the levels with an imaginary or complex energy raises UnstableStart, and one with
    excitations of negative norm is taken (casida's docstring)."""
    if np.iscomplexobj(levels) or np.iscomplexobj(B):
        raise ValueError('the static kernel takes real levels and factors only, so a coupling > 0')
    from src.SingleReference.LinearResponse.first_cycle_kernel import FirstCycleKernel
    from src.SingleReference.LinearResponse.second_order_kernel import SecondOrderKernel
    levels, B = np.asarray(levels, dtype=float), np.asarray(B, dtype=float)
    if kernel == 'L0':
        k = SecondOrderKernel(levels, B, nocc, spin='singlet', rule='v')
        A2, B2 = k.A(), k.B()
    elif kernel == 'L1':
        A2, B2 = (np.real(M) for M in FirstCycleKernel(levels, B, nocc, spin='singlet', rule='v',
                                                       signed_casida=partial(signed_casida, what=NAMES['TDHF'])
                                                       ).blocks(0.0))
    else:
        raise ValueError(f'kernel {kernel!r} is not one of {KERNELS}')
    return 0.5 * (A2 + A2.T), 0.5 * (B2 + B2.T)


def cycle1_levels(start):
    """(levels, Z, kept) of cycle 1 from (HF) on the start, every orbital: the root of w = e_p + Sigma^(1)_c,pp(w),
    Sigma^(1)_c cycle 1's self-energy at T = 0 (TDHF at the start's levels, the paper's Sigma_TDHF@L_TDHF, SG-I/L's
    `sigma1`, here from the upfolded satellites of a CBB2Cycle2 at the start's levels, which skips SG-I/L's eigenvalue
    problem), by `paired_root` with z_max = CLOSED_FORMS_Z_MAX, the rule of Sigma^(2)'s roots (module docstring). Until
    2026-12-22 the levels took Z in (0, 1] alone, which put CH2O's 1b2 orbital in aug-cc-pVTZ on a satellite at
    21.924 eV (Z 0.102) in place of its quasiparticle at 17.747 eV (Z 1.146). An orbital without a root of Z in [0.5, 2]
    keeps the house rule's root, a satellite, which Z tells. One with no real root at all (NaN) keeps its start level
    (kept True, Z NaN), as the paper's sequence keeps the HF energy."""
    c = CBB2Cycle2(start, kernel='L1', response='TDHF', vertex='dyn')
    none = np.zeros(0, dtype=complex)
    levels, Z = np.array(start.e, dtype=float), np.full(start.N, np.nan)
    kept = np.zeros(start.N, dtype=bool)
    for p in range(start.N):
        res = c.Cb[p] * c.C[:, p]                                           # the pp element of `sigma1`
        root = paired_root(p, float(start.e[p]), PairedPoleSum(np.zeros((1, 1)), c.D, res[:, None, None],
                                                               (none, none, none)), z_max=CLOSED_FORMS_Z_MAX)
        if np.isfinite(root.energy):
            levels[p], Z[p] = root.energy, root.weight
        else:
            kept[p] = True
    return levels, Z, kept


def cycle1_density(start, which='first', coupling=1.0):
    """gamma^(1) - gamma_HF (n, n) per spin, the change of the density from the (HF) start to cycle 1, for the static
    term of CB-B2 (`density` of CBB2Cycle2). Cycle 1's self-energy is Sigma^(1)_c(z)_pq = sum_y Cb_py C_yq / (z - D_y)
    at the start's levels e, as in `cycle1_levels`.

    which='first': to first order in Sigma^(1)_c, the integral of G^(0) Sigma^(1)_c G^(0) over the poles below mu, by
    the closed form of the GW density (`casida_density_blocks`) with cycle 1's couplings. Before it is symmetrized,

        ij: -sum_(y above mu) Cb_iy C_yj / ((D_y - e_i) (D_y - e_j)),
        ab:  sum_(y below mu) Cb_ay C_yb / ((D_y - e_a) (D_y - e_b)),
        ia:  [sum_(y above mu) Cb_iy C_ya / (e_i - D_y) + sum_(y below mu) Cb_iy C_ya / (e_a - D_y)] / (e_i - e_a).

    Its trace is zero, and no denominator is smaller than the gap. At lambda^2 it is the exact second-order density.

    which='whole': of the whole line G^(1)(z) = [z - e - Sigma^(1)_c(z)]^-1 with its poles left of mu occupied, SG-I/L's
    `density1` without the eigenproblem of n (1 + n_S) rows, as the integral of (G^(1) - G^(0))(mu + i w) dw / (2 pi).
    The grids CLOSED_FORMS_DENSITY_GRIDS are taken in turn until two agree to CLOSED_FORMS_DENSITY_TOL. At a real
    coupling the half axis w > 0 is enough. Its trace is not zero, and it is returned as it stands, not symmetrized.
    RuntimeError is raised where no two grids agree, and where the trace exceeds CLOSED_FORMS_DENSITY_TRACE, as it does
    where a quasiparticle pole of G^(1) has crossed mu."""
    if which not in DENSITIES:
        raise ValueError(f'density {which!r} is not one of {DENSITIES}')
    try:                                                                # 'L0': the response is not used
        c = CBB2Cycle2(start, kernel='L1', response='L0', vertex='dyn', coupling=coupling)
    except UnstableStart as err:
        raise UnstableStart(f"cycle 1's density is made at the start's levels, and there {err}") from err
    n, e, real = c.n, c.e, np.isrealobj(coupling)
    if which == 'first':
        from src.SingleReference.GW.density_matrix import casida_density_blocks
        half = 0.5 * c.C.reshape(n, c.nS, n).transpose(1, 0, 2)     # the blocks add Sigma^(1)_c and its transpose
        oo, ov, vv = casida_density_blocks(e, c.nocc, c.Om, c.tS, half)
        change = np.block([[oo, ov], [ov.T, vv]])
        return change.real if real else change
    last = None
    for nodes in CLOSED_FORMS_DENSITY_GRIDS:
        change = np.zeros((n, n), dtype=complex)
        for w, weight in zip(*gauss_legendre_grid(nodes, 1.0)):
            for z in (c.mu + 1j * w,) if real else (c.mu + 1j * w, c.mu - 1j * w):
                q = 1.0 / (z - c.D)
                sigma = (c.Cb * q.real) @ c.C + 1j * ((c.Cb * q.imag) @ c.C)
                change += weight * (np.linalg.inv(np.diag(z - e) - sigma) - np.diag(1.0 / (z - e)))
        change = change.real / np.pi if real else change / (2.0 * np.pi)
        if last is not None and np.abs(change - last).max() < CLOSED_FORMS_DENSITY_TOL:
            if abs(np.trace(change)) > CLOSED_FORMS_DENSITY_TRACE:
                raise RuntimeError(f"cycle 1's whole line gains {2 * np.trace(change).real:+.2f} electrons, as where a "
                                   "pole of G^(1) has crossed mu. density='first' keeps their number")
            return change
        last = change
    raise RuntimeError(f"the density of cycle 1's whole line does not converge with {nodes} nodes: a pole of G^(1) "
                       "lies close to the line Re z = mu. density='first' does without that line")


def _density_change(density, start, coupling):
    """The option `density` of CBB2Cycle2 as an array (n, n) of its own, the change of the density per spin. ValueError
    for an unknown name, another shape, entries that are no finite numbers, an imaginary part at a real coupling, and a
    trace above CLOSED_FORMS_DENSITY_TRACE, as the density itself has it in place of its change."""
    if isinstance(density, str):
        return cycle1_density(start, density, coupling)
    n, density = start.N, np.array(density)
    if density.shape != (n, n) or density.dtype.kind not in 'iufc' or not np.all(np.isfinite(density)):
        raise ValueError(f'density must be one of {DENSITIES} or ({n}, {n}) finite numbers')
    if np.isrealobj(coupling):
        if density.imag.any():
            raise ValueError('density has an imaginary part, but the coupling is real')
        density = density.real.astype(float)
    if abs(np.trace(density)) > CLOSED_FORMS_DENSITY_TRACE:
        raise ValueError("density is the change from the start's density per spin, whose trace is about zero, not the "
                         f'density itself: the trace of this matrix is {np.trace(density).real:.2f}')
    return density


class PairedPoleMatrix(PoleSum):
    """A PoleSum plus pair terms A_j / ((z - a_j)(z - b_j)) with matrices A_j (k, n, n): two poles too close for
    partial fractions (`CBB2Cycle2.sigma_c`), a double pole where a_j = b_j. `element` sees the simple poles only."""

    def __init__(self, static, poles, residues, pairs):
        super().__init__(static, poles, residues)
        a, b, A = pairs
        self.pairs = (np.asarray(a, dtype=complex).reshape(-1), np.asarray(b, dtype=complex).reshape(-1),
                      np.asarray(A, dtype=complex).reshape((-1,) + np.shape(static)))

    def __call__(self, z):
        z = np.asarray(z, dtype=complex)
        a, b, A = self.pairs
        w = 1.0 / ((z[..., None] - a) * (z[..., None] - b))
        return super().__call__(z) + np.einsum('...j,jpq->...pq', w, A)


class CBB2Cycle2(SGILCycle2):
    """CB-B2's cycle 2 from an (HF) Start at T = 0 and coupling lambda (module docstring).

    levels: eps~ (n,), the start's levels when None. kernel, response, vertex, closure: one of KERNELS, RESPONSES,
    VERTICES, CLOSURES. static_kernel: (A_eff, B_eff) of `static_kernel_blocks`, built at the levels when None and
    needed (response 'L2' or vertex 'ph'; only at coupling 1). For response 'TDHF' under 'dyn' none is needed. A
    static_kernel passed is used as given at any coupling, real or complex. `static_kernel_blocks` makes one for a
    coupling lambda > 0, on the factors times sqrt(lambda).

    density: the density of the static term Sigma_HF. None (the default) keeps the start's, where that term does not
    change. 'first' and 'whole' take cycle 1's, by `cycle1_density` at the same coupling, and 'first' is the one to use
    (module docstring). An (n, n) matrix is the change from the start's density per spin itself, so that variants can
    share one, not the density. Not with closure 'dyson', whose static term has G^(1)'s density."""

    def __init__(self, start, levels=None, kernel='L0', response='L2', vertex='dyn', static_kernel=None,
                 coupling=1.0, closure='qp', density=None):
        for name, value, allowed in (('kernel', kernel, KERNELS), ('response', response, RESPONSES),
                                     ('vertex', vertex, VERTICES), ('closure', closure, CLOSURES)):
            if value not in allowed:
                raise ValueError(f'{name} {value!r} is not one of {allowed}')
        if start.kind != 'HF':
            raise ValueError(f"CBB2Cycle2 takes an (HF) start, got {start.kind!r}")
        if start.spin != 2:
            raise ValueError('CB-B2 is written for closed shells in spatial orbitals (loop factor 2)')
        if density is not None and closure == 'dyson':
            raise ValueError("closure='dyson' takes the density of its own line G^(1): leave out density")
        self.start, self.coupling = start, coupling
        lam = coupling
        root = np.sqrt(complex(lam)) if (np.iscomplexobj(lam) or lam < 0) else np.sqrt(lam)
        self.F = root * start.B
        self.F_hf = root * start.B_hf
        n, nocc, s = start.N, start.nocc, start.spin
        self.n, self.nocc, self.s = n, nocc, s
        o, v = np.arange(nocc), np.arange(nocc, n)
        self.o, self.v = o, v
        self.e_hf = np.array(start.e, dtype=float)
        e = self.e_hf.copy() if levels is None else np.array(levels, dtype=float)
        if e.shape != (n,) or not np.all(np.isfinite(e)):
            raise ValueError(f'levels must be {n} finite numbers')
        if not e[:nocc].max() < e[nocc:].min():
            raise ValueError('the levels put an occupied orbital at or above a virtual one')
        self.e = e
        self.mu = 0.5 * (e[:nocc].max() + e[nocc:].min())
        # cycle 1's density takes integrals of its own, so it comes before those of this object
        self.density = None if density is None else _density_change(density, start, coupling)
        self.eri = lam * start.eri()
        self.Kmat = (s * self.eri - self.eri.transpose(0, 2, 1, 3)).reshape(n * n, n * n)
        self.kernel_choice, self.response, self.vertex, self.closure = kernel, response, vertex, closure
        self.parts = PARTS[vertex]
        self.inner_kernel = kernel == 'L1'
        if closure == 'dyson' and (kernel != 'L1' or not np.array_equal(e, self.e_hf)):
            raise ValueError("closure='dyson' is SG-I/L's line G^(1): kernel 'L1' at the start's levels")
        npair = len(o) * len(v)
        if static_kernel is None and (response == 'L2' or vertex == 'ph'):
            if coupling != 1.0:
                raise ValueError('the static kernel is built at coupling 1 only: pass static_kernel (for a coupling '
                                 '> 0 from static_kernel_blocks on the factors times sqrt(coupling))')
            static_kernel = static_kernel_blocks(e, start.B, nocc, kernel)
        if static_kernel is None:
            self.A_eff = self.B_eff = None
        else:
            self.A_eff, self.B_eff = (np.asarray(M) for M in static_kernel)
            if self.A_eff.shape != (npair, npair) or self.B_eff.shape != (npair, npair):
                raise ValueError(f'the static kernel must be two ({npair}, {npair}) blocks')
        self._tdhf()
        self._seed()
        self._upfold()

    # -------------------------------------------------------------------------------------- bosons
    def _densities(self, X, Y):
        """(rho+, rho-) (n_S, n, n) of amplitudes X, Y (n_S, n_o, n_v): rho+ with X at (a, i) and Y at (i, a)."""
        n, o, v = self.n, self.o, self.v
        dt = np.result_type(X, Y, float)
        rp, rm = np.zeros((len(X), n, n), dtype=dt), np.zeros((len(X), n, n), dtype=dt)
        rp[:, v[:, None], o[None, :]] = X.transpose(0, 2, 1)
        rp[:, o[:, None], v[None, :]] = Y
        rm[:, v[:, None], o[None, :]] = Y.transpose(0, 2, 1)
        rm[:, o[:, None], v[None, :]] = X
        return rp, rm

    def _tdhf_matrices(self):
        """TDHF's Casida matrices (A, B) at the levels, as SG-I/L's _tdhf builds them."""
        o, v, s, eri, e = self.o, self.v, self.s, self.eri, self.e
        no, nv = len(o), len(v)
        J = eri[np.ix_(o, v, o, v)].reshape(no * nv, no * nv)                      # (ia|jb)
        Xab = eri[np.ix_(o, o, v, v)].transpose(0, 2, 1, 3).reshape(no * nv, no * nv)  # (ij|ab)
        Xib = eri[np.ix_(o, v, o, v)].transpose(0, 3, 2, 1).reshape(no * nv, no * nv)  # (ib|ja)
        D = (e[v][None, :] - e[o][:, None]).ravel()
        return np.diag(D) + s * J - Xab, s * J - Xib

    def _tdhf(self):
        """The kernel's bosons m at the levels: TDHF (kernel 'L1', SG-I/L's _tdhf at eps~) or the bare pairs (jb) at
        eps~_b - eps~_j with X = e_jb and Y = 0 (kernel 'L0')."""
        if self.inner_kernel:
            super()._tdhf(NAMES['TDHF'])
            return
        o, v, e = self.o, self.v, self.e
        no, nv = len(o), len(v)
        nS = no * nv
        D = (e[v][None, :] - e[o][:, None]).ravel()
        self.A, self.Bm = np.diag(D), np.zeros((nS, nS))
        self.Om, self.nS = D, nS
        self.X, self.Y = np.eye(nS).reshape(nS, no, nv), np.zeros((nS, no, nv))
        self.rho_plus, self.rho_minus = self._densities(self.X, self.Y)
        self.kap, self.kapt = self.K(self.rho_plus), self.K(self.rho_minus)
        self.tS = np.einsum('pqia,Sia->Spq', self.eri[:, :, o][:, :, :, v], self.X + self.Y)

    def K_eff(self, rho):
        """The static correlation kernel on one-body matrices (..., n, n), Eq. E7: (K_eff rho)_ai = sum_jb [A_eff
        (ia, jb) rho_bj + B_eff (ia, jb) rho_jb], (K_eff rho)_ia = sum_jb [B_eff (ia, jb) rho_bj + A_eff (ia, jb)
        rho_jb], zero on the hole-hole and particle-particle elements and where there is no static kernel."""
        rho = np.asarray(rho)
        if self.A_eff is None:
            return np.zeros(rho.shape, dtype=np.result_type(rho, float))
        out = np.zeros(rho.shape, dtype=np.result_type(rho, self.A_eff, self.B_eff, float))
        o, v = self.o, self.v
        no, nv = len(o), len(v)
        lead = rho.shape[:-2]
        x = np.swapaxes(rho[..., v[:, None], o[None, :]], -1, -2).reshape(lead + (no * nv,))   # rho_bj at [jb]
        y = rho[..., o[:, None], v[None, :]].reshape(lead + (no * nv,))                         # rho_jb at [jb]
        ai = x @ self.A_eff.T + y @ self.B_eff.T
        ia = x @ self.B_eff.T + y @ self.A_eff.T
        out[..., v[:, None], o[None, :]] = np.swapaxes(ai.reshape(lead + (no, nv)), -1, -2)
        out[..., o[:, None], v[None, :]] = ia.reshape(lead + (no, nv))
        return out

    def _seed(self):
        """The response's bosons S: energies sOm, amplitudes sX, sY (n_S', n_o, n_v), densities s_rho_plus and
        s_rho_minus, the fields Kseed rho+-_S of the blocks other than PP (s_field_plus, s_field_minus) and the PP
        block's (s_pp_plus, s_pp_minus), with the response's Casida matrices (A_seed, B_seed)."""
        o, v, e = self.o, self.v, self.e
        no, nv = len(o), len(v)
        nS = no * nv
        if self.response == 'L0':
            self.A_seed = np.diag((e[v][None, :] - e[o][:, None]).ravel()).astype(complex)
            self.B_seed = np.zeros((nS, nS))
            self.sOm = np.diag(self.A_seed).real.copy()
            self.sX, self.sY = np.eye(nS).reshape(nS, no, nv), np.zeros((nS, no, nv))
        else:
            A, Bm = (self.A, self.Bm) if self.inner_kernel else self._tdhf_matrices()
            if self.response == 'L2':
                A, Bm = A + self.A_eff, Bm + self.B_eff
            self.A_seed, self.B_seed = A, Bm
            om, XpY, XmY = casida_from_matrices(A, Bm, negative_norm=True, what=NAMES[self.response])
            self.sOm = om
            self.sX = ((XpY + XmY) / 2).T.reshape(-1, no, nv)
            self.sY = ((XpY - XmY) / 2).T.reshape(-1, no, nv)
        self.s_rho_plus, self.s_rho_minus = self._densities(self.sX, self.sY)
        Kp, Km = self.K(self.s_rho_plus), self.K(self.s_rho_minus)
        Ep, Em = self.K_eff(self.s_rho_plus), self.K_eff(self.s_rho_minus)
        if self.response == 'L0':
            self.s_field_plus, self.s_field_minus = np.zeros_like(Kp), np.zeros_like(Km)
        elif self.response == 'TDHF':
            self.s_field_plus, self.s_field_minus = Kp, Km
        else:
            self.s_field_plus, self.s_field_minus = Kp + Ep, Km + Em
        if self.vertex == 'dyn':
            self.s_pp_plus, self.s_pp_minus = Kp, Km
        else:
            self.s_pp_plus, self.s_pp_minus = Kp + Ep, Km + Em

    def proj_seed(self, g):
        """(<S|g>, <S~|g>) over the response's bosons for one-body matrices g (..., n, n): (..., n_S') each."""
        o, v = self.o, self.v
        gai = np.swapaxes(g[..., v[:, None], o[None, :]], -1, -2)
        gia = g[..., o[:, None], v[None, :]]
        p = np.einsum('Sia,...ia->...S', self.sX, gai) + np.einsum('Sia,...ia->...S', self.sY, gia)
        pt = np.einsum('Sia,...ia->...S', self.sY, gai) + np.einsum('Sia,...ia->...S', self.sX, gia)
        return p, pt

    def drho(self, g, w):
        """drho[g](w): the response closed with the ends g (..., n, n) at w and taken at equal time, by its poles."""
        cp, cm = self.proj_seed(np.asarray(g))
        return (np.einsum('...S,Spq->...pq', cp / (w - self.sOm), self.s_rho_plus)
                - np.einsum('...S,Spq->...pq', cm / (w + self.sOm), self.s_rho_minus))

    def drho_eom(self, g, w):
        """drho[g](w) by the response's linear equations with (A_seed, B_seed), a second code path."""
        g = np.asarray(g)
        shape = g.shape
        gf = g.reshape(-1, self.n, self.n)
        o, v = self.o, self.v
        no, nv = len(o), len(v)
        one = np.eye(no * nv)
        Mw = np.block([[self.A_seed - w * one, self.B_seed], [self.B_seed, self.A_seed + w * one]])
        rhs = -np.concatenate([np.swapaxes(gf[:, v[:, None], o[None, :]], 1, 2).reshape(len(gf), -1),
                               gf[:, o[:, None], v[None, :]].reshape(len(gf), -1)], axis=1).T
        sol = np.linalg.solve(Mw, rhs).T
        out = np.zeros((len(gf), self.n, self.n), dtype=complex)
        out[:, v[:, None], o[None, :]] = sol[:, :no * nv].reshape(-1, no, nv).transpose(0, 2, 1)
        out[:, o[:, None], v[None, :]] = sol[:, no * nv:].reshape(-1, no, nv)
        return out.reshape(shape)

    def rho2_eom(self, gA, wA, gB, wB):
        raise NotImplementedError("SG-I/L's second-order density of the TDHF seed has no counterpart here")

    def fields(self, g, w):
        """(W, W_pp): the seed's vertex g + Kseed drho[g](w) of the blocks other than PP, and the PP block's."""
        g = np.asarray(g)
        cp, cm = self.proj_seed(g)
        a, b = cp / (w - self.sOm), cm / (w + self.sOm)
        W = (g + np.einsum('...S,Spq->...pq', a, self.s_field_plus)
             - np.einsum('...S,Spq->...pq', b, self.s_field_minus))
        W_pp = (g + np.einsum('...S,Spq->...pq', a, self.s_pp_plus)
                - np.einsum('...S,Spq->...pq', b, self.s_pp_minus))
        return W, W_pp

    # ------------------------------------------------------------------------------------- closure
    def _upfold(self):
        """The legs' satellites (D, Cb, C) of the kernel's bosons at the levels, and the closure (E, R, L, f): the
        eigenpairs of H~ in closed form (closure 'qp', module docstring) or of SG-I/L's H1 ('dyson'). For 'qp' they are
        held as Rb (n, n, n_S), Rb_t,(rV) = Cb_t,(rV) / (D_rV - eps~_t), and R and L are built from it when first asked
        for. A satellite within CLOSED_FORMS_CONFLUENT_GAP of a level it couples to has no such ratio: it is zero there
        and the pair (t, r, V) goes to closure_pairs, which the one-orbital path keeps whole and R and L refuse."""
        if self.closure == 'dyson':
            super()._upfold()
            return
        n, nS, e, Om = self.n, self.nS, self.e, self.Om
        hole = np.arange(n) < self.nocc
        self.hole = hole
        self.D = np.where(hole[:, None], e[:, None] - Om[None, :], e[:, None] + Om[None, :]).ravel()
        self.Cb = self.tS.transpose(1, 2, 0).reshape(n, n * nS)
        self.C = np.where(hole[:, None, None], self.kap.transpose(1, 0, 2),
                          self.kapt.transpose(1, 0, 2)).reshape(n * nS, n)
        N1 = n * (1 + nS)
        self.N1 = N1
        gap = self.D[None, :] - e[:, None]                                          # D_y - eps~_t
        size = np.abs(self.Cb)
        coupled = size > CLOSED_FORMS_RANK_TOL * size.max(initial=0.0)              # rounding couples nothing
        near = coupled & (np.abs(gap) < CLOSED_FORMS_CONFLUENT_GAP)
        Rb = np.divide(self.Cb, gap, out=np.zeros(gap.shape, dtype=np.result_type(self.Cb, gap)), where=coupled & ~near)
        self.Rb = Rb.reshape(n, n, nS)
        self.closure_pairs = np.nonzero(near.reshape(n, n, nS))
        self.closure_gaps = gap[near]
        self.E = np.concatenate([e, self.D]).astype(np.result_type(Rb, self.D, float))
        self.f = np.concatenate([e < self.mu, np.repeat(hole, nS)]).astype(float)
        self.n_complex = int(np.sum(np.abs(self.E.imag) > 0))
        self.H1 = None
        size = np.concatenate([np.ones(n), np.abs(Rb).max(axis=0)])
        self.bright = size > CLOSED_FORMS_RANK_TOL * size.max()

    @cached_property
    def R(self):
        """The closure's right eigenvectors as columns (N1, N1), for the full residue matrices and the checks."""
        if self.closure == 'dyson':
            return super().R
        gap_check(self.closure_gaps, 'a satellite of the outgoing leg at a level of the closure line')
        R = np.eye(self.N1, dtype=self.E.dtype)
        R[:self.n, self.n:] = self.Rb.reshape(self.n, -1)
        return R

    @cached_property
    def L(self):
        """The closure's left eigenvectors as columns (N1, N1), L^T R = 1."""
        if self.closure == 'dyson':
            return super().L
        gap_check(self.closure_gaps, 'a satellite of the outgoing leg at a level of the closure line')
        L = np.eye(self.N1, dtype=self.E.dtype)
        L[self.n:, :self.n] = -self.Rb.reshape(self.n, -1).T
        return L

    def density1(self, hermitian=True):
        """The density (n, n) per spin of the static term: the start's plus the change `density`, or with closure
        'dyson' G^(1)'s, its symmetric part with hermitian=True."""
        if self.closure == 'dyson':
            return super().density1(hermitian)
        rho = np.diag((np.arange(self.n) < self.nocc).astype(float))
        if self.density is None:
            return rho
        return rho + (0.5 * (self.density + self.density.T) if hermitian else self.density)

    def sigma_hf_change(self, hermitian=True):
        """The static term, Sigma_HF on `density1` minus Sigma^(0), in SG-I/L's form. Zero on the start's density."""
        if self.closure == 'qp' and self.density is None:
            return np.zeros((self.n, self.n))
        return super().sigma_hf_change(hermitian)

    def chi(self, return_counts=False):
        raise NotImplementedError("CB-B2's density response is its BSE(2) response, not the closure's bubble")

    def chi_at(self, w):
        raise NotImplementedError("CB-B2's density response is its BSE(2) response, not the closure's bubble")

    # --------------------------------------------------------------------------- the upfolded vertex
    def _linear(self, Dr, W, parts):
        """SG-I/L's blocks linear in (Dr, W). For bare pairs (kernel 'L0') the part c has the ends gamma+-_m =
        J_n [W, rho+-_m] (module docstring), and the two-boson coefficients (Pm, Ppt) it returns vanish."""
        if self.inner_kernel or 'c' not in parts:
            return super()._linear(Dr, W, parts)
        n, nS, o, v = self.n, self.nS, self.o, self.v
        k = Dr.shape[0]
        base = tuple(x for x in parts if x != 'c')
        out = super()._linear(Dr, W, base)[0] if base else Blocks(n, nS, self.nocc)
        pq = np.zeros((k, n, n, nS), dtype=complex)
        qp = np.zeros((k, n, nS, n), dtype=complex)
        Drx, Wx = Dr[:, None], W[:, None]
        rp, rm = self.rho_plus[None], self.rho_minus[None]
        KDp, KDm = self.K(self.rho2_d(Drx, rp)), self.K(self.rho2_d(Drx, rm))
        gp = self.Jn(Wx @ rp - rp @ Wx)
        gm = self.Jn(Wx @ rm - rm @ Wx)
        Pp, Ppt = self.proj(gp)
        Pm, Pmt = self.proj(gm)
        qp[:, o, :, :] += KDp[:, :, o, :].transpose(0, 2, 1, 3)
        qp[:, v, :, :] += KDm[:, :, v, :].transpose(0, 2, 1, 3)
        P0, P0t = self._u0_coefficients(Dr)
        pq[:, :, o, :] += P0[:, :, o, :]
        pq[:, :, v, :] += P0t[:, :, v, :]
        out.pq = pq if out.pq is None else out.pq + pq
        out.qp = qp if out.qp is None else out.qp + qp
        out.boson = np.stack([-Pp, Pmt], axis=1)
        return out, Pm, Ppt

    def _bc(self, parts):
        return tuple(x for x in parts if x in ('b', 'c'))

    def blocks_at(self, g, w, parts=None):
        """H(w), the upfolded vertex of the ends g (k, n, n) at the transferred frequency w, as Blocks (the parts of
        the vertex end by default)."""
        parts = self.parts if parts is None else tuple(parts)
        g = np.asarray(g)
        Dr = self.drho(g, w)
        W, W_pp = self.fields(g, w)
        bc = self._bc(parts)
        out, Pm, Ppt = self._linear(Dr, W, bc) if bc else (Blocks(self.n, self.nS, self.nocc), None, None)
        if 'pp' in parts:
            out.pp = W_pp
        if self.inner_kernel and 'c' in parts:
            a = self.Om[:, None] + self.Om[None, :]
            out = out + self._two_boson(Pm, Ppt, 1.0 / (w - a), 1.0 / (w + a))
        return out

    def pole_blocks(self, g, parts=None):
        """H for the ends g in pole form: (H_inf, [(w_nu, H_nu, label)]), the response's poles ('S+', S) and ('S-',
        S) at +-Omega_S and, with kernel 'L1', the two-boson poles ('2+', V, T) and ('2-', V, T) of the kernel's
        bosons. Raises ConfluentPoles where Omega_S = Omega_V + Omega_T."""
        parts = self.parts if parts is None else tuple(parts)
        g = np.asarray(g)
        k, nS, n, Om = g.shape[0], self.nS, self.n, self.Om
        sOm, nSs = self.sOm, len(self.sOm)
        cp, cm = self.proj_seed(g)
        zero = np.zeros_like(g, dtype=complex)
        Dr = np.concatenate([zero[None], np.einsum('xS,Spq->Sxpq', cp, self.s_rho_plus),
                             -np.einsum('xS,Spq->Sxpq', cm, self.s_rho_minus)])
        W = np.concatenate([g[None].astype(complex), np.einsum('xS,Spq->Sxpq', cp, self.s_field_plus),
                            -np.einsum('xS,Spq->Sxpq', cm, self.s_field_minus)])
        bc = self._bc(parts)
        if bc:
            lin, Pm, Ppt = self._linear(Dr.reshape(-1, n, n), W.reshape(-1, n, n), bc)
        else:
            lin, Pm, Ppt = Blocks(n, nS, self.nocc), None, None
        if 'pp' in parts:
            lin.pp = np.concatenate([g[None].astype(complex), np.einsum('xS,Spq->Sxpq', cp, self.s_pp_plus),
                                     -np.einsum('xS,Spq->Sxpq', cm, self.s_pp_minus)]).reshape(-1, n, n)
        npart = 2 * nSs + 1

        def piece(blocks, j):
            fields = {f: None if getattr(blocks, f) is None else getattr(blocks, f).reshape((npart, k) +
                      getattr(blocks, f).shape[1:])[j] for f in Blocks.FIELDS}
            return Blocks(n, nS, self.nocc, **fields)
        H_inf = piece(lin, 0)
        poles = []
        two = self.inner_kernel and 'c' in parts
        a = Om[:, None] + Om[None, :]
        if two:
            gap_check([sOm[S] - a for S in range(nSs)], 'Omega_S of the response against Omega_V + Omega_T')
            Pm = Pm.reshape(npart, k, nS, nS)
            Ppt = Ppt.reshape(npart, k, nS, nS)
        for S in range(nSs):
            for sign, j in ((1, 1 + S), (-1, 1 + nSs + S)):
                H = piece(lin, j)
                if two:
                    H = H + self._two_boson(Pm[j], Ppt[j], 1.0 / (sign * sOm[S] - a), 1.0 / (sign * sOm[S] + a))
                poles.append((sign * sOm[S], H, ('S+' if sign > 0 else 'S-', S)))
        if two:
            wp = 1.0 / (a[None] - sOm[:, None, None])                               # [S, V, T] 1 / (a_VT - Omega_S)
            wm = 1.0 / (a[None] + sOm[:, None, None])
            Pm_at = (Pm[0] + np.einsum('SVT,SxTV->xTV', wp, Pm[1:1 + nSs])
                     + np.einsum('SVT,SxTV->xTV', wm, Pm[1 + nSs:]))
            Ppt_at = (Ppt[0] - np.einsum('SVT,SxTV->xTV', wm, Ppt[1:1 + nSs])
                      - np.einsum('SVT,SxTV->xTV', wp, Ppt[1 + nSs:]))
            for V in range(nS):
                for T in range(V, nS):
                    mask = np.zeros((nS, nS))
                    mask[V, T] = mask[T, V] = 1.0
                    poles.append((a[V, T], self._two_boson(Pm_at, None, mask, None), ('2+', V, T)))
                    poles.append((-a[V, T], self._two_boson(None, Ppt_at, None, mask), ('2-', V, T)))
        return H_inf, poles

    # ------------------------------------------------------------------------------- the self-energy
    def sigma_c(self, return_counts=False, parts=None):
        """Sigma_A + Sigma_B as a PairedPoleMatrix, that is Sigma^(2) - Sigma^(0) without the static term
        (sigma_hf_change): the F1 poles E_m - w_nu and, with the parts b and c, the satellites D_k of the incoming leg
        (as SGILCycle2.sigma_c), a pair E_m - w_nu, D_k closer than CLOSED_FORMS_CONFLUENT_GAP kept whole (a double
        pole where the closure makes them equal, `snap`). parts: the vertex's blocks, the vertex end's by default;
        ('pp',) under 'dyn' gives Sigma_A and ('b', 'c') Sigma_B."""
        parts = self.parts if parts is None else tuple(parts)
        n, E, f, R, L = self.n, self.E, self.f, self.R, self.L
        FR = np.einsum('xpt,tm->xpm', self.F, R[:n])
        H_inf, poles = self.pole_blocks(self.F, parts)
        H_inf.pp = None                                     # the bare PP block is Sigma_x's
        bc = self._bc(parts)
        pos, res = [], []
        pairs = ([], [], [])                                # (a, b, A) of the pair terms
        acc = np.zeros((n * self.nS, n), dtype=complex)    # F3: [k, p]
        if bc:
            Y = H_inf.left(L)
            acc += np.einsum('xpm,m,xmk->kp', FR, -f, Y[:, :, n:], optimize=True)
        for w_nu, H, _ in poles:
            c = f - float(w_nu.real < 0)
            ms = np.flatnonzero((c != 0) & self.bright)
            if not bc and self.closure == 'qp':
                ms = ms[ms < n]                             # the PP block alone does not reach the satellites
            if not len(ms):
                continue
            Y = H.left(L[:, ms])
            z = E[ms] - w_nu
            Z = Y[:, :, :n]
            if bc:
                den = self.D[None, :] - z[:, None]
                near = np.abs(den) < CLOSED_FORMS_CONFLUENT_GAP
                YQ = Y[:, :, n:]
                if near.any():
                    mi, k = np.nonzero(near)
                    lead = c[ms[mi], None] * np.einsum('xpi,xi->ip', FR[:, :, ms[mi]], YQ[:, mi, k], optimize=True)
                    pairs[0].append(z[mi])
                    pairs[1].append(snap(z[mi], self.D[k]))
                    pairs[2].append(lead[:, :, None] * self.C[k][:, None, :])
                YQd = np.divide(YQ, den[None], out=np.zeros_like(YQ), where=~near[None])
                acc += np.einsum('xpm,m,xmk->kp', FR[:, :, ms], c[ms], YQd, optimize=True)
                Z = Z - np.einsum('xmk,kq->xmq', YQd, self.C, optimize=True)
            pos.append(z)
            res.append(c[ms, None, None] * np.einsum('xpm,xmq->mpq', FR[:, :, ms], Z, optimize=True))
        nF1 = sum(len(p) for p in pos)
        if bc:
            pos.append(self.D)
            res.append(acc[:, :, None] * self.C[:, None, :])
        pairs = tuple(np.concatenate(x) if x else np.zeros((0,) + shape, dtype=complex)
                      for x, shape in zip(pairs, ((), (), (n, n))))
        out = PairedPoleMatrix(np.zeros((n, n)), np.concatenate(pos), np.concatenate(res), pairs)
        if return_counts:
            return out, {'F1': nF1, 'F3': len(self.D) if bc else 0, 'boson poles': len(poles),
                         'pairs': len(pairs[0])}
        return out

    def sigma_c_at(self, z, H_inf=None, poles=None, parts=None):
        """Sigma_A + Sigma_B at the points z by the body form (one sum over m and nu at each z, J(z) whole): a second
        evaluation of sigma_c's pole list. (len(z), n, n)."""
        parts = self.parts if parts is None else tuple(parts)
        n, f, R, L = self.n, self.f, self.R, self.L
        if H_inf is None:
            H_inf, poles = self.pole_blocks(self.F, parts)
            H_inf.pp = None
        FR = np.einsum('xpt,tm->xpm', self.F, R[:n])
        has_inf = any(getattr(H_inf, fld) is not None for fld in Blocks.FIELDS)
        LK = [(w_nu, H.left(L)) for w_nu, H, _ in poles]
        Y_inf = H_inf.left(L) if has_inf else None
        out = []
        for zz in np.atleast_1d(z):
            body = 0.0 if Y_inf is None else -f[None, :, None] * Y_inf
            for w_nu, Y in LK:
                body = body + ((f - float(w_nu.real < 0)) / (zz - self.E + w_nu))[None, :, None] * Y
            out.append(np.einsum('xpm,xmb,bq->pq', FR, body, self.J(zz), optimize=True))
        return np.array(out)

    def sigma(self, hermitian=True):
        """Sigma^(2) - Sigma^(0) as a PairedPoleMatrix: sigma_c plus the static term (sigma_hf_change)."""
        sc = self.sigma_c()
        return PairedPoleMatrix(self.sigma_hf_change(hermitian), sc.poles, sc.residues, sc.pairs)

    def sigma_c_diagonals(self, ps, parts=None):
        """The pp elements of sigma_c, so without the static term, for the orbitals ps, [(poles, residues, pairs,
        counts)], without the closure's eigenvectors or the full residue matrices (`cb_b2_rows.DiagonalRows`). They
        share every step but the last, so a list costs about what one orbital does. pairs = (a, b, A) are the pair
        terms A / ((z - a)(z - b)) of near-confluent poles, and counts the residues 'listed', those 'kept', the 'pairs'
        and their 'kinds' (cb_b2_rows). parts as in sigma_c. With closure 'dyson' each element is SG-I/L's
        (`SGILCycle2.sigma_c_diagonal`), for its response 'TDHF' alone. An orbital with three coupled poles too close
        to split raises ConfluentPoles (`quasiparticles` goes on with the others)."""
        lists = self._diagonals(ps, parts)
        for got in lists:
            if isinstance(got, ConfluentPoles):
                raise got
        return lists

    def _diagonals(self, ps, parts):
        """sigma_c_diagonals' lists, a refused orbital's ConfluentPoles in the place of its list."""
        parts = self.parts if parts is None else tuple(parts)
        if self.closure == 'qp':
            return DiagonalRows(self, ps, parts).run()
        if self.response != 'TDHF' or parts != PARTS['dyn']:
            raise NotImplementedError("closure 'dyson' has the one-orbital path of SG-I/L: response 'TDHF' under 'dyn'")
        return [SGILCycle2.sigma_c_diagonal(self, p, return_counts=True) for p in ps]

    def sigma_c_diagonal(self, p, return_counts=False, parts=None):
        """sigma_c_diagonals for one orbital p: (poles, residues, pairs), and the counts as a fourth item if asked."""
        out = self.sigma_c_diagonals([p], parts)[0]
        return out if return_counts else out[:3]

    def sigma_diagonal(self, p, hermitian=True, parts=None):
        """(Sigma^(2) - Sigma^(0))_pp as a 1 x 1 PairedPoleSum: sigma_c_diagonal plus the static term
        (sigma_hf_change). That term comes with any parts, so ('pp',) and ('b', 'c') together hold it twice."""
        pos, res, pairs = self.sigma_c_diagonal(p, parts=parts)
        static = self.sigma_hf_change(hermitian)[p, p]
        return PairedPoleSum(np.array([[static]]), pos, res[:, None, None], pairs)

    def quasiparticles(self, ps, hermitian=True, out=None, parts=None):
        """[(Root, sigma)] of `quasiparticle` for the orbitals ps from one pass over the response's bosons
        (`sigma_c_diagonals`). out (a list) receives one dict per orbital, that of `paired_root`. An orbital without a
        list (sigma None) or without a root that can be weighed, which `quasiparticle` raises, does not stop the others:
        its Root is NaN, and the reason goes to its dict as 'refused' and into the named flag 'cb_b2_row_refused'."""
        found, static = [], self.sigma_hf_change(hermitian)
        for p, got in zip(ps, self._diagonals(ps, parts)):
            level = float(self.e_hf[p] + static[p, p].real)                 # as paired_root has it
            root, sig, note = Root(p, float('nan'), float('nan'), level), None, {}
            try:
                if isinstance(got, ConfluentPoles):
                    raise got
                pos, res, pairs, _ = got
                sig = PairedPoleSum(np.array([[static[p, p]]]), pos, res[:, None, None], pairs)
                root = paired_root(p, float(self.e_hf[p]), sig, out=note, z_max=CLOSED_FORMS_Z_MAX)
            except (ConfluentPoles, RuntimeError) as err:
                note['refused'] = str(err)
                flag('cb_b2_row_refused', f'no quasiparticle root: {err}', RuntimeWarning)
            found.append((root, sig))
            if out is not None:
                out.append(note)
        return found

    def quasiparticle(self, p, hermitian=True, scan=False, out=None, compress=None, parts=None):
        """(Root, sigma): the root of w = e_p + (Sigma^(2) - Sigma^(0))_pp(w), e_p the start's (HF) level, by
        `paired_root` with z_max = CLOSED_FORMS_Z_MAX (module docstring: the root nearest the level among those with Z
        in [0.5, 2]), and the 1 x 1 PairedPoleSum it was taken on (SGILCycle2.quasiparticle's arguments). The static
        term (`density`) moves the level that the rule measures from, as in SG-I/L. out (a dict) receives
        'quasiparticle', False where no root has such a Z, 'z_above_one', the 'others' and the search's own entries
        (`paired_root`)."""
        sig = self.sigma_diagonal(p, hermitian, parts=parts)
        return paired_root(p, float(self.e_hf[p]), sig, scan, out, compress, z_max=CLOSED_FORMS_Z_MAX), sig
