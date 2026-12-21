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
  Sigma^(0) = Sigma_A + Sigma_B has no static part.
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

Spin. Closed shells in spatial orbitals (s = 2) with singlet bosons, as `sg_il_cycle2`, and MBPTcode's singlet static
kernel. Cost as SG-I/L's: N1 = n (1 + n_S) closure poles, n_S = n_o n_v for either kernel. The full residue matrices
(`sigma_c`) are for small systems; the IP panel takes the one-orbital path (`sigma_c_diagonal`, `quasiparticle`).

The root. Sigma^(2) - Sigma^(0) has negative residues: Sigma_A and Sigma_B close with different ends, so a pp residue
is no square. Its quasiparticle root can then carry Z > 1, which the house rule (Z in (0, 1], `quasiparticle_weight`)
rejects for a satellite. `quasiparticle` takes the root of largest Z in (1, CLOSED_FORMS_Z_MAX] within HEDIN_QP_WINDOW
of the level where there is one, and the house rule's root otherwise (`paired_root` with z_max). Cycle 1's levels
(`cycle1_levels`) keep the house rule, as milestone 2's roots do.
"""
import numpy as np

from src.Base.numerics.constants import (CLOSED_FORMS_CONFLUENT_GAP, CLOSED_FORMS_POLE_MERGE,
                                         CLOSED_FORMS_RANK_TOL, CLOSED_FORMS_Z_MAX)
from src.SingleReference.HedinCycles.closed_forms.poles import PoleSum
from src.SingleReference.HedinCycles.closed_forms.sg_il_cycle2 import (Blocks, PairedPoleSum, SGILCycle2,
                                                                       casida_from_matrices, gap_check, paired_root)

#: the kernel's response inside Sigma^(1)_c: L_0 (approximation (ii)) or L^(1) kept
KERNELS = ('L0', 'L1')
#: the response that closes Sigma^(2): L_0, BSE(2)'s, or TDHF at the levels (a check)
RESPONSES = ('L0', 'L2', 'TDHF')
#: the vertex end: the dynamic kernel on every pair (P-dyn) or the static one on particle-hole pairs (P-ph)
VERTICES = ('dyn', 'ph')
#: the closure line: the quasiparticle line (CB-B2) or SG-I/L's Dyson line (a check)
CLOSURES = ('qp', 'dyson')
#: the blocks of the vertex under each prescription
PARTS = {'dyn': ('pp', 'b', 'c'), 'ph': ('pp',)}


def static_kernel_blocks(levels, B, nocc, kernel):
    """(A_eff, B_eff), each (n_o n_v, n_o n_v) in the pair order ia = i n_v + a: the singlet static correlation kernel
    of BSE(2)@HF at the levels on the response factors B (N_aux, n, n), (pq|rs) = sum_Q B^Q_pq B^Q_rs. kernel 'L0':
    `SecondOrderKernel`'s A(2)(0) and B(2) with the rule 'v' (the paper's). 'L1': `FirstCycleKernel`'s mirror-averaged
    blocks at w = 0 (L^(1) kept), real parts. Each symmetrized, (M + M^T) / 2, as `second_order_bse` adds them."""
    from src.SingleReference.LinearResponse.first_cycle_kernel import FirstCycleKernel
    from src.SingleReference.LinearResponse.second_order_kernel import SecondOrderKernel
    levels, B = np.asarray(levels, dtype=float), np.asarray(B, dtype=float)
    if kernel == 'L0':
        k = SecondOrderKernel(levels, B, nocc, spin='singlet', rule='v')
        A2, B2 = k.A(), k.B()
    elif kernel == 'L1':
        A2, B2 = (np.real(M) for M in FirstCycleKernel(levels, B, nocc, spin='singlet', rule='v').blocks(0.0))
    else:
        raise ValueError(f'kernel {kernel!r} is not one of {KERNELS}')
    return 0.5 * (A2 + A2.T), 0.5 * (B2 + B2.T)


def cycle1_levels(start):
    """(levels, Z, kept) of cycle 1 from (HF) on the start, every orbital: the root of w = e_p + Sigma^(1)_c,pp(w),
    Sigma^(1)_c cycle 1's self-energy at T = 0 (TDHF at the start's levels, the paper's Sigma_TDHF@L_TDHF, SG-I/L's
    `sigma1`, here from the upfolded satellites of a CBB2Cycle2 at the start's levels, which skips SG-I/L's eigenvalue
    problem), by `paired_root`'s house rule: the root of largest weight Z in (0, 1], or where no root has one, the
    root nearest the level (its plain branch). An orbital with no real root at all (NaN) keeps its start level (kept
    True, Z NaN), as the paper's sequence keeps the HF energy."""
    sig = CBB2Cycle2(start, kernel='L1', response='TDHF', vertex='dyn').sigma1()
    none = np.zeros(0, dtype=complex)
    levels, Z = np.array(start.e, dtype=float), np.full(start.N, np.nan)
    kept = np.zeros(start.N, dtype=bool)
    for p in range(start.N):
        _, poles, res = sig.element(p)
        root = paired_root(p, float(start.e[p]), PairedPoleSum(np.zeros((1, 1)), poles, res[:, None, None],
                                                               (none, none, none)))
        if np.isfinite(root.energy):
            levels[p], Z[p] = root.energy, root.weight
        else:
            kept[p] = True
    return levels, Z, kept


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


def snap(a, b):
    """b with the ends closer than CLOSED_FORMS_POLE_MERGE to a set onto a: the exact confluences of the
    quasiparticle closure (E_m - w_nu = D_k where the response's boson is a boson of the kernel at the same level),
    which rounding splits, as double poles."""
    a, b = np.asarray(a, dtype=complex), np.asarray(b, dtype=complex)
    return np.where(np.abs(a - b) <= CLOSED_FORMS_POLE_MERGE, a, b)


class CBB2Cycle2(SGILCycle2):
    """CB-B2's cycle 2 from an (HF) Start at T = 0 and coupling lambda (module docstring).

    levels: eps~ (n,), the start's levels when None. kernel, response, vertex, closure: one of KERNELS, RESPONSES,
    VERTICES, CLOSURES. static_kernel: (A_eff, B_eff) of `static_kernel_blocks`, built at the levels when None and
    needed (response 'L2' or vertex 'ph'; only at coupling 1). For response 'TDHF' under 'dyn' none is needed. A
    static_kernel passed is used as given at any coupling: for a kernel at coupling lambda, build it on the factors
    times sqrt(lambda)."""

    def __init__(self, start, levels=None, kernel='L0', response='L2', vertex='dyn', static_kernel=None,
                 coupling=1.0, closure='qp'):
        for name, value, allowed in (('kernel', kernel, KERNELS), ('response', response, RESPONSES),
                                     ('vertex', vertex, VERTICES), ('closure', closure, CLOSURES)):
            if value not in allowed:
                raise ValueError(f'{name} {value!r} is not one of {allowed}')
        if start.kind != 'HF':
            raise ValueError(f"CBB2Cycle2 takes an (HF) start, got {start.kind!r}")
        if start.spin != 2:
            raise ValueError('CB-B2 is written for closed shells in spatial orbitals (loop factor 2)')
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
                raise ValueError('the static kernel is built at coupling 1 only: pass static_kernel, built by '
                                 'static_kernel_blocks on the factors times sqrt(coupling) for a kernel at this coupling')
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
            super()._tdhf()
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
        out = np.zeros(rho.shape, dtype=np.result_type(rho, float))
        if self.A_eff is None:
            return out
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
            om, XpY, XmY = casida_from_matrices(A, Bm)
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
        eigenpairs of H~ in closed form (closure 'qp', module docstring) or of SG-I/L's H1 ('dyson')."""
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
        gap_check(gap[coupled], 'a satellite of the outgoing leg at a level of the closure line')
        Rb = np.divide(self.Cb, gap, out=np.zeros(gap.shape, dtype=np.result_type(self.Cb, gap)), where=coupled)
        dt = np.result_type(Rb, self.D, float)
        R, L = np.eye(N1, dtype=dt), np.eye(N1, dtype=dt)
        R[:n, n:] = Rb
        L[n:, :n] = -Rb.T
        self.E = np.concatenate([e, self.D]).astype(dt)
        self.R, self.L = R, L
        self.f = np.concatenate([e < self.mu, np.repeat(hole, nS)]).astype(float)
        self.n_complex = int(np.sum(np.abs(self.E.imag) > 0))
        self.H1 = None
        size = np.abs(R[:n]).max(axis=0)
        self.bright = size > CLOSED_FORMS_RANK_TOL * size.max()

    def sigma_hf_change(self, hermitian=True):
        """Sigma_HF[G~] - Sigma_HF[G^(0)] = 0: G~ has the start's density. With closure 'dyson', SG-I/L's change on
        G^(1)'s density."""
        if self.closure == 'dyson':
            return super().sigma_hf_change(hermitian)
        return np.zeros((self.n, self.n))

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
        """Sigma^(2) - Sigma^(0) as a PairedPoleMatrix (no static part): the F1 poles E_m - w_nu and, with the parts b
        and c, the satellites D_k of the incoming leg (as SGILCycle2.sigma_c), a pair E_m - w_nu, D_k closer than
        CLOSED_FORMS_CONFLUENT_GAP kept whole (a double pole where the closure makes them equal, `snap`). parts: the
        vertex's blocks, the vertex end's by default; ('pp',) under 'dyn' gives Sigma_A and ('b', 'c') Sigma_B."""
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
        """Sigma^(2) - Sigma^(0) at the points z by the body form (one sum over m and nu at each z, J(z) whole): a
        second evaluation of sigma_c's pole list. (len(z), n, n)."""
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
        """Sigma^(2) - Sigma^(0) as a PairedPoleMatrix: sigma_c plus the static HF change (zero on G~)."""
        sc = self.sigma_c()
        return PairedPoleMatrix(self.sigma_hf_change(hermitian), sc.poles, sc.residues, sc.pairs)

    def sigma_c_diagonal(self, p, return_counts=False, parts=None):
        """The pp element of Sigma^(2) - Sigma^(0) as (poles, residues, pairs), without the full residue matrices,
        as SGILCycle2.sigma_c_diagonal (the Coulomb ends (pt|..) for the factors, the pieces of H at +-Omega_S rank one
        in the end, the two-boson poles summed in closed form, near-confluent pairs E_m - w_nu = D_k kept whole as
        pair terms), with the response's poles and the kernel's bosons apart. parts as in sigma_c."""
        parts = self.parts if parts is None else tuple(parts)
        bc = self._bc(parts)
        two = self.inner_kernel and 'c' in bc
        n, nS, N1, E, f, R, L = self.n, self.nS, self.N1, self.E, self.f, self.R, self.L
        o, v, Om, D = self.o, self.v, self.Om, self.D
        sOm, nSs = self.sOm, len(self.sOm)
        Rn = R[:n]
        Cp = self.C.reshape(n, nS, n)[:, :, p]                                     # [r, V] = C_((rV), p)
        ends = self.eri[p].astype(complex)                                          # [t] = (pt|..)
        cp, cm = self.proj_seed(ends)                                               # (t, S)
        pos, res = [], []
        pairs = ([], [], [])                                                        # (a, b, A) of the pair terms
        acc = np.zeros(n * nS, dtype=complex)                                       # F3 coefficients [k]
        Pm0 = Ppt0 = None
        if bc:
            # H_inf: the ends with Dr = 0, its bare PP block left out (Sigma_x's)
            lin0, Pm0, Ppt0 = self._linear(np.zeros_like(ends), ends, bc)
            chunk = max(1, int(5e6 // (n * N1)))                                  # about 80 MB of Y
            for first in range(0, N1, chunk):
                ms = np.arange(first, min(N1, first + chunk))
                Y = lin0.left(L[:, ms])                                             # (t, m, N1)
                acc += np.einsum('tm,m,tmk->k', Rn[:, ms], -f[ms], Y[:, :, n:], optimize=True)
        # the response's poles at +-Omega_S: unit pieces (Dr, W) = (rho+_S, field+_S) and (rho-_S, field-_S)
        Dr_u = np.concatenate([self.s_rho_plus, self.s_rho_minus]).astype(complex)
        W_u = np.concatenate([self.s_field_plus, self.s_field_minus]).astype(complex)
        if bc:
            linu, Pmu, Pptu = self._linear(Dr_u, W_u, bc)
        else:
            linu, Pmu, Pptu = Blocks(n, nS, self.nocc), None, None
        if 'pp' in parts:
            linu.pp = np.concatenate([self.s_pp_plus, self.s_pp_minus]).astype(complex)
        a = Om[:, None] + Om[None, :]
        if two:
            gap_check([sOm[S] - a for S in range(nSs)], 'Omega_S of the response against Omega_V + Omega_T')

        def unit(j):
            fields = {fld: getattr(linu, fld) for fld in Blocks.FIELDS}
            return Blocks(n, nS, self.nocc, **{fld: None if a is None else a[j:j + 1] for fld, a in fields.items()})
        nF1 = 0
        for S in range(nSs):
            for sign, j, coef in ((1, S, cp[:, S]), (-1, nSs + S, -cm[:, S])):
                w_nu = sign * sOm[S]
                c = f - float(w_nu.real < 0)
                ms = np.flatnonzero((c != 0) & self.bright)
                if not bc and self.closure == 'qp':
                    ms = ms[ms < n]
                if not len(ms):
                    continue
                H = unit(j)
                if two:
                    H = H + self._two_boson(Pmu[j:j + 1], Pptu[j:j + 1], 1.0 / (w_nu - a), 1.0 / (w_nu + a))
                Y = H.left(L[:, ms])[0]                                             # (m, N1)
                wt = c[ms] * (coef @ Rn[:, ms])
                pos.append(E[ms] - w_nu)
                nF1 += len(ms)
                if not bc:
                    res.append(wt * Y[:, p])
                    continue
                den = D[None, :] - E[ms, None] + w_nu
                YQ = Y[:, n:]
                near = np.abs(den) < CLOSED_FORMS_CONFLUENT_GAP
                if near.any():
                    mi, k = np.nonzero(near)
                    pairs[0].append(E[ms[mi]] - w_nu)
                    pairs[1].append(snap(E[ms[mi]] - w_nu, D[k]))
                    pairs[2].append(wt[mi] * YQ[mi, k] * self.C[k, p])
                YQd = np.divide(YQ, den, out=np.zeros_like(YQ), where=~near)
                acc += np.einsum('m,mk->k', wt, YQd)
                res.append(wt * (Y[:, p] - YQd @ self.C[:, p]))
        if two:
            # the two-boson poles at +-(Omega_V + Omega_T), V <= T: their coefficients at the pole
            wp = 1.0 / (a[None] - sOm[:, None, None])                               # [S, V, T]
            wm = 1.0 / (a[None] + sOm[:, None, None])
            Pm_at = (Pm0 + np.einsum('SVT,xS,STV->xTV', wp, cp, Pmu[:nSs], optimize=True)
                     - np.einsum('SVT,xS,STV->xTV', wm, cm, Pmu[nSs:], optimize=True))
            Ppt_at = (Ppt0 - np.einsum('SVT,xS,STV->xTV', wm, cp, Pptu[:nSs], optimize=True)
                      + np.einsum('SVT,xS,STV->xTV', wp, cm, Pptu[nSs:], optimize=True))
            LQ = L[n:].reshape(n, nS, N1)
            G = np.einsum('um,Tur->mrT', L[:n], self.tS, optimize=True)            # sum_u L_m,u (ur|T)
            iu = np.triu_indices(nS)
            accQ = np.zeros((n, nS), dtype=complex)
            for sign, rows, kap, Pat in ((1, o, self.kap, Pm_at), (-1, v, self.kapt, Ppt_at)):
                c = f - float(sign < 0)
                ms = np.flatnonzero((c != 0) & self.bright)
                if not len(ms):
                    continue
                other = v if sign > 0 else o
                C = np.einsum('xm,xTV->mTV', Rn[:, ms], Pat, optimize=True)         # [m, T, V]
                A = np.einsum('rTm,Vr->mVT', LQ[other][:, :, ms], kap[:, other, p], optimize=True)
                den = E[ms, None, None] - sign * Om[None, None, :] - self.e[rows][None, :, None]   # [m, r, T]
                Gr = G[ms][:, rows]
                near = np.abs(den) < CLOSED_FORMS_CONFLUENT_GAP
                if near.any():
                    mi, ri, T = np.nonzero(near)
                    pa = (E[ms[mi], None] - sign * a[:, T].T).ravel()
                    pairs[0].append(pa)
                    pairs[1].append(snap(pa, (self.e[rows][ri, None] - sign * Om[None, :]).ravel()))
                    pairs[2].append((sign * c[ms[mi], None] * C[mi, T, :] * Gr[mi, ri, T][:, None]
                                     * Cp[rows][ri, :]).ravel())
                Gd = np.divide(Gr, den, out=np.zeros_like(Gr), where=~near)
                B = np.einsum('mrT,rV->mTV', Gd, Cp[rows], optimize=True)
                Q = C * (A.transpose(0, 2, 1) + B)
                pair = Q + Q.transpose(0, 2, 1) - np.einsum('mV,VT->mVT', np.einsum('mVV->mV', Q), np.eye(nS))
                pos.append((E[ms, None] - sign * a[iu][None, :]).ravel())
                res.append((sign * c[ms, None] * pair[:, iu[0], iu[1]]).ravel())
                nF1 += len(ms) * len(iu[0])
                accQ[rows] -= sign * np.einsum('m,mTS,mrT->rS', c[ms], C, Gd, optimize=True)
            acc += accQ.ravel()
        if bc:
            pos.append(D)
            res.append(acc * self.C[:, p])
        pos = np.concatenate(pos) if pos else np.zeros(0, dtype=complex)
        res = np.concatenate(res) if res else np.zeros(0, dtype=complex)
        pairs = tuple(np.concatenate(x) if x else np.zeros(0, dtype=complex) for x in pairs)
        if return_counts:
            return pos, res, pairs, {'F1': nF1, 'F3': len(D) if bc else 0, 'pairs': len(pairs[0])}
        return pos, res, pairs

    def sigma_diagonal(self, p, hermitian=True, parts=None):
        """(Sigma^(2) - Sigma^(0))_pp as a 1 x 1 PairedPoleSum: sigma_c_diagonal plus the static HF change (zero on
        G~)."""
        pos, res, pairs = self.sigma_c_diagonal(p, parts=parts)
        static = self.sigma_hf_change(hermitian)[p, p] if self.closure == 'dyson' else 0.0
        return PairedPoleSum(np.array([[static]]), pos, res[:, None, None], pairs)

    def quasiparticle(self, p, hermitian=True, scan=False, out=None, compress=None, parts=None):
        """(Root, sigma): the root of w = e_p + (Sigma^(2) - Sigma^(0))_pp(w), e_p the start's (HF) level, by
        `paired_root` with z_max = CLOSED_FORMS_Z_MAX (module docstring: a root near the level with Z in (1, z_max]
        wins, since a self-energy with negative residues can carry its quasiparticle at Z > 1; out['z_above_one']
        tells), and the 1 x 1 PairedPoleSum it was taken on (SGILCycle2.quasiparticle's arguments)."""
        sig = self.sigma_diagonal(p, hermitian, parts=parts)
        return paired_root(p, float(self.e_hf[p]), sig, scan, out, compress, z_max=CLOSED_FORMS_Z_MAX), sig
