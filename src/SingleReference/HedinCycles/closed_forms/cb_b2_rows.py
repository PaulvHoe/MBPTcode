"""Diagonal elements of CB-B2's cycle 2 on the quasiparticle closure, for a list of orbitals p at once: the pole lists of
(Sigma^(2) - Sigma^(0))_pp behind `cb_b2_cycle2.CBB2Cycle2.sigma_c_diagonal` and `quasiparticles`.

`CBB2Cycle2.sigma_c` builds the full residue matrices from the closure's eigenvectors R and L (N1 x N1, N1 = n (1 + n_S))
and the whole upfolded vertex of every end. This module makes the same pole list from their structure, never holding an
array of N1^2 numbers. Symbols as in `cb_b2_cycle2` and `sg_il_cycle2`: u, t the levels and y = (r, V) the satellites of
the line, D_y their energies, V and T the kernel's bosons (n_S of them, amplitudes X^V and Y^V, energies Omega_V), S the
response's (X^S, Y^S, Omega_S), a_VT = Omega_V + Omega_T, F the Coulomb factors, o and v the occupied and virtual
orbitals, and <x, y> = sum_ia x_ia y_ia.

The closure. R_u = e_u and L_u = e_u - sum_y Rb_uy e_y for a level, R_y = e_y + sum_t Rb_ty e_t and L_y = e_y for a
satellite, with Rb_ty = Cb_ty / (D_y - eps~_t). So the row L_y^T H of a satellite is a single row of the vertex H, with
n + n_S entries in the satellites (its line block at (r', V), its boson block at (r, V')), and only the n levels need
rows of H summed over all satellites. The poles of the two bosons belong to the levels alone: a satellite's row there is
zero, because the block they fill lies on the other side of the chemical potential.

The pieces of H at -Omega_S are those at +Omega_S with both one-body matrices transposed, (rho-_S, phi_S^T) for
(rho+_S, phi_S), phi_S = Kseed rho+_S. With the density matrix of second order D(A, B) of two first-order ones (`rho2_d`),
J_n[W, B] closed with the boson V is <V|J_n [W, B]> = Tr W D(rho-_V, B), so every coupling of three bosons in the
blocks of S is one of

    P_TV = <V|gamma+_T>  = Tr phi_S D(rho+_T, rho-_V) + Tr kappa^T  D(rho_S, rho-_V) + Tr kappa~^V D(rho_S, rho+_T),
    M_TV = <V|gamma-_T>  = Tr phi_S D(rho-_T, rho-_V) + Tr kappa~^T D(rho_S, rho-_V) + Tr kappa~^V D(rho_S, rho-_T),
    N_TV = <V~|gamma+_T> = Tr phi_S D(rho+_T, rho+_V) + Tr kappa^T  D(rho_S, rho+_V) + Tr kappa^V  D(rho_S, rho+_T),

M and N symmetric, and the rest follows by transposition: <V~|gamma-_T> = P_VT, and at -Omega_S P, M and N become P^T, N
and M. With W_oo and W_vv the diagonal blocks of W and A = (x, y) for the elements A_ai = x_ia, A_ia = y_ia,

    Tr W D(A, B) = <y_B, x_A W_vv^T - W_oo^T x_A> + <x_B, y_A W_vv - W_oo y_A>,

two matrix products per term (`commutator`). For bare pairs (kernel 'L0') the terms in kappa are absent, M = N = 0, and
P_(ia),(jb) = delta_ij phi_ba - delta_ab phi_ij is applied without being built.

The couplings (ur|V) and the ends gamma0_(ur) = J_n [(ur|..), rho_S] go through the factors, (ur|V) = sum_Q F^Q_ur q_QV,
so that the levels' rows are one product of (Rb, F) with (P, Z) for each S, where Z (N_aux, n_S) holds both.

Confluences. A pair of poles closer than CLOSED_FORMS_CONFLUENT_GAP is never split into partial fractions, but kept whole
as A / ((z - a)(z - b)) (`PairedPoleSum`). Four kinds occur:
(a) a pole E_m -+ Omega_S on a satellite D_y of the incoming leg,
(b) a pole eps~_u -+ a_VT on a satellite D_y, which happens where (c) does,
(c) a satellite of the closure on one of its levels, D_y = eps~_t, where Rb_ty would diverge,
(d) Omega_S = a_VT, a boson of the response on a pair of the kernel's.
In (c) and (d) the pair is multiplied by the incoming leg's 1 / (z - D_k), which is split from it (`_Collect.triple`)
as long as the splitting costs no accuracy (CLOSED_FORMS_TRIPLE_LOSS). Beyond that three coupled poles coincide, and the
orbital is refused with ConfluentPoles, the others not. With the check's response 'TDHF' and kernel 'L1' that happens
wherever a satellite also sits on a level, with the other responses only where two coincidences meet by accident.

Each of these splittings is an identity at any distance, so a larger gap changes no value (the test runs 0.2 Ha), up to
the distance at which a satellite counts as close to a level across the chemical potential. That pair is never kept
whole, so its term is then lost: from a gap of 0.5 Ha (LiH/STO-3G) to 1.5 Ha (HF/STO-3G) on the elements are off by 4 to
20 %. The gap in use is 1e-6 Ha.

Cost in flops, over all response bosons: 2 n^2 n_S^2 (n_S + N_aux) for the levels' rows and 8 n_S^4 for the couplings
with kernel 'L1', 2 n^2 n_S^2 (N_aux + 2 n) with 'L0', nearly all of it in matrix products and shared by the orbitals p.
Each p adds about 5 n n_S^3 ('L1', the poles of two bosons). Memory: the start's integrals (2 n^4 numbers), a few arrays
of n^2 n_S, and per orbital the residues, n n_S (n_S' + 1) of them and with kernel 'L1' n n_S (n_S + 1) / 2 more, and the
list of the poles kept.
"""
import numpy as np

from src.Base.numerics.constants import (CLOSED_FORMS_CONFLUENT_GAP, CLOSED_FORMS_POLE_MERGE, CLOSED_FORMS_ROW_BATCH,
                                         CLOSED_FORMS_ROW_CUT, CLOSED_FORMS_TRIPLE_LOSS)
from src.SingleReference.HedinCycles.closed_forms.sg_il_cycle2 import ConfluentPoles, near_pairs


def commutator(x, W, nocc):
    """x W_vv - W_oo x (..., n_o, n_v) for amplitudes x (..., n_o, n_v) and one-body matrices W (..., n, n)."""
    return x @ W[..., nocc:, nocc:] - W[..., :nocc, :nocc] @ x


def snap(a, b):
    """b with the ends closer than CLOSED_FORMS_POLE_MERGE to a set onto a: the exact confluences of the
    quasiparticle closure (E_m - w_nu = D_k where the response's boson is a boson of the kernel at the same level),
    which rounding splits, as double poles."""
    a, b = np.asarray(a, dtype=complex), np.asarray(b, dtype=complex)
    return np.where(np.abs(a - b) <= CLOSED_FORMS_POLE_MERGE, a, b)


class _Collect:
    """What one orbital's list gathers beside its regular residues: the coefficients F3 of the satellites (acc, to be
    multiplied by the incoming coupling Cp), single poles and pair terms. refused: why the orbital has no list, or
    None."""

    def __init__(self, Cp, D, dtype):
        self.Cp, self.D = Cp.ravel(), D
        self.acc = np.zeros(Cp.size, dtype=dtype)
        self.pos, self.res, self.pairs, self.kinds = [], [], ([], [], []), {}
        self.refused = None

    def pair(self, a, b, A, kind):
        """The pair terms A / ((z - a)(z - b)) of a kind of confluence ('a' to 'd', module docstring)."""
        A = np.atleast_1d(A)
        keep = A != 0
        if keep.any():
            self.kinds[kind] = self.kinds.get(kind, 0) + int(keep.sum())
            a, b = np.broadcast_to(a, A.shape)[keep], np.broadcast_to(b, A.shape)[keep]
            for held, x in zip(self.pairs, (a, snap(a, b), A[keep])):
                held.append(np.array(x))

    def triple(self, a, b, A0, k, Ak, kind):
        """[A0 + sum_k Ak_k Cp_k / (z - D_k)] / ((z - a)(z - b)) for one pair (a, b) kept whole: the poles D_k are
        split from it, 1 / ((z - a)(z - b)(z - D)) = -1 / ((z - a)(z - b) d_a) + [1 / (z - D) - 1 / (z - b)] / (d_a d_b)
        with d_a = D - a and d_b = D - b. The last two terms cancel to rounding times Ak Cp / (d_a d_b): three poles so
        close that this exceeds CLOSED_FORMS_TRIPLE_LOSS (Ha^2) refuse the orbital."""
        end = Ak * self.Cp[k]
        on = end != 0
        k, Ak, end = k[on], Ak[on], end[on]
        da, db = self.D[k] - a, self.D[k] - b
        if np.any(np.finfo(float).eps * np.abs(end) > CLOSED_FORMS_TRIPLE_LOSS * np.abs(da * db)):
            self.refused = f'three coupled poles too close to split at {np.real(a):.6f} Ha'
            return
        self.pair(a, b, A0 - (end / da).sum(), kind)
        self.pos.append(np.atleast_1d(b))
        self.res.append(np.atleast_1d(-(end / (da * db)).sum()))
        np.add.at(self.acc, k, Ak / (da * db))


class _Orbital:
    """The p-dependent arrays of one element: the Coulomb ends g_t = (pt|..), their projections cp on the response's
    bosons, the incoming couplings Cp (kappa^V_rp for an occupied r and kappa~^V_rp for a virtual one) and Kq (the other
    two), the start's kernel K_(rp),(st), and the results."""

    def __init__(self, c, p, two, dtype):
        n, nS, no = c.n, c.nS, c.nocc
        self.p, self.g = p, c.eri[p]
        self.cp = c.proj_seed(self.g)[0]                    # <S|g_t> = <S~|g_t>, (n, n_S'): real orbitals
        self.Cp = np.ascontiguousarray(c.C.reshape(n, nS, n)[:, :, p])
        self.Kq = np.concatenate([c.kapt[:, :no, p].T, c.kap[:, no:, p].T])
        self.K = c.Kmat.reshape(n, n, n, n)[:, p]           # [r, s, t] = K_(rp),(st)
        self.out = _Collect(self.Cp, c.D, dtype)
        # the satellites' poles D_y -+ Omega_S: first their weights sum_t <S|g_t> Rb_ty, then the residues
        self.res_y = (self.cp.T @ c.Rb.reshape(n, n * nS)).reshape(len(c.sOm), n, nS).astype(dtype, copy=False)
        self.res_u = np.zeros((len(c.sOm), n), dtype=dtype)         # the levels' poles eps~_u -+ Omega_S
        self.gamma = np.zeros((n, nS * (nS + 1) // 2), dtype=dtype) if two else None


class DiagonalRows:
    """The pole lists of the pp elements for the orbitals ps of a CBB2Cycle2 on the quasiparticle closure (module
    docstring). parts: the vertex's blocks, as in `CBB2Cycle2.sigma_c`."""

    def __init__(self, c, ps, parts):
        self.c, self.parts = c, parts
        n, no, nS = c.n, c.nocc, c.nS
        self.o, self.v = slice(0, no), slice(no, n)
        self.line, self.boson = 'b' in parts, 'c' in parts
        self.two = c.inner_kernel and self.boson
        self.dtype = np.result_type(c.F, c.eri, c.X, c.sX, c.D, c.Rb, float)     # F is imaginary for a coupling < 0
        self.orbitals = [_Orbital(c, p, self.two, self.dtype) for p in ps]
        if not (self.line or self.boson):
            return
        o, v = self.o, self.v
        F = c.F
        # the eigensolver's amplitudes come transposed in memory, where numpy's stacked products leave BLAS
        self.X, self.Y, self.sX, self.sY = (np.ascontiguousarray(x) for x in (c.X, c.Y, c.sX, c.sY))
        self.sumT, self.difT = (np.ascontiguousarray(x.reshape(nS, nS).T) for x in (c.X + c.Y, c.X - c.Y))
        self.Rb, self.t = c.Rb, c.Cb.reshape(n, n, nS)      # [u, r, V]: Rb_u,(rV) and (ur|V)
        self.D = c.D.reshape(n, nS)
        self.a = c.Om[:, None] + c.Om[None, :]
        self.iu = np.triu_indices(nS)
        self.sides = ((o, 1), (v, -1))                      # the levels u of the poles at +Omega_S and at -Omega_S
        if self.line:
            # the levels' rows of the blocks b: one product over (r' of Rb, orbitals of (ur|V)) for each side of r
            self.stack = {side: (np.concatenate([self.Rb[u][:, o], self.t[u][:, v]], axis=1),
                                 np.concatenate([self.t[u][:, o], self.Rb[u][:, v]], axis=1)) for u, side in self.sides}
        if self.boson:
            self.F = F
            Ff = F.transpose(1, 2, 0)                       # [u, r, Q]
            self.q = F[:, o, v].reshape(len(F), nS) @ self.sumT
            self.left = {(side, k): (np.concatenate([self.Rb[u][:, r], Ff[u][:, r]], axis=2) if c.inner_kernel
                                     else Ff[u][:, r]).reshape(-1, (nS if c.inner_kernel else 0) + len(F))
                         for u, side in self.sides for k, r in enumerate((o, v))}

    # ------------------------------------------------------------------------------- one response boson
    def close(self, a, b):
        """(a X^T + b Y^T, a Y^T + b X^T) for a, b (..., n_S), by the products with X + Y and X - Y."""
        plus, minus = 0.5 * (a + b) @ self.sumT, 0.5 * (a - b) @ self.difT
        return plus + minus, plus - minus

    def couplings(self, xS, yS, phi):
        """(P, M, N) of the response boson with amplitudes xS and yS and field phi (kernel 'L1'). In P the commutators
        of (X, Y) with phi enter once in place of the twice of its definition: <[X_T, phi^T], X_V> = <[X_V, phi], X_T>,
        which halves them between P's two parts as M and N have them."""
        c, no, nS = self.c, self.c.nocc, self.c.nS

        def f(x, W):
            return commutator(x, W, no).reshape(nS, nS)
        P, N = self.close(0.5 * f(self.X, phi.T) + f(xS, c.kapt), 0.5 * f(self.Y, phi) + f(yS, c.kap))
        M, Q = self.close(0.5 * f(self.Y, phi.T) + f(xS, c.kap), 0.5 * f(self.X, phi) + f(yS, c.kapt))
        return P + Q.T, M + M.T, N + N.T

    def apply_P(self, x, P, W, transpose=False):
        """x P (or x P^T) for x (..., n_S), P the matrix (kernel 'L1') or W the field that stands for it (bare pairs)."""
        if P is not None:
            return x @ (P.T if transpose else P)
        no, nS = self.c.nocc, self.c.nS
        return commutator(x.reshape(x.shape[:-1] + (no, nS // no)), W if transpose else W.T, no).reshape(x.shape)

    def boson_piece(self, S):
        """Everything of the response boson S that no orbital p enters, then each orbital's residues."""
        c, no, nS, e = self.c, self.c.nocc, self.c.nS, self.c.e
        gap = CLOSED_FORMS_CONFLUENT_GAP
        w, xS, yS, phi = c.sOm[S], self.sX[S], self.sY[S], c.s_field_plus[S]
        # phi_rs / (eps~_s - eps~_r + Omega_S): the line block of a satellite's row and, for bare pairs, its boson block
        den = e[None, :] - e[:, None] + w
        near_line = np.abs(den) < gap
        psi = np.divide(phi, den, out=np.zeros(phi.shape, dtype=np.result_type(phi, den)), where=~near_line)
        P = Mw = Nw = Pw = None
        near_boson = near_two = (np.zeros(0, dtype=int),) * 2
        if self.two:
            P, M, N = self.couplings(xS, yS, phi)
            den = w - self.a
            near_two = np.nonzero(np.triu(np.abs(den) < gap))
            Mw = np.divide(M, den, out=np.zeros_like(M), where=~(np.abs(den) < gap))
            Nw = N / (w + self.a)
            den = c.Om[:, None] - c.Om[None, :] + w
            near = np.abs(den) < gap
            near_boson = np.nonzero(near)
            Pw = np.divide(P, den, out=np.zeros_like(P), where=~near)
        Z = ()
        if self.boson:
            Ax = commutator(xS, self.F, no).reshape(-1, nS)
            Ay = commutator(yS, self.F, no).reshape(-1, nS)
            if self.c.inner_kernel:
                Z = self.close(Ax, Ay)
                Z = (Z[0] + self.q @ Mw, Z[1] - self.q @ Nw)
            else:
                Z = (Ax, Ay)
        rows = []
        for orb in self.orbitals:
            qp = self.incoming(orb, xS, yS, Mw, Nw)
            rows.append(qp)
            self.satellites(orb, S, qp, phi, psi, near_line, P, Pw, near_boson)
            self.near_closure(orb, S, qp, phi, P)
            if self.two:
                for V, T in zip(*near_two):
                    self.near_bosons(orb, S, V, T, M[T, V])
        for u, side in self.sides:
            self.levels(S, u, side, rows, xS, yS, phi, P, Z if side > 0 else Z[::-1])
        return None if not self.two else -(Mw + Nw)[self.iu]

    def incoming(self, orb, xS, yS, Mw, Nw):
        """The vertex's elements between a satellite (r, V) and p (block QP) at +Omega_S and at -Omega_S: two arrays
        (n, n_S)."""
        o, v, no, nS, Kq = self.o, self.v, self.c.nocc, self.c.nS, orb.Kq
        plus, minus = np.zeros((2, self.c.n, nS), dtype=self.dtype)
        if self.line:
            plus[o] += yS @ Kq[v]
            plus[v] -= xS.T @ Kq[o]
            minus[o] += xS @ Kq[v]
            minus[v] -= yS.T @ Kq[o]
        if self.boson:
            # (K D(rho_S, rho+-_V))_rp, K the start's kernel
            KT = orb.K.transpose(0, 2, 1)
            k1, k2 = commutator(xS, orb.K, no).reshape(-1, nS), commutator(yS, KT, no).reshape(-1, nS)
            k3, k4 = commutator(yS, orb.K, no).reshape(-1, nS), commutator(xS, KT, no).reshape(-1, nS)
            if self.c.inner_kernel:
                XT, YT = self.X.reshape(nS, nS).T, self.Y.reshape(nS, nS).T
                plus[o] += k1[o] @ YT + k2[o] @ XT
                plus[v] += k1[v] @ XT + k2[v] @ YT
                minus[o] += k3[o] @ YT + k4[o] @ XT
                minus[v] += k3[v] @ XT + k4[v] @ YT
            else:
                plus[o] += k2[o]
                plus[v] += k1[v]
                minus[o] += k4[o]
                minus[v] += k3[v]
        if self.two:
            plus[o] -= Kq[o] @ Nw
            plus[v] += Kq[v] @ Mw
            minus[o] += Kq[o] @ Mw
            minus[v] -= Kq[v] @ Nw
        return plus, minus

    def satellites(self, orb, S, qp, phi, psi, near_line, P, Pw, near_boson):
        """The poles D_y -+ Omega_S of the closure's satellites y (occupied r at +Omega_S, virtual r at -Omega_S)."""
        o, v, no, nS = self.o, self.v, self.c.nocc, self.c.nS
        Cp, out, w = orb.Cp, orb.out, self.c.sOm[S]
        acc = out.acc.reshape(self.c.n, nS)
        for r, plus, side in ((o, qp[0], 1), (v, qp[1], -1)):
            weight = orb.res_y[S, r].copy()
            row = plus[r].copy()
            if self.line:
                line = side * (psi[r, r] if side > 0 else psi[r, r].T)                       # [r, r']
                row -= line @ Cp[r]
                acc[r] += line.T @ weight
            if self.boson:
                row += self.apply_P(Cp[r], Pw, psi, transpose=True)
                acc[r] -= self.apply_P(weight, Pw, psi)
            orb.res_y[S, r] = weight * row
            z = self.D[r] - side * w
            if self.line:
                # (a), the pair of (r, V) and (r', V), V any
                for i, j in zip(*np.nonzero(near_line[r, r] if side > 0 else near_line[r, r].T)):
                    out.pair(z[i], self.D[r][j], weight[i] * (phi[r, r] if side > 0 else phi[r, r].T)[i, j] * Cp[r][j], 'a')
            if self.boson and self.c.inner_kernel:
                # (a), the pair of (r, V) and (r, V'), r any
                for V, T in zip(*near_boson):
                    out.pair(z[:, V], self.D[r][:, T], -side * weight[:, V] * P[V, T] * Cp[r][:, T], 'a')
            elif self.boson:
                # the same for bare pairs V = (i, a): V' = (i, b) and (j, a)
                nv = nS // no
                Wt, Ct = weight.reshape(-1, no, nv), Cp[r].reshape(-1, no, nv)
                zt, Dt = z.reshape(-1, no, nv), self.D[r].reshape(-1, no, nv)
                for b, a in zip(*np.nonzero(near_line[v, v])):
                    out.pair(zt[:, :, a], Dt[:, :, b], -side * Wt[:, :, a] * phi[v, v][b, a] * Ct[:, :, b], 'a')
                for i, j in zip(*np.nonzero(near_line[o, o])):
                    out.pair(zt[:, i], Dt[:, j], side * Wt[:, i] * phi[o, o][i, j] * Ct[:, j], 'a')

    def levels(self, S, u, side, rows, xS, yS, phi, P, Z):
        """The poles eps~_u -+ Omega_S of the levels u (occupied at +Omega_S, virtual at -Omega_S)."""
        c, o, v, n, nS = self.c, self.o, self.v, self.c.n, self.c.nS
        eu, w = c.e[u], c.sOm[S]
        nu = len(eu)
        Y = np.zeros((nu, n, nS), dtype=self.dtype)
        if self.line:
            field, x, y = (phi.T, xS, yS) if side > 0 else (phi, yS, xS)
            np.matmul(np.concatenate([-field[o, o], x], axis=1), self.stack[side][0], out=Y[:, o])
            np.matmul(np.concatenate([-y.T, -field[v, v]], axis=1), self.stack[side][1], out=Y[:, v])
        if self.boson:
            for k, (r, transpose, sign) in enumerate(((o, side < 0, 1.0), (v, side > 0, -1.0))):
                if c.inner_kernel:
                    right = np.concatenate([sign * (P.T if transpose else P), Z[k]])
                    Y[:, r] += (self.left[side, k] @ right).reshape(nu, -1, nS)
                else:
                    Y[:, r] += (self.left[side, k] @ Z[k]).reshape(nu, -1, nS)
                    Y[:, r] += sign * self.apply_P(self.Rb[u][:, r], None, phi, transpose)
        # the poles eps~_u -+ Omega_S against the satellites D_k, (a) where they meet
        den = self.D[None] - (eu - side * w)[:, None, None]
        Yf = Y.reshape(nu, n * nS)
        i, k = near_pairs(eu, c.D, side * w, CLOSED_FORMS_CONFLUENT_GAP)
        den = den.reshape(nu, n * nS)
        den[i, k] = np.inf
        whole = Yf[i, k].copy()
        Yf /= den
        minus = 0 if side > 0 else 1
        pp = c.s_pp_plus[S] if side > 0 else c.s_pp_minus[S]
        for orb, qp in zip(self.orbitals, rows):
            weight, Cp = orb.cp[u, S], orb.Cp.ravel()
            res = -(self.Rb[u].reshape(nu, -1) @ qp[minus].ravel()) - Yf @ Cp
            if 'pp' in self.parts:
                res = res + pp[u, orb.p]
            orb.res_u[S, u] = weight * res
            orb.out.acc += weight @ Yf
            orb.out.pair((eu - side * w)[i], c.D[k], weight[i] * whole * Cp[k], 'a')

    def near_closure(self, orb, S, qp, phi, P):
        """(c): the levels t and the satellites y = (r, V) of the closure within the gap, whose term Cb_ty / ((z' -
        eps~_t)(z' - D_y)) of the line, z' = z +- Omega_S, stays whole."""
        c, n, nS = self.c, self.c.n, self.c.nS
        for t, r, V in zip(*c.closure_pairs):
            side = 1 if t < c.nocc else -1
            on = self.o if side > 0 else self.v
            row = np.zeros((n, nS), dtype=self.dtype)
            if self.boson:
                unit = np.zeros(nS)
                unit[V] = 1.0
                row[r] -= side * self.apply_P(unit, P, phi)
            if self.line:
                row[on, V] += phi[r, on] if side > 0 else phi[on, r]
            b = orb.cp[t, S] * self.t[t, r, V]
            k = np.flatnonzero(row)
            orb.out.triple(c.e[t] - side * c.sOm[S], self.D[r, V] - side * c.sOm[S],
                           b * qp[0 if side > 0 else 1][r, V], k, b * row.ravel()[k], 'c')

    def near_bosons(self, orb, S, V, T, m):
        """(d): the response's boson S within the gap of the pair (V, T) of the kernel's, whose product of poles stays
        whole for every level u, with the coupling m = M_TV."""
        c, nS = self.c, self.c.nS
        for u in range(c.n):
            side, near, far = (1, self.o, self.v) if u < c.nocc else (-1, self.v, self.o)
            b = side * orb.cp[u, S] * m
            A0, k, Ak = 0.0, [], []
            for x, y in {(T, V), (V, T)}:
                A0 += self.Rb[u, far, x] @ orb.Kq[far, y]
                k.append(np.arange(c.n)[near] * nS + y)
                Ak.append(-self.t[u, near, x])
            orb.out.triple(c.e[u] - side * c.sOm[S], c.e[u] - side * self.a[V, T], b * A0, np.concatenate(k),
                           b * np.concatenate(Ak), 'd')

    # --------------------------------------------------------------------- the parts without a response pole
    def bare(self, orb):
        """The vertex at infinite frequency (the ends g_t alone), which reaches the satellites D_k only."""
        c, o, v, no, n, nS = self.c, self.o, self.v, self.c.nocc, self.c.n, self.c.nS
        acc, g, Rb = orb.out.acc.reshape(n, nS), orb.g, self.Rb
        for r, t, sign in ((o, v, -1.0), (v, o, 1.0)):
            if self.line:
                acc[r] += sign * np.einsum('tqV,tqr->rV', Rb[t][:, r], g[t][:, r, r], optimize=True)
            if self.boson:
                gt = g[t][:, None]                                                      # [t, r, q, q']
                x = Rb[t][:, r]
                if c.inner_kernel:
                    for amp in (self.X.reshape(nS, nS), self.Y.reshape(nS, nS)):
                        end = commutator((x @ amp).reshape(x.shape[:2] + (no, n - no)), gt, no).sum(axis=0)
                        acc[r] += end.reshape(-1, nS) @ amp.T
                else:
                    acc[r] += commutator(x.reshape(x.shape[:2] + (no, n - no)), gt, no).sum(axis=0).reshape(-1, nS)

    def two_bosons(self, orb):
        """The residues of the poles eps~_u -+ a_VT, V <= T, (n, n_S (n_S + 1) / 2), and their share of the satellites'
        coefficients."""
        c, o, v, no, n, nS = self.c, self.o, self.v, self.c.nocc, self.c.n, self.c.nS
        X, Y = self.X, self.Y
        XT, YT = X.reshape(nS, nS).T, Y.reshape(nS, nS).T
        acc, iu = orb.out.acc.reshape(n, nS), self.iu
        res = np.zeros((n, len(iu[0])), dtype=self.dtype)
        C = np.zeros((nS, nS), dtype=self.dtype)
        off = iu[0] != iu[1]
        for u in range(n):
            near, far, side = (o, v, 1) if u < no else (v, o, -1)
            C[iu] = orb.gamma[u]
            C.T[iu] = orb.gamma[u]
            C += commutator(Y, orb.g[u], no).reshape(nS, nS) @ XT + commutator(X, orb.g[u], no).reshape(nS, nS) @ YT
            # Rb_(r, (u, T)) = (ur|T) / (D_uT - eps~_r): the closure's own denominators, zero where (c) keeps the pair
            G = self.Rb[near, u]                                                        # [r, T]
            Q = C * (G.T @ orb.Cp[near] - self.Rb[u, far].T @ orb.Kq[far])               # [T, V]
            res[u] = Q[iu] + off * Q.T[iu]
            acc[near] -= G @ C
            for t, r, T in zip(*c.closure_pairs):
                if r == u:                                                              # (b), every V
                    orb.out.pair(c.e[u] - side * self.a[T], self.D[t], C[T] * self.t[t, u, T] * orb.Cp[t], 'b')
        return res

    # ------------------------------------------------------------------------------------------ the lists
    def run(self):
        """[(poles, residues, (a, b, A), counts)] over the orbitals: real arrays for real amplitudes, and for real
        coupling with excitations of negative norm complex ones whose imaginary parts are zero. The residues below
        CLOSED_FORMS_ROW_CUT of the list's largest are left out. A refused orbital (`_Collect.triple`) has its
        ConfluentPoles in the place of its list."""
        c, n = self.c, self.c.n
        if self.line or self.boson:
            batch, first = [], 0
            for S in range(len(c.sOm)):
                batch.append(self.boson_piece(S))
                if self.two and (len(batch) == CLOSED_FORMS_ROW_BATCH or S == len(c.sOm) - 1):
                    G = np.array(batch)
                    for orb in self.orbitals:
                        orb.gamma += orb.cp[:, first:S + 1] @ G
                    batch, first = [], S + 1
        else:
            for orb in self.orbitals:                       # the PP block alone: the levels' poles
                pp = np.concatenate([c.s_pp_plus[:, :c.nocc, orb.p], c.s_pp_minus[:, c.nocc:, orb.p]], axis=1)
                orb.res_u += orb.cp.T * pp
        side = np.where(np.arange(n) < c.nocc, 1.0, -1.0)
        lists = []
        for orb in self.orbitals:
            out = orb.out
            if out.refused:
                lists.append(ConfluentPoles(f'orbital {orb.p}: {out.refused}'))
                continue
            families = [(orb.res_u, lambda S, u: c.e[u] - side[u] * c.sOm[S])]
            if self.line or self.boson:
                self.bare(orb)
                families.append((orb.res_y, lambda S, r, V: self.D[r, V] - side[r] * c.sOm[S]))
                if self.two:
                    a = self.a[self.iu]
                    families.append((self.two_bosons(orb), lambda u, j: c.e[u] - side[u] * a[j]))
                families.append((out.acc * out.Cp, lambda k: c.D[k]))
            if out.res:
                extra, at = np.concatenate(out.res), np.concatenate(out.pos)
                families.append((extra, lambda k: at[k]))
            cut = CLOSED_FORMS_ROW_CUT * max(np.abs(r).max(initial=0.0) for r, _ in families)
            pos, res = [], []
            for r, where in families:
                kept = np.nonzero(np.abs(r) > cut)
                pos.append(where(*kept))
                res.append(r[kept])
            pairs = tuple(np.concatenate(x) if x else np.zeros(0) for x in out.pairs)
            pos, res = np.concatenate(pos), np.concatenate(res)
            counts = {'listed': sum(r.size for r, _ in families), 'kept': len(pos), 'pairs': len(pairs[0]),
                      'kinds': dict(sorted(out.kinds.items()))}
            lists.append((pos, res, pairs, counts))
            orb.res_y = orb.gamma = None
        return lists
