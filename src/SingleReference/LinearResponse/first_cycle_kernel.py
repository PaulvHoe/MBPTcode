"""BSE(2)'s second-cycle kernel without the paper's approximation (ii), L^(1) -> L_0^(2): the particle-hole
projection of i delta Sigma_c^(1) / delta G with Sigma_c^(1)[G] = i v G Xi^(1) L^(1)[G], the first cycle's response
L^(1) kept and differentiated (van Hoegaerden and Foerster, Eq. dLdG without the replacement). Spatial orbitals,
closed shell, singlet or triplet; T = 0; real orbitals; chemists' integrals (pq|rs), (pq|W|rs).

The derivation and the working equations are in ~/Documents/BSE2_port/kernel_without_L0_2026-12/ (DERIVATION.md);
this module evaluates them as the upfolded vertex of a bare particle-hole seed closed on a measured pair.

Bosons. L^(1) is the response of the kernel K_L (TDHF, K_L = v - v_x, or the static BSE of the GW sequence, its
exchange slot W0) at the levels eps: Omega_m > 0, X^m, Y^m (o x v, X^T X - Y^T Y = 1). Two sets enter: the singlet
bosons S, attached to a Coulomb end (pq|m) = sum_kc (pq|kc) (X + Y)^m_kc, and the bosons C of the kernel's own spin
(C = S for the singlet kernel, the triplet bosons for the triplet kernel), attached only to the vertex end. With
s = 1 for singlets and 0 for triplets and K any kernel with exchange slot W,

    (K^s rho)_pq = sum_rs [2 s (pq|rs) - (pr|W|qs)] rho_rs,      rho^m_ck = X^m_kc, rho^m_kc = Y^m_kc (rho~: X <-> Y),

the couplings are t^m = (..|m) (S), K^S_m = K_V^1 rho^m (S), K^C_n = K_V^s rho^n (C), Lambda^S_m = K_L^1 rho^m (S) and
Lambda^C_n = K_L^s rho^n (C), K_V the vertex kernel Xi^(1) (exchange slot v, or W0 for the GW sequence).

Negative norm. Where A - B has negative eigenvalues, an excitation of real energy can have X^T X - Y^T Y = -1, as a
degenerate pair of C2 and of BN has from (HF). L^(1) then has the poles +-Omega_m with residues of the opposite sign.
Every sum over a boson below holds its amplitudes twice, once in t^m (S) or in K^C_n (C), so the sign of the norm goes
on these two alone (`_Bosons.signed`). Such a boson is refused unless the caller passes a solver that finds it
(`signed_casida`), as the closed forms of the Hedin cycles do (closed_forms.cb_b2_cycle2.static_kernel_blocks).

Blocks. For a seed e_rs (one occupied, one empty index) the vertex has orbital -> satellite (pq), satellite ->
orbital (qp) and satellite -> satellite (qq) blocks; satellites (r', m) sit at e_r' - Omega_m (r' occupied) or
e_r' + Omega_m (r' empty). The measured pair (x, y) closes them with one factor per satellite (closing below). The
four blocks of the kernel, indexed (ia),(jb) as SecondOrderKernel, are

    A+ = Kt_(ai),(bj)(w),   A- = Kt_(ia),(jb)(w),   B1 = Kt_(ai),(jb)(w),   B2 = Kt_(ia),(bj)(w).

K_L = 0 (response='L0') turns the bosons into bare pairs and gives SecondOrderKernel's table T at the same slots: the
paper's kernel. With L^(1) kept the kernel is not symmetric: Sigma_c^(1) puts v at one end and Xi^(1) at the other.
Its mirror (the kernel of Sigma_c^(1) transposed) is Kt_(qp),(sr)(-w), so the rules average, as the paper's rules do:

    'v'        K_V = K_L = v - v_x                       A(w) = [A+(w) + A-(-w)] / 2,  B(w) = [B1(w) + B2(-w)] / 2
    'average'  K_V = K_L = v - W0                        the same average
    '2sosex'   K_L = v - W0: 2 avg(K_V = v - W0) - avg(K_V = v - v_x)

In the L_0 limit these are SecondOrderKernel's rules exactly ('average' checked to 1e-16 in the tests). The caller
symmetrizes A(0) and B(0) as for the paper's kernel. Unlike the paper's B(2), B(w) depends (weakly) on w.

Cost per frequency: O(o^4 v^4) for the closing of the satellite-satellite block plus O(n^2 o^2 v^3) for the
per-seed contraction of the four-index integrals, which are held in memory (n^4). Measured on one thread:
1.9 ns o^4 v^4 + 1.0 ns 2 n^2 o^2 v^3. Seeds are processed one at a time.

The general seed. The kernel is linear in its seed, so apply(w, x, y) evaluates it once on
Z = sum_jb (x_jb e_bj + y_jb e_jb) and closes it on every measured pair: E_ai = A+ x + B1 y and E_ia = B2 x + A- y,
the four raw blocks applied to (x, y) without building them. The seed's blocks are then full arrays (the line a
satellite column per orbital), and every contraction runs through the pair index (o v) or the density-fitting
factors, so one application costs about O(n^2 (ov)^2), a few hundred times less than the four blocks for
C2H4/aug-cc-pVTZ. form(w, x, y) gives the rule's mirror-averaged form
x^T A(w) x + y^T A(-w) y + x^T B(w) y + y^T B(-w) x = [F(w; x, y) + F(-w; y, x)] / 2 per vertex slot, with
F(w; x, y) = x . E_ai + y . E_ia: dBSE(2) needs it at Omega and Omega +- a step, instead of the whole kernel.
"""
import numpy as np

from src.SingleReference.LinearResponse.second_order_kernel import SLOT_RULES, SPIN_FACTOR

#: what L^(1) is: 'L1' the first cycle's response (no approximation (ii)), 'L0' the bare pairs (the paper's kernel).
RESPONSES = ('L1', 'L0')


def _casida(A, B, signed_casida=None):
    """Omega > 0 and X, Y (o v x nS columns, real) of the full problem, X^T X - Y^T Y = 1. A - B must be positive
    definite, unless signed_casida solves the other case: (A, B) -> (Omega, X + Y, X - Y) with the amplitudes imaginary
    where the norm is negative, made real here, so that X^T X - Y^T Y = -1 for these. A problem with an energy that is
    not real is then refused by its error, whichever of A - B and A + B is not positive."""
    w, U = np.linalg.eigh(A - B)
    if w.min() <= 0.0:
        if signed_casida is None:
            raise np.linalg.LinAlgError('the first cycle is unstable (A - B not positive definite)')
        om, XpY, XmY = signed_casida(A, B)
        XpY, XmY = (np.real(M) + np.imag(M) for M in (XpY, XmY))        # a column is real or imaginary as a whole
        return om, (XpY + XmY) / 2, (XpY - XmY) / 2
    S = (U * np.sqrt(w)) @ U.T
    om2, Z = np.linalg.eigh(S @ (A + B) @ S)
    if om2.min() <= 0.0:
        if signed_casida is not None:
            signed_casida(A, B)
        raise np.linalg.LinAlgError('the first cycle is unstable (Omega^2 <= 0): L^(1) has no stable bosons')
    om = np.sqrt(om2)
    XpY = (S @ Z) / np.sqrt(om)
    XmY = np.linalg.solve(S, Z) * np.sqrt(om)
    return om, (XpY + XmY) / 2, (XpY - XmY) / 2


class _Bosons:
    """The response of a spatial kernel k4 (k4[p,q,r,s], (K rho)_pq = sum_rs k4[p,q,r,s] rho_rs) at eps, or the bare
    pairs for k4 None: Om (nS,), X, Y (nS, o, v), rho+ and rho- (nS, n, n), and sign (nS,), the sign of each norm
    X^T X - Y^T Y, None where all are positive."""

    def __init__(self, eps, nocc, k4, tda=False, signed_casida=None):
        n = eps.size
        o, v = slice(0, nocc), slice(nocc, n)
        no, nv = nocc, n - nocc
        D = (eps[v][None, :] - eps[o][:, None]).ravel()
        if k4 is None:
            om, X, Y = D.copy(), np.eye(no * nv), np.zeros((no * nv, no * nv))
        else:
            A = np.diag(D) + k4[v, o, v, o].transpose(1, 0, 3, 2).reshape(no * nv, no * nv)
            if tda:
                om, X = np.linalg.eigh(A)
                if om.min() <= 0.0:
                    raise np.linalg.LinAlgError('the first cycle is unstable (TDA Omega <= 0)')
                Y = np.zeros_like(X)
            else:
                B = k4[v, o, o, v].transpose(1, 0, 2, 3).reshape(no * nv, no * nv)
                om, X, Y = _casida(A, B, signed_casida)
        nS = om.size
        norm = np.sum(X * X - Y * Y, axis=0)
        self.sign = np.where(norm > 0.0, 1.0, -1.0) if np.any(norm < 0.0) else None
        self.Om = om
        self.X = X.T.reshape(nS, no, nv)
        self.Y = Y.T.reshape(nS, no, nv)
        self.rp = np.zeros((nS, n, n))
        self.rm = np.zeros((nS, n, n))
        self.rp[:, v, o] = self.X.transpose(0, 2, 1)
        self.rp[:, o, v] = self.Y
        self.rm[:, v, o] = self.Y.transpose(0, 2, 1)
        self.rm[:, o, v] = self.X

    def act(self, k4):
        """(K rho+_m)_pq for every boson, (nS, n, n)."""
        return np.einsum('pqrs,mrs->mpq', k4, self.rp, optimize=True)

    def signed(self, K):
        """The couplings K (nS, n, n) of the bosons times the signs of their norms."""
        return K if self.sign is None else K * self.sign[:, None, None]


class FirstCycleKernel:
    """The second-cycle kernel with L^(1) kept (module docstring): A(w), B(w), the raw blocks, and on a general seed
    apply(w, x, y) and form(w, x, y).

    eps: levels (nmo,), occupied first; coeff_df: (naux, nmo, nmo) factors, sum_P B_P,pq B_P,rs = (pq|rs); spin:
    'singlet' or 'triplet'; rule: one of SLOT_RULES; W_aux: the static W0 in the whitened auxiliary basis
    (second_order_kernel.static_screening_aux) for the screened rules, None for 'v'; response: 'L1' (default) or 'L0'
    (the paper's kernel, for checks); tda: L^(1) in the Tamm-Dancoff approximation (Y = 0). W_L_aux: the static W0 of
    L^(1)'s own kernel K_L = v - W0, where it is screened otherwise than the vertex kernel's (`second_order_bse` with
    a sequence whose qp_tda differs from tda); W_aux when None, screened rules only. signed_casida: the solver of a
    first cycle whose A - B is not positive definite, which may have excitations of negative norm (module docstring),
    (A, B) -> (Omega, X + Y, X - Y) as HedinCycles.closed_forms.casida.signed_casida; None refuses it (LinAlgError).
    """

    def __init__(self, eps, coeff_df, nocc, spin='singlet', rule='v', W_aux=None, response='L1', tda=False,
                 W_L_aux=None, signed_casida=None):
        if spin not in SPIN_FACTOR:
            raise ValueError(f'spin {spin!r} is not one of {tuple(SPIN_FACTOR)}')
        if rule not in SLOT_RULES:
            raise ValueError(f'rule {rule!r} is not one of {SLOT_RULES}')
        if (rule == 'v') != (W_aux is None):
            raise ValueError("rule 'v' takes no W_aux and the screened rules need one")
        if rule == 'v' and W_L_aux is not None:
            raise ValueError("rule 'v' takes no W_L_aux: its K_L = v - v_x")
        if response not in RESPONSES:
            raise ValueError(f'response {response!r} is not one of {RESPONSES}')
        self.eps = np.asarray(eps, dtype=float)
        B = np.asarray(coeff_df, dtype=float)
        self.n = self.eps.size
        self.nocc, self.nvirt = nocc, self.n - nocc
        self.npair = self.nocc * self.nvirt
        self.s = SPIN_FACTOR[spin]
        self.rule = rule
        self._df = B
        self.eri = np.einsum('Ppq,Prs->pqrs', B, B, optimize=True)
        W0 = None if W_aux is None else np.einsum('Ppq,PQ,Qrs->pqrs', B, W_aux, B, optimize=True)
        if rule == 'v':
            WL = self.eri
        elif W_L_aux is None:
            WL = W0
        else:
            WL = np.einsum('Ppq,PQ,Qrs->pqrs', B, W_L_aux, B, optimize=True)

        def kernel(s, W):
            return 2.0 * s * self.eri - W.transpose(0, 2, 1, 3)

        bare = response == 'L0'
        # each kernel built once: K_L^1, and K_L^s (the same for singlets, s = 1, and the triplet kernel, s = 0)
        KL1 = None if bare else kernel(1.0, WL)
        KLs = KL1 if bare or self.s == 1.0 else kernel(self.s, WL)
        self.bS = _Bosons(self.eps, nocc, KL1, tda, signed_casida)
        self.bC = self.bS if self.s == 1.0 else _Bosons(self.eps, nocc, KLs, tda, signed_casida)
        self.t = self.bS.signed(np.einsum('pqrs,mrs->mpq', self.eri, self.bS.rp, optimize=True))
        if bare:
            self.LS = np.zeros_like(self.t)
            self.LC = np.zeros((self.bC.Om.size, self.n, self.n))
        else:
            self.LS = self.bS.act(KL1)
            self.LC = self.bC.act(KLs)
        KL1 = None
        slots = {'v': (self.eri,), 'average': (W0,), '2sosex': (W0, self.eri)}[rule]
        self._vertex = []
        for W in slots:
            if W is WL and not bare:                                   # K_V = K_L: L^(1)'s own couplings
                self._vertex.append((self.LS, self.bC.signed(self.LC), KLs))
                continue
            kC = kernel(self.s, W)
            self._vertex.append((self.bS.act(kC if self.s == 1.0 else kernel(1.0, W)),
                                 self.bC.signed(self.bC.act(kC)), kC))

    # ------------------------------------------------------------------ the raw blocks
    def _jproj(self, M, r, s, b):
        """(<n|J_n [M, e_rs]>, <n~|J_n [M, e_rs]>) for the stack M (..., n, n) and the bosons b: (..., nC) each."""
        no = self.nocc
        o, v = slice(0, no), slice(no, self.n)
        X, Y = b.X, b.Y

        def part(P, Q):
            out = 0.0
            if s < no:
                out = out + np.einsum('nc,...c->...n', P[:, s, :], M[..., v, r], optimize=True)
            if r >= no:
                out = out - np.einsum('nk,...k->...n', P[:, :, r - no], M[..., s, o], optimize=True)
            if s >= no:
                out = out - np.einsum('nk,...k->...n', Q[:, :, s - no], M[..., o, r], optimize=True)
            if r < no:
                out = out + np.einsum('nc,...c->...n', Q[:, r, :], M[..., s, v], optimize=True)
            return out
        return part(X, Y), part(Y, X)

    def _d_terms(self, rho, r, s, k4=None, lam=None):
        """For D_m = rho_2d[e_rs, rho_m] (rho (nS, n, n)): with k4, (K D_m)_pq (nS, n, n); with lam (nC, n, n),
        (<n|K D_m>, <n~|K D_m>) = sum_rs D_rs (lam^n_rs, lam^n_sr), (nS, nC) each."""
        no = self.nocc
        o, v = slice(0, no), slice(no, self.n)
        if r >= no:   # D_kl = -rho[k, r] delta_ls, D_cd = delta_cr rho[s, d]
            if k4 is not None:
                return (-np.einsum('pqk,mk->mpq', k4[:, :, o, s], rho[:, o, r], optimize=True)
                        + np.einsum('pqd,md->mpq', k4[:, :, r, v], rho[:, s, v], optimize=True))
            a = -np.einsum('mk,nk->mn', rho[:, o, r], lam[:, o, s]) + np.einsum('md,nd->mn', rho[:, s, v], lam[:, r, v])
            b = -np.einsum('mk,nk->mn', rho[:, o, r], lam[:, s, o]) + np.einsum('md,nd->mn', rho[:, s, v], lam[:, v, r])
            return a, b
        # r occupied, s empty: D_kl = -delta_kr rho[s, l], D_cd = rho[c, r] delta_ds
        if k4 is not None:
            return (-np.einsum('pql,ml->mpq', k4[:, :, r, o], rho[:, s, o], optimize=True)
                    + np.einsum('pqc,mc->mpq', k4[:, :, v, s], rho[:, v, r], optimize=True))
        a = -np.einsum('ml,nl->mn', rho[:, s, o], lam[:, r, o]) + np.einsum('mc,nc->mn', rho[:, v, r], lam[:, v, s])
        b = -np.einsum('ml,nl->mn', rho[:, s, o], lam[:, o, r]) + np.einsum('mc,nc->mn', rho[:, v, r], lam[:, s, v])
        return a, b

    def _seed(self, r, s, w, KS, KC, kC):
        """The blocks of the seed e_rs at w: pqC (n, n, nC), the line column (r', sign, coupling (n, nS)),
        qp (n, nS, n), qqh and qqp (nS, nC)."""
        n, no = self.n, self.nocc
        o, v = slice(0, no), slice(no, n)
        bS, bC = self.bS, self.bC
        nC = bC.Om.size
        # three-boson couplings <n|g+-_m>, g+_m = J_n[Lambda_m, e_rs] + K_L D+_m, g-_m with Lambda_m^T and rho-_m
        jp, jpt = self._jproj(self.LS, r, s, bC)
        jm, jmt = self._jproj(self.LS.transpose(0, 2, 1), r, s, bC)
        dp, dpt = self._d_terms(bS.rp, r, s, lam=self.LC)
        dm, dmt = self._d_terms(bS.rm, r, s, lam=self.LC)
        Pp, Ppt, Pm, Pmt = jp + dp, jpt + dpt, jm + dm, jmt + dmt      # [m in S, n in C]
        # orbital -> satellite with C bosons: the Coulomb end's triangle and the two-boson terms
        P0, P0t = self._jproj(self.eri, r, s, bC)                       # [u, r', n]
        pqC = np.empty((n, n, nC))
        pqC[:, o, :] = P0[:, o, :]
        pqC[:, v, :] = P0t[:, v, :]
        fp = 1.0 / (w - bC.Om[:, None] - bS.Om[None, :])                # [n, m]
        fm = 1.0 / (w + bC.Om[:, None] + bS.Om[None, :])
        pqC = pqC.astype(np.result_type(pqC, fp))
        pqC[:, o, :] += np.einsum('mul,mn,nm->uln', self.t[:, :, o], Pm, fp, optimize=True)
        pqC[:, v, :] -= np.einsum('mud,mn,nm->udn', self.t[:, :, v], Ppt, fm, optimize=True)
        # satellite -> orbital with S bosons: the line change, the vertex end's triangle and two-boson terms
        Dp = self._d_terms(bS.rp, r, s, k4=kC)                          # [m, p, q]
        Dm = self._d_terms(bS.rm, r, s, k4=kC)
        qp = np.empty((n, bS.Om.size, n), dtype=pqC.dtype)
        qp[o] = Dp[:, o, :].transpose(1, 0, 2)
        qp[v] = Dm[:, v, :].transpose(1, 0, 2)
        if r < no:
            qp[r] += KS[:, s, :]
        else:
            qp[r] -= KS[:, :, s]
        qp[o] -= np.einsum('nqk,mn,nm->kmq', KC[:, :, o], Ppt, fm, optimize=True)
        qp[v] += np.einsum('ndq,mn,nm->dmq', KC[:, v, :], Pm, fp, optimize=True)
        line = (s, 1.0 if r >= no else -1.0, self.t[:, :, r].T)          # pqS[u, s, m] = sign t^m_ur
        return pqC, line, qp, -Pp, Pmt

    def _close(self, blocks, w, KS, KC):
        """Kt for the measured pairs (a, i) and (i, a) of one seed: (v, o) and (o, v) arrays. The line is one
        satellite column (s, sign, coupling) for a seed e_rs, or the array pqS (n, n, nS) of a general seed."""
        pqC, line, qp, qqh, qqp = blocks
        e, no, n = self.eps, self.nocc, self.n
        o, v = slice(0, no), slice(no, n)
        eo, ev = e[o], e[v]
        OS, OC = self.bS.Om, self.bC.Om
        ah = ev[:, None, None] - eo[None, :, None]           # [a, l, .] e_a - e_l
        dp = ev[None, :, None] - eo[:, None, None]           # [i, d, .] e_d - e_i
        out = []
        for x_is_a in (True, False):
            if x_is_a:     # (x, y) = (a, i)
                o_h = 1.0 / (ah + OS)                    # [a, l, m]
                o_p = -1.0 / (dp + OS - w)               # [i, d, m]
                i_h = 1.0 / (ah + OC - w)                # [a, l, n]
                i_p = -1.0 / (dp + OC)                   # [i, d, n]
                iS_h, iS_p = 1.0 / (ah + OS - w), -1.0 / (dp + OS)
            else:          # (x, y) = (i, a)
                o_h = 1.0 / (ah + OS + w)
                o_p = -1.0 / (dp + OS)
                i_h = 1.0 / (ah + OC)
                i_p = -1.0 / (dp + OC + w)
                iS_h, iS_p = 1.0 / (ah + OS), -1.0 / (dp + OS + w)
            X, Y = (v, o) if x_is_a else (o, v)
            # couplings: Cb[x, r', m] = t^m_xr', C[r', n, y] = KC^n_r'y (hole r'), KC^n_yr' (empty r')
            tX = self.t[:, X, :]                                   # [m, x, r']
            Ch = KC[:, o, Y]                                       # [n, l, y]
            Cp = KC[:, Y, v]                                       # [n, y, d]
            if x_is_a:
                E = (np.einsum('aln,aln,nli->ai', pqC[X, o, :], i_h, Ch, optimize=True)
                     + np.einsum('adn,idn,nid->ai', pqC[X, v, :], i_p, Cp, optimize=True)
                     + np.einsum('mal,alm,lmi->ai', tX[:, :, o], o_h, qp[o][:, :, Y], optimize=True)
                     + np.einsum('mad,idm,dmi->ai', tX[:, :, v], o_p, qp[v][:, :, Y], optimize=True)
                     + np.einsum('mal,alm,mn,aln,nli->ai', tX[:, :, o], o_h, qqh, i_h, Ch, optimize=True)
                     + np.einsum('mad,idm,mn,idn,nid->ai', tX[:, :, v], o_p, qqp, i_p, Cp, optimize=True))
            else:
                E = (np.einsum('iln,aln,nla->ia', pqC[X, o, :], i_h, Ch, optimize=True)
                     + np.einsum('idn,idn,nad->ia', pqC[X, v, :], i_p, Cp, optimize=True)
                     + np.einsum('mil,alm,lma->ia', tX[:, :, o], o_h, qp[o][:, :, Y], optimize=True)
                     + np.einsum('mid,idm,dma->ia', tX[:, :, v], o_p, qp[v][:, :, Y], optimize=True)
                     + np.einsum('mil,alm,mn,aln,nla->ia', tX[:, :, o], o_h, qqh, i_h, Ch, optimize=True)
                     + np.einsum('mid,idm,mn,idn,nad->ia', tX[:, :, v], o_p, qqp, i_p, Cp, optimize=True))
            out.append(E + self._close_line(line, x_is_a, X, Y, iS_h, iS_p, KS))
        return out

    def _close_line(self, line, x_is_a, X, Y, iS_h, iS_p, KS):
        """The line's part of _close: its satellite (s, m) closed with K^S_m at s (a hole s with iS_h, an empty s
        with iS_p)."""
        no = self.nocc
        o, v = slice(0, no), slice(no, self.n)
        if isinstance(line, tuple):
            s, sign, tline = line
            if x_is_a:
                if s < no:     # line satellite (s, m) is a hole: closed with K^S_m,s y
                    return np.einsum('am,am,mi->ai', sign * tline[X], iS_h[:, s, :], KS[:, s, Y], optimize=True)
                return np.einsum('am,im,mi->ai', sign * tline[X], iS_p[:, s - no, :], KS[:, Y, s], optimize=True)
            if s < no:
                return np.einsum('im,am,ma->ia', sign * tline[X], iS_h[:, s, :], KS[:, s, Y], optimize=True)
            return np.einsum('im,im,ma->ia', sign * tline[X], iS_p[:, s - no, :], KS[:, Y, s], optimize=True)
        pqS = line[X]                  # [x, s, m]: every orbital s carries a satellite column
        if x_is_a:
            return (np.einsum('ajm,ajm,mji->ai', pqS[:, o, :], iS_h, KS[:, o, Y], optimize=True)
                    + np.einsum('abm,ibm,mib->ai', pqS[:, v, :], iS_p, KS[:, Y, v], optimize=True))
        return (np.einsum('ijm,ajm,mja->ia', pqS[:, o, :], iS_h, KS[:, o, Y], optimize=True)
                + np.einsum('ibm,ibm,mab->ia', pqS[:, v, :], iS_p, KS[:, Y, v], optimize=True))

    #: how many raw evaluations raw_blocks keeps (dBSE(2) asks for each one twice)
    CACHE = 8

    def raw_blocks(self, w, which=0):
        """(A+, A-, B1, B2) at w for the vertex slot `which` of the rule (module docstring), each (npair, npair)."""
        cache = self.__dict__.setdefault('_cache', {})
        key = (complex(w), which)
        if key not in cache:
            if len(cache) >= self.CACHE:
                cache.pop(next(iter(cache)))
            cache[key] = self._raw_blocks(w, which)
        return cache[key]

    def _raw_blocks(self, w, which):
        KS, KC, kC = self._vertex[which]
        no, nv, n = self.nocc, self.nvirt, self.n
        dtype = np.result_type(float, w)
        out = np.zeros((4, no, nv, no, nv), dtype=dtype)
        for j in range(no):
            for b in range(no, n):
                E_ai, E_ia = self._close(self._seed(b, j, w, KS, KC, kC), w, KS, KC)   # seed (b, j)
                out[0, :, :, j, b - no] = E_ai.T
                out[3, :, :, j, b - no] = E_ia
                E_ai, E_ia = self._close(self._seed(j, b, w, KS, KC, kC), w, KS, KC)   # seed (j, b)
                out[2, :, :, j, b - no] = E_ai.T
                out[1, :, :, j, b - no] = E_ia
        return out.reshape(4, self.npair, self.npair)

    # ------------------------------------------------------------------ the rule's kernel
    def blocks(self, w):
        """The rule's mirror-averaged A(w) and B(w) (module docstring)."""
        def avg(which):
            p, m = self.raw_blocks(w, which), self.raw_blocks(-w, which)
            return (p[0] + m[1]) / 2, (p[2] + m[3]) / 2
        A, B = avg(0)
        if self.rule == '2sosex':
            Av, Bv = avg(1)
            A, B = 2.0 * A - Av, 2.0 * B - Bv
        return A, B

    def A(self, omega=0.0):
        return self.blocks(omega)[0]

    def B(self, omega=0.0):
        return self.blocks(omega)[1]

    # ------------------------------------------------------------------ the general seed
    #: doubles in one slab of the vertex-end kernel's rows that _kd_general contracts at a time
    SLAB = 2 ** 25

    def apply(self, w, x, y, which=0):
        """The raw kernel of the vertex slot `which` at w on the general seed Z = sum_jb (x_jb e_bj + y_jb e_jb)
        (x, y: (o, v), or flat in the blocks' pair order): E_ai (v, o) and E_ia (o, v), E_ai[a, i] = (A+ x + B1 y)_ia
        and E_ia[i, a] = (B2 x + A- y)_ia with the four blocks of raw_blocks(w, which), which are not built."""
        x, y = self._seed_arrays(x, y)
        KS, KC, _ = self._vertex[which]
        return self._close(self._general_blocks(x, y, self._general_common(x, y, w), which), w, KS, KC)

    def form(self, w, x, y):
        """The rule's x^T A(w) x + y^T A(-w) y + x^T B(w) y + y^T B(-w) x, A and B as blocks(w), from the general seed:
        per vertex slot [F(w; x, y) + F(-w; y, x)] / 2 with F(w; x, y) = x . E_ai + y . E_ia (apply). The
        slot-independent part of each seed is shared by the slots."""
        x, y = self._seed_arrays(x, y)
        slots = np.zeros(len(self._vertex), dtype=np.result_type(float, w))
        for ww, xs, ys in ((w, x, y), (-w, y, x)):
            common = self._general_common(xs, ys, ww)
            for which, (KS, KC, _) in enumerate(self._vertex):
                E_ai, E_ia = self._close(self._general_blocks(xs, ys, common, which), ww, KS, KC)
                slots[which] += 0.5 * (np.sum(xs.T * E_ai) + np.sum(ys * E_ia))
        return 2.0 * slots[0] - slots[1] if self.rule == '2sosex' else slots[0]

    def _seed_arrays(self, x, y):
        shape = (self.nocc, self.nvirt)
        return np.asarray(x, dtype=float).reshape(shape), np.asarray(y, dtype=float).reshape(shape)

    def _jproj_general(self, M, x, y, b):
        """_jproj on the general seed (Z_vo = x^T, Z_ov = y): <n|J_n [M, Z]> and <n~|J_n [M, Z]>, (..., nC) each. By
        linearity in the seed, G_vo = M_vv Z_vo - Z_vo M_oo pairs with X^n (Y^n for n~) and G_ov = M_oo Z_ov - Z_ov M_vv
        with -Y^n (-X^n)."""
        no = self.nocc
        o, v = slice(0, no), slice(no, self.n)
        Gvo = (np.einsum('...cd,kd->...ck', M[..., v, v], x, optimize=True)
               - np.einsum('lc,...lk->...ck', x, M[..., o, o], optimize=True))
        Gov = (np.einsum('...kl,lc->...kc', M[..., o, o], y, optimize=True)
               - np.einsum('kd,...dc->...kc', y, M[..., v, v], optimize=True))

        def part(P, Q):
            return (np.einsum('...ck,nkc->...n', Gvo, P, optimize=True)
                    - np.einsum('...kc,nkc->...n', Gov, Q, optimize=True))
        return part(b.X, b.Y), part(b.Y, b.X)

    def _pair_rows(self, rho):
        """[rho_m[k, b] | rho_m[b, k]] over the pairs (k, b) for the stack rho (nS, n, n): (nS, 2 o v)."""
        no, nS = self.nocc, rho.shape[0]
        o, v = slice(0, no), slice(no, self.n)
        return np.concatenate([rho[:, o, v].reshape(nS, -1), rho[:, v, o].transpose(0, 2, 1).reshape(nS, -1)], axis=1)

    def _h_pair(self, S, x, y):
        """_d_terms on the general seed, the seed's side: for the stack S (..., n, n), [HX | HY] (..., 2 o v) with
        HX = -S_oo x + x S_vv and HY = -S_oo^T y + y S_vv^T, so that sum_rs S_rs D_m[r, s] = _pair_rows(rho)_m . [HX | HY]
        for D_m = rho_2d[Z, rho_m] (its oo block -(rho_ov x^T + y rho_vo), its vv block x^T rho_ov + rho_vo y)."""
        no = self.nocc
        o, v = slice(0, no), slice(no, self.n)
        HX = (np.einsum('kc,...cb->...kb', x, S[..., v, v], optimize=True)
              - np.einsum('...kl,lb->...kb', S[..., o, o], x, optimize=True))
        HY = (np.einsum('kd,...bd->...kb', y, S[..., v, v], optimize=True)
              - np.einsum('...lk,lb->...kb', S[..., o, o], y, optimize=True))
        shape = S.shape[:-2] + (-1,)
        return np.concatenate([HX.reshape(shape), HY.reshape(shape)], axis=-1)

    def _kd_general(self, k4, rho, x, y, rows):
        """(K D_m)_pq on the general seed for every boson m of rho, p in the slice rows and every q: (nS, p, n), the
        rows of k4 taken in slabs of SLAB doubles."""
        R = self._pair_rows(rho)
        out = np.empty((R.shape[0], rows.stop - rows.start, self.n))
        step = max(1, int(self.SLAB // self.n ** 3))
        for p0 in range(rows.start, rows.stop, step):
            p1 = min(p0 + step, rows.stop)
            out[:, p0 - rows.start:p1 - rows.start, :] = np.einsum('mK,pqK->mpq', R, self._h_pair(k4[p0:p1], x, y),
                                                                     optimize=True)
        return out

    def _general_common(self, x, y, w):
        """The slot-independent blocks of the general seed at w, as _seed's: the three-boson couplings, pqC (n, n, nC),
        the line pqS (n, n, nS) and the two-boson factors."""
        n, no = self.n, self.nocc
        o, v = slice(0, no), slice(no, n)
        bS, bC = self.bS, self.bC
        jp, jpt = self._jproj_general(self.LS, x, y, bC)
        jm, jmt = self._jproj_general(self.LS.transpose(0, 2, 1), x, y, bC)
        Ha = self._h_pair(self.LC, x, y)                          # <n|K_L D_m> = rows_m . Ha_n
        Hb = self._h_pair(self.LC.transpose(0, 2, 1), x, y)       # <n~|K_L D_m> = rows_m . Hb_n
        Rp, Rm = self._pair_rows(bS.rp), self._pair_rows(bS.rm)
        Pp, Ppt, Pm, Pmt = jp + Rp @ Ha.T, jpt + Rp @ Hb.T, jm + Rm @ Ha.T, jmt + Rm @ Hb.T
        # orbital -> satellite with C bosons: the Coulomb end's triangle through the factors, (pq|rs) = sum_P B_Ppq B_Prs,
        # and the two-boson terms
        hX, hY = self._jproj_general(self._df, x, y, bC)        # [P, n]
        fp = 1.0 / (w - bC.Om[:, None] - bS.Om[None, :])          # [n, m]
        fm = 1.0 / (w + bC.Om[:, None] + bS.Om[None, :])
        pqC = np.empty((n, n, bC.Om.size), dtype=np.result_type(float, fp))
        pqC[:, o, :] = np.einsum('Pul,Pn->uln', self._df[:, :, o], hX, optimize=True)
        pqC[:, v, :] = np.einsum('Pud,Pn->udn', self._df[:, :, v], hY, optimize=True)
        pqC[:, o, :] += np.einsum('mul,mn,nm->uln', self.t[:, :, o], Pm, fp, optimize=True)
        pqC[:, v, :] -= np.einsum('mud,mn,nm->udn', self.t[:, :, v], Ppt, fm, optimize=True)
        # the line, pqS[u, s, m] = sum_r Z_rs sign(r) t^m_ur: + for an empty r (seeds e_bj), - for a hole r (e_jb)
        pqS = np.empty((n, n, bS.Om.size))
        pqS[:, o, :] = np.einsum('jb,mub->ujm', x, self.t[:, :, v], optimize=True)
        pqS[:, v, :] = -np.einsum('jb,muj->ubm', y, self.t[:, :, o], optimize=True)
        return Pp, Ppt, Pm, Pmt, pqC, pqS, fp, fm

    def _general_blocks(self, x, y, common, which):
        """The general seed's blocks for the vertex slot `which`, in _seed's layout with the line pqS."""
        n, no = self.n, self.nocc
        o, v = slice(0, no), slice(no, n)
        KS, KC, kC = self._vertex[which]
        Pp, Ppt, Pm, Pmt, pqC, pqS, fp, fm = common
        qp = np.empty((n, self.bS.Om.size, n), dtype=pqC.dtype)
        qp[o] = self._kd_general(kC, self.bS.rp, x, y, o).transpose(1, 0, 2)
        qp[v] = self._kd_general(kC, self.bS.rm, x, y, v).transpose(1, 0, 2)
        qp[o] += np.einsum('jb,mbq->jmq', y, KS[:, v, :], optimize=True)    # the line change at a hole r
        qp[v] -= np.einsum('jb,mqj->bmq', x, KS[:, :, o], optimize=True)    # and at an empty r
        qp[o] -= np.einsum('nqk,mn,nm->kmq', KC[:, :, o], Ppt, fm, optimize=True)
        qp[v] += np.einsum('ndq,mn,nm->dmq', KC[:, v, :], Pm, fp, optimize=True)
        return pqC, pqS, qp, -Pp, Pmt
