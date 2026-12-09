"""Cycle 1 of the Hedin cycles in closed form (milestone 1, E1): P^(1), W^(1), Sigma^(1) and G^(1), from (HF) and (H),
at T = 0 or at the backend's beta.

Cycle 1 is the same in every scheme: GW with the start's vertex and screening on the start line (DESIGN.md section 1).
In the backend's conventions (`matsubara.backend`, w_order '4,1', which at cycle 1 equals '1,4' because P^(1) is
symmetric, as the backend's docstring says), with chi_x the start's response with its exchange
kernel alone (`casida.PairResponse`, none from (H)) and chi the response with Hartree and exchange (TDHF from (HF),
the RPA from (H)), for a complex boson frequency w:

    Gamma^Q(w) = B^Q + K_x chi_x(w) B^Q                      the vertex (Gamma = B from (H))
    P_PQ(w)    = s sum_ab B^P_ba [chi_x(w) B^Q]_ab           the polarizability in the factors
    M(w)       = (1 - P(w))^-1,   M - 1 = s B'^T chi(w) B    the screening, W = sum_PQ B^P M_PQ B^Q
    T_prq(w)   = sum_Q C^Q_pr Gamma^Q_rq + sum_Q B^Q_pr [K_x chi_x(w) B^Q]_rq,   C^Q = sum_P (M - 1)_QP B^P,

with B' the factors transposed in their orbital indices at the closing end of a loop, as the backend has them. The
factors are symmetric only to rounding (by 6e-12 on LiH/6-31G), and with the indices placed as the backend places
them the closed forms agree with it to rounding (with B' = B they differ there by 4e-12 in P, check of 2026-12-07).
The self-energy of the cycle against the start's is

    Delta Sigma^(1)_pq(i nu) = Sigma_x,pq [from (H) only] - (1/beta) sum_m sum_r T_prq(i Omega_m) G^(0)_r(i nu + i Omega_m).

T has poles only at chi's poles lambda_k (those of chi_x cancel, kickoff check of 2026-12-04), and vanishes at
infinity, so T(w) = sum_k rho_k / (w - lambda_k) with rho_k[p, r, q] = sum_Q [Res_k (M - 1)]_QP B^P_pr Gamma^Q_rq(lambda_k).
The Matsubara sum of each pole with a start level is closed:

    -(1/beta) sum_m rho / (i Omega_m - lambda) 1 / (i nu + i Omega_m - x_r) = rho [n_B(lambda) + f_r] / (z - e_r + lambda),

z = i nu + mu, n_B the Bose function. So Delta Sigma^(1) is a PoleSum with a pole at e_r - lambda_k for every level r and
pole k, residue rho_k[:, r, :] [n_B(lambda_k) + f_r]. At T = 0 the weight is f_r for lambda_k > 0 and f_r - 1 for
lambda_k < 0: poles at e_i - Omega_S for occupied i and at e_a + Omega_S for empty a. A pole of chi off the real axis
(an unstable start, MgO/6-31G's purely imaginary TDHF pair) has no T = 0 limit of n_B, which oscillates with beta
there, so `sigma` refuses it at T = 0 and keeps it at finite beta. At finite beta the confluent pairs
add a term at Omega_m = 0 alone (casida.py), D0 = T(0) - sum_k rho_k / (0 - lambda_k), whose sum is
-(1/beta) D0[:, r, :] G^(0)_r(i nu): a pole at e_r with residue -D0[:, r, :] / beta. Each pole residue rho_k[:, r, :] has rank one in (p, q) (notes Eq. 261,
below). The confluent residues have a higher rank (2 from (H) and 4 from (HF) on H2/6-31G at beta = 40/Ha), which
upfolding's factorization keeps.

`notes_residues` gives the T = 0 residues a second way, notes Eqs. 261 and 262 with W_0 replaced by v and the GW term
beside them: at the occupied pole e_k - Omega_S the residue s G_S - V_S with G_S[p, k, q] = (pk|t_S)(t_S|kq),
t_S = sum_ia (X + Y)_ia phi_i phi_a, V_S[p, k, q] = [sum_ia (ka|qi) X_ia + (ki|qa) Y_ia] [sum_jb (bj|pk) (X + Y)_jb],
and at the empty pole e_c + Omega_S the same with X and Y swapped in the first bracket of V_S (Eq. 262 as printed).
From (H) only the GW term, with the RPA amplitudes.
"""
import numpy as np

from src.Base.numerics.constants import CLOSED_FORMS_RANK_TOL, CLOSED_FORMS_REAL_TOL
from src.SingleReference.HedinCycles.closed_forms.casida import PairResponse, UnstableStart, casida_t0
from src.SingleReference.HedinCycles.closed_forms.poles import PoleSum, upfold
from src.SingleReference.HedinCycles.closed_forms.start import Start


def bose(lam, beta):
    """n_B(lambda) = 1 / (exp(beta lambda) - 1), and its T = 0 limit (0 for Re lambda > 0, -1 below)."""
    lam = np.asarray(lam)
    if beta is None:
        return np.where(lam.real > 0, 0.0, -1.0)
    with np.errstate(over='ignore'):
        return 1.0 / np.expm1(beta * lam)


class Cycle1:
    """Cycle 1 of a Start at beta (None for T = 0). The backend's two readings of W, w_order '4,1' and '1,4', agree
    at cycle 1 (P^(1) is symmetric), so both are accepted and give the same cycle."""

    def __init__(self, start, beta=None, w_order='4,1'):
        if w_order not in ('4,1', '1,4'):
            raise ValueError(f"w_order must be '4,1' or '1,4', got {w_order!r}")
        self.start, self.beta, self.w_order = start, beta, w_order
        self.dark_poles = None                              # the number of dark poles, set by T_poles
        self.exchange = start.kind == 'HF'
        self.ladder = PairResponse(start, beta, hartree=False, exchange=self.exchange)
        self.response = PairResponse(start, beta, hartree=True, exchange=self.exchange)
        N, naux = start.N, start.naux
        self.Bvec = start.B.reshape(naux, N * N).T          # (N^2, N_aux): column Q is vec(B^Q)
        self.Bt = start.B.transpose(0, 2, 1).reshape(naux, N * N)   # (N_aux, N^2): row P is vec(B^P transposed)
        self._T_poles = None

    @classmethod
    def from_backend(cls, alg):
        """Cycle 1 on a backend's own start, at its beta and in its reading of W."""
        return cls(Start.from_backend(alg), alg.grids.beta, alg.w_order)

    # ---------------------------------------------------------------- at a point (the backend's algebra)
    def vertex_at(self, w):
        """Gamma^Q(w) (N_aux, N, N)."""
        N = self.start.N
        G = self.Bvec.astype(complex)
        if self.exchange:
            G = G + self.ladder.K @ (self.ladder.at(w) @ self.Bvec)
        return G.T.reshape(-1, N, N)

    def P_at(self, w):
        return self.start.spin * self.Bt @ self.ladder.at(w) @ self.Bvec

    def M_at(self, w):
        return np.linalg.inv(np.eye(self.start.naux) - self.P_at(w))

    def T_at(self, w):
        """T_prq(w) (N, N, N)."""
        B = self.start.B
        gam = self.vertex_at(w)
        C = np.einsum('QP,Ppq->Qpq', self.M_at(w) - np.eye(self.start.naux), B)
        return np.einsum('Qpr,Qrq->prq', C, gam) + np.einsum('Qpr,Qrq->prq', B, gam - B)

    # ---------------------------------------------------------------- pole forms
    def P_poles(self):
        """(lambda, residues (K, N_aux, N_aux)) of P, without its confluent term."""
        lam, R, LW = self.ladder.poles()
        s = self.start.spin
        return lam, s * np.einsum('Pk,kQ->kPQ', self.Bt @ R, LW @ self.Bvec)

    def M_poles(self):
        """(lambda, residues (K, N_aux, N_aux)) of M - 1, without its confluent term."""
        lam, R, LW = self.response.poles()
        s = self.start.spin
        return lam, s * np.einsum('Pk,kQ->kPQ', self.Bt @ R, LW @ self.Bvec)

    def T_poles(self):
        """(lambda, rho (K, N, N, N)) of T, rho_k[p, r, q], over the poles of chi that M - 1 holds. A pole of chi
        with no residue in M - 1 is no pole of T. Such a dark pole is an excitation whose transition density has no
        overlap with the factors: in spin orbitals the triplets, which are poles of the exchange ladder, where the
        vertex is singular, and in spatial orbitals too the combinations of degenerate excitations whose densities
        cancel, such as an atom's 2p_x -> 3p_y minus 2p_y -> 3p_x (6 on Ne/6-31G). Dark poles (residue in M - 1 below
        CLOSED_FORMS_RANK_TOL of the largest) are left out, and their number is kept in self.dark_poles."""
        if self._T_poles is None:
            lam, resM = self.M_poles()
            size = np.abs(resM).reshape(len(lam), -1).max(axis=1, initial=0.0)
            keep = size > CLOSED_FORMS_RANK_TOL * size.max(initial=0.0)
            self.dark_poles = int(np.sum(~keep))
            lam, resM = lam[keep], resM[keep]
            B = self.start.B
            rho = np.empty((len(lam),) + (self.start.N,) * 3, dtype=complex)
            for k, l in enumerate(lam):
                C = np.einsum('QP,Ppq->Qpq', resM[k], B)
                rho[k] = np.einsum('Qpr,Qrq->prq', C, self.vertex_at(l))
            self._T_poles = lam, rho
        return self._T_poles

    @staticmethod
    def at_poles(lam, residues, w):
        """sum_k residues_k / (w - lambda_k)."""
        return np.tensordot(1.0 / (w - lam), residues, axes=([0], [0]))

    def confluent_T(self):
        """D0 = T(0) - (T's pole form at 0): the confluent term of T at Omega = 0, zero at T = 0."""
        N = self.start.N
        if self.beta is None:
            return np.zeros((N, N, N))
        lam, rho = self.T_poles()
        return self.T_at(0.0) - self.at_poles(lam, rho, 0.0)

    # ---------------------------------------------------------------- the self-energy
    def static(self):
        """The static part of Delta Sigma^(1): Sigma_x of the start line's density from (H), zero from (HF)."""
        st = self.start
        if st.kind == 'HF':
            return np.zeros((st.N, st.N))
        f = st.occupations(self.beta)
        return -np.einsum('Ppr,r,Prq->pq', st.B_hf, f, st.B_hf)

    def sigma(self):
        """Delta Sigma^(1) = Sigma^(1) - Sigma^(0) as a PoleSum (module docstring). Raises UnstableStart at T = 0
        when a pole of T is off the real axis by more than CLOSED_FORMS_REAL_TOL (no T = 0 limit there)."""
        st = self.start
        lam, rho = self.T_poles()
        off = lam[np.abs(lam.imag) > CLOSED_FORMS_REAL_TOL]
        if self.beta is None and len(off):
            raise UnstableStart(f'the {st.kind} start has {len(off)} response poles off the real axis (largest '
                                f'|Im| {np.abs(off.imag).max():.3e} Ha), and Delta Sigma^(1) has no T = 0 limit there')
        f = st.occupations(self.beta)
        weight = bose(lam, self.beta)[:, None] + f[None, :]                        # (K, r)
        poles = st.e[None, :] - lam[:, None]                                        # (K, r)
        residues = rho.transpose(0, 2, 1, 3) * weight[:, :, None, None]            # (K, r, p, q)
        keep = (weight != 0).ravel()
        poles = poles.ravel()[keep]
        residues = residues.reshape((-1, st.N, st.N))[keep]
        out = PoleSum(self.static(), poles, residues)
        if self.beta is not None:
            D0 = self.confluent_T()
            out = out + PoleSum(np.zeros((st.N, st.N)), st.e, -D0.transpose(1, 0, 2) / self.beta)
        return out

    def notes_residues(self, amplitudes=None):
        """The T = 0 residues by notes Eqs. 261 and 262 (module docstring): (Omega, Rp (S, N, n_o, N),
        Rm (S, N, n_v, N)), Rp_S[p, k, q] at e_k - Omega_S and Rm_S[p, c, q] at e_c + Omega_S. amplitudes =
        (Omega, X, Y) replaces the start's Casida solution (the SOX limit of Eqs. 264 to 271 takes X = delta,
        Y = 0 and Omega_S = e_b - e_j)."""
        st = self.start
        om, X, Y = casida_t0(st) if amplitudes is None else amplitudes
        o, v = np.arange(st.nocc), np.arange(st.nocc, st.N)
        B, s = st.B, st.spin
        t = np.einsum('Qia,Sia->SQ', B[:, o][:, :, v], X + Y)                       # (t_S | Q)
        tp = np.einsum('SQ,Qpk->Spk', t, B)                                         # (pk|t_S)
        Rp = s * np.einsum('Spk,Skq->Spkq', tp[:, :, o], tp[:, o, :])
        Rm = s * np.einsum('Spc,Scq->Spcq', tp[:, :, v], tp[:, v, :])
        if self.exchange:
            eri = st.eri()
            right = np.einsum('bjpk,Sjb->Spk', eri[v][:, o], X + Y)                 # sum_jb (bj|pk) (X + Y)_jb
            left_o = (np.einsum('kaqi,Sia->Skq', eri[o][:, v][:, :, :, o], X)
                      + np.einsum('kiqa,Sia->Skq', eri[o][:, o][:, :, :, v], Y))
            left_v = (np.einsum('caqi,Sia->Scq', eri[v][:, v][:, :, :, o], Y)
                      + np.einsum('ciqa,Sia->Scq', eri[v][:, o][:, :, :, v], X))
            Rp = Rp - np.einsum('Skq,Spk->Spkq', left_o, right[:, :, o])
            Rm = Rm - np.einsum('Scq,Spc->Spcq', left_v, right[:, :, v])
        return om, Rp, Rm

    def notes_sigma(self, amplitudes=None):
        """Delta Sigma^(1) at T = 0 from notes_residues (amplitudes as there), a PoleSum."""
        st = self.start
        om, Rp, Rm = self.notes_residues(amplitudes)
        o, v = np.arange(st.nocc), np.arange(st.nocc, st.N)
        poles = np.concatenate([(st.e[o][None, :] - om[:, None]).ravel(), (st.e[v][None, :] + om[:, None]).ravel()])
        residues = np.concatenate([Rp.transpose(0, 2, 1, 3).reshape(-1, st.N, st.N),
                                   Rm.transpose(0, 2, 1, 3).reshape(-1, st.N, st.N)])
        return PoleSum(self.static(), poles, residues)

    # ---------------------------------------------------------------- the line
    def line(self, sigma=None):
        """G^(1)(z) = [z - diag(e) - Delta Sigma^(1)(z)]^-1 as a PoleSum, by upfolding."""
        sigma = self.sigma() if sigma is None else sigma
        G, _ = upfold(np.diag(self.start.e), sigma)
        return G

    def line_at(self, z, sigma=None):
        """G^(1) at the points z by the Dyson equation: (len(z), N, N)."""
        sigma = self.sigma() if sigma is None else sigma
        z = np.asarray(z, dtype=complex)
        A = z[:, None, None] * np.eye(self.start.N) - np.diag(self.start.e) - sigma(z)
        return np.linalg.inv(A)
