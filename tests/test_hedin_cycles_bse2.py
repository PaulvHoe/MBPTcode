"""The Hedin cycles against BSE(2)@HF at the level of the kernel (milestone 6, TEST_PLAN section 7, fast).

BSE(2)@HF (src/SingleReference/BSE/second_order_bse.py, van Hoegaerden and Foerster) adds to the TDHF blocks A(1) and
B(1) the second-order kernel of SecondOrderKernel with rule 'v': A(2)(w), twelve terms over the particle-hole,
particle-particle and hole-hole channels, each over a denominator D - w (D a sum of empty levels minus occupied ones),
and B(2), independent of the frequency w. Its counterpart in the cycles is the kernel of the cycle-based schemes at
cycle 2 from (HF), K = delta(Sigma_H + S_1) / delta G, where Sigma_H is the Hartree self-energy, G the line and S_1 the
level functional of cycle 1 from (HF), S_1 = Sigma_x - v G (K_HF L_1) on the I/L route, with Sigma_x the exchange
self-energy, v the bare interaction, K_HF the TDHF kernel, B^Q the Coulomb factors (the bare vertex) and
L_1 = L_0 + L_0 K_HF L_1 the TDHF legs, L_0 = G B G the bare ones. To second order in v, S_1 is Sigma_x + Sigma_c^(2),
Sigma_c^(2) = -v G (K_HF L_0), the second-order self-energy (direct and exchange), whose derivative is BSE(2)'s kernel.
The file builds Sigma_c^(2) from the backend's own pieces (second_order_correlation: cycle 1 from (HF) with the legs
of a kernel of S = 0, which are the bare ones) and checks the identity on a diagonal line, the HF line or another one,
with levels e_p and the chemical potential mu between the occupied levels (i, j) and the empty ones (a, b).

The particle-hole projection. With nu_n = (2n + 1) pi / beta and Omega_m = 2 m pi / beta the fermionic and bosonic
Matsubara frequencies at the inverse temperature beta, e_rs the matrix with a single 1 at (r, s), and X^(rs) =
K.apply(e_rs) the kernel applied to G(nu + Omega_m) e_rs G(nu) at every transfer Omega_m,

    Ktilde_pq,rs(Omega_m) = (1/beta) sum_nu [G(nu + Omega_m) X^(rs)(nu; Omega_m) G(nu)]_pq / (chi0_pq(m) chi0_rs(m)),

with chi0_pq(m) = (1/beta) sum_nu G_p(nu + Omega_m) G_q(nu) the pair weights (Line.model_pair_weights), so that the
pair density's response to a perturbation Z is chi0 Z + chi0 Ktilde chi0 Z to first order in K. For a static kernel
Ktilde = K. At T = 0, partial fractions in the two fermionic sums give

    Ktilde_(ai),(bj)(Omega_m) = A(2)(i Omega_m)_(ia),(jb),       Ktilde_(ia),(jb)(Omega_m) = A(2)(-i Omega_m)_(ia),(jb),
    Ktilde_(ai),(jb)(Omega_m) = Ktilde_(ia),(bj)(Omega_m) = B(2)_(ia),(jb)   at every transfer,

the dynamical kernel of BSE(2) continued to w = +-i Omega_m, the pair (pq) holding p at nu + Omega_m and q at nu (the
signs as in dBSE(2), where A(2)(+Omega) meets X and A(2)(-Omega) meets Y). The derivation is worked by hand in
DESIGN.md section 16 for the screened-exchange term at any transfer and for the particle-particle and hole-hole terms
at Omega = 0, and checked here numerically for every term. On the grids the projection misses these by the cut of the
boson grid and of the vertex box's fermion extent, each falling as M^-3 when both grow with M (n_vertex = M,
m_boson = 2 M, the transfers m = 0, 1, 2 inside a box of m_vertex = 2). The fermion grid, n_fermion = M, does not enter
on a model line, whose sums are exact. The checks:

1. The TDHF part: the projection of delta(Sigma_H + Sigma_x) / delta G at m = 0, 1, 2 equals A(1) - Delta and B(1),
   Delta the diagonal of the level differences e_a - e_i (singlet 2(ia|jb) - (ij|ab) and 2(ia|jb) - (ib|ja), triplet
   -(ij|ab) and -(ib|ja)), on H2/6-31G in spatial and spin orbitals, to 1e-11 of the largest entry (measured 8.0e-13
   and 6.1e-13 for the triplet, the HF line off-diagonal by 5.9e-13 in the system's orbitals, where the pairs are
   labelled).
2. The second-order part on H2/6-31G in spatial orbitals (the singlet) at beta = 60 / Ha, on the HF line and on a line
   with its occupied levels moved down 0.05 Ha and its empty ones up 0.1 Ha (BSE(2)@HF takes its kernel at the
   quasiparticle energies of a TDHF sequence, and the identity holds at any diagonal line), at M = 64, 128 and 256:
   the largest error over the four blocks and three transfers falls as M^-a with a within ORDER_TOL of 3 between the
   last two boxes, and the Richardson step of exponent 3 from them leaves at most EXTRAPOLATED_TOL['h2'] of the
   largest entry of A(2) and B(2). Measured: 4.41e-5, 5.68e-6 and 7.17e-7 (a = 2.98) on the HF line and 5.27e-5,
   6.83e-6 and 8.64e-7 (a = 2.98) on the shifted one, after the Richardson step 1.4e-6 and 1.9e-6 of the largest
   entries 1.42e-2 and 1.29e-2, the blocks at m = 0 real to 3.3e-18.
3. Several occupied orbitals: H2O/STO-3G with the O 1s frozen (from_pyscf's ncore = 1, whose 20 Ha level would need
   far larger grids) at beta = 40 / Ha and M = 32, 64 and 128, as in 2. Measured: 1.97e-4, 2.69e-5 and 3.44e-6
   (a = 2.96), after the Richardson step 2.2e-6 of the largest entry 5.08e-2.
4. The triplet: H2/6-31G in spin orbitals at beta = 60 / Ha and M = 32, 64 and 128, the directions on the alpha
   orbitals, the singlet and the triplet the sum and the difference of the alpha and beta responses. The triplet as in
   2 (measured 1.32e-3, 2.19e-4 and 3.00e-5, a = 2.87, after the Richardson step 1.0e-4 of the largest entry 2.99e-2),
   and the singlet at M = 64 and 128 equal to check 2's spatial one to 1e-11 (measured 6.8e-17). Both systems are built
   on one RHF (rhf), as the projection is labelled in its orbitals, whose signs two RHF runs need not share.
5. The schemes: the kernels of both cycle-based schemes at cycle 2 from (HF), delta(Sigma_H + S_1) / delta G with S_1
   on the I/L route (il_level) and on the Gamma/W route (gw_level), minus the second-order kernel
   delta(Sigma_H + Sigma_x + Sigma_c^(2)) / delta G, projected at m = 0 and 1 on the HF line of H2/6-31G with the
   interaction scaled by lambda = 0.1, 0.05 and 0.025 (System.scaled, the start rerun), at M = 32 with a boson grid
   of m_boson = 128 (SCHEMES_M_BOSON, where the projection's grids take 2 M): the difference scales as lambda^3, read
   from the extrapolated slope 2 s_2 - s_1 (s_1 and s_2 the slopes of log difference against log lambda between
   successive lambda) within SLOPE_TOL of 3. Measured for both routes: 8.2e-6, 1.1e-6 and 1.4e-7, slopes 2.92 and
   2.96, extrapolated 3.00. At m_boson = 64 the slopes were the same, while the boson grid's cut left a lambda^2 part in
   the Gamma/W route's difference, 5.2 % of it at lambda = 0.025 by the coefficients of tests/coupling_orders.py
   (0.73 % at 128). The two routes differ at lambda^2 by their cut (reported: 1.8e-8 at lambda = 0.1, 6.9e-5 of the
   second-order part, against 1.3e-7 and 5.1e-4 at m_boson = 64).

Run: python tests/test_hedin_cycles_bse2.py (53 s and 1.5 GB on one thread), or under pytest.
"""
import functools
import os
import sys
import time
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import numpy as np
from pyscf import gto, scf

from test_hedin_cycles_matsubara import check
from src.SingleReference.HedinCycles.matsubara.backend import Line, MatsubaraBackend, ThreePoint
from src.SingleReference.HedinCycles.matsubara.grids import Grids
from src.SingleReference.HedinCycles.matsubara.systems import from_pyscf
from src.SingleReference.HedinCycles.schemes import gw_level, il_level, start_level
from src.SingleReference.LinearResponse.second_order_kernel import SecondOrderKernel

#: the transfers m of the projection, inside a box of m_vertex = 2
TRANSFERS = (0, 1, 2)
#: the TDHF part against A(1) - Delta and B(1), relative to the largest entry: the HF line is diagonal in the system's
#: orbitals, where the pairs are labelled, to about 1e-12 (the RHF's gradient), measured up to 8.0e-13
HF_TOL = 1e-11
#: the exponent of the projection's error between the last two boxes may miss 3 by this much (measured 2.87 to 2.98)
ORDER_TOL = 0.3
#: the error after the Richardson step, relative to the largest entry of A(2) and B(2), about five times the measured
#: values (H2/6-31G at M = 128 and 256 on the HF line and the scissor-shifted one, H2O/STO-3G and the triplet at M = 64
#: and 128): 1.4e-6, 1.9e-6, 2.2e-6 and 1.0e-4
EXTRAPOLATED_TOL = {'h2': 1e-5, 'h2o': 1e-5, 'triplet': 5e-4}
#: the spin-orbital singlet against the spatial one at the same grids, both on one RHF, absolute (measured 6.8e-17)
SPIN_TOL = 1e-11
#: the extrapolated slope of the schemes' difference may miss lambda^3 by this much (as tests/test_hedin_cycles_tier2)
SLOPE_TOL = 0.12
LAMBDAS = (0.1, 0.05, 0.025)
#: check 5's boson grid, four times its fermion grid M = 32 where the projection's grids take 2 M: at m_boson = 64 the
#: boson grid's cut leaves a lambda^2 part in the Gamma/W route's difference, 5.2 % of it at lambda = 0.025 by the
#: coefficients of tests/coupling_orders.py, which falls 7 to 8 times per doubling of m_boson (0.73 % at 128)
SCHEMES_M_BOSON = 128


@functools.lru_cache(maxsize=None)
def rhf(atom, basis):
    """The RHF of a molecule, converged to an orbital gradient of 1e-10, so that its HF line is diagonal in the system's
    orbitals to about 1e-12 (pyscf's default gradient leaves 1e-7). Run once per molecule and basis, so that every
    system the file builds on a molecule has the same orbitals with the same signs: the projection is labelled in them,
    and check 4 compares a spin-orbital system with check 2's spatial one entry by entry. Two RHF runs need not return
    an orbital with the same sign: ADA job 1266733, on two threads, returned one of the two orbitals of H2/6-31G that
    are odd under inversion with the other sign in its second run, which flips the entries coupling the two pairs into
    those orbitals (2.8e-2, twice the largest entry)."""
    return scf.RHF(gto.M(atom=atom, basis=basis, verbose=0)).run(conv_tol=1e-13, conv_tol_grad=1e-10)


def molecule(atom, basis, spin_adapted=True, ncore=0):
    """A closed-shell molecule on its RHF (rhf, shared by every system built on it)."""
    mf = rhf(atom, basis)
    system = from_pyscf(mf, f'{atom}/{basis}', spin_adapted=spin_adapted, ncore=ncore)
    return system, mf.mo_coeff.shape[1] - ncore, mf.mol.nelectron // 2 - ncore


H2 = ('H 0 0 0; H 0 0 0.74', '6-31g')
H2O = ('O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587', 'sto-3g')


def grids(beta, M, m_vertex=2, m_boson=None):
    return Grids(beta=beta, n_fermion=M, n_vertex=M, m_boson=m_boson or 2 * M, m_vertex=m_vertex)


def second_order_correlation(alg):
    """Sigma_c^(2)[G] = -v G (K_HF G G B): the correlation part of cycle 1 from (HF), -v G (K_HF L_1), with its legs L_1
    replaced by the bare legs L_0 (the vertex of a kernel of S = 0 is the bare one), its part of second order in v."""
    def S(G):
        K_hf = alg.kernel(lambda g: alg.sigma_h(g) + alg.sigma_x(g), G)
        K_zero = alg.kernel(lambda g: alg.zero_self_energy(), G)
        return alg.sigma_il(G, alg.apply_kernel(K_hf, alg.solve_l(G, K_zero)))
    return S


def pair_weights(x, beta, W):
    """chi0_pq = (1/beta) sum_nu G_p(nu + Omega) G_q(nu) = (f_q - f_p) / (i Omega + x_q - x_p) for the levels x relative
    to mu, as Line.model_pair_weights (here in the orbitals the pairs are labelled in)."""
    f = 0.5 * (1.0 - np.tanh(0.5 * beta * x))
    den = 1j * W + x[None, :] - x[:, None]
    num = f[None, :] - f[:, None]
    with np.errstate(divide='ignore', invalid='ignore'):
        F = num / den
    tiny = np.abs(den) < 1e-12
    F[tiny] = np.broadcast_to(-beta * f * (1.0 - f), F.shape)[tiny]
    return F


def ph_blocks(alg, S, line, n, nocc, basis='system', transfers=TRANSFERS):
    """The particle-hole projection Ktilde of K = delta S / delta G at the line (module docstring), {m: {channel:
    (A+, A-, B1, B2)}}, each (npair, npair) indexed (ia),(jb) as SecondOrderKernel (ia = i * nvirt + a):
    A+ = Ktilde_(ai),(bj), A- = Ktilde_(ia),(jb), B1 = Ktilde_(ai),(jb) and B2 = Ktilde_(ia),(bj). The pairs are
    labelled in the system's orbitals (basis 'system', carried to the start's by its orbitals alg.start.C, the line
    diagonal in them: checked) or in the start's own (basis 'start'). n and nocc are spatial counts. In spin orbitals
    (the system's alpha orbitals first, then its beta ones) the directions lie on the alpha orbitals and the channels
    are 'singlet' and 'triplet', the sum and the difference of the alpha and beta responses, in spatial orbitals
    'singlet' alone. Also returns the levels in the labelling orbitals."""
    ctx, g = alg.ctx, alg.grids
    N = ctx.N
    C = alg.start.C if basis == 'system' else np.eye(N)
    h = C @ line.h @ C.T
    off = np.abs(h - np.diag(np.diag(h))).max()
    if off > 1e-10:
        raise ValueError(f'the line is not diagonal in the labelling orbitals ({off:.1e})')
    levels = np.diag(h).real
    x = levels - ctx.mu
    pairs = [(i, a) for i in range(nocc) for a in range(nocc, n)]
    npair = len(pairs)
    directions = [(b, j) for j, b in pairs] + [(j, b) for j, b in pairs]
    Z = np.zeros((len(directions), N, N))
    for k, (r, s) in enumerate(directions):
        Z[k, r, s] = 1.0
    Z = C.T @ Z @ C
    Y = ThreePoint(ctx, False, np.broadcast_to(Z, (len(g.boson_m),) + Z.shape).astype(complex), None)
    X = alg.kernel(S, line).apply(Y)
    spins = ((0, 1.0), (n, 1.0), (n, -1.0)) if N == 2 * n else ((0, 1.0),)
    out = {}
    for m in transfers:
        chi0 = pair_weights(x, g.beta, g.omega(m))
        d = X.dyn_at(m)
        P = np.zeros((len(directions), N, N), dtype=complex)
        for k in range(len(directions)):
            if X.static is not None:
                P[k] += line.pair_sum(X.static[g.boson_index(m), k], m)
            if d is not None:
                P[k] += line.box_sum(d[k], m)
        P = C @ P @ C.T
        per_shift = {}
        for shift in sorted({s for s, _ in spins}):
            blocks = np.empty((4, npair, npair), dtype=complex)
            for kk, (j, b) in enumerate(pairs):
                for ii, (i, a) in enumerate(pairs):
                    p, q = a + shift, i + shift
                    blocks[0, ii, kk] = P[kk, p, q] / (chi0[p, q] * chi0[b, j])
                    blocks[1, ii, kk] = P[npair + kk, q, p] / (chi0[q, p] * chi0[j, b])
                    blocks[2, ii, kk] = P[npair + kk, p, q] / (chi0[p, q] * chi0[j, b])
                    blocks[3, ii, kk] = P[kk, q, p] / (chi0[q, p] * chi0[b, j])
            per_shift[shift] = blocks
        if N == 2 * n:
            out[m] = {'singlet': per_shift[0] + per_shift[n], 'triplet': per_shift[0] - per_shift[n]}
        else:
            out[m] = {'singlet': per_shift[0]}
    return out, levels


class _ComplexTables(SecondOrderKernel):
    """SecondOrderKernel whose tables are complex, for A(2)(w) at w = +-i Omega_m: its _term with a complex total (the
    library's allocates a real one, for real w)."""

    def _term(self, coef, n1, n2, slot, rs, omega, power, x=None, y=None):
        from src.SingleReference.LinearResponse.second_order_kernel import _OUT
        tile = self._tile_letter(n1, n2, rs)
        which = 'w' if slot else 'v'
        fixed1 = None if tile in n1 else self._block(n1, 'v')
        fixed2 = None if tile in n2 else self._block(n2, which)
        fixedR = None if tile in rs else self._resolvent(rs, omega, power)
        s1, s2 = n1.replace(tile, ''), n2.replace(tile, '')
        total = np.zeros((self.nocc, self.nvirt, self.nocc, self.nvirt), dtype=complex)
        place = [slice(None)] * 4
        for t0 in range(self._size(tile)):
            b1 = fixed1 if fixed1 is not None else self._block(n1, 'v', tile, t0)
            b2 = fixed2 if fixed2 is not None else self._block(n2, which, tile, t0)
            sR, R = fixedR if fixedR is not None else self._resolvent(rs, omega, power, tile, t0)
            place[_OUT.index(tile)] = t0
            total[tuple(place)] += coef * np.einsum(f'{s1},{s2},{sR}->{_OUT.replace(tile, "")}', b1, b2, R,
                                                    optimize=True)
        return total


def bse2_blocks(levels, B, nocc, channel, grid, transfers=TRANSFERS):
    """BSE(2)@HF's kernel in the projection's layout, {m: (A(2)(i Omega_m), A(2)(-i Omega_m), B(2), B(2))}, on the
    spatial factors B and levels of the same orbitals."""
    k2 = _ComplexTables(levels, B, nocc, spin=channel, rule='v')
    Bm = k2.B()
    return {m: np.array([k2.A(1j * grid.omega(m)), k2.A(-1j * grid.omega(m)), Bm, Bm]) for m in transfers}


def tdhf_blocks(B, nocc, channel):
    """A(1) - Delta and B(1) of TDHF for the spatial factors B, (npair, npair) each, as the projection's four blocks."""
    s = 1.0 if channel == 'singlet' else 0.0
    eri = np.einsum('Ppq,Prs->pqrs', B, B)
    n = B.shape[1]
    o, v = slice(0, nocc), slice(nocc, n)
    npair = nocc * (n - nocc)
    A = (2 * s * eri[o, v, o, v] - eri[o, o, v, v].transpose(0, 2, 1, 3)).reshape(npair, npair)
    Bm = (2 * s * eri[o, v, o, v] - eri[o, v, o, v].transpose(0, 3, 2, 1)).reshape(npair, npair)
    return np.array([A, A, Bm, Bm])


def check_hartree_fock_part():
    ok = True
    for spin_adapted in (True, False):
        system, n, nocc = molecule(*H2, spin_adapted=spin_adapted)
        alg = MatsubaraBackend(system, 'HF', grids(60.0, 16))
        blocks, levels = ph_blocks(alg, lambda g: alg.sigma_h(g) + alg.sigma_x(g), alg.line0, n, nocc)
        C = alg.start.C
        h = C @ alg.line0.h @ C.T
        off = np.abs(h - np.diag(np.diag(h))).max()
        for channel in blocks[0]:
            ref = tdhf_blocks(system.B[:, :n, :n], nocc, channel)
            err = max(np.abs(blocks[m][channel] - ref).max() for m in TRANSFERS) / np.abs(ref).max()
            ok &= check(err < HF_TOL, f'H2/6-31G in {"spatial" if spin_adapted else "spin"} orbitals, {channel}: the '
                        f'TDHF part at m = 0, 1, 2 is A(1) - Delta and B(1)',
                        f'{err:.1e} of the largest entry {np.abs(ref).max():.2e}, the line off-diagonal by {off:.1e} '
                        f'in the system\'s orbitals')
    return ok


def converged(rows, refs, Ms, label, bar):
    """The error of the projection at the boxes Ms against the reference (largest over the four blocks and the
    transfers), its exponent between the last two boxes and the error after the Richardson step from them."""
    vals = [np.concatenate([row[m].ravel() for m in TRANSFERS]) for row in rows]
    ref = np.concatenate([refs[m].ravel() for m in TRANSFERS])
    errs = [np.abs(v - ref).max() for v in vals]
    a = np.log2(errs[-2] / errs[-1])
    rich = np.abs(vals[-1] + (vals[-1] - vals[-2]) / 7.0 - ref).max() / np.abs(ref).max()
    ok = check(abs(a - 3.0) < ORDER_TOL, f'{label}: the error falls as M^-3',
               'M = ' + ', '.join(map(str, Ms)) + ': ' + ', '.join(f'{e:.2e}' for e in errs) + f', exponent {a:.2f}')
    ok &= check(rich < bar, f'{label}: after the Richardson step within {bar:.0e} of the largest entry',
                f'{rich:.1e}, largest entry {np.abs(ref).max():.2e}, imaginary parts at m = 0 up to '
                f'{max(np.abs(row[0].imag).max() for row in rows):.1e}')
    return ok


def scissor(alg, nocc, down=0.05, up=0.1):
    """The start's line with its occupied levels moved down by `down` and its empty ones up by `up` (Ha)."""
    e = alg.start.e.copy()
    e[:nocc] -= down
    e[nocc:] += up
    return Line(alg.ctx, np.diag(e).astype(complex), recipe=('scissor',))


def second_order_rows(system, n, nocc, beta, Ms, line_of=None):
    """The projected second-order kernel at the boxes Ms, {channel: [rows]}, the levels and the last backend."""
    rows = {}
    for M in Ms:
        alg = MatsubaraBackend(system, 'HF', grids(beta, M))
        line = alg.line0 if line_of is None else line_of(alg)
        blocks, levels = ph_blocks(alg, second_order_correlation(alg), line, n, nocc)
        for channel in blocks[0]:
            rows.setdefault(channel, []).append({m: blocks[m][channel] for m in TRANSFERS})
    return rows, levels, alg


#: the boxes of check 2, and the spin-orbital ones of check 4, which compares its singlet with check 2's at the common
#: boxes
H2_BOXES = (64, 128, 256)
SPIN_BOXES = (32, 64, 128)


def check_second_order_h2():
    """Also returns the rows on the HF line, {M: row}, for check 4."""
    system, n, nocc = molecule(*H2)
    ok, hf_rows = True, None
    for name, line_of in (('the HF line', None), ('a scissor-shifted line', lambda alg: scissor(alg, nocc))):
        rows, levels, alg = second_order_rows(system, n, nocc, 60.0, H2_BOXES, line_of)
        refs = bse2_blocks(levels, system.B, nocc, 'singlet', alg.grids)
        ok &= converged(rows['singlet'], refs, H2_BOXES, f'H2/6-31G singlet, {name}', EXTRAPOLATED_TOL['h2'])
        if line_of is None:
            hf_rows = dict(zip(H2_BOXES, rows['singlet']))
    return ok, hf_rows


def check_second_order_h2o():
    system, n, nocc = molecule(*H2O, ncore=1)
    Ms = (32, 64, 128)
    rows, levels, alg = second_order_rows(system, n, nocc, 40.0, Ms)
    refs = bse2_blocks(levels, system.B, nocc, 'singlet', alg.grids)
    return converged(rows['singlet'], refs, Ms, 'H2O/STO-3G (O 1s frozen) singlet', EXTRAPOLATED_TOL['h2o'])


def check_triplet(spatial_rows):
    """spatial_rows: check 2's rows on the HF line, {M: row}."""
    system, n, nocc = molecule(*H2, spin_adapted=False)
    rows, levels, alg = second_order_rows(system, n, nocc, 60.0, SPIN_BOXES)
    refs = bse2_blocks(levels[:n], system.B[:, :n, :n], nocc, 'triplet', alg.grids)
    ok = converged(rows['triplet'], refs, SPIN_BOXES, 'H2/6-31G in spin orbitals, triplet', EXTRAPOLATED_TOL['triplet'])
    common = [M for M in SPIN_BOXES if M in spatial_rows]
    err = max(np.abs(rows['singlet'][SPIN_BOXES.index(M)][m] - spatial_rows[M][m]).max()
              for M in common for m in TRANSFERS)
    ok &= check(err < SPIN_TOL, 'the spin-orbital singlet equals the spatial one (check 2) at M = '
                + ' and '.join(map(str, common)), f'{err:.1e}')
    return ok


def check_schemes():
    system, n, nocc = molecule(*H2)
    diffs = {'cycle-based I/L': [], 'cycle-based Gamma/W': []}
    routes, second = [], []
    for lam in LAMBDAS:
        alg = MatsubaraBackend(system.scaled(lam), 'HF', grids(60.0, 32, m_vertex=1, m_boson=SCHEMES_M_BOSON))
        S0 = start_level(alg, 'HF')
        S_il, S_gw, S_c2 = il_level(alg, S0), gw_level(alg, S0), second_order_correlation(alg)

        def project(S):
            blocks, _ = ph_blocks(alg, S, alg.line0, n, nocc, basis='start', transfers=(0, 1))
            return np.array([blocks[m]['singlet'] for m in (0, 1)])

        k_il = project(lambda g: alg.sigma_h(g) + S_il(g))
        k_gw = project(lambda g: alg.sigma_h(g) + S_gw(g))
        k_2 = project(lambda g: alg.sigma_h(g) + alg.sigma_x(g) + S_c2(g))
        k_hf = project(lambda g: alg.sigma_h(g) + alg.sigma_x(g))
        diffs['cycle-based I/L'].append(np.abs(k_il - k_2).max())
        diffs['cycle-based Gamma/W'].append(np.abs(k_gw - k_2).max())
        routes.append(np.abs(k_gw - k_il).max())
        second.append(np.abs(k_2 - k_hf).max())
    ok = True
    for name, v in diffs.items():
        s1, s2 = np.log2(v[0] / v[1]), np.log2(v[1] / v[2])
        ok &= check(abs(2 * s2 - s1 - 3.0) < SLOPE_TOL,
                    f'{name}: the cycle-2 kernel from (HF) minus the second-order kernel scales as lambda^3',
                    ', '.join(f'{x:.2e}' for x in v) + f', slopes {s1:.2f}, {s2:.2f}, extrapolated {2 * s2 - s1:.2f}')
    print('  [report] cycle-based Gamma/W minus I/L (the routes\' cut, lambda^2): '
          + ', '.join(f'{r:.2e}' for r in routes) + f', {routes[0] / second[0]:.1e} of the second-order part at '
          f'lambda = {LAMBDAS[0]}')
    return ok


def run():
    warnings.simplefilter('ignore')
    t0 = time.time()
    print('-- 1. the TDHF part of the projection')
    ok = check_hartree_fock_part()
    print(f'\n-- 2. the second-order part on H2/6-31G (singlet)   [{time.time() - t0:.0f} s]')
    good, hf_rows = check_second_order_h2()
    ok &= good
    print(f'\n-- 3. several occupied orbitals: H2O/STO-3G   [{time.time() - t0:.0f} s]')
    ok &= check_second_order_h2o()
    print(f'\n-- 4. the triplet, in spin orbitals   [{time.time() - t0:.0f} s]')
    ok &= check_triplet(hf_rows)
    print(f'\n-- 5. the cycle-based schemes\' cycle-2 kernel through lambda^2   [{time.time() - t0:.0f} s]')
    ok &= check_schemes()
    print(f'\n{time.time() - t0:.0f} s')
    print('\nALL PASSED' if ok else '\nFAILURES DETECTED')
    return ok


def test_hedin_cycles_bse2():
    assert run()


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
