"""The point group's blocks of SG-I/L's cycle 2 (the cost note's lever L4): the index sets of the irreps, the poles of
G^(1) by irrep, and the upfolded vertex H irrep by irrep. The symbols are those of `sg_il_cycle2`'s docstring.

In an Abelian point group (D2h and its subgroups) each orbital p has one irrep h(p), an integer label, and labels
multiply by XOR (^), as `matsubara.systems.System` carries them (in spin orbitals the label holds the spin as one more
bit). Then

- the start's kernel couples two orbital pairs (p, q) and (r, s) only where their pair irreps h(p) ^ h(q) and
  h(r) ^ h(s) agree, so the TDHF is solved one pair irrep at a time and each excitation S has one irrep h(S), the irrep
  of the pairs in its amplitudes, its transition densities rho+-_S and its fields kappa^S and kappa~^S,
- a satellite (r, S) has the irrep h(r) ^ h(S), and cycle 1's upfolded matrix H1 couples only rows of one irrep, so its
  eigenvectors are found one irrep at a time and each pole E_m of G^(1) has one irrep h(m),
- an end g on the pairs of one pair irrep h(g) (a Coulomb factor F^Q, a Coulomb end (pt|..), a density rho+-_S) gives an
  upfolded vertex H[g] that couples the rows of an irrep h only to the columns of the irrep h ^ h(g).

With g irreps of about equal size, H1's eigenproblem costs g^2 times less, a product L_m^T H[g] R_n of all poles too,
and the vertex's blocks g^2 times less with g times less memory. A sum in which h(m) is fixed by the ends (the pole list
of one orbital, route C's rows) gains g more. Without a point group there is one irrep that holds everything, and the
same code runs on one block.

RowIrreps holds the index sets, IrrepPoles the poles of G^(1) of one irrep with their eigenvectors, VertexTables a
cycle's arrays arranged so that each term of the vertex is one matrix product, and IrrepVertex the vertex of k ends of
one pair irrep with its products on either side. The vertex is that of `SGILCycle2.blocks_at` (derivation sections 5 and
6), written anew for this layout, so the two check each other. Four things are done differently, all exact:

- the products run in real arithmetic for a real coupling: the kernel K and the integrals (pq|rs) are real and act on
  the real and the imaginary part of a complex end apart, and the few complex eigenvectors of H1 are held as two real
  ones,
- the gamma ends of the part c are formed only on the pairs (a, i) and (i, a), which the projections on X and Y take,
- the coefficients P0 = <S|gamma0_(ur)> and P0t = <S~|gamma0_(ur)> follow from the second-order densities D+-_S =
  rho2_d[drho, rho+-_S] of the other terms: sum_st M_st Z^S_st with the matrix Z^S of `SGILCycle2._u0_coefficients` is
  sum_st M_st D-_S,ts for X, Y in that order and D+ for Y, X, so P0_(ur) = sum_st (ur|st) D-_S,st and P0t the same with
  D+ (the integrals are symmetric in s and t),
- poles of G^(1) without an orbital part enter no sum that they leave unchanged (IrrepPoles).
"""
from dataclasses import dataclass

import numpy as np

from src.Base.numerics.constants import CLOSED_FORMS_RANK_TOL


def product(A, B):
    """A @ B for A (..., i, j) and B (..., j, k). Where only one of them is complex, it is taken as two real products
    (its real and its imaginary part), half the work of the complex product that numpy would make of it."""
    if np.iscomplexobj(A) == np.iscomplexobj(B):
        return A @ B
    parts = [(A.real, B), (A.imag, B)] if np.iscomplexobj(A) else [(A, B.real), (A, B.imag)]
    re, im = (np.ascontiguousarray(a) @ np.ascontiguousarray(b) for a, b in parts)
    out = np.empty(re.shape, dtype=complex)
    out.real, out.imag = re, im
    return out


@dataclass(frozen=True)
class Slab:
    """The satellites (r, S) of one irrep with r in the orbital irrep hr and S in the excitation irrep hS, in the order
    (r, S): no occupied of nr orbitals, m excitations, at start to stop among the irrep's satellites."""
    hr: int
    hS: int
    no: int
    nr: int
    m: int
    start: int
    stop: int

    def sides(self, other):
        """The pairs of slices of the orbitals r here and r' of the slab `other`, both occupied and both virtual."""
        return (slice(0, self.no), slice(0, other.no)), (slice(self.no, self.nr), slice(other.no, other.nr))


class Rows:
    """The upfolded rows of the irrep h: its n orbitals orbs, then its satellites slab by slab (`Slab`), with sat their
    indices k = r n_S + S and slabs a dict over the orbital irrep of r."""

    def __init__(self, h, orbs, no, excs, nS):
        self.irrep, self.orbs, self.n = h, orbs[h], len(orbs[h])
        self.slabs, sat, start = {}, [], 0
        for hr in range(len(orbs)):
            r, S = orbs[hr], excs[hr ^ h]
            size = len(r) * len(S)
            if size:
                self.slabs[hr] = Slab(hr, hr ^ h, no[hr], len(r), len(S), start, start + size)
                sat.append((r[:, None] * nS + S[None, :]).ravel())
                start += size
        self.sat = np.concatenate(sat) if sat else np.zeros(0, dtype=int)
        self.size = self.n + len(self.sat)


class Pairs:
    """The orbital pairs (p, q) of the pair irrep y with p in left[h] and q in right[h ^ y], one irrep h after the other
    and each in row-major order: index their flat indices p n + q, seg[h] = (slice, len(left[h]), len(right[h ^ y]))."""

    def __init__(self, left, right, y, n):
        self.index, self.seg, start = [], [], 0
        for h in range(len(left)):
            p, q = left[h], right[h ^ y]
            self.index.append((p[:, None] * n + q[None, :]).ravel())
            self.seg.append((slice(start, start + len(p) * len(q)), len(p), len(q)))
            start += len(p) * len(q)
        self.index = np.concatenate(self.index)

    def __len__(self):
        return len(self.index)

    def part(self, A, h):
        """The pairs with p in left[h] of A (..., len(self)), as a view (..., len(left[h]), len(right[h ^ y]))."""
        at, np_, nq = self.seg[h]
        return A[..., at].reshape(A.shape[:-1] + (np_, nq))


class RowIrreps:
    """The index sets of the irreps of a cycle: orb (n,) and exc (n_S,) the irreps of the orbitals (the nocc occupied
    ones first) and of the excitations. g is the least power of two above every label, and each list below runs over the
    g labels: occ, vir and orbs the occupied, virtual and all orbitals, excs the excitations, rows the upfolded rows
    (Rows). For a pair irrep y, all[y], ov[y], oo[y] and vv[y] are the pairs (p, q), (i, a), (i, j) and (a, b), and
    ia[y] and ai[y] the places of the pairs (i, a) and (a, i), in ov[y]'s order, among those of all[y]."""

    def __init__(self, orb, exc, nocc):
        self.orb, self.exc, self.nocc = np.asarray(orb, dtype=int), np.asarray(exc, dtype=int), nocc
        self.n, self.nS = len(self.orb), len(self.exc)
        self.g = 1 << int(max(self.orb.max(initial=0), self.exc.max(initial=0))).bit_length()
        labels, n = range(self.g), self.n
        self.orbs = [np.flatnonzero(self.orb == h) for h in labels]
        self.occ = [x[x < nocc] for x in self.orbs]
        self.vir = [x[x >= nocc] for x in self.orbs]
        self.excs = [np.flatnonzero(self.exc == h) for h in labels]
        self.no = [len(x) for x in self.occ]
        self.rows = [Rows(h, self.orbs, self.no, self.excs, self.nS) for h in labels]
        self.all = [Pairs(self.orbs, self.orbs, y, n) for y in labels]
        self.ov = [Pairs(self.occ, self.vir, y, n) for y in labels]
        self.oo = [Pairs(self.occ, self.occ, y, n) for y in labels]
        self.vv = [Pairs(self.vir, self.vir, y, n) for y in labels]
        place = np.empty(n * n, dtype=int)
        for y in labels:
            place[self.all[y].index] = np.arange(len(self.all[y]))
        self.ia = [place[x.index] for x in self.ov]
        self.ai = [place[x.index % n * n + x.index // n] for x in self.ov]
        #: the irreps of the orbitals present, the only ones whose rows reach G^(1)
        self.coupled = [h for h in labels if len(self.orbs[h])]

    def pairs(self, g, y):
        """The matrices g (k, n, n) on the pairs of the pair irrep y, (k, pairs)."""
        return np.asarray(g).reshape(len(g), self.n ** 2)[:, self.all[y].index]

    def vertex_bytes(self, hx, rows=None):
        """About the bytes per end of an IrrepVertex of the irrep hx for the row irreps `rows` while it is built, the
        measure of the chunks of ends."""
        m = [len(S) for S in self.excs]
        held = sum(self.rows[h].size * self.rows[h ^ hx].n + len(self.rows[h ^ hx].sat) * self.rows[h].n
                   for h in (self.coupled if rows is None else rows))
        held += 8 * sum(m[h] * m[h ^ hx] for h in range(self.g))
        made = max(m[h] * (8 * len(self.ov[h ^ hx]) + 5 * len(self.all[h ^ hx])) for h in range(self.g))
        return 16 * (held + made)

    @staticmethod
    def groups(labels):
        """{h: the positions of the label h} over the labels that occur, ascending."""
        labels = np.asarray(labels)
        return {int(h): np.flatnonzero(labels == h) for h in np.unique(labels)}


class IrrepPoles:
    """The poles of G^(1) of the irrep `irrep`, from its block R diag(E) R^-1 of cycle 1's upfolded matrix H1, whose
    first n rows are the irrep's orbitals: E and f (m,) the poles and their occupations (1 for Re E < mu, else 0), and
    at (m,) their places in the cycle's list of all poles (set by the cycle).

    The right eigenvectors R_m and the left ones L_m (L^T = R^-1) are R[:, m] and LT[m], real for a real H1. The poles
    cx of a real H1 are complex, in conjugate pairs, and R_im[:, i] and LT_im[i] are the imaginary parts of the vectors
    of the pole cx[i]. The products below take the two parts apart, in real arithmetic, and `left_rows` gives the L_m
    themselves. Rn (n, m) and Ln (m, n) are both on the orbitals, whole. For a complex H1 (complex coupling) R and LT
    are complex and cx is empty.

    A pole reaches the orbitals where R_m or L_m has an element on the n rows above CLOSED_FORMS_RANK_TOL times the
    largest there, and bright (m,) is that test on R_m alone. The others (dark poles, by a symmetry beyond the irreps)
    have no residue in G^(1) and enter none of its sums. The poles come in three runs, each ascending in Re E: the
    occupied ones that reach the orbitals (the slice `occupied`), the empty ones that do (the slice `empty`) and the
    dark ones."""

    def __init__(self, irrep, E, R, LT, runs, n, mu):
        """From `solve`'s arrays, which it takes over. Real poles are held as real numbers, also out of the complex
        arrays that forked workers fill, so that both ways do the same arithmetic."""
        self.irrep, self.R, self.LT, self.at = irrep, R, LT, None
        self.E = E = E if np.any(E.imag) else np.array(E.real)
        first = self._pairs(E, R)                                   # the first of each conjugate pair, Im E > 0
        self.cx = np.stack([first, first + 1], axis=1).ravel()
        self.R_im = np.empty((len(R), len(self.cx)))
        self.LT_im = np.empty((len(self.cx), len(R)))
        if len(first):
            self.R_im[:, ::2], self.R_im[:, 1::2] = R[:, first + 1], -R[:, first + 1]
            R[:, first + 1] = R[:, first]
            self.LT_im[::2], self.LT_im[1::2] = -LT[first + 1] / 2, LT[first + 1] / 2
        LT[first] /= 2
        LT[first + 1] = LT[first]
        self._place = np.full(len(E), -1)
        self._place[self.cx] = np.arange(len(self.cx))
        self.Rn, self.Ln = R[:n], LT[:, :n]
        if len(self.cx):
            self.Rn, self.Ln = self.Rn.astype(complex), self.Ln.astype(complex)
            self.Rn.imag[:, self.cx], self.Ln.imag[self.cx] = self.R_im[:n], self.LT_im[:, :n]
        run, self.bright = runs[0], runs[1] == 1
        no, used = int(np.count_nonzero(run == 0)), int(np.count_nonzero(run < 2))
        self.occupied, self.empty = slice(0, no), slice(no, used)
        self.f = (E.real < mu).astype(float)

    @staticmethod
    def _pairs(E, R):
        """The places of the first of each conjugate pair of poles of a real H1, which follow each other (LAPACK)."""
        return np.zeros(0, dtype=int) if np.iscomplexobj(R) else np.flatnonzero(E.imag > 0)

    @classmethod
    def solve(cls, H, n, mu):
        """(E, V, V^-1, runs) of the block H with its n orbitals first, the poles in the order of the class, and runs
        (2, m) the run (0, 1 or 2) of each and whether it is bright. For a real H, V is real: it holds R_m for a real
        pole, and Re R_m and Im R_m in the two columns of a conjugate pair with Im E_m > 0 for the first, so that L_m =
        (a - i b) / 2 for the first and (a + i b) / 2 for the second, with a and b the pair's rows of V^-1."""
        E, R = np.linalg.eig(H)
        first = np.zeros(0, dtype=int)
        if np.iscomplexobj(R) and not np.iscomplexobj(H):
            first = np.flatnonzero(E.imag > 0)
            V = np.array(R.real)
            V[:, first + 1] = R.imag[:, first]
            R = V
        LT = np.linalg.inv(R)
        right, left = np.abs(R[:n]).max(axis=0), np.abs(LT[:, :n]).max(axis=1)
        if len(first):                                                          # |R_m| and |L_m| of a conjugate pair
            right[first] = right[first + 1] = np.hypot(R[:n, first], R[:n, first + 1]).max(axis=0)
            left[first] = left[first + 1] = np.hypot(LT[first, :n], LT[first + 1, :n]).max(axis=1) / 2
        bright = right > CLOSED_FORMS_RANK_TOL * right.max()
        reach = bright | (left > CLOSED_FORMS_RANK_TOL * left.max())
        run = np.where(reach, np.where(E.real < mu, 0, 1), 2)
        order = np.lexsort((E.real, run))
        # in row order, as the shared arrays of forked workers are, so that BLAS does the same arithmetic either way
        return E[order], np.ascontiguousarray(R[:, order]), LT[order], np.stack([run, bright])[:, order]

    def _complex(self, ms):
        """The places in ms (a slice or an index array) of the poles of cx, and theirs in cx."""
        place = self._place[ms]
        at = np.flatnonzero(place >= 0)
        return at, place[at]

    def right_columns(self, ms):
        """The right eigenvectors R_m of the poles ms as columns (rows, ms), real where all these poles are."""
        out = self.R[:, ms]
        at, i = self._complex(ms)
        if len(at):
            out = out.astype(complex)
            out.imag[:, at] = self.R_im[:, i]
        return out

    def left_columns(self, ms):
        """The left eigenvectors L_m of the poles ms as columns (rows, ms) (left_rows)."""
        return self.left_rows(ms).T

    def left_rows(self, ms):
        """The left eigenvectors L_m of the poles ms as rows (ms, rows), real where all these poles are."""
        out = self.LT[ms]
        at, i = self._complex(ms)
        if len(at):
            out = out.astype(complex)
            out.imag[at] = self.LT_im[i]
        return out

    def _whole(self, real, imaginary, ms, axis):
        """real(ms) + i imaginary(the places in cx of the complex poles among ms), these at their places along axis."""
        out = real(ms)
        at, i = self._complex(ms)
        if len(at):
            out = out.astype(complex, copy=False)
            out[(Ellipsis, at) if axis == -1 else (Ellipsis, at, slice(None))] += 1j * imaginary(i)
        return out

    def left(self, H, ms, ends=slice(None)):
        """H^T L_m (ends, columns, ms) for the poles ms and an IrrepVertex H, the transposes of the rows L_m^T H."""
        return self._whole(lambda m: H.left(self.irrep, self.LT[m].T, ends),
                           lambda i: H.left(self.irrep, self.LT_im[i].T, ends), ms, -1)

    def right(self, H, ms, ends=slice(None)):
        """H R_m (ends, rows, ms) for the poles ms and an IrrepVertex H."""
        return self._whole(lambda m: H.right(self.irrep ^ H.hx, self.R[:, m], ends),
                           lambda i: H.right(self.irrep ^ H.hx, self.R_im[:, i], ends), ms, -1)

    def dot_left(self, Y, ms):
        """L_m^T Y (..., ms, b) for the poles ms and the columns Y (..., rows, b)."""
        return self._whole(lambda m: product(self.LT[m], Y), lambda i: product(self.LT_im[i], Y), ms, -2)

    def dot_right(self, Y, ms):
        """R_m^T Y (..., ms, b) for the poles ms and the columns Y (..., rows, b)."""
        return self._whole(lambda m: product(self.R[:, m].T, Y), lambda i: product(self.R_im[:, i].T, Y), ms, -2)

    def projector_rows(self):
        """sum_m f_m R_tm L_m^T (n, rows) over the orbitals t, real for a real H1, whose complex poles come in pairs."""
        a, i = self.occupied, self.cx < self.occupied.stop
        out = self.R[:len(self.Rn), a] @ self.LT[a]
        return out - self.R_im[:len(self.Rn), i] @ self.LT_im[i] if np.any(i) else out

    def vectors(self):
        """(R, L) of all poles as columns (rows, m) each."""
        return self.right_columns(slice(None)), self.left_columns(slice(None))


def _join(parts, axis=0):
    return np.concatenate(parts, axis=axis)


class VertexTables:
    """The arrays of an SG-I/L cycle il that the vertex by irreps takes, over its RowIrreps sym, each arranged as the
    right factor of a matrix product (the summed index first). All are real for a real coupling.

    Over an excitation irrep hS and the irrep hc of the summed orbital c (c = j or b, occupied ones first), m = n_S of
    hS:
    - gam_i, gam_a: the four sums over c of the gamma ends, (n_c, 2 (+-) m n_a) for the pairs (a, i) and (i, a) formed
      from their occupied orbital, and (n_c, 2 m n_i) from their virtual one,
    - amp_a (c = a): X_ja and Y_ja, (n_a, 2 (X, Y) m n_j), and amp_i (c = i): X_ib and Y_ib, (n_i, 2 m n_b),
    - kap_v, tS_v (c virtual) and kapt_o, tS_o (c occupied): kappa^S_cq, (cq|S), kappa~^S_cq, (cq|S), (n_c, m n_q).
    Over a pair irrep y:
    - X, Y (n_S of y, pairs (i, a)), kap, kapt (n_S of y, all pairs),
    - proj: the projections <V|.> and <V~|.> on the pairs (a, i) and (i, a), (2 n_ov, 2 n_S of y),
    - K_gam: the kernel from the pairs oo and vv to (a, i) and (i, a), and over the irrep hr of the satellite's orbital
      r K_o, K_v (the kernel) and J_o, J_v (the integrals) to the pairs (r, q) with r occupied or virtual,
    - over hr too: kapt_oq, kap_vq, tS_oq, tS_vq, the fields and (rq|V) of the excitations V on those pairs, for the
      two-boson terms, (n_S of y, n_r n_q),
    - K_rest, None from (HF): from a static start K_HF - K (`SGILCycle2.static_response`) from the pairs (a, i) and from
      (i, a) to all pairs, two tables (n_ov, all pairs)."""

    def __init__(self, il, sym):
        n, nocc, labels = sym.n, sym.nocc, range(sym.g)
        O, V, A = sym.occ, sym.vir, sym.orbs
        K, eri = il.Kmat, il.eri.reshape(n * n, n * n)
        flat = {name: getattr(il, name).reshape(sym.nS, n * n) for name in ('kap', 'kapt', 'tS')}
        X, Y = il.X, il.Y

        def rows_of(M, S, left, right):
            """M (n_S, n, n) as (len(left), len(S), len(right)): the summed index first."""
            return M[np.ix_(S, left, right)].transpose(1, 0, 2)

        def cols_of(M, S, left, right):
            return M[np.ix_(S, right, left)].transpose(2, 0, 1)

        def pack(*signs):
            """The + and - tables side by side, each a list of its occupied and virtual parts of the summed index."""
            both = np.stack([_join(parts) for parts in signs], axis=1)                  # (n_c, 2, m, n)
            return both.reshape(both.shape[0], int(np.prod(both.shape[1:])))

        grid = [[None] * sym.g for _ in labels]
        self.gam_i, self.gam_a, self.amp_a, self.amp_i, self.kap_v, self.tS_v, self.kapt_o, self.tS_o = (
            [list(row) for row in grid] for _ in range(8))
        for hS in labels:
            S = sym.excs[hS]
            for hc in labels:
                o, v, i, a, q = O[hc], V[hc], O[hc ^ hS], V[hc ^ hS], A[hc ^ hS]
                Xja, Yja = (rows_of(M, S, o, a - nocc) for M in (X, Y))
                Xib, Yib = (cols_of(M, S, v - nocc, i) for M in (X, Y))
                kr, kc = (lambda l, r, M=il.kap: rows_of(M, S, l, r)), (lambda l, r, M=il.kap: cols_of(M, S, l, r))
                tr, tc = (lambda l, r, M=il.kapt: rows_of(M, S, l, r)), (lambda l, r, M=il.kapt: cols_of(M, S, l, r))
                self.gam_i[hS][hc] = (pack([Xja, kc(v, a)], [Yja, tc(v, a)]), pack([Yja, kr(v, a)], [Xja, tr(v, a)]))
                self.gam_a[hS][hc] = (pack([kr(o, i), Xib], [tr(o, i), Yib]), pack([kc(o, i), Yib], [tc(o, i), Xib]))
                self.amp_a[hS][hc] = pack([Xib], [Yib])
                self.amp_i[hS][hc] = pack([Xja], [Yja])
                size = len(S) * len(q)
                self.kap_v[hS][hc] = kr(v, q).reshape(len(v), size)
                self.kapt_o[hS][hc] = tr(o, q).reshape(len(o), size)
                self.tS_v[hS][hc] = rows_of(il.tS, S, v, q).reshape(len(v), size)
                self.tS_o[hS][hc] = rows_of(il.tS, S, o, q).reshape(len(o), size)

        self.X, self.Y, self.kap, self.kapt, self.proj, self.K_gam = ([] for _ in range(6))
        self.K_o, self.K_v, self.J_o, self.J_v = ([list(row) for row in grid] for _ in range(4))
        self.kapt_oq, self.kap_vq, self.tS_oq, self.tS_vq = ([list(row) for row in grid] for _ in range(4))
        self.K_rest = None if il.dK is None else []
        for y in labels:
            S, ov = sym.excs[y], sym.ov[y].index
            i, a = np.divmod(ov, n)
            x, yy = X[S[:, None], i, a - nocc], Y[S[:, None], i, a - nocc]
            self.X.append(x)
            self.Y.append(yy)
            self.kap.append(flat['kap'][np.ix_(S, sym.all[y].index)])
            self.kapt.append(flat['kapt'][np.ix_(S, sym.all[y].index)])
            self.proj.append(_join([_join([x.T, yy.T], 1), _join([yy.T, x.T], 1)]))
            dens = _join([sym.oo[y].index, sym.vv[y].index])
            self.K_gam.append(K[np.ix_(_join([a * n + i, ov]), dens)].T)
            if il.dK is not None:
                self.K_rest.append([il.dK[np.ix_(sym.all[y].index, x)].T for x in (a * n + i, ov)])
            for hr in labels:
                for side, Kt, Jt, fields in ((O, self.K_o, self.J_o, (('kapt', self.kapt_oq), ('tS', self.tS_oq))),
                                             (V, self.K_v, self.J_v, (('kap', self.kap_vq), ('tS', self.tS_vq)))):
                    rq = (side[hr][:, None] * n + A[hr ^ y][None, :]).ravel()
                    Kt[y][hr] = K[np.ix_(rq, dens)].T
                    Jt[y][hr] = eri[np.ix_(rq, dens)].T
                    for name, table in fields:
                        table[y][hr] = flat[name][np.ix_(S, rq)]
        self.real = not any(np.iscomplexobj(M) for M in (K, eri, X, Y, il.kap, il.tS))


class IrrepVertex:
    """The upfolded vertex H of k ends of one pair irrep hx by its blocks, each from the rows of an irrep h to the
    columns of h ^ hx, for the row irreps `rows` (all that hold orbitals when None).

    The ends come as u (k, pairs (i, a) of hx) and v, the (a, i) and (i, a) elements of drho (None both for drho = 0),
    and W (k, all pairs of hx), the vertex g + K drho. pp (k, all pairs of hx) is the block between orbitals (None for
    none), to which a static start adds (K_HF - K) drho here. w (k,) are the frequencies in the factors
    1 / (w -+ (Omega_V + Omega_T)) of the two-boson terms, None to leave these out.

    Attributes: HP[h] (k, rows of h, orbitals of h ^ hx) the columns of the orbitals, PQ[h] (k, satellites of h ^ hx,
    orbitals of h) the transpose of the block from orbitals to satellites, boson[side][hS] (k, n_S of hS, n_S of hS ^
    hx) the boson block of the occupied (side 0) and the virtual (1) satellite orbitals, Pm[hS] and Ppt[hS] of that
    shape the coefficients of the two-boson terms, and W."""

    def __init__(self, sym, tables, Om, hx, u, v, W, pp=None, w=None, rows=None):
        self.sym, self.hx, self.W, self.k = sym, hx, W, len(W)
        labels = range(sym.g)
        self.rows = sym.coupled if rows is None else list(rows)
        # a complex end is two real ones, its real and its imaginary part, since the tables are real
        self._two = tables.real and (np.iscomplexobj(W) or np.iscomplexobj(u))
        self._z = z = 2 * self.k if self._two else self.k
        bare = u is None
        if bare:
            u = v = np.zeros((self.k, len(sym.ov[hx])), dtype=W.dtype)
        u, v, W2 = self._split(u), self._split(v), self._split(W)
        ov, oo, vv = sym.ov, sym.oo, sym.vv
        ub, vb = ([ov[hx].part(M, h) for h in labels] for M in (u, v))                  # (z, i, a) over h(i)
        ubT, vbT = ([M[h ^ hx].transpose(0, 2, 1) for h in labels] for M in (ub, vb))   # (z, a, i) over h(a)
        Wb = [sym.all[hx].part(W2, h) for h in labels]                                  # (z, p, q) over h(p)
        no = sym.no

        def times(A, M, *shape):
            """A (z, p, c) times the table M (c, rest), as (z, p) + shape."""
            return (A.reshape(A.shape[0] * A.shape[1], A.shape[2]) @ M).reshape(A.shape[:2] + shape)

        # the sums over c of the gamma ends, from the occupied and from the virtual orbital of their pairs (module
        # docstring of sg_il_cycle2: J_n ([Gamma, rho+-] + [kappa, drho]))
        left_i, left_a = [], []
        for h in labels:
            c = h ^ hx
            Woo, WooT = Wb[h][:, :no[h], :no[c]], Wb[c][:, :no[c], :no[h]].transpose(0, 2, 1)
            Wvv, WvvT = Wb[h][:, no[h]:, no[c]:], Wb[c][:, no[c]:, no[h]:].transpose(0, 2, 1)
            left_i.append((_join([-WooT, ub[h]], 2), _join([-Woo, vb[h]], 2)))
            left_a.append((_join([-ubT[h], Wvv], 2), _join([-vbT[h], WvvT], 2)))

        dtype = np.result_type(W2, tables.X[0], float)
        Dens, P = {}, {}
        for hS in labels:
            m, y = len(sym.excs[hS]), hS ^ hx
            nov, noo, nvv, mV = len(ov[y]), len(oo[y]), len(vv[y]), len(sym.excs[y])
            if not m:
                continue
            gamma = np.zeros((2, z, m, 2, nov), dtype=dtype)                            # [+-, z, S, (ai, ia), pair]
            for hi in labels:
                ha = hi ^ y
                ni, na = no[hi], len(sym.vir[ha])
                if not ni * na:
                    continue
                for j in (0, 1):                                                       # the elements (a, i) and (i, a)
                    out = ov[y].part(gamma[:, :, :, j], hi)                            # (+-, z, S, i, a)
                    out += times(left_i[hi][j], tables.gam_i[hS][hi ^ hx][j], 2, m, na).transpose(2, 0, 3, 1, 4)
                    out += times(left_a[ha][j], tables.gam_a[hS][ha ^ hx][j], 2, m, ni).transpose(2, 0, 3, 4, 1)
            if not bare:
                # D+ and D-, the second-order densities of drho and rho+-_S, on the pairs oo and vv of y
                D = np.zeros((2, z, m, noo + nvv), dtype=dtype)
                Doo, Dvv = D[..., :noo], D[..., noo:]
                for h in labels:
                    # the sum over a in h: i and j in h ^ hx and h ^ hS, oo elements -(v X^T + (u Y^T)^T) and X <-> Y
                    hi, hj = h ^ hx, h ^ hS
                    if len(sym.vir[h]) and no[hi] and no[hj]:
                        for M, sign_ij, sign_ji in ((ub, None, 1), (vb, 0, None)):
                            T = times(M[hi], tables.amp_a[hS][h], 2, m, no[hj])         # (z, i, XY, S, j)
                            for xy in (0, 1):
                                if sign_ij is not None:                                # v X in D+, v Y in D-
                                    oo[y].part(Doo[xy], hi)[...] -= T[:, :, xy].transpose(0, 2, 1, 3)
                                else:                                                  # u Y in D+, u X in D-
                                    oo[y].part(Doo[1 - xy], hj)[...] -= T[:, :, xy].transpose(0, 2, 3, 1)
                    # the sum over i in h: a and b in h ^ hx and h ^ hS, vv elements u^T Y + (v^T X)^T and X <-> Y
                    ha, hb = h ^ hx, h ^ hS
                    if no[h] and len(sym.vir[ha]) and len(sym.vir[hb]):
                        nb = len(sym.vir[hb])
                        for M, is_u in ((ubT, True), (vbT, False)):
                            T = times(M[ha], tables.amp_i[hS][h], 2, m, nb)             # (z, a, XY, S, b)
                            for xy in (0, 1):
                                if is_u:                                               # u Y in D+, u X in D-
                                    vv[y].part(Dvv[1 - xy], ha)[...] += T[:, :, xy].transpose(0, 2, 1, 3)
                                else:                                                  # v X in D+, v Y in D-
                                    vv[y].part(Dvv[xy], hb)[...] += T[:, :, xy].transpose(0, 2, 3, 1)
                Dens[hS] = D.reshape(2, z * m, noo + nvv)
                if nov:
                    gamma += (D.reshape(2 * z * m, noo + nvv) @ tables.K_gam[y]).reshape(gamma.shape)
            if nov and mV:
                # [+-, z, S, (<V|, <V~|), V]
                P[hS] = (gamma.reshape(2 * z * m, 2 * nov) @ tables.proj[y]).reshape(2, z, m, 2, mV)
        zero = {hS: np.zeros((self.k, len(sym.excs[hS]), len(sym.excs[hS ^ hx]))) for hS in labels if hS not in P}
        self.boson = ({**zero, **{hS: -self._joined(M[0, :, :, 0]) for hS, M in P.items()}},
                      {**zero, **{hS: self._joined(M[1, :, :, 1]) for hS, M in P.items()}})
        self.Pm = {**zero, **{hS: self._joined(M[1, :, :, 0]) for hS, M in P.items()}}
        self.Ppt = {**zero, **{hS: self._joined(M[0, :, :, 1]) for hS, M in P.items()}}

        # the columns of the orbitals (HP) and the block from orbitals to satellites (PQ, transposed)
        kind = np.result_type(W, 0.0 if w is None else np.asarray(w), dtype)
        if tables.K_rest is not None and pp is not None:
            pp = pp + self._joined(u @ tables.K_rest[hx][0] + v @ tables.K_rest[hx][1])
        self.HP, self.PQ = {}, {}
        for h in self.rows:
            src, dst = sym.rows[h], sym.rows[h ^ hx]
            self.HP[h] = np.zeros((self.k, src.size, dst.n), dtype=kind)
            self.PQ[h] = np.zeros((self.k, len(dst.sat), src.n), dtype=kind)
            if pp is not None:
                self.HP[h][:, :src.n] = sym.all[hx].part(pp, h)
        if bare:
            return
        two = {}
        if w is not None:
            w = np.broadcast_to(np.asarray(w), (self.k,))[:, None, None]
            for hS in labels:
                y = hS ^ hx
                a = Om[sym.excs[hS]][:, None] + Om[sym.excs[y]][None, :]                # [S, V]
                if a.size:
                    fp, fm = 1.0 / (w - a), 1.0 / (w + a)
                    two[hS] = [self._split(M.astype(kind, copy=False)).reshape(z * len(a), a.shape[1])
                               for M in (-fm * self.Ppt[hS], fp * self.Pm[hS],
                                         fp * self.Pm[y].transpose(0, 2, 1), -fm * self.Ppt[y].transpose(0, 2, 1))]
        for hS in labels:
            m, y = len(sym.excs[hS]), hS ^ hx
            if not m:
                continue
            Dp, Dm = Dens[hS]
            for hr in labels:
                n_o, n_v, nq = no[hr], len(sym.vir[hr]), len(sym.orbs[hr ^ y])
                if not (n_o + n_v) * nq:
                    continue
                c = hr ^ hx
                if hr ^ hS in self.HP:                       # the satellites (r, S) are rows and q the columns
                    src = sym.rows[hr ^ hS]
                    out = self._slab(self.HP[hr ^ hS][:, src.n:], src.slabs[hr], nq)
                    if n_o:
                        self._add(out[:, :n_o], times(vb[hr], tables.kap_v[hS][c], m, nq))
                        self._add(out[:, :n_o], self._sat(Dp, tables.K_o[y][hr], two, hS, 0, tables.kapt_oq[y][hr],
                                                          (z, m, n_o, nq)))
                    if n_v:
                        self._add(out[:, n_o:], -times(ubT[hr], tables.kapt_o[hS][c], m, nq))
                        self._add(out[:, n_o:], self._sat(Dm, tables.K_v[y][hr], two, hS, 1, tables.kap_vq[y][hr],
                                                          (z, m, n_v, nq)))
                if hr ^ y in self.PQ:                        # the orbitals u are rows and the satellites columns
                    dst = sym.rows[hr ^ hS]
                    out = self._slab(self.PQ[hr ^ y], dst.slabs[hr], nq)
                    if n_o:
                        self._add(out[:, :n_o], times(ub[hr], tables.tS_v[hS][c], m, nq))
                        self._add(out[:, :n_o], self._sat(Dm, tables.J_o[y][hr], two, hS, 2, tables.tS_oq[y][hr],
                                                          (z, m, n_o, nq)))
                    if n_v:
                        self._add(out[:, n_o:], -times(vbT[hr], tables.tS_o[hS][c], m, nq))
                        self._add(out[:, n_o:], self._sat(Dp, tables.J_v[y][hr], two, hS, 3, tables.tS_vq[y][hr],
                                                          (z, m, n_v, nq)))

    # ------------------------------------------------------------------ the real and imaginary parts of the ends
    def _split(self, A):
        """A (k, ...) with its real parts and then its imaginary parts as 2 k real ends (_two), else A."""
        if not self._two:
            return A
        return _join([A.real, A.imag if np.iscomplexobj(A) else np.zeros_like(A)])

    def _joined(self, A):
        """_split's inverse."""
        return A[:self.k] + 1j * A[self.k:] if self._two else A

    def _add(self, out, A):
        """out += A, with A over the split ends."""
        if self._two:
            out.real += A[:self.k]
            out.imag += A[self.k:]
        else:
            out += A

    @staticmethod
    def _slab(block, slab, nq):
        """The slab's rows of block (ends, satellites, nq) as a view (ends, r, S, nq)."""
        return block[:, slab.start:slab.stop].reshape(len(block), slab.nr, slab.m, nq)

    @staticmethod
    def _sat(D, table, two, hS, j, field, shape):
        """The densities D (z m, pairs) through the table (pairs, r q), plus the two-boson term j through the field
        (V, r q), as (z, r, S, q)."""
        out = D @ table
        if hS in two:
            out += two[hS][j] @ field
        return out.reshape(shape).transpose(0, 2, 1, 3)

    # ------------------------------------------------------------------------------------------ products
    def left(self, h, L, ends=slice(None)):
        """H^T L (ends, rows of h ^ hx, a), the transposes of the rows L_i^T H, for the vectors L (rows of h, a) as
        columns and the ends of the slice `ends`."""
        sym, hx = self.sym, self.hx
        src, dst = sym.rows[h], sym.rows[h ^ hx]
        L, HP, PQ, W = np.ascontiguousarray(L), self.HP[h][ends], self.PQ[h][ends], self.W[ends]
        k, a, LQ = len(HP), L.shape[1], L[src.n:]
        out = np.empty((k, dst.size, a), dtype=np.result_type(L, HP, self.boson[0][0]))
        out[:, :dst.n] = product(HP.transpose(0, 2, 1), L)
        out[:, dst.n:] = product(PQ, L[:src.n])
        for s in src.slabs.values():
            X, line, boson = LQ[s.start:s.stop], dst.slabs.get(s.hr ^ hx), dst.slabs.get(s.hr)
            if line is not None:
                # W between two occupied or two virtual orbitals r and r', at one excitation S
                view = self._slab(out[:, dst.n:], line, a)
                Wrr = sym.all[hx].part(W, s.hr)                                         # (x, r, r')
                for r, r2 in s.sides(line):
                    view[:, r2] += product(Wrr[:, r, r2].transpose(0, 2, 1), X.reshape(s.nr, s.m * a)[r]).reshape(
                        k, r2.stop - r2.start, s.m, a)
            if boson is not None:
                # one matrix a side between the excitations of hS and hS ^ hx, at one orbital r
                view = self._slab(out[:, dst.n:], boson, a)
                for side, (r, _) in zip((0, 1), s.sides(s)):
                    B = self.boson[side][s.hS][ends].transpose(0, 2, 1)
                    view[:, r] += product(B[:, None], X.reshape(s.nr, s.m, a)[r])
        return out

    def right(self, h, R, ends=slice(None)):
        """H R (ends, rows of h, b) for the vectors R (rows of h ^ hx, b) as columns and the ends of the slice
        `ends`."""
        sym, hx = self.sym, self.hx
        src, dst = sym.rows[h], sym.rows[h ^ hx]
        R, HP, PQ, W = np.ascontiguousarray(R), self.HP[h][ends], self.PQ[h][ends], self.W[ends]
        k, b, RQ = len(HP), R.shape[1], R[dst.n:]
        out = np.empty((k, src.size, b), dtype=np.result_type(R, HP, self.boson[0][0]))
        out[...] = product(HP, R[:dst.n])
        out[:, :src.n] += product(PQ.transpose(0, 2, 1), RQ)
        for s in src.slabs.values():
            view, line, boson = self._slab(out[:, src.n:], s, b), dst.slabs.get(s.hr ^ hx), dst.slabs.get(s.hr)
            if line is not None:
                X, Wrr = RQ[line.start:line.stop].reshape(line.nr, s.m * b), sym.all[hx].part(W, s.hr)
                for r, r2 in s.sides(line):
                    view[:, r] += product(Wrr[:, r, r2], X[r2]).reshape(k, r.stop - r.start, s.m, b)
            if boson is not None:
                X = RQ[boson.start:boson.stop].reshape(boson.nr, boson.m, b)
                for side, (r, _) in zip((0, 1), s.sides(s)):
                    view[:, r] += product(self.boson[side][s.hS][ends][:, None], X[r])
        return out

    def dense(self):
        """H (k, N1, N1) on the rows of the cycle, the orbitals first and the satellites k = r n_S + S after them (a
        check against Blocks.dense)."""
        sym = self.sym
        N1 = sym.n * (1 + sym.nS)
        out = np.zeros((self.k, N1, N1), dtype=complex)
        for h in self.rows:
            src, dst = sym.rows[h], sym.rows[h ^ self.hx]
            i, j = (np.concatenate([r.orbs, sym.n + r.sat]) for r in (src, dst))
            out[np.ix_(np.arange(self.k), i, j)] = self.right(h, np.eye(dst.size))
        return out
