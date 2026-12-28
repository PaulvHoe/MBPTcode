"""SG-I/L's cycle 2 with the occupied poles of G^(1) alone, without the eigenproblem of cycle 1's upfolded matrix
(2026-12-28). The symbols are those of `sg_il_cycle2`'s docstring.

One irrep's block of the upfolded matrix, H1 = [[e, B], [A, D]], couples the n orbitals of the irrep (levels e, and from
a static start the matrix diag(e) + shift, `start.Start`) to its satellites D_k. SGILCycle2 diagonalizes all of it,
which takes about 25 N^3 operations and 2 N^2 numbers for its N rows and sets the largest molecule. Route C
(`sg_gw_cycle2.SGGWContour`) sums over all poles of G^(1) by resolvents and needs the vectors of few of them: SG-I/L the
occupied poles between the point z and the chemical potential mu and those beside z, SG-Gamma/W's chi^(2) all occupied
ones (`SGILCycle2.chi_at`). OccupiedCycle finds these from the projector on the poles left of a vertical line,

    P(x) = 1/2 + 1/2pi int dnu (x + i nu - H1)^-1 = sum_(Re E_m < x) R_m L_m^T,

whose integral converges as fast as route C's, since the line meets no pole. In the resolvent only one n x n matrix has
to be inverted at each frequency,

    (z - H1)^-1 = [0, 0; 0, (z - D)^-1] + [1; (z - D)^-1 A] G^(1)(z) [1, B (z - D)^-1],
    G^(1)(z) = [z - e - B (z - D)^-1 A]^-1,

so P(x) is the step function of the satellites plus one product of rank n for each frequency.

The poles between two lines x0 < mu, P = P(mu) - P(x0), or all occupied ones, P = P(mu). Let O be the rows whose
zeroth-order energy (e_p of an orbital, D_k of a satellite) lies between the lines. The trace of P counts the poles
there. Where it equals the number m of the rows O, the columns P[:, O] span the poles' right eigenvectors and the rows
P[O, :] the left ones, and with

    (H1 P)[O, O] x = E P[O, O] x,   X the matrix of the m vectors x,
    R = P[:, O] X,   L^T = (P[O, O] X)^-1 P[O, :]

the m x m problem gives the poles E with L^T R = 1, exactly but for the quadrature and rounding. Where the trace is
another number or none (a pole on the line), a pole has crossed the line on its way from its zeroth-order energy, and
another line in another gap of these energies is taken. At mu no pole crosses unless the start is close to an
instability, and that raises ValueError.

What G^(1)'s density needs, the sum over all occupied poles, is P(mu) on the orbitals itself, whichever poles are held.

Cost. With m poles held of N, 8 N m n operations for each of about 100 frequencies a line, 25 m^3 for the small
problem and 2 N m numbers. All of it runs over forked workers (the cost note's lever L2). The largest irrep of CH2O in
aug-cc-pVQZ has 96,366 rows and 2,483 occupied poles, all four together 366,250 and 8,790 (13 GB of vectors)."""
from dataclasses import dataclass, field

import numpy as np

from src.Base.numerics.constants import (CLOSED_FORMS_CD_NEAR, CLOSED_FORMS_COUNT_TOL, CLOSED_FORMS_CUT_REACH,
                                         CLOSED_FORMS_DARK_TOL, CLOSED_FORMS_REAL_TOL, CLOSED_FORMS_VECTORS_TOL)
from src.SingleReference.HedinCycles.closed_forms.point_group import IrrepPoles, product
from src.SingleReference.HedinCycles.closed_forms.sg_gw_cycle2 import imaginary_grid
from src.SingleReference.HedinCycles.closed_forms.sg_il_cycle2 import (SGILCycle2, each_task, forking, gap_check,
                                                                       task_array)


@dataclass
class _Line:
    """A vertical line through the real point x in one irrep's block, with the frequencies z = x +- i nu and the weights
    w of its integral, G^(1)(z) on the block's orbitals (z, n, n), and at each z the trace of (z - H1)^-1 less that of
    (z - D)^-1 over the satellites."""
    x: float
    z: np.ndarray
    w: np.ndarray
    green: np.ndarray = field(default=None, repr=False)
    trace: np.ndarray = field(default=None, repr=False)


class _Block:
    """One irrep's block H1 = [[e, B], [A, D]] of the cycle il, y its zeroth-order energies (the start's levels e, also
    beside a shift, since they say how many poles are occupied, then the satellites D) and real whether it is a real
    matrix."""

    def __init__(self, il, h):
        row = il.sym.rows[h]
        self.h, self.n, self.size = h, row.n, row.size
        self.e, self.D = il.e[row.orbs], il.D[row.sat]
        self.B, self.A = il.Cb[np.ix_(row.orbs, row.sat)], il.C[np.ix_(row.sat, row.orbs)]
        self.shift = il.shift_on(h)
        self.y = np.concatenate([self.e, self.D.real])
        self.real = not any(np.iscomplexobj(x) for x in (self.B, self.A, self.D))
        self.kind = float if self.real else complex

    def line(self, x, hi):
        """The line through x, its frequencies those of route C's grid up to hi, resolved down to a tenth of the
        distance of the nearest zeroth-order energy. A real H1 has its two halves complex conjugate, so that the
        integral is the real part of the upper one."""
        near = min(CLOSED_FORMS_CD_NEAR, 0.1 * np.abs(self.y - x).min())
        nu, wt = imaginary_grid(near / 4, hi)
        if self.real:
            return _Line(x, x + 1j * nu, wt / np.pi)
        return _Line(x, np.concatenate([x + 1j * nu, x - 1j * nu]), np.concatenate([wt, wt]) / (2 * np.pi))

    def green(self, z):
        """(G^(1)(z), trace) at one frequency (_Line)."""
        q = 1.0 / (z - self.D)
        M = np.diag(z - self.e) - product(self.B * q, self.A)
        G = np.linalg.inv(M if self.shift is None else M - self.shift)
        return G, np.trace(G) + np.sum(G.T * product(self.B * q ** 2, self.A))

    def count(self, line):
        """The number of poles left of the line, the trace of its projector, an integer but for the quadrature."""
        return 0.5 * self.n + np.count_nonzero(self.D.real < line.x) + np.sum(line.w * line.trace).real

    def density(self, line):
        """The line's projector on the orbitals (n, n), sum_m R_m L_m^T over the poles left of it."""
        rho = np.tensordot(line.w, line.green, 1)
        return 0.5 * np.eye(self.n) + (rho.real if self.real else rho)

    def legs(self, z, rows):
        """[1; (z - D)^-1 A] (rows, n) and [1, B (z - D)^-1] (n, rows) on the given rows of the block."""
        orb = rows < self.n
        k, at = rows[~orb] - self.n, np.flatnonzero(orb)
        q = 1.0 / (z - self.D[k])
        right, left = np.zeros((len(rows), self.n), complex), np.zeros((self.n, len(rows)), complex)
        right[at, rows[at]] = left[rows[at], at] = 1.0
        right[~orb], left[:, ~orb] = q[:, None] * self.A[k], self.B[:, k] * q
        return right, left

    def times(self, a, b):
        """a @ b summed over the frequencies of the lists a and b, for a real H1 the real part of it."""
        a, b = np.concatenate(a, axis=1), np.concatenate(b)
        return np.concatenate([a.real, -a.imag], axis=1) @ np.concatenate([b.real, b.imag]) if self.real else a @ b

    def on_orbitals(self, x):
        """H1's block between the orbitals times x (n, k)."""
        out = self.e[:, None] * x
        return out if self.shift is None else out + self.shift @ x

    def apply(self, x):
        """H1 x for the columns x (rows, k)."""
        n, D = self.n, self.D[:, None]
        return np.concatenate([self.on_orbitals(x[:n]) + self.B @ x[n:], self.A @ x[:n] + D * x[n:]])

    def apply_transposed(self, x):
        """H1^T x for the columns x (rows, k)."""
        n, D = self.n, self.D[:, None]
        return np.concatenate([self.on_orbitals(x[:n]) + self.A.T @ x[n:], self.B.T @ x[:n] + D * x[n:]])


def _scaled(E, first, v):
    """The columns v (m, k) times the poles E, where the two columns that a conjugate pair of a real H1 has in place of
    its vectors, their real and imaginary parts at `first` and the place after it, are turned into each other
    (IrrepPoles.solve)."""
    if not len(first):
        return E[:, None] * v
    out, g = E.real[:, None] * v, E.imag[first, None]
    out[first] += g * v[first + 1]
    out[first + 1] -= g * v[first]
    return out


class OccupiedCycle(SGILCycle2):
    """SG-I/L's cycle 2 from an (HF) or a static Start with the occupied poles of G^(1) alone (module docstring), for
    route C.

    floor: the energy (Ha) down to which the poles are held. In each irrep they reach down to a line at or below it, in
    the widest gap of the zeroth-order energies within CLOSED_FORMS_CUT_REACH whose count of poles is right, or down to
    the lowest pole where there is no such gap. The highest zeroth-order energy below mu is never cut off, and every
    irrep with an orbital a has one, that of a hole i with the excitation i -> a. By default all occupied poles are
    held, which SG-Gamma/W's density response needs.

    held_from (Ha) is the highest of these lines, -inf with all occupied poles held. The attributes of the poles (poles,
    E, f, bright, pole_irrep, pole_col and n_complex) are SGILCycle2's for the poles held. The dark satellites of an
    irrep without orbitals, which couple to nothing, are left out. counts holds, for each irrep with orbitals, the
    number of occupied poles, how many are held and the largest defect of their vectors (`_defect`). What sums over all
    poles, as the pole lists do, raises NotImplementedError. Route C on this cycle is OccupiedContour, and SGGWContour,
    which needs all poles, refuses it."""

    #: rows of the vectors taken together in one task, and frequencies in one matrix product
    ROWS, TOGETHER = 512, 8
    #: lines tried below the floor in each irrep
    CUTS = 4

    def __init__(self, start, coupling=1.0, workers=1, floor=-np.inf):
        self.floor = float(floor)
        super().__init__(start, coupling, workers)

    def _cuts(self, block):
        """The lines to try below the floor, one in each of the CUTS widest gaps of the block's zeroth-order energies
        there, the widest first: at the gap's middle, or at the floor where that is lower."""
        y = np.sort(block.y[block.y < self.mu])
        if not len(y) or y[0] >= self.floor:
            return []
        x = np.minimum((y[:-1] + y[1:]) / 2, self.floor)
        room = np.minimum(x - y[:-1], y[1:] - x)
        some = np.flatnonzero((room > 0) & (x > self.floor - CLOSED_FORMS_CUT_REACH))
        return [float(x[i]) for i in some[np.argsort(-room[some], kind='stable')][:self.CUTS]]

    def _solve_irreps(self):
        """The poles held by irrep (point_group.IrrepPoles) and the list of all of them in the order of Re E, as
        SGILCycle2._solve_irreps leaves them, with G^(1)'s density on the orbitals from the line at mu."""
        blocks = [_Block(self, h) for h in self.sym.coupled]
        forked = forking(self.workers, 2)
        lines = self._lines(blocks, forked)
        self._rho = {b.h: b.density(at_mu) for b, (at_mu, _) in zip(blocks, lines)}
        self.held_from = max((cut.x for _, cut in lines if cut is not None), default=-np.inf)
        rows = [np.flatnonzero((b.y < self.mu) & (b.y > (-np.inf if cut is None else cut.x)))
                for b, (_, cut) in zip(blocks, lines)]
        cols, lefts = self._projected(blocks, lines, rows, forked)
        solved = self._small(blocks, rows, cols, lefts, forked)
        defects = self._vectors(blocks, cols, lefts, solved, forked)
        self.poles, self.counts = [None] * self.sym.g, {}
        for b, O, R, LT, (E, _, _, runs), defect in zip(blocks, rows, cols, lefts, solved, defects):
            self.poles[b.h] = IrrepPoles(b.h, np.array(E), R, LT, runs, b.n, self.mu)
            self.counts[b.h] = int(np.count_nonzero(b.y < self.mu)), len(O), float(defect)
        found = [np.zeros(0) if x is None else x.E for x in self.poles]
        E = np.concatenate(found)
        order = np.argsort(E.real, kind='stable')
        place = np.empty(len(E), dtype=int)
        place[order] = np.arange(len(E))
        self.E = E[order]
        gap_check(self.E.real - self.mu, 'a pole of G^(1) at the chemical potential')
        self.n_complex = int(np.sum(np.abs(self.E.imag) > CLOSED_FORMS_REAL_TOL))
        self.f = np.ones(len(E))
        self.bright = np.zeros(len(E), dtype=bool)
        self.pole_irrep = np.repeat(np.arange(self.sym.g), [len(x) for x in found])[order]
        self.pole_col = np.concatenate([np.arange(len(x)) for x in found])[order]
        self._places = np.split(place, np.cumsum([len(x) for x in found])[:-1])
        for x, at in zip(self.poles, self._places):
            if x is not None:
                x.at = at
                self.bright[at] = x.bright

    def _lines(self, blocks, forked):
        """For each block its line at mu and the one that its poles are held down to, None for all occupied poles. The
        poles left of every line are counted first, and a line counts only where the number is that of the zeroth-order
        energies left of it."""
        hi = 4.0 * max(np.ptp(np.concatenate([self.e, self.D.real])), 2.0 * self.Om.real.max())
        lines = [[b.line(x, hi) for x in [self.mu] + self._cuts(b)] for b in blocks]
        for b, some in zip(blocks, lines):
            for line in some:
                line.green = task_array(forked, (len(line.z), b.n, b.n))
                line.trace = task_array(forked, len(line.z))
        tasks = [(b, line, i) for b, some in zip(blocks, lines) for line in some for i in range(len(line.z))]

        def green(k):
            b, line, i = tasks[k]
            line.green[i], line.trace[i] = b.green(line.z[i])
        each_task(green, len(tasks), self.workers, turns=True,
                  name=lambda k: f'G^(1) of the irrep {tasks[k][0].h} at {tasks[k][1].z[tasks[k][2]]:.6g}')
        out = []
        for b, (at_mu, *cuts) in zip(blocks, lines):
            off = [abs(b.count(line) - np.count_nonzero(b.y < line.x)) for line in (at_mu, *cuts)]
            if not off[0] < CLOSED_FORMS_COUNT_TOL:
                raise ValueError(f'irrep {b.h}: {b.count(at_mu):.6f} poles of G^(1) below the chemical potential '
                                 f'against {np.count_nonzero(b.y < self.mu)} zeroth-order energies')
            right = [line for line, x in zip(cuts, off[1:]) if x < CLOSED_FORMS_COUNT_TOL]
            out.append((at_mu, right[0] if right else None))
        return out

    def _tasks(self, blocks):
        """The tasks of the stages that go over the vectors' rows, (the block's place, a slice of ROWS rows)."""
        return [(i, slice(j, min(j + self.ROWS, b.size))) for i, b in enumerate(blocks)
                for j in range(0, b.size, self.ROWS)]

    def _projected(self, blocks, lines, rows, forked):
        """The columns P[:, O] (rows, m) and the rows P[O, :] (m, rows) of each block's projector, O = rows[i]."""
        cols = [task_array(forked, (b.size, len(O)), b.kind) for b, O in zip(blocks, rows)]
        lefts = [task_array(forked, (len(O), b.size), b.kind) for b, O in zip(blocks, rows)]
        tasks = self._tasks(blocks)

        def part(k):
            i, at = tasks[k]
            b, O, here, (at_mu, cut) = blocks[i], rows[i], np.arange(at.start, at.stop), lines[i]
            points = [(line.z[j], sign * line.w[j], line.green[j]) for line, sign in ((at_mu, 1.0), (cut, -1.0))
                      if line is not None for j in range(len(line.z))]
            for some in (points[j:j + self.TOGETHER] for j in range(0, len(points), self.TOGETHER)):
                a, a_O, c_O, c = [], [], [], []
                for z, w, G in some:
                    (right, left), (right_O, left_O) = b.legs(z, here), b.legs(z, O)
                    a.append(w * (right @ G))
                    a_O.append(left_O)
                    c_O.append(right_O)
                    c.append(w * (G @ left))
                cols[i][at] += b.times(a, a_O)
                lefts[i][:, at] += b.times(c_O, c)
        each_task(part, len(tasks), self.workers, turns=True,
                  name=lambda k: f'the projector of the irrep {blocks[tasks[k][0]].h}, rows from {tasks[k][1].start}')
        for b, O, C, L, (_, cut) in zip(blocks, rows, cols, lefts, lines):
            step, at = np.where(O < b.n, 0.5 if cut is None else 0.0, 1.0), np.arange(len(O))
            C[O, at] += step
            L[at, O] += step
        return cols, lefts

    def _small(self, blocks, rows, cols, lefts, forked):
        """The small problem of each block: (E, X, (P[O, O] X)^-1, runs), the poles in the order of IrrepPoles and runs
        as IrrepPoles.solve gives it."""
        out = [(task_array(forked, m), task_array(forked, (m, m), b.kind), task_array(forked, (m, m), b.kind),
                task_array(forked, (2, m), int)) for b, m in zip(blocks, map(len, rows))]

        def solve(i):
            b, O, C, L = blocks[i], rows[i], cols[i], lefts[i]
            n, S, orb = b.n, C[O], O < b.n
            HP = np.empty(S.shape, dtype=S.dtype)                               # (H1 P)[O, O]
            HP[orb] = b.on_orbitals(C[:n])[O[orb]] + b.B[O[orb]] @ C[n:]
            HP[~orb] = b.D[O[~orb] - n, None] * C[O[~orb]] + b.A[O[~orb] - n] @ C[:n]
            E, X = np.linalg.eig(np.linalg.solve(S, HP))
            first = np.zeros(0, dtype=int)
            if np.iscomplexobj(X) and b.real:                                   # the pairs as in IrrepPoles.solve
                first = np.flatnonzero(E.imag > 0)
                V = np.array(X.real)
                V[:, first + 1] = X.imag[:, first]
                X = V
            Y = np.linalg.inv(S @ X)
            Rn, Ln = C[:n] @ X, Y @ L[:, :n]
            right, left = np.abs(Rn).max(axis=0), np.abs(Ln).max(axis=1)
            if len(first):
                right[first] = right[first + 1] = np.hypot(Rn[:, first], Rn[:, first + 1]).max(axis=0)
                left[first] = left[first + 1] = np.hypot(Ln[first], Ln[first + 1]).max(axis=1) / 2
            bright = right > CLOSED_FORMS_DARK_TOL * right.max()
            run = np.where(bright | (left > CLOSED_FORMS_DARK_TOL * left.max()), 0, 2)
            order = np.lexsort((E.real, run))
            for x, new in zip(out[i], (E[order], X[:, order], Y[order], np.stack([run, bright])[:, order])):
                x[...] = new
        each_task(solve, len(blocks), self.workers, name=lambda i: f'the occupied poles of the irrep {blocks[i].h}')
        return out

    def _vectors(self, blocks, cols, lefts, solved, forked):
        """Turn P[:, O] into R and P[O, :] into L^T, in place, and return each block's defect, which raises ValueError
        above CLOSED_FORMS_VECTORS_TOL."""
        tasks = self._tasks(blocks)

        def part(k):
            i, at = tasks[k]
            _, X, Y, _ = solved[i]
            cols[i][at] = cols[i][at] @ X
            lefts[i][:, at] = Y @ lefts[i][:, at]
        each_task(part, len(tasks), self.workers, turns=True,
                  name=lambda k: f'the vectors of the irrep {blocks[tasks[k][0]].h}, rows from {tasks[k][1].start}')
        defects = task_array(forked, len(blocks), float)

        def check(i):
            defects[i] = self._defect(blocks[i], solved[i][0], cols[i], lefts[i])
        each_task(check, len(blocks), self.workers, name=lambda i: f'the check of the irrep {blocks[i].h}')
        for b, defect in zip(blocks, defects):
            if not defect < CLOSED_FORMS_VECTORS_TOL:
                raise ValueError(f'irrep {b.h}: the vectors of the occupied poles miss H1 R = R E, L^T H1 = E L^T or '
                                 f'L^T R = 1 by {defect:.1e}')
        return defects

    @staticmethod
    def _defect(block, E, R, LT, vectors=2):
        """The largest element of H1 R v - R E v, H1^T L v - L E v (Ha) and L^T R v - v for random vectors v of elements
        +-1, which show an error of any pole and of any row at the cost of a few products with one vector."""
        v = np.random.default_rng(7).choice([-1.0, 1.0], size=(len(E), vectors))
        first = np.flatnonzero(E.imag > 0) if block.real else np.zeros(0, dtype=int)
        Rv, Lv = R @ v, LT.T @ v
        off = (block.apply(Rv) - R @ _scaled(E, first, v),
               block.apply_transposed(Lv) - LT.T @ _scaled(E.conj() if block.real else E, first, v), LT @ Rv - v)
        return max(np.abs(x).max() for x in off)

    def density1(self, hermitian=True):
        """G^(1)'s density at T = 0 as SGILCycle2.density1 gives it, from the projector at mu, whichever poles are
        held."""
        rho = np.zeros((self.n, self.n), dtype=np.result_type(*self._rho.values()))
        for h, part in self._rho.items():
            rho[np.ix_(self.sym.orbs[h], self.sym.orbs[h])] = part
        return 0.5 * (rho + rho.T) if hermitian else rho

    def chi_at(self, w, irreps=None):
        """chi^(2)(w) as SGILCycle2.chi_at, which needs all occupied poles."""
        if self.held_from > -np.inf:
            raise NotImplementedError(f'chi^(2) needs all occupied poles of G^(1), and those below {self.held_from:.3f}'
                                      ' Ha are not held (floor)')
        return super().chi_at(w, irreps)

    def sigma_poles(self, p, lo, hi):
        """The real parts of the poles of (Sigma^(2)_c)_pp between lo and hi, held_from <= lo and hi <= mu, ascending:
        E_m - Omega_S and E_m - (Omega_V + Omega_T) of the occupied poles that reach the orbitals and the satellites
        D_k, by the irreps that couple to p (SGILCycle2.sigma_c_diagonal), without their residues."""
        if not (self.held_from <= lo and hi <= self.mu):
            raise ValueError(f'the poles are known from {self.held_from:.3f} to {self.mu:.3f} Ha')
        sym, Om, hp = self.sym, self.Om.real, int(self.sym.orb[p])
        found = [self._satellites(p)[0].real]
        for hm in sym.coupled:
            x, hx = self.poles[hm], hm ^ hp
            sums = [Om[sym.excs[hx]]] + [np.add.outer(Om[sym.excs[hT]], Om[sym.excs[hT ^ hx]]).ravel()
                                         for hT in range(sym.g) if hT <= hT ^ hx]
            sums, E = np.sort(np.concatenate(sums)), x.E.real[x.occupied][x.bright[x.occupied]]
            ends = np.searchsorted(sums, E - hi, side='right'), np.searchsorted(sums, E - lo, side='left')
            found += [e - sums[i:j] for e, i, j in zip(E, *ends)]
        z = np.sort(np.concatenate(found))
        return z[(z > lo) & (z < hi)]

    def _whole(self, name):
        raise NotImplementedError('OccupiedCycle holds the occupied poles of G^(1) alone, not all of its eigenvectors')

    def _pole_sets(self, hm, neg):
        raise NotImplementedError('OccupiedCycle holds the occupied poles of G^(1) alone, and a pole list of the '
                                  'self-energy takes all of them (SGILCycle2)')
