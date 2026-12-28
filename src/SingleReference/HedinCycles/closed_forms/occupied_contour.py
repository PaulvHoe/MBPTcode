"""Route C on the occupied poles of G^(1) alone (`occupied_poles.OccupiedCycle`, 2026-12-28): SG-I/L's and SG-Gamma/W's
diagonal self-energy elements and quasiparticles below the chemical potential mu, and the passes over the imaginary
nodes shared between computers. Symbols as in `sg_il_cycle2`'s and `sg_gw_cycle2`'s docstrings.

What the empty poles are needed for. Route C (`SGGWContour`) sums over all poles E_m of G^(1) at the nodes i nu by
resolvents, which take no eigenvector, and names single poles in two places. It subtracts those that lie between the
point z and mu or beside z (`subtracted`), and its pass around a point (`_window`) takes the poles of the integrand at
E_m -+ i nu out of what it interpolates. Every empty pole lies above mu. So a point z below mu needs none of them in the
first place as long as it keeps its distance from mu, `near` (CLOSED_FORMS_CD_NEAR) and CLOSED_FORMS_CD_NEAR_RATIO
times |Im z|. In the second the poles left out must lie outside the window of half width half about mid, whose
polynomial misses them by about rho^-CLOSED_FORMS_SCAN_DEGREE, rho = d + sqrt(d^2 - 1) at the distance d half. The half
width is therefore at most (mu - mid) / CLOSED_FORMS_CD_WINDOW_ROOM here, for which the known poles suffice. With the
base class's fixed width the lowest empty level of a small gap can lie inside: without its pole Li2's highest level in
6-31+G* is off by 7 meV and Na2's in 3-21G by 26 meV. The same bounds hold against the line down to which the poles are
held (held_from).

SG-I/L's quasiparticle without a pole list. The rule is SGILCycle2.quasiparticle's: of the roots w of F(w) = 0 with

    F(w) = w - level - (Sigma^(2)_c)_pp(w),   level = e_p + (Sigma_HF[G^(1)] - Sigma_HF[G^(0)])_pp,   Z = 1 / F'(w),

the one nearest the level among those with Z from QP_WINDOW_Z_MIN to CLOSED_FORMS_Z_MAX (good roots). One evaluation of
route C gives F and F' at a point. Newton's method from cycle 1's quasiparticle gives a root, and the search
(`_LevelSearch`) then shows whether a good one lies nearer the level. It takes F and F' at points
CLOSED_FORMS_ROOT_STEP apart on both sides of the level, out to the distance of the root found, each moved to the middle
of the widest gap close by between the poles s_j of Sigma^(2)_pp, whose places (not their residues r_j) the occupied
poles give (`OccupiedCycle.sigma_poles`). Let w be a good root between two neighbouring points a < b, l = b - a and d_a
the distance of a from the nearest pole. With c_j = r_j / (w - s_j)^2, whose sum is 1 / Z - 1 <= 1,

    F(a) = (a - w) [1 + sum_j c_j (w - s_j) / (a - s_j)],   F'(a) = 1 + sum_j c_j (w - s_j)^2 / (a - s_j)^2,

so that for positive residues

    |F(a)| <= l (2 + l / d_a),   F'(a) <= 1 + (1 + l / d_a)^2,   and the same at b,                              (1)

and the residues of the poles between a and b add up to at most l^2 / 16 times

    q = F'(a) + F'(b) - 2 [F(b) - F(a)] / l.                                                                      (2)

These hold for positive residues. Sigma^(2) also has negative ones, many of them beside a positive one of nearly their
size (0.07 and -0.07 Ha^2, 4 mHa apart, 0.2 Ha below N2's second valence level in 6-31G), and F can then fall between
two points at which it rises. So the search leaves room in (1) and takes nothing else from the signs. A pair of points
- holds no good root where F or F' exceeds its bound (1) by more than CLOSED_FORMS_ROOT_FAR times at both ends,
- is read from its two ends where no pole lies between them or |q| is below CLOSED_FORMS_ROOT_SMOOTH. The cubic with
  these values and slopes at a and b has slopes between min(F'(a), F'(b)) - (3/4) |q| and max(F'(a), F'(b)) + (3/4) |q|.
  Where the upper bound is below 1 / CLOSED_FORMS_Z_MAX the pair holds no good root, except beside a pole of little
  weight close to a zero of F. By (2) that takes |F| below about l (|q| / 8)^(1/2), so a pair with a pole between its
  points also has to keep |F| above twice that, with one sign. Where the lower bound is above zero F rises, and the
  pair holds a good root only for F(a) < 0 < F(b), which Newton's method then finds,
- is halved otherwise, and one shorter than CLOSED_FORMS_ROOT_LEAST that is still undecided counts as open.
A good root found divides its pair, and without one the search goes on outward to its limits. The record of a search
says how many pairs stayed open and what stretch was covered, and so whether the root is certain to be the nearest good
one. That is measured and no proof, since large terms of both signs can cancel by chance. Of 83,000 random sums of
poles one answer called certain was wrong, of 22,000 sums built to mislead the search none, and of 3,700 searches on
the exact pole lists of eight molecules in 6-31G, from moved levels, none.

Several computers. A pass over the nodes is a sum over about 90 independent frequencies and most of the cost of an
SG-I/L row. `RowFiles` lets one process on each computer take its share of them and exchange the results through files
in a folder that all of them see, without MPI. Each process builds the same cycle from the same Start. What is exchanged
are numbers per frequency and point, in which signs and the mixing of degenerate states cancel, so that computers whose
processors round differently can share a pass. Where rounding could still decide something, the middle of the window and
the poles that it takes out, process 0 decides for all. Each row carries its frequency, its points and the trace of the
re-screening, and rows of another calculation are refused."""
import os
import tempfile
import time

import numpy as np
from numpy.polynomial.chebyshev import chebinterpolate, chebpts1

from src.Base.numerics.constants import (CLOSED_FORMS_CD_NEAR, CLOSED_FORMS_CD_NEAR_RATIO, CLOSED_FORMS_CD_NEWTON_STEP,
                                         CLOSED_FORMS_CD_WINDOW, CLOSED_FORMS_CD_WINDOW_ROOM, CLOSED_FORMS_COUNT_TOL,
                                         CLOSED_FORMS_ROOT_FAR, CLOSED_FORMS_ROOT_LEAST, CLOSED_FORMS_ROOT_POINTS,
                                         CLOSED_FORMS_ROOT_SMOOTH, CLOSED_FORMS_ROOT_STEP,
                                         CLOSED_FORMS_SCAN_DEGREE, CLOSED_FORMS_Z_MAX, QP_WINDOW_Z_MIN)
from src.SingleReference.HedinCycles.closed_forms.occupied_poles import OccupiedCycle
from src.SingleReference.HedinCycles.closed_forms.realaxis import Root
from src.SingleReference.HedinCycles.closed_forms.sg_gw_cycle2 import GridPart, SGGWContour, newton_root
from src.SingleReference.HedinCycles.closed_forms.sg_il_cycle2 import each_task


class RowFiles:
    """The rows of an array computed by `size` processes, usually one on each of as many computers, through files in
    `folder`, which all of them see: process `rank` computes the rows rank, rank + size, and so on, writes each to a
    file of its own as soon as it has it, and reads the others' as they come (looking every `wait` seconds). A row
    whose file is there is not computed again, so a run that was stopped goes on where it was. All processes must ask
    for the same arrays, each by its name. A folder belongs to one calculation and to one version of the code: a file
    does not know by which formulas its row was made."""

    def __init__(self, folder, rank=0, size=1, wait=2.0):
        self.folder, self.rank, self.size, self.wait = folder, rank, size, wait
        os.makedirs(folder, exist_ok=True)

    @staticmethod
    def wait_for(path, wait=2.0):
        """Return path once that file is there, looking every `wait` seconds. On a network disk (NFS) a computer can go
        on for a minute believing what it last saw in a folder. A file that is gone shows when it is opened, and one
        that is new once the computer has changed the folder itself. Hence the look by opening the file, and the empty
        file that is made and removed before each further look."""
        while True:
            try:
                with open(path, 'rb'):
                    return path
            except FileNotFoundError:
                time.sleep(wait)
                with tempfile.NamedTemporaryFile(dir=os.path.dirname(path), prefix='.look-'):
                    pass

    @staticmethod
    def write(path, x):
        """Save the array x at path, whole under that name or not there."""
        part = f'{path}.{os.uname().nodename}-{os.getpid()}'
        with open(part, 'wb') as file:
            np.save(file, x)
        os.replace(part, path)

    def agreed(self, name, make):
        """The array make() of the process 0, for a choice in which computers that round differently could differ."""
        path = os.path.join(self.folder, f'{name}.npy')
        if self.rank == 0 and not os.path.exists(path):
            self.write(path, make())
        return np.load(self.wait_for(path, self.wait))

    def __call__(self, name, count, row, workers=1):
        """The array of row(i), i = 0 to count - 1, one-dimensional arrays of one length. This process's rows run on
        `workers` forked processes, as many at a time, and what is left of them one after the other, each of which can
        then fork its own tasks."""
        paths = [os.path.join(self.folder, f'{name}-{i:04d}.npy') for i in range(count)]
        mine = [i for i in range(self.rank, count, self.size) if not os.path.exists(paths[i])]
        together = len(mine) // max(workers, 1) * workers

        def write(k):
            self.write(paths[mine[k]], row(mine[k]))
        each_task(write, together, workers, name=lambda k: f'{name}, row {mine[k]}', turns=True)
        for k in range(together, len(mine)):
            write(k)
        rows = [np.load(self.wait_for(path, self.wait)) for path in paths]
        if len({x.shape for x in rows}) > 1:
            raise ValueError(f'the rows {name} in {self.folder} have different lengths')
        return np.array(rows)


class OccupiedContour(SGGWContour):
    """SG-I/L's (rescreening='none') or SG-Gamma/W's cycle 2 by route C on the occupied poles of G^(1) alone, for points
    and quasiparticles below the chemical potential mu (module docstring).

    il is an OccupiedCycle, all of whose occupied poles must be held for 'resummed' and 'linear'. Points keep `near` and
    CLOSED_FORMS_CD_NEAR_RATIO |Im z| from mu and from il.held_from, and ValueError says so where one does not.

    files, None by default, is a RowFiles through which the passes over the nodes go. Several processes share the
    passes that all of them ask for in the same order while files says so (`window`), and a process that goes on alone
    takes a RowFiles of size one. The process 0 chooses the window and its poles for all of them. The rows carry their
    points and a number for the Coulomb factors and the re-screening (`_marks`), so that files of another molecule,
    factor cut or re-screening are refused. Files are named by the first point's real part to 1e-4 Ha, so single points
    off the axis that lie closer than that, as in a search for a complex root, go without files."""

    ALL_POLES, files = False, None

    def __init__(self, start, coupling=1.0, rescreening='resummed', near=CLOSED_FORMS_CD_NEAR, grid=None, workers=1,
                 floor=-np.inf):
        self._build(OccupiedCycle(start, coupling, workers, floor), rescreening, near, grid)

    def with_rescreening(self, rescreening):
        """Route C of the re-screening `rescreening` on the same cycle, grid and files, as SGGWContour's."""
        out = type(self).from_cycle(self.il, rescreening, self.near, (self.nu, self.wt), self.dchi_nodes)
        out.files = self.files
        return out

    def limits(self, height=0.0):
        """(lo, hi), the stretch of Re z on which every pole that a point z with |Im z| = height needs is held."""
        room = max(self.near, CLOSED_FORMS_CD_NEAR_RATIO * height)
        return self.il.held_from + room, self.il.mu - room

    def _held(self, z):
        lo, hi = self.limits(abs(z.imag))
        if not lo <= z.real <= hi:
            raise ValueError(f'the point {z:.6g} Ha needs poles of G^(1) that are not held, those below '
                             f'{self.il.held_from:.4f} or above {self.il.mu:.4f} Ha')

    def subtracted(self, z):
        """SGGWContour.subtracted at a point whose subtracted poles are all held."""
        self._held(complex(z))
        return super().subtracted(z)

    def level(self, p, hermitian=True):
        """e_p with the change of its Hartree-Fock self-energy on G^(1)'s density, from which the quasiparticle
        equation's correlation part counts."""
        return float(self.il.e[p]) + complex(self.il.sigma_hf_change(hermitian)[p, p]).real

    def window(self, p, mid=None):
        """Take the orbital's pass over the nodes around the real point mid, by default its level, unless it is there
        already. The points that it covers then cost no further one."""
        self._grid_part(p, complex(self.level(p) if mid is None else mid))

    def _window(self, p, mid):
        """SGGWContour._window with a half width that leaves the poles that are not held outside (module docstring). The
        window is moved up or down, by at most 0.4 % of it, and it is wider by that much, so that it covers
        CLOSED_FORMS_CD_WINDOW on both sides of mid, where a search for SG-I/L's root ends."""
        il = self.il
        self._held(complex(mid))
        half = min(CLOSED_FORMS_CD_WINDOW / 0.995, min(il.mu - mid, mid - il.held_from) / CLOSED_FORMS_CD_WINDOW_ROOM)
        dst, _, Dp, Cp = self._columns(p)
        t = half * chebpts1(CLOSED_FORMS_SCAN_DEGREE + 1)

        def choose():
            """The middle, the number of satellites near it, their places and, from the top of the list, whose lower end
            depends on the floor, those of the bright poles near it."""
            avoid = np.concatenate([Dp, il.E.real[il.bright]])
            m = max(mid + 1e-3 * half * np.arange(-4, 5), key=lambda m: np.abs(m + t[:, None] - avoid).min())
            ks = np.flatnonzero(np.abs(Dp - m) < 2 * half)
            ms = np.flatnonzero(il.bright & (np.abs(il.E.real - m) < 2 * half))
            return np.concatenate([[m, len(ks)], ks, ms - len(il.E)])
        m, count, *places = choose() if self.files is None else self._agreed(p, mid, choose)
        ks, ms = np.split(np.array(places, dtype=int), [int(count)])
        x, mid, ms = m + t, m, ms + len(il.E)
        unit = np.zeros((dst.size, len(ks)), dtype=Cp.dtype)
        unit[dst.n + ks, np.arange(len(ks))] = Cp[ks]
        s, r = self._nodes(p, np.concatenate([x, Dp[ks]]), np.concatenate([self._legs(p, x), unit], axis=1), ms)
        values = -self.wt @ s.real / np.pi
        at = (il.E[ms][None, :] - 1j * self.nu[:, None]).ravel()
        r = (-self.wt[:, None] / (2 * np.pi) * r).ravel()
        poles, residues = np.concatenate([at, at.conj(), Dp[ks]]), np.concatenate([r, r.conj(), values[len(x):]])
        rest = values[:len(x)] - np.sum(residues / (x[:, None] - poles), axis=1).real
        return GridPart(mid, half, poles, residues, chebinterpolate(lambda t: rest, CLOSED_FORMS_SCAN_DEGREE))

    def _nodes(self, p, z, V, ms=()):
        """SGGWContour._nodes, through `files` where they are given."""
        if self.files is None:
            return super()._nodes(p, z, V, ms)
        il, nu, ms = self.il, self.nu, np.asarray(ms, dtype=int)
        head = np.array([[1j * w, mark, *z, *il.E[ms]] for w, mark in zip(nu, self._marks())])

        def row(i):
            w = 1j * nu[i]
            return np.concatenate([head[i], *self._closed(self.M_nodes[i], w, p, z + w, V, ms,
                                                          self._legs(p, il.E[ms] - w))])
        name = f'{self.rescreening}-{p}-{len(z)}-{z[0].real:.4f}'
        there, value = np.split(self.files(name, len(nu), row, il.workers), [head.shape[1]], axis=1)
        self._same(name, there, head)
        self._same(name, value[:1].shape, (1, len(z) + len(ms)))
        return value[:, :len(z)], value[:, len(z):]

    def _marks(self):
        """The trace of the re-screening M at each node (the number of Coulomb factors for 'none'), which shows whether
        two calculations have the same dchi, whatever the signs of the factors. That they have the same factors shows
        in the poles E_m among the points."""
        return np.einsum('iII->i', self.M_nodes)

    def _agreed(self, p, mid, choose):
        """The process 0's choose() for the window asked for at mid."""
        name = f'{self.rescreening}-{p}-window-{mid:.4f}'
        here = np.array([mid, *self._marks()[:1].real])
        there, chosen = np.split(self.files.agreed(name, lambda: np.concatenate([here, choose()])), [len(here)])
        self._same(name, there, here)
        return chosen

    def _same(self, name, there, here):
        """ValueError unless the numbers there, of the files `name`, are this calculation's."""
        there, here = np.asarray(there), np.asarray(here)
        if there.shape != here.shape or not np.all(np.abs(there - here) <= CLOSED_FORMS_COUNT_TOL * np.maximum(
                1.0, np.abs(here))):
            raise ValueError(f'the files {name} in {self.files.folder} belong to another calculation')

    def quasiparticle(self, p, guess=None, hermitian=True, reach=CLOSED_FORMS_CD_WINDOW, out=None, stop=None):
        """(Root, count): the quasiparticle of the orbital p and the number of evaluations of Sigma^(2)_pp.

        For 'none' (SG-I/L) the root nearest the level among those with Z from QP_WINDOW_Z_MIN to CLOSED_FORMS_Z_MAX
        within reach (Ha) of it, NaN where there is none (module docstring). The first pass over the nodes is the
        window about the level, and another follows only for points beyond it. guess (Ha) is the energy at which
        Newton's method starts, cycle 1's quasiparticle by default. out (a dict) receives 'certain', whether the search
        covered every point nearer the level and left no pair of points open (for a NaN, the whole of `searched`),
        'open', the number of pairs left open, 'searched' (lo, hi), the stretch covered, 'poles', the number of poles of
        Sigma^(2)_pp in it, and 'others', the other good roots found. stop is a function asked before each evaluation.
        Where it returns True the search ends with what it has found and 'certain' False. At a level without a
        quasiparticle the search can take a hundred evaluations, each of one closure for every pole of G^(1) between its
        point and mu, so a run on a large molecule should bound its time by stop.

        For the other re-screenings the root that Newton's method reaches from guess, and NaN where it leaves `limits`
        or stop returns True. guess is SG-I/L's quasiparticle by default, for which reach, out and stop are those of its
        search. Where that finds none, as at a level more than reach from its root, the result is NaN without an
        evaluation, and guess has to be given.

        The Root's level is e_p, as SGGWContour's, while reach counts from `level`, which has the Hartree-Fock change
        in it."""
        if self.rescreening == 'none':
            search = _LevelSearch(self, p, hermitian, reach, stop)
            w, Z = search.run(guess, {} if out is None else out)
            return Root(p, w, Z, float(self.il.e[p])), len(search.seen)
        if guess is None:
            guess = self.with_rescreening('none').quasiparticle(p, None, hermitian, reach, out, stop)[0].energy
        (lo, hi), count = self.limits(CLOSED_FORMS_CD_NEWTON_STEP), 0

        def sigma(z):
            return complex('nan') if not lo <= z.real <= hi or stop is not None and stop() else self.sigma_c_at(p, z)
        for _ in range(2):                                                  # the second time as _LevelSearch.newton
            guess, Z, n = newton_root(sigma, self.level(p, hermitian), guess)
            count += n
        return Root(p, guess, Z, float(self.il.e[p])), count


class _Spent(Exception):
    """A level search has used up its evaluations, or was told to stop."""


class _LevelSearch:
    """The search for SG-I/L's quasiparticle of the orbital p of an OccupiedContour within reach (Ha) of its level,
    without a pole list (module docstring). lo and hi are its limits, poles the places of the poles of Sigma^(2)_pp
    between them and close by, and seen holds F and F' at the points taken so far."""

    def __init__(self, contour, p, hermitian=True, reach=CLOSED_FORMS_CD_WINDOW, stop=None):
        self.contour, self.p, self.level, self.stop = contour, p, contour.level(p, hermitian), stop
        contour.window(p, self.level)
        least, most = contour.limits()
        self.lo, self.hi = max(self.level - reach, least), min(self.level + reach, most)
        self.poles = contour.il.sigma_poles(p, max(self.lo - CLOSED_FORMS_ROOT_STEP, least),
                                            min(self.hi + CLOSED_FORMS_ROOT_STEP, most))
        self.seen, self._mesh = {}, {}

    def F(self, x):
        """(F, F') at the real point x, by one evaluation of route C a step off the axis."""
        if x not in self.seen:
            if len(self.seen) >= CLOSED_FORMS_ROOT_POINTS or self.stop is not None and self.stop():
                raise _Spent
            h = CLOSED_FORMS_CD_NEWTON_STEP
            s = self.contour.sigma_c_at(self.p, x + 1j * h)
            self.seen[x] = x - self.level - s.real, 1.0 - s.imag / h
        return self.seen[x]

    def newton(self, x):
        """(w, Z) by newton_root from x, NaN where it leaves the limits or finds none, and from its result once more,
        since it can end early where the last term of its cubic happens to vanish (3e-5 Ha off in one of 36,000 random
        sums). At a root that takes a single evaluation."""
        def sigma(z):
            if not self.lo <= z.real <= self.hi:
                return complex('nan')
            F, slope = self.F(z.real)
            return complex(z.real - self.level - F, z.imag * (1.0 - slope))
        return newton_root(sigma, self.level, newton_root(sigma, self.level, x)[0])[:2]

    def cycle1(self):
        """The pole of G^(1) with the largest weight on the orbital, cycle 1's quasiparticle."""
        il = self.contour.il
        x = il.poles[int(il.sym.orb[self.p])]
        at = int(np.searchsorted(il.sym.orbs[x.irrep], self.p))
        return float(x.E.real[np.argmax((x.Rn[at] * x.Ln[:, at]).real)])

    @staticmethod
    def good(Z):
        return QP_WINDOW_Z_MIN <= Z <= CLOSED_FORMS_Z_MAX

    def place(self, x, room):
        """The middle of the widest gap between the poles within room of x, inside the limits."""
        lo, hi = max(x - room, self.lo), min(x + room, self.hi)
        if not lo < hi:
            return self.lo if x < self.lo else self.hi
        edges = np.concatenate([[lo], self.poles[(self.poles > lo) & (self.poles < hi)], [hi]])
        k = int(np.argmax(np.diff(edges)))
        return float(edges[k] + edges[k + 1]) / 2

    def mesh(self, k):
        """The point CLOSED_FORMS_ROOT_STEP k from the level, moved by place."""
        if k not in self._mesh:
            self._mesh[k] = self.place(self.level + k * CLOSED_FORMS_ROOT_STEP, CLOSED_FORMS_ROOT_STEP / 4)
        return self._mesh[k]

    def excluded(self, x, length):
        """Whether F or F' at x, one end of a pair of points `length` apart, rules out a good root between them, by the
        module docstring's bound (1)."""
        (F, slope), near = self.F(x), np.abs(self.poles - x).min(initial=CLOSED_FORMS_ROOT_STEP)
        ratio = length / max(near, 1e-300)
        return (abs(F) > CLOSED_FORMS_ROOT_FAR * length * (2.0 + ratio)
                or slope > CLOSED_FORMS_ROOT_FAR * (1.0 + (1.0 + ratio) ** 2))

    def rising(self, a, b):
        """(w, Z) by Newton's method from the point between a and b, F(a) < 0 < F(b) with F rising at both, where the
        cubic of x as a function of F through both ends has F = 0. It can end outside."""
        (Fa, da), (Fb, db), chord = self.F(a), self.F(b), b - a
        u, v, s = (Fb - Fa) / da, (Fb - Fa) / db, Fa / (Fa - Fb)
        x = a + s * (u + s * (3 * chord - 2 * u - v + s * (u + v - 2 * chord)))
        if not a < x < b:
            x = a + s * chord
        return self.newton(self.place(x, min(x - a, b - x) / 4))

    def shape(self, a, b, clean):
        """What F does between the points a < b as far as its values and slopes there tell: 1 where it rises all the
        way, -1 where it has no good root since its slope stays too small, 0 where they do not tell. clean: no pole
        lies between them."""
        (Fa, da), (Fb, db) = self.F(a), self.F(b)
        q = abs(da + db - 2.0 * (Fb - Fa) / (b - a))
        if not (clean or q <= CLOSED_FORMS_ROOT_SMOOTH):
            return 0
        low, high = min(da, db) - 0.75 * q, max(da, db) + 0.75 * q          # the slopes of the cubic through both ends
        if high < 1.0 / CLOSED_FORMS_Z_MAX:
            far = (b - a) * np.sqrt(CLOSED_FORMS_ROOT_SMOOTH / 2)           # from zero, for a weak pole between them
            return -int(clean or Fa * Fb > 0.0 and min(abs(Fa), abs(Fb)) > far)
        return int(low > 0.0)

    def pair(self, a, b, found):
        """Add the good roots between the points a < b to found {w: Z}, and return the number of pairs left open."""
        ends, stay = [a, *sorted(w for w in found if a < w < b), b], 0      # a root found divides the pair
        todo = list(zip(ends[:-1], ends[1:]))
        while todo:
            a, b = todo.pop()
            Fa, Fb, length = self.F(a)[0], self.F(b)[0], b - a
            if self.excluded(a, length) and self.excluded(b, length):
                continue
            clean = not np.any((self.poles > a) & (self.poles < b))
            shape = self.shape(a, b, clean)
            if shape < 0 or shape > 0 and not Fa < 0.0 < Fb:
                continue
            if shape > 0:
                w, Z = self.rising(a, b)
                if a < w < b and self.good(Z):
                    self.keep(found, w, Z)
                    todo += [(a, w), (w, b)]
                    continue
                if clean and a < w < b and Z > 0.0:
                    continue
            if length > CLOSED_FORMS_ROOT_LEAST:
                c = self.place((a + b) / 2, length / 4)
                todo += [(a, c), (c, b)]
            else:
                stay += 1
        return stay

    def keep(self, found, w, Z):
        """Add the good root w to found, F there exactly zero, so that it bounds pairs without being found again."""
        found[w], self.seen[w] = Z, (0.0, 1.0 / Z)

    def run(self, guess, out):
        """(w, Z) of the quasiparticle, NaN for none, and the record `out` of OccupiedContour.quasiparticle."""
        found, stay, spent, below, above = {}, 0, False, 0, 0
        try:
            w, Z = self.newton(self.cycle1() if guess is None else guess)
            if self.good(Z):
                self.keep(found, w, Z)
            while True:                                                     # outward, the side covered less first
                far = min((abs(w - self.level) for w in found), default=np.inf)
                lo, hi = self.mesh(-below), self.mesh(above)
                down, up = lo > max(self.level - far, self.lo), hi < min(self.level + far, self.hi)
                if not (down or up):
                    break
                down = down and not (up and hi - self.level < self.level - lo)
                a, b = (self.mesh(-below - 1), lo) if down else (hi, self.mesh(above + 1))
                stay += self.pair(a, b, found)
                below, above = below + down, above + (not down)
        except _Spent:
            spent = True
        lo, hi = self.mesh(-below), self.mesh(above)
        listed = sorted(found.items(), key=lambda x: abs(x[0] - self.level))
        far = abs(listed[0][0] - self.level) if listed else 0.0
        out.update(certain=not (spent or stay) and lo <= self.level - far and hi >= self.level + far, open=stay,
                   searched=(float(lo), float(hi)), others=listed[1:],
                   poles=int(np.count_nonzero((self.poles > lo) & (self.poles < hi))))
        return listed[0] if listed else (float('nan'), float('nan'))
