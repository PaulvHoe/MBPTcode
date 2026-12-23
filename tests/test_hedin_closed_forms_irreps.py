"""Closed forms of the Hedin cycles: the point group's blocks (the cost note's lever L4) of SG-I/L's cycle 2
(`closed_forms.SGILCycle2`) and of route C (`closed_forms.sg_gw_cycle2.SGGWContour`), `closed_forms.point_group`.

In an Abelian point group each orbital p has an irrep h(p), an integer label, and labels multiply by XOR. The TDHF,
cycle 1's upfolded matrix H1 and the upfolded vertex H then fall apart into blocks, and the one-orbital pole list,
chi^(2) and route C's closures are built from these blocks alone. Without a point group the same code runs on one block.
The lever is exact: it leaves out what symmetry sets to zero. Symbols as in sg_il_cycle2's docstring: Omega_S the TDHF
energies, w_nu = +-Omega_S or +-(Omega_V + Omega_T) the poles of the vertex, E_m the poles of G^(1), R and L the right
and left eigenvectors of H1, D_k the satellite levels, F^Q the Coulomb factors, Z a root's weight, HOMO and LUMO the
highest occupied and the lowest virtual orbital. The dense paths (`Blocks`, `pole_blocks`, R and L assembled whole) use
no irrep, so they are the reference on the same cycle.

Molecules, with pyscf's point group on: N2/STO-3G and CO/STO-3G with frozen cores and LiH/STO-3G. N2 (D2h, six irreps
with orbitals and two without) has complex conjugate pairs among the empty poles of G^(1), CO (C2v, three and one) among
the occupied ones, and both have poles that do not reach the orbitals.

| check | measured | tolerance |
|---|---|---|
| 1. The start: from_system takes the irreps of pyscf's orbitals and gives each factor one pair irrep, also when it cuts the factors at 1e-3 (22 of 35 kept), to the integrals of the same cut without irreps. Labels of a wrong number and a factor on the pairs of two pair irreps are refused. The HOMO and LUMO roots of SG-I/L = those of the molecule built without its point group (N2, CO) | 2e-15, 4e-15 Ha | 1e-12, 1e-9 Ha |
| 2. The blocks of H1: H1 R = R E and L^T R = 1 with the pairs of complex poles put together from real arrays, the three runs of poles (occupied, empty, without orbitals) in order and with their vectors on the orbitals, and Omega_S, E_m and G^(1)'s density = those of one block (N2, CO) | 7e-15 | 1e-12 |
| 3. The vertex: IrrepVertex = Blocks for the factors at w = 0.7i and 0.31 and for the bare Coulomb ends of the HOMO with their two-boson coefficients, and its products H^T L and H R with real and complex columns = those of the dense matrix (N2, CO, and CO at the coupling 0.8 + 0.3i) | 6e-15 | 1e-12 |
| 4. Against the dense paths on the same cycle: chi^(2) at w = 0.7i and 0.31 = the bubble form with the whole sandwich L^T H R, the pole lists of the HOMO and the LUMO = Sigma^(2)_c's body form at three points, and route C's closures (`_closed`), those of three points by the resolvent and those of all bright poles, = the sums over the rows of the dense vertex, which vanish on the columns left out (N2, CO). The same lists of LiH with the pairs E_m - w_nu = D_k within 0.02 Ha kept whole (124 pair terms, 48 of them with two bosons) | 2e-14 | 1e-11 |
| 5. Against one block, the same factors without irreps: the roots and Z of the HOMO and the LUMO by the pole list and by route C, and route C's element at two points, one with subtracted poles (N2, CO) | 1e-14 Ha, 7e-9 (Z), 2.4e-12 | 1e-11 Ha, 1e-7, 1e-10 |
| 6. The pole list holds the combinations that symmetry allows and no other: its length counted from the irreps of the poles and of the excitations (N2, CO) | equal | equal |
| 7. Spin orbitals, whose labels hold the spin as one more bit: the HOMO's and the LUMO's pole lists and route C's elements = those in spatial orbitals (LiH) | 2e-14, 9e-12 (the noise of chi^(2) by resolvents, 1.2e-11 on GitHub's machines) | 1e-11, 1e-10 |
| 8. Two forked workers = one, bitwise: the eigenvectors, chi^(2), the HOMO's pole list and route C's element (N2) | equal | equal |
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
warnings.simplefilter('ignore')

import numpy as np  # noqa: E402
from pyscf import gto, scf  # noqa: E402
from test_hedin_closed_forms_levers import PAIR_GAP, RESOLVENT_TOL, chi_whole, rel, with_module  # noqa: E402
from test_hedin_cycles_matsubara import check  # noqa: E402
from src.Base.numerics.constants import CLOSED_FORMS_RANK_TOL  # noqa: E402
from src.Base.numerics.numerics import Numerics  # noqa: E402
from src.Base.utils.parallel.processes import fork_available  # noqa: E402
from src.Base.utils.parallel.threads import blas_single_threaded  # noqa: E402
from src.SingleReference.HedinCycles.closed_forms import SGILCycle2, Start  # noqa: E402
from src.SingleReference.HedinCycles.closed_forms.point_group import IrrepVertex  # noqa: E402
from src.SingleReference.HedinCycles.closed_forms.sg_gw_cycle2 import SGGWContour  # noqa: E402
from src.SingleReference.HedinCycles.matsubara.backend import leading_factors  # noqa: E402
from src.SingleReference.HedinCycles.matsubara.systems import from_pyscf  # noqa: E402

BLOCK_TOL = 1e-12
PATH_TOL = 1e-11
Z_TOL = 1e-7                                # route C's Z stops at 1e-8 and has the slope's noise of complex poles
START_TOL = 1e-9                            # Ha, two builds of one molecule with the factor cut FACTOR_CUT each
FACTOR_CUT = 1e-12                          # keeps every factor of these molecules
SHORT_CUT = 1e-3                            # and this one 22 of the 35 of N2 and of CO
POINTS = np.array([0.3 + 0.2j, -0.7 + 0.1j, 1.3 - 0.4j])
MOLECULES = {'N2/STO-3G': ('N 0 0 -0.549; N 0 0 0.549', 2), 'CO/STO-3G': ('C 0 0 0; O 0 0 1.128', 2),
             'LiH/STO-3G': ('Li 0 0 0; H 0 0 1.6', 0)}
PAIR = ('N2/STO-3G', 'CO/STO-3G')           # complex empty poles (N2), complex occupied ones (CO)
#: route C's imaginary nodes and weights: the comparisons need the same nodes on both sides, not a converged integral
GRID = (np.array([0.05, 0.6, 3.0, 40.0]), np.array([0.1, 0.8, 5.0, 80.0]))


def start_of(name, symmetry=True, spin_adapted=True, factor_cut=FACTOR_CUT):
    atom, core = MOLECULES[name]
    mf = scf.RHF(gto.M(atom=atom, basis='sto-3g', symmetry=symmetry, verbose=0))
    mf.conv_tol, mf.conv_tol_grad = 1e-13, 1e-10
    system = from_pyscf(mf.run(), name=name, spin_adapted=spin_adapted, ncore=core)
    return Start.from_system(system, 'HF', Numerics(hedin=dict(beta=100.0, factor_cut=factor_cut)))


def relabel(start, irreps):
    """The start's own arrays with other irreps (None for none)."""
    return Start(start.kind, start.e, start.mu, start.nocc, start.B, start.B_hf, start.spin, start.name, irreps)


def refused(fn):
    try:
        fn()
    except ValueError:
        return True
    return False


def frontier(c2):
    return c2.nocc - 1, c2.nocc


def list_at(got, z):
    """A pole list (poles, residues, (a, b, A)) at the points z."""
    pos, res, (a, b, A) = got
    z = np.asarray(z)[:, None]
    return (res / (z - pos)).sum(axis=1) + (A / ((z - a) * (z - b))).sum(axis=1)


def check_start(starts):
    """1. The labels on the start, the refusals, and the roots with and without pyscf's point group."""
    ok, d_root, d_cut = True, [], []
    for name in PAIR:
        start = starts[name]
        pair = start.irreps[:, None] ^ start.irreps[None, :]
        ok &= len(set(start.irreps.tolist())) > 1 and all(
            np.all(pair[B != 0] == h) for B, h in zip(start.B, start.factor_irreps))
        ok &= refused(lambda: relabel(start, start.irreps[:-1]))
        i, j = (np.flatnonzero(start.factor_irreps == h)[0] for h in sorted(set(start.factor_irreps.tolist()))[:2])
        mixed = start.B.copy()                                      # a rotation, which leaves the integrals as they are
        mixed[[i, j]] = 0.8 * start.B[i] + 0.6 * start.B[j], 0.8 * start.B[j] - 0.6 * start.B[i]
        ok &= refused(lambda: Start('HF', start.e, start.mu, start.nocc, mixed, mixed, 2, name, start.irreps))
        short = start_of(name, factor_cut=SHORT_CUT)                # cut within each pair irrep, to the same integrals
        ok &= len(short.B) < len(start.B) and short.factor_irreps is not None
        d_cut.append(rel(short.eri(), Start('HF', short.e, short.mu, short.nocc, leading_factors(short.B_hf, SHORT_CUT),
                                            short.B_hf, 2, name).eri()))
        plain = start_of(name, symmetry=False)
        ok &= plain.irreps is None and plain.factor_irreps is None
        a, b = SGILCycle2(start), SGILCycle2(plain)
        d_root += [abs(a.quasiparticle(p)[0].energy - b.quasiparticle(p)[0].energy) for p in frontier(a)]
    return check(ok and max(d_root) < START_TOL and max(d_cut) < BLOCK_TOL,
                 f'the irreps on the start ({", ".join(PAIR)}): one pair irrep a factor, also after a cut that keeps '
                 'the integrals of the cut without irreps, wrong labels and mixed factors refused, the HOMO and LUMO '
                 'roots = those without the point group', f'{max(d_root):.1e} Ha, {max(d_cut):.1e}')


def check_blocks(cycles, plain):
    """2. The eigenvectors of H1 by blocks and the cycle's numbers against one block."""
    ok, errs, found = True, [], {}
    for name in PAIR:
        c2, one = cycles[name], plain[name]
        found[name] = [0, 0, 0]                                     # complex occupied, complex empty, without orbitals
        for h, x in enumerate(c2.poles):
            if x is None:
                ok &= not len(c2.sym.orbs[h])
                continue
            H, (R, L), a, b = c2._block_matrix(h), x.vectors(), x.occupied, x.empty
            errs += [rel(H @ R, R * x.E), rel(L.T @ R, np.eye(len(H)))]
            ok &= not np.iscomplexobj(x.R) and not np.iscomplexobj(x.LT)
            ok &= np.all(x.E.real[a] < c2.mu) and np.all(x.E.real[b] > c2.mu)
            ok &= all(np.all(np.diff(x.E.real[s]) >= 0) for s in (a, b, slice(b.stop, None)))
            size = [np.abs(M).max(axis=0) / np.abs(M).max() for M in (x.Rn, x.Ln.T)]        # on the orbitals' rows
            reach = np.maximum(*size) > CLOSED_FORMS_RANK_TOL
            ok &= np.all(reach[:b.stop]) and not np.any(reach[b.stop:]) and np.array_equal(
                x.bright, size[0] > CLOSED_FORMS_RANK_TOL)
            found[name][0] += int(np.count_nonzero(x.cx < a.stop))
            found[name][1] += int(np.count_nonzero((x.cx >= a.stop) & (x.cx < b.stop)))
            found[name][2] += len(x.E) - b.stop
        order = [np.lexsort((E.imag.round(9), E.real.round(9))) for E in (c2.E, one.E)]
        errs += [rel(c2.Om, one.Om), rel(c2.E[order[0]], one.E[order[1]]),
                 rel(c2.density1(hermitian=False), one.density1(hermitian=False))]
    ok &= found['N2/STO-3G'][1] > 0 and found['CO/STO-3G'][0] > 0 and all(x[2] > 0 for x in found.values())
    return check(ok and max(errs) < BLOCK_TOL,
                 f'the blocks of H1 ({", ".join(PAIR)}): the eigenvectors, the three runs of poles, Omega_S, E_m and '
                 'the density of one block',
                 f'{max(errs):.1e}, (complex occupied, complex empty, without orbitals) {found}')


def check_vertex(cycles, c2z):
    """3. IrrepVertex and its products against Blocks."""
    rng, errs = np.random.default_rng(4), []
    for c2 in (*(cycles[name] for name in PAIR), c2z):
        sym, n, p = c2.sym, c2.n, c2.nocc - 1
        keep = np.concatenate([np.concatenate([sym.rows[h].orbs, n + sym.rows[h].sat]) for h in sym.coupled])
        within = np.ix_(keep, keep)                                 # the satellites without orbitals are left out
        cases = [(hx, c2.irrep_vertex(hx, sym.pairs(c2.F[qs[:3]], hx), w), c2.blocks_at(c2.F[qs[:3]], w), None)
                 for hx, qs in c2.factors.items() for w in (0.7j, 0.31)]
        for hx, ts in sym.groups(sym.orb[p] ^ sym.orb).items():
            ends = c2.eri[p][ts]
            bare = IrrepVertex(sym, c2.tables, c2.Om, hx, None, None, sym.pairs(ends, hx))
            lin, Pm, Ppt = c2._linear(np.zeros_like(ends, dtype=complex), ends.astype(complex), ('b', 'c'))
            cases.append((hx, bare, lin, ((Pm, bare.Pm), (Ppt, bare.Ppt))))
        for hx, H, blocks, coefficients in cases:
            full = blocks.dense()
            at = (slice(None), *within)
            errs.append(rel(H.dense()[at], full[at]))
            for P, by_irrep in coefficients or ():
                whole = np.zeros_like(P)
                for h, M in by_irrep.items():
                    whole[np.ix_(np.arange(len(P)), sym.excs[h], sym.excs[h ^ hx])] = M
                errs.append(rel(whole, P))
            for h in sym.coupled:
                src, dst = sym.rows[h], sym.rows[h ^ hx]
                if not dst.n:
                    continue
                block = full[np.ix_(np.arange(H.k), np.concatenate([src.orbs, n + src.sat]),
                                    np.concatenate([dst.orbs, n + dst.sat]))]
                for unit in (0.0, 1.0j):
                    L, R = (rng.standard_normal((m, 2)) + unit * rng.standard_normal((m, 2)) if unit
                            else rng.standard_normal((m, 2)) for m in (src.size, dst.size))
                    errs += [rel(H.left(h, L), block.transpose(0, 2, 1) @ L), rel(H.right(h, R), block @ R),
                             rel(H.left(h, L, slice(1, 2)), block[1:2].transpose(0, 2, 1) @ L),
                             rel(H.right(h, R, slice(1, 2)), block[1:2] @ R)]
    return check(max(errs) < BLOCK_TOL,
                 f'the vertex by irreps = the dense one ({", ".join(PAIR)} and CO at a complex coupling): factors, '
                 'bare Coulomb ends, H^T L and H R', f'{max(errs):.1e} over {len(errs)} comparisons')


def body_form(c2, ps, zs):
    """Sigma^(2)_c,pp (len(ps), len(zs)) by the body form of SGILCycle2.sigma_c_at from the dense pieces of H, one piece
    at a time."""
    H_inf, poles = c2.pole_blocks(c2.F)
    H_inf.pp = None                                                 # the bare PP block is Sigma_x's
    FR = np.einsum('xpt,tm->pxm', c2.F[:, ps], c2.R[:c2.n])
    legs = [c2.J(z)[:, ps] for z in zs]
    out = np.zeros((len(ps), len(zs)), dtype=complex)
    for w_nu, H in [(None, H_inf)] + [(w_nu, H) for w_nu, H, _ in poles]:
        Y = H.left(c2.L)
        for j, z in enumerate(zs):
            c = -c2.f if w_nu is None else (c2.f - float(w_nu.real < 0)) / (z - c2.E + w_nu)
            out[:, j] += np.einsum('pxm,m,xmb,bp->p', FR, c, Y, legs[j], optimize=True)
    return out


def dense_rows(c2, M, w, p):
    """Route C's rows P[m, b] of the orbital p from the dense vertex, over all poles m and all columns b."""
    H = c2.blocks_at(np.einsum('Sab,St->tab', c2.F, M @ c2.F[:, p, :]), w)
    H.pp = H.pp - c2.eri[p]
    return np.einsum('tm,tmb->mb', c2.R[:c2.n], H.left(c2.L))


def closure_errors(c2, gw, M, w, p, rng):
    """The relative errors of route C's closures (SGGWContour._closed) of the orbital p, for the points POINTS and all
    bright poles with random vectors on the columns of p's irrep, against the sums over the dense rows, and the largest
    element of these rows on the other columns relative to their largest."""
    P, rows, ms = dense_rows(c2, M, w, p), c2.sym.rows[c2.sym.orb[p]], np.flatnonzero(c2.bright)
    cols = np.concatenate([rows.orbs, c2.n + rows.sat])
    V, U = (rng.normal(size=(len(cols), k, 2)) @ [1, 1j] for k in (len(POINTS), len(ms)))
    points, poles = gw._closed(M, w, p, POINTS, V, ms, U)
    whole = np.sum(P[:, cols] @ V / (POINTS - c2.E[:, None]), axis=0)
    return [rel(points, whole), rel(poles, np.sum(P[np.ix_(ms, cols)] * U.T, axis=1)),
            np.abs(np.delete(P, cols, axis=1)).max() / np.abs(P).max()]


def check_dense(cycles, routes, lih):
    """4. chi^(2), the pole lists and route C's closures against the dense paths of the same cycle, and LiH's pole lists
    with the poles E_m - w_nu and D_k within PAIR_GAP of each other kept whole as pair terms, of a TDHF pole w_nu and of
    a two-boson one."""
    errs, rng = {'chi^(2)': [], 'pole lists': [], 'closures': []}, np.random.default_rng(4)
    two_boson, duo = [], lih._duo

    def counted(*args):
        Q, terms = duo(*args)
        two_boson.extend(terms[:1])
        return Q, terms

    lih._duo = counted
    try:
        near = with_module('CLOSED_FORMS_CONFLUENT_GAP', PAIR_GAP,
                           lambda: [lih.sigma_c_diagonal(p) for p in frontier(lih)])
    finally:
        del lih._duo
    errs['pole lists'].append(rel([list_at(got, POINTS) for got in near], body_form(lih, list(frontier(lih)), POINTS)))
    pairs = sum(len(got[2][0]) for got in near), sum(len(a) for a in two_boson)
    for name in PAIR:
        c2, gw = cycles[name], routes[name]
        errs['chi^(2)'] += [rel(c2.chi_at(w), chi_whole(c2, w)) for w in (0.7j, 0.31)]
        errs['pole lists'].append(rel([list_at(c2.sigma_c_diagonal(p), POINTS) for p in frontier(c2)],
                                      body_form(c2, list(frontier(c2)), POINTS)))
        for p in frontier(c2):
            for M, w in ((gw.M_nodes[1], 1j * gw.nu[1]), (gw.rescreen_at(0.2), 0.2)):
                errs['closures'] += closure_errors(c2, gw, M, w, p, rng)
    return check(max(max(x) for x in errs.values()) < PATH_TOL and pairs[0] > pairs[1] > 0,
                 f'the irreps\' paths = the dense ones ({", ".join(PAIR)}): chi^(2), the HOMO\'s and the LUMO\'s pole '
                 f'lists, also LiH\'s with the pairs of poles within {PAIR_GAP} Ha kept whole, and route C\'s closures',
                 ', '.join(f'{k} {max(x):.1e}' for k, x in errs.items())
                 + f', {pairs[0]} pair terms with {pairs[1]} of two bosons')


def check_one_block(cycles, plain, routes, plain_routes):
    """5. The roots and route C's elements against the same factors without irreps."""
    d_root, d_z, errs = [], [], []
    for name in PAIR:
        sides = (cycles[name], routes[name]), (plain[name], plain_routes[name])
        for p in frontier(cycles[name]):
            for of in (lambda c2, gw: c2.quasiparticle(p)[0], lambda c2, gw: gw.quasiparticle(p)[0]):
                a, b = (of(*side) for side in sides)
                d_root.append(abs(a.energy - b.energy))
                d_z.append(abs(a.weight - b.weight))
            top = np.sort(cycles[name].E.real[cycles[name].bright & (cycles[name].f > 0)])[-1]
            for z in (0.3 + 0.2j, top - 0.02 + 0.001j):             # off the poles, and with subtracted ones
                a, b = (gw.sigma_c_at(p, z) for _, gw in sides)
                errs.append(abs(a - b) / abs(b))
    return check(max(d_root) < PATH_TOL and max(d_z) < Z_TOL and max(errs) < RESOLVENT_TOL,
                 f'the irreps = one block ({", ".join(PAIR)}): the HOMO and LUMO roots and Z by the pole list and by '
                 'route C, and route C\'s element', f'{max(d_root):.1e} Ha, {max(d_z):.1e}, {max(errs):.1e}')


def check_lengths(cycles, plain):
    """6. The length of a pole list from the irreps of the poles m (h(m)) and of the excitations: h(m) ^ h(p) = h(S) at
    +-Omega_S, h(V) ^ h(T) at +-(Omega_V + Omega_T), V <= T, with m occupied at + and empty at - for h_nu = 0 and 1,
    and the satellites of the irrep h(p)."""
    ok, sizes = True, []
    for name in PAIR:
        c2, one = cycles[name], plain[name]
        exc = c2.sym.exc
        V, T = np.triu_indices(c2.nS)
        for p in frontier(c2):
            met = c2.pole_irrep ^ c2.sym.orb[p]
            count = len(c2.sym.rows[c2.sym.orb[p]].sat)
            for side in (c2.f > 0, c2.f == 0):
                for h in met[side & c2.bright]:
                    count += int(np.count_nonzero(exc == h)) + int(np.count_nonzero(exc[V] ^ exc[T] == h))
            got, whole = c2.sigma_c_diagonal(p, return_counts=True), one.sigma_c_diagonal(p)
            ok &= len(got[0]) == len(got[1]) == count == got[3]['F1'] + got[3]['F3'] and count < len(whole[0])
            sizes.append(f'{len(whole[0])} -> {count}')
    return check(ok, f'the pole lists hold what symmetry allows ({", ".join(PAIR)}, HOMO and LUMO)', ', '.join(sizes))


def check_spin(starts):
    """7. Spin orbitals against spatial ones."""
    name = 'LiH/STO-3G'
    spatial, spin = SGILCycle2(starts[name]), SGILCycle2(start_of(name, spin_adapted=False))
    ok = spin.s == 1 and spin.n == 2 * spatial.n and max(spin.irreps) > 7
    routes = [SGGWContour.from_cycle(c2, grid=GRID) for c2 in (spatial, spin)]
    lists, elements = [], []
    for p in frontier(spatial):
        for q in (2 * p, 2 * p + 1):                                # the two spins of p, their levels equal
            lists.append(rel(list_at(spin.sigma_c_diagonal(q), POINTS), list_at(spatial.sigma_c_diagonal(p), POINTS)))
            elements.append(abs(routes[1].sigma_c_at(q, POINTS[0]) / routes[0].sigma_c_at(p, POINTS[0]) - 1))
    return check(ok and max(lists) < PATH_TOL and max(elements) < RESOLVENT_TOL,
                 f'{name} in spin orbitals = in spatial ones: the HOMO\'s and the LUMO\'s pole lists and route C\'s '
                 'elements', f'{max(lists):.1e}, {max(elements):.1e}')


def check_forks(starts):
    """8. Two forked workers against one, bitwise."""
    if not fork_available():
        return check(True, 'no fork on this platform, the workers run in turn')
    name = 'N2/STO-3G'
    got = []
    for workers in (1, 2):
        with blas_single_threaded(min_threads=1):
            c2 = SGILCycle2(starts[name], workers=workers)
            p = c2.nocc - 1
            pos, res, pairs = c2.sigma_c_diagonal(p)
            gw = SGGWContour.from_cycle(c2, grid=GRID)
            got.append([c2.E, *(M for x in c2.poles if x is not None for M in (x.R, x.LT, x.R_im, x.LT_im)),
                        c2.chi_at(0.31), pos, res, *pairs, gw.M_nodes, gw.sigma_c_at(p, POINTS[1])])
    same = [np.array_equal(a, b) and np.asarray(a).dtype == np.asarray(b).dtype for a, b in zip(*got)]
    errs = [rel(a, b) if np.shape(a) == np.shape(b) and np.size(a) else 0.0 for a, b in zip(*got)]
    return check(all(same), f'{name}: two forked workers = one, bitwise: eigenvectors, chi^(2), pole list and route C',
                 f'{sum(same)} of {len(same)} arrays, largest relative difference {max(errs):.1e}')


def run():
    starts = {name: start_of(name) for name in MOLECULES}
    cycles = {name: SGILCycle2(starts[name]) for name in PAIR}
    plain = {name: SGILCycle2(relabel(starts[name], None)) for name in PAIR}
    routes, plain_routes = ({name: SGGWContour.from_cycle(c2, grid=GRID) for name, c2 in group.items()}
                            for group in (cycles, plain))
    ok = True
    ok &= check_start(starts)
    ok &= check_blocks(cycles, plain)
    ok &= check_vertex(cycles, SGILCycle2(starts['CO/STO-3G'], 0.8 + 0.3j))
    ok &= check_dense(cycles, routes, SGILCycle2(starts['LiH/STO-3G']))
    ok &= check_one_block(cycles, plain, routes, plain_routes)
    ok &= check_lengths(cycles, plain)
    ok &= check_spin(starts)
    ok &= check_forks(starts)
    return ok


def test_hedin_closed_forms_irreps():
    assert run()


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
