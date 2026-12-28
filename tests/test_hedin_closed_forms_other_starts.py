"""SG-I/L and SG-Gamma/W from other starts than Hartree-Fock: a Start of the kind 'static', whose self-energy is
Sigma^(0)[G] = Sigma_H[G] + Sigma_U[G] + V with a static interaction U in the exchange and a one-body potential V, and
the starts of this kind that `closed_forms.static_starts` makes: COHSEX, quasiparticle self-consistent GW (qsGW) and the
PBEh hybrids. Symbols as in the docstrings of start and sg_il_cycle2: K the start's kernel and K_HF Hartree-Fock's,
shift = Sigma_HF[G^(0)] - Sigma^(0)[G^(0)], D the density matrix of one spin, e_p the start's levels.

1. The case U = v and V = 0, given as factors and as nothing: Hartree-Fock's numbers on every route.
2. Cycle 1's self-energy differentiated along the map: the closed vertex R^(1)[g](z) against differences of Sigma^(1) at
   the start relaxed under a one-body perturbation +-x g, for a random U and V on a model of five levels.
3. The excitations against those of the matrices A and B written out, on that model and on H2O from the three starts,
   and the routes against each other there: the body form, the exact pole lists, route C and the occupied poles alone,
   with the point group and without it. SG-Gamma/W's two routes on the model and on H2O from qsGW. Cycle 1's
   quasiparticle against the eigenvalues of its arrowhead matrix, also with a weight above one. A shift that moves the
   highest occupied level across mu, with the named flag where its pole crosses mu too. Two forked workers with small
   chunks against one.
4. The error of the highest level against full CI by the strength x of the interaction (H4, all matrices whole): from
   COHSEX and qsGW x^3 in cycle 1 and x^4 in cycle 2, as from Hartree-Fock. From a start that is wrong at first order in
   x (half of the exchange and a random potential) x^2 and x^3.
5. The starts against their definitions, also with a hard cut of the Coulomb factors, where v's own terms take the full
   factors and W(0) - v, qsGW's self-energy and U the cut ones. COHSEX: W(0) from the RPA's excitations, and the same
   levels, cycle 1 and SG-I/L energy in spin orbitals. qsGW: the levels of `GW.qsGW.qsgw_eigenvalues`. PBE0 and PBE:
   pyscf's Kohn-Sham levels, and pyscf's Kohn-Sham matrix with a frozen core. For all three the shift from its
   definition.
6. What is refused, how the iterations end, and what they report. C2 is unstable from qsGW and not from COHSEX.

Run: python tests/test_hedin_closed_forms_other_starts.py, or under pytest.
"""
import os
import sys
import time
import warnings
from math import comb
from unittest import mock

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
import numpy as np  # noqa: E402
from pyscf import dft, fci, gto, scf  # noqa: E402
from test_hedin_closed_forms_cycle2 import H4, rhf, start_from_mf  # noqa: E402
from test_hedin_closed_forms_levers import rel  # noqa: E402
from test_hedin_cycles_matsubara import check  # noqa: E402
from src.Base.numerical_flags import collecting  # noqa: E402
from src.Base.numerics.constants import CLOSED_FORMS_START_TOL, CLOSED_FORMS_Z_MAX, QSGW_SRG_FLOW  # noqa: E402
from src.Base.numerics.numerics import Numerics  # noqa: E402
from src.Base.utils.parallel.processes import fork_available  # noqa: E402
from src.Base.utils.parallel.threads import blas_single_threaded  # noqa: E402
from src.SingleReference.GW.qsGW import qsgw_eigenvalues  # noqa: E402
from src.SingleReference.GW.self_energy import SelfEnergySolver  # noqa: E402
from src.SingleReference.HedinCycles.closed_forms import (CBB2Cycle2, Cycle1, OccupiedContour,  # noqa: E402
                                                          OccupiedCycle, PairResponse, SGGWContour, SGGWCycle2,
                                                          SGILCycle2, Start, UnstableStart, casida_t0, cohsex_start,
                                                          pbeh_start, qsgw_start, static_starts)
from src.SingleReference.HedinCycles.closed_forms.diagrams import evaluator, orderings  # noqa: E402
from src.SingleReference.HedinCycles.matsubara.systems import from_pyscf  # noqa: E402

SAME = 1e-12                                # Hartree-Fock's numbers from a start with U = v
ROUTE_TOL = 1e-9
VERTEX_TOL = 1e-8
LEVEL_TOL = 1e-9                            # Ha
LEVELS, NOCC = np.array([-1.3, -0.6, 0.45, 0.9, 1.6]), 2                       # the model, Ha
IRREPS = np.array([0, 1, 1, 0, 1])
FRONTIER = [1, 2]
HEAVY = 328, 4                              # seed and level of a model whose cycle 1 has a root with Z above one
LIFTS = 0.015, 0.1                          # Ha above mu
HARD_CUT = 3e-2                             # leaves 9 of the 77 Coulomb factors of H2O in 6-31G
STEP = 1e-3
STRENGTHS = (0.02, 0.04)
WATER = 'O 0 0 0; H 0 0.757458 0.588344; H 0 -0.757458 0.588344'


def model(irreps=None, seed=2):
    """A static start of five levels with random factors of v and U and a random shift. irreps: the point group with
    which its factors come, which they have in any case."""
    rng, pair = np.random.default_rng(seed), IRREPS[:, None] ^ IRREPS[None, :]

    def factors(count, size):
        x = rng.normal(size=(count, 5, 5))
        return size * (x + x.transpose(0, 2, 1)) * (pair == np.arange(count)[:, None, None] % 2)
    B, M = factors(8, 0.09), rng.normal(size=(5, 5))
    B[0] += 0.6 * np.eye(5)
    return Start('static', LEVELS, 0.0, NOCC, B, B, 2, 'model', irreps, None, factors(6, 0.12),
                 0.06 * (M + M.T) * (pair == 0))


def water(basis, ncore=1, factor_cut=1e-10):
    """(pyscf mean field, (HF) Start) of H2O in its point group."""
    mf = scf.RHF(gto.M(atom=WATER, basis=basis, symmetry=True, verbose=0))
    mf.conv_tol, mf.conv_tol_grad = 1e-13, 1e-10
    system = from_pyscf(mf.run(), 'H2O', spin_adapted=True, ncore=ncore)
    return mf, Start.from_system(system, 'HF', Numerics(hedin=dict(factor_cut=factor_cut)))


def changed(st, **parts):
    """The start with some of its parts replaced."""
    kept = {k: getattr(st, k) for k in ('kind', 'e', 'mu', 'nocc', 'B', 'B_hf', 'spin', 'name', 'irreps', 'C', 'B_x',
                                        'shift')}
    return Start(**(kept | parts))


def refused(fn, why, kind=ValueError):
    try:
        fn()
    except kind as err:
        return why in str(err)
    return False


def points(st):
    """Two complex energies, the second below the chemical potential."""
    return st.mu + np.array([0.7 + 0.2j, -0.75 + 0.05j])


def excitations(st):
    """The excitation energies of A = e_a - e_i + s (ia|jb) - (ij|U|ab) and B = s (ia|jb) - (ib|U|ja), written out."""
    o, u = slice(st.nocc), slice(st.nocc, None)
    v, U = (np.einsum('Xpq,Xrs->pqrs', x, x) for x in (st.B, st.B_x))
    gaps = (st.e[u][None, :] - st.e[o][:, None]).ravel()

    def matrix(x):
        return x.reshape(len(gaps), len(gaps))
    J = st.spin * matrix(v[o, u, o, u])
    A = np.diag(gaps) + J - matrix(U[o, o, u, u].transpose(0, 2, 1, 3))
    B = J - matrix(U[o, u, o, u].transpose(0, 3, 2, 1))
    return np.sqrt(np.sort(np.linalg.eigvals((A - B) @ (A + B)).real))


def numbers(st, ps, whole=True):
    """What the routes give for the levels ps of a start: {what: array}, with whole those of SG-Gamma/W and of the
    occupied poles too."""
    il, zs = SGILCycle2(st), points(st)
    none = SGGWContour.from_cycle(il, 'none')
    out = {'excitations': il.Om, 'body form': il.sigma_c_at(zs) + il.sigma_hf_change(),
           'pole lists': np.array([il.sigma_diagonal(p)(zs)[:, 0, 0] for p in ps]),
           'route C': np.array([[none.sigma_at(p, z) for z in zs] for p in ps]),
           'cycle 1': np.array([il.cycle1_quasiparticle(p).energy for p in ps])}
    if whole:
        gw, low = SGGWContour.from_cycle(il), OccupiedContour.from_cycle(OccupiedCycle(st), 'none')
        out['SG-Gamma/W'] = np.array([[gw.sigma_at(p, z) for z in zs] for p in ps])
        out['occupied poles'] = np.array([[low.sigma_at(p, zs[1])] for p in ps])
    return out


def check_hartree_fock():
    """1. U = v and V = 0."""
    st, zs = model(IRREPS), points(model())
    hf = changed(st, kind='HF', B_x=None, shift=None)
    nothing, factors = changed(hf, kind='static'), changed(st, B_x=st.B, shift=np.zeros((5, 5)))
    a, b = (SGILCycle2(x) for x in (hf, nothing))
    same = np.array_equal(a.E, b.E) and np.array_equal(a.sigma_c_at(zs), b.sigma_c_at(zs))
    got, own = numbers(factors, FRONTIER), numbers(hf, FRONTIER)
    errs = max(rel(got[x], own[x]) for x in own), rel(b.sigma1()(zs), Cycle1(hf, None).sigma()(zs))
    return check(same and max(errs) < SAME, 'five levels, a static start with U = v and V = 0: Hartree-Fock\'s numbers '
                 'on every route, and to the last bit where neither is given', f'{errs[0]:.1e}, {errs[1]:.1e}')


def relaxed(st, g):
    """(density, orbitals, levels) of the start's self-consistent field with g added to its Fock matrix."""
    B, B_x, P0 = st.B_hf, st.B_x, np.diag((np.arange(st.N) < st.nocc).astype(float))
    P = P0
    for _ in range(300):
        d = P - P0
        F = np.diag(st.e) + g + 2 * np.einsum('Qpq,Qrs,rs', B, B, d) - np.einsum('Xpr,Xqs,rs', B_x, B_x, d)
        e, C = np.linalg.eigh(F)
        new = C[:, :st.nocc] @ C[:, :st.nocc].T
        if np.abs(new - P).max() < 1e-15:
            break
        P = new
    return P, C, e


def sigma1_relaxed(st, g, z):
    """Sigma^(1)(z) in the orbitals of st, up to a constant, from the start relaxed under g."""
    P, C, e = relaxed(st, g)
    d = P - np.diag((np.arange(st.N) < st.nocc).astype(float))
    v, u = (np.einsum('Xpr,Xqs,rs', B, B, d) for B in (st.B, st.B_x))
    own = 2 * np.einsum('Qpq,Qrs,rs', st.B, st.B, d) - u                        # the change of the start's self-energy
    shift = C.T @ (st.shift + u - v) @ C                                        # Hartree-Fock's less the start's
    B, B_x = (C.T @ x @ C for x in (st.B, st.B_x))
    moved = Start('static', e, st.mu, st.nocc, B, B, 2, 'relaxed', None, None, B_x, 0.5 * (shift + shift.T))
    return own + C @ SGILCycle2(moved).sigma1()(z) @ C.T


def check_vertex():
    """2. The closed vertex against differences."""
    st, rng = model(), np.random.default_rng(1)
    g, z = rng.normal(size=(5, 5)), points(st)
    g = g + g.T
    up, down, up2, down2 = (sigma1_relaxed(st, x * STEP * g, z) for x in (1, -1, 2, -2))
    numerical = (8 * (up - down) - (up2 - down2)) / (12 * STEP)
    il = SGILCycle2(st)
    err = rel(sum(il.vertex_at(g[None], z, 0.0).values())[0], numerical)
    size = np.abs(il.dK).max(), np.abs(st.shift).max()
    return check(err < VERTEX_TOL and min(size) > 0.05,
                 'five levels with a random U and V: the closed vertex = the derivative of cycle 1\'s self-energy',
                 f'{err:.1e}, U - v up to {size[0]:.2f} Ha and the shift up to {size[1]:.2f} Ha')


def arrowhead_root(il, p):
    """(energy, Z) of cycle 1's quasiparticle of p from the eigenvectors of [[e_p + shift_pp, Cb_p], [C_p, D]]."""
    level = il.e[p] + (0.0 if il.shift is None else il.shift[p, p])
    M = np.diag(np.concatenate([[level], il.D]))
    M[0, 1:], M[1:, 0] = il.Cb[p], il.C[:, p]
    w, right = np.linalg.eig(M)
    Z = right[0] * np.linalg.inv(right)[:, 0]
    good = np.flatnonzero((np.abs(w.imag) < 1e-10) & (Z.real >= 0.5) & (Z.real <= CLOSED_FORMS_Z_MAX))
    best = good[np.argmin(np.abs(w[good] - level))]
    return w[best].real, Z[best].real


def check_routes(water_starts):
    """3. The routes against each other."""
    ok = True
    for name, st in {'five levels': model(IRREPS), **water_starts}.items():
        full, zs = name == 'five levels', points(st)
        ps = FRONTIER if full else [st.nocc - 1]
        got, il, errs = numbers(st, ps), SGILCycle2(st), {}
        body = got['body form']
        errs['excitations'] = rel(np.sort(il.Om.real), excitations(st))
        diagonal = np.array([body[:, p, p] for p in ps])
        errs['pole lists'], errs['route C'] = (rel(got[x], diagonal) for x in ('pole lists', 'route C'))
        errs['cycle 1'] = max(rel([r.energy, r.weight], arrowhead_root(il, p))
                              for p, r in ((p, il.cycle1_quasiparticle(p)) for p in ps))
        errs['occupied poles'] = rel(got['occupied poles'], diagonal[:, 1:])
        if full or name == 'H2O from qsGW':
            plain = numbers(changed(st, irreps=None), ps, full)
            errs['without the point group'] = max(rel(got[x], plain[x]) for x in plain)
            closed = SGGWCycle2.from_cycle(il).sigma()(zs)
            errs['SG-Gamma/W'] = rel(got['SG-Gamma/W'], [closed[:, p, p] for p in ps])
        if full:
            errs['whole list'] = rel(il.sigma()(zs), body)
            n, line = il.n, il.line1()(zs)
            dyson = np.linalg.inv(zs[:, None, None] * np.eye(n) - np.diag(il.e) - il.sigma1()(zs))
            upfolded = np.linalg.inv(zs[:, None, None] * np.eye(len(il.H1)) - il.H1)[:, :n, :n]
            errs['G^(1)'] = max(rel(dyson, line), rel(upfolded, line))
        ok &= check(max(errs.values()) < ROUTE_TOL, f'{name}: every route gives the same',
                    ', '.join(f'{k} {x:.1e}' for k, x in errs.items()))
    heavy = SGILCycle2(model(IRREPS, HEAVY[0]))
    root = heavy.cycle1_quasiparticle(HEAVY[1])
    d = rel([root.energy, root.weight], arrowhead_root(heavy, HEAVY[1]))
    ok &= check(d < ROUTE_TOL and 1 < root.weight < CLOSED_FORMS_Z_MAX, 'five other levels: cycle 1\'s quasiparticle '
                'with a weight above one', f'Z = {root.weight:.3f}, {d:.1e}')
    st, parts = water_starts['H2O from qsGW'], []
    for workers, chunk in ((1, 0.02), (2, 0.02), (1, None)):
        il = SGILCycle2(st, workers=workers)
        il.chunk_mb = chunk or il.chunk_mb
        near = il.sigma_near(st.nocc - 1)
        parts.append([near(points(st)), il.chi_at(0.35j), il.E])
    same = all(np.array_equal(a, b) for a, b in zip(*parts[:2]))
    apart = max(rel(a, b) for a, b in zip(parts[0], parts[2]))
    fork = '' if fork_available() else ' (no fork here)'
    return ok & check(same and apart < SAME, 'H2O from qsGW in small chunks: two forked workers = one, bitwise, and = '
                      f'large chunks{fork}', f'{apart:.1e}')


def check_crossing():
    """3. A shift that lifts the highest occupied level above mu: the occupied poles are those of the full cycle while
    its pole stays below mu. Where it crosses mu they are refused, and the full cycle raises its named flag."""
    st, cycles = model(IRREPS), []
    for x in LIFTS:
        shift = st.shift.copy()
        shift[1, 1] = x - st.e[1]
        cycles.append(changed(st, shift=shift))
    raised = [], []
    with collecting(raised[0]):
        full, few = SGILCycle2(cycles[0]), OccupiedCycle(cycles[0])
    with collecting(raised[1]), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        crossed = SGILCycle2(cycles[1])
    d = max(rel(few.density1(), full.density1()), rel(np.sort(few.E.real), np.sort(full.E.real[full.E.real < st.mu])))
    flags = [[x['flag'] for x in some] for some in raised] == [[], ['hedin_poles_crossed_mu']]
    return check(d < ROUTE_TOL and refused(lambda: OccupiedCycle(cycles[1]), 'below the chemical potential')
                 and np.count_nonzero(crossed.E.real < st.mu) == len(few.E) - 1
                 and flags and (full.crossed_mu, crossed.crossed_mu) == (0, 1),
                 'five levels, the highest occupied one lifted above mu: its pole held while it is below, else refused '
                 'or flagged',
                 f'{d:.1e}, highest poles {full.E.real[full.E.real < st.mu].max():.3f} Ha and '
                 f'{crossed.E.real[np.argmin(np.abs(crossed.E.real - st.mu))]:.3f} Ha from mu, the density\'s trace '
                 f'{np.trace(full.density1()).real:.3f} and {np.trace(crossed.density1()).real:.3f}')


def exact_level(h, eri, nocc, p):
    """Minus the ionization potential of full CI whose state has the largest weight of a_p on the ground state."""
    n = len(h)

    def solved(ne):
        h2, shape = fci.direct_spin1.absorb_h1e(h, eri, n, ne, 0.5), (comb(n, ne[0]), comb(n, ne[1]))
        return shape, *np.linalg.eigh([fci.direct_spin1.contract_2e(h2, x.reshape(shape), n, ne).ravel()
                                       for x in np.eye(shape[0] * shape[1])])
    shape, E, V = solved((nocc, nocc))
    _, E_ion, V_ion = solved((nocc, nocc - 1))
    ionized = fci.addons.des_b(V[:, 0].reshape(shape), n, (nocc, nocc), p).ravel()
    return E[0] - E_ion[np.argmax((V_ion.T @ ionized) ** 2)]


def pole(e, sigma, p, w):
    """The energy w with an eigenvalue of diag(e) + sigma(w) at w, the one of the level p, by iteration from w."""
    for _ in range(300):
        x, u = np.linalg.eig(np.diag(e) + sigma([w])[0])
        w, last = x[np.argmax(np.abs(u[p]))].real, w
        if abs(w - last) < 1e-14:
            break
    return w


def check_orders():
    """4. The orders against full CI."""
    full, rng = start_from_mf(rhf(*H4), 'H4'), np.random.default_rng(8)
    n, no, M = full.N, full.nocc, rng.normal(size=(full.N, full.N))
    P = np.diag((np.arange(n) < no).astype(float))
    v_hf = 2 * np.einsum('Qpq,Qrs,rs', full.B, full.B, P) - np.einsum('Qpr,Qqs,rs', full.B, full.B, P)
    h1, errors = np.diag(full.e) - v_hf, {}
    for x in STRENGTHS:
        B = np.sqrt(x) * full.B                                                 # the Hartree-Fock levels stay
        hf = changed(full, B=B, B_hf=B)

        def rough(C, e):
            D = C[:, :no] @ C[:, :no].T
            return 0.5 * np.einsum('Qpr,Qqs,rs', B, B, D) + 0.1 * x * (M + M.T), np.sqrt(0.5) * B
        exact = exact_level(h1 + (1 - x) * v_hf, np.einsum('Qpq,Qrs', B, B), no, no - 1)
        starts = {'Hartree-Fock': hf, 'COHSEX': cohsex_start(hf)[0], 'qsGW': qsgw_start(hf)[0],
                  'a rough one': static_starts._self_consistent(hf, 'rough', rough)[0]}
        for name, st in starts.items():
            il = SGILCycle2(st)
            change, (H, poles) = il.sigma_hf_change(), il.pole_blocks(il.F)
            H.pp = None                                                         # the bare exchange is in change
            lines = [lambda w: il.sigma1()(np.array(w)), lambda w: change + il.sigma_c_at(w, H, poles)]
            if name in ('qsGW', 'a rough one'):
                gw = SGGWCycle2.from_cycle(il)
                lines.append(lambda w: change + gw.sigma_c_at(w))
            w = [st.e[no - 1]]
            for line in lines:
                w.append(pole(st.e, line, no - 1, w[-1]))
            errors.setdefault(name, []).append(np.abs(np.array(w[1:]) - exact))
    ok = True
    for name, errs in errors.items():
        falls = np.log(errs[1] / errs[0]) / np.log(STRENGTHS[1] / STRENGTHS[0])
        first = 2 if name == 'a rough one' else 3
        ok &= check(np.all(np.abs(falls - (first + (np.arange(len(falls)) > 0))) < 0.15),
                    f'H4 from {name}: the error against full CI falls as x^{first} in cycle 1 and x^{first + 1} in '
                    'cycle 2', ', '.join(f'{method} {k:.2f} ({x:.1e} Ha at x = {STRENGTHS[1]})' for method, k, x in
                                         zip(('cycle 1', 'SG-I/L', 'SG-Gamma/W'), falls, errs[1])))
    return ok


def rpa(B, e, no, s):
    """(Omega, X + Y) of the direct RPA's excitations over the factors B, from its symmetric form."""
    D, ph = (e[no:][None, :] - e[:no][:, None]).ravel(), B[:, :no, no:].reshape(len(B), -1)
    om2, Z = np.linalg.eigh(np.sqrt(D)[:, None] * (np.diag(D) + 2 * s * ph.T @ ph) * np.sqrt(D))
    return np.sqrt(om2), np.sqrt(D)[:, None] * Z / om2 ** 0.25


def screened(B, e, no, s):
    """W(0)_pq,rs = (pq|rs) - 2 s sum_S M^S_pq M^S_rs / Omega_S from the direct RPA's excitations S."""
    Om, XpY = rpa(B, e, no, s)
    M = np.tensordot(B, B[:, :no, no:].reshape(len(B), -1) @ XpY, (0, 0))
    return np.einsum('Qpq,Qrs->pqrs', B, B) - 2 * s * np.einsum('pqS,rsS->pqrs', M / Om, M)


def cohsex_part(B, st):
    """COHSEX's self-energy less Hartree-Fock's: exchange with W(0) - v over the factors B, and half of it as hole."""
    more = screened(B, st.e, st.nocc, st.spin) - np.einsum('Qpq,Qrs->pqrs', B, B)
    return 0.5 * np.einsum('prrq->pq', more) - np.einsum('piqi->pq', more[:, :st.nocc][..., :st.nocc])


def qsgw_part(B, st):
    """qsGW's static self-energy over the factors B at the levels of st."""
    Om, XpY = rpa(B, st.e, st.nocc, st.spin)
    return SelfEnergySolver(st.e, df_coeff=B, spin_mode='restricted').static_self_energy_matrix(
        st.nocc, Om, B[:, :st.nocc, st.nocc:].reshape(len(B), -1) @ XpY, flow=QSGW_SRG_FLOW, n_workers=1)


def by_definition(system, hf, st, part):
    """The largest difference of the start st made from hf from its definition: levels and orbitals, U = W(0), the shift
    and the factors it hands on. The terms of v take the system's own factors, and W(0) and part(B, st), the start's
    self-energy less Hartree-Fock's, the factors B that hf keeps."""
    no, turn = st.nocc, hf.C.T @ st.C
    h, v, B = st.C.T @ system.h @ st.C, st.C.T @ system.B @ st.C, turn.T @ hf.B @ turn
    fock = h + st.spin * np.einsum('Qpq,Qii->pq', v, v[:, :no, :no]) - np.einsum('Qpi,Qiq->pq', v[..., :no], v[:, :no])
    U = np.einsum('Xpq,Xrs->pqrs', st.B_x, st.B_x)
    return max(np.abs(fock + part(B, st) - np.diag(st.e)).max(), np.abs(U - screened(B, st.e, no, st.spin)).max(),
               np.abs(fock - np.diag(st.e) - st.shift).max(), np.abs(st.B - B).max(), np.abs(st.B_hf - v).max())


def check_starts(mf_small, hf_small):
    """5. The starts against their definitions."""
    mf = scf.RHF(gto.M(atom=WATER, basis='6-31g', symmetry=True, verbose=0))
    mf.conv_tol, mf.conv_tol_grad = 1e-13, 1e-10
    mf.run()
    systems, hf = {}, {}
    for name, (adapted, ncore, irreps, cut) in {'frozen': (True, 1, True, None), 'spin': (False, 1, False, None),
                                                'cut': (True, 1, True, HARD_CUT), 'all': (True, 0, True, None)}.items():
        systems[name] = from_pyscf(mf, 'H2O', spin_adapted=adapted, ncore=ncore, irreps=irreps)
        hf[name] = Start.from_system(systems[name], 'HF', Numerics(hedin=dict(factor_cut=cut)))
    made = {name: cohsex_start(hf[name]) for name in ('frozen', 'spin', 'cut')}
    errs = [by_definition(systems[name], hf[name], st, cohsex_part) for name, (st, _) in made.items()]
    one, info = made['frozen']
    pairs, kept = np.abs(np.repeat(one.e, 2) - made['spin'][0].e).max(), [len(hf[x].B) for x in ('cut', 'frozen')]
    ok = check(max(*errs, pairs) < LEVEL_TOL and info.error < CLOSED_FORMS_START_TOL and one.irreps is not None
               and kept[0] < kept[1] / 4, 'COHSEX, H2O/6-31G with a frozen core: its definition in spatial and in spin '
               f'orbitals and with {kept[0]} of {kept[1]} factors, the same levels',
               ', '.join(f'{x:.1e}' for x in (*errs, pairs)) + f' Ha, {info.iterations} iterations')
    system, rows = from_pyscf(mf_small, 'H2O', spin_adapted=False, ncore=1, irreps=False), []
    for start in (hf_small, Start.from_system(system, 'HF', Numerics(hedin=dict(factor_cut=1e-10)))):
        il = SGILCycle2(cohsex_start(start)[0])
        rows.append([il.cycle1_quasiparticle(il.nocc - 1).energy, il.quasiparticle(il.nocc - 1)[0].energy])
    apart = np.abs(np.subtract(*rows)).max()
    ok &= check(apart < LEVEL_TOL, 'COHSEX, H2O/STO-3G: cycle 1 and SG-I/L in spatial and in spin orbitals',
                f'{apart:.1e} Ha')
    st, info = qsgw_start(hf['all'])
    e = qsgw_eigenvalues(mf, mf.mol, numerics=Numerics(qsgw=dict(tol=1e-9, dm_tol=1e-9, max_cycle=100)))[0]
    d, few = np.abs(st.e - e).max(), qsgw_start(hf['cut'])[0]
    errs = [by_definition(systems[x], hf[x], start, qsgw_part) for x, start in (('all', st), ('cut', few))]
    ok &= check(d < 1e-7 and max(errs) < LEVEL_TOL, 'qsGW, H2O/6-31G: the levels of qsgw_eigenvalues, and its '
                f'definition, also with {kept[0]} factors and a frozen core',
                f'{d:.1e}, {errs[0]:.1e}, {errs[1]:.1e} Ha, {info.iterations} iterations')
    errs = []
    for a in (0.25, 0.0):
        ks = dft.RKS(mf.mol)
        ks.xc, ks.grids.level, ks.conv_tol = 'PBE0' if a else 'PBE,PBE', 4, 1e-12
        ks.kernel()
        free, frozen = pbeh_start(hf['all'], mf, 0, a)[0], pbeh_start(hf['cut'], mf, 1, a)[0]
        orbitals, turn = mf.mo_coeff[:, 1:] @ frozen.C, hf['cut'].C.T @ frozen.C
        F, full = (orbitals.T @ x.get_fock(dm=density(mf, 1, frozen)) @ orbitals for x in (ks, mf))
        U, v = (np.einsum('Xpq,Xrs->pqrs', x, x) for x in (frozen.B_x, turn.T @ hf['cut'].B @ turn))
        errs.append((np.abs(ks.mo_energy - free.e).max(), np.abs(F - np.diag(frozen.e)).max(),
                     np.abs(full - np.diag(frozen.e) - frozen.shift).max(), np.abs(U - a * v).max()))
    errs = np.max(errs, axis=0)
    ok &= check(errs[0] < 1e-7 and errs[1:].max() < 1e-8, 'PBE0 and PBE, H2O/6-31G: pyscf\'s levels, and with a frozen '
                f'core and {kept[0]} factors pyscf\'s Kohn-Sham matrix, the shift and U',
                ', '.join(f'{x:.1e}' for x in errs) + ' Ha')
    return ok


def density(mf, ncore, st):
    """The density matrix in the atomic orbitals of a start of mf's molecule with the core of mf."""
    filled = np.hstack([mf.mo_coeff[:, :ncore], mf.mo_coeff[:, ncore:] @ st.C[:, :st.nocc]])
    return 2.0 * filled @ filled.T


def check_refusals(mf, hf):
    """6. Refusals and the end of the iterations."""
    st, n = model(IRREPS), 5
    mixed, uneven = np.ones((1, n, n)), np.triu(np.ones((n, n)))
    ks = dft.RKS(mf.mol).run()
    spin, zs = changed(hf, spin=1), points(st)
    c2 = scf.RHF(gto.M(atom='C 0 0 0; C 0 0 1.248', basis='6-31g', symmetry=True, verbose=0)).run(conv_tol=1e-12)
    c2 = Start.from_system(from_pyscf(c2, 'C2', spin_adapted=True, ncore=2), 'HF',
                           Numerics(hedin=dict(factor_cut=None)))
    out = {'an (H) start': refused(lambda: SGILCycle2(changed(hf, kind='H')), 'takes an (HF) or a static start'),
           'another coupling': refused(lambda: SGILCycle2(st, coupling=0.5), 'at the coupling 1'),
           'U without its kind': refused(lambda: changed(hf, B_x=hf.B), "belong to a 'static' start"),
           'a shift without its kind': refused(lambda: changed(hf, shift=0 * hf.B[0]), "belong to a 'static' start"),
           'a shift that is not symmetric': refused(lambda: changed(st, shift=uneven, irreps=None), 'symmetric'),
           'a shift between irreps': refused(lambda: changed(st, shift=np.ones((n, n))), 'couples orbitals of two'),
           'a factor of U in two pair irreps': refused(lambda: changed(st, B_x=mixed), 'a factor in B_x'),
           'cycle 1 of its own class': refused(lambda: Cycle1(st), "got 'static'"),
           'casida_t0': refused(lambda: casida_t0(st), "got 'static'"),
           'the pair response': refused(lambda: PairResponse(st, None, True, True), "got 'static'"),
           'CB-B2': refused(lambda: CBB2Cycle2(st), "'static'"),
           'a diagram at finite beta': refused(lambda: evaluator.sigma(None, st, zs, 10.0), "got 'static'"),
           'a diagram at T = 0': refused(lambda: orderings.sigma(None, st, zs), "got 'static'"),
           'C2 from qsGW, unstable': refused(lambda: SGILCycle2(qsgw_start(c2)[0]), 'squared excitation energy -',
                                             UnstableStart),
           'a start from a static one': refused(lambda: cohsex_start(st), 'is made from an (HF) start'),
           'qsGW in spin orbitals': refused(lambda: qsgw_start(spin), 'a closed shell in spatial orbitals'),
           'PBEh in spin orbitals': refused(lambda: pbeh_start(spin, mf, 1, 0.5), 'a closed shell in spatial orbitals'),
           'a fraction above 1': refused(lambda: pbeh_start(hf, mf, 1, 1.5), 'between 0 and 1'),
           'PBEh without orbitals': refused(lambda: pbeh_start(changed(hf, C=None), mf, 1, 0.5), 'needs the orbitals'),
           'another frozen core': refused(lambda: pbeh_start(hf, mf, 0, 0.5), 'orbitals above 0'),
           'orbitals that are not Hartree-Fock\'s': refused(lambda: pbeh_start(hf, ks, 1, 0.5), 'Hartree-Fock matrix')}

    def ends(**constants):
        with mock.patch.multiple(static_starts, **constants):
            return cohsex_start(hf)
    out['no gap'] = refused(lambda: ends(HEDIN_GAP_MIN=10.0), 'has no gap')
    out['too few iterations'] = refused(lambda: ends(CLOSED_FORMS_START_MAX_ITER=3), 'in 3 iterations', RuntimeError)
    out['no accuracy to accept'] = refused(lambda: ends(CLOSED_FORMS_START_TOL=0.0, CLOSED_FORMS_START_ACCEPT=0.0,
                                                        CLOSED_FORMS_START_MAX_ITER=40), 'in 40', RuntimeError)
    ok = check(all(out.values()), 'refused with the right reason: ' + ', '.join(out),
               ', '.join(k for k, x in out.items() if not x) or 'all')
    lowest = SGILCycle2(cohsex_start(c2)[0]).Om[0]
    ok &= check(lowest > 0, 'C2/6-31G from COHSEX has real excitation energies', f'the lowest {lowest:.4f} Ha')
    (a, one), (b, two) = cohsex_start(hf), ends(CLOSED_FORMS_START_TOL=0.0)
    d = np.abs(a.e - b.e).max()
    return ok & check(d < LEVEL_TOL and one.iterations < two.iterations < 60 and two.error < 1e-12
                      and max(one.left, two.left) < LEVEL_TOL,
                      'iterations that rounding alone still moves end by themselves, with the same levels',
                      f'{one.iterations} and {two.iterations} iterations, errors {one.error:.1e} and {two.error:.1e}, '
                      f'levels {d:.1e} Ha apart')


def run():
    warnings.simplefilter('error', np.exceptions.ComplexWarning)
    t0, ok = time.time(), True
    with blas_single_threaded(min_threads=1):
        mf, hf = water('sto-3g')
        starts = {'H2O from COHSEX': cohsex_start(hf)[0], 'H2O from qsGW': qsgw_start(hf)[0],
                  'H2O from PBEh(0.5)': pbeh_start(hf, mf, 1, 0.5)[0]}
        for part in ((check_hartree_fock,), (check_vertex,), (check_routes, starts), (check_crossing,), (check_orders,),
                     (check_starts, mf, hf), (check_refusals, mf, hf)):
            t = time.time()
            ok &= part[0](*part[1:])
            print(f'    {part[0].__name__} {time.time() - t:.1f} s', flush=True)
    print(f'{time.time() - t0:.1f} s')
    print('ALL PASSED' if ok else 'FAILURES DETECTED')
    return ok


def test_hedin_closed_forms_other_starts():
    assert run()


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
