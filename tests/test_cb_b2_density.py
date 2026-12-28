"""The density update of CB-B2 (`closed_forms.cb_b2_cycle2`, the option `density`): the static term Sigma_HF takes cycle
1's density gamma^(1) in place of the start's gamma_HF,

    Sigma^(2) - Sigma^(0) = Delta + Sigma_A + Sigma_B,
    Delta_pq = sum_rs [2 (pq|rs) - (pr|sq)] (gamma^(1) - gamma_HF)_rs,

with gamma^(1) to first order in cycle 1's self-energy Sigma^(1) ('first') or of its whole line G^(1) ('whole').

Symbols as in the module: e the start's levels, mu the middle of the gap, G^(0) the start line, lambda the coupling of
H(lambda) = f + lambda (H - f) at fixed levels. A variant is (the kernel's response, the closing response, the vertex
end). "The explicit sum" is Delta's sum over the four-index integrals. The checks:

1. 'whole' against SG-I/L's density of G^(1) (`SGILCycle2.density1`, from the eigenvectors of its upfolded matrix) and
   the static term against SG-I/L's (`sigma_hf_change`), with the density's symmetric part and as it stands: H2O/6-31G,
   the same with its response factors cut, C2/STO-3G, whose TDHF has a pair of excitations of negative norm, and H4 at
   the couplings -0.3 and 0.4 + 0.3i.
2. 'first' on the same starts against the integral of G^(0) Sigma^(1) G^(0) along Re z = mu on 200 nodes, with
   Sigma^(1) from milestone 1's poles (`Cycle1`) or, at a coupling, from SG-I/L's, its symmetric part, and its trace
   against zero.
3. The static term against the explicit sum on the start with cut response factors, whose integrals differ from the full
   ones that this term takes. The density is a random matrix, which also shows that the matrix given is used as it is.
4. The coupling expansion on H4/STO-3G at the start's levels, by a circle of complex lambda. The lambda^2 coefficient
   of both densities is the exact second-order density, from perturbation theory in all determinants. The lambda^3 and
   lambda^4 coefficients of Delta are the diagrams of its definition on the symbolic backend, for 'first'
   (symmetrized) and for 'whole', which first differ at lambda^5. And Sigma^(2) - Sigma^(0) with P-dyn and BSE(2)'s
   response is, with either kernel, the exact self-energy's two diagrams at lambda^2 and its 14 at lambda^3. Without
   the update four of the 14 are missing.
5. What the update changes and what not, for the ten variants at cycle 1's levels on H4 and LiH/STO-3G with 'first' by
   name: Delta is the explicit sum on the density of cycle 1 from the start's levels, the same for all ten. The pole
   lists stay bit for bit. `sigma`, `sigma_diagonal` (also of the vertex's parts alone) and the self-energies that
   `quasiparticles` returns are the lists plus Delta. The three middle orbitals' roots (`quasiparticles`, and
   `quasiparticle` alone) solve w = e_p + Delta_pp + Sigma_c,pp(w) with Z = 1 / (1 - Sigma_c,pp'(w)). For the four
   variants with BSE(2)'s response, whose lists have no double poles, they are the root nearest e_p + Delta_pp with Z in
   [0.5, 2] among all roots.
6. The option on H4. Without it, and with a density change of zero, the static term is zero and the roots are the same
   bits. The matrix of `cycle1_density` gives the same as its name, also at a coupling, and every orbital's
   self-energy has its Delta_pp. `sigma` takes a matrix's symmetric part, or the matrix as it stands with
   hermitian=False. An orbital without a root keeps the level e_p + Delta_pp. Refused, each with its reason: an unknown
   name, a matrix of another shape, of words or booleans, with a nan or an imaginary part, the density itself in place
   of its change, a density with closure 'dyson', grids that do not converge, a whole line with a pole on the wrong side
   of mu (three levels), and a start with an unstable TDHF, which the variant without the density does not need.

Measured on one thread (5 s, 0.15 GB, 2026-12-28), absolute (energies in Ha):
| check | measured | bar |
|---|---|---|
| 1. 'whole' and its static term against SG-I/L's | 4.4e-15, 1.6e-15 | DENSITY_TOL |
| 2. 'first' against the integral, its trace | 2.9e-15, 5.1e-16 | DENSITY_TOL |
| 3. the static term against the explicit sum | 2.3e-14 | DENSITY_TOL |
| 4. lambda^2 of both densities against the exact one | 1.5e-13 | ORDER_TOL |
| 4. Delta against its diagrams, 'first' and 'whole' at lambda^5 | 7.2e-16, 2.1e-4 apart | ORDER_TOL, above 1e-5 |
| 4. Sigma^(2) against the exact diagrams, its miss without the update against Delta's | 1.6e-16, 1.3e-16 | ORDER_TOL |
| 5. Delta and the self-energies, the roots' residual and Z, the rule's root | 1.3e-15, 6.3e-14, 8.9e-16 | ROOT_TOL |
| 6. `sigma` on a matrix that is not symmetric, the level without a root | 1.3e-15, 1.1e-16 | DENSITY_TOL |

Run: python tests/test_cb_b2_density.py, or under pytest.
"""
import os
import sys
import time
import warnings
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
import numpy as np  # noqa: E402
from pyscf import ao2mo, fci  # noqa: E402
from test_cb_b2_cycle2 import H4, LIH, VARIANTS, all_roots, by_order, diagonal_at, most, points, rule  # noqa: E402
from test_cb_b2_negative_norm import c2_start  # noqa: E402
from test_hedin_closed_forms_cycle2 import H2O, rhf, start_from_mf  # noqa: E402
from test_hedin_closed_forms_negative_norm import two_levels  # noqa: E402
from test_hedin_cycles_matsubara import check  # noqa: E402
from src.Base.numerics.constants import CLOSED_FORMS_Z_MAX  # noqa: E402
from src.Base.utils.grids.grids import gauss_legendre_grid  # noqa: E402
from src.SingleReference.HedinCycles.closed_forms import CBB2Cycle2, Cycle1, SGILCycle2, Start  # noqa: E402
from src.SingleReference.HedinCycles.closed_forms import cb_b2_cycle2  # noqa: E402
from src.SingleReference.HedinCycles.closed_forms.casida import UnstableStart  # noqa: E402
from src.SingleReference.HedinCycles.closed_forms.cb_b2_cycle2 import (DENSITIES, cycle1_density,  # noqa: E402
                                                                       cycle1_levels, static_kernel_blocks)
from src.SingleReference.HedinCycles.closed_forms.diagrams import orderings  # noqa: E402
from src.SingleReference.HedinCycles.closed_forms.diagrams.exact import sigma_diagrams  # noqa: E402
from src.SingleReference.HedinCycles.closed_forms.diagrams.symbolic import SymbolicBackend  # noqa: E402

DENSITY_TOL = 1e-12
ORDER_TOL = 1e-11
ROOT_TOL = 1e-11
#: the cut of the response factors, relative to the largest eigenvalue of the integrals
FACTOR_CUT = 1e-2
#: the starts and couplings of checks 1 and 2
DENSITY_CASES = (('H2O/6-31G', 1.0), ('H2O/6-31G, cut', 1.0), ('C2/STO-3G', 1.0), ('H4/STO-3G', -0.3),
                 ('H4/STO-3G', 0.4 + 0.3j))


def occupations(st):
    return np.diag((np.arange(st.N) < st.nocc).astype(float))


def largest(*arrays):
    return most(*[np.abs(x).max() for x in arrays])


def starts():
    out = {name: start_from_mf(rhf(*system), name) for name, system in
           (('H4/STO-3G', H4), ('LiH/STO-3G', LIH), ('H2O/6-31G', (H2O[0], '6-31g')))}
    out['C2/STO-3G'] = c2_start()
    st = out['H2O/6-31G']
    size = (st.B ** 2).sum(axis=(1, 2))                             # the eigenvalues of the integrals' (pq),(rs) matrix
    out['H2O/6-31G, cut'] = Start('HF', st.e, st.mu, st.nocc, st.B[size > FACTOR_CUT * size.max()], st.B_hf, 2, st.name)
    return out


def explicit_sum(st, change):
    """Delta_pq = sum_rs [2 (pq|rs) - (pr|sq)] change_rs over the start's full integrals."""
    v = st.eri(hf=True)
    return 2.0 * np.einsum('pqrs,rs->pq', v, change) - np.einsum('prsq,rs->pq', v, change)


def noise(n):
    """A random change of the density (n, n), not symmetric, of trace zero."""
    out = np.random.default_rng(3).standard_normal((n, n))
    return out - np.eye(n) * np.trace(out) / n


# ------------------------------------------------------------------------------------------------- checks
def check_whole(cases):
    ok = True
    for name, coupling in DENSITY_CASES:
        st = cases[name]
        sg = SGILCycle2(st, coupling=coupling)
        change = cycle1_density(st, 'whole', coupling)
        c = CBB2Cycle2(st, kernel='L0', response='L0', coupling=coupling, density='whole')
        d_rho = largest(change - (sg.density1(hermitian=False) - occupations(st)), c.density1() - sg.density1())
        d_hf = largest(*[c.sigma_hf_change(h) - sg.sigma_hf_change(h) for h in (True, False)])
        ok &= check(most(d_rho, d_hf) < DENSITY_TOL and np.isrealobj(change) == np.isrealobj(coupling),
                    f"{name}, coupling {coupling:g}: 'whole' = SG-I/L's density of G^(1), and the static term its own",
                    f'{d_rho:.1e}, {d_hf:.1e} (electrons gained {2 * np.trace(change).real:+.4f}, largest asymmetry '
                    f'{largest(change - change.T):.1e})')
    return ok


def check_first(cases):
    ok = True
    w, weights = gauss_legendre_grid(200, 1.0)
    for name, coupling in DENSITY_CASES:
        st = cases[name]
        z = st.mu + 1j * np.concatenate([w, -w])
        g = 1.0 / (z[:, None] - st.e)
        s1 = Cycle1(st).sigma() if coupling == 1.0 else SGILCycle2(st, coupling=coupling).sigma1()
        want = np.einsum('w,wp,wpq,wq->pq', np.tile(weights, 2), g, s1(z), g) / (2.0 * np.pi)
        got = cycle1_density(st, 'first', coupling)
        err, trace = largest(got - 0.5 * (want + want.T)), abs(np.trace(got))
        ok &= check(most(err, trace) < DENSITY_TOL and np.isrealobj(got) == np.isrealobj(coupling),
                    f"{name}, coupling {coupling:g}: 'first' = the integral of G^(0) Sigma^(1) G^(0), and keeps the "
                    'electrons', f'{err:.1e}, trace {trace:.1e} (largest element {largest(got):.1e})')
    return ok


def check_static(cases):
    st = cases['H2O/6-31G, cut']
    change = noise(st.N)
    c = CBB2Cycle2(st, kernel='L0', response='L0', density=change)
    err = largest(*[c.sigma_hf_change(h) - explicit_sum(st, 0.5 * (change + change.T) if h else change)
                    for h in (True, False)])
    apart = largest(st.eri() - st.eri(hf=True))
    return check(err < DENSITY_TOL and apart > 1e-3,
                 f'{st.name}, response factors cut: the static term = the explicit sum over the full integrals, on a '
                 'given density', f"{err:.1e} (the response factors' integrals are up to {apart:.1e} Ha from them)")


def second_order_density(mf):
    """The lambda^2 coefficient of the exact density of H(lambda) = f + lambda (H - f) per spin (n, n) for a closed
    shell, from Hartree-Fock: Rayleigh-Schroedinger perturbation theory in all determinants, by pyscf's FCI."""
    C, n, nel = mf.mo_coeff, len(mf.mo_energy), (mf.mol.nelectron // 2,) * 2
    f, eri = np.diag(mf.mo_energy), ao2mo.restore(1, ao2mo.kernel(mf.mol, mf.mo_coeff), len(mf.mo_energy))
    v2 = fci.direct_spin1.absorb_h1e(C.T @ mf.get_hcore() @ C - f, eri, n, nel, 0.5)            # H - f
    gap = fci.direct_spin1.make_hdiag(f, np.zeros_like(eri), n, nel).reshape(fci.cistring.num_strings(n, nel[0]), -1)
    gap = gap - gap[0, 0]                                           # f's energies above Hartree-Fock's, the first one
    psi0 = np.where(gap == 0.0, 1.0, 0.0)
    gap[0, 0] = np.inf
    first = fci.direct_spin1.contract_2e(v2, psi0, n, nel)
    psi1 = -first / gap
    psi2 = (first[0, 0] * psi1 - fci.direct_spin1.contract_2e(v2, psi1, n, nel)) / gap
    d00, d11, d02 = (fci.direct_spin1.trans_rdm1(x, y, n, nel) for x, y in ((psi0, psi0), (psi1, psi1), (psi0, psi2)))
    return 0.5 * (d11 - (psi1 ** 2).sum() * d00 + d02 + d02.T)


def check_orders(cases):
    st = cases['H4/STO-3G']
    ns = SimpleNamespace(e=st.e, nocc=st.nocc, spin=st.spin, N=st.N, eri=lambda hf=True: st.eri(hf))
    radius, npts = 0.3, 32
    lams = radius * np.exp(2j * np.pi * np.arange(npts) / npts)

    def coef(f, k):
        return (np.fft.fft(np.array(f), axis=0) / npts)[k] / radius ** k
    change = {which: [cycle1_density(st, which, lam) for lam in lams] for which in DENSITIES}
    second = second_order_density(rhf(*H4))
    err = largest(*[coef(change[which], 2) - second for which in DENSITIES])
    ok = check(err < ORDER_TOL, 'H4/STO-3G: lambda^2 of both densities = the exact second-order density',
               f'{err:.1e} (largest element {largest(second):.1e}, between an occupied and an empty orbital '
               f'{largest(second[:st.nocc, st.nocc:]):.1e})')

    alg = SymbolicBackend(4, 1)
    G0 = alg.line0
    K = alg.kernel(lambda g: alg.sigma_h(g) + alg.sigma_x(g), G0)
    line = alg.dyson(alg.sigma_il(G0, alg.apply_kernel(K, alg.solve_l(G0, K)))) - G0        # G^(1) - G^(0)
    ref = by_order(alg.sigma_h(line) + alg.sigma_x(line))
    delta = {which: [CBB2Cycle2(st, None, 'L0', 'L0', coupling=lam, density=d).sigma_hf_change(which == 'first')
                     for lam, d in zip(lams, change[which])] for which in DENSITIES}
    err = largest(*[coef(delta[which], k) for which in DENSITIES for k in range(3)])
    for k in (3, 4):
        want = orderings.sigma_sum(ref[k], ns, np.array([st.mu + 0.4j]))[0]
        err = most(err, largest(coef(delta['whole'], k) - want, coef(delta['first'], k) - 0.5 * (want + want.T)))
    fifth = largest(coef(delta['whole'], 5) - coef(delta['first'], 5))
    ok &= check(err < ORDER_TOL and sorted(ref) == [3, 4] and fifth > 1e-5,
                "H4/STO-3G: Delta starts at lambda^3, and lambda^3 and lambda^4 are its diagrams for both densities",
                f'{err:.1e} ({len(ref[3])} and {len(ref[4])} diagrams, at lambda^5 the two differ by {fifth:.1e})')

    exact = {k: sigma_diagrams(k, 'HF') for k in (2, 3)}
    z = points(SimpleNamespace(e=st.e, nocc=st.nocc))[:2]
    want = {k: orderings.sigma_sum(exact[k], ns, z) for k in exact}
    for kernel in ('L0', 'L1'):
        blocks = static_kernel_blocks(st.e, st.B, st.nocc, kernel)
        vals = {'first': [], None: []}
        for lam, d in zip(lams, change['first']):
            for density in vals:
                c = CBB2Cycle2(st, None, kernel, 'L2', 'dyn', [lam ** 2 * M for M in blocks], coupling=lam,
                               density=None if density is None else d)
                vals[density].append(c.sigma_hf_change() + c.sigma_c_at(z))
        err = largest(*[coef(vals['first'], k) - want[k] for k in want])
        left_out = coef(vals[None], 3) - want[3] + orderings.sigma_sum(ref[3], ns, z)
        four = largest(coef(delta['first'], 3))
        ok &= check(most(err, largest(left_out)) < ORDER_TOL and len(exact[3].terms) == 14 and len(ref[3]) == 4,
                    f"H4/STO-3G, kernel '{kernel}', P-dyn and BSE(2)'s response: with the update all 14 exact diagrams "
                    'at lambda^3, without it the four of Delta are missing',
                    f'{err:.1e}, {largest(left_out):.1e} (the four add up to {four:.1e} Ha)')
    return ok


def check_roots(cases):
    ok = True
    for name in ('H4/STO-3G', 'LiH/STO-3G'):
        st = cases[name]
        lev, delta = cycle1_levels(st)[0], explicit_sum(st, cycle1_density(st))
        kernels = {k: static_kernel_blocks(lev, st.B, st.nocc, k) for k in ('L0', 'L1')}
        ps = (st.nocc - 2, st.nocc - 1, st.nocc)
        same, parts, resid, chosen, moved = True, 0.0, 0.0, 0.0, 0.0
        for kernel, resp, vertex in VARIANTS:
            old, new = (CBB2Cycle2(st, lev, kernel, resp, vertex, static_kernel=kernels[kernel], density=d)
                        for d in (None, 'first'))
            z = points(new)
            parts = most(parts, largest(new.sigma_hf_change() - delta, new.sigma()(z) - old.sigma_c()(z) - delta))
            for some in (('pp',), ('b', 'c'))[:2 if vertex == 'dyn' else 1]:
                for p, (_, sig) in zip(ps, new.quasiparticles(ps, parts=some)):
                    want = old.sigma_diagonal(p, parts=some)(z) + delta[p, p]
                    parts = most(parts, largest(sig(z) - want, new.sigma_diagonal(p, parts=some)(z) - want))
            for p, (pos, res, pairs, _), (pos2, res2, pairs2, _), (root, sig) in zip(
                    ps, old.sigma_c_diagonals(ps), new.sigma_c_diagonals(ps), new.quasiparticles(ps)):
                same &= all(np.array_equal(a, b) for a, b in zip((pos, res) + pairs, (pos2, res2) + pairs2))
                want = diagonal_at(pos, res, pairs, z) + delta[p, p]
                parts = most(parts, *[largest(got(z)[:, 0, 0] - want) for got in (sig, new.sigma_diagonal(p))])
                level, w = st.e[p] + delta[p, p], np.array([root.energy])
                a, b, A = pairs
                slope = -(res / (w - pos) ** 2).sum() - (A * (1 / (w - a) + 1 / (w - b)) / ((w - a) * (w - b))).sum()
                resid = most(resid, abs(root.energy - level - diagonal_at(pos, res, pairs, w)[0]),
                             abs(root.weight * (1.0 - slope) - 1.0), abs(new.quasiparticle(p)[0].energy - root.energy))
                if resp == 'L2':
                    assert not len(a)
                    roots, Z = all_roots(pos, res, level)
                    chosen = most(chosen, abs(roots[rule(roots, Z, level, CLOSED_FORMS_Z_MAX)[0]] - root.energy))
                moved = max(moved, abs(root.energy - old.quasiparticles([p])[0][0].energy))
        ok &= check(same and most(parts, resid, chosen) < ROOT_TOL,
                    f'{name}: ten variants, one Delta, the pole lists stay, every self-energy = lists + Delta, and the '
                    "roots solve the new equation (with BSE(2)'s response the rule's among all)",
                    f'{parts:.1e}, {resid:.1e}, {chosen:.1e} (the roots move by up to {27211.386 * moved:.0f} meV)')
    return ok


def refused(error, why, **options):
    """Whether CBB2Cycle2 raises the error with why in its message for these options."""
    try:
        CBB2Cycle2(**options)
    except error as err:
        return why in str(err)
    return False


def check_option(cases):
    st = cases['H4/STO-3G']
    ps, n = range(st.N), st.N
    first = cycle1_density(st)
    runs = {name: CBB2Cycle2(st, density=d) for name, d in
            (('none', None), ('zero', np.zeros((n, n))), ('first', 'first'), ('matrix', first + 0j))}
    rows = {name: c.quasiparticles(ps) for name, c in runs.items()}
    roots = {name: [(r.energy, r.weight) for r, _ in got] for name, got in rows.items()}
    default = [(r.energy, r.weight) for r, _ in CBB2Cycle2(st).quasiparticles(ps)]
    plain, delta = runs['none'], np.diag(explicit_sum(st, first))
    ok = check(roots['none'] == roots['zero'] == default and roots['first'] == roots['matrix'] != default
               and not plain.sigma_hf_change().any() and np.array_equal(plain.density1(), occupations(st))
               and np.isrealobj(runs['matrix'].sigma_hf_change())
               and largest([sig.static[0, 0] - delta[p] for p, (_, sig) in zip(ps, rows['first'])]) < DENSITY_TOL,
               "H4/STO-3G: no static term without the option, and every orbital's with the name 'first' or its matrix")

    weak, change = CBB2Cycle2(st, response='L0', coupling=0.7, density='first'), noise(n)
    given = CBB2Cycle2(st, response='L0', density=change)
    err = largest(*[given.sigma(h).static - explicit_sum(st, 0.5 * (change + change.T) if h else change)
                    for h in (True, False)])
    with mock.patch.object(cb_b2_cycle2, 'paired_root', side_effect=RuntimeError('no root')):
        lost = [r for r, _ in runs['first'].quasiparticles(ps)]
    level = largest([r.level - e for r, e in zip(lost, st.e + delta)])
    ok &= check(np.array_equal(weak.density, cycle1_density(st, 'first', 0.7)) and most(err, level) < DENSITY_TOL
                and all(np.isnan(r.energy) for r in lost),
                "H4/STO-3G: the name takes the coupling, sigma the matrix's symmetric part or as it stands, and an "
                'orbital without a root keeps its level with Delta', f'{err:.1e}, {level:.1e}')

    hole, words, mixed = np.zeros((n, n)), [['a'] * n] * n, first + 1e-3j * np.eye(n)
    hole[0, 1] = np.nan
    said = {what: refused(ValueError, why, start=st, density=d) for what, why, d in
             (('a name', "'second' is not one of", 'second'), ('a shape', 'finite numbers', np.zeros((2, 2))),
              ('words', 'finite numbers', words), ('booleans', 'finite numbers', np.zeros((n, n), dtype=bool)),
              ('a nan', 'finite numbers', hole), ('an imaginary part', 'imaginary part', mixed),
              ('the density itself', 'not the density itself', runs['first'].density1()))}
    said["closure 'dyson'"] = refused(ValueError, 'its own line', start=st, kernel='L1', response='TDHF',
                                       closure='dyson', density='first')
    with mock.patch.object(cb_b2_cycle2, 'CLOSED_FORMS_DENSITY_GRIDS', (4, 6)):
        said['coarse grids'] = refused(RuntimeError, 'does not converge with 6 nodes', start=st, density='whole')
    B = np.array([[[-0.9, -0.4, -0.6], [-0.4, -1.2, 0.2], [-0.6, 0.2, 0.5]]])
    crossed = Start('HF', np.array([-0.3, 0.2, 0.6]), -0.05, 1, B, B, 2, 'three levels')
    said['a crossed pole'] = (SGILCycle2(crossed).f.sum() == 4.0 and np.isfinite(cycle1_density(crossed)).all()
                               and refused(RuntimeError, 'crossed mu', start=crossed, density='whole'))
    soft = dict(start=two_levels(0.55), levels=[-0.5, 0.5], response='L0')
    said['an unstable start'] = (np.isfinite(CBB2Cycle2(**soft).quasiparticles([0])[0][0].energy) and all(
        refused(UnstableStart, "made at the start's levels", density=d, **soft) for d in DENSITIES))
    ok &= check(all(said.values()), f"refused, each with its reason: {', '.join(said)}",
                ', '.join(what for what, good in said.items() if not good))
    return ok


def run():
    t0 = time.time()
    ok = True
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        warnings.simplefilter('error', np.exceptions.ComplexWarning)
        cases = starts()
        for f in (check_whole, check_first, check_static, check_orders, check_roots, check_option):
            t1 = time.time()
            print(f.__name__)
            ok &= f(cases)
            print(f'  ({time.time() - t1:.1f} s)')
    print(f'{time.time() - t0:.1f} s')
    return ok


def test_cb_b2_density():
    assert run()


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
