"""CB-B2 (`closed_forms.cb_b2_cycle2`) from an (HF) start whose responses have excitations of negative norm, as those of
C2 and BN have, and the kernel of BSE(2) with L^(1) kept (`LinearResponse.first_cycle_kernel`) on such a start.

Symbols as in both modules: X, Y the real amplitudes of an excitation and X^T X - Y^T Y its norm, 1 or here also -1, K
the HF kernel, K_c the derivative of cycle 1's correlation self-energy, K_eff BSE(2)'s static kernel. A variant is (the
kernel's response, the closing response, the vertex end). The closed forms give the amplitudes of an excitation of norm
-1 a factor i (`casida.signed_casida`). The kernel's module keeps them real and puts the sign on one of the two places
where the amplitudes of an excitation stand.

The model: a closed shell of 4 orbitals with the levels LEVELS, two of them occupied, and random Coulomb factors around
one constant factor (`factors`). TDHF at the start's and at cycle 1's levels, singlet and triplet, and BSE(2)'s response
from either kernel have one excitation of norm -1 each, some below and some above others of norm 1.

1. The kernel with L^(1) kept against the Matsubara backend, which knows no norm: the four raw blocks of
   delta(Sigma_H + Sigma^(1))/delta G minus TDHF's, at the transfers 0, 1 and 2, for singlets and triplets (in spin
   orbitals). With the sign left out it misses them by more than their size. The kernel on a general seed gives the raw
   blocks, and the screened slot rules with W = v give the rule 'v'.
2. Sigma^(2) - Sigma^(0) of all ten variants at the start's levels against the backend by their definitions,
   sigma_il(G, V L) with the vertex V = K + K_c or K + K_eff and the closing response L. K_eff is the code's own here
   (check 1 for L^(1)). With the sign left out every variant that has such an excitation misses it. `from_backend` gives
   the closed form of the same start.
3. All ten variants at the start's and at cycle 1's levels against the coupling 1 + 0i, whose amplitudes come from a
   complex problem, normalized without a complex conjugate and without the solver for negative norms. Both take the same
   K_eff.
4. The routes of each variant against each other, on the model at both sets of levels and on C2/STO-3G at 1.36
   Angstrom with its two occupied pi orbitals and the four empty orbitals, where the excitation of norm -1 is a
   degenerate pair in TDHF and in both of BSE(2)'s responses at the start's levels: the pole list, the body form, the
   diagonal elements in one pass, three orbitals' roots and Z, and the response against its linear equations, which hold
   no amplitudes. And cycle 1's levels against the roots of `Cycle1`'s poles, which has no amplitudes either.
5. What is refused, and with which response in the message: an imaginary energy of TDHF at the levels (two and four
   levels) and of BSE(2)'s response (C2/STO-3G at 1.248 Angstrom, whose TDHF energies are real), each where A - B is not
   positive and where only A + B is not. The kernel's module on its own, as `second_order_bse` uses it, refuses every
   start whose A - B is not positive, and a stable start never calls the solver.
A NumPy warning about a lost imaginary part is an error throughout.

Measured on one thread (16 s, 0.19 GB, 2026-12-23), relative to the largest element compared unless said otherwise:
| check | measured | bar |
|---|---|---|
| 1. the kernel against the backend after a Richardson step, singlet and triplet | 1.8e-5, 2.8e-5 | KERNEL_TOL |
| 1. the same with the sign left out | 1.1 | above 1 |
| 1. a general seed against the raw blocks, the screened rules with W = v | 5.3e-15, 0 | ROUTE_TOL |
| 2. the variants against the backend after a Richardson step, P-dyn and P-ph | 9.3e-4, 1.1e-5 | BACKEND_TOL |
| 2. the least miss of the eight variants with the sign left out | 0.057 | above 0.02 |
| 2. `from_backend` against the closed form of the start | 0 | ROUTE_TOL |
| 3. the variants against the coupling 1 + 0i | 4.0e-14 | ROUTE_TOL |
| 4. the pole list against the body form and against the one pass | 2.7e-14, 3.4e-13 | ROUTE_TOL |
| 4. the roots (Ha) and Z, the response against its linear equations | 5.8e-14, 5.8e-15 | ROUTE_TOL |
| 4. cycle 1's levels against the rule's roots (Ha) | 1.4e-15 | LEVEL_TOL |

Run: python tests/test_cb_b2_negative_norm.py, or under pytest.
"""
import os
import sys
import time
import warnings
from contextlib import contextmanager
from unittest import mock

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
import numpy as np  # noqa: E402
from pyscf import gto, scf  # noqa: E402
from test_cb_b2_cycle2 import VARIANTS, all_roots, most, points, routes, rule  # noqa: E402
from test_hedin_closed_forms_negative_norm import LEVELS, c2_starts, imaginary, refused, two_levels  # noqa: E402
from test_hedin_cycles_bse2 import grids, ph_blocks  # noqa: E402
from test_hedin_cycles_matsubara import check  # noqa: E402
from src.Base.numerics.constants import CLOSED_FORMS_Z_MAX  # noqa: E402
from src.Base.numerics.numerics import Numerics  # noqa: E402
from src.Base.utils.parallel.threads import blas_single_threaded  # noqa: E402
from src.SingleReference.HedinCycles.closed_forms import (CBB2Cycle2, Cycle1, Start, cb_b2_cycle2,  # noqa: E402
                                                          sg_il_cycle2)
from src.SingleReference.HedinCycles.closed_forms.casida import signed_casida  # noqa: E402
from src.SingleReference.HedinCycles.closed_forms.cb_b2_cycle2 import cycle1_levels, static_kernel_blocks  # noqa: E402
from src.SingleReference.HedinCycles.closed_forms.compare import fermion_points, richardson  # noqa: E402
from src.SingleReference.HedinCycles.closed_forms.compare import relative as rel  # noqa: E402
from src.SingleReference.HedinCycles.matsubara.backend import MatsubaraBackend  # noqa: E402
from src.SingleReference.HedinCycles.matsubara.systems import Reference, System, from_pyscf  # noqa: E402
from src.SingleReference.LinearResponse import first_cycle_kernel  # noqa: E402
from src.SingleReference.LinearResponse.first_cycle_kernel import FirstCycleKernel  # noqa: E402

MODEL, C2_NAME = 'the model', 'C2/STO-3G at 1.36 Angstrom'
C2 = 'C 0 0 0.68; C 0 0 -0.68'
BETA = 40.0
TRANSFERS = (0, 1, 2)
#: check 1: the grids M and 2 M of the Richardson step
GRID = 32
#: check 2: the vertex boxes n and 2 n, and the indices of the Matsubara points
BOX, AT = 24, [0, 1, 3]
KERNEL_TOL = 5e-5
BACKEND_TOL = {'dyn': 2e-3, 'ph': 3e-5}
ROUTE_TOL, LEVEL_TOL = 1e-11, 1e-10


def factors(seed=36, scale=0.07, constant=np.sqrt(1.3)):
    B = np.random.default_rng(seed).normal(size=(4, 4, 4))
    B = scale * (B + B.transpose(0, 2, 1))
    B[0] += constant * np.eye(4)
    return B


def model(spins=2):
    """The model (module docstring) as a backend System in spatial orbitals (spins 2) or in spin orbitals (spins 1)."""
    e, B, two = np.array(LEVELS), factors(), np.eye(3 - spins)
    eri = np.einsum('Ppq,Prs->pqrs', B, B)
    field = 2 * np.einsum('pqii->pq', eri[:, :, :2, :2]) - np.einsum('piiq->pq', eri[:, :2, :2, :])
    return System(np.kron(two, np.diag(e) - field), np.stack([np.kron(two, b) for b in B]), 4, 'model', spins,
                  Reference(np.kron(two, np.diag([1.0, 1.0, 0.0, 0.0])), e if spins == 2 else None))


def c2_start():
    """C2/STO-3G at 1.36 Angstrom, its two occupied pi orbitals and the four empty orbitals."""
    mf = scf.RHF(gto.M(atom=C2, basis='sto-3g', symmetry=True, verbose=0)).run(conv_tol=1e-12)
    return Start.from_system(from_pyscf(mf, C2_NAME, spin_adapted=True, ncore=4, irreps=False), 'HF',
                             Numerics(hedin=dict(factor_cut=1e-12)))


def norms(X):
    """The sign of the norm of every excitation, from the amplitudes X (n_S, n_o, n_v) of a closed form."""
    if not np.iscomplexobj(X):
        return np.ones(len(X), dtype=int)
    return np.where(imaginary(X.reshape(len(X), -1).T), -1, 1)


@contextmanager
def no_sign():
    """Inside this context every excitation keeps real amplitudes and gets no sign, which is wrong."""
    def real(A, B, what=''):
        om, P, M = signed_casida(A, B, what)
        return om, P.real + P.imag, M.real + M.imag
    with mock.patch.object(sg_il_cycle2, 'signed_casida', real), \
            mock.patch.object(cb_b2_cycle2, 'signed_casida', real), \
            mock.patch.object(first_cycle_kernel._Bosons, 'signed', lambda self, K: K):
        yield


# ------------------------------------------------------------------------------------------------- checks
def check_kernel():
    """1. FirstCycleKernel against the backend's kernel of cycle 1's self-energy."""
    rows, B = [], factors()
    for M in (GRID, 2 * GRID):
        alg = MatsubaraBackend(model(spins=1), 'HF', grids(BETA, M, m_vertex=max(TRANSFERS)))
        hf, whole = level_functionals(alg)
        blocks = [ph_blocks(alg, S, alg.line0, 4, 2, transfers=TRANSFERS)[0] for S in (whole['L1'], hf)]
        rows.append({spin: np.array([blocks[0][m][spin] - blocks[1][m][spin] for m in TRANSFERS])
                     for spin in ('singlet', 'triplet')})
    ws = [1j * alg.grids.omega(m) for m in TRANSFERS]
    ok = True
    rng = np.random.default_rng(2)
    for spin in ('singlet', 'triplet'):
        want = richardson(rows[0][spin], rows[1][spin], 3)

        def kernel(**kw):
            return FirstCycleKernel(LEVELS, B, 2, spin=spin, signed_casida=signed_casida, **kw)

        def blocks_of(k):
            return np.array([k.raw_blocks(w) for w in ws])
        k = kernel()
        mine = blocks_of(k)
        err = most(*(rel(want[:, b], mine[:, b]) for b in range(4)))
        with no_sign():
            blind = np.min([rel(want[:, b], blocks_of(kernel())[:, b]) for b in range(4)])
        unit, rules, seed = np.eye(len(B)), 0.0, 0.0
        for slots in ('average', '2sosex'):                                     # one vertex slot, and two
            screened = kernel(rule=slots, W_aux=unit, W_L_aux=unit)
            rules = most(rules, *(rel(np.array(screened.blocks(w)), np.array(k.blocks(w))) for w in ws))
        x, y = rng.normal(size=(2, 2, 2))
        for w, (Ap, Am, B1, B2) in zip(ws, mine):
            ai, ia = k.apply(w, x, y)
            seed = most(seed, rel(ai, (Ap @ x.ravel() + B1 @ y.ravel()).reshape(2, 2).T),
                        rel(ia, (B2 @ x.ravel() + Am @ y.ravel()).reshape(2, 2)))
        ok &= check(err < KERNEL_TOL and blind > 1.0 and most(rules, seed) < ROUTE_TOL and min(k.bC.sign) < 0,
                    f'the model, {spin}: the kernel with L^(1) kept, whose excitations have the norms '
                    f'{k.bC.sign.astype(int)}, = the backend\'s, each of the four blocks',
                    f'{err:.1e}, {blind:.1f} with the sign left out, screened rules with W = v {rules:.1e}, general '
                    f'seed {seed:.1e}')
    return ok


def level_functionals(alg):
    """(Sigma_H + Sigma_x, {'L0', 'L1': cycle 1's self-energy with the kernel's response L_0 or L^(1)}) of a line g on
    the backend alg, Sigma^(1)[g] = Sigma_H[g] + Sigma_x[g] + sigma_il(g, K L[g])."""
    def hf(g):
        return alg.sigma_h(g) + alg.sigma_x(g)

    def cycle1(inner):
        def S(g):
            return hf(g) + alg.sigma_il(g, alg.apply_kernel(alg.kernel(hf, g), alg.solve_l(g, alg.kernel(inner, g))))
        return S
    return hf, {'L0': cycle1(lambda g: alg.zero_self_energy()), 'L1': cycle1(hf)}


class Static:
    """A static kernel by its matrix over the orbital pairs, as solve_l and apply_kernel of the backend take one."""
    is_static, coefficients = True, None

    def __init__(self, K):
        self.K = K

    def static_matrix(self, triplet=False):
        return self.K

    def static_apply(self, rho, triplet=False):
        return (rho.reshape(-1, len(self.K)) @ self.K.T).reshape(rho.shape)


def backend_sigma(system, static, box):
    """{variant: Sigma^(2) - Sigma^(0)} at the points AT and those points, from the backend at the start's levels, by
    the definitions (check 2). static: {'L0', 'L1': K + K_eff as a matrix over the orbital pairs}."""
    alg = MatsubaraBackend(system, 'HF', Numerics(hedin=dict(beta=BETA, n_vertex=box, m_vertex=box)))
    G = alg.line0
    hf, whole = level_functionals(alg)
    dynamic = {k: alg.kernel(S, G) for k, S in whole.items()}
    legs = {'L0': alg.solve_l(G, alg.kernel(lambda g: alg.zero_self_energy(), G)),
            'TDHF': alg.solve_l(G, alg.kernel(hf, G))}
    legs.update({('L2', k): alg.solve_l(G, Static(K)) for k, K in static.items()})
    out = {}
    for kernel, resp, vertex in VARIANTS:
        V = dynamic[kernel] if vertex == 'dyn' else Static(static[kernel])
        S = alg.sigma_il(G, alg.apply_kernel(V, legs[resp, kernel] if resp == 'L2' else legs[resp]))
        out[kernel, resp, vertex] = S.at_grid()[np.asarray(AT) + alg.grids.n_fermion]
    return out, fermion_points(alg, AT)


def check_backend(system, st):
    """2. The ten variants against the backend."""
    lev, unit = np.array(st.e), np.eye(16).reshape(16, 4, 4)
    cycles = {v: CBB2Cycle2(st, lev, *v) for v in VARIANTS}
    static = {k: cycles[k, 'L2', 'ph'].Kmat + cycles[k, 'L2', 'ph'].K_eff(unit).reshape(16, 16).T for k in ('L0', 'L1')}
    (coarse, _), (fine, z) = (backend_sigma(system, static, box) for box in (BOX, 2 * BOX))
    with no_sign():
        blind = {v: CBB2Cycle2(st, lev, *v).sigma_c()(z) for v in VARIANTS}
    errs, misses, negative = {}, {}, []
    for v, c in cycles.items():
        want, mine = richardson(coarse[v], fine[v], 3), c.sigma_c()(z)
        errs[v] = rel(want, mine)
        misses[v] = rel(want, blind[v])
        if v[0] == 'L1' or v[1] != 'L0':
            negative.append(v)
    ok = all(errs[v] < BACKEND_TOL[v[2]] for v in VARIANTS)
    print('      ' + ', '.join(f"{'/'.join(v)} {errs[v]:.1e} ({misses[v]:.1e})" for v in VARIANTS))
    alg = MatsubaraBackend(system, 'HF', Numerics(hedin=dict(beta=BETA, n_vertex=BOX, m_vertex=BOX)))
    own = rel(cycles['L0', 'L2', 'dyn'].sigma_c()(z), CBB2Cycle2.from_backend(alg).sigma_c()(z))
    ok &= check(own < ROUTE_TOL, 'the model: from_backend = the closed form of the same start', f'{own:.1e}')
    worst = {end: most(*(errs[v] for v in VARIANTS if v[2] == end)) for end in ('dyn', 'ph')}
    least = np.min([misses[v] for v in negative])
    return check(ok and len(negative) == 8 and least > 0.02,
                 f'the model: Sigma^(2) - Sigma^(0) of the ten variants = the backend\'s at beta {BETA:g}',
                 f"P-dyn {worst['dyn']:.1e}, P-ph {worst['ph']:.1e}, with the sign left out at least {least:.2f}")


def check_coupling(st, levels):
    """3. The coupling 1 against the complex number 1 + 0i."""
    worst, seen = 0.0, []
    for lev in (np.array(st.e), levels):
        sk = {k: static_kernel_blocks(lev, st.B, st.nocc, k) for k in ('L0', 'L1')}
        for v in VARIANTS:
            c = CBB2Cycle2(st, lev, *v, static_kernel=sk[v[0]])
            z = points(c)
            with mock.patch.object(sg_il_cycle2, 'signed_casida', side_effect=AssertionError):
                other = CBB2Cycle2(st, lev, *v, static_kernel=sk[v[0]], coupling=1 + 0j).sigma_c()(z)
            worst = most(worst, rel(other, c.sigma_c()(z)))
            seen += [min(norms(c.X)) < 0] if v[0] == 'L1' else []
            seen += [min(norms(c.sX)) < 0] if v[1] != 'L0' else []
    return check(worst < ROUTE_TOL and all(seen),
                 "the model: the ten variants at the start's and at cycle 1's levels = the coupling 1 + 0i, whose "
                 'amplitudes are normalized without a sign', f'{worst:.1e}')


def check_routes(cases):
    """4. The routes of the variants against each other, and cycle 1's levels."""
    ok, rng = True, np.random.default_rng(4)
    for name, which in ((MODEL, "the start's"), (MODEL, "cycle 1's"), (C2_NAME, "the start's")):
        st, levels = cases[name]
        lev = np.array(st.e) if which == "the start's" else levels
        sk = {k: static_kernel_blocks(lev, st.B, st.nocc, k) for k in ('L0', 'L1')}
        worst, _ = routes(st, lev, sk)
        response, found = 0.0, {}
        for v in VARIANTS:
            c = CBB2Cycle2(st, lev, *v, static_kernel=sk[v[0]])
            g = rng.normal(size=(2, st.N, st.N))
            response = most(response, *(rel(c.drho(g, w), c.drho_eom(g, w)) for w in points(c)))
            if v[1] != 'L0':
                found['TDHF' if v[1] == 'TDHF' else f'BSE(2) with {v[0]}'] = c.sOm[norms(c.sX) < 0]
        pair = name == C2_NAME
        ok &= check(most(*worst.values(), response) < ROUTE_TOL
                    and all(len(om) == 1 + pair and np.ptp(om) < 1e-10 for om in found.values()),
                    f'{name}, {which} levels: ten variants, list = body form = one pass, roots and Z, the response = '
                    'its linear equations', ', '.join(f'{x:.1e}' for x in (*worst.values(), response)) + '; norm -1'
                    + (' twice at ' if pair else ' at ')
                    + ', '.join(f'{om[0]:.4f} Ha ({what})' for what, om in found.items()))
    for name in (MODEL, C2_NAME):
        st, levels = cases[name]
        s1, worst = Cycle1(st).sigma(), 0.0
        for p in range(st.N):
            _, poles, res = s1.element(p)
            w, Z = all_roots(poles, res, st.e[p])
            worst = most(worst, abs(w[rule(w, Z, st.e[p], CLOSED_FORMS_Z_MAX)[0]] - levels[p]))
        ok &= check(worst < LEVEL_TOL, f"{name}: cycle 1's levels are the rule's roots of Cycle1's poles",
                    f'{worst:.1e} Ha')
    return ok


def check_refusals():
    """5. What is refused, and the paths that stay as they were."""
    out, c2, B, C = {}, c2_starts()[1], factors(constant=0.0), factors(176, 0.18, 0.8)
    stable = Start('HF', list(LEVELS), 0.0, 2, B, B, 2, 'stable')
    plus = Start('HF', [-0.6, -0.3, 0.3, 0.6], 0.0, 2, C, C, 2, 'only A + B not positive')
    for name, st in (('', two_levels(0.55)), (', A - B positive', plus)):
        for v in (('L1', 'L0', 'dyn'), ('L1', 'L0', 'ph'), ('L1', 'L2', 'dyn'), ('L0', 'TDHF', 'dyn')):
            out['TDHF, ' + '/'.join(v) + name] = refused(lambda: CBB2Cycle2(st, None, *v), 'TDHF at the levels')
    for end in ('dyn', 'ph'):
        out[f"BSE(2)'s response, L0/L2/{end}"] = refused(lambda: CBB2Cycle2(c2, None, 'L0', 'L2', end),
                                                         "BSE(2)'s response")
    down = -2 * np.eye(4)                                                       # A + B negative, A - B as it was
    out["BSE(2)'s response, A - B positive"] = refused(
        lambda: CBB2Cycle2(stable, None, 'L0', 'L2', 'dyn', static_kernel=(down, down)),
        "BSE(2)'s response has the squared excitation energy -")
    try:
        FirstCycleKernel(c2.e, c2.B, c2.nocc)
        out['the kernel alone'] = False
    except np.linalg.LinAlgError as err:
        out['the kernel alone'] = 'not positive definite' in str(err)
    solver = mock.Mock(side_effect=signed_casida)
    pair = [FirstCycleKernel(stable.e, stable.B, 2, signed_casida=s).blocks(0.2) for s in (None, solver)]
    out['a stable start without the solver'] = (not solver.called
                                                and all(np.array_equal(a, b) for a, b in zip(*pair)))
    return check(all(out.values()), 'refused with the unstable response in the message: ' + ', '.join(out),
                 ', '.join(k for k, v in out.items() if not v) or 'all')


def run():
    ok = True
    with warnings.catch_warnings(), blas_single_threaded(min_threads=1):
        warnings.simplefilter('error', getattr(np, 'exceptions', np).ComplexWarning)
        system = model()
        cases = {MODEL: Start.from_system(system, 'HF', Numerics()), C2_NAME: c2_start()}
        cases = {name: (st, cycle1_levels(st)[0]) for name, st in cases.items()}
        for step in (check_kernel, lambda: check_backend(system, cases[MODEL][0]),
                     lambda: check_coupling(*cases[MODEL]), lambda: check_routes(cases), check_refusals):
            t = time.perf_counter()
            ok &= step()
            print(f'    {time.perf_counter() - t:.1f} s', flush=True)
    return ok


def test_cb_b2_negative_norm():
    assert run()


if __name__ == '__main__':
    good = run()
    print('ALL PASSED' if good else 'FAILED')
    sys.exit(0 if good else 1)
