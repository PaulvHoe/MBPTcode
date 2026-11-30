"""The speed-ups of the Hedin cycles' Matsubara backend (milestone 4, fast): the tangent engine's contractions as
matrix products, the Coulomb factors cut on the responses (Numerics.hedin.factor_cut), and the transfers of the
vertex box over threads (MatsubaraBackend(..., n_workers)).

1. The contractions: sandwich and apply_sandwich (sum_Q L^Q T R^Q) and the tangent engine's _pair_operator and
   _apply_pair_operator (sum over w and Q of left Y right) against np.einsum on random complex arrays (to 1e-12
   relative). The engine as a whole is held by the other files' tests (the tangents against finite differences,
   the triangles at Omega != 0 against brute-force sums, the routes and the SG identities to rounding), which pass
   with their margins unchanged after the rewrite.
2. leading_factors: None, and a cut that every factor passes, return the factors themselves. On H2O/6-31G with
   ncore = 1 (77 factors) the cut at 1e-4 keeps 53, the integrals rebuilt from them are the (pq),(rs) matrix's
   eigen-truncation at that fraction (to 1e-12 of the largest integral), and their Gram matrix is diagonal.
3. The cut acts on the responses only: on He/cc-pVDZ with factor_cut = 1e-4 (14 of 15 factors) the start's levels
   and Sigma^(0) are those of the run with every factor bitwise, the start raises no flag, B_hf keeps all 15, and
   the identities hold with the cut as without it: cycle 1 the same through the Gamma/W and I/L routes (SG-Gamma/W
   against SG-I/L, to 1e-12 relative), and SG-Gamma/W without its lag misses SG-I/L at cycle 2 by the same
   grid-edge amount with and without the cut (3.6e-7 relative both ways, as on the code before the speed-ups):
   the gap moves by less than 1 % of what the cut moves Sigma^(2) itself (measured 1.8e-9 against 2.9e-6), where
   factors mixed inconsistently would move it by about as much.
4. The transfers over threads: on H2/6-31G, cycle 2 of SG-Gamma/W and SG-I/L with n_workers = 2, and one
   application of the cycle-based Gamma/W kernel at fixed form on G^(1), equal the serial ones bitwise (two
   threads for a few seconds). Both runs hold BLAS at one thread (threads.blas_single_threaded), as the threaded
   one does inside its transfers: under the tier runner's two BLAS threads a serial run's products may split
   differently and move the last bit (the house's threads.py has seen 1e-16), which is no difference of the
   transfers.
5. transfer_workers: n_workers, else OMP_NUM_THREADS, else 1, never more than the transfers, and 1 where the
   memory holds one transfer only (_memory_mb giving room for one and a half).
6. Refusals: a factor_cut outside (0, 1) (0, 1, -1e-4, nan, True) and an n_workers that is not a positive integer
   (0, -1, 1.5, True).

Run: python tests/test_hedin_cycles_speedups.py (16 s, two threads for a few seconds of it), or under pytest.
"""
import os
import sys
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import numpy as np
from pyscf import gto, scf

from test_hedin_cycles_matsubara import check
from src.Base.numerics.numerics import Numerics
from src.Base.utils.parallel.threads import blas_single_threaded
from src.SingleReference.HedinCycles import run_cycles
from src.SingleReference.HedinCycles.matsubara.backend import (MatsubaraBackend, ThreePoint, apply_sandwich,
                                                               leading_factors, sandwich)
from src.SingleReference.HedinCycles.matsubara.grids import Grids
from src.SingleReference.HedinCycles.matsubara.systems import from_pyscf
from src.SingleReference.HedinCycles.matsubara.tangents import _apply_pair_operator, _pair_operator
from src.SingleReference.HedinCycles.schemes import gw_level, start_level

SMALL = Grids(beta=20.0, n_fermion=64, n_vertex=8, m_boson=64, m_vertex=4)
CUT = 1e-4
#: cycle 1 through both routes with the cut, relative (measured 1.3e-16)
IDENTITY_TOL = 1e-12
#: SG-Gamma/W without its lag against SG-I/L, a grid-edge gap (3.6e-7 on He/cc-pVDZ at these grids, which the
#: matsubara test bars at 3e-6 on the dimer): the cut moves it by at most this fraction of what it moves Sigma^(2)
#: (measured 1.8e-9 against 2.9e-6, 6e-4 of it)
LAG_SHIFT_FRACTION = 0.01


def molecule(atom, basis, name, ncore=0):
    mf = scf.RHF(gto.M(atom=atom, basis=basis, verbose=0)).run(conv_tol=1e-12)
    return from_pyscf(mf, name, spin_adapted=True, ncore=ncore)


def relative(a, b):
    return np.abs(a - b).max() / np.abs(b).max()


def check_contractions():
    rng = np.random.default_rng(7)

    def rand(*shape):
        return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    L, R, T = rand(6, 4, 4), rand(6, 4, 4), rand(3, 5, 4, 4)
    a = relative(apply_sandwich(sandwich(L, R), T), np.einsum('Qpr,...rs,Qsq->...pq', L, T, R))
    left, right, Y = rand(7, 5, 6, 4, 4), rand(7, 5, 6, 4, 4), rand(3, 4, 4)
    b = relative(_apply_pair_operator(_pair_operator(left, right), Y),
                 np.einsum('wnQab,Rbc,wnQcd->Rnad', left, Y, right))
    return check(a < 1e-12 and b < 1e-12, 'sandwich and the pair operator against einsum', f'{a:.1e}, {b:.1e}')


def check_leading_factors():
    B = molecule('O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692', '6-31g', 'H2O/6-31G', ncore=1).B
    ok = check(leading_factors(B, None) is B and leading_factors(B, 1e-30) is B,
               'no cut, and a cut every factor passes, keep the factors themselves')
    N = B.shape[1]
    V = np.einsum('Ppq,Prs->pqrs', B, B).reshape(N * N, N * N)
    w, U = np.linalg.eigh(V)
    keep = w > CUT * w.max()
    truncated = (U[:, keep] * w[keep]) @ U[:, keep].T
    cut = leading_factors(B, CUT)
    rebuilt = np.einsum('Ppq,Prs->pqrs', cut, cut).reshape(N * N, N * N)
    gram = cut.reshape(len(cut), -1) @ cut.reshape(len(cut), -1).T
    offdiag = np.abs(gram - np.diag(np.diag(gram))).max() / np.abs(gram).max()
    err = np.abs(rebuilt - truncated).max() / np.abs(V).max()
    return ok & check(len(B) == 77 and len(cut) == keep.sum() == 53 and err < 1e-12 and offdiag < 1e-12,
                      f'H2O/6-31G (ncore = 1): the cut at {CUT:.0e} keeps the leading eigen-directions of the '
                      'integrals', f'{len(B)} -> {len(cut)} factors, integrals {err:.1e}, Gram off-diagonal {offdiag:.1e}')


def check_responses_only():
    he = molecule('He 0 0 0', 'cc-pvdz', 'He/cc-pVDZ')
    full = MatsubaraBackend(he, 'HF', SMALL)
    alg = MatsubaraBackend(he, 'HF', Numerics(hedin=dict(**SMALL.section(), factor_cut=CUT)))
    a, b = run_cycles(full, 'sg_gw', 'HF', 2), run_cycles(alg, 'sg_gw', 'HF', 2)
    ok = check(np.array_equal(full.e, alg.e) and np.array_equal(a.sigmas[0].static, b.sigmas[0].static)
               and not alg.numerical_flags and alg.ctx.naux == 14 and len(alg.ctx.B_hf) == 15,
               "He/cc-pVDZ: with the cut the start's levels and Sigma^(0) are the uncut run's bitwise, no flag, and "
               'B_hf keeps every factor', f'{len(alg.ctx.B_hf)} -> {alg.ctx.naux} factors')
    low = slice(SMALL.n_fermion, SMALL.n_fermion + 4)
    gaps = []
    for backend in (full, alg):
        il = run_cycles(backend, 'sg_il', 'HF', 2)
        lag = run_cycles(backend, 'sg_gw', 'HF', 2, lag=False)
        gaps.append((lag.sigmas[2].at_grid()[low] - il.sigmas[2].at_grid()[low]) / np.abs(il.sigmas[2].at_grid()[low]).max())
    routes = relative(b.sigmas[1].at_grid()[low], il.sigmas[1].at_grid()[low])
    shift = np.abs(gaps[1] - gaps[0]).max()
    moved = relative(b.sigmas[2].at_grid()[low], a.sigmas[2].at_grid()[low])
    ok &= check(routes < IDENTITY_TOL and shift < LAG_SHIFT_FRACTION * moved,
                'with the cut, cycle 1 is the same through both routes, and SG-Gamma/W without its lag misses SG-I/L '
                'by what it misses without the cut', f'routes {routes:.1e}, lag gap {np.abs(gaps[1]).max():.1e} '
                f'with the cut and {np.abs(gaps[0]).max():.1e} without, apart by {shift:.1e} where the cut moves '
                f'Sigma^(2) by {moved:.1e}')
    return ok


def check_threads():
    with blas_single_threaded(min_threads=1):          # the serial run on the BLAS thread the threaded one takes
        return _check_threads()


def _check_threads():
    mol = molecule('H 0 0 0; H 0 0 0.74', '6-31g', 'H2/6-31G')
    one, two = MatsubaraBackend(mol, 'HF', SMALL, n_workers=1), MatsubaraBackend(mol, 'HF', SMALL, n_workers=2)
    same = []
    for scheme in ('sg_gw', 'sg_il'):
        same.append(np.array_equal(run_cycles(one, scheme, 'HF', 2).sigmas[2].at_grid(),
                                    run_cycles(two, scheme, 'HF', 2).sigmas[2].at_grid()))
    g, ctx = one.grids, one.ctx
    rng = np.random.default_rng(1)
    st = rng.standard_normal((len(g.boson_m), ctx.naux, ctx.N, ctx.N)) * 0.1
    dy = rng.standard_normal((len(g.vertex_m), ctx.naux, 2 * g.n_vertex, ctx.N, ctx.N)) * 0.1
    applied = []
    for alg in (one, two):
        K = alg.kernel(gw_level(alg, start_level(alg, 'HF')), run_cycles(alg, 'sg_il', 'HF', 1).lines[1])
        applied.append(K.apply(ThreePoint(alg.ctx, False, st.astype(complex), dy.astype(complex))))
    same.append(np.array_equal(applied[0].dyn, applied[1].dyn)
                and np.array_equal(applied[0].static, applied[1].static))
    return check(all(same) and two.transfer_workers == 2,
                 'H2/6-31G: two threads give the serial cycle 2 of SG-Gamma/W and SG-I/L and the cycle-based kernel '
                 'at fixed form bitwise', f'{same}')


def check_workers():
    mol = molecule('H 0 0 0; H 0 0 0.74', 'sto-3g', 'H2/STO-3G')
    saved = {'OMP_NUM_THREADS': os.environ.get('OMP_NUM_THREADS')}
    try:
        os.environ.pop('OMP_NUM_THREADS', None)
        unset = MatsubaraBackend(mol, 'HF', SMALL).transfer_workers
        os.environ['OMP_NUM_THREADS'] = '2'
        from_env = MatsubaraBackend(mol, 'HF', SMALL).transfer_workers
        many = MatsubaraBackend(mol, 'HF', SMALL, n_workers=1000)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            capped = many.transfer_workers
        tight_alg = MatsubaraBackend(mol, 'HF', SMALL, n_workers=2)
        tight_alg._memory_mb = lambda: (1.0, 0.5, 2.0)        # room for one transfer and a half beside the rest
        tight = tight_alg.transfer_workers
    finally:
        for k, v in saved.items():
            os.environ.pop(k) if v is None else os.environ.update({k: v})
    transfers = len(SMALL.vertex_m)
    return check(unset == 1 and from_env == min(2, os.cpu_count()) and capped <= transfers and tight == 1,
                 'transfer_workers: 1 without OMP_NUM_THREADS, the variable where set, at most the transfers, 1 '
                 'where the memory holds one transfer', f'{unset}, {from_env}, {capped} <= {transfers}, {tight}')


def refused(fn):
    try:
        fn()
    except ValueError:
        return True
    return False


def check_refusals():
    he = molecule('He 0 0 0', 'cc-pvdz', 'He/cc-pVDZ')
    cuts = [c for c in (0, 1, -1e-4, float('nan'), True) if not refused(lambda c=c: Numerics(hedin=dict(factor_cut=c)))]
    workers = [w for w in (0, -1, 1.5, True) if not refused(lambda w=w: MatsubaraBackend(he, 'HF', SMALL, n_workers=w))]
    return check(not cuts and not workers, 'a factor_cut outside (0, 1) and an n_workers that is not a positive '
                 'integer are refused', f'accepted: {cuts + workers}' if cuts or workers else '9 cases')


def run():
    warnings.simplefilter('ignore')
    print('-- 1. the contractions')
    ok = check_contractions()
    print('\n-- 2. leading_factors')
    ok &= check_leading_factors()
    print('\n-- 3. the cut on the responses only')
    ok &= check_responses_only()
    print('\n-- 4. the transfers over threads')
    ok &= check_threads()
    print('\n-- 5. transfer_workers')
    ok &= check_workers()
    print('\n-- 6. refusals')
    ok &= check_refusals()
    print('\nALL PASSED' if ok else '\nFAILURES DETECTED')
    return ok


def test_hedin_cycles_speedups():
    assert run()


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
