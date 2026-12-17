"""The speed-ups of the Hedin cycles' Matsubara backend (milestone 4, fast): the tangent engine's contractions as
matrix products, the Coulomb factors cut on the responses (Numerics.hedin.factor_cut), the transfers of the
vertex box over workers (MatsubaraBackend(..., n_workers)), the transfers -m filled from +m by time reversal, a
transfer's tangents built one block of boson frequencies at a time, and the engine's exact reorderings (cost lever 1,
tangents.REORDERINGS). Checks 4, 7 and 8 run with the reorderings, as every run does.

1. The contractions: sandwich and apply_sandwich (sum_Q L^Q T R^Q) and the tangent engine's _pair_operator and
   _apply_pair_operator (sum over w and Q of left Y right) against np.einsum on random complex arrays (to 1e-12
   relative, measured 6.6e-16 and 1.4e-15). The engine as a whole is held by the other files' tests (the tangents against finite differences,
   the triangles at Omega != 0 against brute-force sums, the routes and the SG identities to rounding), which pass
   with their margins unchanged after the rewrite.
2. leading_factors: None, and a cut that every factor passes, return the factors themselves. On H2O/6-31G with
   ncore = 1 (77 factors) the cut at 1e-4 keeps 53, the integrals rebuilt from them are the (pq),(rs) matrix's
   eigen-truncation at that fraction (to 1e-12 of the largest integral, measured 1.1e-15), and their Gram matrix is
   diagonal (to 1e-12 relative, measured 2.9e-16).
3. The cut acts on the responses only: on He/cc-pVDZ with factor_cut = 1e-4 (14 of 15 factors) the start's levels
   and Sigma^(0) are those of the run with every factor bitwise, the start raises no flag, B_hf keeps all 15, and
   the identities hold with the cut as without it: cycle 1 the same through the Gamma/W and I/L routes (SG-Gamma/W
   against SG-I/L, to 1e-12 relative), and SG-Gamma/W without its lag misses SG-I/L at cycle 2 by the same
   grid-edge amount with and without the cut (3.6e-7 relative both ways, as on the code before the speed-ups):
   the gap moves by less than 1 % of what the cut moves Sigma^(2) itself (measured 1.8e-9 against 2.9e-6), where
   factors mixed inconsistently would move it by about as much.
4. The transfers over workers: on H2/6-31G, cycle 2 of SG-Gamma/W and SG-I/L with n_workers = 2, and one
   application of the cycle-based Gamma/W kernel at fixed form on G^(1), equal the serial ones bitwise: as two forked
   processes, and (SG-Gamma/W) as two threads where fork is taken away (tangents.fork_available patched). Both runs
   hold BLAS at one thread (threads.blas_single_threaded), as the workers do: the engine's bitwise claim holds at one
   BLAS thread, and a serial run at two may split its products differently and move the last bit (the house's
   threads.py has seen 1e-16). A transfer that raises in a forked worker (a LinAlgError at m = 1 on H2/STO-3G) gives a
   RuntimeError carrying the child's traceback and naming the transfers of its range (m = 0 to 4), with the BLAS
   threads as they were. Skipped where this process may run on one CPU.
5. transfer_workers: n_workers, else OMP_NUM_THREADS, else 1, never more than the CPUs this process may run on (its
   affinity mask, as threads.resolve_workers counts them) or the transfers, and 1 where the memory holds one transfer
   only (_memory_mb giving room for one and a half), with a warning that the memory cut the request.
6. Refusals: a factor_cut outside (0, 1) (0, 1, -1e-4, nan, True) and an n_workers that is not a positive integer
   (0, -1, 1.5, True). check_memory's refusal names one transfer's arrays, the pair maps and the vertex-box result
   held twice, and suggests a smaller Numerics.layout.tile_gb only where the fixed parts leave room for a transfer
   at blocks of one frequency.
7. The mirrored transfers (tangents.USE_TRANSFER_SYMMETRY, Tangents._mirrored): Sigma^(2), and SG-Gamma/W's cycle-2
   vertex box, with the transfers -m filled from +m by X(nu_n; Omega_-m) = conj X(nu_{-n-1}; Omega_m) equal those
   computed in full, to MIRROR_TOL relative (measured up to 5.6e-15), case by case: every tangent of the SG runs is
   filled (SG-Gamma/W and SG-I/L on H2/6-31G from both starts, SG-Gamma/W with w_order '1,4' and in spin orbitals on
   H2/STO-3G), some of each cycle-based run's (8 or 9 of its 14 or 15 kernel applications on the asymmetric dimer
   from both starts, the directions that GMRES keeps symmetric), and none with the mirror switched off. The
   derivative along the map is filled, and a direction that breaks time reversal (complex and random) is computed in
   full. The mirror refuses a complex Hermitian one-body part and complex factors (until 2026-12-01 those two checks
   compared conj(X) with itself and could not fail).
8. The blocks of boson frequencies (tangents.transfer_block_size): at a tile of 2e-5 GB the engine builds a
   transfer's tangents in several blocks (97 blocks of one frequency on H2/6-31G, 83 and 14 frequencies on the
   dimer), and Sigma^(2) of SG-Gamma/W (H2/6-31G from 'HF') and of the cycle-based Gamma/W kernel (the dimer from 'H')
   equals that of one block to MIRROR_TOL (measured 2e-16). The memory model's block (MatsubaraBackend._tangent_block)
   is the engine's own (Tangents._chain_blocks) at the default tile, at 2e-5 GB and at a tile below one frequency
   (one). The transforms to a line's eigenbasis are skipped where its eigenvectors are the identity (the start line,
   and G^(1) from 'HF', whose static part is the start's) and kept for G^(1) from 'H' (its exchange term moves the
   levels).
9. The reorderings (tangents.REORDERINGS, 2026-12-14): cycle 2 with all five against none, Sigma^(2) and SG-Gamma/W's
   vertex box to REORDER_TOL relative (measured up to 3.1e-15): SG-Gamma/W and SG-I/L on H2/6-31G from both starts,
   with each run taking its reorderings (the partial fractions and the box sums on the start line, the solve with
   A^-1 K first, the fixed point in SG-I/L, the shared triangles in SG-Gamma/W from 'HF'), and each reordering alone
   against none. On He/cc-pVDZ at a beta that puts its 2s and 2p levels 1.001 times the gap apart
   (HEDIN_PARTIAL_FRACTION_GAP), with the threefold 2p level giving degenerate pairs, the partial fractions keep the
   direct product for the 11 pairs of fraction_pairs and take the 2s-2p pairs just above the gap, to REORDER_TOL. The
   fallbacks give the code before them bitwise: the cycle-based Gamma/W kernel on the dimer from 'H' (its self-energy
   tangents on G^(1), off the start line and its eigenbasis, its solves at R N_aux = N^2), and on H2/6-31G the TDHF
   vertex's tangent along one direction (R N_aux <= N^2, the solve in the old order, K chi as the column scaling).
   Engines made and released in turn get their own triangle at m = 0, never the previous engine's (the review of
   2026-12-14, B.2), a second call shares the first's result and a third or one after release() computes it again.
   The partial fractions' build takes blocks of its own (tangents.fraction_block_bytes, 2026-12-17): on random inputs
   J_c, J_b and the kept rows of H from blocks of one, seven and all boson frequencies agree to MIRROR_TOL, and on
   H2/6-31G at a tile of 2e-5 GB a run gives the build blocks of two frequencies, where a transfer's products take
   one. The memory model counts the partial fractions (tangents.fraction_bytes, 0 without them) with one block of
   their build (tangents.fraction_build_bytes, the build's largest block), and a run without the mirror holds exactly
   the fractions.

Run: python tests/test_hedin_cycles_speedups.py (24 s on one BLAS thread with the reorderings, two forked workers for a
few seconds of it), or under pytest.
"""
import contextlib
import copy
import os
import sys
import types
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import numpy as np
from pyscf import gto, scf

from test_hedin_cycles_matsubara import check
from src.Base.numerics.numerics import Numerics
from src.Base.utils.parallel.threads import blas_single_threaded, blas_threads
from src.SingleReference.HedinCycles import run_cycles
from src.SingleReference.HedinCycles.matsubara.backend import (Line, MatsubaraBackend, ThreePoint, apply_sandwich,
                                                               leading_factors, sandwich)
from src.SingleReference.HedinCycles.matsubara.grids import Grids
from src.SingleReference.HedinCycles.matsubara import tangents
from src.SingleReference.HedinCycles.matsubara.systems import from_pyscf, hubbard_dimer
from src.SingleReference.HedinCycles.matsubara.tangents import (Seed, Tangents, _apply_pair_operator, identity_basis,
                                                                _pair_operator)
from src.SingleReference.HedinCycles.schemes import gw_level, start_level

SMALL = Grids(beta=20.0, n_fermion=64, n_vertex=8, m_boson=64, m_vertex=4)
CUT = 1e-4
#: cycle 1 through both routes with the cut, relative (measured 1.3e-16)
IDENTITY_TOL = 1e-12
#: SG-Gamma/W without its lag against SG-I/L, a grid-edge gap (3.6e-7 on He/cc-pVDZ at these grids, which the
#: matsubara test bars at 3e-6 on the dimer): the cut moves it by at most this fraction of what it moves Sigma^(2)
#: (measured 1.8e-9 against 2.9e-6, 6e-4 of it)
LAG_SHIFT_FRACTION = 0.01
#: the mirrored transfers and the blocks of boson frequencies against the full box and one block, relative (rounding:
#: measured up to 5.6e-15 and 2e-16, and 8.9e-16 for the partial fractions' build in blocks on random inputs)
MIRROR_TOL = 1e-13
#: the contractions as matrix products against einsum on random arrays, relative (measured 6.6e-16 and 1.4e-15)
CONTRACTION_TOL = 1e-12
#: the cut factors' integrals against the eigen-truncation (relative to the largest integral) and their Gram matrix
#: off its diagonal (relative), measured 1.1e-15 and 2.9e-16
FACTOR_TOL = 1e-12
MIRROR_GRIDS = Grids(beta=20.0, n_fermion=32, n_vertex=6, m_boson=48, m_vertex=6)
#: the reorderings (tangents.REORDERINGS) against the code before them, Sigma^(2) and the vertex box, relative
#: (rounding: measured up to 2.0e-15 on H2/6-31G, and 3.1e-15 with the 2s-2p pairs of He/cc-pVDZ at 1.001 times the
#: gap)
REORDER_TOL = 1e-12
#: the ratio of He/cc-pVDZ's 2p - 2s level difference to the partial fractions' gap in check_fraction_pairs
NEAR_GAP = 1.001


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
    return check(a < CONTRACTION_TOL and b < CONTRACTION_TOL, 'sandwich and the pair operator against einsum',
                 f'{a:.1e}, {b:.1e}')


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
    return ok & check(len(B) == 77 and len(cut) == keep.sum() == 53 and err < FACTOR_TOL and offdiag < FACTOR_TOL,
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
    gaps, il = [], {}
    for name, backend in (('full', full), ('cut', alg)):
        il[name] = run_cycles(backend, 'sg_il', 'HF', 2)
        lag = run_cycles(backend, 'sg_gw', 'HF', 2, lag=False)
        gaps.append((lag.sigmas[2].at_grid()[low] - il[name].sigmas[2].at_grid()[low])
                    / np.abs(il[name].sigmas[2].at_grid()[low]).max())
    routes = relative(b.sigmas[1].at_grid()[low], il['cut'].sigmas[1].at_grid()[low])
    shift = np.abs(gaps[1] - gaps[0]).max()
    moved = relative(b.sigmas[2].at_grid()[low], a.sigmas[2].at_grid()[low])
    ok &= check(routes < IDENTITY_TOL and shift < LAG_SHIFT_FRACTION * moved,
                'with the cut, cycle 1 is the same through both routes, and SG-Gamma/W without its lag misses SG-I/L '
                'by what it misses without the cut', f'routes {routes:.1e}, lag gap {np.abs(gaps[1]).max():.1e} '
                f'with the cut and {np.abs(gaps[0]).max():.1e} without, apart by {shift:.1e} where the cut moves '
                f'Sigma^(2) by {moved:.1e}')
    return ok


def cpus():
    """The CPUs this process may run on, counted as threads.resolve_workers counts them (the affinity mask where
    the platform has one)."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def check_threads():
    if cpus() < 2:
        print('  [skip] this process may run on one CPU, and the two-worker checks need two')
        return True
    with blas_single_threaded(min_threads=1):          # the serial run on the BLAS thread the threaded one takes
        ok = _check_threads()
    return ok & check_failed_transfer()


def _check_threads():
    mol = molecule('H 0 0 0; H 0 0 0.74', '6-31g', 'H2/6-31G')
    one, two = MatsubaraBackend(mol, 'HF', SMALL, n_workers=1), MatsubaraBackend(mol, 'HF', SMALL, n_workers=2)
    same, serial = [], {}
    for scheme in ('sg_gw', 'sg_il'):
        serial[scheme] = run_cycles(one, scheme, 'HF', 2).sigmas[2].at_grid()
        same.append(np.array_equal(serial[scheme], run_cycles(two, scheme, 'HF', 2).sigmas[2].at_grid()))
    saved = tangents.fork_available
    try:                                               # the threads where the platform does not fork
        tangents.fork_available = lambda: False
        same.append(np.array_equal(serial['sg_gw'], run_cycles(two, 'sg_gw', 'HF', 2).sigmas[2].at_grid()))
    finally:
        tangents.fork_available = saved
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
                 'H2/6-31G: two workers give the serial cycle 2 of SG-Gamma/W and SG-I/L and the cycle-based kernel '
                 'at fixed form bitwise, as forked processes and (SG-Gamma/W) as threads where fork is taken away',
                 f'{same}')


def check_failed_transfer():
    """A transfer that raises in a forked worker: _each_transfer raises RuntimeError with the child's traceback,
    naming the transfers of the failed worker's range, and the BLAS threads are what they were before."""
    mol = molecule('H 0 0 0; H 0 0 0.74', 'sto-3g', 'H2/STO-3G')
    alg = MatsubaraBackend(mol, 'HF', SMALL, n_workers=2)
    g, N, naux = alg.grids, alg.ctx.N, alg.ctx.naux
    t = Tangents(alg, Seed(alg.line0, ThreePoint(alg.ctx, False, np.zeros((len(g.boson_m), naux, N, N), complex))))

    def transfer(k):
        if t.transfers[k] == 1:
            raise np.linalg.LinAlgError('the transfer m = 1 refuses (the test)')
    before = blas_threads()
    try:
        t._each_transfer(transfer)
        raised = ''
    except RuntimeError as err:
        raised = str(err)
    after = blas_threads()
    named = 'transfer m = 0 to transfer m = 4' in raised     # the second of two ranges over m = -4 .. 4
    return check('1 of 2 forked workers failed' in raised and named and 'LinAlgError' in raised
                 and 'the transfer m = 1 refuses' in raised and before == after,
                 "a transfer that raises in a forked worker: a RuntimeError with the child's traceback, naming the "
                 'transfers of its range, and the BLAS threads restored',
                 (raised.splitlines()[1] if raised else 'nothing raised') + f', BLAS threads {before} -> {after}')


def check_workers():
    mol = molecule('H 0 0 0; H 0 0 0.74', 'sto-3g', 'H2/STO-3G')
    saved = os.environ.get('OMP_NUM_THREADS')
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
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            tight = tight_alg.transfer_workers
    finally:
        if saved is None:
            os.environ.pop('OMP_NUM_THREADS', None)
        else:
            os.environ['OMP_NUM_THREADS'] = saved
    transfers, n_cpus = len(SMALL.vertex_m), cpus()
    warned = any('memory' in str(w.message) for w in caught)
    return check(unset == 1 and from_env == min(2, n_cpus, transfers) and capped == min(n_cpus, transfers)
                 and tight == 1 and warned == (min(2, n_cpus) > 1),
                 'transfer_workers: 1 without OMP_NUM_THREADS, the variable where set, the CPUs this process may run on '
                 'or the transfers where fewer, and 1 (with a warning) where the memory holds one transfer',
                 f'{unset}, {from_env}, {capped} of {n_cpus} CPUs and {transfers} transfers, {tight}, warned {warned}')


def _cycle2(system, start, scheme, w_order='4,1', tile=None, grids=MIRROR_GRIDS):
    """Sigma^(2) on the fermion grid and, for SG-Gamma/W, the cycle-2 vertex box, and the run's Tangents decisions."""
    numerics = Numerics(hedin=grids.section(), layout=dict(tile_gb=tile) if tile else {})
    alg = MatsubaraBackend(system, start, numerics, w_order=w_order, n_workers=1)
    hist = run_cycles(alg, scheme, start, 2)
    vertex = hist.vertices[2].dyn if scheme == 'sg_gw' else None
    return hist.sigmas[2].at_grid(), vertex, alg, hist


def check_mirrored_transfers():
    h2 = molecule('H 0 0 0; H 0 0 0.74', '6-31g', 'H2/6-31G')
    mf = scf.RHF(gto.M(atom='H 0 0 0; H 0 0 0.74', basis='sto-3g', verbose=0)).run(conv_tol=1e-12)
    h2so = from_pyscf(mf, 'H2/STO-3G spin orbitals')
    dimer = hubbard_dimer(1.0, 1.0, eps=(0.0, 0.4), spin_adapted=True)
    cases = [(h2, s, sch, '4,1') for s in ('H', 'HF') for sch in ('sg_gw', 'sg_il')]
    cases += [(h2, 'HF', 'sg_gw', '1,4'), (h2so, 'HF', 'sg_gw', '4,1')]
    cases += [(dimer, s, sch, '4,1') for s in ('H', 'HF') for sch in ('cb_gw', 'cb_il')]
    worst, decisions, missed = 0.0, [], []
    spy = tangents.Tangents._mirrored
    saved = tangents.USE_TRANSFER_SYMMETRY
    try:
        def recording(self, *args):
            decisions.append(spy(self, *args))
            return decisions[-1]
        tangents.Tangents._mirrored = recording
        for system, start, scheme, w_order in cases:
            decisions.clear()
            filled = _cycle2(system, start, scheme, w_order)
            taken = list(decisions)
            decisions.clear()
            tangents.USE_TRANSFER_SYMMETRY = False
            try:
                computed = _cycle2(system, start, scheme, w_order)
            finally:
                tangents.USE_TRANSFER_SYMMETRY = saved
            full = list(decisions)
            worst = max(worst, relative(filled[0], computed[0]))
            if filled[1] is not None:
                worst = max(worst, relative(filled[1], computed[1]))
            # every tangent of an SG run is filled (the derivative along the map), at least one of a cycle-based run
            # (the kernel's directions that keep the symmetry), none where the switch is off
            fine = bool(taken) and (all(taken) if scheme.startswith('sg') else any(taken)) and not any(full)
            name = f'{system.name} {scheme} from {start!r}' + (f" w_order '{w_order}'" if w_order != '4,1' else '')
            print(f'    {name}: {sum(taken)} of {len(taken)} tangents filled, {sum(full)} of {len(full)} with the '
                  f'mirror off')
            if not fine:
                missed.append(name)
    finally:
        tangents.Tangents._mirrored = spy
    ok = check(worst < MIRROR_TOL and not missed,
               'the transfers -m filled from +m equal those computed in full, and each case takes the mirror (every '
               "SG tangent, a cycle-based run's symmetric directions), in SG and cycle-based runs from both starts, "
               "w_order '1,4' and spin orbitals", f'{worst:.1e} relative over {len(cases)} runs'
               + (f', not taken: {missed}' if missed else ''))
    # the derivative along the map is filled, a direction that breaks time reversal is computed in full
    _, _, alg, hist = _cycle2(h2, 'HF', 'sg_gw')
    legs = hist.legs
    g = alg.grids
    sym = ThreePoint(alg.ctx, False, np.stack([legs.vertex.static_at(m) for m in g.boson_m]), legs.vertex.dyn)
    rng = np.random.default_rng(7)
    rough = ThreePoint(alg.ctx, False, rng.standard_normal(sym.static.shape) + 1j * rng.standard_normal(sym.static.shape))
    decided = []
    for Y in (sym, rough):
        t = Tangents(alg, Seed(alg.line0, Y))
        t(hist.sigmas[1])
        decided.append(t.mirrored)
    ok &= check(decided == [True, False],
                "the derivative along the map is filled, a complex random direction is computed in full",
                f'{decided}')
    return ok & check_mirror_refuses_complex(alg, sym)


def check_mirror_refuses_complex(alg, sym):
    """Time reversal needs real factors and a real one-body part: _mirrored takes the start line with the derivative
    along the map's direction, and refuses the same with a complex Hermitian one-body part (h + 0.1i A, A real
    antisymmetric) or with complex factors (B e^(0.3i)). Before 2026-12-01 these two checks compared conj(X) with
    itself, and both complex cases were taken."""
    t = Tangents(alg, Seed(alg.line0, sym))
    tG = t(alg.line0)
    N = alg.ctx.N
    A = np.random.default_rng(3).standard_normal((N, N))
    twisted = Line(alg.ctx, np.diag(alg.e) + 0.1j * (A - A.T), None, ('line',))
    rotated = copy.copy(t)
    rotated.ctx = copy.copy(alg.ctx)
    rotated.ctx.B = alg.ctx.B * np.exp(0.3j)
    taken = [t._mirrored(alg.line0, None, None, tG), t._mirrored(twisted, None, None, tG),
             rotated._mirrored(alg.line0, None, None, tG)]
    return check(taken == [True, False, False], 'the mirror takes a real one-body part and real factors, and refuses '
                 'a complex Hermitian one-body part and complex factors', f'{taken}')


def engine_blocks(alg):
    """The engine's own blocks of boson positions (Tangents._chain_blocks) for a seed of one source per Coulomb
    factor, the derivative along the map's."""
    N, naux = alg.ctx.N, alg.ctx.naux
    seed = Seed(alg.line0, ThreePoint(alg.ctx, False, np.zeros((len(alg.grids.boson_m), naux, N, N), complex)))
    return [len(b) for b in Tangents(alg, seed)._chain_blocks()]


def check_blocks():
    h2 = molecule('H 0 0 0; H 0 0 0.74', '6-31g', 'H2/6-31G')
    dimer = hubbard_dimer(1.0, 1.0, eps=(0.0, 0.4), spin_adapted=True)
    worst, rows, agree, several = 0.0, [], True, True
    for system, start, scheme in ((h2, 'HF', 'sg_gw'), (dimer, 'H', 'cb_gw')):
        one = _cycle2(system, start, scheme)
        few = _cycle2(system, start, scheme, tile=2e-5)
        worst = max(worst, relative(few[0], one[0]))
        for tile, alg in (('default', one[2]), ('2e-5 GB', few[2])):
            blocks = engine_blocks(alg)
            agree &= blocks[0] == alg._tangent_block()
            shown = f'{len(blocks)} of {blocks[0]}' if len(set(blocks)) == 1 else f'{blocks}'
            rows.append(f'{system.name} at the {tile} tile: blocks {shown}')
        several &= len(engine_blocks(few[2])) > 1
    tiny = MatsubaraBackend(h2, 'HF', Numerics(hedin=MIRROR_GRIDS.section(), layout=dict(tile_gb=1e-9)))
    agree &= tiny._tangent_block() == 1 and set(engine_blocks(tiny)) == {1}
    ok = check(worst < MIRROR_TOL and several, 'a transfer built in several blocks of boson frequencies equals one block',
               f'{worst:.1e} relative; ' + '; '.join(rows))
    ok &= check(agree, "the memory model's block is the engine's own (Tangents._chain_blocks), one frequency at least",
                f'model {one[2]._tangent_block()} and {few[2]._tangent_block()} on the dimer, {tiny._tangent_block()} '
                f'at a tile below one frequency')
    _, _, alg, hist = _cycle2(h2, 'HF', 'sg_gw')
    _, _, _, from_h = _cycle2(h2, 'H', 'sg_gw')
    return ok & check(identity_basis(alg.line0) and identity_basis(hist.lines[1]) and not identity_basis(from_h.lines[1]),
                      "the transforms to a line's eigenbasis are skipped where it is the identity (the start line, and "
                      "G^(1) from 'HF', whose static part is the start's) and kept for G^(1) from 'H' (its exchange term "
                      "moves the levels)")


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
    ok = check(not cuts and not workers, 'a factor_cut outside (0, 1) and an n_workers that is not a positive '
               'integer are refused', f'accepted: {cuts + workers}' if cuts or workers else '9 cases')
    # check_memory's refusal names its three parts, and suggests a smaller tile only where the fixed parts leave room
    alg, messages = MatsubaraBackend(he, 'HF', SMALL), []
    for parts in ((3000.0, 500.0, 500.0, 2000.0), (3000.0, 1500.0, 1000.0, 2000.0)):
        alg._memory_parts = lambda *args, parts=parts: parts
        try:
            alg.check_memory(2)
            messages.append('')
        except ValueError as err:
            messages.append(str(err))
    named = all('for one transfer' in m and "pair maps" in m and 'vertex-box result held twice' in m for m in messages)
    tile = ['tile_gb' in m for m in messages]
    return ok & check(named and tile == [True, False], "check_memory's refusal names one transfer's arrays, the pair "
                      'maps and the vertex-box result, and suggests a smaller tile_gb only where the fixed parts leave '
                      'room', f'tile suggested: {tile}')


# ---------------------------------------------------------------------------------------------- the reorderings (9)
ALL_REORDERINGS = tangents.REORDERINGS


@contextlib.contextmanager
def reorderings(which):
    """tangents.REORDERINGS set to `which` inside the block, restored after it."""
    saved = tangents.REORDERINGS
    tangents.REORDERINGS = frozenset(which)
    try:
        yield
    finally:
        tangents.REORDERINGS = saved


@contextlib.contextmanager
def taken():
    """Counts of the reorderings the engine takes inside the block, from spies on its methods: 'fractions'
    (_static_fractions builds), 'box_sums' (_sigma_terms on the start line with a perturbed coupling or vertex),
    'solve' (_solve_vertex with a static kernel and R N_aux > N^2), 'fixed_point' (_apply_kernel giving the vertex's own
    tangent) and 'shared_triangle' (triangle calls that _triangle did not compute), each where the reordering is in
    tangents.REORDERINGS; and 'off_start_line' (_sigma_terms on another line) and 'solve_small' (static solves with
    R N_aux <= N^2)."""
    T = Tangents
    saved = {k: getattr(T, k) for k in ('_static_fractions', '_sigma_terms', '_solve_vertex', '_apply_kernel',
                                         'triangle', '_triangle')}
    counts = dict.fromkeys(('fractions', 'box_sums', 'solve', 'fixed_point', 'shared_triangle', 'off_start_line',
                            'solve_small'), 0)
    calls = {'triangle': 0, 'computed': 0}

    def fractions(self, *args):
        counts['fractions'] += 1
        return saved['_static_fractions'](self, *args)

    def sigma_terms(self, G, coupling, vertex, dcoupling, t_vertex, bare_with_correction):
        if G.dyn is None and identity_basis(G):
            if (dcoupling is not None or t_vertex is not None) and 'box_sums' in tangents.REORDERINGS:
                counts['box_sums'] += 1
        else:
            counts['off_start_line'] += 1
        return saved['_sigma_terms'](self, G, coupling, vertex, dcoupling, t_vertex, bare_with_correction)

    def solve_vertex(self, vertex, G, K):
        if K.is_static:
            if self.seed.nsrc * self.ctx.naux > self.ctx.N ** 2:
                counts['solve'] += 'solve' in tangents.REORDERINGS
            else:
                counts['solve_small'] += 1
        return saved['_solve_vertex'](self, vertex, G, K)

    def apply_kernel(self, K, L):
        out = saved['_apply_kernel'](self, K, L)
        counts['fixed_point'] += out is not None and out is self.memo.get(id(L.vertex))
        return out

    def triangle(self, *args):
        calls['triangle'] += 1
        return saved['triangle'](self, *args)

    def compute(self, *args):
        calls['computed'] += 1
        return saved['_triangle'](self, *args)
    T._static_fractions, T._sigma_terms, T._solve_vertex = fractions, sigma_terms, solve_vertex
    T._apply_kernel, T.triangle, T._triangle = apply_kernel, triangle, compute
    try:
        yield counts
    finally:
        for k, f in saved.items():
            setattr(T, k, f)
        counts['shared_triangle'] = calls['triangle'] - calls['computed']


def _compare(a, b):
    """The largest relative difference of Sigma^(2) and of the vertex box (where both have one) of two _cycle2 runs."""
    worst = relative(a[0], b[0])
    return max(worst, relative(a[1], b[1])) if a[1] is not None and b[1] is not None else worst


def check_reorderings():
    h2 = molecule('H 0 0 0; H 0 0 0.74', '6-31g', 'H2/6-31G')
    worst, rows, missed, none = 0.0, [], [], {}
    for start in ('HF', 'H'):
        for scheme in ('sg_gw', 'sg_il'):
            with taken() as counts:
                every = _cycle2(h2, start, scheme)
            with reorderings(()):
                none[start, scheme] = _cycle2(h2, start, scheme)
            worst = max(worst, _compare(every, none[start, scheme]))
            # the start line's reorderings and the solve in every run, the fixed point in SG-I/L, shared triangles in
            # SG-Gamma/W from 'HF' (its polarizability and the TDHF vertex's tangent ask for the same triangle; from 'H'
            # the start's vertex is 1 and no vertex is solved)
            want = ['fractions', 'box_sums', 'solve'] + (['fixed_point'] if scheme == 'sg_il' else
                                                         ['shared_triangle'] if start == 'HF' else [])
            if not all(counts[k] for k in want):
                missed.append(f'{scheme} from {start!r}')
            rows.append(f"{scheme} from {start!r}: " + ', '.join(f'{k} {counts[k]}' for k in want))
    print('    ' + '\n    '.join(rows))
    ok = check(worst < REORDER_TOL and not missed, 'cycle 2 with every reordering equals the code before them, and '
               'each run takes its reorderings (SG-Gamma/W and SG-I/L on H2/6-31G from both starts)',
               f'{worst:.1e} relative' + (f', not taken in {missed}' if missed else ''))
    alone = {}
    for change in sorted(ALL_REORDERINGS):
        scheme = 'sg_il' if change == 'fixed_point' else 'sg_gw'
        with reorderings({change}):
            with taken() as counts:
                run = _cycle2(h2, 'HF', scheme)
        alone[change] = (_compare(run, none['HF', scheme]), counts[change])
    ok &= check(all(d < REORDER_TOL and n for d, n in alone.values()), 'each reordering alone equals the code before '
                "them, and is taken (H2/6-31G from 'HF')",
                ', '.join(f'{k} {d:.1e} ({n})' for k, (d, n) in alone.items()))
    return ok


def check_fraction_pairs():
    he = molecule('He 0 0 0', 'cc-pvdz', 'He/cc-pVDZ')
    x = MatsubaraBackend(he, 'HF', SMALL).line0.x            # the start's levels, the same at every beta
    beta = NEAR_GAP * tangents.fraction_gap(1.0) / (x[2] - x[1])
    grids = Grids(beta=beta, n_fermion=32, n_vertex=6, m_boson=48, m_vertex=6)
    kept = tangents.fraction_pairs(x, beta)
    ratio = (x[2] - x[1]) / tangents.fraction_gap(beta)
    worst, fractions = 0.0, 0
    for scheme in ('sg_gw', 'sg_il'):
        with taken() as counts:
            every = _cycle2(he, 'HF', scheme, grids=grids)
        with reorderings(()):
            worst = max(worst, _compare(every, _cycle2(he, 'HF', scheme, grids=grids)))
        fractions += counts['fractions']
    # the diagonal and the 2p block are kept (11 pairs), the 2s-2p pairs just above the gap are not
    shape = int(kept.sum()) == 11 and kept[2:, 2:].all() and not kept[1, 2:].any() and fractions == 2
    return check(worst < REORDER_TOL and shape, 'the partial fractions with degenerate pairs and pairs just above the '
                 "gap equal the direct product (He/cc-pVDZ from 'HF', SG-Gamma/W and SG-I/L)",
                 f'{worst:.1e} relative at beta = {beta:.4f} / Ha, the 2s-2p pairs at {ratio:.4f} times the gap, '
                 f'{int(kept.sum())} pairs kept')


def check_fallbacks():
    dimer = hubbard_dimer(1.0, 1.0, eps=(0.0, 0.4), spin_adapted=True)
    with taken() as counts:
        every = _cycle2(dimer, 'H', 'cb_gw')
    with reorderings(()):
        none = _cycle2(dimer, 'H', 'cb_gw')
    bitwise = np.array_equal(every[0], none[0])
    fell_back = (counts['off_start_line'] > 0 and counts['solve_small'] > 0
                 and not any(counts[k] for k in ('fractions', 'box_sums', 'solve', 'fixed_point')))
    ok = check(bitwise and fell_back, "the cycle-based Gamma/W kernel on the dimer from 'H' (self-energy tangents on "
               'G^(1), solves at R N_aux <= N^2) gives the code before the reorderings bitwise',
               f"{counts['off_start_line']} self-energy tangents off the start line, {counts['solve_small']} small "
               f'solves, bitwise {bitwise}')
    # the TDHF vertex's tangent along one direction on H2/6-31G: R N_aux <= N^2, the old order, K chi scaled
    h2 = molecule('H 0 0 0; H 0 0 0.74', '6-31g', 'H2/6-31G')
    alg = MatsubaraBackend(h2, 'HF', Numerics(hedin=MIRROR_GRIDS.section()), n_workers=1)
    vertex = alg.solve_vertex(alg.line0, alg.kernel(start_level(alg, 'HF'), alg.line0))
    N, nb = alg.ctx.N, len(alg.grids.boson_m)
    rng = np.random.default_rng(11)
    Y = rng.standard_normal((nb, 1, N, N)) + 1j * rng.standard_normal((nb, 1, N, N))
    tangents_at = []
    for which in (ALL_REORDERINGS, ()):
        with reorderings(which):
            t = Tangents(alg, Seed(alg.line0, ThreePoint(alg.ctx, False, Y)))
            tangents_at.append(np.stack([t(vertex).at(k).copy() for k in range(len(alg.grids.vertex_m))]))
    small = alg.ctx.naux <= N * N
    same = np.array_equal(*tangents_at)
    return ok & check(small and same, "the TDHF vertex's tangent along one direction (R N_aux <= N^2 on H2/6-31G) "
                      'gives the code before the reorderings bitwise',
                      f'N_aux {alg.ctx.naux}, N^2 {N * N}, bitwise {same}'
                      + ('' if same else f', {relative(*tangents_at):.1e} relative'))


def check_shared_triangle():
    h2 = molecule('H 0 0 0; H 0 0 0.74', '6-31g', 'H2/6-31G')
    alg = MatsubaraBackend(h2, 'HF', Numerics(hedin=MIRROR_GRIDS.section()), n_workers=1)
    N, nb = alg.ctx.N, len(alg.grids.boson_m)
    gam = np.repeat(alg.ctx.B[None], nb, axis=0)                     # a static vertex on the boson grid
    rng = np.random.default_rng(5)

    def engine():
        Y = rng.standard_normal((nb, 1, N, N)) + 1j * rng.standard_normal((nb, 1, N, N))
        return Tangents(alg, Seed(alg.line0, ThreePoint(alg.ctx, False, Y)))
    stale = 0
    for _ in range(50):                                              # engines made and released in turn, at m = 0
        e = engine()
        t = e(alg.line0)
        stale += not np.array_equal(e.triangle(t, gam, 0), e._triangle(t, gam, 0))
        e.release()
        del e, t
    e = engine()
    t = e(alg.line0)
    a = e.triangle(t, gam, 2)
    b = e.triangle(t, gam.copy(), 2)
    c = e.triangle(t, gam, 2)
    e.release()
    d = e.triangle(t, gam, 2)
    rules = b is a and c is not a and d is not c and not a.flags.writeable and np.array_equal(a, d)
    return check(stale == 0 and rules, 'engines made and released in turn get their own triangle at m = 0, a second '
                 'equal call shares the first one\'s (read-only), a third and one after release() compute it again',
                 f'{stale} stale of 50, sharing as described {rules}')


def check_fraction_blocks():
    """The partial fractions' build in blocks of its own (tangents.fraction_block_bytes): the same J_c, J_b and kept
    rows of H from any blocks, and a run's blocks those that fit the tile by fraction_block_bytes."""
    rng = np.random.default_rng(3)
    N, Q, n_vertex, m_boson, m_vertex, beta = 6, 5, 3, 20, 3, 12.0
    bosons, n = np.arange(-m_boson, m_boson + 1), np.arange(-n_vertex, n_vertex)
    nb = len(bosons)

    def cplx(*shape):
        return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    x = np.sort(rng.uniform(-1.5, 2.5, N))
    x[3] = x[2]                                                 # a degenerate pair, which keeps the direct product
    B = rng.standard_normal((Q, N, N))
    C, gam = cplx(nb, Q, N, N), cplx(nb, Q, N, N)

    def weights(nf, pos):
        """g_b(nu + w) on the start line at the fermionic indices nf and boson positions pos, (len(pos), N, len(nf))."""
        iv = 1j * (2 * (nf[None, :] + bosons[pos][:, None]) + 1) * np.pi / beta
        return 1.0 / (iv[:, None, :] - x[None, :, None])
    engine = types.SimpleNamespace(ctx=types.SimpleNamespace(B=B, N=N), bosons=bosons,
                                   g=types.SimpleNamespace(vertex_n=n, beta=beta))
    builds = {}
    for size in (1, 7, nb):
        blocks = [slice(s, min(s + size, nb)) for s in range(0, nb, size)]
        builds[size] = Tangents._static_fractions(engine, types.SimpleNamespace(x=x), C, gam, gam - B[None], True,
                                                  blocks, list(range(m_vertex + 1)), weights)
    one = builds[1]
    worst = max(relative(b[i], one[i]) for b in builds.values() for i in (0, 1, 4))
    same = all(b[2] == one[2] and np.array_equal(b[3], one[3]) for b in builds.values()) and len(one[3]) > N
    ok = check(worst < MIRROR_TOL and same, 'the partial fractions built in blocks of one, seven and all boson '
               'frequencies agree (J_c, J_b and the kept rows of H)', f'{worst:.1e} relative, {len(one[3])} pairs kept')
    # a run gives the build the blocks that fit the tile by fraction_block_bytes, more than a transfer's products take
    h2 = molecule('H 0 0 0; H 0 0 0.74', '6-31g', 'H2/6-31G')
    got, spy = [], Tangents._static_fractions

    def recording(self, *args):
        got.append([sl.stop - sl.start for sl in args[5]])
        return spy(self, *args)
    Tangents._static_fractions = recording
    try:
        alg = _cycle2(h2, 'HF', 'sg_gw', tile=2e-5)[2]
    finally:
        Tangents._static_fractions = spy
    g, N = alg.grids, alg.ctx.N
    nb = 2 * g.m_boson + 1
    size = tangents.transfer_block_size(alg.numerics, tangents.fraction_block_bytes(N))
    products = tangents.transfer_block_size(alg.numerics, 16 * N * N * 2 * g.n_vertex * alg.ctx.naux
                                            * tangents.SIGMA_PRODUCT_ARRAYS)
    want = [min(size, nb - s) for s in range(0, nb, size)]
    return ok & check(bool(got) and all(b == want for b in got) and size > products,
                      "a run gives the partial fractions' build the blocks that fit the tile by "
                      "tangents.fraction_block_bytes, more frequencies than a transfer's products take",
                      f'H2/6-31G at a tile of 2e-5 GB: {len(got)} build(s) in {len(want)} blocks of {size} '
                      f'frequencies, the products {products}')


def check_fraction_memory():
    h2 = molecule('H 0 0 0; H 0 0 0.74', '6-31g', 'H2/6-31G')
    alg = MatsubaraBackend(h2, 'HF', Numerics(hedin=MIRROR_GRIDS.section()), n_workers=1)
    g, N = alg.grids, alg.ctx.N
    bosons = 2 * g.m_boson + 1
    pairs = int(tangents.fraction_pairs(alg.line0.x, g.beta).sum())
    expected = 16 * ((4 * g.n_vertex + 2 * g.m_vertex) * N ** 4 + pairs * bosons * N ** 2)
    per_w = 16 * (2 * N ** 4 + N ** 3)                         # the build's H, the bare part's product and one copy
    build = per_w * min(bosons, tangents.transfer_block_size(alg.numerics, per_w))
    model = alg._fraction_bytes()
    with reorderings(ALL_REORDERINGS - {'fractions'}):
        off = alg._fraction_bytes()
    in_parts = alg._memory_parts()[1] == (3 * bosons * N ** 4 * 16 + expected + build) / 1e6
    held, largest = [], []
    spy = Tangents._static_fractions

    def holding(self, *args):
        out = spy(self, *args)
        held.append(out[0].nbytes + out[1].nbytes + out[4].nbytes)
        largest.append(max(sl.stop - sl.start for sl in args[5]))
        return out
    saved = tangents.USE_TRANSFER_SYMMETRY
    Tangents._static_fractions = holding
    try:
        _cycle2(h2, 'HF', 'sg_gw')
        tangents.USE_TRANSFER_SYMMETRY = False
        _cycle2(h2, 'HF', 'sg_gw')
    finally:
        Tangents._static_fractions = spy
        tangents.USE_TRANSFER_SYMMETRY = saved
    exact = len(held) == 2 and held[0] < expected and held[1] == expected
    block = bool(largest) and max(largest) * per_w == build
    return check(model == expected + build and off == 0 and in_parts and exact and block, 'the memory model counts the '
                 'partial fractions with one block of their build (0 without them), the build\'s largest block is the '
                 'model\'s, and a run without the mirror holds exactly the fractions',
                 f'{expected / 1e6:.3g} MB on H2/6-31G ({pairs} pairs kept) and a block of {build / 1e6:.3g} MB '
                 f'({max(largest, default=0)} frequencies), held {[h / 1e6 for h in held]} MB with and without the '
                 f'mirror')


def run():
    warnings.simplefilter('ignore')
    print('-- 1. the contractions')
    ok = check_contractions()
    print('\n-- 2. leading_factors')
    ok &= check_leading_factors()
    print('\n-- 3. the cut on the responses only')
    ok &= check_responses_only()
    print('\n-- 4. the transfers over workers')
    ok &= check_threads()
    print('\n-- 5. transfer_workers')
    ok &= check_workers()
    print('\n-- 6. refusals')
    ok &= check_refusals()
    print('\n-- 7. the mirrored transfers')
    ok &= check_mirrored_transfers()
    print('\n-- 8. blocks of boson frequencies')
    ok &= check_blocks()
    print('\n-- 9. the reorderings')
    ok &= check_reorderings()
    ok &= check_fraction_pairs()
    ok &= check_fallbacks()
    ok &= check_shared_triangle()
    ok &= check_fraction_blocks()
    ok &= check_fraction_memory()
    print('\nALL PASSED' if ok else '\nFAILURES DETECTED')
    return ok


def test_hedin_cycles_speedups():
    assert run()


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
