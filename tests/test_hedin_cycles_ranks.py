"""One run of the Hedin cycles' Matsubara backend split over ranks, forked workers and blocks of memory (fast,
2026-12-22). Inside mpi_grid.distributed(comm) every rank runs the same cycles, and the transfers of the vertex box,
which the tangent engine computes independently, are shared among the ranks (tangents.Tangents._sigma_terms,
docs/parallel.md). A run with targets (SG-I/L's cycle 2 in target columns) also keeps its memory small: the start's
vertex on the pairs that carry weight (backend.PairVertex), the vertex box met by the self-energy's line transfer by
transfer (backend.BoxSum) and the static direction's partial fractions a few row orbitals at a time
(Tangents._row_pass). The ranks here are threads (simulated_comm.run_simulated), tests/test_hedin_cycles_ranks_mpi.py
runs them on MPI. H2O/STO-3G runs without symmetry, N2/STO-3G in D2h, at the grids of
tests/test_hedin_cycles_targets.py, everything at one BLAS thread.

1. Ranks: SG-I/L with a target, weighted pairs and the closed boson sums on H2O over 2, 3 and 9 ranks (9 are more than
   the 7 transfers, so that some ranks hold none), the same on N2 without the closed sums over 2 ranks, and SG-Gamma/W
   in every column on H2O over 2 ranks, each bitwise the run on one rank, on every rank. Each rank gets a system of its
   own, its orbitals with other signs, on odd ranks one Coulomb factor fewer, and a beta that differs in the last
   digits, as separate SCF runs on CPUs of two types would give, so that the check fails where a rank keeps its own.
2. The other schemes and options over 2 ranks, bitwise one rank in the same way, on H2 and LiH in STO-3G at small grids
   (option_runs): the cycle-based schemes, cycle 3 with and without the lag, a target without weighted pairs, from the
   start 'H', with a factor cut and in spin orbitals, SG-Gamma/W with both linearized options and with the closed boson
   sums. The density response of SG-I/L's cycle 2, the other Hartree term's history and a quasiparticle, each made by
   every rank, are one rank's too.
3. Ranks that are not parts of one calculation: a self-energy that rounding (a factor 1 + 1e-13) moves on rank 1 ends as
   rank 0's on both, in every cycle and in other_hartree, and one that is 1e-6 apart raises a RuntimeError on both
   (MatsubaraBackend.agreed). Backends built before the ranks' block are refused inside it by both ranks (run_comm),
   and those built inside run on each rank alone. Where one rank's node holds too little memory both refuse the run,
   with and without targets, and stay in step for the next one (check_memory). The memory model of a run with targets
   counts the transfers of this rank alone.
4. Forked workers: the three runs of check 1 with two workers a rank, bitwise the runs with one, and forked (skipped
   where this process may run on one CPU).
5. Small blocks: the runs with targets at a tile of SMALL_TILE GB, where the static map takes several blocks of the
   box's frequencies and the pass one row orbital at a time (both counted), against the default tile to SPLIT_TOL, and
   over 2 ranks bitwise the run on one rank at that tile. The same on H2O at a tile that lets the pass take two row
   orbitals at a time, where the transfers of one rank alone would let it take three.
6. The start's vertex on its pairs: PairVertex against the dense solve's array of a run without weighted pairs, read by
   an integer, a slice, an index array and a tuple, in blocks of factors (block), in target columns (columns) and with
   the bare vertex (with_bare), to VERTEX_TOL, its half at negative frequencies the conjugate to the bit, the solve made
   once for both of a run's BSEs, and real_product against numpy's promoted product.
7. The kernel's matrix: Kernel.static_matrix against static_apply on every unit pair, singlet and triplet, and
   read-only.
8. The final sums on the diagonal start line (_diagonal_sigma) against the general ones (_three_point_sigma), SG-I/L's
   and SG-Gamma/W's cycle 1 with and without the closed sums, to SPLIT_TOL, with the same path counters and held-out
   residuals of rounding size in both, and each made by the sums it names (counted).
9. The vertex box met by the line: Sigma^(2)'s target column from along_map with the self-energy's line against the one
   that holds the box part, and the same with the transfers -m computed (USE_TRANSFER_SYMMETRY off) and with the mirror
   images met on their own (a line taken as not its own mirror image), each to SPLIT_TOL, and the memory model's box at
   least twice what the met box holds (its sums and their copy).
10. The refusals: a closing line without target columns, sources that are not the Coulomb factors, a box part met by
   another line than the self-energy's, and one in SG-Gamma/W's self-energy.
11. The shapes of rank 0 (backend._rank0_arrays): three ranks of N2 in D2h, two of which hold one Coulomb factor fewer,
   no irreps, a start that lost them, or one factor fewer after the factor cut, each get the system, start line and
   factors of the run on one rank, bitwise, and where rank 0 has no irreps no rank has. The systems handed in stay as
   they were. Closed boson sums that rank 1 alone would leave out are taken by both. Ranks that hold two different
   molecules are refused, on both.

Run: python tests/test_hedin_cycles_ranks.py (about 30 s on one BLAS thread, two forked workers for a second, 1.5 GB
peak footprint), or under pytest.
"""
import contextlib
import os
import sys
import threading
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import numpy as np

from test_hedin_cycles_matsubara import check
import test_hedin_cycles_targets
from test_hedin_cycles_point_group import backend, mean_field, refused, system_of
from test_hedin_cycles_speedups import cpus
from test_hedin_cycles_targets import CLOSED_COUNTS, homo
from src.Base.numerics.constants import HEDIN_IRREP_TOL
from src.Base.numerics.numerics import Numerics
from src.Base.utils.parallel import memory, simulated_comm
from src.Base.utils.parallel.mpi_grid import current_comm, distributed
from src.Base.utils.parallel.simulated_comm import run_simulated
from src.Base.utils.parallel.threads import blas_single_threaded
from src.SingleReference.HedinCycles import run_cycles
from src.SingleReference.HedinCycles.matsubara import backend as backend_module, dlr, starts, tangents
from src.SingleReference.HedinCycles.matsubara.backend import MatsubaraBackend, PairVertex, ThreePoint, real_product
from src.SingleReference.HedinCycles.matsubara.quasiparticles import quasiparticle
from src.SingleReference.HedinCycles.matsubara.systems import Reference, System
from src.SingleReference.HedinCycles.schemes import other_hartree, start_level

#: two orders of the same sums, relative to the largest element (measured up to 5e-16 on these runs, 2026-12-22)
SPLIT_TOL = 1e-13
#: the vertex from its pair density against the dense solve, relative (measured up to 5e-16): the pairs left out carry
#: weights below HEDIN_PAIR_WEIGHT_CUT of the largest
VERTEX_TOL = 1e-11
#: the tile (GB) of check 3: the static map's blocks hold two frequencies of the box and the pass one row orbital
SMALL_TILE = 2e-5
#: the held-out residual of a final sum's DLR tail where it is rounding
RESIDUAL_BAR = 1e-9
#: whether pyscf runs each molecule with symmetry: as in the targets test, and LiH/STO-3G without
SYMMETRY = {**test_hedin_cycles_targets.SYMMETRY, 'LiH-sto': False}
#: the grids of check 2: two transfers beside the zero one for the runs that fork no worker and hold every pair, four for
#: the rest
SMALL = dict(n_fermion=24, n_vertex=3, m_boson=8, m_vertex=2)
MID = dict(n_fermion=40, n_vertex=4, m_boson=16, m_vertex=4)
#: the seconds a rank waits for the others in check 3, where a rank that stops alone would leave them waiting for ever
WAIT = 30.0


def rank_system(label, rank, ncore=0, spin_adapted=True):
    """The system of label as this rank's own SCF might give it: every (rank + 1)-th orbital with the other sign, and on
    odd ranks without the smallest Coulomb factor, as where rounding puts it below HEDIN_FACTOR_TOL on their CPU."""
    s = system_of(label, SYMMETRY[label], spin_adapted, ncore)
    d = np.where(np.arange(s.norb) % (rank + 1) == 0, -1.0, 1.0) if rank else np.ones(s.norb)
    ref = Reference(d[:, None] * s.reference.density * d, s.reference.levels)
    return System(d[:, None] * s.h * d, d[:, None] * s.B[rank % 2:] * d, s.nelec, s.name, s.spin, ref, s.irreps)


def beta_of(label):
    mf = mean_field(label, SYMMETRY[label])
    nocc = mf.mol.nelectron // 2
    return 30.0 / (mf.mo_energy[nocc] - mf.mo_energy[nocc - 1])


@contextlib.contextmanager
def setting(module, name, value):
    """module.name set to value inside the block, restored after it."""
    saved = getattr(module, name)
    setattr(module, name, value)
    try:
        yield
    finally:
        setattr(module, name, saved)


#: the three runs of checks 1 to 3: label, scheme, targets, hedin arguments
def runs():
    return {'H2O, SG-I/L with a target and the closed sums': ('H2O-sto', 'sg_il', (homo('H2O-sto') - 1,), dict(
                weighted_pairs=True, closed_boson_sums=True, **CLOSED_COUNTS)),       # the HOMO without the frozen 1s
            'N2, SG-I/L with a target': ('N2-sto', 'sg_il', (homo('N2-sto'),), dict(weighted_pairs=True)),
            'H2O, SG-Gamma/W': ('H2O-sto', 'sg_gw', None, {})}


_ONE = {}


def sigma2(name, ranks=1, workers=1):
    """Sigma^(2) of one of the runs on every rank, as a list."""
    label, scheme, targets, hedin = runs()[name]
    hedin = dict(hedin)
    ncore = hedin.pop('ncore', 0)
    systems, beta = [rank_system(label, rank, ncore) for rank in range(ranks)], beta_of(label)

    def one(comm):
        rank = 0 if comm is None else comm.Get_rank()
        alg = backend(label, symmetry=SYMMETRY[label], n_workers=workers, system=systems[rank],
                      beta=beta * (1 + 1e-13 * rank), **hedin)
        return run_cycles(alg, scheme, 'HF', 2, targets=targets).sigmas[2].at_grid()

    return [one(None)] if ranks == 1 else run_simulated(one, ranks)


def one_rank(name):
    if name not in _ONE:
        _ONE[name] = sigma2(name)[0]
    return _ONE[name]


def same(a, b):
    return np.array_equal(a, b, equal_nan=True)


def rel(a, b):
    """The largest difference relative to b's largest element, the columns outside the targets (NaN in both) left
    out."""
    if not np.array_equal(np.isnan(a), np.isnan(b)):
        return np.inf
    return float(np.nanmax(np.abs(a - b)) / np.nanmax(np.abs(b)))


def check_ranks():
    ok = True
    for name, counts in zip(runs(), ((2, 3, 9), (2,), (2,))):
        for ranks in counts:
            every = sigma2(name, ranks=ranks)
            ok &= check(len(every) == ranks and all(same(s, one_rank(name)) for s in every),
                        f'{name}: {ranks} ranks, bitwise one rank on every rank')
    return ok


def option_runs():
    """The runs of check 2: label, scheme, cycles, run_cycles' options, and the backend's arguments (hedin's, with ncore,
    start and spin_adapted among them)."""
    target, weighted = dict(targets=(homo('LiH-sto'),)), dict(MID, weighted_pairs=True)
    return {'CB-Gamma/W, cycle 2': ('H2-sto', 'cb_gw', 2, {}, SMALL),
            'CB-I/L, cycle 2': ('H2-sto', 'cb_il', 2, {}, SMALL),
            'SG-I/L, cycle 3': ('H2-sto', 'sg_il', 3, {}, SMALL),
            'SG-Gamma/W, cycle 3': ('H2-sto', 'sg_gw', 3, {}, SMALL),
            'SG-Gamma/W without the lag, cycle 3': ('H2-sto', 'sg_gw', 3, dict(lag=False), SMALL),
            'SG-I/L with a target, every pair': ('LiH-sto', 'sg_il', 2, target, MID),
            "SG-I/L with a target from the start 'H'": ('LiH-sto', 'sg_il', 2, target, dict(weighted, start='H')),
            'SG-I/L with a target and a factor cut': ('LiH-sto', 'sg_il', 2, target, dict(weighted, factor_cut=0.1)),
            'SG-I/L with a target in spin orbitals': ('H2-sto', 'sg_il', 2, dict(targets=(1,)),
                                                      dict(weighted, spin_adapted=False)),
            'SG-Gamma/W, both linearized options': ('LiH-sto', 'sg_gw', 2, dict(hartree='linearized',
                                                                                screening='linearized'), MID),
            'SG-Gamma/W with the closed sums': ('LiH-sto', 'sg_gw', 2, {}, dict(MID, m_boson=64, ncore=1,
                                                                               closed_boson_sums=True))}


def option_backend(name, systems, comm=None):
    """The backend of one of option_runs on this rank, from its own system and beta."""
    label, _, _, _, hedin = option_runs()[name]
    hedin = {k: v for k, v in hedin.items() if k not in ('ncore', 'start', 'spin_adapted')}
    rank = 0 if comm is None else comm.Get_rank()
    return MatsubaraBackend(systems[rank], option_runs()[name][4].get('start', 'HF'),
                            Numerics(hedin=dict(hedin, beta=beta_of(label) * (1 + 1e-13 * rank))), n_workers=1)


def option_systems(name, ranks):
    """One of option_runs' systems on every rank. Made before the ranks start: they are threads, and share pyscf."""
    label, _, _, _, hedin = option_runs()[name]
    beta_of(label)
    return [rank_system(label, rank, hedin.get('ncore', 0), hedin.get('spin_adapted', True)) for rank in range(ranks)]


def option_run(name, alg):
    _, scheme, cycles, options, hedin = option_runs()[name]
    return run_cycles(alg, scheme, hedin.get('start', 'HF'), cycles, **options)


def over_ranks(name, read, ranks=2):
    """read(alg, hist) of one of option_runs on one rank, and on every one of `ranks`."""
    systems = option_systems(name, ranks)

    def one(comm=None):
        alg = option_backend(name, systems, comm)
        return read(alg, option_run(name, alg))
    return one(), run_simulated(one, ranks)


def check_options():
    ok = True
    for name in option_runs():
        hedin, taken = option_runs()[name][4], []

        def read(alg, hist):
            # that the run took the closed sums and that the cut left factors out, where its arguments ask for them
            taken.append((alg.closed_sums() is not None) == hedin.get('closed_boson_sums', False)
                         and (alg.ctx.naux < len(alg.ctx.B_hf)) == ('factor_cut' in hedin))
            return [s.at_grid() for s in hist.sigmas]
        one, every = over_ranks(name, read)
        ok &= check(all(same(a, b) for sigmas in every for a, b in zip(sigmas, one)) and np.isfinite(one[1]).all()
                    and all(taken), f'{name}: 2 ranks, bitwise one rank on every rank, in every cycle')

    def read(alg, hist):
        q = quasiparticle(alg, hist, 2, homo('LiH-sto'))
        return [alg.density_response(hist, 2).data, other_hartree(alg, hist).sigmas[2].at_grid(),
                np.array([q.energy, q.weight])]
    with setting(sys.modules[__name__], 'option_runs', lambda: {'reading': ('LiH-sto', 'sg_il', 2, {}, MID)}):
        one, every = over_ranks('reading', read)
    return ok & check(all(same(a, b) for values in every for a, b in zip(values, one)),
                      "the density response of cycle 2, the other Hartree term's run and a quasiparticle read on 2 "
                      'ranks, bitwise one rank', f'the HOMO at {one[2][0]:.6f} Ha, Z = {one[2][1]:.3f}')


def endings(fn, ranks=2):
    """What fn(comm) gives on each of the ranks, or the ValueError or RuntimeError it raises there, in words. A rank left
    waiting for one that has stopped raises after WAIT seconds."""
    def waiting(self, size, init=simulated_comm._SimulatedWorld.__init__):
        init(self, size)
        self.barrier = threading.Barrier(size, timeout=WAIT)

    def one(comm):
        try:
            return fn(comm)
        except (ValueError, RuntimeError) as exc:
            return f'{type(exc).__name__}: {exc}'
    with setting(simulated_comm._SimulatedWorld, '__init__', waiting):
        return run_simulated(one, ranks)


def check_one_calculation():
    name = 'SG-I/L with a target, every pair'
    systems, h = option_systems(name, 2), homo('LiH-sto')
    alone = option_run(name, option_backend(name, systems)).sigmas[2].at_grid()

    # rank 1's Hartree and vertex terms moved by a factor 1 + size
    def moved(real, size):
        def call(self, *args):
            out, comm = real(self, *args), current_comm()
            if comm is not None and comm.Get_rank() == 1:
                out.static = out.static * (1 + size)
                out.dyn = None if out.dyn is None else out.dyn * (1 + size)
            return out
        return call

    def every_sigma(comm):
        alg = option_backend(name, systems, comm)
        hist = run_cycles(alg, 'sg_il', 'HF', 2)
        return [s.at_grid() for s in hist.sigmas] + [other_hartree(alg, hist).sigmas[2].at_grid()]
    out = {}
    for size in (0.0, 1e-13, 1e-6):
        with setting(MatsubaraBackend, 'sigma_il', moved(MatsubaraBackend.sigma_il, size)), \
                setting(MatsubaraBackend, 'sigma_h', moved(MatsubaraBackend.sigma_h, size)):
            out[size] = endings(every_sigma)
    ok = check(all(same(a, b) for a, b in zip(*out[1e-13])) and max(map(rel, out[1e-13][0], out[0.0][0])) <= SPLIT_TOL,
               'a self-energy that rounding moves on rank 1 is rank 0\'s on both, in every cycle and in other_hartree')
    ok &= check(all(isinstance(e, str) and 'RuntimeError: the ranks of this run disagree' in e and 'rank 1 ' in e
                    for e in out[1e-6]), 'one that is 1e-6 apart raises a RuntimeError on both ranks',
                f'{out[1e-6][0]}'[:150])

    def outside(comm):
        with distributed(None):
            alg = option_backend(name, systems, comm)
        return option_run(name, alg)

    def inside(comm):
        alg = option_backend(name, systems, comm)
        with distributed(None):
            return option_run(name, alg).sigmas[2].at_grid()
    ok &= check(all(isinstance(e, str) and 'ValueError: 2 ranks share a run on a backend that was built on 1' in e
                    for e in endings(outside)),
                'backends built before the ranks\' block are refused inside it by both ranks')
    ok &= check(all(same(s, alone) for s in endings(inside)), 'backends built inside it run on each rank alone')

    state = threading.local()

    def refusing(comm):
        """Two runs that rank 1's node cannot hold, each refused where the caller goes on, and one that fits."""
        said = []
        for state.small, options in ((True, dict(targets=(h,))), (True, {}), (False, dict(targets=(h,)))):
            alg = option_backend(name, systems, comm)
            try:
                said.append(run_cycles(alg, 'sg_il', 'HF', 2, **options).sigmas[2].at_grid())
            except ValueError as exc:
                said.append(str(exc))
        return said
    allowance = memory.allocation_max_memory_mb

    def of_this_rank(*args, **kwargs):
        small = getattr(state, 'small', False) and current_comm().Get_rank() == 1
        return 1e-3 if small else allowance(*args, **kwargs)
    with setting(memory, 'allocation_max_memory_mb', of_this_rank):
        said = endings(refusing)
    ok &= check(all(isinstance(s, list) and all(isinstance(t, str) and 'every one of the 2 ranks may use' in t
                                                for t in s[:2]) and same(s[2], alone) for s in said),
                'where one rank\'s node holds too little memory both refuse the run, and both make the next one')

    def model(comm=None):
        alg = backend('H2O-sto', symmetry=False, weighted_pairs=True, system=system_of('H2O-sto', False))
        return sum(alg._target_memory_parts(1)[:3]), 16 * alg.ctx.naux * alg.ctx.N ** 2 / 1e6, alg.grids.m_vertex + 1
    whole, direction, transfers = model()
    shared = [m for m, _, _ in run_simulated(model, transfers)]
    return ok & check(len(set(shared)) == 1 and whole - shared[0] >= (transfers - 1) * direction,
                      f'the memory model of a run with targets counts a rank\'s own transfers: {transfers} on one rank, '
                      f'one on each of {transfers}',
                      f'{whole:.2f} and {shared[0]:.2f} MB, {direction:.3f} MB a direction')


def check_rank0_shapes():
    """What a threshold decides on each rank, its arrays' shapes or presence: in what the backends hold, and for the
    closed boson sums in a run."""
    label, cut = 'N2-sto', 0.1
    beta, whole = beta_of(label), [rank_system(label, rank) for rank in range(3)]
    bare = [System(s.h, s.B, s.nelec, s.name, s.spin, s.reference) for s in whole]              # without irreps

    def inputs(systems, comm=None):
        alg = backend(label, system=systems[0 if comm is None else comm.Get_rank()], beta=beta, factor_cut=cut)
        s, st = alg.system, alg.start
        return [s.h, s.B, s.irreps, s.reference.density, s.reference.levels, st.e, st.C, st.F, st.irreps, alg.ctx.B,
                alg.ctx.B_hf, None if alg.ctx.pair_blocks is None else np.concatenate(alg.ctx.pair_blocks),
                np.array([st.gap, st.mu, st.irreps_dropped or 0.0])]

    def on_rank(rank, real, change):
        """real with its result changed on one of the ranks."""
        def call(*args):
            out, comm = real(*args), current_comm()
            return change(out) if comm is not None and comm.Get_rank() == rank else out
        return call

    def equal(got, one):
        return len(got) == len(one) and all((a is None) == (b is None) and (a is None or same(a, b))
                                            for a, b in zip(got, one))
    ok, one = True, inputs(whole)
    counts, before = [len(s.B) for s in whole], [s.B.copy() for s in whole]
    # rank 1 has no irreps, rank 2's start couples them above the bound, and rank 1 cuts one factor more
    with setting(starts, 'eigh_by_irrep', on_rank(2, starts.eigh_by_irrep,
                                                  lambda out: out[:3] + (10 * HEDIN_IRREP_TOL,))), \
            setting(backend_module, 'leading_factors', on_rank(1, backend_module.leading_factors, lambda B: B[1:])):
        every = endings(lambda comm: inputs([whole[0], bare[1], whole[2]], comm), 3)
    ok &= check(counts[1] == counts[0] - 1 and one[2] is not None and one[8] is not None and len(one[9]) < len(one[10])
                and all(equal(got, one) for got in every),
                'ranks with other numbers of Coulomb factors, before and after the cut, and without irreps in the system '
                'or in the start: every one takes rank 0\'s', f'{counts} factors, {len(one[9])} after the cut')
    every = endings(lambda comm: inputs([bare[0], whole[1], whole[2]], comm), 3)
    ok &= check(all(equal(got, inputs(bare)) and got[2] is None and got[11] is None for got in every),
                'and where rank 0 has no irreps no rank has')
    ok &= check(all(np.array_equal(s.B, b) for s, b in zip(whole, before)), 'the caller\'s systems stay as they were')
    name = 'SG-Gamma/W with the closed sums'
    systems = option_systems(name, 2)

    def closed_run(comm=None):
        alg = option_backend(name, systems, comm)
        return [np.array(alg.closed_sums() is not None), option_run(name, alg).sigmas[2].at_grid()]
    with setting(dlr.ClosedSums, 'reasons', on_rank(1, dlr.ClosedSums.reasons, lambda out: ['rank 1 alone'])):
        one, every = closed_run(), endings(closed_run)
    ok &= check(bool(one[0]) and all(equal(got, one) for got in every),
                'closed boson sums whose grid fails its check on one rank alone: both take rank 0\'s, bitwise one rank')
    other = [rank_system('H2-sto', 0), rank_system('LiH-sto', 1)]
    said = endings(lambda comm: MatsubaraBackend(other[comm.Get_rank()], 'HF', Numerics(hedin=dict(MID, beta=beta))))
    return ok & check(all(isinstance(e, str) and e.startswith('ValueError: lockstep') for e in said),
                      'ranks that hold two different molecules are still refused, on both', f'{said[0]}'[:120])


def check_workers():
    if cpus() < 2:
        print('  [skip] forked workers: this process may run on one CPU')
        return True
    ok = True
    for name in runs():
        forked, fork = [], tangents.fork_ranges

        def counted(fn, count, workers, **kwargs):
            forked.append(workers)
            return fork(fn, count, workers, **kwargs)
        with setting(tangents, 'fork_ranges', counted):
            two = sigma2(name, workers=2)[0]
        ok &= check(same(two, one_rank(name)) and forked and set(forked) == {2},
                    f'{name}: two forked workers, bitwise one', f'forked {len(forked)} times')
    return ok


def check_small_blocks():
    ok = True
    orbitals, blocks = [], []
    saved_orbitals, saved_blocks = tangents.row_pass_orbitals, tangents.Tangents._nu_blocks

    def row_pass_orbitals(*args):
        orbitals.append(saved_orbitals(*args))
        return orbitals[-1]

    def nu_blocks(self, *args):
        out = saved_blocks(self, *args)
        blocks.append(len(out))
        return out

    for name in list(runs())[:2]:
        big = one_rank(name)
        with setting(tangents, 'HEDIN_TILE_GB', SMALL_TILE):
            orbitals.clear()
            blocks.clear()
            with setting(tangents, 'row_pass_orbitals', row_pass_orbitals), \
                    setting(tangents.Tangents, '_nu_blocks', nu_blocks):
                small = sigma2(name)[0]
            two = sigma2(name, ranks=2)
        err = rel(small, big)
        ok &= check(err <= SPLIT_TOL and set(orbitals) == {1} and max(blocks) > 1 and all(same(s, small) for s in two),
                    f'{name}: a tile of {SMALL_TILE:g} GB against the default, and over 2 ranks bitwise',
                    f'{err:.1e}, {set(orbitals)} row orbital at a time, up to {max(blocks)} blocks of frequencies')

    # ranges of the row orbital that hold several of them, as a larger molecule's do, at a tile where the frequencies of
    # one rank's transfers alone would let the pass take three at a time and those of every rank's let it take two
    name = list(runs())[0]
    alg = backend('H2O-sto', **runs()[name][3])
    g, N, Q = alg.grids, alg.ctx.N, alg.ctx.naux
    tile = 3 * tangents._row_bytes(N, Q, 2 * g.n_vertex, g.m_vertex // 2, 1) / 2 ** 30
    with setting(tangents, 'HEDIN_TILE_GB', tile), setting(tangents, 'STATIC_PASS_CHUNKS', 2):
        orbitals.clear()
        with setting(tangents, 'row_pass_orbitals', row_pass_orbitals):
            one, two = sigma2(name)[0], sigma2(name, ranks=2)
    err = rel(one, one_rank(name))
    return ok & check(err <= SPLIT_TOL and set(orbitals) == {2} and all(same(s, one) for s in two),
                      f'{name}: the pass takes as many row orbitals at a time on every rank, bitwise one rank',
                      f'{err:.1e}, {set(orbitals)} at a time')


def start_kernel(alg):
    S0 = start_level(alg, 'HF')
    return alg.kernel(lambda G: alg.sigma_h(G) + S0(G), alg.line0)


def check_pair_vertex():
    ok = True
    for label in ('H2O-sto', 'N2-sto'):
        dense = backend(label, symmetry=SYMMETRY[label])
        c = dense.solve_vertex(dense.line0, start_kernel(dense)).static
        alg = backend(label, symmetry=SYMMETRY[label], weighted_pairs=True)
        alg.check_memory(2, 'sg_il', targets=(homo(label),))                       # a run with targets
        vertex = alg.solve_vertex(alg.line0, start_kernel(alg))
        X, B, M, N = vertex.static, alg.ctx.B, alg.grids.m_boson, alg.ctx.N
        # the factors and orbitals of the two backends are those of one mean field, made twice the same way
        assert np.array_equal(B, dense.ctx.B)
        some, rows, cols = np.array([0, M, 2 * M]), slice(1, 4), np.array([0, N - 1])
        reads = {'an integer': (X[M + 2], c[M + 2]), 'a slice': (X[M - 2:M + 3], c[M - 2:M + 3]),
                 'an index array': (X[some], c[some]), 'a tuple': (X[some, rows], c[some, rows]),
                 'a tuple with an integer': (X[M + 1, 2, 1:3], c[M + 1, 2, 1:3]),
                 'block': (X.block(some, rows), c[some, rows]), 'columns': (X.columns(cols), c[..., cols]),
                 'with_bare': (X.with_bare(B)[some], c[some] + B[None]),
                 'with_bare, block': (X.with_bare(B).block(some, rows), (c + B[None])[some, rows]),
                 'with_bare, columns': (X.with_bare(B).columns(cols), (c + B[None])[..., cols])}
        errors = {k: rel(a, b) if a.shape == b.shape else np.inf for k, (a, b) in reads.items()}
        again = alg.solve_vertex(alg.line0, start_kernel(alg))
        ok &= check(isinstance(X, PairVertex) and X.shape == c.shape and len(X) == len(c)
                    and max(errors.values()) <= VERTEX_TOL
                    and all(np.array_equal(X[M - m], X[M + m].conj()) for m in (1, M)) and again.static.S is X.S,
                    f'{label}: the vertex on its {len(X.P)} of {N * N} pairs against the dense solve, solved once',
                    f'{max(errors.values()):.1e} ({max(errors, key=errors.get)})')
    rng = np.random.default_rng(5)
    A, Z = rng.normal(size=(7, 5)), rng.normal(size=(5, 9)) + 1j * rng.normal(size=(5, 9))
    err = max(rel(real_product(A, Z), A @ Z), rel(real_product(A, Z[:, 1::2]), A @ Z[:, 1::2]))
    return ok & check(err <= 1e-14, 'real_product against the promoted product, also of a strided matrix', f'{err:.1e}')


def check_kernel_matrix():
    alg = backend('H2O-sto', symmetry=False)
    K = start_kernel(alg)
    N = alg.ctx.N
    unit = np.eye(N * N).reshape(N * N, N, N)
    worst = max(rel(K.static_matrix(t), K.static_apply(unit, t).reshape(N * N, N * N).T.real) for t in (False, True))
    return check(worst <= 1e-14 and not K.static_matrix().flags.writeable
                 and start_kernel(alg).static_matrix() is K.static_matrix(),
                 'Kernel.static_matrix against static_apply on every unit pair, one read-only matrix for equal kernels',
                 f'{worst:.1e}')


def check_diagonal_sums():
    ok = True
    for scheme in ('sg_il', 'sg_gw'):
        for closed in (False, True):
            hedin = dict(closed_boson_sums=True, **CLOSED_COUNTS) if closed else {}
            out, made = [], []

            def counted(self, *args, real=MatsubaraBackend._diagonal_sigma):
                made[-1] += 1
                return real(self, *args)
            for identity in (tangents.identity_basis, lambda line: False):        # the diagonal line taken as general
                made.append(0)
                with setting(tangents, 'identity_basis', identity), \
                        setting(MatsubaraBackend, '_diagonal_sigma', counted):
                    alg = backend('H2O-sto', symmetry=False, **hedin)
                    out.append((run_cycles(alg, scheme, 'HF', 1).sigmas[1].at_grid(),
                                {k: v for k, v in alg.closed_sums_info['paths'].items() if 'final sum' in k},
                                alg.closed_sums_info['tail_residual']))
            (a, paths_a, res_a), (b, paths_b, res_b) = out
            err = rel(a, b)
            residuals = (res_a is None and res_b is None) if not closed else max(res_a, res_b) <= RESIDUAL_BAR
            ok &= check(err <= SPLIT_TOL and paths_a == paths_b and residuals and made[0] > 0 and made[1] == 0,
                        f'{scheme}, cycle 1{" with the closed sums" if closed else ""}: the sums on the diagonal line '
                        f'against the general ones', f'{err:.1e}, {paths_a}, residuals {res_a}, {res_b}, {made[0]} on '
                        f'the diagonal line and {made[1]}')
    return ok


def cycle2_column(closing=True, **hedin):
    """SG-I/L's -v G^(1) X^(2) in the HOMO's column on H2O, with X's box part met as it is made or held, and X."""
    alg = backend('H2O-sto', symmetry=False, weighted_pairs=True, **hedin)
    h = (homo('H2O-sto') - alg.system.B.shape[1] + 7,)                             # one lower with the 1s frozen
    alg.check_memory(2, 'sg_il', targets=h)
    hist = run_cycles(alg, 'sg_il', 'HF', 1)
    G = alg.dyson(hist.sigmas[1])
    alg.check_memory(2, 'sg_il', targets=h)
    X = alg.along_map(hist.sigmas[1], hist.l1, targets=h, line=G if closing else None)
    return alg.sigma_il(G, X).at_grid(), X, alg, G


def check_box_sum():
    ok = True
    for hedin in ({}, dict(closed_boson_sums=True, **CLOSED_COUNTS)):
        held, X, _, _ = cycle2_column(closing=False, **hedin)
        met, Xm, alg, _ = cycle2_column(**hedin)
        counted, holds = 1e6 * alg._target_memory_parts(1)[2], Xm.box_sum.rows.nbytes
        with setting(tangents, 'USE_TRANSFER_SYMMETRY', False):
            every, _, _, _ = cycle2_column(**hedin)
        with setting(dlr, 'line_even', lambda line: False):
            own, _, _, _ = cycle2_column(**hedin)
        errors = [rel(x, held) for x in (met, every, own)]
        ok &= check(max(errors) <= SPLIT_TOL and X.dyn is not None and X.box_sum is None and Xm.dyn is None
                    and Xm.box_sum is not None and counted >= 2 * holds,
                    f'the vertex box met by the line as it is made{" with the closed sums" if hedin else ""}, with the '
                    f'transfers -m computed, and with their images met on their own, against the box held',
                    ', '.join(f'{e:.1e}' for e in errors) + f', {holds / 1e3:.0f} kB of {counted / 1e3:.0f} counted')
    return ok


def check_refusals():
    _, X, alg, G = cycle2_column()
    Y = ThreePoint(alg.ctx, False, np.zeros((len(alg.grids.boson_m), 1, alg.ctx.N, alg.ctx.N), dtype=complex))
    ok = check(refused(lambda: tangents.Tangents(alg, tangents.Seed(alg.line0, Y), closing=G), 'target columns'),
               'a closing line without target columns is refused')
    hist = run_cycles(alg, 'sg_il', 'HF', 1)
    engine = tangents.Tangents(alg, tangents.Seed(alg.line0, Y), cols=[0], closing=G)
    ok &= check(refused(lambda: engine(hist.sigmas[1]), 'one source per Coulomb factor'),
                'a closing line with one source in place of the Coulomb factors is refused')
    engine.release()
    ok &= check(refused(lambda: alg.sigma_il(alg.dyson(hist.sigmas[1]), X), 'another line'),
                'a box part met by another line than the self-energy\'s is refused')
    return ok & check(refused(lambda: alg.sigma_gw(G, None, X), 'box'), 'and so is one in SG-Gamma/W\'s self-energy')


def run():
    warnings.simplefilter('ignore')
    ok = True
    with blas_single_threaded(min_threads=1):
        for i, (title, fn) in enumerate((('ranks', check_ranks), ('the other schemes and options', check_options),
                                         ('ranks that are not parts of one calculation', check_one_calculation),
                                         ('forked workers', check_workers),
                                         ('small blocks', check_small_blocks),
                                         ('the start\'s vertex on its pairs', check_pair_vertex),
                                         ('the kernel\'s matrix', check_kernel_matrix),
                                         ('the final sums on the diagonal line', check_diagonal_sums),
                                         ('the vertex box met by the line', check_box_sum),
                                         ('the refusals', check_refusals),
                                         ('rank 0\'s shapes', check_rank0_shapes)), 1):
            print(f'{chr(10) if i > 1 else ""}-- {i}. {title}')
            ok &= fn()
    print('\nALL PASSED' if ok else '\nFAILURES DETECTED')
    return ok


def test_hedin_cycles_ranks():
    assert run()


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
