"""One run of the Hedin cycles' Matsubara backend over real MPI ranks, across nodes, each rank with forked workers.

    python tests/test_hedin_cycles_ranks_mpi.py                                              # one rank
    OMP_NUM_THREADS=1 mpirun -n 4 --map-by ppr:2:node --bind-to none python tests/test_hedin_cycles_ranks_mpi.py

Script, not a pytest module: it initializes MPI. The simulated-rank gate is tests/test_hedin_cycles_ranks.py. This one
runs the same three runs (SG-I/L in a target column with weighted pairs, with and without the closed boson sums, and
SG-Gamma/W in every column) on the wire, where the ranks fork their workers after MPI has started, which the simulated
ranks, being threads, never do:

  * every rank makes its own SCF and enters the run with its own orbitals, half of them with other signs on the odd
    ranks, which also hold one Coulomb factor fewer,
  * Sigma^(2) on every rank is rank 0's, bitwise,
  * and the run on one rank with one worker that rank 0 makes, to SPLIT_TOL (bitwise on nodes of one CPU type, printed),
  * each rank forks WORKERS workers, which leave without touching MPI, and the communicator still works after them.

--bind-to none keeps a rank's workers off the one core that mpirun would otherwise bind the rank to. Every rank's
verdict is gathered, and the largest peak resident memory of a rank is printed.
"""
import os
import resource
import sys
import time
import warnings

for _v in ('OPENBLAS', 'OMP', 'VECLIB_MAXIMUM', 'MKL'):
    os.environ[f'{_v}_NUM_THREADS'] = '1'

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.Base.utils.parallel.mpi_grid import distributed, grid_comm  # noqa: E402
from src.Base.utils.parallel.threads import resolve_workers  # noqa: E402
from src.SingleReference.HedinCycles import run_cycles       # noqa: E402
from test_distributed_fit_mpi import Gate                    # noqa: E402
from test_hedin_cycles_point_group import backend            # noqa: E402
from test_hedin_cycles_ranks import SPLIT_TOL, SYMMETRY, beta_of, rank_system, rel, runs, same  # noqa: E402

#: the forked workers of each rank, fewer where the rank may use fewer CPUs
WORKERS = 2


def sigma2(name, rank, workers):
    """Sigma^(2) of one of the runs from this rank's own SCF, its signs and factors those of rank_system(rank % 2)."""
    label, scheme, targets, hedin = runs()[name]
    hedin = dict(hedin)
    alg = backend(label, symmetry=SYMMETRY[label], n_workers=workers,
                  system=rank_system(label, rank % 2, hedin.pop('ncore', 0)), beta=beta_of(label), **hedin)
    return run_cycles(alg, scheme, 'HF', 2, targets=targets).sigmas[2].at_grid(), alg.transfer_workers


def main(comm):
    warnings.simplefilter('ignore')
    gate = Gate(comm)
    gate.section('one run of the Hedin cycles')
    nodes = gate.everyone(os.uname().nodename)
    cpus = gate.everyone(len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count())
    gate.info(f'{gate.size} rank(s) on {len(set(nodes))} node(s), CPUs a rank may use: {cpus}')
    for name in runs():
        t0 = time.time()
        with distributed(comm):
            sigma, workers = sigma2(name, gate.rank, WORKERS)
        seconds = time.time() - t0
        every = gate.everyone(sigma)
        gate.check(all(same(s, every[0]) for s in every), f'{name}: every rank holds rank 0\'s Sigma^(2)',
                   f'{seconds:.1f} s, workers a rank {gate.everyone(workers)}')
        err, bits = 0.0, True
        if gate.rank == 0:
            one, _ = sigma2(name, 0, 1)
            err, bits = rel(sigma, one), same(sigma, one)
        gate.check(err <= SPLIT_TOL, f'{name}: against the run on one rank with one worker',
                   'bitwise' if bits else f'{err:.1e}')
    gate.check(workers == WORKERS, f'each rank forked {WORKERS} workers', f'{resolve_workers(WORKERS, WORKERS)} of its '
               f'CPUs may run them')
    peak = max(gate.everyone(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    gate.info(f'largest peak resident memory of a rank (ru_maxrss): {peak}')
    return gate.finish()


if __name__ == '__main__':
    sys.exit(main(grid_comm()[0]))
