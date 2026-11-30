"""Processes over contiguous ranges of tasks by fork (`Base.utils.parallel.processes`, fast).

The Hedin cycles' tangent engine runs the transfers of its vertex box in forked processes (Tangents._each_transfer),
because its threads stop gaining at about two. What the module must hold, checked here:

1. contiguous_ranges(count, workers): the ranges cover range(count) in order, without gaps or overlaps, at most
   `workers` of them (at most `count`), their sizes differing by one at most.
2. fork_ranges with shared_zeros: children that write their rows of a shared array (each row a few matrix products
   of its own) give the parent exactly the rows a serial loop makes, bitwise, at 1, 2 and 3 workers, with BLAS at
   one thread in both (threads.blas_single_threaded, as the engine holds it).
3. A child that raises: fork_ranges raises RuntimeError naming how many children failed and carrying the child's
   traceback, after every child has ended, and the other children's rows are written.
4. fork_available is True on POSIX.

Skipped where the platform does not fork. Run: python tests/test_processes.py (1 s), or under pytest.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np

from src.Base.utils.parallel.processes import contiguous_ranges, fork_available, fork_ranges, shared_zeros
from src.Base.utils.parallel.threads import blas_single_threaded


def check(ok, what, detail=''):
    print(f"  [{'ok' if ok else 'FAIL'}] {what}" + (f'   ({detail})' if detail else ''))
    return bool(ok)


def row(i, n=60):
    """A row of products that BLAS makes: deterministic in i."""
    a = np.random.default_rng(i).standard_normal((n, n)) + 1j * np.random.default_rng(1000 + i).standard_normal((n, n))
    return (a @ a.conj().T @ a).sum(axis=0)


def check_ranges():
    ok = True
    for count, workers in ((10, 3), (7, 7), (5, 9), (1, 4), (12, 1)):
        ranges = contiguous_ranges(count, workers)
        covered = [i for a, b in ranges for i in range(a, b)]
        sizes = [b - a for a, b in ranges]
        ok &= check(covered == list(range(count)) and len(ranges) <= min(workers, count)
                    and max(sizes) - min(sizes) <= 1,
                    f'contiguous_ranges({count}, {workers}) covers the tasks in order, evenly', f'{ranges}')
    return ok


def check_shared_rows():
    count = 9
    with blas_single_threaded(min_threads=1):
        serial = np.array([row(i) for i in range(count)])
        same = []
        for workers in (1, 2, 3):
            out = shared_zeros((count, serial.shape[1]))

            def fill(i0, i1):
                for i in range(i0, i1):
                    out[i] = row(i)
            fork_ranges(fill, count, workers)
            same.append(bool(np.array_equal(out, serial)))
    return check(all(same), 'children writing their rows of a shared array give the serial rows bitwise',
                 f'1, 2, 3 workers: {same}')


def check_failure():
    count = 6
    out = shared_zeros((count,), dtype=float)

    def fill(i0, i1):
        for i in range(i0, i1):
            if i == 4:
                raise ValueError('task four refuses')
            out[i] = i + 1.0
    try:
        fork_ranges(fill, count, 3)
        raised = ''
    except RuntimeError as err:
        raised = str(err)
    return check('1 of 3 forked workers failed' in raised and 'task four refuses' in raised
                 and list(out[:4]) == [1.0, 2.0, 3.0, 4.0],
                 "a child that raises makes fork_ranges raise with its traceback, the others' rows written",
                 f'{list(out)}')


def run():
    if not fork_available():
        print('the platform does not fork: skipped')
        return True
    print('-- 1. ranges')
    ok = check_ranges()
    print('\n-- 2. shared rows')
    ok &= check_shared_rows()
    print('\n-- 3. a failing child')
    ok &= check_failure()
    print('\n-- 4. fork_available')
    ok &= check(fork_available() == hasattr(os, 'fork'), 'fork_available is True on POSIX')
    print('\nALL PASSED' if ok else '\nFAILURES DETECTED')
    return ok


def test_processes():
    assert run()


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
