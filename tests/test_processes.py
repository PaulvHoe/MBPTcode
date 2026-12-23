"""Processes over contiguous ranges of tasks by fork (`Base.utils.parallel.processes`, fast).

The Hedin cycles' tangent engine runs the transfers of its vertex box in forked processes (Tangents._each_transfer),
because its threads stop gaining at about two. What the module must hold, checked here:

1. contiguous_ranges(count, workers): the ranges cover range(count) in order, without gaps or overlaps, at most
   `workers` of them (at most `count`), their sizes differing by one at most.
2. fork_ranges with shared_zeros: children that write their rows of a shared array (each row a few matrix products
   of its own) give the parent exactly the rows a serial loop makes, bitwise, at 1, 2 and 3 workers, with BLAS at
   one thread in both (threads.blas_single_threaded, as the engine holds it).
3. A child that raises, in each of three ranges in turn, beside two that would sleep 60 s: fork_ranges raises
   RuntimeError within seconds, naming how many children failed, carrying the child's traceback and naming the tasks of
   its range (by `name`), and the two sleepers are killed and reaped. A child killed by a signal is reported as such
   ('killed by signal 9'), not by its raw wait status. A child that fails after the others have ended leaves their rows
   in the shared array.
4. Named numerical flags raised in a child (numerical_flags.flag) reach the caller's collecting block, one entry per
   child that raised it, as a worker thread's do.
5. A parent that fails while its children run (here a fork that fails at the second child) kills and reaps the
   children it started before the error goes on: the first child, which would sleep 60 s, is reaped within seconds.

Skipped where the platform does not fork. Run: python tests/test_processes.py (2 s), or under pytest.
"""
import os
import sys
import time
import warnings

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np

from src.Base.numerical_flags import collecting, flag
from src.Base.utils.parallel import processes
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


def alive(pid):
    """Whether the process exists, a child that ended and was not reaped included."""
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def check_failure():
    ok = True
    for failing in range(3):
        pids = shared_zeros((3,), dtype=np.int64)

        def work(i0, i1):
            pids[i0 // 2] = os.getpid()
            if i0 // 2 == failing:
                while not pids.all():                  # until the other two are at work
                    time.sleep(0.01)
                raise ValueError(f'range {failing} refuses')
            time.sleep(60)
        t0 = time.time()
        try:
            fork_ranges(work, 6, 3, name=lambda i: f'item {i}')
            raised = ''
        except RuntimeError as err:
            raised = str(err)
        seconds, left = time.time() - t0, [int(pid) for pid in pids if alive(int(pid))]
        ok &= check('1 of 3 forked workers failed' in raised and f'range {failing} refuses' in raised
                    and f'item {2 * failing} to item {2 * failing + 1}' in raised and '2 still at work' in raised
                    and seconds < 20 and not left,
                    f'a child that raises in range {failing} beside two that sleep: fork_ranges raises at once with its '
                    f"traceback and its tasks' names, and leaves no child", f'{seconds:.1f} s, left {left}')

    out = shared_zeros((4,), dtype=float)

    def last(i0, i1):
        if i0 == 0:
            time.sleep(0.5)                            # the other child has ended by then
            raise ValueError('task zero refuses')
        out[i0:i1] = 1
    try:
        fork_ranges(last, 4, 2)
        raised = ''
    except RuntimeError as err:
        raised = str(err)
    ok &= check('1 of 2 forked workers failed. The first' in raised and list(out) == [0, 0, 1, 1],
                'a child that fails last: the rows of the one before it are written, and none is stopped',
                f'{list(out)}')

    def killed(i0, i1):
        if i0 == 0:
            os.kill(os.getpid(), 9)
    try:
        fork_ranges(killed, 4, 2)
        raised = ''
    except RuntimeError as err:
        raised = str(err)
    return ok & check('task 0 to task 1: killed by signal 9' in raised, 'a child killed by a signal is reported so',
                      raised.splitlines()[-1] if raised else 'nothing raised')


def check_flags():
    def raising(i0, i1):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            flag('test_child_flag', f'raised in the child of tasks {i0} to {i1 - 1}', UserWarning)
    entries = []
    with collecting(entries):
        fork_ranges(raising, 4, 2)
    names = sorted((e['flag'], e['message']) for e in entries)
    want = [('test_child_flag', 'raised in the child of tasks 0 to 1'),
            ('test_child_flag', 'raised in the child of tasks 2 to 3')]
    return check(names == want, "the children's named flags reach the caller's collecting block", f'{names}')


def check_cleanup():
    """A fork that fails at the second child: the first child (asleep for 60 s) is killed and reaped."""
    real_fork, started = os.fork, []

    def failing_fork():
        if started:
            raise OSError(11, 'no second child (the test)')
        pid = real_fork()
        if pid:
            started.append(pid)
        return pid
    t0 = time.time()
    try:
        os.fork = failing_fork
        fork_ranges(lambda i0, i1: time.sleep(60), 2, 2)
        raised = ''
    except OSError as err:
        raised = str(err)
    finally:
        os.fork = real_fork
    seconds = time.time() - t0
    try:
        os.waitpid(started[0], os.WNOHANG)
        reaped = False
    except ChildProcessError:
        reaped = True
    return check('no second child' in raised and reaped and seconds < 30,
                 'a fork that fails partway: the error goes on, and the child already started is killed and reaped',
                 f'{seconds:.1f} s, reaped {reaped}')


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
    print('\n-- 4. flags from the children')
    ok &= check_flags()
    print('\n-- 5. a parent that fails while its children run')
    ok &= check_cleanup()
    print('\nALL PASSED' if ok else '\nFAILURES DETECTED')
    return ok


def test_processes():
    if not processes.fork_available():
        import pytest
        pytest.skip('the platform does not fork')
    assert run()


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
