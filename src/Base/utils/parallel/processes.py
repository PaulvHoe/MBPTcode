"""Processes over contiguous ranges of independent tasks, by fork, for work whose threads do not scale.

Python threads share one process: numpy releases the GIL inside a matrix product, but the many small products,
reshapes and copies between them hold it, and a stage made of those stops gaining at a few threads (the Hedin
cycles' tangent engine: 181, 112, 89, 114 s on 1, 2, 4, 8 threads, ADA job 1261145). Forked processes run such a
stage side by side, each on its own range of tasks, and share what the parent built before the fork: its arrays
stay one copy, copy-on-write, as long as the children only read them.

`fork_ranges(fn, count, workers)` calls fn(i0, i1) for contiguous ranges of range(count), one forked child per
range, each child over its range in order. fn returns nothing: it writes its results into arrays the parent made
with `shared_zeros` before the call, which the children write and the parent reads. Each task is the arithmetic a
serial call makes, so with BLAS at one thread in both (the caller holds it, `threads.blas_single_threaded`) the
results are the same bits at every count. A child that raises makes `fork_ranges` raise, with the child's
traceback, after every child has ended. Where fork does not exist (`fork_available`), callers use threads.

The children leave by os._exit, so they run no atexit handler and flush no buffer the parent still holds, and the
parent flushes stdout and stderr before it forks, so nothing it printed is written twice. A child inherits the
thread that forked it and no other: a library pool started by the parent (OpenMP, BLAS above one thread) is not
there in the child, so the callers fork with those pools at one thread.
"""
import mmap
import os
import sys
import traceback

import numpy as np


def fork_available():
    """Whether this platform forks (POSIX)."""
    return hasattr(os, 'fork')


def shared_zeros(shape, dtype=complex):
    """A zero array in anonymous shared memory (MAP_SHARED), which processes forked after it is made write and the
    parent reads."""
    dtype = np.dtype(dtype)
    count = int(np.prod(shape))
    buf = mmap.mmap(-1, max(1, count * dtype.itemsize))
    return np.frombuffer(buf, dtype=dtype, count=count).reshape(shape)


def contiguous_ranges(count, workers):
    """range(count) cut into at most `workers` contiguous (i0, i1) ranges of sizes that differ by one at most."""
    workers = max(1, min(int(workers), count))
    bounds = np.linspace(0, count, workers + 1).round().astype(int)
    return [(int(a), int(b)) for a, b in zip(bounds[:-1], bounds[1:]) if b > a]


def fork_ranges(fn, count, workers):
    """fn(i0, i1) for contiguous ranges of range(count), one forked child per range (at most `workers`), and wait for
    all of them. Raises RuntimeError with the first failed child's traceback once every child has ended."""
    ranges = contiguous_ranges(count, workers)
    children = []
    for i0, i1 in ranges:
        sys.stdout.flush()
        sys.stderr.flush()
        read_end, write_end = os.pipe()
        pid = os.fork()
        if pid == 0:                                   # the child: its range, then leave without cleanup
            os.close(read_end)
            code = 0
            try:
                fn(i0, i1)
            except BaseException:                      # every failure goes back to the parent
                code = 1
                try:
                    os.write(write_end, traceback.format_exc().encode())
                except OSError:
                    pass
            finally:
                os.close(write_end)
                os._exit(code)
        os.close(write_end)
        children.append((pid, read_end, (i0, i1)))
    failures = []
    for pid, read_end, span in children:
        message = b''
        while True:
            chunk = os.read(read_end, 65536)
            if not chunk:
                break
            message += chunk
        os.close(read_end)
        _, status = os.waitpid(pid, 0)
        if status != 0:
            failures.append(f'tasks {span[0]} to {span[1] - 1}: '
                            + (message.decode(errors='replace') or f'exit status {status}'))
    if failures:
        raise RuntimeError(f'{len(failures)} of {len(children)} forked workers failed. The first:\n{failures[0]}')
