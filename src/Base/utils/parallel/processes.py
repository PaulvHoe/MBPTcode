"""Processes over contiguous ranges of independent tasks, by fork, for work whose threads do not scale.

Python threads share one process: numpy releases the GIL inside a matrix product, but the many small products,
reshapes and copies between them hold it, and a stage made of those stops gaining at a few threads (the Hedin
cycles' tangent engine: 181, 112, 89, 114 s on 1, 2, 4, 8 threads, ADA job 1261145). Forked processes run such a
stage side by side, each on its own range of tasks, and share what the parent built before the fork: its arrays
stay one copy, copy-on-write, as long as the children only read them.

`fork_ranges(fn, count, workers)` calls fn(i0, i1) for contiguous ranges of range(count), one forked child per
range, each child over its range in order. fn returns nothing: it writes its results into arrays the parent made
with `shared_zeros` before the call, which the children write and the parent reads. Each task is the arithmetic a
serial call makes, so the results are the same bits at every count where BLAS runs at one thread in the children
and in the serial call alike: the caller holds it for the children (`threads.blas_single_threaded`), and a serial
run of the same tasks is bitwise the forked one only at one BLAS thread too. A named numerical flag raised in a child
(`numerical_flags.flag`, which warns in the child) is handed back and recorded in the caller's `collecting` block
(`numerical_flags.record`), as the worker threads of `threads.row_map` raise into it. A child that raises makes
`fork_ranges` raise RuntimeError, with the child's traceback and the tasks of its range, after every child has
ended, so the caller sees a RuntimeError where a serial loop would raise the task's own exception. If the parent
itself fails while its children run (a pipe or fork that fails partway, an interrupt or an error while it waits),
it kills and reaps the children it started before the error goes on, and on Linux the kernel kills a child whose
parent dies (PR_SET_PDEATHSIG), so no worker outlives its call. Where fork does not exist (`fork_available`),
callers use threads.

The children leave by os._exit, so they run no atexit handler and flush no buffer the parent still holds, and the
parent flushes stdout and stderr before it forks, so nothing it printed is written twice. A child inherits the
thread that forked it and no other: a library pool started by the parent (OpenMP, BLAS above one thread) is not
there in the child, so the callers fork with those pools at one thread.
"""
import ctypes
import json
import mmap
import os
import signal
import sys
import traceback

import numpy as np

from src.Base.numerical_flags import collecting, record

#: the prctl option of <linux/prctl.h> that sets the signal a process receives when its parent dies
PR_SET_PDEATHSIG = 1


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


def _die_with_parent(parent):
    """On Linux, have the kernel kill this child when its parent dies (prctl PR_SET_PDEATHSIG with SIGKILL), and leave
    at once if the parent is already gone. Elsewhere nothing: there a parent killed alone leaves its children to
    finish their ranges."""
    if not sys.platform.startswith('linux'):
        return
    try:
        ctypes.CDLL(None, use_errno=True).prctl(PR_SET_PDEATHSIG, int(signal.SIGKILL), 0, 0, 0)
    except (OSError, AttributeError):
        return
    if os.getppid() != parent:
        os._exit(1)


def _child(fn, i0, i1, read_end, write_end, parent):
    """A child's side of fork_ranges: its range inside a `collecting` block, then its report (the flags it raised and,
    if it failed, its traceback) as JSON down the pipe, then os._exit. Never returns."""
    os.close(read_end)
    code, flags, failure = 0, [], None
    try:
        _die_with_parent(parent)
        with collecting(flags):
            fn(i0, i1)
    except BaseException:                          # every failure goes back to the parent
        code, failure = 1, traceback.format_exc()
    try:
        data = json.dumps({'flags': flags, 'traceback': failure}, default=str).encode()
        while data:
            data = data[os.write(write_end, data):]
    except OSError:
        pass
    finally:
        os.close(write_end)
        os._exit(code)


def _read_all(fd):
    """Everything written to the pipe's read end fd until its writer closes it."""
    data = b''
    while True:
        chunk = os.read(fd, 65536)
        if not chunk:
            return data
        data += chunk


def _status_text(status):
    """A wait status in words: the child's exit code, or the signal that killed it."""
    code = os.waitstatus_to_exitcode(status)
    return f'killed by signal {-code}' if code < 0 else f'exit code {code}'


def _stop(running):
    """Kill the children still running (none of them reaped yet, so their process ids are still theirs), reap them
    and close their pipes."""
    for pid, _, _ in running:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    for pid, read_end, _ in running:
        try:
            os.waitpid(pid, 0)
        except OSError:
            pass
        try:
            os.close(read_end)
        except OSError:
            pass


def fork_ranges(fn, count, workers, name=None):
    """fn(i0, i1) for contiguous ranges of range(count), one forked child per range (at most `workers`), and wait for
    all of them. The named flags the children raised are recorded in the caller's `collecting` block. Raises
    RuntimeError with the first failed child's traceback (or how it died), naming the tasks of its range by name(i)
    ('task i' when name is None), once every child has ended. If the parent fails while children run, it kills and
    reaps them before the error goes on."""
    name = name or (lambda i: f'task {i}')
    parent = os.getpid()
    running = []                                   # (pid, read end, range) of the children not yet reaped
    reports = []
    try:
        for i0, i1 in contiguous_ranges(count, workers):
            sys.stdout.flush()
            sys.stderr.flush()
            read_end, write_end = os.pipe()
            try:
                pid = os.fork()
            except BaseException:
                os.close(read_end)
                os.close(write_end)
                raise
            if pid == 0:                           # the child: its range, then leave without cleanup
                _child(fn, i0, i1, read_end, write_end, parent)
            os.close(write_end)
            running.append((pid, read_end, (i0, i1)))
        while running:
            pid, read_end, span = running[0]
            data = _read_all(read_end)
            _, status = os.waitpid(pid, 0)
            running.pop(0)
            os.close(read_end)
            reports.append((span, status, data))
    except BaseException:
        _stop(running)
        raise
    failures = []
    for (i0, i1), status, data in reports:
        try:
            report = json.loads(data.decode(errors='replace')) if data else {}
        except ValueError:
            report = {}
        record(report.get('flags') or [])
        if status != 0:
            tasks = name(i0) if i1 - i0 == 1 else f'{name(i0)} to {name(i1 - 1)}'
            failures.append(f'{tasks}: ' + (report.get('traceback') or _status_text(status)))
    if failures:
        raise RuntimeError(f'{len(failures)} of {len(reports)} forked workers failed. The first:\n{failures[0]}')
