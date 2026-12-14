"""Coordinate writable servers and offline maintenance on one local store."""

from __future__ import annotations

import errno
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path


class StoreBusyError(RuntimeError):
    """Another Fidelis process holds an incompatible store lease."""


@contextmanager
def store_lease(
    store_path: str | Path,
    *,
    exclusive: bool,
    create: bool = False,
    retain_until_exit: Callable[[], bool] | None = None,
) -> Iterator[Path]:
    """Lock the store directory on POSIX using a non-inheritable descriptor."""
    import fcntl

    store = Path(store_path).expanduser().resolve()
    if create:
        store.mkdir(parents=True, exist_ok=True)
    fd = os.open(store, os.O_RDONLY | os.O_DIRECTORY)
    acquired = False
    try:
        operation = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
        try:
            fcntl.flock(fd, operation | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in {errno.EACCES, errno.EAGAIN}:
                raise StoreBusyError(f"Fidelis store is in use: {store}") from exc
            raise
        acquired = True
        yield store
    finally:
        # If a server still has work after bounded shutdown, the OS releases
        # this descriptor on process exit, after its writer threads stop.
        if not acquired or retain_until_exit is None or not retain_until_exit():
            os.close(fd)
