"""Fingerprint staged inputs, reusing the hash of unchanged local assets."""

from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import stat


def _stamp(details) -> tuple:
    if not stat.S_ISREG(details.st_mode):
        raise ValueError("A staged asset is not a regular file")
    return (
        details.st_dev, details.st_ino, details.st_size, details.st_mtime_ns, details.st_ctime_ns
    )


@lru_cache(maxsize=64)
def _hash(path: Path, stamp: tuple) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    if _stamp(path.stat()) != stamp:
        raise RuntimeError(f"Staged asset changed during verification: {path.name}")
    return digest.hexdigest()


def fingerprints(directory: Path, names: tuple[str, ...]) -> dict[str, str]:
    root = directory.resolve(strict=True)
    hashes = {}
    for name in names:
        path = (root / name).resolve(strict=True)
        if not path.is_relative_to(root):
            raise ValueError(f"Staged asset points outside its cache: {name}")
        hashes[name] = _hash(path, _stamp(path.stat()))
    return hashes
