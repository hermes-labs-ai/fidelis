"""Reconstruct and verify the measured public-source snapshot in scratch."""

import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tarfile
import tempfile


def sha256(content):
    return hashlib.sha256(content).hexdigest()


def manifest(root):
    files = {
        path.relative_to(root).as_posix(): sha256(path.read_bytes())
        for path in (root / "src").rglob("*.py")
    }
    return sha256(json.dumps(files, sort_keys=True).encode())


def project_public_source(checkout, commit, destination):
    archive = subprocess.check_output(
        ["git", "-C", str(checkout), "archive", "--format=tar", commit, "src"],
    )
    with tarfile.open(fileobj=io.BytesIO(archive)) as source:
        for member in source:
            path = PurePosixPath(member.name)
            if path.suffix != ".py":
                continue
            if not member.isfile() or path.parts[0] != "src" or ".." in path.parts:
                raise ValueError("Invalid Python source path in public commit")
            output = destination.joinpath(*path.parts)
            output.parent.mkdir(parents=True, exist_ok=True)
            with source.extractfile(member) as content:
                output.write_bytes(content.read())


def reconstruct(checkout, scratch_parent):
    kit = Path(__file__).resolve().parent
    identity = json.loads((kit / "reconstruction.json").read_text())
    receipt = json.loads((kit / "receipt.json").read_text())
    measured = receipt["source_manifest_sha256"]
    patch = kit / "measured-source.patch"
    if sha256(patch.read_bytes()) != identity["patch_sha256"]:
        raise ValueError("Reconstruction patch digest does not match")

    destination = Path(tempfile.mkdtemp(prefix="fidelis-measured.", dir=scratch_parent))
    try:
        project_public_source(checkout, identity["public_source_commit"], destination)
        if manifest(destination) != identity["public_source_manifest_sha256"]:
            raise ValueError("Public source manifest does not match")
        subprocess.run(
            ["git", "apply", "--unidiff-zero", "--check", str(patch)], cwd=destination, check=True
        )
        subprocess.run(["git", "apply", "--unidiff-zero", str(patch)], cwd=destination, check=True)
        if manifest(destination) != measured:
            raise ValueError("Reconstructed source manifest does not match the receipt")
    except BaseException:
        shutil.rmtree(destination)
        raise

    return destination


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: reconstruct.py Fidelis-checkout scratch-parent")
    checkout, scratch_parent = (Path(argument).resolve(strict=True) for argument in sys.argv[1:])
    print(reconstruct(checkout, scratch_parent))
