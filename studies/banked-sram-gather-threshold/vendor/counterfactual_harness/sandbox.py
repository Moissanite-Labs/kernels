"""Opaque staging, isolated execution, scratch purge and safe result reading.

The locked file modes stop accidents. They do not stop a hostile process running
under the same user, which can change modes back, so :func:`verify_locked_inputs`
compares digests after every workspace run.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from functools import lru_cache
import hashlib
import os
from pathlib import Path, PurePosixPath
import re
import secrets
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
from types import TracebackType
from typing import IO, Any, Union

from .core import HarnessError, parse_strict_json, require

PathLike = Union[str, "os.PathLike[str]"]

DEFAULT_MAX_JSON_BYTES = 16 * 1024 * 1024
DEFAULT_MAX_OUTPUT_BYTES = 64 * 1024
DEFAULT_PURGE_GLOBS = ("*.tmp", "tmp*", "scratch*", "__pycache__", "*.pyc", ".cache")

_READ_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
_DIR_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY | os.O_CLOEXEC
_SAFE_SUFFIX = re.compile(r"\.[A-Za-z0-9]{1,8}")

# Everything not listed here is dropped. That covers proxies, tokens, cloud
# credentials and agent sockets without needing to know their names.
_ENV_ALLOWLIST = ("PATH", "LANG", "LC_ALL", "LC_CTYPE", "TZ")

# The first form keeps the caller's uid, so the command holds no capabilities, and
# adds a PID namespace, so background processes die with it. The second is the
# plain `unshare -rn` fallback for older util-linux releases.
_UNSHARE_FORMS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("unshare-user-net-pid", ("--user", "--map-current-user", "--net", "--pid", "--fork", "--kill-child")),
    ("unshare-rn", ("-r", "-n")),
)


# --------------------------------------------------------------------------- reading


def _open_beneath(root: PathLike, path: PathLike) -> int:
    """Open ``path`` under ``root`` refusing a symlink in any component below root."""
    relative = PurePosixPath(os.fspath(path))
    if relative.is_absolute():
        try:
            relative = relative.relative_to(PurePosixPath(os.fspath(root)))
        except ValueError:
            raise HarnessError("PATH_ESCAPE", "path is outside the allowed root") from None
    parts = relative.parts
    require(bool(parts) and ".." not in parts, "PATH_ESCAPE", "path is outside the allowed root")
    directory = os.open(os.fspath(root), os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        for part in parts[:-1]:
            child = os.open(part, _DIR_FLAGS, dir_fd=directory)
            os.close(directory)
            directory = child
        return os.open(parts[-1], _READ_FLAGS, dir_fd=directory)
    finally:
        os.close(directory)


def _open_regular(path: PathLike, root: PathLike | None = None) -> int:
    try:
        fd = os.open(os.fspath(path), _READ_FLAGS) if root is None else _open_beneath(root, path)
    except OSError as exc:
        # ELOOP is a symlink at the end of the path, ENOTDIR one in the middle.
        raise HarnessError("UNSAFE_PATH", f"cannot open safely: {os.strerror(exc.errno or 0)}") from None
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise HarnessError("NOT_REGULAR_FILE", "refusing a FIFO, device, socket or directory")
    return fd


def read_regular_bytes(path: PathLike, max_bytes: int, *, root: PathLike | None = None) -> bytes:
    """Read a regular file of at most ``max_bytes`` without following a final symlink."""
    with os.fdopen(_open_regular(path, root), "rb") as handle:
        require(os.fstat(handle.fileno()).st_size <= max_bytes, "FILE_TOO_LARGE", f"limit is {max_bytes} bytes")
        data = handle.read(max_bytes + 1)
    # The file may have grown since fstat.
    require(len(data) <= max_bytes, "FILE_TOO_LARGE", f"limit is {max_bytes} bytes")
    return data


def safe_read_json(
    path: PathLike,
    max_bytes: int = DEFAULT_MAX_JSON_BYTES,
    *,
    root: PathLike | None = None,
    exact: bool = False,
) -> Any:
    """Read untrusted JSON. Symlinks, FIFOs, devices and oversized files are refused.

    Without ``root`` only the last path component is protected from symlinks. Pass the
    command's working directory as ``root`` to refuse them in parent directories too.
    """
    return parse_strict_json(read_regular_bytes(path, max_bytes, root=root), exact=exact)


# --------------------------------------------------------------------------- staging


@dataclass(frozen=True)
class StagedItem:
    logical_id: str
    sha256: str
    size: int


@dataclass(frozen=True)
class StagedWorkspace:
    """``inputs`` is locked and holds opaque names. ``work`` is writable by the command.

    ``manifest`` maps opaque names to logical ids. It lives only in this process and is
    never written to disk by the harness.
    """

    root: Path
    inputs: Path
    work: Path
    manifest: Mapping[str, StagedItem] = field(repr=False)

    def logical_id(self, opaque_name: str) -> str:
        """Accepts the staged file name or its stem."""
        for name, item in self.manifest.items():
            if opaque_name in (name, name.split(".", 1)[0]):
                return item.logical_id
        raise HarnessError("UNKNOWN_ITEM", f"no staged item named {opaque_name[:60]!r}")

    def cleanup(self) -> None:
        _remove(self.root, frozenset())

    def __enter__(self) -> StagedWorkspace:
        return self

    def __exit__(
        self, kind: type[BaseException] | None, value: BaseException | None, trace: TracebackType | None
    ) -> None:
        self.cleanup()


def _copy_locked(source: PathLike, target: Path) -> tuple[str, int]:
    digest, size = hashlib.sha256(), 0
    with os.fdopen(_open_regular(source), "rb") as reader:
        out = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
        with os.fdopen(out, "wb") as writer:
            while chunk := reader.read(1 << 20):
                writer.write(chunk)
                digest.update(chunk)
                size += len(chunk)
            writer.flush()
            os.fchmod(writer.fileno(), 0o444)
            # Equal timestamps, so staging order does not reveal identity.
            os.utime(writer.fileno(), (0, 0))
    return digest.hexdigest(), size


def stage_opaque_workspace(
    src_files: Mapping[str, PathLike] | Iterable[PathLike], root: PathLike | None = None
) -> StagedWorkspace:
    """Copy inputs into a private 0700 directory under random ``item_<16 hex>`` names.

    A mapping gives ``{logical id: path}``. For a plain iterable the path is the id.
    Short alphanumeric suffixes are kept so that loaders still work.
    """
    if isinstance(src_files, Mapping):
        pairs = [(str(key), path) for key, path in src_files.items()]
    else:
        require(not isinstance(src_files, (str, bytes)), "INVALID_SOURCES", "pass a list of paths, not one string")
        pairs = [(os.fspath(path), path) for path in src_files]
    require(bool(pairs), "INVALID_SOURCES", "no source files given")
    require(len({key for key, _ in pairs}) == len(pairs), "INVALID_SOURCES", "duplicate logical id")
    secrets.SystemRandom().shuffle(pairs)

    base = Path(tempfile.mkdtemp(prefix="cfh_", dir=None if root is None else os.fspath(root)))
    try:
        os.chmod(base, 0o700)
        inputs, work = base / "inputs", base / "work"
        inputs.mkdir(mode=0o700)
        work.mkdir(mode=0o700)
        manifest: dict[str, StagedItem] = {}
        for logical_id, source in pairs:
            require(not os.path.islink(source), "SYMLINK_REJECTED", f"source {logical_id[:80]!r} is a symlink")
            suffix = Path(os.fspath(source)).suffix
            name = f"item_{secrets.token_hex(8)}" + (suffix if _SAFE_SUFFIX.fullmatch(suffix) else "")
            sha256, size = _copy_locked(source, inputs / name)
            manifest[name] = StagedItem(logical_id, sha256, size)
        os.chmod(inputs, 0o555)
    except BaseException:
        _remove(base, frozenset())
        raise
    return StagedWorkspace(base, inputs, work, manifest)


def verify_locked_inputs(workspace: StagedWorkspace) -> None:
    """Raise ``INPUT_TAMPERED`` unless every staged input is byte-identical and still locked."""
    info = os.lstat(workspace.inputs)
    intact = stat.S_ISDIR(info.st_mode) and stat.S_IMODE(info.st_mode) == 0o555
    require(intact, "INPUT_TAMPERED", "the inputs directory changed type or mode")
    require(
        set(os.listdir(workspace.inputs)) == set(workspace.manifest), "INPUT_TAMPERED", "inputs were added or removed"
    )
    for name, item in workspace.manifest.items():
        try:
            fd = _open_regular(workspace.inputs / name)
        except HarnessError as exc:
            raise HarnessError("INPUT_TAMPERED", f"{name}: {exc}") from None
        digest = hashlib.sha256()
        with os.fdopen(fd, "rb") as handle:
            mode = stat.S_IMODE(os.fstat(handle.fileno()).st_mode)
            while chunk := handle.read(1 << 20):
                digest.update(chunk)
        require(mode == 0o444 and digest.hexdigest() == item.sha256, "INPUT_TAMPERED", f"{name} changed")


# --------------------------------------------------------------------------- purging


def _canonical(path: PathLike) -> str:
    """Resolve the parent but not the last component, so a symlink names itself."""
    absolute = os.path.abspath(os.fspath(path))
    return os.path.join(os.path.realpath(os.path.dirname(absolute)), os.path.basename(absolute))


def _children(path: str) -> list[str]:
    os.chmod(path, 0o700)  # The command may have removed its own read permission.
    return sorted(os.path.join(path, name) for name in os.listdir(path))


def _is_real_dir(path: str) -> bool:
    return stat.S_ISDIR(os.lstat(path).st_mode)


def _remove(path: PathLike, protected: frozenset[str]) -> bool:
    """Delete without following symlinks. Returns False if something protected remains."""
    target = os.fspath(path)
    if target in protected:
        return False
    if not _is_real_dir(target):
        os.unlink(target)
        return True
    # A list, not a generator: every child must be visited.
    if not all([_remove(child, protected) for child in _children(target)]):
        return False
    os.rmdir(target)
    return True


def purge_agent_scratch(
    root: PathLike, globs: Sequence[str] = DEFAULT_PURGE_GLOBS, *, protected: Iterable[PathLike] = ()
) -> tuple[str, ...]:
    """Delete entries under ``root`` whose name or relative path matches a glob.

    Protection is by explicit path. A read-only mode does not protect a file, because the
    command could set that mode on its own leftovers. Returns the relative paths matched.
    """
    require(not isinstance(globs, str), "INVALID_GLOBS", "globs must be a sequence of strings")
    base = os.path.realpath(os.fspath(root))
    keep = frozenset(_canonical(path) for path in protected)
    removed: list[str] = []
    pending = [base]
    while pending:
        for child in _children(pending.pop()):
            if child in keep:
                continue
            relative = os.path.relpath(child, base)
            if any(fnmatchcase(os.path.basename(child), glob) or fnmatchcase(relative, glob) for glob in globs):
                if _remove(child, keep):
                    removed.append(relative)
            elif _is_real_dir(child):
                pending.append(child)
    return tuple(sorted(removed))


# --------------------------------------------------------------------------- running


@dataclass(frozen=True)
class CommandReceipt:
    returncode: int
    timed_out: bool
    wall_s: float
    network_isolated: bool
    isolation_method: str
    stdout: str
    stderr: str
    output_truncated: bool
    purged: tuple[str, ...]


def scrubbed_environment(cwd: PathLike) -> dict[str, str]:
    """A small allowlisted environment with HOME and TMPDIR pointed at ``cwd``."""
    env = {name: os.environ[name] for name in _ENV_ALLOWLIST if name in os.environ}
    env.setdefault("PATH", os.defpath)
    env.update(HOME=os.fspath(cwd), TMPDIR=os.fspath(cwd), PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0")
    return env


@lru_cache(maxsize=1)
def probe_network_isolation() -> tuple[str, tuple[str, ...]] | None:
    """Return ``(method, command prefix)`` for a form that demonstrably works, else None.

    An exit code of zero is not enough: the probe compares the network namespace seen
    inside with the one outside.
    """
    binary = shutil.which("unshare", path="/usr/bin:/bin:/usr/local/bin")
    if binary is None:
        return None
    try:
        outside = os.readlink("/proc/self/ns/net")
    except OSError:
        return None
    script = "import os; print(os.readlink('/proc/self/ns/net'))"
    for method, flags in _UNSHARE_FORMS:
        prefix = (binary, *flags, "--")
        try:
            result = subprocess.run(
                [*prefix, sys.executable, "-I", "-S", "-c", script],
                stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=20, check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            continue
        inside = result.stdout.strip()
        if result.returncode == 0 and inside.startswith("net:[") and inside != outside:
            return method, prefix
    return None


def _resolve_program(program: str, cwd: str, search_path: str) -> str:
    found = os.path.join(cwd, program) if os.sep in program else shutil.which(program, path=search_path)
    if found is None or not os.path.isfile(found) or not os.access(found, os.X_OK):
        raise HarnessError("COMMAND_NOT_FOUND", f"no executable {program[:120]!r}")
    return found


def _bounded_text(handle: IO[bytes], limit: int) -> tuple[str, bool]:
    handle.seek(0)
    data = handle.read(limit + 1)
    return data[:limit].decode("utf-8", "replace"), len(data) > limit


def run_isolated_command(
    cmd: Sequence[str],
    cwd: PathLike,
    timeout_s: float,
    no_network: bool = True,
    purge_globs: Sequence[str] = DEFAULT_PURGE_GLOBS,
    *,
    protected: Iterable[PathLike] = (),
    require_isolation: bool = False,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
) -> CommandReceipt:
    """Run ``cmd`` with a scrubbed environment, then kill its group and purge scratch.

    If the kernel refuses a network namespace the command still runs and the receipt says
    ``network_isolated=False``. Set ``require_isolation=True`` to refuse to run instead.
    """
    require(not isinstance(cmd, (str, bytes)) and len(cmd) > 0, "INVALID_COMMAND", "cmd must be a list of strings")
    require(timeout_s > 0, "INVALID_TIMEOUT", "timeout_s must be positive")
    workdir = os.path.realpath(os.fspath(cwd))
    require(os.path.isdir(workdir), "INVALID_CWD", "cwd is not a directory")
    protected = tuple(protected)
    env = scrubbed_environment(workdir)
    program = _resolve_program(cmd[0], workdir, env["PATH"])

    isolation = probe_network_isolation() if no_network else None
    if isolation is None and require_isolation:
        raise HarnessError("ISOLATION_UNAVAILABLE", "no network namespace is available for this command")
    method, prefix = isolation if isolation is not None else ("none", ())

    # Files, not pipes: a background process that keeps a pipe open cannot block us.
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        start = time.monotonic()
        process = subprocess.Popen(
            [*prefix, program, *cmd[1:]],
            cwd=workdir, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=err, start_new_session=True,
        )
        timed_out = False
        try:
            process.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
        finally:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass  # The whole group has already exited.
            process.wait()
            wall_s = time.monotonic() - start
            purged = purge_agent_scratch(workdir, purge_globs, protected=protected)
        stdout, cut_out = _bounded_text(out, max_output_bytes)
        stderr, cut_err = _bounded_text(err, max_output_bytes)
    return CommandReceipt(
        returncode=process.returncode, timed_out=timed_out, wall_s=wall_s,
        network_isolated=isolation is not None, isolation_method=method,
        stdout=stdout, stderr=stderr, output_truncated=cut_out or cut_err, purged=purged,
    )


def run_in_workspace(
    workspace: StagedWorkspace,
    cmd: Sequence[str],
    timeout_s: float,
    no_network: bool = True,
    purge_globs: Sequence[str] = DEFAULT_PURGE_GLOBS,
    *,
    require_isolation: bool = False,
) -> CommandReceipt:
    """Run in ``workspace.work`` and raise ``INPUT_TAMPERED`` if any staged input changed."""
    receipt = run_isolated_command(
        cmd, workspace.work, timeout_s, no_network, purge_globs, require_isolation=require_isolation
    )
    verify_locked_inputs(workspace)
    return receipt
