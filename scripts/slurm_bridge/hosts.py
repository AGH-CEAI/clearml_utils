# Copyright (c) 2026, AGH Center of Excellence in Artificial Intelligence
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""
The only layer that differs between the two credential variants: run a command and access files on the SLURM head.

``LocalHost`` is used when the bridge runs on the head itself, ``SSHHost`` when it runs on another machine.
"""

import json
import shlex
import subprocess
import tempfile
import uuid
from pathlib import Path


class HostError(RuntimeError):
    """A command failed on the head."""


class HostUnreachable(HostError):
    """Nothing can be done now: the next tick tries again."""


# Prints JSON describing every active run, so one round trip per tick is enough to see what changed.
SNAPSHOT = """
import glob, json, os, sys
def load(path):
    try:
        with open(path) as f: return json.load(f)
    except (OSError, ValueError): return None
def stat(root, pattern):
    out = {}
    for path in glob.glob(os.path.join(root, pattern)):
        try:
            # NFS revalidates cached attributes on open, not on stat
            with open(path, "rb") as f: s = os.fstat(f.fileno())
        except OSError: continue
        out[os.path.relpath(path, root)] = [s.st_size, s.st_mtime_ns]
    return out
runs = {}
for run in glob.glob(os.path.join(sys.argv[1], "active", "*")):
    attempts = {}
    for path in glob.glob(os.path.join(run, "attempt_*")):
        attempts[path.rsplit("_", 1)[1]] = {
            "metrics": stat(path, "clearml/offline/*/metrics.jsonl"),
            "console": stat(path, "console.jsonl"),
            "sessions": stat(path, "clearml/offline/*/task.json"),
            "checkpoints": stat(path, "checkpoints/*"),
            "exit": load(os.path.join(path, "exit.json")),
            "heartbeat": load(os.path.join(path, "heartbeat.json")),
        }
    runs[os.path.basename(run)] = {
        "state": load(os.path.join(run, "bridge.json")), "attempts": attempts}
print(json.dumps(runs))
"""


class Host:
    """Commands and file access; subclasses only define how a command line is executed."""

    def _wrap(self, argv: list[str]) -> list[str]:
        raise NotImplementedError

    def run(
        self,
        argv: list[str],
        stdin: bytes | None = None,
        timeout: float = 120,
        check: bool = True,
    ) -> subprocess.CompletedProcess:
        try:
            result = subprocess.run(
                self._wrap(argv),
                input=stdin if stdin is not None else b"",
                capture_output=True,
                timeout=timeout,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as ex:
            raise HostUnreachable(f"{argv[0]}: {ex}") from ex
        if self._unreachable(result):
            raise HostUnreachable(result.stderr.decode(errors="replace").strip())
        if check and result.returncode:
            stderr = result.stderr.decode(errors="replace").strip()
            raise HostError(f"{argv[0]}: exit code {result.returncode}: {stderr}")
        return result

    def _unreachable(self, result: subprocess.CompletedProcess) -> bool:
        return False

    def output(self, argv: list[str], **kwargs) -> str:
        return self.run(argv, **kwargs).stdout.decode(errors="replace")

    def snapshot(self, buffer: str) -> dict:
        return json.loads(self.output(["python3", "-c", SNAPSHOT, buffer]))

    def exists(self, path: str) -> bool:
        return self.run(["test", "-e", path], check=False).returncode == 0

    def mkdir(self, path: str) -> None:
        self.run(["mkdir", "-p", path])

    def read(self, path: str, offset: int = 0, limit: int | None = None) -> bytes:
        script = 'tail -c +"$2" -- "$1"' + (' | head -c "$3"' if limit else "")
        return self.run(
            ["sh", "-c", script, "sh", path, str(offset + 1), str(limit or "")]
        ).stdout

    def write(self, path: str, data: bytes) -> None:
        """Atomic replacement: readers see the old or the new content."""
        self.run(
            ["sh", "-c", 'cat > "$1.tmp" && mv -f "$1.tmp" "$1"', "sh", path],
            stdin=data,
        )

    def write_json(self, path: str, data: dict) -> None:
        self.write(path, json.dumps(data, indent=1).encode())

    def put(self, source: Path, path: str) -> None:
        """Copies a local file to the head; ``path`` appears only when it is complete."""
        script = 'cat > "$1.tmp" && mv -f "$1.tmp" "$1"'
        with open(source, "rb") as f:
            result = subprocess.run(
                self._wrap(["sh", "-c", script, "sh", path]),
                stdin=f,
                capture_output=True,
                check=False,
            )
        if result.returncode:
            raise HostError(f"cannot write {path}: {result.stderr.decode()}")

    def fetch(self, path: str, target: Path) -> None:
        with open(target, "wb") as f:
            result = subprocess.run(
                self._wrap(["cat", "--", path]),
                stdout=f,
                stderr=subprocess.PIPE,
                check=False,
            )
        if result.returncode:
            raise HostError(f"cannot fetch {path}: {result.stderr.decode()}")


class LocalHost(Host):
    def _wrap(self, argv: list[str]) -> list[str]:
        return argv


class SSHHost(Host):
    def __init__(self, name: str) -> None:
        self.name = name
        # One connection shared by all commands of a tick; it closes itself soon after.
        control = Path(tempfile.gettempdir()) / f"bridge-ssh-{uuid.uuid4().hex[:8]}"
        self._ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15"]
        self._ssh += ["-o", "ServerAliveInterval=15", "-o", "ControlMaster=auto"]
        self._ssh += ["-o", f"ControlPath={control}", "-o", "ControlPersist=30", name]

    def _wrap(self, argv: list[str]) -> list[str]:
        return [*self._ssh, "--", shlex.join(argv)]

    def _unreachable(self, result: subprocess.CompletedProcess) -> bool:
        return result.returncode == 255
