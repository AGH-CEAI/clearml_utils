# Copyright (c) 2026, AGH Center of Excellence in Artificial Intelligence
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""
Node side of the ClearML -> SLURM bridge: runs one attempt of one task inside a container.

The bridge copies this file next to the run and the batch script executes it, so it uses the standard library only.
It never talks to ClearML and never sees credentials. Everything it produces lands in the attempt directory:

    clearml/offline/<session>/metrics.jsonl   written by the ClearML SDK in offline mode
    console.jsonl                             training output, one {"ts": ms, "msg": text} record per line
    checkpoints/<name>                        complete checkpoints only (temporary file + rename)
    heartbeat.json, exit.json                 state of the runner

Usage: python3 runner.py RUN_DIR ATTEMPT

In relay mode the bridge also starts it through srun with --export, --append and --share (see the end of the file).
"""

import fcntl
import hashlib
import http.client
import http.server
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import zipfile
import zlib
from pathlib import Path

# Exit codes the bridge interprets (outside of the ranges used by shells, podman and Python).
EXIT_LOGIN = 85  # a local user logged in: resubmit elsewhere
EXIT_TIME_LIMIT = 86  # the job is about to hit its SLURM time limit
EXIT_TERMINATED = 87  # SIGTERM, i.e. scancel
EXIT_IMAGE = 88  # the container image could not be loaded

MAX_RECORD_CHARS = 16_000
PUSH_TIMEOUT_S = 3600  # relay: without a single new byte from the bridge
DOWNLOAD_ATTEMPTS = 5  # in a row without any progress
PLAN_WAIT_S = (
    180  # before a public layer is downloaded without asking the bridge who else has it
)
PEER_TIMEOUT_S = 180  # without any answer from the other nodes
SHARE_TTL_S = 600  # the port is closed when the bridge stops asking for it
SHARE_IDLE_S = 300  # the same for a job that only shares layers


def log(message: str) -> None:
    print(f"[runner {time.strftime('%H:%M:%S')}] {message}", flush=True)


def write_json(path: Path, data: dict) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    with open(tmp, "w") as f:
        json.dump(data, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class ConsoleWriter:
    """Appends output lines to console.jsonl, merging the lines of one second into one record.

    Timestamps strictly increase, so the bridge can tell records apart when it checks what the server already has.
    """

    def __init__(self, path: Path, flush_s: float = 1.0) -> None:
        self._file = open(path, "a", encoding="utf-8")  # noqa: SIM115
        self._flush_s = flush_s
        self._lock = threading.Lock()
        self._lines: list[str] = []
        self._size = 0
        self._last_ts = 0
        self._last_flush = time.monotonic()

    def add(self, line: str) -> None:
        with self._lock:
            # A progress bar rewrites its line with \r: keep the last state only.
            line = line.rstrip("\r\n").rsplit("\r", 1)[-1]
            for i in range(0, max(len(line), 1), MAX_RECORD_CHARS):
                part = line[i : i + MAX_RECORD_CHARS]
                if self._size + len(part) > MAX_RECORD_CHARS:
                    self._write()
                self._lines.append(part)
                self._size += len(part) + 1
            if time.monotonic() - self._last_flush >= self._flush_s:
                self._write()

    def flush(self) -> None:
        with self._lock:
            self._write()

    def close(self) -> None:
        self.flush()
        self._file.close()

    def _write(self) -> None:
        self._last_flush = time.monotonic()
        if not self._lines:
            return
        self._last_ts = max(int(time.time() * 1000), self._last_ts + 1)
        self._file.write(
            json.dumps({"ts": self._last_ts, "msg": "\n".join(self._lines)}) + "\n"
        )
        self._file.flush()
        os.fsync(self._file.fileno())  # NFS clients see the data only after a flush
        self._lines, self._size = [], 0


class CheckpointPublisher:
    """Copies finished checkpoints from the node-local output directory to the shared buffer."""

    def __init__(self, source: Path, target: Path, globs: list[str]) -> None:
        self._source, self._target, self._globs = source, target, globs
        self._seen: dict[Path, tuple[int, int]] = {}
        self._published: dict[Path, tuple[int, int]] = {}
        target.mkdir(parents=True, exist_ok=True)

    def scan(self, final: bool = False) -> None:
        files = {p for g in self._globs for p in self._source.glob(g) if p.is_file()}
        for path in sorted(files, key=lambda p: p.stat().st_mtime_ns):
            stat = path.stat()
            signature = (stat.st_size, stat.st_mtime_ns)
            if self._published.get(path) == signature:
                continue
            # Publish only files that did not change since the previous scan (or when nobody writes any more).
            settled = final or self._seen.get(path) == signature
            self._seen[path] = signature
            if settled and self._is_complete(path):
                self._publish(path)
                self._published[path] = signature

    def _publish(self, path: Path) -> None:
        tmp = self._target / f".{path.name}.tmp"
        shutil.copyfile(path, tmp)
        shutil.copystat(path, tmp)
        with open(tmp, "rb") as f:
            os.fsync(f.fileno())
        os.replace(tmp, self._target / path.name)
        log(f"published checkpoint {path.name}")

    @staticmethod
    def _is_complete(path: Path) -> bool:
        # torch.save writes a zip whose directory comes last, so a truncated file is not a valid zip.
        return path.suffix not in (".pt", ".pth") or zipfile.is_zipfile(path)


def open_public_blob(repository: str, digest: str, offset: int):
    """A layer of a public image, starting at ``offset``."""
    registry, repo = repository.split("/", 1)
    token_url = f"https://{registry}/token?scope=repository:{repo}:pull"
    with urllib.request.urlopen(token_url, timeout=60) as response:
        token = json.load(response)["token"]
    request = urllib.request.Request(
        f"https://{registry}/v2/{repo}/blobs/sha256:{digest}",
        headers={"Range": f"bytes={offset}-"} if offset else {},
    )
    # Unredirected: the registry forwards to a storage host that rejects foreign tokens.
    request.add_unredirected_header("Authorization", f"Bearer {token}")
    response = urllib.request.urlopen(request, timeout=60)
    if offset and response.status != 206:
        response.close()
        raise OSError(f"{registry} cannot resume a download")
    return response


class Stopped(Exception):
    """The run was asked to stop while it was still preparing."""


def wait_for_file(need: dict, needs_file: Path, stopped) -> None:
    """Relay mode: asks the bridge for a file and waits until all of it has arrived."""
    part, target = Path(need["part"]), Path(need["target"])
    write_json(needs_file, {"needs": [need]})
    log(f"waiting for {target.name} ({need['size'] / 1e6:.0f} MB) from the bridge")
    size, changed = -1, time.monotonic()
    while size < need["size"]:
        if stopped():
            raise Stopped(f"waiting for {target.name}")
        now = part.stat().st_size if part.exists() else 0
        if now != size:
            size, changed = now, time.monotonic()
        elif time.monotonic() - changed > PUSH_TIMEOUT_S:
            raise OSError(f"{target.name} did not arrive")
        time.sleep(1)
    needs_file.unlink()
    if need["sha256"]:
        checksum = hashlib.sha256()
        with open(part, "rb") as f:
            while chunk := f.read(1 << 20):
                checksum.update(chunk)
        if checksum.hexdigest() != need["sha256"]:
            part.unlink()
            raise ValueError(f"{target.name}: wrong checksum")
    os.replace(part, target)


def append_file(part: Path, have: int) -> None:
    """Relay mode, called by the bridge through srun: continues ``part`` with stdin."""
    with open(part, "ab") as f:
        end = time.monotonic() + 30
        while True:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() > end:
                    sys.exit(f"{part.name} is being downloaded")
                time.sleep(0.2)
        if os.fstat(f.fileno()).st_size != have:
            sys.exit(f"{part.name} has changed")
        while chunk := sys.stdin.buffer.read1(1 << 20):
            f.write(chunk)
            f.flush()


def lan_address(interface: str) -> str:
    out = subprocess.run(
        ["ip", "-4", "-o", "addr", "show", "dev", interface],
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    found = re.search(r"inet ([0-9.]+)", out)
    return found[1] if found else ""


def describe_node(run_dir: Path) -> dict:
    """What the bridge has to know to let the nodes copy image layers from each other."""
    try:
        interface = json.loads((run_dir / "spec.json").read_text())["lan_interface"]
        address = lan_address(interface) if interface else ""
    except (OSError, KeyError):
        address = ""
    if not address:
        return {}
    try:
        speed = int(Path(f"/sys/class/net/{interface}/speed").read_text())
    except (OSError, ValueError):
        speed = 0
    blobs = layer_cache().glob("*")
    return {
        "ip": address,
        "speed": speed,
        "failed": (run_dir / "lan_failed").exists(),
        "blobs": [p.name for p in blobs if re.fullmatch("[0-9a-f]{64}", p.name)],
    }


def layer_cache() -> Path:
    return Path(os.environ.get("SLURM_CACHE") or "/tmp") / "bridge/blobs/sha256"


class LayerServer:
    """Gives image layers to other nodes: GET /<token>/<digest>/<offset>.

    A layer that is still arriving can be read too, so many nodes receive it at the same time. There is no encryption;
    the random token only keeps out those who were not told the address. The receiver verifies the SHA-256.
    """

    def __init__(self, address: str, port: int, token: str, blobs: Path) -> None:
        self.last_used = time.monotonic()
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            timeout = 60

            def do_GET(self) -> None:
                match = re.fullmatch(r"/(\w+)/([0-9a-f]{64})/(\d+)", self.path)
                if not match or match[1] != token:
                    self.send_error(404)
                    return
                complete = blobs / match[2]
                try:
                    source = open(complete, "rb")  # noqa: SIM115
                except OSError:
                    try:
                        source = open(f"{complete}.part", "rb")  # noqa: SIM115
                    except OSError:
                        self.send_error(404)
                        return
                self.send_response(200)
                self.end_headers()
                with source:
                    source.seek(int(match[3]))
                    quiet = 0
                    while quiet < 25:  # 5 s without new data: the other side asks again
                        if chunk := source.read(1 << 20):
                            outer.last_used, quiet = time.monotonic(), 0
                            self.wfile.write(chunk)
                        elif complete.exists():
                            # The last bytes may have come between the two checks.
                            self.wfile.write(source.read())
                            return
                        else:
                            quiet += 1
                            time.sleep(0.2)

            def log_message(self, *_) -> None:
                pass

            def handle(self) -> None:
                try:
                    super().handle()
                except OSError:
                    pass  # the other node went away

        self._server = http.server.ThreadingHTTPServer((address, port), Handler)
        self._server.daemon_threads = True
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


class LayerFetcher:
    """Relay mode: collects image layers from the bridge, from public registries and from other nodes.

    The bridge answers needs.json with lan.json: {"share": {"port", "token"} or null, "peers": {digest: [url, ...]}}.
    A layer without peers comes from its origin: the bridge sends it, or this node downloads it from the internet.
    """

    def __init__(self, run_dir: Path, cache: Path, lan: bool, stopped) -> None:
        self._run_dir, self._cache, self._stopped = run_dir, cache, stopped
        self._plan_file = run_dir / "lan.json"
        self._lan = lan
        self._start = time.monotonic()
        self._error: Exception | None = None

    def fetch(self, blobs: list[dict], shared: str) -> None:
        missing = [b for b in blobs if not (self._cache / b["digest"]).exists()]
        if not missing:
            return
        needs = []
        for blob in missing:
            target = self._cache / blob["digest"]
            Path(f"{target}.part").touch()
            need = {"target": str(target), "part": f"{target}.part"}
            need["source"] = "" if blob["public"] else f"{shared}/{blob['digest']}"
            needs.append(need | {"size": blob["size"], "sha256": blob["digest"]})
        write_json(self._run_dir / "needs.json", {"needs": needs})
        log(
            f"waiting for {len(missing)} layers, {sum(b['size'] for b in missing) / 1e6:.0f} MB"
        )
        threads = [
            threading.Thread(target=self._guarded, args=(b,), daemon=True)
            for b in missing
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        (self._run_dir / "needs.json").unlink()
        if self._error:
            raise self._error

    def _guarded(self, blob: dict) -> None:
        try:
            self._fetch(blob)
        except Exception as ex:  # noqa: BLE001  (raised again by fetch)
            self._error = self._error or ex

    def _check(self) -> None:
        if self._stopped() or self._error:
            raise Stopped("fetching image layers")

    def _peers(self, digest: str) -> list[str] | None:
        """None: the bridge has not answered yet."""
        if not self._lan or (self._run_dir / "lan_failed").exists():
            return []
        try:
            return json.loads(self._plan_file.read_text())["peers"].get(digest, [])
        except OSError:
            return None

    def _fetch(self, blob: dict) -> None:
        digest, size = blob["digest"], blob["size"]
        target = self._cache / digest
        part = Path(f"{target}.part")
        start, changed, answered = (time.monotonic(),) * 3
        known, failures, sources = -1, 0, set()
        while (have := part.stat().st_size) < size:
            self._check()
            now = time.monotonic()
            if have != known:
                known, changed = have, now
            elif now - changed > PUSH_TIMEOUT_S:
                raise OSError(f"layer {digest} did not arrive")
            peers = self._peers(digest)
            if peers:
                if self._from_peers(peers, blob, part):
                    answered = time.monotonic()
                    sources.add("another node")
                elif time.monotonic() - answered > PEER_TIMEOUT_S:
                    log(f"layer {digest[:12]}: no answer from {len(peers)} nodes")
                    (self._run_dir / "lan_failed").touch()
            else:
                answered = now
                asked = peers is not None or now - self._start > PLAN_WAIT_S
                if blob["public"] and asked:
                    sources.add(blob["public"])
                    try:
                        with open_public_blob(blob["public"], digest, have) as source:
                            self._copy(source, blob, part, have, peers)
                    except (OSError, http.client.HTTPException) as ex:
                        log(f"layer {digest[:12]}: {ex}")
                    if part.stat().st_size < size:
                        # Registries close long downloads, sometimes without an error: continue from the same place.
                        failures = failures + 1 if part.stat().st_size == have else 0
                        if failures >= DOWNLOAD_ATTEMPTS:
                            raise ValueError(f"layer {digest}: download failed")
                        time.sleep(2**failures)
                        continue
                elif have:
                    sources.add("the bridge")
            time.sleep(1 if part.stat().st_size < size else 0)
        checksum = hashlib.sha256()
        with open(part, "rb") as f:
            while chunk := f.read(1 << 20):
                checksum.update(chunk)
        if checksum.hexdigest() != digest:
            part.unlink()
            raise ValueError(f"layer {digest}: wrong checksum")
        os.replace(part, target)
        seconds = max(time.monotonic() - start, 0.001)
        origin = ", ".join(sorted(sources)) or "the bridge"
        log(
            f"layer {digest[:12]} from {origin}: {size / 1e6:.0f} MB, {size / 1e6 / seconds:.1f} MB/s"
        )

    def _from_peers(self, peers: list[str], blob: dict, part: Path) -> bool:
        """Returns False if no node answered."""
        for url in peers:
            address, token = url.removeprefix("http://").split("/")
            # http.client ignores proxies set in the environment.
            connection = http.client.HTTPConnection(address, timeout=15)
            try:
                offset = part.stat().st_size
                connection.request("GET", f"/{token}/{blob['digest']}/{offset}")
                response = connection.getresponse()
                if response.status == 200:
                    self._copy(response, blob, part, offset, peers)
                    return True
            except (OSError, http.client.HTTPException):
                pass
            finally:
                connection.close()
        return False

    def _copy(self, source, blob: dict, part: Path, done: int, peers) -> None:
        """Until the end of ``source`` or a different plan. The lock keeps append_file away."""
        size = blob["size"]
        with open(part, "ab", buffering=0) as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            if os.fstat(f.fileno()).st_size != done:
                return
            checked = time.monotonic()
            while done < size and (chunk := source.read1(1 << 20)):
                f.write(chunk[: size - done])
                done += len(chunk)
                self._check()
                if time.monotonic() - checked > 1:
                    checked = time.monotonic()
                    if self._peers(blob["digest"]) != peers:
                        return


# Loaded by every Python in the container. Offline, OutputModel.update_weights() of the ClearML SDK fails with
# "'DummyModel' object has no attribute 'locked'", which would fail a training script at its very last step.
SITECUSTOMIZE = """
import importlib.abc, importlib.util, sys

class Patch(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != "clearml.model":
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        execute = spec.loader.exec_module
        def exec_module(module):
            execute(module)
            try:
                fix(module.OutputModel)
            except AttributeError:
                pass  # another version of the SDK
        spec.loader.exec_module = exec_module
        return spec

def fix(cls):
    original = cls.published.fget
    def published(self):
        try:
            return original(self)
        except AttributeError:
            return False
    cls.published = property(published)

sys.meta_path.insert(0, Patch())
"""
# Keeps a PYTHONPATH set in the image.
WITH_PATCH = [
    "sh",
    "-c",
    'exec env PYTHONPATH="/bridge/python${PYTHONPATH:+:$PYTHONPATH}" "$@"',
    "sh",
]


APPENDED = ("console.jsonl", "metrics.jsonl", "slurm.out")
EXPORTED = (
    "console.jsonl",
    "slurm.out",
    "heartbeat.json",
    "clearml/offline/*/metrics.jsonl",
    "clearml/offline/*/task.json",
    "clearml/offline/*/data/**/*",
    "checkpoints/*",
)


def export(run_dir: Path) -> None:
    """Relay mode, called by the bridge through srun: writes to stdout what it does not have yet.

    Output: a JSON line describing the files, their content, and a JSON line with a checksum. exit.json comes last, so
    the bridge sees a finished attempt only together with all of its data.
    """
    request = json.load(sys.stdin)
    attempt_dir = run_dir / f"attempt_{request['attempt']}"
    needs_file, exit_file = run_dir / "needs.json", attempt_dir / "exit.json"
    finished = exit_file.exists()
    paths = [p for g in EXPORTED for p in sorted(attempt_dir.glob(g))]
    paths = [p for p in paths if p.is_file() and not p.name.startswith(".")]
    paths.sort(key=lambda p: (p.parent.name == "checkpoints", p.stat().st_mtime_ns))
    files, total, more = [], 0, False
    for path in [*paths, *([exit_file] if finished else [])]:
        stat, name = path.stat(), str(path.relative_to(attempt_dir))
        size, mtime = request["have"].get(name, (0, 0))
        append = path.name in APPENDED
        if (size >= stat.st_size) if append else (mtime == stat.st_mtime_ns):
            continue
        offset = size if append else 0
        length = stat.st_size - offset
        if append:
            length = min(length, request["limit"])
            more |= offset + length < stat.st_size
        if files and total + length > request["limit"]:
            more = True
            break
        if path == exit_file and more:
            break
        total += length
        files.append(
            {
                "path": name,
                "append": append,
                "offset": offset,
                "length": length,
                "mtime": stat.st_mtime_ns,
            }
        )
    needs = []
    if needs_file.exists():
        needs = json.loads(needs_file.read_text())["needs"]
        needs = [n for n in needs if not Path(n["target"]).exists()]
        for need in needs:
            part = Path(need["part"])
            need["have"] = part.stat().st_size if part.exists() else 0
    header = {
        "files": files,
        "more": more,
        "finished": finished and not more,
        "needs": needs,
        "node": describe_node(run_dir),
    }
    out, crc = sys.stdout.buffer, 0
    out.write(json.dumps(header).encode() + b"\n")
    for file in files:
        with open(attempt_dir / file["path"], "rb") as f:
            f.seek(file["offset"])
            left = file["length"]
            while left:
                chunk = f.read(min(left, 1 << 20))
                if not chunk:
                    sys.exit(f"{file['path']} was truncated")
                crc = zlib.crc32(chunk, crc)
                out.write(chunk)
                left -= len(chunk)
    out.write(json.dumps({"crc": crc}).encode() + b"\n")


def fetch_blob(blob: dict, cache: Path, shared: Path, stopped=lambda: 0) -> None:
    """Puts one image layer into the node's cache: from the shared disk or from a public registry."""
    digest, size, target = blob["digest"], blob["size"], cache / blob["digest"]
    if target.exists():  # complete and verified, see os.replace below
        return
    local = (shared / digest).exists()
    if not local and not blob.get("public"):
        raise ValueError(f"layer {digest} is not on the shared disk")
    origin = "the shared disk" if local else blob["public"]
    start, checksum, done, failures = time.monotonic(), hashlib.sha256(), 0, 0
    tmp = cache / f".{digest}.tmp"
    with open(tmp, "wb") as f:
        while done < size:
            before = done
            try:
                if local:
                    source = open(shared / digest, "rb")  # noqa: SIM115
                    source.seek(done)
                else:
                    source = open_public_blob(blob["public"], digest, done)
                with source:
                    while chunk := source.read(1 << 20):
                        if stopped():
                            raise Stopped(f"downloading layer {digest[:12]}")
                        checksum.update(chunk)
                        f.write(chunk)
                        done += len(chunk)
            except (OSError, http.client.HTTPException) as ex:
                log(f"layer {digest[:12]}: {ex}")
            if done < size:
                # Registries close long downloads, sometimes without an error: continue from the same place.
                failures = 0 if done > before else failures + 1
                if failures >= DOWNLOAD_ATTEMPTS:
                    raise ValueError(f"layer {digest} from {origin}: download failed")
                log(f"layer {digest[:12]}: interrupted at {done / 1e6:.0f} MB")
                time.sleep(2**failures)
    if checksum.hexdigest() != digest:
        tmp.unlink()
        raise ValueError(f"layer {digest} from {origin}: wrong checksum")
    os.replace(tmp, target)
    seconds = max(time.monotonic() - start, 0.001)
    log(
        f"layer {digest[:12]} from {origin}: {size / 1e6:.0f} MB, {size / 1e6 / seconds:.0f} MB/s"
    )


def local_user_logged_in(user: str, seat: str) -> bool:
    """The condition used by student_drain_sync.sh: a session of ``user`` on the physical ``seat``."""
    try:
        out = subprocess.run(
            ["loginctl", "list-sessions", "--no-legend"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        ).stdout
    except (OSError, subprocess.TimeoutExpired) as ex:
        log(f"cannot list sessions: {ex}")
        return False
    return sessions_match(out, user, seat)


def sessions_match(listing: str, user: str, seat: str) -> bool:
    rows = (line.split() for line in listing.splitlines())
    return any(len(r) >= 4 and r[2] == user and r[3] == seat for r in rows)


class Runner:
    def __init__(self, run_dir: Path, attempt: int) -> None:
        self.spec = json.loads((run_dir / "spec.json").read_text())
        self.run_dir = run_dir
        self.relay = self.spec.get("relay", False)
        self.lan = self.spec.get("lan_interface", "") if self.relay else ""
        self.dir = run_dir / f"attempt_{attempt}"
        self.dir.mkdir(exist_ok=True)
        self.attempt = attempt
        self.name = f"bridge-{self.spec['task_id']}-{attempt}"
        scratch = Path(
            os.environ.get("SLURM_SCRATCH") or os.environ.get("TMPDIR") or "/tmp"
        )
        self.outputs = scratch / "outputs"
        self.outputs.mkdir(parents=True, exist_ok=True)
        root = os.path.expandvars(self.spec["container"].get("storage_root") or "")
        self.podman = [
            "podman",
            "--log-level=error",
            *(["--root", root] if root else []),
        ]
        self.image = ""
        self.stop_code = 0
        self.stop_reason = ""

    def main(self) -> int:
        signal.signal(
            signal.SIGTERM, lambda *_: self.request_stop(EXIT_TERMINATED, "terminated")
        )
        signal.signal(
            signal.SIGUSR1, lambda *_: self.request_stop(EXIT_TIME_LIMIT, "time_limit")
        )
        # From the very beginning: loading an image can take many minutes.
        threading.Thread(target=self.watch_logins, daemon=True).start()
        if self.lan:
            threading.Thread(target=self.share_layers, daemon=True).start()
        container_rc = None
        code = 1
        try:
            self.heartbeat("loading_image")
            if not self.load_image():
                code = self.stop_code or EXIT_IMAGE
                self.stop_reason = self.stop_reason or "image"
            elif not self.load_checkpoint():
                code = self.stop_code or EXIT_IMAGE
                self.stop_reason = self.stop_reason or "checkpoint"
            elif self.stop_code:
                code = self.stop_code
            else:
                container_rc = self.train()
                # A run that finished on its own is finished, whatever was requested in the meantime.
                code = 0 if container_rc == 0 else self.stop_code or 1
        finally:
            reason = "" if code == 0 else self.stop_reason or "error"
            write_json(
                self.dir / "exit.json",
                {
                    "code": code,
                    "reason": reason,
                    "container_rc": container_rc,
                    "node": socket.gethostname(),
                    "ts": time.time(),
                    "files": self.final_sizes(),
                },
            )
            log(f"exit code {code} {reason}, container exit code {container_rc}")
        if self.relay:
            self.wait_until_collected()
        return code

    def wait_until_collected(self) -> None:
        """The data is only on this node: stay until the bridge has copied it, but not forever."""
        collected = self.run_dir / "collected"
        end = time.monotonic() + self.spec.get("linger_s", 900)
        while time.monotonic() < end:
            if collected.exists():
                shutil.rmtree(self.run_dir, ignore_errors=True)
                return
            time.sleep(1)
        log("nobody collected the data, leaving it on the node")

    def final_sizes(self) -> dict[str, int]:
        """Lets the bridge detect that the shared disk does not show it all of the data yet."""
        files = [
            self.dir / "console.jsonl",
            *self.dir.glob("clearml/offline/*/metrics.jsonl"),
            *self.dir.glob("checkpoints/*"),
        ]
        return {
            str(p.relative_to(self.dir)): p.stat().st_size for p in files if p.is_file()
        }

    def watch_logins(self) -> None:
        guard = self.spec.get("login_guard") or {}
        while guard.get("enabled") and not self.stop_code:
            if local_user_logged_in(guard["user"], guard["seat"]):
                self.request_stop(EXIT_LOGIN, "login")
            time.sleep(guard.get("interval_s", 15))

    def share_layers(self) -> None:
        """Opens a port for other nodes only while the bridge asks for it."""
        plan, server, current = self.run_dir / "lan.json", None, None
        while True:
            try:
                fresh = time.time() - plan.stat().st_mtime < SHARE_TTL_S
                wanted = json.loads(plan.read_text())["share"] if fresh else None
            except OSError:
                wanted = None
            if wanted != current:
                if server:
                    server.close()
                server, current = None, wanted
                if wanted:
                    try:
                        server = LayerServer(
                            lan_address(self.lan),
                            wanted["port"],
                            wanted["token"],
                            layer_cache(),
                        )
                    except OSError as ex:
                        log(f"cannot share image layers: {ex}")
                log(f"sharing image layers: {'on' if server else 'off'}")
            time.sleep(1)

    def request_stop(self, code: int, reason: str) -> None:
        if not self.stop_code:
            self.stop_code, self.stop_reason = code, reason

    def heartbeat(self, phase: str) -> None:
        write_json(
            self.dir / "heartbeat.json",
            {
                "ts": time.time(),
                "phase": phase,
                "node": socket.gethostname(),
                "job": os.environ.get("SLURM_JOB_ID"),
            },
        )

    def receive(self, source: str, target: Path, size: int, sha256: str = "") -> None:
        if target.exists():
            return
        need = {"source": source, "target": str(target), "part": f"{target}.part"}
        need |= {"size": size, "sha256": sha256}
        wait_for_file(need, self.run_dir / "needs.json", lambda: self.stop_code)

    def load_image(self) -> bool:
        """Builds an OCI layout from the node's cache, the shared disk and public registries, and loads it."""
        image = self.spec["image"]
        self.image = f"localhost/bridge:{image['manifest'][:40]}"
        exists = [*self.podman, "image", "exists", self.image]
        cache = Path(os.environ.get("SLURM_CACHE") or "/tmp") / "bridge"
        blobs = cache / "blobs/sha256"
        blobs.mkdir(parents=True, exist_ok=True)
        with open(cache / "image.lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if subprocess.run(exists, check=False).returncode == 0:
                return True
            start = time.monotonic()
            try:
                if self.relay:
                    LayerFetcher(
                        self.run_dir, blobs, bool(self.lan), lambda: self.stop_code
                    ).fetch(image["blobs"], image["shared"])
                else:
                    for blob in image["blobs"]:
                        fetch_blob(
                            blob,
                            blobs,
                            Path(image["shared"]),
                            lambda: self.stop_code,
                        )
            except (OSError, ValueError, Stopped) as ex:
                log(f"cannot fetch the image: {ex!r}")
                return False
            log(f"image layers ready, {time.monotonic() - start:.0f} s")
            write_json(cache / "oci-layout", {"imageLayoutVersion": "1.0.0"})
            manifest = {
                "mediaType": "application/vnd.oci.image.manifest.v1+json",
                "digest": f"sha256:{image['manifest']}",
                "size": (blobs / image["manifest"]).stat().st_size,
            }
            write_json(
                cache / "index.json", {"schemaVersion": 2, "manifests": [manifest]}
            )
            pulled = self.run_stoppable([*self.podman, "pull", "-q", f"oci:{cache}"])
            log(
                f"podman pull: exit code {pulled.returncode}, {time.monotonic() - start:.0f} s"
            )
            if pulled.returncode:
                return False
            subprocess.run(
                [*self.podman, "tag", pulled.stdout.split()[-1], self.image],
                check=False,
            )
            # Public layers are shared by later versions of the image; the others are in the image store now, but
            # another node may need them.
            for blob in image["blobs"]:
                if not blob.get("public") and not self.lan:
                    (blobs / blob["digest"]).unlink(missing_ok=True)
        return subprocess.run(exists, check=False).returncode == 0

    def run_stoppable(self, cmd: list[str]) -> subprocess.CompletedProcess:
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as proc:
            while True:
                try:
                    out, _ = proc.communicate(timeout=0.5)
                    return subprocess.CompletedProcess(cmd, proc.returncode, out)
                except subprocess.TimeoutExpired:
                    if self.stop_code:
                        proc.terminate()

    def load_checkpoint(self) -> bool:
        """Relay mode: the checkpoint to resume is on the head."""
        resume = self.spec.get("resume_checkpoint")
        if self.relay and resume:
            target = self.run_dir / Path(resume).name
            try:
                self.receive(resume, target, self.spec["resume_size"])
            except (OSError, Stopped) as ex:
                log(f"cannot fetch the checkpoint: {ex!r}")
                return False
            self.spec["resume_checkpoint"] = str(target)
        return True

    def container_command(self) -> list[str]:
        c = self.spec["container"]
        clearml_dir = self.dir / "clearml"
        clearml_dir.mkdir(exist_ok=True)
        env = {
            "CLEARML_OFFLINE_MODE": "1",
            "CLEARML_CACHE_DIR": "/bridge/clearml",
            "PYTHONUNBUFFERED": "1",
            **self.spec.get("env", {}),
        }
        python_dir = self.dir / "python"
        python_dir.mkdir(exist_ok=True)
        (python_dir / "sitecustomize.py").write_text(SITECUSTOMIZE)
        mounts = [f"{clearml_dir}:/bridge/clearml", f"{self.outputs}:{c['outputs']}"]
        mounts.append(f"{python_dir}:/bridge/python:ro")
        resume = self.spec.get("resume_checkpoint")
        if resume:
            mounts.append(f"{resume}:/bridge/resume/{Path(resume).name}:ro")
        # --init: a process without signal handlers would ignore SIGTERM as PID 1.
        cmd = [*self.podman, "run", "--rm", "--init", "--replace", "--name", self.name]
        cmd += c.get("args", [])
        for mount in mounts:
            cmd += ["-v", mount]
        for key, value in env.items():
            cmd += ["-e", f"{key}={value}"]
        if c.get("workdir"):
            cmd += ["-w", c["workdir"]]
        return [*cmd, self.image, *WITH_PATCH, *self.spec["command"]]

    def train(self) -> int:
        cmd = self.container_command()
        log("running: " + " ".join(cmd))
        console = ConsoleWriter(self.dir / "console.jsonl")
        publisher = CheckpointPublisher(
            self.outputs, self.dir / "checkpoints", self.spec["checkpoint_globs"]
        )
        # New session: signals sent to the runner's process group must not bypass request_stop.
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        reader = threading.Thread(target=self._read, args=(proc, console), daemon=True)
        reader.start()
        # Buffer I/O has its own thread: a hung NFS mount must not delay releasing the node.
        done = threading.Event()
        housekeeper = threading.Thread(
            target=self._housekeep, args=(done, console, publisher), daemon=True
        )
        housekeeper.start()

        grace = self.spec.get("grace_s", 25)
        deadline, killed = None, False
        while proc.poll() is None:
            now = time.monotonic()
            if self.stop_code and deadline is None:
                deadline = now + grace
                log(f"stopping the container ({self.stop_reason}), grace {grace} s")
                self._kill("TERM")
            if deadline is not None and now >= deadline and not killed:
                log("grace period over, killing the container")
                self._kill("KILL")
                killed = True
            time.sleep(0.2)
        done.set()
        reader.join(timeout=10)
        housekeeper.join()
        console.close()
        publisher.scan(final=True)
        self.heartbeat("finished")
        return proc.returncode

    def _housekeep(self, done: threading.Event, console, publisher) -> None:
        while not done.is_set():
            try:
                console.flush()
                publisher.scan()
                self.heartbeat("stopping" if self.stop_code else "training")
            except OSError as ex:
                log(f"buffer error: {ex}")
            done.wait(2 if self.stop_code else self.spec.get("poll_s", 15))

    def _kill(self, name: str) -> None:
        subprocess.run(
            [*self.podman, "kill", "--signal", name, self.name],
            capture_output=True,
            check=False,
        )

    @staticmethod
    def _read(proc: subprocess.Popen, console: ConsoleWriter) -> None:
        for line in proc.stdout:
            try:
                console.add(line.decode("utf-8", errors="replace"))
            except OSError as ex:
                log(f"cannot write the console log: {ex}")


if __name__ == "__main__":
    if sys.argv[1] == "--export":  # RUN_DIR
        export(Path(sys.argv[2]))
        sys.exit()
    if sys.argv[1] == "--append":  # FILE SIZE
        append_file(Path(sys.argv[2]), int(sys.argv[3]))
        sys.exit()
    if sys.argv[1] == "--share":  # INTERFACE PORT TOKEN
        share = LayerServer(
            lan_address(sys.argv[2]), int(sys.argv[3]), sys.argv[4], layer_cache()
        )
        while time.monotonic() - share.last_used < SHARE_IDLE_S:
            time.sleep(1)
        sys.exit()
    sys.exit(Runner(Path(sys.argv[1]), int(sys.argv[2])).main())
