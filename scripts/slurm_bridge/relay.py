# Copyright (c) 2026, AGH Center of Excellence in Artificial Intelligence
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""
Replaces the shared disk when the nodes do not have one: files travel through SLURM itself (srun).

A run writes to the node's local disk. Every tick copies what is new into the usual run directory on the head, so the
rest of the bridge works as with a shared disk. Files a node asks for (needs.json: private image layers, a checkpoint to
resume) are sent the other way, in resumable pieces. No key, service or open port is involved.
"""

import base64
import io
import json
import logging
import tarfile
from pathlib import Path

from slurm_bridge import runner
from slurm_bridge.config import Profile
from slurm_bridge.hosts import Host

log = logging.getLogger(__name__)

# Runs on the head: collects new data of one attempt, then serves the files its node is waiting for.
HEAD_SCRIPT = r"""
import json, os, subprocess, sys, tempfile, time, zlib
a = json.loads(sys.argv[1])
srun = ["srun", "--quiet", "--ntasks=1", "--gres=none", "--mem=200M", *a["where"]]
node = 'd="${SLURM_CACHE:-/tmp}/bridge/runs/$1"; shift; '
def call(script, *args, **kw):
    return subprocess.run([*srun, "sh", "-c", node + script, "sh", a["name"], *args], **kw)
def collect():
    have = {}
    for root, _, files in os.walk(a["mirror"]):
        for f in files:
            if not f.startswith("."):
                p = os.path.join(root, f); s = os.stat(p)
                have[os.path.relpath(p, a["mirror"])] = [s.st_size, s.st_mtime_ns]
    request = json.dumps({"attempt": a["attempt"], "have": have, "limit": a["limit"]}).encode()
    with tempfile.TemporaryFile(dir=a["mirror"]) as spool:
        done = call('[ -d "$d" ] || exit 42; exec python3 "$d/runner.py" --export "$d"', stdin=pipe(request),
                    stdout=spool, stderr=subprocess.PIPE, timeout=a["timeout"])
        if done.returncode == 42 and not a["alive"]:  # the job never got as far as creating it
            return {"files": [], "more": False, "finished": True, "needs": []}
        if done.returncode:
            sys.exit("srun: " + done.stderr.decode(errors="replace")[-500:])
        spool.seek(0)
        header = json.loads(spool.readline())
        start, crc = spool.tell(), 0
        left = sum(f["length"] for f in header["files"])
        while left:
            chunk = spool.read(min(left, 1 << 20))
            if not chunk: sys.exit("srun: truncated data")
            crc = zlib.crc32(chunk, crc); left -= len(chunk)
        if json.loads(spool.readline() or b"{}").get("crc") != crc: sys.exit("srun: damaged data")
        spool.seek(start)
        for f in header["files"]:
            path = os.path.join(a["mirror"], f["path"])
            os.makedirs(os.path.dirname(path), exist_ok=True)
            target = path if f["append"] else os.path.join(os.path.dirname(path), "." + os.path.basename(path) + ".tmp")
            with open(target, "ab" if f["append"] else "wb") as out:
                left = f["length"]
                while left:
                    chunk = spool.read(min(left, 1 << 20)); out.write(chunk); left -= len(chunk)
            if not f["append"]:
                os.utime(target, ns=(f["mtime"], f["mtime"])); os.replace(target, path)
    return header
def pipe(data):
    f = tempfile.TemporaryFile(); f.write(data); f.seek(0); return f
def serve(needs, deadline):
    for need in needs:
        left = deadline - time.monotonic()
        if left < 5: return
        with open(need["source"], "rb") as f:
            os.lseek(f.fileno(), need["have"], os.SEEK_SET)
            # The node checks the size and the checksum, so an interrupted piece is harmless.
            p = subprocess.Popen([*srun, "sh", "-c", 'exec cat >> "$1"', "sh", need["part"]], stdin=f)
            try: p.wait(left)
            except subprocess.TimeoutExpired:
                p.terminate(); p.wait()
sending = 0
header = collect()
while header["more"]: header = collect()
# After the end of the job there will be nothing more, even if the runner was killed before writing exit.json.
header["finished"] = header["finished"] or not a["alive"]
if header["finished"]:
    call('touch "$d/collected"' if a["alive"] else 'rm -rf "$d"', stdin=subprocess.DEVNULL, timeout=60)
elif header["needs"]:
    begin = time.monotonic()
    serve(header["needs"], begin + a["budget"])
    sending = time.monotonic() - begin
print(json.dumps({"finished": header["finished"], "sending": sending}))
"""

LIMIT = 64 << 20  # bytes per srun call; a larger single file is still sent whole


class Relay:
    def __init__(self, profile: Profile, host: Host) -> None:
        self._profile, self._host = profile, host
        self._budget = 0.0
        self.new_tick()

    def new_tick(self) -> None:
        """All nodes share the link of the head and one tick: the first one is served first, the others wait."""
        self._budget = float(self._profile.push_budget_s)

    @staticmethod
    def job_script(name: str, spec: dict, attempt: int) -> str:
        """A batch script that carries everything the node needs to begin."""
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
            for file, data in (
                ("runner.py", Path(runner.__file__).read_bytes()),
                ("spec.json", json.dumps(spec).encode()),
            ):
                info = tarfile.TarInfo(file)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
        payload = base64.encodebytes(buffer.getvalue()).decode()
        return f"""#!/bin/bash
d="${{SLURM_CACHE:-/tmp}}/bridge/runs/{name}"
mkdir -p "$d/attempt_{attempt}"
base64 -d <<'PAYLOAD' | tar xz -C "$d"
{payload}PAYLOAD
exec > "$d/attempt_{attempt}/slurm.out" 2>&1
exec python3 -u "$d/runner.py" "$d" {attempt}
"""

    def exchange(
        self, name: str, attempt: int, mirror: str, job: str = "", node: str = ""
    ) -> bool:
        """Copies new data to ``mirror``, through the running ``job`` or a small new job on ``node``.

        Returns True when the attempt is over and everything was copied.
        """
        alive = bool(job)
        where = [f"--jobid={job}", "--overlap"]
        if not alive:
            where = [f"--nodelist={node}", "--cpus-per-task=1", "--time=00:10:00"]
            where += ["--immediate=30", "--job-name=clearml-collect"]
            where += self._profile.collect_options
        args = {
            "where": where,
            "alive": alive,
            "name": name,
            "attempt": attempt,
            "mirror": mirror,
            "limit": LIMIT,
            "timeout": 600,
            "budget": self._budget,
        }
        out = self._host.output(
            ["python3", "-c", HEAD_SCRIPT, json.dumps(args)], timeout=1800
        )
        result = json.loads(out.splitlines()[-1])
        self._budget -= result["sending"]
        return result["finished"]
