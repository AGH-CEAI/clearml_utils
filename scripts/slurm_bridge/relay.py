# Copyright (c) 2026, AGH Center of Excellence in Artificial Intelligence
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""
Replaces the shared disk when the nodes do not have one: files travel through SLURM itself (srun).

A run writes to the node's local disk. Every tick copies what is new into the usual run directory on the head, so the
rest of the bridge works as with a shared disk. Files a node asks for (needs.json: private image layers, a checkpoint to
resume) are sent the other way, in resumable pieces. No key or service is involved.

The link between the head and the nodes is slow, the nodes' own network is fast. With ``lan_interface`` every image layer
is sent (or downloaded from the internet) once: one node gets it from its origin and the others copy it from that node,
while it is still arriving. Nodes that have a layer already share it too. A port is open only during such a transfer.
"""

import base64
import io
import json
import logging
import random
import secrets
import tarfile
import time
from pathlib import Path

from slurm_bridge import runner
from slurm_bridge.config import Profile
from slurm_bridge.hosts import Host, HostError, HostUnreachable
from slurm_bridge.slurm import Slurm

log = logging.getLogger(__name__)

# Runs on the head: collects new data of one attempt.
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
header = collect()
while header["more"]: header = collect()
# After the end of the job there will be nothing more, even if the runner was killed before writing exit.json.
header["finished"] = header["finished"] or not a["alive"]
if header["finished"]:
    call('touch "$d/collected"' if a["alive"] else 'rm -rf "$d"', stdin=subprocess.DEVNULL, timeout=60)
print(json.dumps({k: header.get(k) for k in ("finished", "needs", "node")}))
"""

# Runs on the head: tells the nodes where to take layers from, then sends the files that only the head has.
SEND_SCRIPT = r"""
import json, os, subprocess, sys, time
a = json.loads(sys.argv[1])
def srun(job, name, script, *args, **kw):
    node = 'd="${SLURM_CACHE:-/tmp}/bridge/runs/$1"; shift; '
    return subprocess.Popen(["srun", "--quiet", "--ntasks=1", "--gres=none", "--mem=200M", "--jobid=" + job,
                             "--overlap", "sh", "-c", node + script, "sh", name, *args], **kw)
def wait(p, seconds):
    try: p.wait(max(seconds, 0))
    except subprocess.TimeoutExpired:
        p.terminate(); p.wait()
# A node that cannot be reached now gets its answer from the next tick.
told = [srun(t["job"], t["name"], 'printf %s "$1" > "$d/.lan.tmp" && mv "$d/.lan.tmp" "$d/lan.json"', t["plan"],
             stdin=subprocess.DEVNULL) for t in a["tell"]]
end = time.monotonic() + 30
for p in told: wait(p, end - time.monotonic())
end = time.monotonic() + a["budget"]
for f in a["send"]:
    left = end - time.monotonic()
    if left < 5: break
    with open(f["source"], "rb") as source:
        os.lseek(source.fileno(), f["have"], os.SEEK_SET)
        # The node checks the size and the checksum, so an interrupted piece is harmless.
        wait(srun(f["job"], f["name"], 'exec python3 "$d/runner.py" --append "$1" "$2"', f["part"], str(f["have"]),
                  stdin=source), left)
"""

SHARE_JOB = """#!/bin/bash
exec python3 - --share {interface} {port} {token} <<'RUNNER'
{runner}
RUNNER
"""
SHARE_JOB_S = 1800
FORGET_NODE_S = 14 * 86400  # the caches of the nodes are cleaned

LIMIT = 64 << 20  # bytes per srun call; a larger single file is still sent whole


def plan_layers(
    waiting: list[dict], holders: dict[str, list[str]], leaders: dict[str, str]
) -> tuple[dict[str, dict[str, list[str]]], dict[str, str]]:
    """Decides which nodes copy which layer from where.

    ``waiting``: runs with "name", "speed" (Mb/s) and "needs" ({digest: bytes it has}), the oldest first.
    ``holders``: nodes that have a complete layer, the fastest first. ``leaders``: the previous result.
    Returns {run: {digest: [holder or run, ...]}} (no entry: from the origin) and the leaders: {digest: run}.
    """
    peers: dict[str, dict[str, list[str]]] = {run["name"]: {} for run in waiting}
    chosen = {}
    for digest in dict.fromkeys(d for run in waiting for d in run["needs"]):
        runs = [run for run in waiting if digest in run["needs"]]
        if holders.get(digest):
            for i, run in enumerate(runs):
                # Different nodes begin with different sources.
                turn = i % len(holders[digest])
                peers[run["name"]][digest] = (
                    holders[digest][turn:] + holders[digest][:turn]
                )
            continue
        names = [run["name"] for run in runs]
        leader = leaders.get(digest)
        if leader not in names:
            best = max(runs, key=lambda run: (run["needs"][digest], run["speed"]))
            leader = best["name"]
        chosen[digest] = leader
        for name in names:
            if name != leader:
                peers[name][digest] = [leader]
    return peers, chosen


class Relay:
    def __init__(self, profile: Profile, host: Host) -> None:
        self._profile, self._host = profile, host
        self._slurm = Slurm(host)
        self._state_file = f"{profile.buffer}/lan.json"
        self.new_tick()

    def new_tick(self) -> None:
        self._runs: list[dict] = []  # running jobs seen by this tick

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
        }
        out = self._host.output(
            ["python3", "-c", HEAD_SCRIPT, json.dumps(args)], timeout=1800
        )
        result = json.loads(out.splitlines()[-1])
        if alive and not result["finished"]:
            run = {"name": name, "job": job, "node": node, "needs": result["needs"]}
            self._runs.append(run | {"lan": result["node"] or {}})
        return result["finished"]

    def distribute(self) -> None:
        """Last step of a tick. All nodes share the link of the head: the oldest run is served first."""
        try:
            plans = self._plan() if self._profile.lan_interface else {}
            send = [
                need | {"job": run["job"], "name": run["name"]}
                for run in self._runs
                for need in run["needs"]
                if need["source"]
                and need["have"] < need["size"]
                and not plans.get(run["name"], {}).get("peers", {}).get(need["sha256"])
            ]
            tell = [
                {"job": r["job"], "name": r["name"], "plan": json.dumps(p)}
                for r in self._runs
                if (p := plans.get(r["name"]))
            ]
            if send or tell:
                args = {"tell": tell, "send": send}
                args["budget"] = self._profile.push_budget_s
                self._host.run(
                    ["python3", "-c", SEND_SCRIPT, json.dumps(args)], timeout=1800
                )
        except HostUnreachable:
            raise
        except HostError as ex:
            log.warning("cannot send files to the nodes: %s", ex)

    def _plan(self) -> dict[str, dict]:
        """What to write to lan.json of each run that waits for layers or has to share them."""
        members = [r for r in self._runs if r["lan"] and not r["lan"]["failed"]]
        layers = {
            r["name"]: {n["sha256"]: n["have"] for n in r["needs"] if n["sha256"]}
            for r in members
        }
        waiting = [
            {"name": r["name"], "speed": r["lan"]["speed"], "needs": layers[r["name"]]}
            for r in members
            if layers[r["name"]]
        ]
        state = self._read_state()
        now = time.time()
        known = {
            node: info
            for node, info in state["nodes"].items()
            if now - info["seen"] < FORGET_NODE_S
        }
        for run in self._runs:
            if run["lan"]:
                fields = {k: run["lan"][k] for k in ("ip", "speed", "blobs")}
                known[run["node"]] = fields | {"seen": now}
        changed = {n: i["blobs"] for n, i in known.items()} != {
            n: i["blobs"] for n, i in state["nodes"].items()
        }
        state["nodes"] = known
        if not waiting:
            if changed:
                self._write_state(state)
            return {}

        # Sources are named by their run, or by the node when nothing of ours runs there.
        running = {r["name"]: r["lan"] for r in members}
        busy = {r["node"] for r in self._runs}
        idle = {n: i for n, i in known.items() if n not in busy}
        holders = {}
        for digest in {d for run in waiting for d in run["needs"]}:
            for group in (running, idle):  # an additional job only if necessary
                found = [n for n, info in group.items() if digest in info["blobs"]]
                if found:
                    found.sort(key=lambda n: -group[n]["speed"])
                    # A node with a slow link would only slow the others down.
                    fast = [n for n in found if group[n]["speed"] >= 1000] or found[:1]
                    holders[digest] = fast if group is running else fast[:1]
                    break
        peers, state["leaders"] = plan_layers(waiting, holders, state["leaders"])

        shares = {}
        for source in {s for p in peers.values() for urls in p.values() for s in urls}:
            shares[source] = state["shares"].get(source) or {}
            if source in running:
                shares[source] = shares[source] or self._new_share()
            elif now - shares[source].get("at", 0) > SHARE_JOB_S - 300:
                shares[source] = self._new_share() | {"at": now}
                self._start_share_job(source, shares[source])
        state["shares"] = shares
        self._write_state(state)

        def url(source: str) -> str:
            address = (running.get(source) or idle.get(source))["ip"]
            return (
                f"http://{address}:{shares[source]['port']}/{shares[source]['token']}"
            )

        plans = {}
        for name in running:
            if name in peers or name in shares:
                share = shares.get(name)
                plans[name] = {
                    "share": share,
                    "peers": {
                        digest: [url(s) for s in sources]
                        for digest, sources in peers.get(name, {}).items()
                    },
                }
        return plans

    @staticmethod
    def _new_share() -> dict:
        # Below the ports that Linux gives to outgoing connections.
        return {"port": random.randint(20000, 32000), "token": secrets.token_hex(16)}

    def _start_share_job(self, node: str, share: dict) -> None:
        """The node has the layers, but no job of ours: a small one shares them until nobody asks any more."""
        path = f"{self._profile.buffer}/share_{node}.sh"
        script = SHARE_JOB.format(
            interface=self._profile.lan_interface,
            port=share["port"],
            token=share["token"],
            runner=Path(runner.__file__).read_text(),
        )
        self._host.write(path, script.encode())
        options = [f"--nodelist={node}", "--job-name=clearml-share", "--ntasks=1"]
        options += ["--cpus-per-task=1", "--mem=300M", "--chdir=/tmp"]
        options += [f"--time={SHARE_JOB_S // 60}", "--output=/dev/null"]
        # Do not wait for a busy node: the layers can still come from their origin.
        options += [f"--deadline=now+{SHARE_JOB_S // 60 + 5}minutes"]
        options += self._profile.collect_options
        try:
            job = self._slurm.submit(options, path, [])
            log.info("SLURM job %s shares image layers of %s", job, node)
        except HostUnreachable:
            raise
        except HostError as ex:
            log.warning("cannot share image layers of %s: %s", node, ex)

    def _read_state(self) -> dict:
        empty = {"nodes": {}, "leaders": {}, "shares": {}}
        if not self._host.exists(self._state_file):
            return empty
        return empty | json.loads(self._host.read(self._state_file))

    def _write_state(self, state: dict) -> None:
        self._host.write_json(self._state_file, state)
