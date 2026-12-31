# Copyright (c) 2026, AGH Center of Excellence in Artificial Intelligence
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""
One pass of the bridge (``tick``): idempotent, short, and stateless apart from the files in the buffer.

    <buffer>/active/<task id>/   runs being followed: bridge.json (our state), spec.json, runner.py, attempt_<n>/
    <buffer>/done/               finished runs
    <buffer>/images/             private image layers
    <buffer>/tick.lock/          the lock

Phases of a run (bridge.json):
    claimed     removed from the ClearML queue (or about to be), not submitted yet
    submitted   SLURM has the job, or sbatch was interrupted before the job ID was saved
    finished    everything was sent, the final status is being set
"""

import json
import logging
import re
import shlex
import socket
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

import requests

from slurm_bridge import runner
from slurm_bridge.config import Entrypoint, Profile
from slurm_bridge.hosts import Host, HostError, HostUnreachable
from slurm_bridge.images import ImageError, prepare_image
from slurm_bridge.relay import Relay
from slurm_bridge.server import (
    WATCHDOG_MESSAGE,
    ApiError,
    ClearMLServer,
    ServerUnavailable,
)
from slurm_bridge.slurm import NODE_LOST, Job, Slurm
from slurm_bridge.sync import RunSync

log = logging.getLogger(__name__)

SUBMIT_GRACE_S = 600  # how long a fresh job may be unknown to SLURM's commands
SUBMIT_ERRORS = 5  # sbatch refusals before the task is marked as failed
# How long to wait for the files of a finished job to become visible on the head.
FILES_GRACE_S = 600
NO_EXIT_GRACE_S = 120  # the same when the runner left no exit.json (killed, node lost)


class TaskError(ValueError):
    """The task cannot run through the bridge; the message is shown in ClearML."""


class LockLost(RuntimeError):
    """Another tick took over the lock."""


class TickLock:
    """A directory on the shared disk (mkdir is atomic on NFS), renewed while the tick works."""

    _ACQUIRE = """
lock=$1; owner=$2; ttl=$3
if ! mkdir "$lock" 2>/dev/null; then
    now=$(date +%s); then=$(stat -c %Y "$lock/owner" 2>/dev/null || stat -c %Y "$lock" 2>/dev/null || echo "$now")
    [ $((now - then)) -gt "$ttl" ] || exit 3
    # rename: only one of the competing ticks succeeds
    mv "$lock" "$lock.$owner" 2>/dev/null || exit 3
    rm -rf "$lock.$owner"
    mkdir "$lock" 2>/dev/null || exit 3
fi
echo "$owner" > "$lock/owner"
"""
    _RENEW = '[ "$(cat "$1/owner" 2>/dev/null)" = "$2" ] && touch "$1/owner"'
    _RELEASE = '[ "$(cat "$1/owner" 2>/dev/null)" = "$2" ] && rm -rf "$1"'

    def __init__(self, host: Host, path: str, ttl_s: int) -> None:
        self._host, self._path, self._ttl = host, path, ttl_s
        self._owner = f"{socket.gethostname()}-{uuid.uuid4().hex[:12]}"
        self._lost = threading.Event()

    def _script(self, script: str, *args: str) -> int:
        argv = ["sh", "-c", script, "sh", self._path, self._owner, *args]
        return self._host.run(argv, check=False).returncode

    @contextmanager
    def held(self):
        """Yields False when another tick is running."""
        if self._script(self._ACQUIRE, str(self._ttl)):
            yield False
            return
        stop = threading.Event()
        thread = threading.Thread(target=self._renew, args=(stop,), daemon=True)
        thread.start()
        try:
            yield True
        finally:
            stop.set()
            thread.join()
            self._script(self._RELEASE)

    def _renew(self, stop: threading.Event) -> None:
        renewed = time.monotonic()
        while not stop.wait(self._ttl / 6):
            try:
                if self._script(self._RENEW):
                    self._lost.set()
                    return
                renewed = time.monotonic()
            except HostError as ex:
                log.warning("cannot renew the lock: %s", ex)
                if time.monotonic() - renewed > self._ttl / 2:
                    self._lost.set()
                    return

    def check(self) -> None:
        if self._lost.is_set():
            raise LockLost(self._path)


def task_parameters(task: dict) -> dict[str, str]:
    return {
        f"{section}/{name}": str(item.get("value") or "")
        for section, items in (task.get("hyperparams") or {}).items()
        for name, item in items.items()
    }


def build_command(entry: Entrypoint, params: dict[str, str]) -> list[str]:
    def value(match: re.Match) -> str:
        if match[1] not in params:
            raise TaskError(f"the task has no parameter {match[1]!r}")
        return params[match[1]]

    return shlex.split(re.sub(r"\{([^{}]+)\}", value, entry.command))


class Bridge:
    def __init__(self, profile: Profile, host: Host, server: ClearMLServer) -> None:
        self.profile, self.host, self.server = profile, host, server
        self.slurm = Slurm(host)
        self.relay = Relay(profile, host) if profile.relay else None
        self.active_dir = f"{profile.buffer}/active"
        self.lock = TickLock(host, f"{profile.buffer}/tick.lock", profile.lock_ttl_s)

    def tick(self) -> bool:
        """Returns False if another tick holds the lock."""
        self.host.mkdir(self.active_dir)
        self.host.mkdir(f"{self.profile.buffer}/done")
        with self.lock.held() as acquired:
            if not acquired:
                log.info("another tick is running")
                return False
            if self.relay:
                self.relay.new_tick()
            active = self._follow_runs()
            self._claim_tasks(active)
            if self.relay:
                self.lock.check()
                self.relay.distribute()
        return True

    # Runs in progress

    def _follow_runs(self) -> set[str]:
        snapshot = self.host.snapshot(self.profile.buffer)
        runs = {}
        for task_id, run in snapshot.items():
            if run["state"] is None:
                # Interrupted right after creating the directory: the task is still in the queue.
                script = '[ ! -e "$1/bridge.json" ] && rm -f "$1/bridge.json.tmp" && rmdir "$1"'
                path = f"{self.active_dir}/{task_id}"
                if self.host.run(
                    ["sh", "-c", script, "sh", path], check=False
                ).returncode:
                    log.error("%s: unreadable bridge.json, skipping", task_id)
                continue
            runs[task_id] = run
        if not runs:
            return set(self.host.output(["ls", self.active_dir]).split())
        tasks = self.server.tasks(list(runs))
        queue = self.server.queue_id(self.profile.queue)
        queued = set(self.server.queued_tasks(queue)) if queue else set()
        jobs = self.slurm.jobs(
            [r["state"]["job"] for r in runs.values() if r["state"]["job"]]
        )
        for task_id, run in sorted(
            runs.items(), key=lambda r: r[1]["state"].get("submitted_at") or 0
        ):
            self.lock.check()
            try:
                job = jobs.get(run["state"]["job"])
                if self.relay and job and job.started:
                    self._exchange(task_id, run["state"], job)
                    run["attempts"] = self._attempts(task_id)
                self._follow(task_id, run, tasks.get(task_id), jobs, task_id in queued)
            except HostUnreachable:
                raise
            except (ApiError, HostError, ImageError, KeyError, TypeError, ValueError):
                # One broken run must not block the others.
                log.exception("%s: cannot process the run", task_id)
        # A run stays counted against max_jobs until its directory leaves active/.
        return set(self.host.output(["ls", self.active_dir]).split())

    def _follow(
        self,
        task_id: str,
        run: dict,
        task: dict | None,
        jobs: dict[str, Job],
        queued: bool,
    ) -> None:
        state = run["state"]
        if state["phase"] == "finished":
            self._finish(task_id, state)
            return
        if task and not state["abort"] and self._interrupted_by_watchdog(task):
            log.info("%s: stopped by the server's watchdog, reopening", task_id)
            self._set_started(task, state)
        elif not state["abort"] and (abort := self._abort_reason(task, state, queued)):
            log.info("%s: %s in ClearML", task_id, abort)
            state["abort"] = abort
            self._save(task_id, state)

        if state["phase"] == "claimed":
            if state["abort"]:
                self._finish(task_id, state, "", "")
            else:
                self._resume_claim(task_id, state)
            return
        if not state["job"]:  # interrupted between sbatch and saving the job ID
            state["job"] = self.slurm.find_by_name(self._job_name(task_id, state))
            if not state["job"]:
                self._submit(task_id, state)
                return
            self._save(task_id, state)
            jobs = jobs | self.slurm.jobs([state["job"]])

        job = jobs.get(state["job"]) or self._unknown_job(state)
        if state["abort"] and job.active:
            self.slurm.cancel(job.id)
        # A short job may have started and ended since the previous tick.
        if not state["abort"] and (job.started or (not job.active and job.node)):
            self._report_running(task, state, job)
        if not job.active:
            # The job may have ended after the snapshot was taken: look at the files again.
            if self.relay:
                self._collect_after_end(task_id, state, job)
            run = {"state": state, "attempts": self._attempts(task_id)}
        if task and state["abort"] in ("", "stopping", "stopped"):
            self._sync(task, state, run["attempts"], job)
            if not state["abort"] and state["started"] and job.active:
                self.server.ping(task_id)
        if not job.active and self._files_visible(task_id, state, run["attempts"], job):
            self._conclude(task_id, state, job, run["attempts"])

    def _attempts(self, task_id: str) -> dict:
        return self.host.snapshot(self.profile.buffer)[task_id]["attempts"]

    @staticmethod
    def _node_dir(task_id: str, state: dict) -> str:
        return f"{task_id}.{state['id']}.{state['attempt']}"

    def _exchange(self, task_id: str, state: dict, job: Job, **where: str) -> bool:
        """Failures only delay the data: the next tick tries again."""
        mirror = f"{self.active_dir}/{task_id}/attempt_{state['attempt']}"
        try:
            return self.relay.exchange(
                self._node_dir(task_id, state),
                state["attempt"],
                mirror,
                **(where or {"job": job.id, "node": job.node}),
            )
        except HostUnreachable:
            raise
        except HostError as ex:
            log.warning("%s: cannot reach the run on %s: %s", task_id, job.node, ex)
            return False

    def _collect_after_end(self, task_id: str, state: dict, job: Job) -> None:
        """The job ended before its data was collected (cancelled, time limit, long pause of the ticks)."""
        exit_file = f"{self.active_dir}/{task_id}/attempt_{state['attempt']}/exit.json"
        if job.node and not state.get("collected") and not self.host.exists(exit_file):
            state["collected"] = self._exchange(task_id, state, job, node=job.node)
            self._save(task_id, state)

    def _files_visible(
        self, task_id: str, state: dict, attempts: dict, job: Job
    ) -> bool:
        """The head may see the last writes of a node with a delay (NFS caches)."""
        if not state.get("ended_at"):
            state["ended_at"] = time.time()
            self._save(task_id, state)
        waited = time.time() - state["ended_at"]
        files = attempts.get(str(state["attempt"])) or {}
        if not files.get("exit"):
            if self.relay and job.node and job.state not in NODE_LOST:
                collected = state.get("collected")
                return collected or waited > self.profile.collect_grace_s
            return waited > NO_EXIT_GRACE_S
        seen = files["console"] | files["metrics"] | files["checkpoints"]
        expected = files["exit"].get("files", {})
        missing = [p for p, n in expected.items() if seen.get(p, [0])[0] < n]
        if missing and waited > FILES_GRACE_S:
            log.error("%s: incomplete files, giving up: %s", task_id, missing)
            return True
        return not missing

    @staticmethod
    def _interrupted_by_watchdog(task: dict) -> bool:
        return task["status"] == "stopped" and WATCHDOG_MESSAGE in (
            task.get("status_message"),
            task.get("status_reason"),
        )

    @staticmethod
    def _abort_reason(task: dict | None, state: dict, queued: bool) -> str:
        """Non-empty when the user no longer wants this run."""
        if task is None:
            return "deleted"
        status = task["status"]
        if status == "created":
            return "reset"
        if status == "queued":
            # Queued again by the user, as opposed to: taken by us and waiting in SLURM.
            again = state["started"] or (queued and state["phase"] == "submitted")
            return "reset" if again else ""
        if status == "in_progress":
            return "stopping" if task.get("status_message") == "stopping" else ""
        return status  # stopped, or closed by hand

    def _unknown_job(self, state: dict) -> Job:
        if time.time() - state["submitted_at"] < SUBMIT_GRACE_S:
            return Job(state["job"], "PENDING")
        return Job(state["job"], "UNKNOWN", reason="SLURM does not know the job")

    def _set_started(self, task: dict, state: dict) -> None:
        message = f"SLURM job {state['job']}" if state["job"] else "SLURM"
        self.server.set_status(task["id"], "started", "slurm-bridge", message)
        task["status"] = "in_progress"
        state["started"] = True
        self._save(task["id"], state)

    def _report_running(self, task: dict, state: dict, job: Job) -> None:
        if not state["started"]:
            self._set_started(task, state)
        shown = [job.id, job.node, state["attempt"]]
        if state.get("shown") != shown:
            properties = {
                "slurm_job": job.id,
                "slurm_node": job.node,
                "slurm_attempt": state["attempt"],
                "slurm_cluster": self.profile.name,
            }
            self.server.set_properties(task["id"], properties)
            state["shown"] = shown
            self._save(task["id"], state)

    def _sync(self, task: dict, state: dict, attempts: dict, job: Job) -> None:
        RunSync(
            self.host,
            self.server,
            f"{self.active_dir}/{task['id']}",
            task,
            state["project"],
            state,
            lambda: (self.lock.check(), self._save(task["id"], state)),
            f"{self.profile.name}:{job.node or 'slurm'}",
        ).sync(attempts)

    def _conclude(self, task_id: str, state: dict, job: Job, attempts: dict) -> None:
        """The job is over and all of its data was sent."""
        result = (attempts.get(str(state["attempt"])) or {}).get("exit") or {}
        code = result.get("code")
        where = f"SLURM job {job.id}" + (f" on {job.node}" if job.node else "")
        if state["abort"]:
            status = "stopped" if state["abort"] == "stopping" else ""
            self._finish(task_id, state, status, f"{where}: aborted by the user")
        elif job.state == "COMPLETED" or code == 0:
            self._finish(task_id, state, "completed", f"{where}: completed")
        elif code == runner.EXIT_LOGIN:
            self._restart(task_id, state, "restarts", f"{where}: a user logged in")
        elif job.state in NODE_LOST or code == runner.EXIT_IMAGE:
            reason = "image not loaded" if code == runner.EXIT_IMAGE else job.state
            self._restart(task_id, state, "node_failures", f"{where}: {reason}")
        elif job.state == "CANCELLED":
            self._finish(task_id, state, "stopped", f"{where}: cancelled in SLURM")
        else:
            details = [job.state]
            if code == runner.EXIT_TIME_LIMIT:
                details = ["time limit reached"]
            elif result.get("container_rc") is not None:
                details.append(f"exit code {result['container_rc']}")
            elif job.reason and job.reason != "None":
                details.append(job.reason)
            self._finish(task_id, state, "failed", f"{where}: {', '.join(details)}")

    def _restart(self, task_id: str, state: dict, counter: str, reason: str) -> None:
        limits = {
            "restarts": self.profile.max_restarts,
            "node_failures": self.profile.max_node_failures,
        }
        state[counter] += 1
        if state[counter] > limits[counter]:
            message = f"{reason}; giving up after {limits[counter]} restarts"
            self._finish(task_id, state, "failed", message)
            return
        log.info("%s: %s, submitting again", task_id, reason)
        state |= {"attempt": state["attempt"] + 1, "job": None}
        state |= {"submitted_at": 0, "ended_at": 0, "submit_errors": 0}
        state["collected"] = False
        self._write_spec(task_id, state)
        self._submit(task_id, state)

    def _finish(
        self, task_id: str, state: dict, status: str = "", message: str = ""
    ) -> None:
        """Without arguments: repeats an interrupted finish."""
        if state["phase"] != "finished":
            state |= {"phase": "finished", "final": [status, message]}
            self._save(task_id, state)
        status, message = state["final"]
        if status:
            self.server.set_status(task_id, status, "slurm-bridge", message)
        log.info("%s: %s %s", task_id, status or state["abort"], message)
        target = f"{self.profile.buffer}/done/{task_id}.{state['id']}"
        self.host.run(["mv", f"{self.active_dir}/{task_id}", target])

    # New tasks

    def _claim_tasks(self, active: set[str]) -> None:
        free = self.profile.max_jobs - len(active)
        if free <= 0:
            return
        queue = self.server.queue_id(self.profile.queue)
        if queue is None:
            log.warning("no queue %r in ClearML", self.profile.queue)
            return
        for task_id in self.server.queued_tasks(queue):
            if free <= 0:
                return
            if task_id in active:  # the previous run of this task is still ending
                continue
            self.lock.check()
            task = self.server.tasks([task_id]).get(task_id)
            if task is None:
                continue
            # The run directory comes first: a crash cannot lose a task taken from the queue.
            state = self._new_state(task, queue)
            self.host.mkdir(f"{self.active_dir}/{task_id}")
            self._save(task_id, state)
            try:
                free -= self._start(task, state)
            except HostUnreachable:
                raise
            except HostError:
                log.exception("%s: cannot start the task", task_id)
                free -= 1

    def _new_state(self, task: dict, queue: str) -> dict:
        return {
            "phase": "claimed",
            "id": uuid.uuid4().hex[:8],  # the same task may be queued again later
            "queue": queue,
            "project": self.server.project_name(task.get("project")),
            "job": None,
            "attempt": 1,
            "submitted_at": 0,
            "started": False,
            "abort": "",
            "submit_errors": 0,
            "restarts": 0,
            "node_failures": 0,
            "offsets": {},
            "sessions": {},
            "checkpoints": {},
        }

    def _resume_claim(self, task_id: str, state: dict) -> None:
        self._start(self.server.tasks([task_id])[task_id], state)

    def _start(self, task: dict, state: dict) -> bool:
        """Submits a claimed task. Returns False if it does not occupy a slot."""
        task_id = task["id"]
        if task_id in self.server.queued_tasks(state["queue"]):
            self.server.remove_from_queue(state["queue"], task_id)
        log.info("%s: taking %r", task_id, task["name"])
        try:
            self._write_run(task, state)
        except (TaskError, ImageError) as ex:
            self._finish(task_id, state, "failed", f"slurm-bridge: {ex}")
            return False
        except requests.RequestException as ex:
            log.warning("%s: registry unavailable, next tick retries: %s", task_id, ex)
            return True
        self._submit(task_id, state)
        return True

    def _write_run(self, task: dict, state: dict) -> None:
        run_dir = f"{self.active_dir}/{task['id']}"
        entry_point = (task.get("script") or {}).get("entry_point") or ""
        entry = self.profile.entrypoint(entry_point)
        if entry is None:
            raise TaskError(f"no entrypoint in the profile matches {entry_point!r}")
        image = ((task.get("container") or {}).get("image") or "").strip()
        if not image:
            raise TaskError("the task has no container image")
        state["base_command"] = build_command(entry, task_parameters(task))
        state["resume_args"] = entry.resume_args
        spec = {
            "task_id": task["id"],
            "image": prepare_image(self.host, self.profile, image),
            "container": {
                "workdir": entry.workdir,
                "outputs": entry.outputs,
                "args": self.profile.container_args,
                "storage_root": self.profile.storage_root,
            },
            "checkpoint_globs": entry.checkpoints,
            "poll_s": self.profile.poll_s,
            "grace_s": self.profile.grace_s,
            "relay": self.profile.relay,
            "linger_s": self.profile.linger_s,
            "lan_interface": self.profile.lan_interface,
            "login_guard": self.profile.login_guard,
        }
        self.host.write_json(f"{run_dir}/spec_base.json", spec)
        self.host.write(f"{run_dir}/runner.py", Path(runner.__file__).read_bytes())
        job = '#!/bin/sh\nexec python3 -u "$1/runner.py" "$1" "$2"\n'
        self.host.write(f"{run_dir}/job.sh", job.encode())
        self._write_spec(task["id"], state)

    def _write_spec(self, task_id: str, state: dict) -> None:
        """spec.json of the current attempt; a restarted one continues from the newest checkpoint if it can."""
        run_dir = f"{self.active_dir}/{task_id}"
        spec = json.loads(self.host.read(f"{run_dir}/spec_base.json"))
        spec["command"] = list(state["base_command"])
        newest = max(
            state["checkpoints"], key=lambda p: state["checkpoints"][p][1], default=None
        )
        if newest and state["resume_args"]:
            name = newest.rsplit("/", 1)[-1]
            spec["resume_checkpoint"] = f"{run_dir}/{newest}"
            spec["resume_size"] = state["checkpoints"][newest][0]
            args = state["resume_args"].replace(
                "{checkpoint}", f"/bridge/resume/{name}"
            )
            spec["command"] += shlex.split(args)
        elif state["attempt"] > 1:
            log.warning("%s: no checkpoint to resume, starting from scratch", task_id)
        self.host.write_json(f"{run_dir}/spec.json", spec)

    @staticmethod
    def _job_name(task_id: str, state: dict) -> str:
        return f"clearml-{task_id}-{state['id']}-{state['attempt']}"

    def _submit(self, task_id: str, state: dict) -> None:
        run_dir = f"{self.active_dir}/{task_id}"
        attempt = f"{run_dir}/attempt_{state['attempt']}"
        self.host.mkdir(attempt)
        state |= {"phase": "submitted", "submitted_at": time.time()}
        self._save(task_id, state)
        options = [
            f"--job-name={self._job_name(task_id, state)}",
            "--no-requeue",  # restarts are ours: each needs its own attempt directory
            f"--signal=B:USR1@{self.profile.grace_s + 60}",
            *self.profile.sbatch,
        ]
        script, args = f"{run_dir}/job.sh", [run_dir, str(state["attempt"])]
        if self.relay:
            spec = json.loads(self.host.read(f"{run_dir}/spec.json"))
            name = self._node_dir(task_id, state)
            content = self.relay.job_script(name, spec, state["attempt"])
            self.host.write(script, content.encode())
            args = []
            options += ["--output=/dev/null", "--chdir=/tmp"]
        else:
            options += [f"--output={attempt}/slurm.out", f"--chdir={run_dir}"]
        try:
            state["job"] = self.slurm.submit(options, script, args)
        except HostUnreachable:
            raise
        except HostError as ex:
            state["submit_errors"] += 1
            self._save(task_id, state)
            log.error("%s: %s", task_id, ex)
            if state["submit_errors"] >= SUBMIT_ERRORS:
                self._finish(task_id, state, "failed", f"slurm-bridge: {ex}")
            return
        self._save(task_id, state)
        log.info("%s: SLURM job %s", task_id, state["job"])

    def _save(self, task_id: str, state: dict) -> None:
        self.host.write_json(f"{self.active_dir}/{task_id}/bridge.json", state)


TRANSIENT_ERRORS = (HostUnreachable, ServerUnavailable, LockLost)
