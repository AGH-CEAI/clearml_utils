# Copyright (c) 2026, AGH Center of Excellence in Artificial Intelligence
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""
Whole ticks: a queue, a stub SLURM (tests/stubs), the real runner as a process, and a fake or a real ClearML server.
"""

import json
import os
import sys
import time
import uuid
from pathlib import Path

import pytest
from fake_server import Backend
from slurm_bridge import bridge as bridge_module
from slurm_bridge import sync as sync_module
from slurm_bridge.bridge import WATCHDOG_MESSAGE, Bridge
from slurm_bridge.config import Entrypoint, Profile
from slurm_bridge.hosts import HostError, LocalHost
from slurm_bridge.server import ServerUnavailable

BACKENDS = ["fake"]
if "CLEARML_BRIDGE_TEST_API" in os.environ:
    BACKENDS.append("real")

# Helpers of the "training scripts": report() writes what the ClearML SDK writes in offline mode.
PRELUDE = """
import json, os, signal, sys, time, zipfile
from pathlib import Path
session = Path(os.environ["CLEARML_DIR"]) / "offline" / "offline-abc"
session.mkdir(parents=True, exist_ok=True)
def report(i, value):
    event = {"type": "training_stats_scalar", "task": "offline-abc", "iter": i, "metric": "loss",
             "variant": "train", "value": value, "timestamp": int(time.time() * 1000)}
    with open(session / "metrics.jsonl", "a") as f:
        f.write(json.dumps([event]) + "\\n")
def save(name):
    with zipfile.ZipFile(Path(os.environ["OUT"]) / name, "w") as z: z.writestr("x", "1")
def wait_for(name):
    while not Path(os.environ["STUB_DIR"], name).exists(): time.sleep(0.05)
"""


class Env:
    def __init__(self, tmp_path: Path, backend) -> None:
        self.tmp, self.backend = tmp_path, backend
        self.host = LocalHost()
        self.profile = Profile(
            name="stub",
            credentials="on_head",
            host="localhost",
            queue=getattr(backend, "queue_name", "slurm_8gb"),
            buffer=str(tmp_path / "buffer"),
            sbatch=[],
            entrypoints=[
                Entrypoint(
                    match="train.py",
                    command=f"{sys.executable} -u {{Args/script}}",
                    workdir="/",
                    outputs="/outputs",
                    checkpoints=["*.pt"],
                    resume_args="--resume {checkpoint}",
                )
            ],
            poll_s=1,
            grace_s=5,
            login_guard={
                "enabled": True,
                "user": "student",
                "seat": "seat0",
                "interval_s": 0.2,
            },
        )

    def enqueue(self, code: str, **fields) -> str:
        script = self.tmp / f"{uuid.uuid4().hex}.py"
        script.write_text(PRELUDE + code)
        param = {"section": "Args", "name": "script", "value": str(script)}
        fields = {
            "script": {"entry_point": "/opt/train.py"},
            "container": {"image": "reg:5000/a/b:c"},
            "hyperparams": {"Args": {"script": param}},
            **fields,
        }
        return self.backend.enqueue(**fields)

    def tick(self) -> None:
        Bridge(self.profile, self.host, self.backend.server).tick()

    def tick_until(self, condition, timeout: float = 30) -> None:
        end = time.monotonic() + timeout
        while True:
            self.tick()
            if condition():
                return
            assert time.monotonic() < end, "timed out"
            time.sleep(0.2)

    def status(self, task_id: str) -> str:
        return self.backend.task(task_id)["status"]

    def run_until(self, task_id: str, status: str) -> None:
        self.tick_until(lambda: self.status(task_id) == status)

    def touch(self, name: str) -> None:
        (self.tmp / name).touch()

    def jobs(self) -> list[Path]:
        return sorted((self.tmp / "jobs").glob("*.json"))

    def state(self, task_id: str) -> dict:
        return json.loads(
            Path(self.profile.buffer, "active", task_id, "bridge.json").read_text()
        )

    def active(self) -> list[str]:
        return os.listdir(Path(self.profile.buffer, "active"))

    def wait_console(self, task_id: str, text: str) -> None:
        self.tick_until(lambda: text in self.backend.console(task_id))


@pytest.fixture(params=[f"{b}-{m}" for b in BACKENDS for m in ("shared", "relay")])
def env(request, tmp_path, monkeypatch):
    stubs = Path(__file__).parent / "stubs"
    monkeypatch.setenv("PATH", f"{stubs}:{os.environ['PATH']}")
    monkeypatch.setenv("STUB_DIR", str(tmp_path))
    monkeypatch.setenv("SLURM_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("TMPDIR", str(tmp_path / "scratch"))
    monkeypatch.delenv("SLURM_SCRATCH", raising=False)
    monkeypatch.setattr(
        bridge_module,
        "prepare_image",
        lambda *_: {"name": "x", "manifest": "0" * 64, "blobs": [], "shared": ""},
    )
    monkeypatch.setattr(bridge_module, "NO_EXIT_GRACE_S", 1)
    server, mode = request.param.split("-")
    if server == "real":
        from real_server import RealBackend

        env = Env(tmp_path, RealBackend())
    else:
        env = Env(tmp_path, Backend())
    env.profile.relay = mode == "relay"
    return env


def test_task_from_queue_to_completed(env):
    task = env.enqueue(
        "for i in range(5): report(i, i / 2); print('step', i)\nsave('model_4.pt')"
    )
    env.run_until(task, "completed")
    assert env.backend.console(task) == [f"step {i}" for i in range(5)]
    assert env.backend.scalars(task) == {i: i / 2 for i in range(5)}
    data = env.backend.task(task)
    assert [m["name"] for m in data["models"]["output"]] == ["run - model_4"]
    assert data["hyperparams"]["properties"]["slurm_node"]["value"] == "stubnode"
    assert env.active() == []


def test_data_arrives_during_training(env):
    task = env.enqueue("report(0, 1); print('first'); wait_for('go'); print('second')")
    env.wait_console(task, "first")
    assert env.status(task) == "in_progress"
    assert env.backend.scalars(task) == {0: 1}
    env.touch("go")
    env.run_until(task, "completed")
    assert env.backend.console(task) == ["first", "second"]


def test_failure_is_reported(env):
    task = env.enqueue("raise SystemExit('boom')")
    env.run_until(task, "failed")
    assert "exit code 1" in env.backend.task(task)["status_message"]
    assert env.backend.console(task) == ["boom"]


def test_abort_in_clearml_cancels_the_job(env):
    task = env.enqueue(
        "def stop(*_): save('model_1.pt'); sys.exit(1)\n"
        "signal.signal(signal.SIGTERM, stop); print('ready')\nwhile True: time.sleep(0.1)"
    )
    env.wait_console(task, "ready")
    env.backend.stop(task, "Stopped by somebody")
    env.tick_until(lambda: env.active() == [])
    assert env.status(task) == "stopped"
    assert (env.tmp / "jobs/100.forced").read_text() == "CANCELLED"
    # The checkpoint saved on the way out is not lost.
    assert len(env.backend.task(task)["models"]["output"]) == 1


def test_server_watchdog_is_not_an_abort(env):
    task = env.enqueue("print('ready'); wait_for('go'); print('end')")
    env.wait_console(task, "ready")
    env.backend.stop(task, WATCHDOG_MESSAGE)
    env.tick()
    assert env.status(task) == "in_progress"
    env.touch("go")
    env.run_until(task, "completed")
    assert env.backend.console(task) == ["ready", "end"]


LOGIN = """
def stop(*_): save('model_7.pt'); sys.exit(1)
signal.signal(signal.SIGTERM, stop)
print('args', len(sys.argv) - 1, Path(sys.argv[-1]).name)
if len(sys.argv) == 1:
    while True: time.sleep(0.1)
"""


def test_login_interrupts_and_resumes_from_checkpoint(env):
    task = env.enqueue(LOGIN)
    env.wait_console(task, f"args 0 {next(env.tmp.glob('*.py')).name}")
    sessions = env.tmp / "sessions"
    sessions.write_text("5 1100 student seat0 1 user tty2 no -\n")
    env.tick_until(lambda: (env.tmp / "jobs/100.rc").exists())
    assert (env.tmp / "jobs/100.rc").read_text().strip() == "85"
    sessions.unlink()
    env.run_until(task, "completed")
    assert env.backend.console(task)[-1] == "args 2 model_7.pt"
    assert len(env.jobs()) == 2


def test_lost_node_restarts_a_limited_number_of_times(env):
    env.profile.max_node_failures = 1
    task = env.enqueue("print('ready'); time.sleep(60)")
    for job in ("100", "101"):
        env.tick_until(lambda job=job: (env.tmp / f"jobs/{job}.json").exists())
        pid = json.loads((env.tmp / f"jobs/{job}.json").read_text())["pid"]
        time.sleep(1)
        os.killpg(pid, 9)
        (env.tmp / f"jobs/{job}.forced").write_text("NODE_FAIL")
    env.run_until(task, "failed")
    assert "NODE_FAIL" in env.backend.task(task)["status_message"]
    assert len(env.jobs()) == 2
    os.system(f"pkill -9 -f {next(env.tmp.glob('*.py'))}")


def test_server_outage_loses_nothing(env, monkeypatch):
    task = env.enqueue(
        "print('a'); report(0, 1); wait_for('go'); print('b'); report(1, 2)"
    )
    env.wait_console(task, "a")
    with monkeypatch.context() as patch:
        env.backend.down(patch)
        env.touch("go")
        for _ in range(3):
            with pytest.raises(ServerUnavailable):
                env.tick()
            time.sleep(0.5)
    env.run_until(task, "completed")
    assert env.backend.console(task) == ["a", "b"]
    assert env.backend.scalars(task) == {0: 1, 1: 2}


@pytest.mark.parametrize("sent", [True, False])
def test_crash_while_sending_console_does_not_duplicate(env, monkeypatch, sent):
    """The tick dies right after (or right before) the server stored a batch."""
    task = env.enqueue("print('one'); print('two')\ntime.sleep(1.2); print('three')")
    original = sync_module.RunSync._send_console

    def crash(self, records):
        if sent:
            original(self, records)
        raise KeyboardInterrupt

    env.tick()
    with monkeypatch.context() as patch:
        patch.setattr(sync_module.RunSync, "_send_console", crash)
        with pytest.raises(KeyboardInterrupt):
            env.tick_until(lambda: False)
    assert env.state(task)["in_flight"]
    env.run_until(task, "completed")
    assert env.backend.console(task) == ["one", "two", "three"]


def test_unfinished_and_damaged_lines(env):
    task = env.enqueue(
        "report(0, 1)\nf = open(session / 'metrics.jsonl', 'a')\n"
        "f.write('[{\"broken\\n'); f.flush(); report(1, 2)\n"
        "f.write('[{\"type\": \"training_st'); f.flush(); print('half'); wait_for('go')"
    )
    env.wait_console(task, "half")
    env.tick()
    assert env.backend.scalars(task) == {0: 1, 1: 2}
    env.touch("go")
    env.run_until(task, "completed")


def test_long_line_does_not_stall(env, monkeypatch):
    monkeypatch.setattr(sync_module, "CHUNK", 64)
    task = env.enqueue("print('x' * 5000)\nfor i in range(20): report(i, i)")
    env.run_until(task, "completed")
    assert env.backend.console(task) == ["x" * 5000]
    assert len(env.backend.scalars(task)) == 20


def test_crash_between_sbatch_and_saving_the_job(env, monkeypatch):
    task = env.enqueue("print('once'); wait_for('go')")
    submit = bridge_module.Slurm.submit

    def crash(self, *args):
        submit(self, *args)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(bridge_module.Slurm, "submit", crash)
        with pytest.raises(KeyboardInterrupt):
            env.tick()
    env.touch("go")
    env.run_until(task, "completed")
    assert len(env.jobs()) == 1
    assert env.backend.console(task) == ["once"]


def test_crash_after_removing_from_the_queue(env, monkeypatch):
    task = env.enqueue("print('ok')")
    with monkeypatch.context() as patch:
        patch.setattr(Bridge, "_write_run", lambda *_: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            env.tick()
    env.run_until(task, "completed")


def test_task_queued_again_after_it_finished(env):
    task = env.enqueue("print('run')")
    env.run_until(task, "completed")
    env.backend.requeue(task)
    env.run_until(task, "completed")
    assert len(env.jobs()) == 2
    assert len(os.listdir(Path(env.profile.buffer, "done"))) == 2


def test_task_reset_and_queued_again_while_running(env):
    task = env.enqueue(
        "print('ready')\nif not Path(os.environ['STUB_DIR'], 'go').exists(): time.sleep(60)"
    )
    env.wait_console(task, "ready")
    env.touch("go")
    env.backend.requeue(task)
    env.run_until(task, "completed")
    assert len(env.jobs()) == 2


def test_limit_of_jobs(env):
    first = env.enqueue("wait_for('go')")
    second = env.enqueue("print('second')")
    for _ in range(3):
        env.tick()
    assert len(env.jobs()) == 1
    env.touch("go")
    env.run_until(second, "completed")
    assert env.status(first) == "completed"


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"container": {}}, "no container image"),
        ({"script": {"entry_point": "other.py"}}, "no entrypoint"),
        ({"hyperparams": {}}, "no parameter"),
    ],
)
def test_unsupported_task_fails_with_a_reason(env, fields, message):
    task = env.enqueue("", **fields)
    env.tick()
    assert env.status(task) == "failed"
    assert message in env.backend.task(task)["status_message"]
    assert env.active() == []


def test_permanent_sbatch_error(env, monkeypatch):
    monkeypatch.setenv("STUB_SBATCH_ERROR", "1")
    task = env.enqueue("")
    env.run_until(task, "failed")
    assert "invalid option" in env.backend.task(task)["status_message"]


def test_waits_until_the_shared_disk_shows_everything(env, monkeypatch):
    """The head sees exit.json, but an old size of the console log."""
    task = env.enqueue("print('data')")
    env.tick()
    time.sleep(2)
    snapshot = LocalHost.snapshot

    def stale(self, buffer):
        runs = snapshot(self, buffer)
        for run in runs.values():
            for attempt in run["attempts"].values():
                attempt["console"] = {"console.jsonl": [0, 0]}
        return runs

    with monkeypatch.context() as patch:
        patch.setattr(LocalHost, "snapshot", stale)
        env.tick()
        env.tick()
    assert env.status(task) == "in_progress"
    env.run_until(task, "completed")
    assert env.backend.console(task) == ["data"]


def test_second_tick_does_nothing(env):
    env.enqueue("")
    env.host.mkdir(env.profile.buffer)
    first = Bridge(env.profile, env.host, env.backend.server)
    with first.lock.held() as acquired:
        assert acquired
        assert not Bridge(env.profile, env.host, env.backend.server).tick()
    assert env.jobs() == []


def test_abandoned_lock_expires(env):
    Path(env.profile.buffer, "tick.lock").mkdir(parents=True)
    owner = Path(env.profile.buffer, "tick.lock/owner")
    owner.write_text("dead")
    assert not Bridge(env.profile, env.host, env.backend.server).tick()
    os.utime(owner, (0, 0))
    assert Bridge(env.profile, env.host, env.backend.server).tick()


def test_one_broken_run_does_not_block_others(env, monkeypatch):
    env.profile.max_jobs = 2
    bad, good = env.enqueue("wait_for('go')"), env.enqueue("print('fine')")
    sync = Bridge._sync

    def broken(self, task, *args):
        if task["id"] == bad:
            raise HostError("disk error")
        sync(self, task, *args)

    monkeypatch.setattr(Bridge, "_sync", broken)
    env.run_until(good, "completed")
    env.touch("go")
