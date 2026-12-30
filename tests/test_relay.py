# Copyright (c) 2026, AGH Center of Excellence in Artificial Intelligence
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: F811
"""Cases that exist only without a shared disk; the common scenarios of test_bridge.py run in both modes."""

import hashlib
import json
import os
import threading
import time
from pathlib import Path

import pytest
from slurm_bridge import runner
from slurm_bridge.relay import Relay
from test_bridge import env  # noqa: F401  (fixture)


@pytest.fixture
def relay_env(env):
    if not env.profile.relay:
        pytest.skip("shared disk")
    return env


def finish_job(env, job="100") -> None:
    end = time.monotonic() + 15
    while not (env.tmp / f"jobs/{job}.rc").exists():
        assert time.monotonic() < end
        time.sleep(0.1)


def test_data_is_recovered_when_the_job_did_not_wait(relay_env):
    env = relay_env
    env.profile.linger_s = 0
    task = env.enqueue("print('late'); report(0, 1); save('model_1.pt')")
    env.tick()
    finish_job(env)
    (env.tmp / "node_down").touch()
    env.tick()
    assert env.status(task) == "in_progress"
    (env.tmp / "node_down").unlink()
    env.run_until(task, "completed")
    assert env.backend.console(task) == ["late"]
    assert len(env.backend.task(task)["models"]["output"]) == 1
    assert os.listdir(env.tmp / "cache/bridge/runs") == []


def test_data_is_recovered_after_the_runner_was_killed(relay_env):
    env = relay_env
    task = env.enqueue("print('before'); report(0, 1); time.sleep(3); wait_for('x')")
    env.tick()
    time.sleep(3)
    pid = json.loads((env.tmp / "jobs/100.json").read_text())["pid"]
    os.system(f"pkill -9 -P {pid}")
    env.run_until(task, "failed")
    assert env.backend.console(task) == ["before"]
    assert env.backend.scalars(task) == {0: 1}
    os.system(f"pkill -9 -f {next(env.tmp.glob('*.py'))}")


def test_finished_job_leaves_soon_after_collection(relay_env):
    env = relay_env
    task = env.enqueue("print('x')")
    env.run_until(task, "completed")
    finish_job(env)


def test_file_is_sent_to_the_node_in_pieces(relay_env, monkeypatch):
    env = relay_env
    data = os.urandom(3_000_000)
    (env.tmp / "head").mkdir()
    source = env.tmp / "head/blob"
    source.write_bytes(data)
    run = env.tmp / "cache/bridge/runs/r"
    (run / "attempt_1").mkdir(parents=True)
    (run / "runner.py").write_bytes(Path(runner.__file__).read_bytes())
    target = run / "blob"
    # An earlier, interrupted transfer.
    (run / "blob.part").write_bytes(data[:1_234_567])
    need = {"source": str(source), "target": str(target), "part": f"{target}.part"}
    need |= {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    waiting = threading.Thread(
        target=runner.wait_for_file, args=(need, run / "needs.json", lambda: False)
    )
    waiting.start()
    time.sleep(0.5)
    (env.tmp / "jobs").mkdir(exist_ok=True)
    (env.tmp / "mirror").mkdir()
    Relay(env.profile, env.host).exchange("r", 1, str(env.tmp / "mirror"), job="1")
    waiting.join(10)
    assert target.read_bytes() == data
    assert not (run / "needs.json").exists()


def test_damaged_file_is_refused(tmp_path):
    part = tmp_path / "f.part"
    part.write_bytes(b"abc")
    need = {"source": "", "target": str(tmp_path / "f"), "part": str(part)}
    need |= {"size": 3, "sha256": "0" * 64}
    with pytest.raises(ValueError, match="checksum"):
        runner.wait_for_file(need, tmp_path / "needs.json", lambda: False)
    assert not part.exists()


def test_abort_keeps_the_last_checkpoint(relay_env):
    env = relay_env
    env.profile.linger_s = 0
    task = env.enqueue(
        "def stop(*_): save('model_9.pt'); sys.exit(1)\n"
        "signal.signal(signal.SIGTERM, stop); print('ready')\nwhile True: time.sleep(0.1)"
    )
    env.wait_console(task, "ready")
    env.backend.stop(task, "Stopped by somebody")
    env.tick_until(lambda: env.active() == [])
    assert len(env.backend.task(task)["models"]["output"]) == 1


def test_nodes_share_the_time_for_sending(relay_env, monkeypatch):
    env = relay_env
    monkeypatch.setenv("STUB_SLOW_SEND", "1")
    env.profile.push_budget_s = 6
    relay, needs = Relay(env.profile, env.host), {}
    (env.tmp / "jobs").mkdir(exist_ok=True)
    source = env.tmp / "layer"
    source.write_bytes(b"123456789")
    for name in ("a", "b"):
        run = env.tmp / "cache/bridge/runs" / name
        (run / "attempt_1").mkdir(parents=True)
        (run / "runner.py").write_bytes(Path(runner.__file__).read_bytes())
        needs[name] = {"source": str(source), "part": str(run / "x.part"), "size": 9}
        (run / "needs.json").write_text(json.dumps({"needs": [needs[name]]}))
        (env.tmp / f"mirror_{name}").mkdir()
    start = time.monotonic()
    for name in ("a", "b"):
        relay.exchange(name, 1, str(env.tmp / f"mirror_{name}"), job="1")
    assert 5 < time.monotonic() - start < 11
