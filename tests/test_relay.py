# Copyright (c) 2026, AGH Center of Excellence in Artificial Intelligence
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: F811
"""Cases that exist only without a shared disk; the common scenarios of test_bridge.py run in both modes."""

import hashlib
import io
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from slurm_bridge import runner
from slurm_bridge.relay import Relay, plan_layers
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
    relay = Relay(env.profile, env.host)
    relay.exchange("r", 1, str(env.tmp / "mirror"), job="1")
    relay.distribute()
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
        needs[name] |= {"target": str(run / "x"), "sha256": ""}
        (run / "needs.json").write_text(json.dumps({"needs": [needs[name]]}))
        (env.tmp / f"mirror_{name}").mkdir()
    start = time.monotonic()
    for name in ("a", "b"):
        relay.exchange(name, 1, str(env.tmp / f"mirror_{name}"), job="1")
    relay.distribute()
    assert 5 < time.monotonic() - start < 11


# Layers copied between nodes


def layer(data: bytes, public: str = "") -> dict:
    digest = hashlib.sha256(data).hexdigest()
    return {"digest": digest, "size": len(data), "public": public}


class Node:
    """The fetching part of a runner, with its own cache."""

    def __init__(self, path: Path) -> None:
        self.run, self.cache = path / "run", path / "cache"
        self.run.mkdir(parents=True)
        self.cache.mkdir()
        self.stop, self.error = 0, None

    def start(self, *blobs: dict) -> None:
        def work() -> None:
            try:
                fetcher = runner.LayerFetcher(
                    self.run, self.cache, True, lambda: self.stop
                )
                fetcher.fetch(list(blobs), "/head")
            except Exception as ex:  # noqa: BLE001
                self.error = ex

        self.thread = threading.Thread(target=work, daemon=True)
        self.thread.start()

    def plan(self, **peers: list[str]) -> None:
        runner.write_json(self.run / "lan.json", {"share": None, "peers": peers})

    def finish(self) -> None:
        self.thread.join(20)
        assert not self.thread.is_alive()


@pytest.fixture
def serve():
    servers = []

    def start(cache: Path) -> str:
        servers.append(runner.LayerServer("127.0.0.1", 0, "secret", cache))
        return f"http://127.0.0.1:{servers[-1]._server.server_port}/secret"

    yield start
    for server in servers:
        server.close()


def test_layer_is_forwarded_while_it_arrives(tmp_path, serve):
    data = os.urandom(5_000_000)
    blob = layer(data)
    first, second, third = (Node(tmp_path / n) for n in "abc")
    first.plan()
    second.plan(**{blob["digest"]: [serve(first.cache)]})
    third.plan(**{blob["digest"]: [serve(second.cache)]})
    for node in (first, second, third):
        node.start(blob)
    part = first.cache / f"{blob['digest']}.part"
    received = third.cache / f"{blob['digest']}.part"
    for end in (2_000_000, 5_000_000):
        with open(part, "ab") as f:
            f.write(data[part.stat().st_size : end])
        limit = time.monotonic() + 10
        while received.exists() and received.stat().st_size < end:
            assert time.monotonic() < limit
            time.sleep(0.05)
    for node in (first, second, third):
        node.finish()
        assert node.error is None
        assert (node.cache / blob["digest"]).read_bytes() == data
        assert not (node.run / "needs.json").exists()


def test_transfer_continues_from_another_node(tmp_path, serve):
    data = os.urandom(3_000_000)
    blob = layer(data)
    half, full, node = (Node(tmp_path / n) for n in "abc")
    (half.cache / f"{blob['digest']}.part").write_bytes(data[:1_000_000])
    (full.cache / blob["digest"]).write_bytes(data)
    node.plan(**{blob["digest"]: ["http://127.0.0.1:1/x", serve(half.cache)]})
    node.start(blob)
    time.sleep(2)
    assert not (node.cache / blob["digest"]).exists()
    node.plan(**{blob["digest"]: [serve(full.cache)]})
    node.finish()
    assert (node.cache / blob["digest"]).read_bytes() == data


def test_layer_changed_by_another_node_is_refused(tmp_path, serve):
    blob = layer(b"good")
    bad, node = Node(tmp_path / "a"), Node(tmp_path / "b")
    (bad.cache / blob["digest"]).write_bytes(b"evil")
    node.plan(**{blob["digest"]: [serve(bad.cache)]})
    node.start(blob)
    node.finish()
    assert "checksum" in str(node.error)
    assert list(node.cache.iterdir()) == []


def test_silent_nodes_are_given_up(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "PEER_TIMEOUT_S", 1)
    data = b"from the internet"
    blob = layer(data, public="ghcr.io/a/b")
    monkeypatch.setattr(
        runner, "open_public_blob", lambda _r, _d, offset: io.BytesIO(data[offset:])
    )
    node = Node(tmp_path)
    node.plan(**{blob["digest"]: ["http://127.0.0.1:1/x"]})
    node.start(blob)
    node.finish()
    assert (node.cache / blob["digest"]).read_bytes() == data
    assert (node.run / "lan_failed").exists()


def test_server_gives_only_layers_and_only_with_the_token(tmp_path, serve):
    blob = layer(b"x")
    (tmp_path / blob["digest"]).write_bytes(b"x")
    (tmp_path / "other").write_bytes(b"secret")
    url = serve(tmp_path)
    assert urllib.request.urlopen(f"{url}/{blob['digest']}/0").read() == b"x"
    wrong = url.replace("secret", "guess")
    for bad in (
        f"{wrong}/{blob['digest']}/0",
        f"{url}/other/0",
        f"{url}/",
        f"{url}/..",
    ):
        with pytest.raises(urllib.error.HTTPError, match="404"):
            urllib.request.urlopen(bad)


def test_bridge_does_not_write_into_a_file_that_changed(tmp_path):
    part = tmp_path / "x.part"
    part.write_bytes(b"12345")
    cmd = [sys.executable, runner.__file__, "--append", str(part)]
    assert subprocess.run([*cmd, "3"], input=b"45", check=False).returncode
    assert part.read_bytes() == b"12345"
    assert subprocess.run([*cmd, "5"], input=b"67", check=False).returncode == 0
    assert part.read_bytes() == b"1234567"


def run(name: str, speed: int = 1000, **needs: int) -> dict:
    return {"name": name, "speed": speed, "needs": needs}


def test_plan_sends_a_new_layer_once():
    waiting = [run("slow", 100, x=0), run("b", x=0), run("c", x=0)]
    peers, leaders = plan_layers(waiting, {}, {})
    assert leaders == {"x": "b"}
    assert peers == {"slow": {"x": ["b"]}, "b": {}, "c": {"x": ["b"]}}
    # The leader does not change while it waits, and is replaced by the most advanced node.
    waiting = [run("slow", 100, x=5), run("b", x=5), run("c", x=4)]
    assert plan_layers(waiting, {}, leaders)[1] == {"x": "b"}
    waiting = [run("c", x=4), run("slow", 100, x=5)]
    assert plan_layers(waiting, {}, leaders)[1] == {"x": "slow"}


def test_plan_prefers_complete_layers():
    peers, leaders = plan_layers(
        [run("a", x=1, y=0), run("b", x=0)], {"x": ["n1", "n2"]}, {"x": "a"}
    )
    assert peers == {"a": {"x": ["n1", "n2"]}, "b": {"x": ["n2", "n1"]}}
    assert leaders == {"y": "a"}


@pytest.fixture
def lan_env(relay_env):
    env = relay_env
    env.profile.lan_interface = "lo"
    (env.tmp / "jobs").mkdir(exist_ok=True)
    return env


def fake_run(env, name: str) -> Path:
    path = env.tmp / "cache/bridge/runs" / name
    (path / "attempt_1").mkdir(parents=True)
    (path / "runner.py").write_bytes(Path(runner.__file__).read_bytes())
    (path / "spec.json").write_text(json.dumps({"lan_interface": "lo"}))
    (env.tmp / f"mirror_{name}").mkdir()
    return path


def test_idle_node_shares_its_layers_through_a_small_job(lan_env):
    env, data = lan_env, os.urandom(2_000_000)
    blob = layer(data)
    path = fake_run(env, "r")
    cache = env.tmp / "cache/bridge/blobs/sha256"
    cache.mkdir(parents=True, exist_ok=True)
    env.host.mkdir(env.profile.buffer)
    known = {"ip": "127.0.0.1", "speed": 1000, "blobs": [blob["digest"]]}
    env.host.write_json(
        f"{env.profile.buffer}/lan.json",
        {"nodes": {"idle": known | {"seen": time.time()}}},
    )
    target = Node(env.tmp / "target")
    target.run = path
    target.start(blob)
    time.sleep(0.5)
    relay = Relay(env.profile, env.host)
    try:
        relay.exchange("r", 1, str(env.tmp / "mirror_r"), job="1", node="target")
        # All stub nodes have the same cache; the target must not see the layer in it.
        (cache / blob["digest"]).write_bytes(data)
        relay.distribute()
        relay.distribute()  # uses the same job
        target.finish()
        assert (target.cache / blob["digest"]).read_bytes() == data
        jobs = [json.loads(p.read_text()) for p in env.jobs()]
        assert [j["name"] for j in jobs] == ["clearml-share"]
        assert "--nodelist=idle" in jobs[0]["options"]
    finally:
        os.system("pkill -f -- '--share lo'")


def test_running_job_opens_its_port_only_on_request(tmp_path, monkeypatch):
    monkeypatch.setenv("SLURM_CACHE", str(tmp_path))
    monkeypatch.setattr(runner, "SHARE_TTL_S", 3)
    cache = runner.layer_cache()
    cache.mkdir(parents=True)
    blob = layer(b"data")
    (cache / blob["digest"]).write_bytes(b"data")
    spec = {"task_id": "t", "container": {}, "relay": True, "lan_interface": "lo"}
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    worker = runner.Runner(tmp_path, 1)
    threading.Thread(target=worker.share_layers, daemon=True).start()
    share = Relay._new_share()
    url = f"http://127.0.0.1:{share['port']}/{share['token']}/{blob['digest']}/0"
    with pytest.raises(urllib.error.URLError):
        urllib.request.urlopen(url)
    runner.write_json(tmp_path / "lan.json", {"share": share, "peers": {}})
    time.sleep(1.5)
    assert urllib.request.urlopen(url).read() == b"data"
    time.sleep(3.5)
    with pytest.raises(urllib.error.URLError):
        urllib.request.urlopen(url)
