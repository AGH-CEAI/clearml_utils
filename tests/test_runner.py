# Copyright (c) 2026, AGH Center of Excellence in Artificial Intelligence
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The runner is exercised as a real process; podman and loginctl are replaced by tests/stubs."""

import hashlib
import io
import json
import os
import signal
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import pytest
from slurm_bridge import runner

RUNNER = Path(runner.__file__)
STUBS = Path(__file__).parent / "stubs"


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", f"{STUBS}:{os.environ['PATH']}")
    monkeypatch.setenv("STUB_DIR", str(tmp_path))
    monkeypatch.setenv("SLURM_SCRATCH", str(tmp_path / "scratch"))
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    def start(code: str, **spec) -> tuple[subprocess.Popen, Path]:
        spec = {
            "task_id": "t1",
            "image": {"name": "x", "manifest": "0" * 64, "blobs": [], "shared": ""},
            "command": [sys.executable, "-u", "-c", code],
            "container": {"outputs": "/outputs"},
            "checkpoint_globs": ["**/*.pt"],
            "poll_s": 0.2,
            "grace_s": 5,
            **spec,
        }
        (run_dir / "spec.json").write_text(json.dumps(spec))
        proc = subprocess.Popen([sys.executable, str(RUNNER), str(run_dir), "1"])
        return proc, run_dir / "attempt_1"

    return start


def console(attempt: Path) -> str:
    lines = (attempt / "console.jsonl").read_text().splitlines()
    return "\n".join(json.loads(line)["msg"] for line in lines)


def wait_for(condition, timeout=10):
    end = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.05)


SAVE = """
import os, signal, sys, time, zipfile
def save(name):
    with zipfile.ZipFile(os.path.join(os.environ["OUT"], name), "w") as z: z.writestr("x", "1")
"""


def test_successful_run(run):
    proc, attempt = run(
        SAVE
        + "print('hello'); save('model_1.pt'); print('1%\\r100%'); print('zażółć', file=sys.stderr)"
    )
    assert proc.wait(20) == 0
    assert console(attempt).splitlines() == ["hello", "100%", "zażółć"]
    assert zipfile.is_zipfile(attempt / "checkpoints/model_1.pt")
    assert json.loads((attempt / "exit.json").read_text())["code"] == 0


def test_failed_run_reports_error_and_keeps_traceback(run):
    proc, attempt = run("raise SystemExit('boom')")
    assert proc.wait(20) == 1
    assert "boom" in console(attempt)
    assert json.loads((attempt / "exit.json").read_text())["reason"] == "error"


def test_truncated_checkpoint_is_not_published(run):
    proc, attempt = run(
        SAVE
        + "save('ok.pt'); open(os.path.join(os.environ['OUT'], 'cut.pt'), 'w').write('PK')"
    )
    assert proc.wait(20) == 0
    assert [p.name for p in (attempt / "checkpoints").iterdir()] == ["ok.pt"]


TRAP = (
    SAVE
    + """
def stop(*_): save('last.pt'); print('saved'); sys.exit(0 if len(sys.argv) > 9 else 3)
signal.signal(signal.SIGTERM, stop); print('ready')
while True: time.sleep(0.1)
"""
)


@pytest.mark.parametrize(
    ("sig", "code"),
    [
        (signal.SIGTERM, runner.EXIT_TERMINATED),
        (signal.SIGUSR1, runner.EXIT_TIME_LIMIT),
    ],
)
def test_signal_lets_training_save_a_checkpoint(run, sig, code):
    proc, attempt = run(TRAP)
    wait_for(
        lambda: (attempt / "console.jsonl").exists() and "ready" in console(attempt)
    )
    proc.send_signal(sig)
    assert proc.wait(20) == code
    assert (attempt / "checkpoints/last.pt").exists()
    assert "saved" in console(attempt)


def test_login_stops_training(run, tmp_path):
    guard = {"enabled": True, "user": "student", "seat": "seat0", "interval_s": 0.2}
    proc, attempt = run(TRAP, login_guard=guard)
    wait_for(
        lambda: (attempt / "console.jsonl").exists() and "ready" in console(attempt)
    )
    (tmp_path / "sessions").write_text(STUDENT)
    assert proc.wait(20) == runner.EXIT_LOGIN
    assert (attempt / "checkpoints/last.pt").exists()


STUDENT = "5 1100 student seat0 1234 user tty2 no -\n"


@pytest.mark.parametrize("stage", ["waiting", "pull"])
def test_login_interrupts_loading_the_image(run, tmp_path, monkeypatch, stage):
    monkeypatch.setenv("STUB_NO_IMAGE", "1")
    monkeypatch.setenv("STUB_SLOW_PULL", "1")
    monkeypatch.setenv("SLURM_CACHE", str(tmp_path / "cache"))
    layer = hashlib.sha256(b"manifest").hexdigest()
    image = {"name": "x", "manifest": layer, "shared": str(tmp_path)}
    image["blobs"] = [{"digest": layer, "size": 8, "public": ""}]
    if stage == "pull":
        (tmp_path / layer).write_bytes(b"manifest")
    guard = {"enabled": True, "user": "student", "seat": "seat0", "interval_s": 0.2}
    proc, attempt = run(
        "", image=image, login_guard=guard, relay=stage == "waiting", linger_s=0
    )
    started = attempt.parent / "needs.json", tmp_path / "pulling"
    wait_for(lambda: started[stage == "pull"].exists())
    (tmp_path / "sessions").write_text(STUDENT)
    assert proc.wait(10) == runner.EXIT_LOGIN
    assert json.loads((attempt / "exit.json").read_text())["reason"] == "login"


def test_download_stops_on_request(tmp_path, blob, monkeypatch):
    data, info = blob
    monkeypatch.setattr(runner, "open_public_blob", lambda *_: io.BytesIO(data))
    with pytest.raises(runner.Stopped):
        runner.fetch_blob(info, tmp_path, tmp_path / "shared", lambda: 85)


def test_training_that_ignores_sigterm_is_killed(run):
    code = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('ready')\nwhile True: time.sleep(1)"
    proc, attempt = run(code, grace_s=1)
    wait_for(
        lambda: (attempt / "console.jsonl").exists() and "ready" in console(attempt)
    )
    proc.send_signal(signal.SIGTERM)
    assert proc.wait(20) == runner.EXIT_TERMINATED


def test_sessions_match_ignores_lingering_and_greeter_sessions():
    # Listing taken from a classroom node with nobody logged in.
    idle = """      1 1100 student     -     1431   manager       -    no   -
      2  967 plasmalogin -     1600   manager-early -    no   -
     c1  967 plasmalogin seat0 1584   greeter       tty1 no   -"""
    assert not runner.sessions_match(idle, "student", "seat0")
    assert runner.sessions_match(
        idle + "\n 7 1100 student seat0 99 user tty2 no -", "student", "seat0"
    )


@pytest.fixture
def blob(tmp_path):
    data = os.urandom(5_000_000)
    digest = hashlib.sha256(data).hexdigest()
    return data, {"digest": digest, "size": len(data), "public": "registry/repo"}


def test_interrupted_download_is_resumed(tmp_path, blob, monkeypatch):
    """The registry closes the connection early: silently at first, then with an error."""
    data, info = blob
    offsets = []

    def open_blob(_repository, _digest, offset):
        offsets.append(offset)
        if len(offsets) == 2:
            raise OSError("connection reset")
        return io.BytesIO(data[offset : offset + 2_000_000])

    monkeypatch.setattr(runner, "open_public_blob", open_blob)
    monkeypatch.setattr(runner.time, "sleep", lambda _: None)
    runner.fetch_blob(info, tmp_path, tmp_path / "shared")
    assert (tmp_path / info["digest"]).read_bytes() == data
    assert offsets == [0, 2_000_000, 2_000_000, 4_000_000]


def test_dead_or_corrupted_download_fails(tmp_path, blob, monkeypatch):
    data, info = blob
    monkeypatch.setattr(runner.time, "sleep", lambda _: None)
    monkeypatch.setattr(runner, "open_public_blob", lambda *_: io.BytesIO(b""))
    with pytest.raises(ValueError, match="download failed"):
        runner.fetch_blob(info, tmp_path, tmp_path / "shared")
    corrupted = b"x" + data[1:]
    monkeypatch.setattr(
        runner,
        "open_public_blob",
        lambda _r, _d, offset: io.BytesIO(corrupted[offset:]),
    )
    with pytest.raises(ValueError, match="wrong checksum"):
        runner.fetch_blob(info, tmp_path, tmp_path / "shared")
    assert not (tmp_path / info["digest"]).exists()


def test_layer_is_taken_from_the_shared_disk(tmp_path, blob):
    data, info = blob
    (tmp_path / "shared").mkdir()
    (tmp_path / "shared" / info["digest"]).write_bytes(data)
    runner.fetch_blob(info | {"public": ""}, tmp_path, tmp_path / "shared")
    assert (tmp_path / info["digest"]).read_bytes() == data
