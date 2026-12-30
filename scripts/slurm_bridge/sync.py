# Copyright (c) 2026, AGH Center of Excellence in Artificial Intelligence
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""
Sends what a run left in the buffer to its ClearML task, exactly once.

Scalars, plots and debug samples have server-side IDs derived from (task, metric, variant, iteration), so sending them
twice is harmless and the offset is simply saved after the server confirmed a batch. Console records get random IDs.
For them the bridge saves the range it is about to send first; if that range is still marked as "in flight" at the next
start, the server is asked which of its records it already has.
"""

import json
import logging
import tempfile
import time
from collections.abc import Callable
from pathlib import Path, PurePosixPath

from slurm_bridge.hosts import Host
from slurm_bridge.server import ClearMLServer

log = logging.getLogger(__name__)

CHUNK = 4 << 20
MAX_LINE = 64 << 20
MAX_EVENTS = 1000


def complete_lines(host: Host, path: str, offset: int, size: int) -> bytes:
    """Whole lines starting at ``offset``, at most about CHUNK bytes; empty when no line is complete yet."""
    limit = CHUNK
    while True:
        data = host.read(path, offset, min(limit, size - offset))
        end = data.rfind(b"\n") + 1
        if end or len(data) < limit or limit >= MAX_LINE:
            return data[:end]
        limit *= 4


def parse_lines(data: bytes, path: str) -> list:
    """JSON values of the lines; a line damaged by a crash of the node is reported and skipped."""
    values = []
    for line in data.splitlines():
        try:
            values.append(json.loads(line))
        except ValueError:
            log.warning("%s: skipping a damaged line (%d bytes)", path, len(line))
    return values


class RunSync:
    """Synchronizes one run. ``state`` is the persistent part of the run, ``save`` stores it on the head."""

    def __init__(
        self,
        host: Host,
        server: ClearMLServer,
        run_dir: str,
        task: dict,
        project: str,
        state: dict,
        save: Callable[[], None],
        worker: str,
    ) -> None:
        self.host, self.server, self.run_dir = host, server, run_dir
        self.task, self.project = task, project
        self.state, self.save, self.worker = state, save, worker
        # Folder used by the ClearML SDK: <project>/<task name>.<task id>
        self.remote = f"{project}/{task['name'].replace('/', '_')}.{task['id']}"

    def sync(self, attempts: dict[str, dict]) -> None:
        for number in sorted(attempts, key=int):
            files, base = attempts[number], f"attempt_{number}"
            for path, (size, _) in sorted(files["console"].items()):
                self._console(f"{base}/{path}", size)
            for path, (size, _) in sorted(files["metrics"].items()):
                self._metrics(f"{base}/{path}", size)
            for path, (_, mtime) in sorted(files["sessions"].items()):
                self._session(f"{base}/{path}", mtime)
            by_time = sorted(files["checkpoints"].items(), key=lambda c: c[1][1])
            for path, signature in by_time:
                self._checkpoint(f"{base}/{path}", signature)

    # Metrics

    def _metrics(self, path: str, size: int) -> None:
        offsets = self.state["offsets"]
        while offsets.get(path, 0) < size:
            offset = offsets.get(path, 0)
            data = complete_lines(self.host, f"{self.run_dir}/{path}", offset, size)
            if not data:
                return
            events = []
            for batch in parse_lines(data, path):
                events += [e for r in batch if (e := self._event(r, path))]
            for i in range(0, len(events), MAX_EVENTS):
                self.server.send_events(events[i : i + MAX_EVENTS])
            offsets[path] = offset + len(data)
            self.save()

    def _event(self, event: dict, path: str) -> dict | None:
        if event.get("model_event"):  # refers to a model that exists only offline
            return None
        offline_id = event["task"]
        event |= {"task": self.task["id"], "worker": self.worker}
        if event.get("key") and event.get("url"):  # debug sample stored as a file
            session = str(PurePosixPath(path).parent)
            local = f"{self.run_dir}/{session}/data/{event['key']}"
            key = event["key"].replace(f".{offline_id}/", f".{self.task['id']}/", 1)
            if not self.host.exists(local):
                log.warning("%s: missing debug sample %s", path, event["key"])
                return None
            event |= {"key": key, "url": self._upload(local, key)}
        return event

    # Console

    def _console(self, path: str, size: int) -> None:
        offsets = self.state["offsets"]
        self._resolve_in_flight(path)
        while offsets.get(path, 0) < size:
            offset = offsets.get(path, 0)
            data = complete_lines(self.host, f"{self.run_dir}/{path}", offset, size)
            if not data:
                return
            records = parse_lines(data, path)
            self.state["in_flight"] = {"path": path, "end": offset + len(data)}
            self.save()
            self._send_console(records)
            self._console_done()

    def _console_done(self) -> None:
        in_flight = self.state.pop("in_flight")
        self.state["offsets"][in_flight["path"]] = in_flight["end"]
        self.save()

    def _resolve_in_flight(self, path: str) -> None:
        in_flight = self.state.get("in_flight")
        if not in_flight or in_flight["path"] != path:
            return
        offset = self.state["offsets"].get(path, 0)
        length = in_flight["end"] - offset
        data = self.host.read(f"{self.run_dir}/{path}", offset, length)
        records = parse_lines(data, path)
        time.sleep(
            2
        )  # the server's index becomes searchable after a refresh (1 s by default)
        stored = {
            (e.get("timestamp"), e.get("msg"))
            for e in self.server.last_log_events(self.task["id"], len(records) + 100)
        }
        missing = [r for r in records if (r["ts"], r["msg"]) not in stored]
        log.info(
            "%s: interrupted batch, %d of %d records missing on the server",
            path,
            len(missing),
            len(records),
        )
        self._send_console(missing)
        self._console_done()

    def _send_console(self, records: list[dict]) -> None:
        events = [
            {
                "type": "log",
                "task": self.task["id"],
                "timestamp": r["ts"],
                "level": "info",
                "worker": self.worker,
                "msg": r["msg"],
            }
            for r in records
        ]
        for i in range(0, len(events), MAX_EVENTS):
            self.server.send_events(events[i : i + MAX_EVENTS])

    # Configuration connected by the training script

    def _session(self, path: str, mtime: int) -> None:
        if self.state["sessions"].get(path) == mtime:
            return
        try:
            session = json.loads(self.host.read(f"{self.run_dir}/{path}"))
        except ValueError:  # being rewritten by the training; the next tick gets it
            return
        configuration = session.get("configuration") or {}
        if configuration:
            items = [
                {k: v for k, v in item.items() if v is not None}
                for item in configuration.values()
            ]
            self.server.call(
                "tasks.edit_configuration",
                task=self.task["id"],
                configuration=items,
                force=True,
            )
        self.state["sessions"][path] = mtime
        self.save()

    # Files

    def _upload(self, path: str, remote: str) -> str:
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp) / PurePosixPath(path).name
            self.host.fetch(path, local)
            return self.server.upload(local, remote)

    def _checkpoint(self, path: str, signature: list[int]) -> None:
        if self.state["checkpoints"].get(path) == signature:
            return
        file = PurePosixPath(path)
        name = f"{self.task['name']} - {file.stem}"
        url = self._upload(
            f"{self.run_dir}/{path}", f"{self.remote}/models/{file.name}"
        )
        digits = file.stem.rsplit("_", 1)[-1]
        iteration = int(digits) if digits.isdigit() else None
        self.server.add_output_model(self.task, name, url, iteration)
        log.info("%s: uploaded %s", self.task["id"], file.name)
        self.state["checkpoints"][path] = signature
        self.save()
