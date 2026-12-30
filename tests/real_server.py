# Copyright (c) 2026, AGH Center of Excellence in Artificial Intelligence
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The same scenarios against a real, disposable ClearML server: set CLEARML_BRIDGE_TEST_API (and _FILES)."""

import os
import time
import uuid

from slurm_bridge.server import ClearMLServer

# Public default credentials of a fresh open-source server; they do not work on a configured one.
KEY = "EGRTCO8JMSIGI6S39GTP43NFWXDQOW"
SECRET = "LPEJbGJ6bK4tujQcmrD3i1dbMBDdwUwelVa-LG0K0FFmY9bzH_H0Sw"


class RealBackend:
    def __init__(self) -> None:
        self.server = ClearMLServer(
            os.environ["CLEARML_BRIDGE_TEST_API"],
            os.environ["CLEARML_BRIDGE_TEST_FILES"],
            os.environ.get("CLEARML_BRIDGE_TEST_KEY", KEY),
            os.environ.get("CLEARML_BRIDGE_TEST_SECRET", SECRET),
        )
        self.queue_name = f"bridge-test-{uuid.uuid4().hex[:8]}"
        self.queue = self.server.call("queues.create", name=self.queue_name)["id"]

    def enqueue(self, **fields) -> str:
        project = self.server.call(
            "projects.create", name=f"bridge-{uuid.uuid4().hex[:6]}/tests"
        )
        task_id = self.server.call(
            "tasks.create",
            name="run",
            type="training",
            project=project["id"],
            **fields,
        )["id"]
        self.requeue(task_id)
        return task_id

    def requeue(self, task_id: str) -> None:
        if self.task(task_id)["status"] != "created":
            self.server.call("tasks.reset", task=task_id, force=True)
        self.server.call("tasks.enqueue", task=task_id, queue=self.queue)

    def task(self, task_id: str) -> dict:
        return self.server.tasks([task_id])[task_id]

    def stop(self, task_id: str, message: str) -> None:
        self.server.set_status(task_id, "stopped", "", message)

    def console(self, task_id: str) -> list[str]:
        time.sleep(1.5)  # index refresh
        events = self.server.last_log_events(task_id, 5000)
        return "\n".join(
            e["msg"] for e in sorted(events, key=lambda e: e["timestamp"])
        ).splitlines()

    def scalars(self, task_id: str) -> dict[int, float]:
        time.sleep(1.5)
        data = self.server.call("events.scalar_metrics_iter_histogram", task=task_id)
        series = data.get("loss", {}).get("train", {"x": [], "y": []})
        return dict(zip(series["x"], series["y"], strict=True))

    def down(self, monkeypatch) -> None:
        monkeypatch.setattr(self.server, "api", "http://127.0.0.1:9")
