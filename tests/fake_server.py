# Copyright (c) 2026, AGH Center of Excellence in Artificial Intelligence
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""In-memory stand-in for the parts of the ClearML API the bridge uses, with the server's own rules for event IDs."""

import copy
import json
import uuid

from slurm_bridge.server import ClearMLServer, ServerUnavailable


class FakeServer(ClearMLServer):
    def __init__(self) -> None:
        super().__init__("http://fake", "http://fake-files", "k", "s")
        self._token = "t"
        self.db: dict[str, dict] = {}
        self.queue: list[str] = []
        self.logs: list[dict] = []
        self.metrics: dict[tuple, dict] = {}
        self.files_store: dict[str, bytes] = {}

    def _post(self, endpoint: str, body: str, content_type: str) -> dict:
        if endpoint == "events.add_batch":
            return self._add_events([json.loads(line) for line in body.splitlines()])
        name = endpoint.replace(".", "_")
        return copy.deepcopy(getattr(self, f"_{name}")(**json.loads(body)))

    def _add_events(self, events: list[dict]) -> dict:
        for e in events:
            assert e["task"] in self.db, "event for an unknown task"
            if e["type"] == "log":
                self.logs.append(e)
            else:
                key = tuple(e.get(k) for k in ("task", "iter", "metric", "variant"))
                self.metrics[key] = e
        return {"added": len(events), "errors": 0}

    def upload(self, path, remote_path):
        self.files_store[remote_path] = path.read_bytes()
        return f"{self.files}/{remote_path}"

    def create(self, **fields) -> str:
        task_id = uuid.uuid4().hex
        self.db[task_id] = {"id": task_id, "status": "created", **fields}
        return task_id

    # Endpoints

    def _tasks_get_all(self, id, **_):
        return {"tasks": [self.db[i] for i in id if i in self.db]}

    def _projects_get_by_id(self, project):
        return {"project": {"name": project}}

    def _status(self, task, status, status_reason="", status_message="", **_):
        self.db[task] |= {
            "status": status,
            "status_reason": status_reason,
            "status_message": status_message,
        }
        return {}

    def _tasks_started(self, **kw):
        return self._status(status="in_progress", **kw)

    def _tasks_completed(self, **kw):
        return self._status(status="completed", **kw)

    def _tasks_failed(self, **kw):
        return self._status(status="failed", **kw)

    def _tasks_stopped(self, **kw):
        return self._status(status="stopped", **kw)

    def _tasks_ping(self, task):
        return {}

    def _tasks_edit_hyper_params(self, task, hyperparams, **_):
        for p in hyperparams:
            section = self.db[task].setdefault("hyperparams", {})
            section.setdefault(p["section"], {})[p["name"]] = p
        return {}

    def _tasks_edit_configuration(self, task, configuration, **_):
        for c in configuration:
            self.db[task].setdefault("configuration", {})[c["name"]] = c
        return {}

    def _tasks_add_or_update_model(self, task, name, model, **_):
        models = self.db[task].setdefault("models", {}).setdefault("output", [])
        models.append({"name": name, "model": model})
        return {}

    def _models_create(self, **_):
        return {"id": uuid.uuid4().hex}

    def _queues_get_all(self, name):
        return {"queues": [{"id": "q", "name": name.strip("^$")}]}

    def _queues_get_by_id(self, queue):
        return {"queue": {"entries": [{"task": t} for t in self.queue]}}

    def _queues_remove_task(self, queue, task):
        self.queue.remove(task)
        return {"removed": 1}

    def _events_get_task_log(self, task, batch_size, **_):
        found = [e for e in self.logs if e["task"] == task]
        return {"events": found[-batch_size:]}


class Backend:
    """What the tests need besides the bridge's own client; see RealBackend for the other implementation."""

    def __init__(self) -> None:
        self.server = FakeServer()

    def enqueue(self, **fields) -> str:
        task_id = self.server.create(name="run", project="proj", **fields)
        self.requeue(task_id)
        return task_id

    def requeue(self, task_id: str) -> None:
        self.server.db[task_id] |= {"status": "queued", "status_message": ""}
        self.server.queue.append(task_id)

    def task(self, task_id: str) -> dict:
        return self.server.tasks([task_id])[task_id]

    def stop(self, task_id: str, message: str) -> None:
        self.server.db[task_id] |= {"status": "stopped", "status_message": message}

    def console(self, task_id: str) -> list[str]:
        logs = [e for e in self.server.logs if e["task"] == task_id]
        return "\n".join(
            e["msg"] for e in sorted(logs, key=lambda e: e["timestamp"])
        ).splitlines()

    def scalars(self, task_id: str) -> dict[int, float]:
        return {
            k[1]: e["value"] for k, e in self.server.metrics.items() if k[0] == task_id
        }

    def down(self, monkeypatch) -> None:
        def refuse(*_, **__):
            raise ServerUnavailable("down")

        monkeypatch.setattr(self.server, "_post", refuse)
