# Copyright (c) 2026, AGH Center of Excellence in Artificial Intelligence
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""
Minimal ClearML REST client.

The SDK is built around "the current task" and background threads, and retries for a long time. The bridge needs the
opposite: a request either succeeded, was refused, or the server is unavailable and the next tick tries again.
"""

import json
import logging
import mimetypes
from pathlib import Path
from urllib.parse import quote

import requests

log = logging.getLogger(__name__)

INVALID_TASK_STATUS = 110
WATCHDOG_MESSAGE = "Forced stop (non-responsive)"


class ServerUnavailable(RuntimeError):
    """Nothing is wrong with the request: repeat it in the next tick."""


class ApiError(RuntimeError):
    def __init__(self, endpoint: str, code: int, subcode: int, message: str) -> None:
        super().__init__(f"{endpoint}: {code}/{subcode} {message}")
        self.code, self.subcode = code, subcode


class ClearMLServer:
    def __init__(self, api: str, files: str, key: str, secret: str) -> None:
        self.api, self.files = api.rstrip("/"), files.rstrip("/")
        self._auth = (key, secret)
        self._http = requests.Session()
        self._token = ""

    @classmethod
    def from_config(cls) -> "ClearMLServer":
        """Credentials from the usual places: the environment or clearml.conf."""
        from clearml.backend_api import Session
        from clearml.backend_api.session.defs import ENV_ACCESS_KEY, ENV_SECRET_KEY
        from clearml.config import config_obj

        key = ENV_ACCESS_KEY.get() or config_obj.get("api.credentials.access_key", None)
        secret = ENV_SECRET_KEY.get() or config_obj.get(
            "api.credentials.secret_key", None
        )
        if not key or not secret:
            raise RuntimeError("no ClearML credentials (clearml.conf or environment)")
        return cls(
            Session.get_api_server_host(), Session.get_files_server_host(), key, secret
        )

    def call(self, endpoint: str, **params) -> dict:
        return self._post(endpoint, json.dumps(params), "application/json")

    def _post(self, endpoint: str, body: str, content_type: str) -> dict:
        for retry in (False, True):
            if not self._token:
                self._login()
            headers = {
                "Authorization": f"Bearer {self._token}",
                "Content-Type": content_type,
            }
            response = self._request(
                "POST", f"{self.api}/{endpoint}", data=body.encode(), headers=headers
            )
            if response.status_code == 401 and not retry:
                self._token = ""
                continue
            return self._data(endpoint, response)
        raise AssertionError("unreachable")

    def _login(self) -> None:
        response = self._request("POST", f"{self.api}/auth.login", auth=self._auth)
        self._token = self._data("auth.login", response)["token"]

    def _request(self, method: str, url: str, timeout=(10, 60), **kwargs):
        try:
            response = self._http.request(method, url, timeout=timeout, **kwargs)
        except requests.RequestException as ex:
            raise ServerUnavailable(f"{url}: {ex}") from ex
        if response.status_code >= 500:
            raise ServerUnavailable(f"{url}: HTTP {response.status_code}")
        return response

    @staticmethod
    def _data(endpoint: str, response: requests.Response) -> dict:
        try:
            payload = response.json()
        except ValueError as ex:
            raise ServerUnavailable(f"{endpoint}: not a ClearML response") from ex
        meta = payload.get("meta", {})
        if response.status_code != 200:
            raise ApiError(
                endpoint,
                response.status_code,
                meta.get("result_subcode", 0),
                meta.get("result_msg", ""),
            )
        return payload.get("data") or {}

    # Tasks

    def tasks(self, ids: list[str]) -> dict[str, dict]:
        """Full task objects by ID; deleted tasks are missing from the result."""
        if not ids:
            return {}
        found = self.call("tasks.get_all", id=ids, search_hidden=True)["tasks"]
        return {t["id"]: t for t in found}

    def project_name(self, project_id: str | None) -> str:
        if not project_id:
            return "unknown"
        return self.call("projects.get_by_id", project=project_id)["project"]["name"]

    def set_status(self, task: str, status: str, reason: str, message: str) -> None:
        """status: started, completed, failed or stopped (names of the tasks.* endpoints)."""
        self.call(
            f"tasks.{status}",
            task=task,
            force=True,
            status_reason=reason,
            status_message=message,
        )

    def ping(self, task: str) -> None:
        """Keeps the server's watchdog from stopping a task that has nothing new to report."""
        self.call("tasks.ping", task=task)

    def set_properties(self, task: str, values: dict[str, str]) -> None:
        params = [
            {"section": "properties", "name": k, "value": str(v), "type": "str"}
            for k, v in values.items()
        ]
        self.call("tasks.edit_hyper_params", task=task, hyperparams=params, force=True)

    # Queues

    def queue_id(self, name: str) -> str | None:
        for queue in self.call("queues.get_all", name=f"^{name}$")["queues"]:
            if queue["name"] == name:
                return queue["id"]
        return None

    def queued_tasks(self, queue: str) -> list[str]:
        entries = self.call("queues.get_by_id", queue=queue)["queue"].get("entries")
        return [e["task"] for e in entries or []]

    def remove_from_queue(self, queue: str, task: str) -> bool:
        """False when the task is no longer there."""
        try:
            return bool(
                self.call("queues.remove_task", queue=queue, task=task).get("removed")
            )
        except ApiError as ex:
            log.warning("cannot remove %s from the queue: %s", task, ex)
            return False

    # Events

    def send_events(self, events: list[dict]) -> None:
        if not events:
            return
        body = "\n".join(json.dumps(e) for e in events)
        data = self._post("events.add_batch", body, "application/json-lines")
        if data.get("errors"):
            log.warning("events refused by the server: %s", data.get("errors_info"))

    def last_log_events(self, task: str, count: int) -> list[dict]:
        data = self.call(
            "events.get_task_log", task=task, batch_size=count, navigate_earlier=True
        )
        return data.get("events", [])

    # Files and models

    def upload(self, path: Path, remote_path: str) -> str:
        """Uploads to the ClearML file server and returns the URL."""
        if not self._token:
            self._login()
        mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        with open(path, "rb") as f:
            response = self._request(
                "POST",
                self.files,
                files={remote_path: (remote_path, f, mime)},
                headers={"Authorization": f"Bearer {self._token}"},
                timeout=(10, 600),
            )
        if response.status_code != 200:
            raise ServerUnavailable(f"upload: HTTP {response.status_code}")
        return f"{self.files}/{quote(remote_path)}"

    def add_output_model(
        self, task: dict, name: str, uri: str, iteration: int | None
    ) -> None:
        """The URL of a model is stable, so a model the task already lists needs no new entry."""
        models = task.setdefault("models", {}).setdefault("output", [])
        if any(m["name"] == name for m in models):
            return
        params = {"uri": uri, "name": name, "framework": "PyTorch", "ready": True}
        if task.get("project"):
            params["project"] = task["project"]
        model = self.call("models.create", task=task["id"], **params)["id"]
        models.append({"name": name, "model": model})
        extra = {} if iteration is None else {"iteration": iteration}
        try:
            self.call(
                "tasks.add_or_update_model",
                task=task["id"],
                name=name,
                model=model,
                type="output",
                **extra,
            )
        except ApiError as ex:
            if ex.subcode != INVALID_TASK_STATUS:
                raise
            # A stopped task accepts new models only through a forced edit of the whole list.
            lists = {
                kind: [{"name": m["name"], "model": m["model"]} for m in items]
                for kind, items in task["models"].items()
            }
            self.call("tasks.edit", task=task["id"], models=lists, force=True)
