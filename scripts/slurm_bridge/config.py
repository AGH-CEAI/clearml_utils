# Copyright (c) 2026, AGH Center of Excellence in Artificial Intelligence
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Site profile: everything that depends on the cluster lives in one YAML file."""

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

PROFILES = Path(__file__).parent / "profiles"


@dataclass
class Entrypoint:
    """How to run a ClearML task whose entry point ends with ``match``.

    ``command`` and ``resume_args`` are templates: {section/name} is a task parameter, {checkpoint} the file to resume.
    """

    match: str
    command: str
    workdir: str
    outputs: str
    checkpoints: list[str]
    resume_args: str = ""


@dataclass
class Profile:
    name: str
    credentials: (
        str  # on_head: the tick runs on the head; off_head: it runs here and uses SSH
    )
    host: str  # SSH name of the head
    queue: str
    buffer: str  # directory on the disk shared by the head and the nodes
    sbatch: list[str]
    entrypoints: list[Entrypoint]
    max_jobs: int = 1
    max_restarts: int = 50  # interruptions caused by a login
    max_node_failures: int = 3
    grace_s: int = 25  # below SLURM's KillWait
    poll_s: int = 15
    relay: bool = False  # the nodes do not see ``buffer``: move files with srun
    push_budget_s: int = (
        90  # relay: how long one tick may send files, to all nodes together
    )
    linger_s: int = (
        900  # relay: how long a finished job waits for its data to be collected
    )
    collect_grace_s: int = (
        86400  # relay: how long to try to reach a node after its job ended
    )
    collect_options: list[str] = field(
        default_factory=list
    )  # relay: extra srun options
    lan_interface: str = (
        ""  # relay: nodes copy image layers from each other through this interface
    )
    lock_ttl_s: int = 600
    container_args: list[str] = field(default_factory=list)
    storage_root: str = ""
    registries: dict[str, str] = field(default_factory=dict)
    public_repos: list[str] = field(default_factory=list)
    login_guard: dict[str, Any] = field(default_factory=dict)
    path: str = ""  # set by load_profile

    def __post_init__(self) -> None:
        if self.credentials not in ("on_head", "off_head"):
            raise ValueError(
                f"credentials: on_head or off_head, not {self.credentials!r}"
            )
        self.entrypoints = [
            e if isinstance(e, Entrypoint) else Entrypoint(**e)
            for e in self.entrypoints
        ]

    def entrypoint(self, entry_point: str) -> Entrypoint | None:
        return next(
            (e for e in self.entrypoints if entry_point.endswith(e.match)), None
        )


def load_profile(name: str) -> Profile:
    """``name`` is a path to a YAML file or the name of a bundled profile."""
    path = Path(name) if name.endswith((".yaml", ".yml")) else PROFILES / f"{name}.yaml"
    data = yaml.safe_load(path.read_text())
    unknown = set(data) - {f.name for f in fields(Profile)}
    if unknown:
        raise ValueError(f"{path}: unknown keys {sorted(unknown)}")
    return Profile(**data, path=str(path.resolve()))
