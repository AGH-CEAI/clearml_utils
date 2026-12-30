# Copyright (c) 2026, AGH Center of Excellence in Artificial Intelligence
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""SLURM commands issued through a Host."""

import re
from dataclasses import dataclass

from slurm_bridge.hosts import Host

ACTIVE = {
    "PENDING",
    "CONFIGURING",
    "RUNNING",
    "COMPLETING",
    "SUSPENDED",
    "STOPPED",
    "REQUEUED",
    "REQUEUE_HOLD",
    "REQUEUE_FED",
    "RESIZING",
    "SIGNALING",
    "STAGE_OUT",
    "SPECIAL_EXIT",
}
# The node was lost or taken away, the task itself did nothing wrong.
NODE_LOST = {"NODE_FAIL", "PREEMPTED", "BOOT_FAIL", "REVOKED"}


@dataclass(frozen=True)
class Job:
    id: str
    state: str
    node: str = ""
    reason: str = ""

    @property
    def active(self) -> bool:
        return self.state in ACTIVE

    @property
    def started(self) -> bool:
        return self.state in ("RUNNING", "COMPLETING", "SUSPENDED")


class Slurm:
    def __init__(self, host: Host) -> None:
        self._host = host

    def jobs(self, ids: list[str]) -> dict[str, Job]:
        """Current state of the given jobs; a job unknown to SLURM is missing from the result."""
        if not ids:
            return {}
        queue = self._host.output(
            ["squeue", "--me", "--noheader", "--states=all", "--format=%i|%T|%N|%r"]
        )
        jobs = self._parse(queue)
        missing = [i for i in ids if i not in jobs]
        if missing:
            fields = "--format=JobIDRaw,State,NodeList,Reason"
            jobs |= self._parse(
                self._host.output(
                    ["sacct", "-X", "-n", "-P", fields, "-j", ",".join(missing)]
                )
            )
        return {i: jobs[i] for i in ids if i in jobs}

    def find_by_name(self, name: str) -> str | None:
        """The newest job with this name, used after a crash between sbatch and saving the job ID."""
        out = self._host.output(
            ["squeue", "--me", "--noheader", "--states=all", "--format=%i"]
            + [f"--name={name}"]
        )
        out += self._host.output(
            ["sacct", "-X", "-n", "-P", "--format=JobIDRaw", f"--name={name}"]
            + ["-S", "now-30days"]
        )
        ids = [int(i) for i in out.split() if i.isdigit()]
        return str(max(ids)) if ids else None

    def submit(self, options: list[str], script: str, args: list[str]) -> str:
        out = self._host.output(["sbatch", "--parsable", *options, script, *args])
        match = re.match(r"(\d+)", out.strip())
        if not match:
            raise RuntimeError(f"unexpected sbatch output: {out!r}")
        return match.group(1)

    def cancel(self, job_id: str) -> None:
        self._host.run(["scancel", job_id], check=False)

    @staticmethod
    def _parse(listing: str) -> dict[str, Job]:
        jobs = {}
        for line in listing.splitlines():
            parts = (line.strip().split("|") + ["", "", ""])[:4]
            if parts[0]:
                # sacct prints e.g. "CANCELLED by 1000".
                state = parts[1].split()[0].rstrip("+") if parts[1] else "UNKNOWN"
                node = "" if parts[2].startswith("None") else parts[2]
                jobs[parts[0]] = Job(parts[0], state, node, parts[3])
        return jobs
