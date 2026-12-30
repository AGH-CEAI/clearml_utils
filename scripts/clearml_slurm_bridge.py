#!/usr/bin/env -S uv run --script
# Copyright (c) 2026, AGH Center of Excellence in Artificial Intelligence
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "clearml",
#   "pyyaml",
#   "requests",
# ]
# ///

"""
Run tasks from a ClearML queue on a SLURM cluster whose nodes cannot reach the ClearML server.
"""

import argparse
import logging
import signal
import sys
import tarfile
import tempfile
from pathlib import Path

from helpers.logging import setup_logging
from slurm_bridge.bridge import TRANSIENT_ERRORS, Bridge
from slurm_bridge.config import Profile, load_profile
from slurm_bridge.hosts import Host, LocalHost, SSHHost
from slurm_bridge.images import prepare_image
from slurm_bridge.server import ClearMLServer

log = logging.getLogger(__name__)

EXIT_TRY_AGAIN = 75  # EX_TEMPFAIL: nothing is lost, the next tick continues


def main() -> int:
    # Unwind normally when a timer or the user stops the program, so that the lock is released.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(EXIT_TRY_AGAIN))
    args = build_parser().parse_args()
    profile = load_profile(args.profile)
    remote = profile.credentials == "on_head" and not args.here
    host = LocalHost() if args.here else SSHHost(profile.host)
    if args.command == "deploy":
        deploy(profile, host)
    elif remote:
        return run_on_head(profile, host, args)
    elif args.command == "push-image":
        image = prepare_image(host, profile, args.image)
        log.info("%s: manifest %s", args.image, image["manifest"])
    elif args.command == "status":
        status(profile, host)
    else:
        try:
            Bridge(profile, host, ClearMLServer.from_config()).tick()
        except TRANSIENT_ERRORS as ex:
            log.warning("tick interrupted, the next one continues: %s", ex)
            return EXIT_TRY_AGAIN
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--profile", required=True, help="Bundled profile name or YAML path."
    )
    p.add_argument(
        "--here",
        action="store_true",
        help="This machine is the SLURM head (set by the on_head variant itself).",
    )
    commands = p.add_subparsers(dest="command", required=True)
    commands.add_parser("tick", help="One pass: send data, update states, take tasks.")
    commands.add_parser("status", help="Show the runs being followed.")
    commands.add_parser("deploy", help="Copy the code to the head (on_head variant).")
    push = commands.add_parser(
        "push-image", help="Prepare an image before it is needed."
    )
    push.add_argument("image")
    return p


def code_dir(profile: Profile) -> str:
    return f"{profile.buffer}/code"


def deploy(profile: Profile, host: Host) -> None:
    scripts = Path(__file__).resolve().parent
    with tempfile.NamedTemporaryFile(suffix=".tar") as tmp:
        with tarfile.open(tmp.name, "w") as tar:
            for name in (Path(__file__).name, "helpers", "slurm_bridge"):
                tar.add(scripts / name, name, filter=skip_cache)
            # The head must use the same profile, also when it is not a bundled one.
            path = Path(profile.path)
            tar.add(path, f"slurm_bridge/profiles/{path.name}")
        host.mkdir(code_dir(profile))
        host.run(
            ["tar", "x", "-C", code_dir(profile)], stdin=Path(tmp.name).read_bytes()
        )
    log.info("deployed to %s:%s", profile.host, code_dir(profile))


def skip_cache(item: tarfile.TarInfo) -> tarfile.TarInfo | None:
    return None if "__pycache__" in item.name else item


def run_on_head(profile: Profile, host: Host, args: argparse.Namespace) -> int:
    script = f"{code_dir(profile)}/{Path(__file__).name}"
    argv = ["uv", "run", "--script", script, "--here"]
    argv += ["--profile", Path(profile.path).stem, args.command]
    if args.command == "push-image":
        argv.append(args.image)
    result = host.run(argv, timeout=3600, check=False)
    sys.stdout.write(result.stdout.decode(errors="replace"))
    sys.stderr.write(result.stderr.decode(errors="replace"))
    return result.returncode


def status(profile: Profile, host: Host) -> None:
    for task_id, run in sorted(host.snapshot(profile.buffer).items()):
        state = run["state"] or {}
        attempt = run["attempts"].get(str(state.get("attempt"))) or {}
        beat = attempt.get("heartbeat") or {}
        print(
            task_id,
            state.get("phase"),
            f"job={state.get('job')}",
            f"attempt={state.get('attempt')}",
            f"node={beat.get('node', '-')}",
            f"runner={beat.get('phase', '-')}",
        )


if __name__ == "__main__":
    setup_logging()
    sys.exit(main())
