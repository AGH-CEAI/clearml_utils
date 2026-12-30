# Copyright (c) 2026, AGH Center of Excellence in Artificial Intelligence
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""
Container images for nodes that cannot reach our registry.

An image is a manifest plus content-addressed blobs. Blobs that exist in a public repository are left to the nodes to
download from the internet; the others are copied once to ``<buffer>/images/blobs/sha256``.
"""

import hashlib
import logging
import tempfile
from pathlib import Path

import requests

from slurm_bridge.config import Profile
from slurm_bridge.hosts import Host, HostError, HostUnreachable

log = logging.getLogger(__name__)

MANIFEST = "application/vnd.oci.image.manifest.v1+json"


# Runs on the head, which usually is close to the registry.
HEAD_DOWNLOAD = """
import hashlib, os, sys, urllib.request
url, path, digest = sys.argv[1:]
tmp, checksum = path + ".tmp", hashlib.sha256()
with urllib.request.urlopen(url, timeout=30) as source, open(tmp, "wb") as out:
    for chunk in iter(lambda: source.read(1 << 22), b""):
        checksum.update(chunk)
        out.write(chunk)
if checksum.hexdigest() != digest: sys.exit("wrong checksum")
os.replace(tmp, path)
"""


class ImageError(RuntimeError):
    """The image cannot be used (missing, wrong format, unknown registry)."""


def split_image(image: str) -> tuple[str, str, str]:
    """registry, repository and tag of e.g. geonosis:5000/ceai/vffe:abc"""
    registry, _, rest = image.partition("/")
    repo, _, tag = rest.partition(":")
    if not repo or not ("." in registry or ":" in registry):
        raise ImageError(f"image {image!r} must include a registry")
    return registry, repo, tag or "latest"


def prepare_image(host: Host, profile: Profile, image: str) -> dict:
    """Makes the image available to the nodes and returns its description for the runner."""
    registry, repo, tag = split_image(image)
    base = f"{profile.registries.get(registry, f'https://{registry}')}/v2/{repo}"
    response = requests.get(
        f"{base}/manifests/{tag}", headers={"Accept": MANIFEST}, timeout=30
    )
    if response.status_code != 200:
        raise ImageError(f"{image}: registry answered HTTP {response.status_code}")
    manifest = response.json()
    if manifest.get("mediaType") != MANIFEST:
        raise ImageError(f"{image}: unsupported format {manifest.get('mediaType')}")

    shared = f"{profile.buffer}/images/blobs/sha256"
    host.mkdir(shared)
    present = set(host.output(["ls", shared]).split())
    digest = hashlib.sha256(response.content).hexdigest()
    if digest not in present:
        host.write(f"{shared}/{digest}", response.content)
    blobs = [{"digest": digest, "size": len(response.content), "public": ""}]
    for item in [manifest["config"], *manifest["layers"]]:
        blob = {"digest": item["digest"].removeprefix("sha256:"), "size": item["size"]}
        in_buffer = blob["digest"] in present
        blob["public"] = "" if in_buffer else _public_repo(profile, item["digest"])
        if not in_buffer and not blob["public"]:
            _copy_blob(host, f"{base}/blobs/{item['digest']}", shared, blob)
        blobs.append(blob)
    return {"name": image, "manifest": digest, "blobs": blobs, "shared": shared}


def _public_repo(profile: Profile, digest: str) -> str:
    for name in profile.public_repos:
        registry, repo = name.split("/", 1)
        try:
            url = f"https://{registry}/token?scope=repository:{repo}:pull"
            token = requests.get(url, timeout=30).json()["token"]
            found = requests.head(
                f"https://{registry}/v2/{repo}/blobs/{digest}",
                headers={"Authorization": f"Bearer {token}"},
                timeout=30,
            )
        except (requests.RequestException, ValueError, KeyError) as ex:
            log.warning("cannot check %s: %s", name, ex)
            continue
        if found.status_code in (200, 302, 307):
            return name
    return ""


def _copy_blob(host: Host, url: str, shared: str, blob: dict) -> None:
    log.info("copying layer %s (%.0f MB)", blob["digest"][:12], blob["size"] / 1e6)
    target = f"{shared}/{blob['digest']}"
    argv = ["python3", "-c", HEAD_DOWNLOAD, url, target, blob["digest"]]
    try:
        host.run(argv, timeout=3600)
        return
    except HostUnreachable:
        raise
    except HostError as ex:
        log.info("the head cannot download it, sending it from here: %s", ex)
    checksum = hashlib.sha256()
    with tempfile.NamedTemporaryFile() as tmp:
        with requests.get(url, stream=True, timeout=60) as response:
            response.raise_for_status()
            for chunk in response.iter_content(1 << 22):
                checksum.update(chunk)
                tmp.write(chunk)
        tmp.flush()
        if checksum.hexdigest() != blob["digest"]:
            raise ImageError(f"layer {blob['digest']}: wrong checksum")
        host.put(Path(tmp.name), target)
