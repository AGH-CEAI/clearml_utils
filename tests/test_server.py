# Copyright (c) 2026, AGH Center of Excellence in Artificial Intelligence
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess
import sys
from pathlib import Path

import pytest

CONF = """api {
    api_server: http://host:8008
    web_server: http://host:8080
    files_server: http://host:8081
    credentials { "access_key" = "the-key", "secret_key" = "the-secret" }
}
"""
CODE = """
from slurm_bridge.server import ClearMLServer
s = ClearMLServer.from_config()
print(s.api, s.files, *s._auth)
"""


def test_credentials_from_the_configuration_file(tmp_path):
    pytest.importorskip("clearml")
    (tmp_path / "clearml.conf").write_text(CONF)
    # The SDK reads its configuration on import, hence a separate process.
    environ = {k: v for k, v in os.environ.items() if not k.startswith("CLEARML_")}
    environ |= {
        "CLEARML_CONFIG_FILE": str(tmp_path / "clearml.conf"),
        "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "scripts"),
    }
    out = subprocess.run(
        [sys.executable, "-c", CODE],
        env=environ,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert out.split()[-4:] == [
        "http://host:8008",
        "http://host:8081",
        "the-key",
        "the-secret",
    ]
