# Copyright (c) 2026, AGH Center of Excellence in Artificial Intelligence
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess
import sys

import pytest
from slurm_bridge.runner import SITECUSTOMIZE, WITH_PATCH

CODE = """
from clearml import OutputModel, Task
task = Task.init(project_name="p", task_name="n", output_uri=True)
open("w.pt", "wb").write(b"abc")
model = OutputModel(task=task, name="w", framework="PyTorch")
model.update_weights(weights_filename="w.pt", auto_delete_file=False, async_enable=False)
task.flush(wait_for_uploads=True)
task.close()
print("finished")
"""


def test_output_model_works_offline(tmp_path):
    pytest.importorskip("clearml")
    (tmp_path / "sitecustomize.py").write_text(SITECUSTOMIZE)
    command = [a.replace("/bridge/python", str(tmp_path)) for a in WITH_PATCH]
    environ = os.environ | {
        "CLEARML_OFFLINE_MODE": "1",
        "CLEARML_CACHE_DIR": str(tmp_path / "clearml"),
    }
    done = subprocess.run(
        [*command, sys.executable, "-c", CODE],
        cwd=tmp_path,
        env=environ,
        capture_output=True,
        text=True,
        check=False,
    )
    assert "finished" in done.stdout, done.stdout + done.stderr
