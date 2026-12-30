# Copyright (c) 2026, AGH Center of Excellence in Artificial Intelligence
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import sys
from pathlib import Path

# The scripts import their helpers relative to scripts/, as when they are executed directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
