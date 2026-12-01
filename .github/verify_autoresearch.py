# Copyright (C) 2020-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Exercise installed autoresearch and its workers from outside the checkout."""

import json
import os
import subprocess  # ruff: ignore[suspicious-subprocess-import]
import sys
import tempfile
from importlib.metadata import distribution
from pathlib import Path

import torchscan

installed = distribution("torchscan").locate_file("torchscan/__init__.py")
assert Path(torchscan.__file__).resolve() == Path(installed).resolve(), "Expected the installed distribution."
os.environ.pop("PYTHONPATH", None)
with tempfile.TemporaryDirectory(prefix="torchscan-artifact-") as directory:
    root = Path(directory)
    contract = {
        "model": "torch.nn:ReLU",
        "args": [{"shape": [1, 4], "fill": 0}],
        "check": {"absolute_error": {"max": 0}},
        "settings": {"warmup": 1, "min_run_time": 0.01, "min_repeats": 2},
    }
    (root / "workload.json").write_text(json.dumps(contract), encoding="utf-8")
    command = [sys.executable, "-m", "torchscan.autoresearch", "workload.json", "--output"]
    for decision, options in (("measured", []), ("discard", ["--candidate-model", "torch.nn:Sigmoid"])):
        output = subprocess.check_output([*command, decision, *options], cwd=root, text=True, timeout=180)  # ruff: ignore[subprocess-without-shell-equals-true]
        result = json.loads(output)
        assert result["decision"] == decision, result["reasons"]
        assert result["output_error_policy"] == "enforced"
    assert (root / "measured/measurement.html").is_file()
    report = json.loads((root / "discard/report.json").read_text())
    assert report["initial_checks"]["candidate"]["output_check"] == "failed"
