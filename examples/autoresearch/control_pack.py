# Copyright (C) 2020-2026, François-Guillaume Fernandez.

# This program is licensed under the Apache License 2.0.
# See LICENSE or go to <https://www.apache.org/licenses/LICENSE-2.0> for full license details.

"""Bounded autoresearch controls; write all evidence outside the checkout."""

import argparse
import json
import os
import platform
import shutil
import subprocess  # ruff: ignore[suspicious-subprocess-import]
import sys
import time
from pathlib import Path
from statistics import median

import torch
from torch.utils.benchmark import Timer

from torchscan._model_workload import _factory, _tensor
from torchscan.autoresearch import _write, evaluate_model

SETTINGS = {"trials": 3, "warmup": 5, "min_run_time": 0.2, "min_repeats": 5, "timeout": 300, "min_improvement": 0.03}
CONTROL_COUNT = 10


class Redundant(torch.nn.Module):
    """Repeat an idempotent FP32 operation without changing its output."""

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Apply the same ReLU 64 times."""
        for _ in range(64):
            inputs = inputs.relu()
        return inputs


def compiled() -> torch.nn.Module:
    """Compile the redundant baseline with the default Inductor backend."""
    return torch.compile(Redundant(), fullgraph=True)


def native_timing(contract: dict, reference: str) -> dict:
    """Time the same calls directly with native PyTorch and synchronized boundaries."""
    device = contract["device"]
    torch.manual_seed(contract["seed"])
    factory, _ = _factory(reference, Path.cwd())
    start = time.perf_counter()
    model = factory().eval().to(device)
    construction = time.perf_counter() - start
    torch.manual_seed(contract["seed"])
    (inputs,) = _tensor(contract["args"], device)

    @torch.inference_mode()
    def call() -> torch.Tensor:
        with torch.autocast(device_type=device, enabled=False):
            return model(inputs)

    def clock() -> float:
        if device == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter()

    start = clock()
    output = call()
    first_call = clock() - start
    for _ in range(SETTINGS["warmup"]):
        call()
    timer = Timer(stmt="call()", globals={"call": call}, timer=clock, num_threads=contract["threads"])
    measurement = timer.blocked_autorange(min_run_time=SETTINGS["min_run_time"])
    # Match the minimum sample count without using TorchScan's timing implementation.
    samples = list(measurement.raw_times)
    while len(samples) < SETTINGS["min_repeats"]:
        samples.extend(timer.timeit(measurement.number_per_run).raw_times)
    torch.manual_seed(contract["seed"])
    original, _ = _factory(contract["model"], Path.cwd())
    with torch.inference_mode():
        expected = original().eval().to(device)(inputs)
    torch.testing.assert_close(output, expected, rtol=0, atol=contract["check"]["absolute_error"]["max"])
    return {
        "model": reference,
        "construction_seconds": construction,
        "first_call_seconds": first_call,
        "compilation_metrics": torch._dynamo.utils.compile_times() if reference.endswith(":compiled") else None,
        "raw_times_seconds": samples,
        "number_per_run": measurement.number_per_run,
        "median_seconds": median(samples) / measurement.number_per_run,
        "max_absolute_error": (output - expected).abs().max().item(),
    }


def checked_trials(report: dict) -> list[dict]:
    """Return a complete comparison's trials, including any confirmation."""
    trials = report["trials"] + ([report["confirmation"]] if report["confirmation"] else [])
    if (
        report.get("execution_error")
        or report["output_error_policy"] != "enforced"
        or len(report["trials"]) != SETTINGS["trials"]
        or any(
            trial["output_check"] != "passed"
            or trial["latency_change"] == "unavailable"
            or trial["context_changes"].keys() - {"model_reference"}
            for trial in trials
        )
    ):
        return []
    return trials


def release_gates(reports: dict) -> dict:
    """Keep incomplete controls distinct from passed release gates."""
    controls = [reports[f"identical-{index:02}"] for index in range(CONTROL_COUNT)]
    false_keeps = "inconclusive"
    if any(report["decision"] == "keep" for report in controls):
        false_keeps = "failed"
    elif all(checked_trials(report) for report in controls):
        false_keeps = "passed"
    wrong = reports["incorrect"]
    checks = wrong.get("initial_checks", {})
    candidate_check = checks.get("candidate", {}).get("output_check")
    rejection = "inconclusive"
    if wrong["decision"] == "keep" or candidate_check == "passed":
        rejection = "failed"
    elif (
        wrong["decision"] == "discard"
        and wrong["output_error_policy"] == "enforced"
        and checks.get("baseline", {}).get("output_check") == "passed"
        and candidate_check == "failed"
    ):
        rejection = "passed"
    return {"zero_false_keeps": false_keeps, "incorrect_output_rejected": rejection}


def main() -> None:
    """Run ten identical controls and four candidates, preserving every verdict."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    destination, device = args.output.resolve(), args.device
    script = Path(__file__).resolve()
    checkout = script.parents[2]
    if destination.is_relative_to(checkout):
        raise ValueError("Evidence must be outside the checkout.")
    destination.mkdir(parents=True, exist_ok=False)
    cuda_available = torch.cuda.is_available()
    _write(
        destination / "configuration.json",
        {
            "device": device,
            "platform": platform.platform(),
            "python": sys.version,
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "cuda_available": cuda_available,
            "torch_config": torch.__config__.show(),
            "revision": subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip(),  # ruff: ignore[subprocess-without-shell-equals-true, start-process-with-partial-path]
            "diff": subprocess.check_output(["git", "-C", str(checkout), "diff", "HEAD"], text=True),  # ruff: ignore[subprocess-without-shell-equals-true, start-process-with-partial-path]
        },
    )
    if device == "cuda" and not cuda_available:
        summary = {"cuda_gate": "unvalidated", "reason": "CUDA is unavailable."}
        _write(destination / "summary.json", summary)
        print(json.dumps(summary))  # ruff: ignore[print]
        raise SystemExit(2)
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(destination / "inductor-cache")
    os.environ["TRITON_CACHE_DIR"] = str(destination / "triton-cache")
    if device == "cuda" and (nvidia_smi := shutil.which("nvidia-smi")):
        hardware = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
            [nvidia_smi, "-q"], capture_output=True, text=True, check=False
        )
        (destination / "nvidia-smi.txt").write_text(hardware.stdout + hardware.stderr, encoding="utf-8")
    execution = {"device": device, "threads": 1, "seed": 0}
    toy = {
        "model": f"{script}:Redundant",
        "args": [{"shape": [1, 4096], "dtype": "float32"}],
        **execution,
        "check": {"absolute_error": {"max": 0}},
        "settings": SETTINGS,
    }
    resnet = json.loads((script.parent / "workload.json").read_text(encoding="utf-8"))
    resnet.update(model=f"{script.parent / 'models.py'}:baseline", **execution)
    resnet["settings"] = {**SETTINGS, **resnet["settings"]}
    _write(destination / "toy.json", toy)
    _write(destination / "resnet.json", resnet)
    reports, native = {}, {}
    cases = {
        **dict.fromkeys((f"identical-{index:02}" for index in range(CONTROL_COUNT)), toy["model"]),
        "faster": "torch.nn:ReLU",
        "incorrect": "torch.nn:Sigmoid",
        "compiled": f"{script}:compiled",
        "resnet-fusion": f"{script.parent / 'models.py'}:candidate",
    }
    for name, candidate in cases.items():
        contract, recipe = (resnet, "resnet.json") if name == "resnet-fusion" else (toy, "toy.json")
        timings = {}
        if name in {"identical-00", "faster", "compiled", "resnet-fusion"}:
            for side, reference in (("before", contract["model"]), ("after", candidate)):
                try:
                    timings[side] = native_timing(contract, reference)
                except Exception as error:  # ruff: ignore[blind-except] -- Retain failed compiler/device evidence.
                    timings[side] = {"error": f"{type(error).__name__}: {error}"}
                timings[side]["agreement"] = "inconclusive"
            native[name] = timings
            _write(destination / "native.json", native)
        report = reports[name] = evaluate_model(
            destination / recipe, candidate_model=candidate, output=destination / name
        )
        trials = checked_trials(report)
        for side, timing in timings.items():
            latencies = [trial[side]["totals"]["latency"]["value"] for trial in trials]
            if latencies and all(latencies) and "median_seconds" in timing:
                value = median(latencies)
                timing["autoresearch_median_seconds"] = value
                timing["relative_difference"] = abs(timing["median_seconds"] / value - 1)
                timing["agreement"] = "within_20_percent" if timing["relative_difference"] <= 0.2 else "inconclusive"
        if timings:
            _write(destination / "native.json", native)
        print(  # ruff: ignore[print]
            json.dumps({"case": name, "decision": report["decision"], "reasons": report["reasons"]}),
            flush=True,
        )
    timing_complete = all(checked_trials(report) for name, report in reports.items() if name != "incorrect") and all(
        "relative_difference" in timing for timings in native.values() for timing in timings.values()
    )
    summary = {
        "release_gates": release_gates(reports),
        "timing_evidence": "complete" if timing_complete else "inconclusive",
        "cuda_gate": "measured" if device == "cuda" and timing_complete else "unvalidated",
        "decisions": {name: report["decision"] for name, report in reports.items()},
    }
    _write(destination / "summary.json", summary)
    print(json.dumps(summary))  # ruff: ignore[print]
    if "failed" in summary["release_gates"].values():
        raise SystemExit(1)
    if not timing_complete or "inconclusive" in summary["release_gates"].values():
        raise SystemExit(2)


if __name__ == "__main__":
    main()
