import runpy
from pathlib import Path

PACK = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples/autoresearch/control_pack.py"))


def test_control_gates_distinguish_failure_and_incomplete_evidence():
    trial = {"output_check": "passed", "latency_change": "within_variability", "context_changes": {}}
    reports = {
        f"identical-{index:02}": {
            "decision": "inconclusive",
            "output_error_policy": "enforced",
            "trials": [trial] * 3,
            "confirmation": None,
        }
        for index in range(10)
    }
    checks = {"baseline": {"output_check": "passed"}, "candidate": {"output_check": "failed"}}
    reports["incorrect"] = {"decision": "discard", "output_error_policy": "enforced", "initial_checks": checks}
    gates = PACK["release_gates"]
    assert set(gates(reports).values()) == {"passed"}
    control = reports["identical-09"]
    control["execution_error"] = True
    assert gates(reports)["zero_false_keeps"] == "inconclusive"
    del control["execution_error"]
    control["confirmation"] = {**trial, "output_check": "failed"}
    assert gates(reports)["zero_false_keeps"] == "inconclusive"
    assert PACK["checked_trials"](control) == []
    control["confirmation"] = None
    reports["identical-09"].update(decision="inconclusive", trials=[])
    assert gates(reports)["zero_false_keeps"] == "inconclusive"
    reports["identical-09"]["decision"] = "keep"
    assert gates(reports)["zero_false_keeps"] == "failed"
    checks["baseline"]["output_check"] = "failed"
    assert gates(reports)["incorrect_output_rejected"] == "inconclusive"
    checks["candidate"]["output_check"] = "passed"
    reports["incorrect"]["decision"] = "inconclusive"
    assert gates(reports)["incorrect_output_rejected"] == "failed"
