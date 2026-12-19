from __future__ import annotations

import pytest

from pipeline.common import CONFIG_DIR, read_json
from pipeline.validate import quality_gate

GATE = read_json(CONFIG_DIR / "gate.json")
GOOD = {"macro_f1": 0.95, "accuracy_normal": 1.0, "invalid_rejected_rate": 1.0, "latency_ms_max": 3.0}


def test_good_version_passes():
    passed, reasons = quality_gate(GOOD, GATE)
    assert passed and reasons == []


@pytest.mark.parametrize("override,needle", [
    ({"macro_f1": 0.509}, "macro_f1"),
    ({"accuracy_normal": 0.444}, "accuracy_normal"),
    ({"invalid_rejected_rate": 0.67}, "invalid_rejected_rate"),
    ({"latency_ms_max": 120.0}, "latency_ms_max"),
])
def test_bad_version_blocked(override, needle):
    passed, reasons = quality_gate({**GOOD, **override}, GATE)
    assert not passed
    assert any(needle in r for r in reasons)


def test_threshold_is_inclusive():
    passed, _ = quality_gate({**GOOD, "macro_f1": GATE["threshold"]}, GATE)
    assert passed


def test_regression_vs_champion_blocked():
    passed, reasons = quality_gate({**GOOD, "macro_f1": 0.885}, GATE, champion=("v1", 0.953))
    assert not passed
    assert "champion v1" in reasons[0]


def test_equal_to_champion_passes():
    passed, _ = quality_gate({**GOOD, "macro_f1": 0.953}, GATE, champion=("v1", 0.953))
    assert passed


def test_real_v3_metrics_blocked_if_present():
    from pipeline.common import RUNS_EVIDENCE_DIR
    path = RUNS_EVIDENCE_DIR / "v3" / "metrics.json"
    if not path.exists():
        pytest.skip("v3 еще не прогонялась")
    passed, _ = quality_gate(read_json(path), GATE)
    assert not passed
