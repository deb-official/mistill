from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_h100_calibration_launcher_is_bounded_and_aggregate_only():
    script = (ROOT / "scripts/dt018/lambda_calibrate.sh").read_text()
    assert "TYPE=gpu_1x_h100_pcie" in script
    assert "MAX_SECONDS=3600" in script
    assert "DT018_CALIBRATION_H100_APPROVED" in script
    assert "PLAN/locks/DT-018-CALIBRATION-A2.lock.json" in script
    assert "ATTEMPT=${ATTEMPT:-a2}" in script
    assert "ServerAliveInterval=15" in script
    assert "CALIBRATION_SCRIPT=${CALIBRATION_SCRIPT:-scripts/dt018/calibrate.sh}" in script
    assert script.count('bash \\"$CALIBRATION_SCRIPT\\"') == 1
    assert "DERIVED_LOCAL_HASH" in script and "DERIVED_REMOTE_HASH" in script
    assert "results/DT-018_EVENT_CALIBRATION_A3_H100.json" in script
    assert "scripts/dt018/smoke.sh" not in script
    assert "scripts/dt018/prepare_full.sh" not in script
    assert "scripts/dt018/preflight_longest.py" not in script
    assert "scripts/dt018/intervention_smoke.sh" not in script
    assert "lambda-cloud term \"$ID\"" in script
    assert "refusing to overwrite" in script
    assert "EVENT_CALIBRATION_VERIFIED.json" in script
    assert "LOCAL_HASH" in script and "REMOTE_HASH" in script


def test_node_recalibration_is_pinned_and_uses_separate_outputs():
    calibrate = (ROOT / "scripts/dt018/calibrate.sh").read_text()
    assert "CALIBRATION_OUT=${CALIBRATION_OUT:-" in calibrate
    assert '--out "$CALIBRATION_OUT"' in calibrate
    script = (ROOT / "scripts/dt018/recalibrate_node.sh").read_text()
    assert '"${SLURMD_NODENAME:-}" = "$NODE"' in script
    assert script.count("ARM=full bash scripts/dt018/cell.sh") == 1
    assert "calibrate_event.py derive-runtime" in script
    assert 'MULTIPLIERS="$DERIVED" CALIBRATION_OUT="$VERIFIED"' in script
    assert "EVENT_MULTIPLIERS_A4.json" in script
    assert "EVENT_CALIBRATION_VERIFIED_A4.json" in script
    assert "prepare_full.sh" not in script
    assert "preflight_longest.py" not in script


def test_lambda_recalibration_uses_six_same_worker_cells():
    script = (ROOT / "scripts/dt018/recalibrate_lambda.sh").read_text()
    assert "grep -q H100" in script
    assert script.count("ARM=full bash scripts/dt018/cell.sh") == 1
    assert script.count("ARM=event_weight EVENT_WEIGHT=2 bash scripts/dt018/cell.sh") == 1
    assert "calibrate_event.py derive-fresh" in script
    assert 'MULTIPLIERS="$DERIVED" CALIBRATION_OUT="$VERIFIED"' in script
    assert "EVENT_MULTIPLIERS_A5.json" in script
    assert "EVENT_CALIBRATION_VERIFIED_A5.json" in script
    assert "prepare_full.sh" not in script
    assert "preflight_longest.py" not in script


def test_lambda_staging_pins_the_current_host_key():
    launcher = (ROOT / "scripts/dt018/lambda_calibrate.sh").read_text()
    staging = (ROOT / "scripts/dt018/stage_box.sh").read_text()
    assert 'ssh-keygen -F "$IP"' in launcher
    assert "LAMBDA_KNOWN_HOSTS=$AICR_HOSTS" in launcher
    assert "StrictHostKeyChecking=$STRICT" in staging
    assert "UserKnownHostsFile=$KNOWN_HOSTS" in staging
    assert "STRICT=yes" in staging
    assert "StrictHostKeyChecking=no" not in launcher + staging
