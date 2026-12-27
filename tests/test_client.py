"""Standalone unit tests for the public MIT `tesserae-s2s` client SDK."""

from __future__ import annotations

import hashlib
import hmac

from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq

from tesserae_s2s import TesseraeClient, verify_webhook_signature


def test_verify_webhook_signature_roundtrip():
    payload = b'{"event":"forecast.run.available","model_release":"TesseraeV3.7"}'
    secret = "whsec_public_sdk_test_key"
    valid_sig = "sha256=" + hmac.new(secret.encode(), payload, hashlib.sha256).hexdigest()
    assert verify_webhook_signature(payload, valid_sig, secret) is True
    assert verify_webhook_signature(payload, "sha256=invalid", secret) is False
    assert verify_webhook_signature(payload, "", secret) is False


def test_load_physical_quantiles_offline(tmp_path: Path):
    vdir = tmp_path / "verticals"
    vdir.mkdir(parents=True)
    tbl = pa.Table.from_pylist([
        {"region_id": "HUB_US_HH", "variable": "tas", "fcst_p50": 8.5, "anom_p50": -1.2, "hdd65_weekly_anom_p50": 8.4},
        {"region_id": "CORR_BR_HYDRO_SE", "variable": "pr", "fcst_p50": 42.0, "anom_p50": 6.5, "precip_pct_normal_p50": 118.3},
    ])
    pq.write_table(tbl, vdir / "physical_quantiles_live_2026.parquet")
    client = TesseraeClient(local_sandbox_dir=tmp_path)
    df = client.load_physical_quantiles(region_id="HUB_US_HH", variable="tas")
    assert len(df) == 1
    assert float(df.iloc[0]["hdd65_weekly_anom_p50"]) == 8.4


def test_load_stress_scenarios_offline(tmp_path: Path):
    vdir = tmp_path / "verticals"
    vdir.mkdir(parents=True)
    tbl = pa.Table.from_pylist([
        {
            "scenario_id": "EL_NINO_AMPLIFY_PLUS2S",
            "region_id": "CORR_BR_HYDRO_SE",
            "variable": "tas",
            "lead_window_id": "W1_D19_25",
            "base_p_q5": 0.2688,
            "steered_p_q5": 0.3020,
            "delta_p_q5": 0.0332,
            "stress_signal_tag": "HEAT_WARM_TAIL_UP",
        },
        {
            "scenario_id": "LA_NINA_PIVOT_MINUS2S",
            "region_id": "CORR_PANAMA",
            "variable": "pr",
            "lead_window_id": "W1_D19_25",
            "base_p_q1": 0.0829,
            "steered_p_q1": 0.0817,
            "delta_p_q1": -0.0012,
            "stress_signal_tag": "NEUTRAL_PRECIP",
        },
    ])
    pq.write_table(tbl, vdir / "counterfactual_stress_scenarios_live_2026.parquet")
    client = TesseraeClient(local_sandbox_dir=tmp_path)
    df = client.load_stress_scenarios(scenario_id="EL_NINO_AMPLIFY_PLUS2S", region_id="CORR_BR_HYDRO_SE")
    assert len(df) == 1
    assert df.iloc[0]["stress_signal_tag"] == "HEAT_WARM_TAIL_UP"
