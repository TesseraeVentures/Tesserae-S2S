#!/usr/bin/env python3
"""Zero-auth public telemetry check against https://weather.tesserae.finance."""

from __future__ import annotations

import json
import urllib.request

BASE = "https://weather.tesserae.finance"


def fetch_json(path: str) -> dict:
    with urllib.request.urlopen(f"{BASE}{path}", timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    sla = fetch_json("/v1/status")
    print(f"SLA Status      : {sla.get('overall_status')} ({sla.get('sla_uptime_pct')}% on-time)")
    sc = fetch_json("/v1/public/scorecard")
    print(
        f"Public V2 Ledger: {sc.get('settled_inits_count')} settled Thursdays | "
        f"mean RPSS={sc.get('overall_mean_rpss_v2')} | {sc.get('overall_positive_rate_pct')}% positive"
    )
    brief = fetch_json("/v1/public/brief")
    print(f"Latest V2 Brief : {brief.get('init_date')} | Top divergence: {brief.get('top_non_consensus_divergence')}")


if __name__ == "__main__":
    main()
