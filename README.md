# `tesserae-s2s` — Official Python Client SDK

[![License: MIT](https://img.shields.io/badge/License-MIT-c9843e.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-38a3b8.svg)](pyproject.toml)
[![OpenAPI 3.1](https://img.shields.io/badge/OpenAPI-3.1-4e7fa3.svg)](https://weather.tesserae.finance/v1/openapi.json)
[![Live SLA Status](https://img.shields.io/badge/SLA-/v1/status-067647.svg)](https://weather.tesserae.finance/v1/status)

Lightweight, MIT-licensed, zero-IP Python client for **[TESSERAE-S2S](https://weather.tesserae.finance)** calibrated Days 19–32 (Weeks 3–4) sub-seasonal weather intelligence feeds.

- **Immutable WORM Streaming:** Pulls ZSTD Parquet and Apache Arrow IPC directly via `TESSERAE_EVAL_KEY` (45-day sandbox or 365-day production) with automatic local disk caching.
- **Fail-Closed Point-in-Time (`as_of`) Filtering:** Guarantees `input_cutoff_utc <= published_utc <= as_of` across every hindcast and live release row.
- **Signed Webhook Verification:** Constant-time HMAC-SHA256 verification (`X-Tesserae-Signature`) for simultaneous Thursday `00Z` & Monday `00Z` commits.
- **Zero Auth Public Telemetry:** Inspect live `/v1/status` SLA uptime, `/v1/public/scorecard` rolling DJF 2026–2027 public `TesseraeV2` verification, `/v1/public/corridor-audit` 20-year LOYO benchmarks, and `/v1/regions` GeoJSON polygons with zero API key required.

---

## Installation

```bash
pip install git+https://github.com/TesseraeVentures/Tesserae-S2S.git
```

Or install directly from your authenticated sandbox wheel:

```bash
curl -sH "Authorization: Bearer $TESSERAE_EVAL_KEY" -o tesserae_s2s-1.2.0-py3-none-any.whl \
  https://weather.tesserae.finance/v1/eval/sdk/tesserae_s2s-1.2.0-py3-none-any.whl
pip install tesserae_s2s-1.2.0-py3-none-any.whl
```

---

## Quickstart (Zero-Auth Public Telemetry)

```python
import json, urllib.request

for ep in ("/v1/status", "/v1/public/scorecard", "/v1/public/brief"):
    with urllib.request.urlopen(f"https://weather.tesserae.finance{ep}") as r:
        data = json.loads(r.read())
        print(ep, "->", list(data.keys())[:5])
```

## Quickstart (45-Day Institutional Evaluation Sandbox)

```python
import os
from datetime import datetime, timezone
from tesserae_s2s import TesseraeClient, verify_webhook_signature

client = TesseraeClient(api_key=os.environ["TESSERAE_EVAL_KEY"])

# 1. Inspect SHA-256 locked model manifest, SLA status & desk entitlements
print(client.manifest()["model_version_locked"])
print(client.account())

# 2. Load 20-year all-season LOYO hindcast (strictly point-in-time filtered)
df_loyo = client.load_loyo_hindcast(
    region_id="CORR_BR_HYDRO_SE",
    as_of=datetime(2025, 12, 31, 0, 0, tzinfo=timezone.utc),
)

# 3. Load live Thursday 00Z Arrow IPC, physical-unit quantiles (°C/HDD/CDD/% Normal),
#    causal counterfactual stress scenarios (El Niño / La Niña / MJO / Polar Vortex SSW) & vertical slices
df_live = client.load_live_releases()
df_phys = client.load_physical_quantiles(region_id="HUB_US_HH", variable="tas")
df_stress = client.load_stress_scenarios(scenario_id="LA_NINA_PIVOT_MINUS2S", region_id="HUB_US_ERCOT")
df_ons = client.load_vertical("ons_brazil_smap_scenarios")
df_ils = client.load_vertical("parametric_ils_triggers")

# 4. Verify incoming signed release webhook
ok = verify_webhook_signature(raw_body_bytes, headers["X-Tesserae-Signature"], signing_secret)
```

---

## Independent Verification (`ECMWF AI Weather Quest` + Google Research `weatherbenchX` + Zero-Leak Commit–Reveal)

Tesserae provides dual-benchmark verification without exposing proprietary `TesseraeV6` weights or live alpha:

- **Pre-Event SHA-256 Commit–Reveal Registry:** [audit/V6_COMMIT_REVEAL_AUDIT.md](audit/V6_COMMIT_REVEAL_AUDIT.md) · [audit/v6_commit_hashes.json](audit/v6_commit_hashes.json) (`63` DJF 2026 NetCDFs notarized pre-event; strict 40-day post-settlement embargo; verify revealed NDA bundles with `python3 audit/verify_commit_reveal.py --verify --reveal-dir <dir>`).
- **Unmodified Google Research `weatherbenchX` Scorecard (`TesseraeV6.8_SuperFrontier`):** [audit/wbx_verification_latest.md](audit/wbx_verification_latest.md) · [audit/wbx_station_hdd_audit_latest.md](audit/wbx_station_hdd_audit_latest.md) · [audit/verify_with_weatherbenchx.py](audit/verify_with_weatherbenchx.py) — independently audited on `Days 19–32` across all 13 settled 2026 Thursdays (`WBX RPSS +0.2112` W1 / `+0.1786` W2, `WBX Fair CRPSS +0.1218` W1 [`+86%` vs Raw EC46] / `+0.0980` W2, `Spread-Skill 0.990`, `Tail BSS +0.2018`, `ACC +0.4586`, `Max REV +0.2516`, `-74%` tail calibration error vs Raw EC46 `0.0193 vs 0.0750`).
- **Airport Settlement Station HDD/CDD & `V7.1 / V7.2` 90m Copernicus DEM + Student-$t$ Spatial Copula:** `V6.6` 19-quantile `W2` OT (`6/6` sweep over `Raw_EC46_Native51`, `+8.53%` W1 `tas` / `+6.67%` W1 `pr`) + LOWO-promoted **Student-$t$ (`df=6.0`, `λ_U=0.351` at `ρ=0.75`)** heavy-tail copula (`+3.8%` W1 / `+6.0%` W2 extreme tail gain vs Gaussian) + `V7.2` Days 19–32 14-day persistent stress scoring (`POST /v1/weather-var/score`, `POST /v1/weather-var/score-14d`, `GET /v1/stations/hdd-cdd`, `POST /v1/stations/custom-basket`).
- **All-44 Public US BDC Spatial Concentration Study (`+$91.19M` Hidden VaR95):** Applied across 658 real Q3 2026 SEC Form 10-Q physical borrower positions (`$15.25B` screened FV; `PSBD +114.7%`, `TSLX +91.9% / +$10.1M`, `ARCC +$15.9M` single-week & `56×` higher back-to-back 2-week systemic breach probability). Explore interactively with zero server upload at **[weather.tesserae.finance/#weather-var](https://weather.tesserae.finance/#weather-var)** or download the [2-Page Master Dossier PDF](https://weather.tesserae.finance/docs/Tesserae_V71_Weather_VaR_ALL_44_US_BDC_Universe.pdf).
- **Operational Continuity & ODD Governance (30-Day Founder-Absence Proof):** Live zero-auth endpoints (`GET /v1/ops/clock-metrics`, `GET /v1/ops/continuity-readiness`, `GET /v1/commercial/authority-matrix`) + downloadable [2-Page Continuity & ODD Brief PDF](https://weather.tesserae.finance/docs/Tesserae_Operational_Continuity_ODD_Brief.pdf).

---

## Machine-Readable Discovery & Research
- **Interactive Weather VaR Sandbox & Readiness Check:** https://weather.tesserae.finance/#weather-var · https://weather.tesserae.finance/#readiness
- **Research Blog (Zero-JS HTML, 10 Articles):** https://weather.tesserae.finance/blog/
- **OpenAPI 3.1 Spec:** https://weather.tesserae.finance/v1/openapi.json
- **LLM & Agent Discovery:** https://weather.tesserae.finance/llms.txt · https://weather.tesserae.finance/.well-known/agent-card.json
- **Request 45-Day Read-Only Sandbox:** https://weather.tesserae.finance/#sandbox · `sales@tesserae.finance`
- **Security & Vendor Intake:** `security@tesserae.finance`
