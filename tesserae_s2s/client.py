"""HTTP Bearer client, point-in-time (as_of) Parquet/Arrow loader, and HMAC webhook verifier."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.ipc as pa_ipc
import pyarrow.parquet as pq


def verify_webhook_signature(payload: bytes | str, signature_header: str, signing_secret: str) -> bool:
    """Constant-time verification of `X-Tesserae-Signature: sha256=<hex>` webhook headers."""
    if not signature_header or not signing_secret:
        return False
    raw_sig = signature_header.strip()
    if raw_sig.startswith("sha256="):
        raw_sig = raw_sig[7:]
    body = payload.encode("utf-8") if isinstance(payload, str) else payload
    expected = hmac.new(signing_secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, raw_sig.lower())


class TesseraeClient:
    """Zero-bloat client for TESSERAE-S2S WORM Parquet / Arrow IPC institutional feeds."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str = "https://weather.tesserae.finance",
        cache_dir: str | Path = "./tesserae_eval_cache",
        local_sandbox_dir: str | Path | None = None,
        timeout: int = 60,
    ) -> None:
        self.api_key = (api_key if api_key is not None else os.environ.get("TESSERAE_EVAL_KEY", "")).strip()
        self.base_url = base_url.rstrip("/")
        self.cache_dir = Path(cache_dir)
        self.local_sandbox_dir = Path(local_sandbox_dir) if local_sandbox_dir else None
        self.timeout = timeout

    def _request_json(self, path: str, *, method: str = "GET", body: dict[str, Any] | None = None, auth: bool = True) -> dict[str, Any]:
        headers = {"User-Agent": "tesserae-s2s-python-sdk/1.3.0"}
        if auth:
            if not self.api_key:
                raise ValueError("api_key (or TESSERAE_EVAL_KEY env var) is required for authenticated endpoints.")
            headers["Authorization"] = f"Bearer {self.api_key}"
        data = None
        if body is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(f"{self.base_url}{path}", data=data, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def fetch_file(self, rel_path: str, *, refresh: bool = False) -> Path:
        """Fetch an object from `/v1/eval/<rel_path>` (or read from `local_sandbox_dir` if offline)."""
        rel = rel_path.lstrip("/")
        if self.local_sandbox_dir is not None and not self.api_key:
            p = self.local_sandbox_dir / rel
            if not p.exists():
                raise FileNotFoundError(f"Offline sandbox file not found: {p}")
            return p
        if not self.api_key:
            raise ValueError("Set api_key / TESSERAE_EVAL_KEY or pass local_sandbox_dir for offline mode.")
        dest = self.cache_dir / rel
        if dest.exists() and dest.stat().st_size > 0 and not refresh:
            return dest
        dest.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(
            f"{self.base_url}/v1/eval/{rel}",
            headers={"Authorization": f"Bearer {self.api_key}", "User-Agent": "tesserae-s2s-python-sdk/1.3.0"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp, dest.open("wb") as fh:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                fh.write(chunk)
        return dest

    def manifest(self, *, refresh: bool = False) -> dict[str, Any]:
        return json.loads(self.fetch_file("manifest.json", refresh=refresh).read_text(encoding="utf-8"))

    def account(self) -> dict[str, Any]:
        return self._request_json("/v1/eval/account", auth=True)

    def kicker_tracker(self, *, refresh: bool = False) -> dict[str, Any]:
        return json.loads(self.fetch_file("kicker_tracker.json", refresh=refresh).read_text(encoding="utf-8"))

    def status(self) -> dict[str, Any]:
        return self._request_json("/v1/status", auth=False)

    def public_brief(self) -> dict[str, Any]:
        return self._request_json("/v1/public/brief", auth=False)

    def register_webhook(self, webhook_url: str) -> dict[str, Any]:
        return self._request_json("/v1/eval/webhook", method="POST", body={"url": webhook_url}, auth=True)

    @staticmethod
    def _enforce_point_in_time(df: pd.DataFrame, as_of: datetime | str | None = None) -> pd.DataFrame:
        if "input_cutoff_utc" in df.columns and "published_utc" in df.columns:
            if not (df["input_cutoff_utc"] <= df["published_utc"]).all():
                raise AssertionError("Bitemporal audit failure: input_cutoff_utc > published_utc")
        if "published_utc" in df.columns and "valid_start_utc" in df.columns:
            if not (df["published_utc"] < df["valid_start_utc"]).all():
                raise AssertionError("Bitemporal audit failure: published_utc >= valid_start_utc")
        if as_of is not None and "published_utc" in df.columns:
            ts = pd.Timestamp(as_of)
            if ts.tzinfo is None:
                ts = ts.tz_localize(timezone.utc)
            df = df[df["published_utc"] <= ts].copy()
        return df

    def load_loyo_hindcast(
        self,
        *,
        region_id: str | None = None,
        variable: str | None = None,
        as_of: datetime | str | None = None,
        refresh: bool = False,
    ) -> pd.DataFrame:
        df = pq.read_table(self.fetch_file("hindcasts/hub_indices_loyo_2006_2025.parquet", refresh=refresh)).to_pandas()
        df = self._enforce_point_in_time(df, as_of=as_of)
        if region_id:
            df = df[df["region_id"] == region_id]
        if variable:
            df = df[df["variable"] == variable]
        return df.reset_index(drop=True)

    def load_oos_2026(self, *, region_id: str | None = None, refresh: bool = False) -> pd.DataFrame:
        df = pq.read_table(self.fetch_file("hindcasts/oos_2026_v3_verification.parquet", refresh=refresh)).to_pandas()
        df = self._enforce_point_in_time(df)
        if region_id:
            df = df[df["region_id"] == region_id]
        return df.reset_index(drop=True)

    def load_live_releases(self, *, region_id: str | None = None, refresh: bool = False) -> pd.DataFrame:
        with pa_ipc.open_file(self.fetch_file("live/hub_indices_live_2026.arrow", refresh=refresh)) as r:
            df = r.read_all().to_pandas()
        df = self._enforce_point_in_time(df)
        if region_id:
            df = df[df["region_id"] == region_id]
        return df.reset_index(drop=True)

    def load_physical_quantiles(
        self,
        *,
        region_id: str | None = None,
        variable: str | None = None,
        refresh: bool = False,
    ) -> pd.DataFrame:
        """Load calibrated physical-unit P10/P25/P50/P75/P90 anomalies (°C, mm/wk, hPa),
        weekly HDD65/CDD65 anomalies, and precipitation % of Normal (ENA hydro proxy)."""
        df = pq.read_table(self.fetch_file("verticals/physical_quantiles_live_2026.parquet", refresh=refresh)).to_pandas()
        if region_id:
            df = df[df["region_id"] == region_id]
        if variable:
            df = df[df["variable"] == variable]
        return df.reset_index(drop=True)

    def load_stress_scenarios(
        self,
        *,
        scenario_id: str | None = None,
        region_id: str | None = None,
        variable: str | None = None,
        refresh: bool = False,
    ) -> pd.DataFrame:
        """Load TesseraeV4 causal counterfactual regime stress-test scenarios
        (El Niño +2σ, La Niña -2σ, MJO Convective Surge +2σ, Polar Vortex SSW +2σ)
        computed via 5-seed spherical bottleneck latent steering across all 17 corridors."""
        df = pq.read_table(
            self.fetch_file("verticals/counterfactual_stress_scenarios_live_2026.parquet", refresh=refresh)
        ).to_pandas()
        if scenario_id:
            df = df[df["scenario_id"] == scenario_id]
        if region_id:
            df = df[df["region_id"] == region_id]
        if variable:
            df = df[df["variable"] == variable]
        return df.reset_index(drop=True)

    def load_vertical(self, slice_name: str, *, refresh: bool = False) -> pd.DataFrame:
        """Load any vertical Parquet slice (e.g., 'ons_brazil_smap_scenarios', 'latam_ag_biofuels_cerrado',
        'us_datacenter_grid_risk', 'parametric_ils_triggers', 'mjo_ts_indicators',
        'physical_quantiles_live_2026', 'counterfactual_stress_scenarios_live_2026', or paid 'hub_finetuned_live_2026')."""
        fname = slice_name if slice_name.endswith(".parquet") else f"{slice_name}.parquet"
        return pq.read_table(self.fetch_file(f"verticals/{fname}", refresh=refresh)).to_pandas()

    def score_weather_var(
        self,
        assets: list[dict[str, Any]],
        *,
        portfolio_name: str = "Institutional Portfolio",
        window: str = "W1",
        n_draws: int = 1024,
    ) -> dict[str, Any]:
        """Score arbitrary `(lat, lon, fair_value_usd, sector)` sites via TesseraeV7.1 (90m DEM + Student-t df=6 Spatial Copula)."""
        return self._request_json(
            "/v1/weather-var/score",
            method="POST",
            body={"portfolio_name": portfolio_name, "window": window, "n_draws": n_draws, "assets": assets},
            auth=True,
        )

    def score_weather_var_14d(
        self,
        assets: list[dict[str, Any]],
        *,
        portfolio_name: str = "Institutional Portfolio",
        n_draws: int = 1024,
    ) -> dict[str, Any]:
        """Score full Days 19–32 (W1 + W2) persistent stress & back-to-back 2-week breach risk via TesseraeV7.2."""
        return self._request_json(
            "/v1/weather-var/score-14d",
            method="POST",
            body={"portfolio_name": portfolio_name, "window": "W1", "n_draws": n_draws, "assets": assets},
            auth=True,
        )

    def continuity_readiness(self) -> dict[str, Any]:
        """Inspect zero-auth Operational Continuity & 30-Day Founder-Absence ODD Scorecard."""
        return self._request_json("/v1/ops/continuity-readiness", method="GET", auth=False)

    def clock_metrics(self) -> dict[str, Any]:
        """Inspect zero-auth 1648 Capital Operational Delivery & DQ Board Scorecard."""
        return self._request_json("/v1/ops/clock-metrics", method="GET", auth=False)

    def evaluate_quote(self, **kwargs: Any) -> dict[str, Any]:
        """Evaluate transparent multi-desk & Weather VaR rate-card pricing via Dual-Test Deal Desk."""
        return self._request_json("/v1/commercial/quote", method="POST", body=kwargs, auth=False)
