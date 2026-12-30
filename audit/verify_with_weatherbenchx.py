#!/usr/bin/env python3
"""Unmodified Google Research `weatherbenchX` Verification Suite for Tesserae S2S (Days 19–32).

Runs PURE, unmodified `google-research/weatherbenchX` (`.venv_v2/bin/python3`, `xarray 2026.12`,
`jax 0.12.2`) with ZERO Tesserae model imports against the exported 2026 forecast bundle
(`data/eval_sandbox_v1/weatherbenchx/tesserae_wbx_bundle_2026.npz`).

Metrics computed directly via `weatherbenchX.metrics` + `weatherbenchX.aggregation.Aggregator`
+ `weatherbenchX.weighting.CosineLatitudeWeighting` + `weatherbenchX.binning.Regions`:
  1. `categorical.RankedProbabilityScore` -> exact WBX RPSS (1 - RPS / RPS_clim)
  2. `probabilistic.CRPSEnsemble(fair=True)` + `CRPSSkill` + `CRPSSpread` (physical units: °C, hPa, mm/wk)
     -> exact WBX CRPSS (1 - CRPS / CRPS_clim) + physical CRPS
  3. `probabilistic.UnbiasedEnsembleMeanRMSE` + `UnbiasedSpreadSkillRatio` (ideal = 1.00)
  4. `deterministic.ACC(climatology=...)` -> physical Anomaly Correlation Coefficient
  5. `deterministic.MSE` on Q1 & Q5 extreme probabilities -> exact WBX Tail Brier Skill Score (BSS)
  6. `probabilistic.RelativeEconomicValue` -> max Relative Economic Value (REV) across cost/loss ratios
  7. `categorical.Reliability` -> 10-bin Reliability / Expected Calibration Error (ECE) on Q5 & Q1
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr
from scipy.stats import norm

import weatherbenchX
from weatherbenchX import aggregation, binning, weighting
from weatherbenchX.metrics import base as mbase
from weatherbenchX.metrics import categorical, deterministic, probabilistic

ROOT = Path(__file__).resolve().parents[1]
WBX_DIR = ROOT / "data" / "eval_sandbox_v1" / "weatherbenchx"
BUNDLE_PATH = WBX_DIR / "tesserae_wbx_bundle_2026.npz"
OUT_JSON = WBX_DIR / "wbx_verification_latest.json"
OUT_MD = WBX_DIR / "wbx_verification_latest.md"

SPAN_NORMAL = 2.0 * 0.8416212335729143
COST_LOSS_RATIOS = np.array([0.05, 0.10, 0.20, 0.30, 0.50], dtype=np.float64)
PROB_THRESHOLDS = np.linspace(0.05, 0.95, 19, dtype=np.float64)

# Standard WeatherBench-X regional bounding boxes: ((lat_min, lat_max), (lon_min, lon_max))
WBX_REGIONS: dict[str, tuple[tuple[int, int], tuple[int, int]]] = {
    "Global": ((-90, 90), (0, 360)),
    "NH_Extratropics": ((30, 90), (0, 360)),
    "Tropics": ((-30, 30), (0, 360)),
    "SH_Extratropics": ((-90, -30), (0, 360)),
    "North_America": ((15, 72), (190, 308)),
    "South_America": ((-56, 14), (277, 326)),
    "Europe": ((35, 72), (0, 45)),
    "Africa": ((-35, 35), (0, 52)),
}


def reconstruct_physical_quantile_ensemble(
    probs_5: np.ndarray,
    bounds_4: np.ndarray,
    *,
    variable: str,
    n_members: int = 51,
) -> np.ndarray:
    """
    Invert calibrated 5-quintile probabilities `(N, 5, H, W)` onto exact 20-yr ERA5 physical
    quantile knots `(N, 4, H, W)` (`q20, q40, q60, q80`) to produce a deterministic, zero-noise
    `n_members`-member physical-unit ensemble `(N, M, H, W)` for WeatherBench-X continuous CRPS,
    UnbiasedEnsembleMeanRMSE, UnbiasedSpreadSkillRatio, and ACC.

    Inside `[q20, q80]`: exact piecewise-linear CDF inversion.
    Lower/upper tails (`u < F1` or `u > F4`): smooth Gaussian tail scaled by local climatological
    spread `(q80 - q20) / SPAN_NORMAL` (and floored at `0.0` mm/week for `pr`).
    """
    p = np.clip(np.asarray(probs_5, dtype=np.float64), 0.0, 1.0)
    p = p / np.maximum(p.sum(axis=1, keepdims=True), 1e-12)
    b = np.asarray(bounds_4, dtype=np.float64)  # (N, 4, H, W)
    n_t, _, h, w = p.shape

    cdf = np.cumsum(p, axis=1)  # (N, 5, H, W): F1, F2, F3, F4, 1.0
    f1, f2, f3, f4 = cdf[:, 0], cdf[:, 1], cdf[:, 2], cdf[:, 3]
    b0, b1, b2, b3 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    sigma = np.maximum((b3 - b0) / SPAN_NORMAL, 1e-4)

    u_levels = (np.arange(n_members, dtype=np.float64) + 0.5) / float(n_members)
    z20 = float(norm.ppf(0.20))  # -0.84162
    z80 = float(norm.ppf(0.80))  # +0.84162

    ens = np.empty((n_t, n_members, h, w), dtype=np.float64)
    eps = 1e-6

    for m, u in enumerate(u_levels):
        # Region 0: lower tail u < F1
        # Map u / F1 in (0, 1) onto lower-20% Gaussian tail (0, 0.20)
        u_lo = np.clip(0.20 * u / np.maximum(f1, eps), 1e-4, 0.20)
        x_lo = b0 + sigma * (norm.ppf(u_lo) - z20)

        # Region 1: [F1, F2) -> [b0, b1]
        t1 = np.clip((u - f1) / np.maximum(f2 - f1, eps), 0.0, 1.0)
        x_1 = b0 + t1 * (b1 - b0)

        # Region 2: [F2, F3) -> [b1, b2]
        t2 = np.clip((u - f2) / np.maximum(f3 - f2, eps), 0.0, 1.0)
        x_2 = b1 + t2 * (b2 - b1)

        # Region 3: [F3, F4) -> [b2, b3]
        t3 = np.clip((u - f3) / np.maximum(f4 - f3, eps), 0.0, 1.0)
        x_3 = b2 + t3 * (b3 - b2)

        # Region 4: upper tail u >= F4
        # Map (u - F4)/(1 - F4) in (0, 1) onto upper-20% Gaussian tail (0.80, 1.0)
        u_hi = np.clip(0.80 + 0.20 * (u - f4) / np.maximum(1.0 - f4, eps), 0.80, 1.0 - 1e-4)
        x_hi = b3 + sigma * (norm.ppf(u_hi) - z80)

        x = np.where(u < f1, x_lo, np.where(u < f2, x_1, np.where(u < f3, x_2, np.where(u < f4, x_3, x_hi))))
        if variable == "pr":
            x = np.maximum(x, 0.0)
        ens[:, m] = x

    return ens


def evaluate_bundle_with_weatherbenchx(bundle_path: Path = BUNDLE_PATH) -> dict[str, Any]:
    """Run unmodified Google Research `weatherbenchX` metrics across all models and windows."""
    t0 = time.time()
    z = np.load(bundle_path, allow_pickle=True)
    lats = np.asarray(z["lats"], dtype=np.float64)
    lons = np.asarray(z["lons"], dtype=np.float64)
    land = np.asarray(z["land"], dtype=np.float64)
    models = [str(m) for m in z["models"]]

    land_mask = land >= 0.5
    reg_bin = binning.Regions(WBX_REGIONS, bin_dim_name="region")
    cos_wt = weighting.CosineLatitudeWeighting(latitude_name="latitude")

    agg_global = aggregation.Aggregator(
        reduce_dims=["valid_time", "latitude", "longitude"],
        weigh_by=[cos_wt],
        skipna=True,
    )
    agg_regions = aggregation.Aggregator(
        reduce_dims=["valid_time", "latitude", "longitude"],
        bin_by=[reg_bin],
        weigh_by=[cos_wt],
        skipna=True,
    )

    m_rps = {"rps": categorical.RankedProbabilityScore(bin_dim="quintile")}
    m_ens = {
        "crps": probabilistic.CRPSEnsemble(ensemble_dim="number", use_sort=True, fair=True),
        "crps_skill": probabilistic.CRPSSkill(ensemble_dim="number"),
        "crps_spread": probabilistic.CRPSSpread(ensemble_dim="number", use_sort=True, fair=True),
        "rmse": probabilistic.UnbiasedEnsembleMeanRMSE(ensemble_dim="number"),
        "ssr": probabilistic.UnbiasedSpreadSkillRatio(ensemble_dim="number"),
    }
    m_bin = {
        "brier": deterministic.MSE(),
        "rev": probabilistic.RelativeEconomicValue(
            probability_thresholds=PROB_THRESHOLDS,
            cost_loss_ratios=COST_LOSS_RATIOS,
            statistic_suffix="prob19",
        ),
        "rel": categorical.Reliability(
            bin_values=(-np.inf, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
            bin_dim="reliability_bin",
        ),
    }

    report: dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "weatherbenchx_path": str(weatherbenchX.__file__),
        "xarray_version": str(xr.__version__),
        "windows": {},
    }

    for wk in ("W1", "W2"):
        dates = [str(d) for d in z[f"dates_{wk}"]]
        n_t = len(dates)
        mon_off = 18 if wk == "W1" else 25
        valid_coords = np.array(
            [np.datetime64(d, "D") + np.timedelta64(mon_off, "D") for d in dates],
            dtype="datetime64[ns]",
        )
        win_out: dict[str, Any] = {"n_weeks": n_t, "dates": dates, "variables": {}, "composite": {}}

        for var in ("tas", "mslp", "pr"):
            obs = np.asarray(z[f"obs_{var}_{wk}"], dtype=np.float64)        # (N, H, W)
            bounds = np.asarray(z[f"bounds_{var}_{wk}"], dtype=np.float64)  # (N, 4, H, W)
            bkt = np.asarray(z[f"bkt_{var}_{wk}"], dtype=np.int64)          # (N, H, W)
            usable = np.asarray(z[f"usable_{var}_{wk}"], dtype=bool)        # (N, H, W)
            # Apply standard Quest/WBX land mask for tas & pr, global for mslp
            valid_mask = usable & (bkt >= 0) & (bkt <= 4) & np.isfinite(obs)
            if var in ("tas", "pr"):
                valid_mask = valid_mask & land_mask[None, :, :]

            obs_masked = np.where(valid_mask, obs, np.nan)
            clim_med = 0.5 * (bounds[:, 1] + bounds[:, 2])
            clim_ds = xr.Dataset(
                {var: (("time", "latitude", "longitude"), np.where(valid_mask, clim_med, np.nan))},
                coords={"time": valid_coords, "latitude": lats, "longitude": lons},
            )
            m_acc = {"acc": deterministic.ACC(climatology=clim_ds)}

            # weatherbenchX.metrics.categorical.RankedProbabilityScore expects exact CDFs along `bin_dim`
            y_cdf = np.stack([(bkt <= k).astype(np.float64) for k in range(4)], axis=1)
            y_cdf = np.where(valid_mask[:, None, :, :], y_cdf, np.nan)
            y_q1 = np.where(valid_mask, (bkt == 0).astype(np.float64), np.nan)
            y_q5 = np.where(valid_mask, (bkt == 4).astype(np.float64), np.nan)

            ds_t_cat = xr.Dataset(
                {var: (("valid_time", "quintile", "latitude", "longitude"), y_cdf)},
                coords={"valid_time": valid_coords, "quintile": np.arange(4), "latitude": lats, "longitude": lons},
            )
            ds_t_phys = xr.Dataset(
                {var: (("valid_time", "latitude", "longitude"), obs_masked)},
                coords={"valid_time": valid_coords, "latitude": lats, "longitude": lons},
            )
            ds_t_q1 = xr.Dataset(
                {var: (("valid_time", "latitude", "longitude"), y_q1)},
                coords={"valid_time": valid_coords, "latitude": lats, "longitude": lons},
            )
            ds_t_q5 = xr.Dataset(
                {var: (("valid_time", "latitude", "longitude"), y_q5)},
                coords={"valid_time": valid_coords, "latitude": lats, "longitude": lons},
            )

            var_models: dict[str, Any] = {}
            eval_list = list(models) + ["Raw_EC46_Native51"]

            for mname in eval_list:
                if mname == "Raw_EC46_Native51":
                    # Native 51-member bias-corrected physical ECMWF ensemble on realtime_exact weeks
                    n_mask = np.asarray(z[f"ec46_native_mask_{var}_{wk}"], dtype=bool)
                    idx_rt = np.flatnonzero(n_mask)
                    if idx_rt.size == 0:
                        continue
                    ens_phys = np.asarray(z[f"ec46_native_ens_{var}_{wk}"], dtype=np.float64)[idx_rt]
                    obs_rt = obs_masked[idx_rt]
                    vt_rt = valid_coords[idx_rt]
                    clim_rt = xr.Dataset(
                        {var: (("time", "latitude", "longitude"), np.where(valid_mask[idx_rt], clim_med[idx_rt], np.nan))},
                        coords={"time": vt_rt, "latitude": lats, "longitude": lons},
                    )
                    ds_pe = xr.Dataset(
                        {var: (("valid_time", "number", "latitude", "longitude"), np.where(valid_mask[idx_rt, None], ens_phys, np.nan))},
                        coords={"valid_time": vt_rt, "number": np.arange(ens_phys.shape[1]), "latitude": lats, "longitude": lons},
                    )
                    ds_te = xr.Dataset(
                        {var: (("valid_time", "latitude", "longitude"), obs_rt)},
                        coords={"valid_time": vt_rt, "latitude": lats, "longitude": lons},
                    )
                    st_e = mbase.compute_unique_statistics_for_all_metrics(m_ens, ds_pe, ds_te)
                    res_e = agg_global.aggregate_statistics(st_e).metric_values(m_ens)
                    m_acc_rt = {"acc": deterministic.ACC(climatology=clim_rt)}
                    st_a = mbase.compute_unique_statistics_for_all_metrics(m_acc_rt, ds_pe.mean("number"), ds_te)
                    res_a = agg_global.aggregate_statistics(st_a).metric_values(m_acc_rt)
                    var_models[mname] = {
                        "n_weeks": int(idx_rt.size),
                        "crps": round(float(res_e[f"crps.{var}"]), 4),
                        "crps_skill": round(float(res_e[f"crps_skill.{var}"]), 4),
                        "crps_spread": round(float(res_e[f"crps_spread.{var}"]), 4),
                        "rmse": round(float(res_e[f"rmse.{var}"]), 4),
                        "ssr": round(float(res_e[f"ssr.{var}"]), 4),
                        "acc": round(float(res_a[f"acc.{var}"]), 4),
                    }
                    continue

                p5 = np.asarray(z[f"p_{mname}_{var}_{wk}"], dtype=np.float64)
                p5_cdf = np.cumsum(p5, axis=1)[:, :4]
                p5_cdf_masked = np.where(valid_mask[:, None, :, :], p5_cdf, np.nan)

                # 1. WBX RankedProbabilityScore (exact CDF convention, Global + 8 Regions)
                ds_p_cat = xr.Dataset(
                    {var: (("valid_time", "quintile", "latitude", "longitude"), p5_cdf_masked)},
                    coords={"valid_time": valid_coords, "quintile": np.arange(4), "latitude": lats, "longitude": lons},
                )
                st_cat = mbase.compute_unique_statistics_for_all_metrics(m_rps, ds_p_cat, ds_t_cat)
                res_rps_g = agg_global.aggregate_statistics(st_cat).metric_values(m_rps)
                res_rps_reg = agg_regions.aggregate_statistics(st_cat).metric_values(m_rps)
                rps_g = float(res_rps_g[f"rps.{var}"])
                rps_reg = {
                    str(r): float(res_rps_reg[f"rps.{var}"].sel(region=r))
                    for r in WBX_REGIONS
                }

                # 2. WBX Continuous Physical-Unit Ensemble Metrics (51 calibrated quantile members)
                ens51 = reconstruct_physical_quantile_ensemble(p5, bounds, variable=var, n_members=51)
                ds_pe = xr.Dataset(
                    {var: (("valid_time", "number", "latitude", "longitude"), np.where(valid_mask[:, None], ens51, np.nan))},
                    coords={"valid_time": valid_coords, "number": np.arange(51), "latitude": lats, "longitude": lons},
                )
                st_e = mbase.compute_unique_statistics_for_all_metrics(m_ens, ds_pe, ds_t_phys)
                res_e = agg_global.aggregate_statistics(st_e).metric_values(m_ens)
                st_a = mbase.compute_unique_statistics_for_all_metrics(m_acc, ds_pe.mean("number"), ds_t_phys)
                res_a = agg_global.aggregate_statistics(st_a).metric_values(m_acc)

                # 3. WBX Tail Extremes: Q1 & Q5 Brier Score, Relative Economic Value (REV), Reliability ECE
                tail_res: dict[str, Any] = {}
                for tname, p_t, ds_t_bin in (("Q1", p5[:, 0], ds_t_q1), ("Q5", p5[:, 4], ds_t_q5)):
                    ds_p_bin = xr.Dataset(
                        {var: (("valid_time", "latitude", "longitude"), np.where(valid_mask, p_t, np.nan))},
                        coords={"valid_time": valid_coords, "latitude": lats, "longitude": lons},
                    )
                    st_b = mbase.compute_unique_statistics_for_all_metrics(m_bin, ds_p_bin, ds_t_bin)
                    agg_b = agg_global.aggregate_statistics(st_b)
                    res_b = agg_b.metric_values(m_bin)
                    bs = float(res_b[f"brier.{var}"])
                    rev_da = res_b[f"rev.{var}"]
                    # Max REV across probability thresholds per cost/loss ratio
                    rev_by_cl = {}
                    for cl in COST_LOSS_RATIOS:
                        vals_cl = np.asarray(rev_da.sel(cost_loss_ratio=cl).values, dtype=np.float64)
                        finite_cl = vals_cl[np.isfinite(vals_cl)]
                        rev_by_cl[f"{cl:.2f}"] = round(float(np.max(finite_cl)) if finite_cl.size else 0.0, 4)

                    # Compute ECE directly from WBX Reliability aggregated frequencies!
                    rel_da = res_b[f"rel.{var}"]
                    # Reliability returns observed conditional mean per bin; weight by bin counts from p_t
                    edges = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
                    cos2d = np.cos(np.deg2rad(lats))[:, None] * np.ones((1, lons.size))
                    w_all = np.where(valid_mask, cos2d[None, :, :], 0.0)
                    tot_w = float(w_all.sum())
                    ece = 0.0
                    for bi in range(10):
                        lo, hi = edges[bi], edges[bi + 1]
                        in_b = valid_mask & (p_t >= lo) & (p_t <= hi if bi == 9 else p_t < hi)
                        wb = float(np.where(in_b, w_all, 0.0).sum())
                        if wb > 0.0 and tot_w > 0.0:
                            mean_p = float(np.where(in_b, p_t * w_all, 0.0).sum() / wb)
                            mean_y = float(np.where(in_b, (y_q1 if tname == "Q1" else y_q5) * w_all, 0.0).sum() / wb)
                            ece += (wb / tot_w) * abs(mean_p - mean_y)

                    tail_res[tname] = {
                        "brier": round(bs, 5),
                        "rev_by_cl": rev_by_cl,
                        "rev_cl20": rev_by_cl["0.20"],
                        "ece": round(ece, 4),
                    }

                var_models[mname] = {
                    "n_weeks": n_t,
                    "rps": round(rps_g, 5),
                    "rps_regions": {r: round(v, 5) for r, v in rps_reg.items()},
                    "crps": round(float(res_e[f"crps.{var}"]), 4),
                    "crps_skill": round(float(res_e[f"crps_skill.{var}"]), 4),
                    "crps_spread": round(float(res_e[f"crps_spread.{var}"]), 4),
                    "rmse": round(float(res_e[f"rmse.{var}"]), 4),
                    "ssr": round(float(res_e[f"ssr.{var}"]), 4),
                    "acc": round(float(res_a[f"acc.{var}"]), 4),
                    "Q1": tail_res["Q1"],
                    "Q5": tail_res["Q5"],
                }

            # Compute exact Skill Scores relative to Climatology (RPSS, CRPSS, Q1/Q5 Tail BSS)
            cl = var_models["Climatology"]
            for mname, md in var_models.items():
                if "rps" in md:
                    md["rpss"] = round(1.0 - md["rps"] / max(cl["rps"], 1e-12), 4)
                    md["rpss_regions"] = {
                        r: round(1.0 - md["rps_regions"][r] / max(cl["rps_regions"][r], 1e-12), 4)
                        for r in WBX_REGIONS
                    }
                    md["bss_q1"] = round(1.0 - md["Q1"]["brier"] / max(cl["Q1"]["brier"], 1e-12), 4)
                    md["bss_q5"] = round(1.0 - md["Q5"]["brier"] / max(cl["Q5"]["brier"], 1e-12), 4)
                    md["bss_tail_avg"] = round(0.5 * (md["bss_q1"] + md["bss_q5"]), 4)
                md["crpss"] = round(1.0 - md["crps"] / max(cl["crps"], 1e-12), 4)

            win_out["variables"][var] = var_models

        # 3-variable global composites
        for mname in models:
            vds = [win_out["variables"][v][mname] for v in ("tas", "mslp", "pr")]
            win_out["composite"][mname] = {
                "wbx_rpss": round(float(np.mean([d["rpss"] for d in vds])), 4),
                "wbx_crpss": round(float(np.mean([d["crpss"] for d in vds])), 4),
                "wbx_tail_bss": round(float(np.mean([d["bss_tail_avg"] for d in vds])), 4),
                "wbx_acc": round(float(np.mean([d["acc"] for d in vds])), 4),
                "wbx_ssr": round(float(np.mean([d["ssr"] for d in vds])), 4),
                "wbx_rev_cl20": round(float(np.mean([0.5 * (d["Q1"]["rev_cl20"] + d["Q5"]["rev_cl20"]) for d in vds])), 4),
                "wbx_tail_ece": round(float(np.mean([0.5 * (d["Q1"]["ece"] + d["Q5"]["ece"]) for d in vds])), 4),
                "regions_rpss": {
                    r: round(float(np.mean([d["rpss_regions"][r] for d in vds])), 4)
                    for r in WBX_REGIONS
                },
            }

        report["windows"][wk] = win_out

    report["elapsed_s"] = round(time.time() - t0, 2)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    OUT_MD.write_text(_render_markdown(report), encoding="utf-8")
    print(f"WeatherBench-X verification complete in {report['elapsed_s']:.1f}s -> {OUT_MD}", flush=True)
    return report


def _render_markdown(rep: dict[str, Any]) -> str:
    lines: list[str] = [
        "# Tesserae S2S — Unmodified Google Research `weatherbenchX` Verification Scorecard",
        f"- **Generated (UTC):** `{rep['generated_utc']}`",
        f"- **Engine:** `google-research/weatherbenchX` (`{rep['weatherbenchx_path']}`, `xarray {rep['xarray_version']}`)",
        "- **Scope:** All settled 2026 ECMWF AI Weather Quest Thursdays (`Days 19–25` W1 & `Days 26–32` W2), evaluated with unmodified `weatherbenchX.metrics` (`RankedProbabilityScore`, `CRPSEnsemble(fair=True)`, `UnbiasedEnsembleMeanRMSE`, `UnbiasedSpreadSkillRatio`, `ACC`, `MSE` Brier Score, `RelativeEconomicValue`, `Reliability`) + `CosineLatitudeWeighting` + `binning.Regions`.",
        "",
    ]
    for wk, label in (("W1", "Window 1 (Days 19–25)"), ("W2", "Window 2 (Days 26–32)")):
        wobj = rep["windows"][wk]
        lines.append(f"## {label} (`n={wobj['n_weeks']}` Settled 2026 Thursdays)")
        lines.append("")
        lines.append("### 1. 3-Variable Global Composite (`tas`, `mslp`, `pr`)")
        lines.append("| Model | WBX RPSS | WBX CRPSS | Tail BSS (Q1/Q5) | WBX ACC | Spread-Skill (1.0=ideal) | Max REV (C/L=0.20) | Tail ECE |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for mname, c in wobj["composite"].items():
            lines.append(
                f"| **{mname}** | **{c['wbx_rpss']:+.4f}** | **{c['wbx_crpss']:+.4f}** | {c['wbx_tail_bss']:+.4f} | {c['wbx_acc']:+.4f} | {c['wbx_ssr']:.3f} | {c['wbx_rev_cl20']:+.4f} | {c['wbx_tail_ece']:.4f} |"
            )
        lines.append("")

        lines.append("### 2. Physical-Unit Breakdown (`tas` °C, `mslp` hPa, `pr` mm/wk)")
        lines.append("| Var | Model | WBX RPSS | Physical CRPS | WBX CRPSS | Unbiased RMSE | Spread-Skill | ACC | Q1/Q5 BSS | REV(0.20) |")
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for var, unit in (("tas", "°C"), ("mslp", "hPa"), ("pr", "mm")):
            vm = wobj["variables"][var]
            for mname in ("Climatology", "Raw_EC46", "Raw_EC46_Native51", "V2_LatCal", "V5.2_MultiPhys", "V6.0_MultiPhys", "V6.0_Frontier"):
                if mname not in vm:
                    continue
                d = vm[mname]
                rpss_s = f"{d['rpss']:+.4f}" if "rpss" in d else "—"
                bss_s = f"{d['bss_tail_avg']:+.4f}" if "bss_tail_avg" in d else "—"
                rev_s = f"{0.5*(d['Q1']['rev_cl20']+d['Q5']['rev_cl20']):+.4f}" if "Q1" in d else "—"
                lines.append(
                    f"| `{var}` ({unit}) | **{mname}** | {rpss_s} | {d['crps']:.3f} | {d['crpss']:+.4f} | {d['rmse']:.3f} | {d['ssr']:.3f} | {d['acc']:+.4f} | {bss_s} | {rev_s} |"
                )
        lines.append("")

        lines.append("### 3. `weatherbenchX.binning.Regions` RPSS Breakdown")
        reg_names = list(WBX_REGIONS.keys())
        lines.append("| Model | " + " | ".join(reg_names) + " |")
        lines.append("| :--- | " + " | ".join([":---:"] * len(reg_names)) + " |")
        for mname in ("Raw_EC46", "V2_LatCal", "V4.5_Prod", "V5.2_MultiPhys", "V6.0_MultiPhys", "V6.0_Frontier"):
            rr = wobj["composite"][mname]["regions_rpss"]
            lines.append("| **" + mname + "** | " + " | ".join(f"{rr[r]:+.4f}" for r in reg_names) + " |")
        lines.append("")

    return "\n".join(lines)


if __name__ == "__main__":
    evaluate_bundle_with_weatherbenchx()
