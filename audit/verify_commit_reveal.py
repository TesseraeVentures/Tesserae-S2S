#!/usr/bin/env python3
"""Zero-Leak SHA-256 Commit-Reveal Notarization & Verification Registry for TesseraeV6.

Proves `TesseraeV6.0_Frontier` forecast integrity and unmodified Google Research `weatherbenchX`
verification WITHOUT ever exposing live forecasts, model weights, or proprietary code:

  1. COMMIT (pre-event, every Thursday before 18:00 UTC):
     Computes SHA-256 digests of closed `data/slot6_v6_private/*.nc` files, groups them by
     `init_date` with a deterministic weekly Merkle-style root hash, and writes ONLY public-safe
     metadata + 64-char hashes (`v6_commit_hashes.json` & `V6_COMMIT_REVEAL_AUDIT.md`).
     Zero forecast values, signals, or weights appear anywhere in the public registry.

  2. EMBARGO GUARD (`>= 40` days post-init):
     Enforces a strict fail-closed settlement embargo (`reveal_eligible_date = init_date + 40d`,
     strictly after Days 26–32 Window 2 has fully settled in ERA5T and traded markets).

  3. VERIFY (post-settlement, NDA Data Room or delayed audit):
     Any third party runs `--verify --reveal-dir <dir>` to prove byte-for-byte that the settled
     NetCDFs match the pre-event committed hashes, then scores them with unmodified
     `google-research/weatherbenchX` (`scripts/verify_tesserae_weatherbenchx.py`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_V6_DIR = ROOT / "data" / "slot6_v6_private"
DEFAULT_OUT_DIR = ROOT / "data" / "eval_sandbox_v1" / "weatherbenchx"
DEFAULT_REGISTRY_JSON = DEFAULT_OUT_DIR / "v6_commit_hashes.json"
DEFAULT_REGISTRY_MD = DEFAULT_OUT_DIR / "V6_COMMIT_REVEAL_AUDIT.md"

EMBARGO_DAYS = 40  # Strictly past W2 (init + 32d) + ERA5T settlement buffer
_NC_RE = re.compile(r"^(tas|mslp|pr|MJO|TS)_(\d{8})_p([12])_Tesserae_([A-Za-z0-9._-]+)\.nc$")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_week_root_hash(file_hashes: dict[str, str]) -> str:
    """Deterministic SHA-256 root over sorted `filename:sha256` pairs for single-hash notarization."""
    payload = "\n".join(f"{name}:{digest}" for name, digest in sorted(file_hashes.items())).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def parse_v6_filename(filename: str) -> dict[str, Any] | None:
    m = _NC_RE.match(filename)
    if not m:
        return None
    var, ymd, win, model = m.groups()
    init_d = date(int(ymd[:4]), int(ymd[4:6]), int(ymd[6:8]))
    w1_end = init_d + timedelta(days=24)
    w2_end = init_d + timedelta(days=31)
    reveal_d = init_d + timedelta(days=EMBARGO_DAYS)
    return {
        "variable": var,
        "init_date": init_d.isoformat(),
        "window": f"p{win}",
        "model": model,
        "window_end_date": (w1_end if win == "1" else w2_end).isoformat(),
        "reveal_eligible_date": reveal_d.isoformat(),
    }


def build_commit_registry(
    v6_dir: Path = DEFAULT_V6_DIR,
    *,
    as_of_date: date | None = None,
    existing_registry_path: Path | None = None,
) -> dict[str, Any]:
    """Scan `v6_dir` and produce a strictly zero-leak SHA-256 commit registry."""
    now_utc = datetime.now(timezone.utc)
    today_d = as_of_date or now_utc.date()

    # Preserve original first_committed_utc timestamps if re-running on existing weeks
    prev_committed: dict[str, str] = {}
    if existing_registry_path and existing_registry_path.exists():
        try:
            old = json.loads(existing_registry_path.read_text(encoding="utf-8"))
            for wk, wobj in old.get("weeks", {}).items():
                for fname, fobj in wobj.get("files", {}).items():
                    if "sha256" in fobj and "committed_utc" in fobj:
                        prev_committed[f"{fname}:{fobj['sha256']}"] = str(fobj["committed_utc"])
        except Exception:
            pass

    weeks: dict[str, dict[str, Any]] = {}
    total_files = 0
    for p in sorted(v6_dir.glob("*.nc")):
        meta = parse_v6_filename(p.name)
        if meta is None:
            continue
        digest = sha256_file(p)
        stat = p.stat()
        mtime_utc = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat()
        committed_utc = prev_committed.get(f"{p.name}:{digest}", mtime_utc)
        init_s = meta["init_date"]
        reveal_d = date.fromisoformat(meta["reveal_eligible_date"])
        status = "SETTLED_REVEAL_ELIGIBLE" if today_d >= reveal_d else "EMBARGOED_LIVE_ALPHA"

        wk_entry = weeks.setdefault(
            init_s,
            {
                "init_date": init_s,
                "model": meta["model"],
                "reveal_eligible_date": meta["reveal_eligible_date"],
                "embargo_status": status,
                "file_count": 0,
                "week_root_sha256": "",
                "files": {},
            },
        )
        wk_entry["files"][p.name] = {
            "variable": meta["variable"],
            "window": meta["window"],
            "size_bytes": int(stat.st_size),
            "sha256": digest,
            "committed_utc": committed_utc,
        }
        total_files += 1

    all_week_roots: dict[str, str] = {}
    for init_s, wk_entry in sorted(weeks.items()):
        fhashes = {fn: fobj["sha256"] for fn, fobj in wk_entry["files"].items()}
        root_h = compute_week_root_hash(fhashes)
        wk_entry["file_count"] = len(fhashes)
        wk_entry["week_root_sha256"] = root_h
        all_week_roots[init_s] = root_h

    return {
        "schema_version": "tesserae_v6_commit_reveal_v1",
        "generated_utc": now_utc.isoformat(),
        "as_of_date": today_d.isoformat(),
        "embargo_days": EMBARGO_DAYS,
        "zero_leak_guarantee": "Contains ONLY cryptographic SHA-256 digests, filenames, byte sizes, and timestamps. Zero forecast values, signals, or model weights.",
        "total_weeks": len(weeks),
        "total_files": total_files,
        "registry_master_root_sha256": compute_week_root_hash(all_week_roots),
        "weeks": dict(sorted(weeks.items())),
    }


def verify_revealed_directory(
    registry: dict[str, Any],
    reveal_dir: Path,
    *,
    init_dates: list[str] | None = None,
    enforce_embargo: bool = True,
    as_of_date: date | None = None,
) -> dict[str, Any]:
    """Verify revealed `.nc` files against committed SHA-256 hashes (fail-closed on mismatch/tamper)."""
    today_d = as_of_date or datetime.now(timezone.utc).date()
    target_weeks = init_dates or sorted(registry.get("weeks", {}).keys())
    checked, passed, failed, skipped_embargo = 0, 0, [], []

    for init_s in target_weeks:
        wk = registry["weeks"].get(init_s)
        if not wk:
            failed.append({"init_date": init_s, "reason": "week_not_in_registry"})
            continue
        reveal_d = date.fromisoformat(wk["reveal_eligible_date"])
        if enforce_embargo and today_d < reveal_d:
            skipped_embargo.append({"init_date": init_s, "reveal_eligible_date": wk["reveal_eligible_date"]})
            continue
        recomputed: dict[str, str] = {}
        for fname, fobj in wk["files"].items():
            checked += 1
            fp = reveal_dir / fname
            if not fp.exists():
                failed.append({"file": fname, "reason": "missing_file"})
                continue
            actual = sha256_file(fp)
            recomputed[fname] = actual
            if actual != fobj["sha256"]:
                failed.append({"file": fname, "reason": "sha256_mismatch", "expected": fobj["sha256"], "actual": actual})
            else:
                passed += 1
        if len(recomputed) == len(wk["files"]):
            actual_root = compute_week_root_hash(recomputed)
            if actual_root != wk["week_root_sha256"]:
                failed.append({"init_date": init_s, "reason": "week_root_mismatch"})

    return {
        "ok": len(failed) == 0 and checked > 0,
        "checked_files": checked,
        "passed_files": passed,
        "failed": failed,
        "skipped_embargo_weeks": skipped_embargo,
    }


def render_registry_markdown(reg: dict[str, Any]) -> str:
    lines: list[str] = [
        "# TesseraeV6.0_Frontier — Zero-Leak SHA-256 Commit–Reveal Audit Registry",
        "",
        f"- **Generated (UTC):** `{reg['generated_utc']}`",
        f"- **As-Of Date:** `{reg['as_of_date']}`",
        f"- **Embargo Window:** `{reg['embargo_days']}` days post-init (strictly after Days 26–32 Window 2 settles in ERA5T)",
        f"- **Total Notarized Suites:** `{reg['total_weeks']}` Thursdays / `{reg['total_files']}` NetCDF4 files (Spatial `tas/mslp/pr` × W1/W2 + Koopman `MJO` + `v3.37 TS`)",
        f"- **Master Registry Root SHA-256:** `{reg['registry_master_root_sha256']}`",
        "",
        "> **Zero-Alpha-Leak Guarantee:** This public registry contains *only* pre-event SHA-256 digests, filenames, byte counts, and timestamps. No live forecast probabilities, weights, or signals are exposed. Expired historical NetCDFs are revealed strictly post-settlement (`>= 40` days post-init) into the NDA Institutional Data Room for independent verification via unmodified Google Research `weatherbenchX`.",
        "",
        "## Weekly Pre-Event Cryptographic Commitments",
        "",
        "| Init Date | Model | Files | Reveal Eligible (`+40d`) | Status | Weekly Merkle Root SHA-256 |",
        "| :--- | :--- | :---: | :---: | :--- | :--- |",
    ]
    for init_s, wk in reg["weeks"].items():
        badge = "Settled (Reveal Eligible)" if wk["embargo_status"] == "SETTLED_REVEAL_ELIGIBLE" else "Embargoed (Live Alpha)"
        lines.append(
            f"| `{init_s}` | `{wk['model']}` | {wk['file_count']}/9 | `{wk['reveal_eligible_date']}` | {badge} | `{wk['week_root_sha256']}` |"
        )
    lines.extend(
        [
            "",
            "## Independent 3-Step Institutional Audit Protocol",
            "1. **Pin Pre-Event Commitment:** Record `week_root_sha256` from this public ledger (or the signed Git commit) *before* the target forecast window verifies.",
            "2. **Verify Zero-Tamper Post-Settlement Reveal (`>= 40` days later):**",
            "   ```bash",
            "   python3 scripts/notarize_v6_commit_hashes.py --verify --reveal-dir /path/to/nda_settled_v6/",
            "   ```",
            "3. **Score With Unmodified Google Research `weatherbenchX`:** Run `scripts/verify_tesserae_weatherbenchx.py` (uses unmodified `google-research/weatherbenchX`: Fair `CRPSEnsemble`, `RankedProbabilityScore`, `UnbiasedSpreadSkillRatio`, `ACC`, Q1/Q5 Brier Skill Score, `RelativeEconomicValue`, `Reliability`).",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Notarize or verify TesseraeV6 SHA-256 Commit-Reveal hashes.")
    parser.add_argument("--v6-dir", type=Path, default=DEFAULT_V6_DIR)
    parser.add_argument("--registry-json", type=Path, default=DEFAULT_REGISTRY_JSON)
    parser.add_argument("--registry-md", type=Path, default=DEFAULT_REGISTRY_MD)
    parser.add_argument("--verify", action="store_true", help="Verify revealed settled files against registry")
    parser.add_argument("--reveal-dir", type=Path, default=None)
    parser.add_argument("--ignore-embargo", action="store_true", help="Allow verifying embargoed weeks (internal audit only)")
    args = parser.parse_args()

    if args.verify:
        reg = json.loads(args.registry_json.read_text(encoding="utf-8"))
        res = verify_revealed_directory(
            reg,
            args.reveal_dir or args.v6_dir,
            enforce_embargo=not args.ignore_embargo,
        )
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1

    args.registry_json.parent.mkdir(parents=True, exist_ok=True)
    reg = build_commit_registry(args.v6_dir, existing_registry_path=args.registry_json)
    args.registry_json.write_text(json.dumps(reg, indent=2) + "\n", encoding="utf-8")
    args.registry_md.write_text(render_registry_markdown(reg), encoding="utf-8")
    print(
        f"Notarized {reg['total_files']} TesseraeV6 files across {reg['total_weeks']} Thursdays "
        f"| Master Root={reg['registry_master_root_sha256'][:16]}... "
        f"-> {args.registry_json} & {args.registry_md}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
