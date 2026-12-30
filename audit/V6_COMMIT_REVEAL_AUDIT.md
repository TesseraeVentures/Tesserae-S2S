# TesseraeV6.0_Frontier — Zero-Leak SHA-256 Commit–Reveal Audit Registry

- **Generated (UTC):** `2026-12-30T00:13:07.226751+00:00`
- **As-Of Date:** `2026-12-30`
- **Embargo Window:** `40` days post-init (strictly after Days 26–32 Window 2 settles in ERA5T)
- **Total Notarized Suites:** `7` Thursdays / `63` NetCDF4 files (Spatial `tas/mslp/pr` × W1/W2 + Koopman `MJO` + `v3.37 TS`)
- **Master Registry Root SHA-256:** `78a5165a4c2fc6944b3229c487f4af25773814d50732f9510337bdc261ff3a16`

> **Zero-Alpha-Leak Guarantee:** This public registry contains *only* pre-event SHA-256 digests, filenames, byte counts, and timestamps. No live forecast probabilities, weights, or signals are exposed. Expired historical NetCDFs are revealed strictly post-settlement (`>= 40` days post-init) into the NDA Institutional Data Room for independent verification via unmodified Google Research `weatherbenchX`.

## Weekly Pre-Event Cryptographic Commitments

| Init Date | Model | Files | Reveal Eligible (`+40d`) | Status | Weekly Merkle Root SHA-256 |
| :--- | :--- | :---: | :---: | :--- | :--- |
| `2026-11-12` | `TesseraeV6` | 9/9 | `2026-12-22` | Settled (Reveal Eligible) | `e0611f401dc9facca35d4f0c4370cc4b7f3257cf3cf63b8456a2e15eb485faf6` |
| `2026-11-19` | `TesseraeV6` | 9/9 | `2026-12-29` | Settled (Reveal Eligible) | `0947674729c54de124bec662f9edaf728d6406c6fc753fdeaa23d60633706ab7` |
| `2026-11-26` | `TesseraeV6` | 9/9 | `2027-01-05` | Embargoed (Live Alpha) | `9e99cb85109eb92ee08858cd864cf12a1f559f187f5b85ed8d62f46f8fd9f8f7` |
| `2026-12-03` | `TesseraeV6` | 9/9 | `2027-01-12` | Embargoed (Live Alpha) | `46319ecbe564a3805aa112bb79291a5071541f321ffe646fce15e7b1b9dabe9b` |
| `2026-12-10` | `TesseraeV6` | 9/9 | `2027-01-19` | Embargoed (Live Alpha) | `3394181b374fffbfcbdf41440aeab293b0542e257df2458d63363025890f9e94` |
| `2026-12-17` | `TesseraeV6` | 9/9 | `2027-01-26` | Embargoed (Live Alpha) | `86e522fd4eba51175ef810dabba2de2817f2d49f28fadf429f4adc9bfc5de76d` |
| `2026-12-24` | `TesseraeV6` | 9/9 | `2027-02-02` | Embargoed (Live Alpha) | `55beff81326c2a097efad19811d132d94f970cc1c90506ac2d1f224395d3fe85` |

## Independent 3-Step Institutional Audit Protocol
1. **Pin Pre-Event Commitment:** Record `week_root_sha256` from this public ledger (or the signed Git commit) *before* the target forecast window verifies.
2. **Verify Zero-Tamper Post-Settlement Reveal (`>= 40` days later):**
   ```bash
   python3 scripts/notarize_v6_commit_hashes.py --verify --reveal-dir /path/to/nda_settled_v6/
   ```
3. **Score With Unmodified Google Research `weatherbenchX`:** Run `scripts/verify_tesserae_weatherbenchx.py` (uses unmodified `google-research/weatherbenchX`: Fair `CRPSEnsemble`, `RankedProbabilityScore`, `UnbiasedSpreadSkillRatio`, `ACC`, Q1/Q5 Brier Skill Score, `RelativeEconomicValue`, `Reliability`).
