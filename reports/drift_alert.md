# HIGH PRIORITY: PRODUCTION DATA DRIFT DETECTED

### Monitoring Summary
- **Evaluation Timestamp:** `2026-11-28T06:27:17.240021+00:00`
- **Drifted Features:** **5 of 13** (38.46%)
- **Dataset Drift Threshold:** `30.0%`
- **Reference Training Samples:** `57020`
- **Production Inference Samples:** `200`

### Kolmogorov-Smirnov (KS) Statistical Tests

| Feature | Status | p-value | KS Stat | Reference (Mean ± Std) | Production (Mean ± Std) | Mean Shift |
|---|---|---|---|---|---|---|
| `num__Installation_Year` | OK | `0.3045` | `0.0679` | `-0.00 (±1.00)` | `0.07 (±0.97)` | `+0.07` |
| `num__Operational_Hours` | OK | `0.0652` | `0.0919` | `-0.00 (±1.00)` | `0.12 (±1.00)` | `+0.12` |
| `num__Temperature_C` | **DRIFT** | `0.0000` | `0.5073` | `-0.00 (±1.00)` | `1.42 (±1.03)` | `+1.42` |
| `num__Vibration_mms` | **DRIFT** | `0.0000` | `0.5684` | `0.00 (±1.00)` | `1.56 (±0.98)` | `+1.56` |
| `num__Sound_dB` | **DRIFT** | `0.0000` | `0.3846` | `-0.00 (±1.00)` | `0.98 (±1.00)` | `+0.98` |
| `num__Oil_Level_pct` | **DRIFT** | `0.0000` | `0.3562` | `0.00 (±1.00)` | `-0.96 (±1.02)` | `-0.96` |
| `num__Coolant_Level_pct` | OK | `0.6729` | `0.0504` | `-0.00 (±1.00)` | `-0.03 (±1.02)` | `-0.03` |
| `num__Power_Consumption_kW` | OK | `0.0995` | `0.0860` | `-0.00 (±1.00)` | `0.07 (±1.03)` | `+0.07` |
| `num__Last_Maintenance_Days_Ago` | OK | `0.9326` | `0.0375` | `0.00 (±1.00)` | `0.02 (±1.01)` | `+0.02` |
| `num__Maintenance_History_Count` | OK | `0.8806` | `0.0408` | `-0.00 (±1.00)` | `-0.07 (±0.97)` | `-0.07` |
| `num__Failure_History_Count` | OK | `0.9989` | `0.0259` | `0.00 (±1.00)` | `-0.04 (±1.02)` | `-0.04` |
| `num__Error_Codes_Last_30_Days` | **DRIFT** | `0.0000` | `0.6644` | `0.00 (±1.00)` | `1.36 (±1.04)` | `+1.36` |
| `num__AI_Override_Events` | OK | `0.3383` | `0.0659` | `0.00 (±1.00)` | `0.15 (±1.15)` | `+0.15` |

---

### Action Status
**Retraining recommended:** production feature distributions deviate significantly from the training baseline. Re-run the pipeline (`dvc repro`) on fresh data and review the quality gates.
