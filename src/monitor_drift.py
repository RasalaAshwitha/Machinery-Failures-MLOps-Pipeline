"""Data drift monitoring for production inference tracking (machinery failure).

Compares production inference logs against the baseline training data using the
Kolmogorov-Smirnov (KS) two-sample test on the 13 numeric sensor / history
features. Generates structured JSON metrics, an HTML dashboard and a Markdown alert.

Note: the numeric features in the cleaned dataset are standardised, so the
production logs must contain values on the SAME standardised scale.
"""

from pathlib import Path

import argparse
import datetime
import json
import os
import sys

import numpy as np
import pandas as pd
import yaml
from scipy.stats import ks_2samp

PARAMS_PATH = Path(os.getenv("PARAMS_PATH", "params.yaml"))
REFERENCE_DATA_PATH = Path("data/processed/train.csv")
INFERENCE_LOG_PATH = Path("data/monitoring/inference_logs.csv")
REPORTS_DIR = Path("reports")
DRIFT_JSON_PATH = REPORTS_DIR / "drift_report.json"
DRIFT_HTML_PATH = REPORTS_DIR / "drift_report.html"
DRIFT_ALERT_MD_PATH = REPORTS_DIR / "drift_alert.md"

FEATURE_COLUMNS = [
    "num__Installation_Year",
    "num__Operational_Hours",
    "num__Temperature_C",
    "num__Vibration_mms",
    "num__Sound_dB",
    "num__Oil_Level_pct",
    "num__Coolant_Level_pct",
    "num__Power_Consumption_kW",
    "num__Last_Maintenance_Days_Ago",
    "num__Maintenance_History_Count",
    "num__Failure_History_Count",
    "num__Error_Codes_Last_30_Days",
    "num__AI_Override_Events",
]

LOG_COLUMNS = ["timestamp", *FEATURE_COLUMNS, "predicted_class", "failure_probability"]

# Features shifted when simulating drift (e.g. a hotter, noisier, more error-prone fleet).
DRIFT_SHIFTS = {
    "num__Temperature_C": 1.5,
    "num__Vibration_mms": 1.5,
    "num__Sound_dB": 1.0,
    "num__Error_Codes_Last_30_Days": 1.2,
    "num__Oil_Level_pct": -1.0,
}


def load_inference_logs(log_path: Path = INFERENCE_LOG_PATH) -> pd.DataFrame:
    """Robustly load production inference logs with schema enforcement and error recovery."""
    if not log_path.exists() or log_path.stat().st_size == 0:
        return pd.DataFrame(columns=LOG_COLUMNS)
    try:
        df = pd.read_csv(log_path)
    except Exception:
        try:
            df = pd.read_csv(log_path, on_bad_lines="skip")
        except Exception:
            return pd.DataFrame(columns=LOG_COLUMNS)
    for col in LOG_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
    return df


def log_inference(
    input_df: pd.DataFrame,
    prediction: int,
    probability: float = None,
    log_path: Path = INFERENCE_LOG_PATH,
):
    """Append one inference (single-row `input_df`) to the monitoring log."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    row = {"timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    for col in FEATURE_COLUMNS:
        row[col] = float(input_df[col].iloc[0])
    row["predicted_class"] = int(prediction)
    row["failure_probability"] = float(probability) if probability is not None else np.nan

    df_row = pd.DataFrame([row], columns=LOG_COLUMNS)
    header = not log_path.exists() or log_path.stat().st_size == 0
    df_row.to_csv(log_path, mode="a", index=False, header=header)


def generate_sample_inferences(
    reference_df: pd.DataFrame = None,
    n_samples: int = 200,
    drift: bool = False,
    log_path: Path = INFERENCE_LOG_PATH,
):
    """Generate synthetic inference logs that follow the canonical schema.

    Normal traffic is a bootstrap resample of the reference data (no noise is added,
    because jitter would break the tied values of count-like features and cause false drift);
    drifted traffic additionally shifts a few sensor features.
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(42)

    if reference_df is not None and all(c in reference_df.columns for c in FEATURE_COLUMNS):
        sample = reference_df[FEATURE_COLUMNS].sample(
            n=n_samples, replace=True, random_state=42
        ).reset_index(drop=True)
    else:  # features are standardised, so N(0, 1) is a sensible fallback
        sample = pd.DataFrame(rng.normal(0, 1, (n_samples, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)

    if drift:
        for col, shift in DRIFT_SHIFTS.items():
            sample[col] = sample[col] + shift

    probabilities = np.clip(rng.beta(1, 12, n_samples) + (0.15 if drift else 0.0), 0, 1).round(4)
    timestamps = [
        (datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(minutes=i * 5)).isoformat()
        for i in range(n_samples)
    ]

    out = sample.copy()
    out.insert(0, "timestamp", timestamps)
    out["predicted_class"] = (probabilities >= 0.5).astype(int)
    out["failure_probability"] = probabilities
    out = out[LOG_COLUMNS]
    out.to_csv(log_path, mode="w", index=False, header=True)
    print(f"Generated {n_samples} sample inference logs (drift={drift}) at: {log_path}")
    return out


def analyze_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    p_value_threshold: float = 0.05,
    dataset_drift_threshold: float = 0.5,
) -> dict:
    """Run a KS test per feature to detect data drift."""
    features_report = {}
    drifted_count = 0

    for col in FEATURE_COLUMNS:
        if col not in reference_df.columns or col not in current_df.columns:
            continue
        ref_vals = pd.to_numeric(reference_df[col], errors="coerce").dropna().values
        cur_vals = pd.to_numeric(current_df[col], errors="coerce").dropna().values
        if len(ref_vals) == 0 or len(cur_vals) == 0:
            continue

        ks_stat, p_val = ks_2samp(ref_vals, cur_vals)
        is_drift = bool(p_val < p_value_threshold)
        drifted_count += int(is_drift)

        features_report[col] = {
            "drift_detected": is_drift,
            "p_value": float(p_val),
            "ks_statistic": float(ks_stat),
            "threshold": p_value_threshold,
            "reference_mean": float(np.mean(ref_vals)),
            "reference_std": float(np.std(ref_vals)),
            "current_mean": float(np.mean(cur_vals)),
            "current_std": float(np.std(cur_vals)),
            "mean_shift": float(np.mean(cur_vals) - np.mean(ref_vals)),
        }

    total_features = len(features_report)
    drift_share = (drifted_count / total_features) if total_features > 0 else 0.0

    return {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "reference_samples": len(reference_df),
        "current_samples": len(current_df),
        "total_features": total_features,
        "drifted_features": drifted_count,
        "drift_share_pct": round(drift_share * 100, 2),
        "dataset_drift_detected": drift_share >= dataset_drift_threshold,
        "dataset_drift_threshold_pct": round(dataset_drift_threshold * 100, 2),
        "features": features_report,
    }


def render_html_report(report: dict, output_path: Path = DRIFT_HTML_PATH):
    """Render a standalone HTML dashboard for the drift analysis."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    status_color = "#ef4444" if report["dataset_drift_detected"] else "#10b981"
    status_text = "DRIFT DETECTED" if report["dataset_drift_detected"] else "DISTRIBUTION HEALTHY"

    cards_html = ""
    for feat, data in report["features"].items():
        feat_color = "#ef4444" if data["drift_detected"] else "#10b981"
        feat_status = "DRIFT" if data["drift_detected"] else "PASS"
        cards_html += f"""
        <div style="border: 1px solid #e2e8f0; border-radius: 8px; padding: 16px; margin-bottom: 12px; background: white;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                <strong style="font-size: 16px; color: #1e293b;">{feat}</strong>
                <span style="background: {feat_color}; color: white; padding: 3px 10px; border-radius: 12px; font-weight: bold; font-size: 12px;">{feat_status}</span>
            </div>
            <div style="display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; font-size: 13px; color: #64748b;">
                <div>p-value: <b style="color: #0f172a;">{data['p_value']:.4f}</b></div>
                <div>KS-statistic: <b style="color: #0f172a;">{data['ks_statistic']:.4f}</b></div>
                <div>Ref mean: <b style="color: #0f172a;">{data['reference_mean']:.2f} (±{data['reference_std']:.2f})</b></div>
                <div>Prod mean: <b style="color: #0f172a;">{data['current_mean']:.2f} (±{data['current_std']:.2f})</b></div>
            </div>
        </div>"""

    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Machinery Failure - Data Drift Monitoring</title>
<style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #f8fafc; margin: 0; padding: 24px; color: #1e293b; }}
    .container {{ max-width: 900px; margin: 0 auto; }}
    .header {{ background: white; padding: 24px; border-radius: 12px; border: 1px solid #e2e8f0; margin-bottom: 24px; }}
    .badge {{ display: inline-block; padding: 6px 14px; border-radius: 16px; color: white; font-weight: bold; font-size: 14px; background: {status_color}; }}
    .stats {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin-top: 16px; }}
    .stat-card {{ background: #f1f5f9; padding: 12px; border-radius: 8px; text-align: center; }}
    .stat-num {{ font-size: 20px; font-weight: bold; color: #0f172a; }}
    .stat-label {{ font-size: 12px; color: #64748b; }}
</style>
</head>
<body>
<div class="container">
    <div class="header">
        <div style="display: flex; justify-content: space-between; align-items: center;">
            <div>
                <h1 style="margin: 0 0 6px 0; font-size: 24px;">Production Data Drift Report - Machinery</h1>
                <div style="color: #64748b; font-size: 13px;">Analyzed at: {report['timestamp']}</div>
            </div>
            <div class="badge">{status_text}</div>
        </div>
        <div class="stats">
            <div class="stat-card"><div class="stat-num">{report['reference_samples']}</div><div class="stat-label">Reference Samples</div></div>
            <div class="stat-card"><div class="stat-num">{report['current_samples']}</div><div class="stat-label">Production Logs</div></div>
            <div class="stat-card"><div class="stat-num">{report['drifted_features']} / {report['total_features']}</div><div class="stat-label">Drifted Features</div></div>
            <div class="stat-card"><div class="stat-num">{report['drift_share_pct']}%</div><div class="stat-label">Drift Share</div></div>
        </div>
    </div>
    <h2 style="font-size: 18px; margin-bottom: 12px;">Feature Drift Tests (Kolmogorov-Smirnov)</h2>
    {cards_html}
</div>
</body>
</html>
"""
    output_path.write_text(html, encoding="utf-8")


def generate_alert_markdown(report: dict, output_path: Path = DRIFT_ALERT_MD_PATH) -> str:
    """Generate a Markdown incident report for GitHub Issues, Slack or a CI step summary."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    drift_header = (
        "HIGH PRIORITY: PRODUCTION DATA DRIFT DETECTED"
        if report["dataset_drift_detected"] else "PRODUCTION DATA DISTRIBUTION HEALTHY"
    )

    rows = []
    for feat, data in report["features"].items():
        status = "**DRIFT**" if data["drift_detected"] else "OK"
        rows.append(
            f"| `{feat}` | {status} | `{data['p_value']:.4f}` | `{data['ks_statistic']:.4f}` | "
            f"`{data['reference_mean']:.2f} (±{data['reference_std']:.2f})` | "
            f"`{data['current_mean']:.2f} (±{data['current_std']:.2f})` | `{data['mean_shift']:+.2f}` |"
        )
    table_content = "\n".join(rows)

    action_text = (
        "**Retraining recommended:** production feature distributions deviate significantly "
        "from the training baseline. Re-run the pipeline (`dvc repro`) on fresh data and "
        "review the quality gates."
        if report["dataset_drift_detected"]
        else "**No action needed:** production traffic matches the reference baseline "
             "within statistical tolerance."
    )

    md = f"""# {drift_header}

### Monitoring Summary
- **Evaluation Timestamp:** `{report['timestamp']}`
- **Drifted Features:** **{report['drifted_features']} of {report['total_features']}** ({report['drift_share_pct']}%)
- **Dataset Drift Threshold:** `{report['dataset_drift_threshold_pct']}%`
- **Reference Training Samples:** `{report['reference_samples']}`
- **Production Inference Samples:** `{report['current_samples']}`

### Kolmogorov-Smirnov (KS) Statistical Tests

| Feature | Status | p-value | KS Stat | Reference (Mean ± Std) | Production (Mean ± Std) | Mean Shift |
|---|---|---|---|---|---|---|
{table_content}

---

### Action Status
{action_text}
"""
    output_path.write_text(md, encoding="utf-8")
    return md


def send_drift_alert(report: dict, webhook_url: str = None) -> bool:
    """Send a webhook alert (Slack/Discord/Teams) if configured and drift was detected."""
    import urllib.request

    if not report.get("dataset_drift_detected"):
        return False

    target_url = webhook_url or os.getenv("ALERT_WEBHOOK_URL") or os.getenv("SLACK_WEBHOOK_URL")
    if not target_url:
        print("Note: No ALERT_WEBHOOK_URL configured. Markdown alert generated at reports/drift_alert.md.")
        return False

    payload = {
        "text": (
            "*[MLOps Alert] Machinery data drift detected!*\n"
            f"- Drifted features: {report['drifted_features']}/{report['total_features']} "
            f"({report['drift_share_pct']}%)\n"
            "- Action: review and retrain (`dvc repro`)."
        )
    }
    req = urllib.request.Request(
        target_url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            print(f"Alert delivered to webhook (HTTP {resp.status}).")
            return True
    except Exception as e:
        print(f"Warning: failed to deliver alert to webhook: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Check production data drift against baseline training data.")
    parser.add_argument("--reference", type=Path, default=REFERENCE_DATA_PATH, help="Reference training CSV.")
    parser.add_argument("--logs", type=Path, default=INFERENCE_LOG_PATH, help="Production inference logs CSV.")
    parser.add_argument("--generate-sample-data", action="store_true", help="Generate synthetic inference logs.")
    parser.add_argument("--simulate-drift", action="store_true", help="Simulate drifted traffic for demonstration.")
    parser.add_argument("--fail-on-drift", action="store_true", help="Exit with code 1 if dataset drift is detected.")
    parser.add_argument("--webhook-url", type=str, default=None, help="Optional Slack/Discord webhook URL.")
    args = parser.parse_args()

    mon_cfg = {}
    if PARAMS_PATH.exists():
        with open(PARAMS_PATH, "r", encoding="utf-8") as f:
            mon_cfg = (yaml.safe_load(f) or {}).get("monitoring", {})
    p_threshold = float(mon_cfg.get("p_value_threshold", 0.05))
    drift_threshold = float(mon_cfg.get("dataset_drift_threshold", 0.5))

    if not args.reference.exists():
        print(f"Error: reference training data not found at {args.reference}. Run `dvc repro` first.")
        sys.exit(1)
    ref_df = pd.read_csv(args.reference)

    logs_df = load_inference_logs(args.logs)
    if args.generate_sample_data or args.simulate_drift:
        logs_df = generate_sample_inferences(ref_df, n_samples=200, drift=args.simulate_drift, log_path=args.logs)
    elif len(logs_df) < 5:
        print(f"Inference log {args.logs} is empty or has < 5 entries. Auto-generating sample traffic...")
        logs_df = generate_sample_inferences(ref_df, n_samples=200, drift=False, log_path=args.logs)

    report = analyze_drift(ref_df, logs_df, p_threshold, drift_threshold)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(DRIFT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)
    render_html_report(report, DRIFT_HTML_PATH)
    generate_alert_markdown(report, DRIFT_ALERT_MD_PATH)

    if report["dataset_drift_detected"]:
        send_drift_alert(report, webhook_url=args.webhook_url)

    print("\n=== Data Drift Monitoring Report ===")
    print(f"Status: {'DRIFT DETECTED' if report['dataset_drift_detected'] else 'DISTRIBUTION HEALTHY'}")
    print(f"Drifted features: {report['drifted_features']} / {report['total_features']} ({report['drift_share_pct']}%)")
    for feat, data in report["features"].items():
        flag = "DRIFT" if data["drift_detected"] else "OK"
        print(f"  - {feat:34s}: [{flag}] p={data['p_value']:.4f}, KS={data['ks_statistic']:.4f}, shift={data['mean_shift']:+.2f}")
    print(f"\nSaved: {DRIFT_JSON_PATH}, {DRIFT_HTML_PATH}, {DRIFT_ALERT_MD_PATH}")

    if args.fail_on_drift and report["dataset_drift_detected"]:
        print("\nQuality Gate Error: production data drift exceeds threshold!")
        sys.exit(1)


if __name__ == "__main__":
    main()
