"""Reproduce the 5M latency audit from the immutable official trace (CPU only)."""
from pathlib import Path
import csv
import hashlib
import importlib.util
import json
import zipfile

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
FIG = OUT.parent / "figures"
SOURCE = ROOT / "artifacts/compact_ctc/latest_packages/5m_step97500_verified"
ZIP = ROOT / "artifacts/submission_ready/track2/ctc_5m_step97500_submission.zip"
SCORER = ROOT / "artifacts/compact_ctc/track2_official/utils/compute_latency.py"


def summary(values):
    array = np.asarray(values)
    return {"n": len(array), **{name: float(np.percentile(array, q))
            for name, q in [("min", 0), ("p50", 50), ("p90", 90),
                            ("p95", 95), ("max", 100)]}}


def main():
    spec = importlib.util.spec_from_file_location("official_latency", SCORER)
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    records = json.loads((SOURCE / "partials.json").read_text())
    manifest = {r["id"]: r for r in csv.DictReader((SOURCE / "Dev_streaming.csv").open())}
    report = json.loads((SOURCE / "report.json").read_text())
    with zipfile.ZipFile(ZIP) as archive:
        runtime = json.loads(archive.read("runtime.json"))
        runtime_model_sha = hashlib.sha256(archive.read("model.py")).hexdigest()
    rows = []
    for uid, record in records.items():
        timing = record["timing"]
        onset = timing["audio_send_start_time"] + float(manifest[uid]["mfa_speech_start"])
        events = scorer._extract_text_events(record)
        first = scorer._first_non_empty_or_last_event_time(record)
        stable = scorer._stable_partial_time(events)
        first_text = next((text for _, text in events if text.strip()), "")
        rows.append({
            "id": uid, "ttft_ms": (first-onset)*1000,
            "ttft_stable_ms": (stable-onset)*1000,
            "first_to_stable_ms": (stable-first)*1000,
            "ttlt_ms": (timing["final_visible_time"]-timing["audio_end_oracle_time"])*1000,
            "first_text": first_text,
            "final_first_word": scorer._first_word(events[-1][1]),
            "event_count": len(events),
        })
    official = scorer.compute_latency_from_partial_json(str(SOURCE / "partials.json"),
                                                       str(SOURCE / "Dev_streaming.csv"))
    if official != report["latency_dev123"]:
        raise ValueError("Raw traces no longer match the published package report")
    result = {
        "checkpoint_step": 97500, "epoch": 54, "parameters": 5873921,
        "sources": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in [SOURCE/"report.json", SOURCE/"partials.json",
                              SOURCE/"Dev_streaming.csv", SCORER, ZIP]},
        "runtime_model_sha256": runtime_model_sha,
        "official_evaluator_commit": report["track2_contract"]["official_evaluator_commit"],
        "runtime_digest": report["runtime_digest"],
        "runtime": runtime,
        "official_metrics_recomputed_exactly": True,
        "official_metrics": official,
        "derived_ms": {key: summary([r[key] for r in rows]) for key in
                       ["ttft_ms", "ttft_stable_ms", "first_to_stable_ms", "ttlt_ms"]},
        "counts": {
            "same_first_and_stable": sum(r["first_to_stable_ms"] == 0 for r in rows),
            "word_changed_after_first": sum(r["first_to_stable_ms"] > 0 for r in rows),
            "stable_at_most_100ms": sum(r["ttft_stable_ms"] <= 100 for r in rows),
            "first_at_most_100ms": sum(r["ttft_ms"] <= 100 for r in rows),
        },
        "chunk_compute_dev1000": report["cpu"],
        "backend_candidates": report["candidates"],
        "word_offsets_available": False,
        "word_offsets_note": "This manifest contains utterance MFA onset/end, not word intervals; causal acoustic word duration and learned emission delay are not separately identifiable.",
        "per_utterance": rows,
    }
    (OUT / "5m_latency_analysis.json").write_text(json.dumps(result, indent=2)+"\n")
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42,
                         "ps.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), constrained_layout=True)
    palette = ["#0072B2", "#D55E00", "#009E73"]
    for key, label, color in zip(["ttft_ms", "ttft_stable_ms", "ttlt_ms"],
                                ["First partial", "Stable first word", "Final tail"], palette):
        x = np.sort([r[key] for r in rows]); y = np.arange(1, len(x)+1)/len(x)
        axes[0].step(x, y, where="post", label=label, color=color, linewidth=1.6)
    axes[0].axvline(100, color="0.4", linestyle=":", linewidth=1)
    axes[0].set(xscale="log", xlim=(8, 10000), ylim=(0, 1.02),
                xlabel="Latency (ms; logarithmic scale)", ylabel="Fraction of utterances",
                title="(a) Official paced Dev123 latency")
    axes[0].legend(fontsize=7, loc="lower right", frameon=False)
    ax = axes[1]
    ax.scatter([r["ttft_ms"] for r in rows], [r["ttft_stable_ms"] for r in rows],
               s=13, alpha=.65, color=palette[1], edgecolors="none")
    ax.plot([100, 10000], [100, 10000], color="0.4", linestyle="--", linewidth=1)
    ax.set(xscale="log", yscale="log", xlim=(150, 10000), ylim=(150, 10000),
           xlabel="First partial TTFT (ms)", ylabel="Stable first-word TTFT (ms)",
           title="(b) Word completion after first emission")
    ax.text(.03, .97, "91/123: same first and stable event\n32/123: first word later changes",
            va="top", transform=ax.transAxes, fontsize=7)
    for ax in axes:
        ax.grid(alpha=.16, which="both")
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "5m_latency_mechanism.pdf", bbox_inches="tight")
    fig.savefig(FIG / "5m_latency_mechanism.png", dpi=220, bbox_inches="tight")


if __name__ == "__main__":
    main()
