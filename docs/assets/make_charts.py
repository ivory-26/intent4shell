"""Render docs/assets charts from frozen report JSONs (docs tooling only).

Usage:
    python docs/assets/make_charts.py --reports <dir with reports/*.json> [--out docs/assets/charts]

Inputs are the report files published on the `v1.0-freeze` GitHub Release
(`artifacts.tar.gz`, `reports-addendum-p3.tar.gz`, `reports-addendum-test.tar.gz`; all -> reports/).
Every chart is stamped with its source file, split, provenance and git_sha.
A chart is skipped when its source report is absent; nothing is filled in.
Requires matplotlib (not a project dependency).
"""

from __future__ import annotations

import argparse
import json
from collections import OrderedDict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def load(reports: Path, name: str) -> dict | None:
    path = reports / name
    if not path.exists():
        print(f"skip: {name} not found")
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def stamp(fig, report: dict, source: str, extra: str = "") -> None:
    split = report.get("split", {})
    text = (
        f"source: {source} | split: {split.get('name')} (n={split.get('n')}) | "
        f"provenance: {report.get('provenance')} | git_sha: {str(report.get('git_sha'))[:7]}"
    )
    if extra:
        text += f" | {extra}"
    fig.text(0.01, 0.01, text, fontsize=7, color="#555555")


def loss_curves(reports: Path, out: Path) -> None:
    log = load(reports, "training_log.json")
    if log is None:
        return
    ablation = load(reports, "ablation_table.json") or {"rows": []}
    selected = {row["config_sha256"] for row in ablation["rows"] if row.get("config_sha256")}
    runs: "OrderedDict[str, list[dict]]" = OrderedDict()
    for entry in log["entries"]:
        runs.setdefault(f"{entry['rung']}|{entry['config_hash']}", []).append(entry)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for key, entries in runs.items():
        rung, chash = key.split("|")
        entries.sort(key=lambda e: e["epoch"])
        epochs = [e["epoch"] for e in entries]
        label = f"R{rung} ({chash[:8]})" + (" in ablation" if chash in selected else " control")
        axes[0].plot(epochs, [e["train_loss"] for e in entries], marker="o", label=label)
        axes[1].plot(epochs, [e["val_loss"] for e in entries], marker="o", label=label)
    axes[0].set_title("train loss (train_fit)")
    axes[1].set_title("val loss (val, selection diagnostic only)")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.set_xticks([1, 2, 3])
        ax.grid(alpha=0.3)
    axes[1].legend(fontsize=7, ncol=2)
    fig.suptitle("Per-epoch loss by ladder rung, seed 42, Tesla T4 (measured)")
    stamp(fig, log, "training_log.json", "control = LS sensitivity run not in ablation_table.json")
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(out / "loss_curves_rung0_vs_tuned.png", dpi=110)
    plt.close(fig)


def k6_chart(reports: Path, out: Path) -> None:
    k6 = load(reports, "k6_summary.json")
    if k6 is None:
        return
    fig, ax = plt.subplots(figsize=(10, 4.6))
    labels, p50, p95, p99, notes = [], [], [], [], []
    for mode in k6["modes"]:
        for st in mode["stages"]:
            labels.append(f"{mode['mode']}\n{st['label']} ({st['vus']} VU)")
            p50.append(st["p50_ms"])
            p95.append(st["p95_ms"])
            p99.append(st["p99_ms"])
            notes.append(f"err {st['error_rate']:.3f}, {st['rps']:.1f} rps")
    xs = range(len(labels))
    w = 0.27
    ax.bar([x - w for x in xs], p50, w, label="p50")
    ax.bar(list(xs), p95, w, label="p95")
    ax.bar([x + w for x in xs], p99, w, label="p99")
    for x, n, top in zip(xs, notes, p99):
        ax.text(x, top * 1.02, n, ha="center", fontsize=8)
    ax.set_xticks(list(xs))
    ax.set_xticklabels(labels)
    ax.set_ylabel("latency (ms), all responses incl. 503")
    ax.legend(loc="upper left", bbox_to_anchor=(0.12, 1))
    ax.grid(axis="y", alpha=0.3)
    hw = k6.get("hardware", {}).get("cpu_model", "?")
    ax.set_title(f"k6 preliminary scoped probe (measured), 30 s stages\nlocal Docker Compose, {hw}", fontsize=10)
    stamp(fig, k6, "k6_summary.json (reports-addendum-p3)", "50x is load shedding at MAX_IN_FLIGHT_REQUESTS")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "k6_summary_chart.png", dpi=110)
    plt.close(fig)


def confused_pairs(reports: Path, out: Path, top: int = 12) -> None:
    tax = load(reports, "error_taxonomy.json")
    if tax is None:
        return
    pairs = sorted(tax["confusable_pairs"], key=lambda p: -p["oof_count"])[:top]
    fig, ax = plt.subplots(figsize=(10, 5.2))
    names = [f"{p['intent_a']} / {p['intent_b']}" for p in pairs][::-1]
    counts = [p["oof_count"] for p in pairs][::-1]
    colors = ["#b8432f" if p["queue_a"] != p["queue_b"] else "#7a7a7a" for p in pairs][::-1]
    ax.barh(names, counts, color=colors)
    ax.set_xlabel("OOF error count (5-fold on train_fit)")
    ax.tick_params(axis="y", labelsize=8)
    ax.set_title(f"Top {top} confusable intent pairs by OOF count\n(red = pair spans two queues)", fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    stamp(fig, tax, "error_taxonomy.json")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "confused_pairs.png", dpi=110)
    plt.close(fig)


def reliability(reports: Path, out: Path) -> None:
    ev = load(reports, "eval_summary.json")
    if ev is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    for ax, role in zip(axes, ("baseline", "tuned")):
        cal = ev["models"][role]["calibration"]
        bins = [b for b in cal["reliability_bins"] if b["count"] > 0]
        conf = [b["mean_confidence"] for b in bins]
        acc = [b["accuracy"] for b in bins]
        ax.plot([0, 1], [0, 1], "--", color="#999999", label="perfect calibration")
        ax.plot(conf, acc, marker="o", label="calibrated (temperature fit on train_fit OOF)")
        for c, a, b in zip(conf, acc, bins):
            ax.annotate(str(b["count"]), (c, a), fontsize=6, xytext=(3, -8), textcoords="offset points")
        ax.set_title(
            f"{role}: ECE-15 raw {cal['ece15_raw']:.4f} -> calibrated {cal['ece15_calibrated']:.4f}"
            f"\nT={cal['temperature']:.3f}",
            fontsize=9,
        )
        ax.set_xlabel("mean confidence (bin, calibrated)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("accuracy (bin); labels = rows per bin")
    axes[1].legend(fontsize=7, loc="lower right")
    fig.suptitle(
        "Calibrated reliability on the sealed BANKING77 test split, single post-freeze pass (measured)\n"
        "points: the report's calibrated reliability_bins; raw ECE-15 is in each panel title (raw bins are not in the report)"
    )
    stamp(fig, ev, "eval_summary.json (reports-addendum-test)", f"test_eval_count={ev.get('test_eval_count')}")
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    fig.savefig(out / "reliability_calibrated.png", dpi=110)
    plt.close(fig)


def risk_coverage(reports: Path, out: Path) -> None:
    ev = load(reports, "eval_summary.json")
    if ev is None:
        return
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for role in ("baseline", "tuned"):
        rc = ev["models"][role]["risk_coverage"]
        pts = rc["points"]
        ax.plot(
            [p["coverage"] for p in pts],
            [1 - p["accuracy"] for p in pts],
            marker="o",
            label=f"{role} (AURC {rc['aurc']:.4f})",
        )
    ax.set_xlabel("coverage (fraction of test rows kept, per report points)")
    ax.set_ylabel("selective risk (1 - top-1 accuracy)")
    ax.set_title("Risk-coverage on the sealed test split (measured)\nthreshold points come from the report; none tuned on test", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend()
    stamp(fig, ev, "eval_summary.json (reports-addendum-test)")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "risk_coverage_curve.png", dpi=110)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "charts")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    loss_curves(args.reports, args.out)
    k6_chart(args.reports, args.out)
    confused_pairs(args.reports, args.out)
    reliability(args.reports, args.out)
    risk_coverage(args.reports, args.out)


if __name__ == "__main__":
    main()
