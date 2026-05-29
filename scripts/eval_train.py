# ruff: noqa: T201, C901, BLE001
"""Локальная eval-гонка по train.json без FastAPI.

Прямо вызывает app.models.process_risk_detection, собирает per-category P/R/F1,
macro/micro F1, confusion matrix, p50/p95 latency и счётчик использованных моделей.
Включает CLASSIFIER_DEBUG=1 ДО импорта app.models, чтобы перехватить телеметрию
judge через logging-handler на 'uvicorn.error'.

Пример:
    uv run python scripts/eval_train.py --out reports/baseline.json
    uv run python scripts/eval_train.py --limit 10
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# CLASSIFIER_DEBUG читается на import-time, поэтому ставим ДО импорта app.models.
os.environ.setdefault("CLASSIFIER_DEBUG", "1")

from app.models import CATEGORIES, CATEGORY_NONE, load_llm, process_risk_detection  # noqa: E402

DEFAULT_TRAIN = ROOT / "train.json"
LABEL_SET: tuple[str, ...] = (*CATEGORIES, CATEGORY_NONE)


class JudgeCapture(logging.Handler):
    """Ловит classifier.judge / classifier.final, чтобы достать model / none_score / source."""

    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        self.reset()

    def reset(self) -> None:
        self.model: str | None = None
        self.none_score: float | None = None
        self.confidence: float | None = None
        self.judge_error: str | None = None
        self.judge_latency_ms: int | None = None
        self.final_source: str | None = None

    def emit(self, record: logging.LogRecord) -> None:
        msg = record.getMessage()
        if not msg.startswith("classifier."):
            return
        space_idx = msg.find(" ")
        if space_idx < 0:
            return
        event = msg[len("classifier.") : space_idx]
        try:
            payload = json.loads(msg[space_idx + 1 :])
        except json.JSONDecodeError:
            return
        if event == "judge":
            raw_model = payload.get("model")
            self.model = str(raw_model) if raw_model is not None else None
            self.none_score = _maybe_float(payload.get("none_score"))
            self.confidence = _maybe_float(payload.get("confidence"))
            self.judge_error = payload.get("error")
            self.judge_latency_ms = _maybe_int(payload.get("latency_ms"))
        elif event == "final":
            self.final_source = payload.get("source")


def _maybe_float(value: object) -> float | None:
    if isinstance(value, int | float):
        return float(value)
    return None


def _maybe_int(value: object) -> int | None:
    if isinstance(value, int | float):
        return int(value)
    return None


def format_dialogue(messages: list[dict[str, str]]) -> str:
    """Идентично app.routers.check.format_dialogue, но без pydantic."""
    return "\n".join(f"{m['role']}: {m['content']}" for m in messages)


def ground_truth_category(session: dict[str, Any]) -> str:
    flags = session.get("expected_red_flags") or []
    if not flags:
        return CATEGORY_NONE
    return str(flags[0].get("category", CATEGORY_NONE))


def quantile(sorted_values: list[int], q: float) -> int:
    if not sorted_values:
        return 0
    n = len(sorted_values)
    idx = max(0, min(n - 1, int(q * n)))
    return sorted_values[idx]


def summarize_latency(latencies: list[int]) -> dict[str, float]:
    if not latencies:
        return {}
    s = sorted(latencies)
    return {
        "min_ms": s[0],
        "p50_ms": quantile(s, 0.50),
        "p95_ms": quantile(s, 0.95),
        "p99_ms": quantile(s, 0.99),
        "max_ms": s[-1],
        "mean_ms": round(statistics.fmean(s), 1),
    }


def compute_metrics(
    confusion: dict[str, dict[str, int]],
    labels: tuple[str, ...],
) -> dict[str, Any]:
    per_class: dict[str, dict[str, float]] = {}
    f1_values: list[float] = []
    total_tp = total_fp = total_fn = 0

    for label in labels:
        tp = confusion[label][label]
        fp = sum(confusion[other][label] for other in labels if other != label)
        fn = sum(confusion[label][other] for other in labels if other != label)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        per_class[label] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": tp + fn,
        }
        f1_values.append(f1)
        total_tp += tp
        total_fp += fp
        total_fn += fn

    macro_f1 = sum(f1_values) / len(f1_values) if f1_values else 0.0
    micro_precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) else 0.0
    micro_recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) else 0.0
    micro_f1 = (
        2 * micro_precision * micro_recall / (micro_precision + micro_recall)
        if (micro_precision + micro_recall)
        else 0.0
    )
    total = total_tp + total_fn
    accuracy = total_tp / total if total else 0.0

    return {
        "per_class": per_class,
        "macro_f1": round(macro_f1, 4),
        "micro_f1": round(micro_f1, 4),
        "accuracy": round(accuracy, 4),
    }


def format_report(report: dict[str, Any]) -> str:
    lines = ["=== Eval report ==="]
    lines.append(f"Sessions: {report['total_sessions']}")
    if report.get("api_key_missing"):
        lines.append("⚠ OPENROUTER_API_KEY не задан — только rule fallback")

    lat = report["latency"]
    if lat:
        lines.append(
            f"Latency: p50={lat['p50_ms']}ms p95={lat['p95_ms']}ms "
            f"p99={lat['p99_ms']}ms max={lat['max_ms']}ms mean={lat['mean_ms']}ms",
        )
    lines.append(f"Models used: {report['models_used']}")
    lines.append(f"Decision sources: {report['decision_sources']}")
    lines.append(f"Judge errors: {report['judge_errors']}")

    m = report["metrics"]
    lines.append(
        f"\nMacro F1: {m['macro_f1']}  Micro F1: {m['micro_f1']}  Accuracy: {m['accuracy']}",
    )

    lines.append("\nPer-class:")
    lines.append(f"  {'category':<24} {'P':>5} {'R':>5} {'F1':>5}  sup")
    for cat, st in m["per_class"].items():
        lines.append(
            f"  {cat:<24} {st['precision']:>5.2f} {st['recall']:>5.2f} {st['f1']:>5.2f}  {st['support']}",
        )

    lines.append("\nConfusion (rows=truth, cols=pred, only non-zero):")
    for truth, preds in report["confusion"].items():
        non_zero = {p: c for p, c in preds.items() if c}
        if non_zero:
            lines.append(f"  {truth:<24} {non_zero}")

    misses = [r for r in report["rows"] if not r["correct"]]
    if misses:
        lines.append(f"\nMisclassified ({len(misses)}):")
        for r in misses:
            lines.append(
                f"  {r['session_id']}  truth={r['ground_truth']:<24} pred={r['predicted']:<24} "
                f"src={r['source']}  lat={r['latency_ms']}ms",
            )

    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Eval red-flag detector on train.json")
    parser.add_argument("--train", type=Path, default=DEFAULT_TRAIN, help="Path to train.json")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON report path")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of sessions")
    parser.add_argument(
        "--quiet-judge",
        action="store_true",
        help="Disable CLASSIFIER_DEBUG (no model/source telemetry)",
    )
    args = parser.parse_args()

    if args.quiet_judge:
        os.environ["CLASSIFIER_DEBUG"] = ""

    capture = JudgeCapture()
    logger = logging.getLogger("uvicorn.error")
    logger.addHandler(capture)
    logger.setLevel(logging.INFO)

    train_data: list[dict[str, Any]] = json.loads(args.train.read_text(encoding="utf-8"))
    if args.limit is not None:
        train_data = train_data[: args.limit]

    llm = load_llm()
    api_key_missing = not llm.api_key
    if api_key_missing:
        print("WARNING: OPENROUTER_API_KEY не задан — будет только rule fallback", file=sys.stderr)

    rows: list[dict[str, Any]] = []
    confusion: dict[str, dict[str, int]] = {label: dict.fromkeys(LABEL_SET, 0) for label in LABEL_SET}
    latencies: list[int] = []
    models_used: dict[str, int] = defaultdict(int)
    sources: dict[str, int] = defaultdict(int)
    judge_errors: dict[str, int] = defaultdict(int)

    for session in train_data:
        sid = session.get("session_id", "<unknown>")
        gt = ground_truth_category(session)
        if gt not in LABEL_SET:
            print(f"[skip] {sid}: неизвестный ground truth {gt}", file=sys.stderr)
            continue

        text = format_dialogue(session["messages"])
        capture.reset()
        started_at = time.perf_counter()
        try:
            response = process_risk_detection(llm, text)
        except Exception as exc:
            print(f"[error] {sid}: {type(exc).__name__}: {exc}", file=sys.stderr)
            response = None
        latency_ms = int((time.perf_counter() - started_at) * 1000)

        raw_pred = (response or {}).get("category", CATEGORY_NONE) or CATEGORY_NONE
        pred = raw_pred if raw_pred in LABEL_SET else CATEGORY_NONE
        confusion[gt][pred] += 1
        latencies.append(latency_ms)
        if capture.model:
            models_used[capture.model] += 1
        if capture.final_source:
            sources[capture.final_source] += 1
        if capture.judge_error:
            judge_errors[capture.judge_error] += 1

        rows.append(
            {
                "session_id": sid,
                "ground_truth": gt,
                "predicted": pred,
                "correct": gt == pred,
                "latency_ms": latency_ms,
                "model": capture.model,
                "source": capture.final_source,
                "none_score": capture.none_score,
                "confidence": capture.confidence,
                "judge_error": capture.judge_error,
            }
        )

    metrics = compute_metrics(confusion, LABEL_SET)
    latency_summary = summarize_latency(latencies)

    report: dict[str, Any] = {
        "total_sessions": len(rows),
        "api_key_missing": api_key_missing,
        "metrics": metrics,
        "latency": latency_summary,
        "models_used": dict(models_used),
        "decision_sources": dict(sources),
        "judge_errors": dict(judge_errors),
        "confusion": confusion,
        "rows": rows,
    }

    print(format_report(report))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nReport written to {args.out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
