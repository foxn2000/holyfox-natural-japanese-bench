"""回答本文の整形とジャッジ判定の集計。"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from statistics import mean
from typing_extensions import TYPE_CHECKING, TypedDict

if TYPE_CHECKING:
    from holyfox_natural_japanese_bench.judging import JudgeResult


AXIS_METRICS: dict[str, str] = {
    "正しさ": "correctness",
    "読みやすさ": "readability",
    "自然さ": "naturalness",
    "適合": "fit",
    "表現の質": "expression",
}


class GradingResult(TypedDict):
    judges: dict[str, JudgeResult]
    score: float | None
    metrics: dict[str, float]


def answer_text(reply: str) -> str:
    # 閉じタグだけがある場合も、最後の閉じタグより後を採る。
    tail = reply.rsplit("</think>", 1)[-1]
    return tail.partition("<think>")[0]


def clean_text(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1]).strip()
    return text


def judge_labels(models: Sequence[str]) -> list[str]:
    labels: list[str] = []
    used: set[str] = set()
    for model in models:
        name = model.rsplit("/", 1)[-1].lower()
        base = re.sub(r"[^a-z0-9]+", "_", name).strip("_") or "judge"
        label = base
        suffix = 2
        while label in used:
            label = f"{base}_{suffix}"
            suffix += 1
        labels.append(label)
        used.add(label)
    return labels


def penalty_of(issues: object) -> int:
    if not isinstance(issues, list):
        return 0
    penalty = 0
    for issue in issues:
        severity = issue.get("severity") if isinstance(issue, dict) else None
        penalty += 3 if isinstance(severity, str) and severity.lower() == "major" else 1
    return penalty


def summarize(judges: Mapping[str, JudgeResult], chars: int) -> GradingResult:
    metrics = {
        "chars": float(chars),
        "judge_error": float(sum(result["status"] == "ERROR" for result in judges.values())),
    }
    judgments: dict[str, dict] = {}
    for label, result in judges.items():
        if result["status"] == "OK":
            judgment = result["judgment"]
            assert judgment is not None
            judgments[label] = judgment

    score = None
    if judgments:
        overalls = {label: float(judgment["overall"]) for label, judgment in judgments.items()}
        metrics["overall"] = mean(overalls.values())
        metrics.update({f"overall_{label}": value for label, value in overalls.items()})
        for axis, metric in AXIS_METRICS.items():
            metrics[metric] = mean(float(judgment["scores"][axis]) for judgment in judgments.values())
        metrics["issue_penalty"] = float(mean(
            penalty_of(judgment.get("issues") or []) for judgment in judgments.values()
        ))
        metrics["has_missing"] = mean(
            float(bool(judgment.get("missing_points"))) for judgment in judgments.values()
        )
        score = metrics["overall"] / 10

    return {"judges": dict(judges), "score": score, "metrics": metrics}
