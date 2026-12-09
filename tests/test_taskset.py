import asyncio
import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, call

import pytest
import verifiers.v1 as vf
from pydantic import ValidationError

from holyfox_natural_japanese_bench import WritingTaskset, taskset
from holyfox_natural_japanese_bench.grading import AXIS_METRICS
from holyfox_natural_japanese_bench.judging import AXES, JudgeResult
from holyfox_natural_japanese_bench.prompts import build_abs_messages
from holyfox_natural_japanese_bench.taskset import (
    GEN_SYSTEM,
    JudgeSpec,
    WritingConfig,
    WritingData,
    WritingState,
    WritingTask,
    WritingTaskConfig,
)


JUDGE_MODELS = ("gpt-6.2-sol", "gpt-6-luna")
JUDGE_LABELS = ("gpt_6_2_sol", "gpt_6_luna")


def load_tasks(**kwargs: Any) -> list[WritingTask]:
    return WritingTaskset(WritingConfig(id="holyfox-natural-japanese-bench", **kwargs)).load()


def make_trace(task: WritingTask, *replies: str | None) -> vf.Trace[WritingData, WritingState]:
    trace = vf.Trace[WritingData, WritingState](
        task=vf.TraceTask[WritingData](type=type(task).__name__, data=task.data), state=WritingState(),
    )
    for reply in replies:
        trace.nodes.append(vf.MessageNode(message=vf.AssistantMessage(content=reply), sampled=True))
    return trace


def write_rows(path: Path, *rows: dict) -> str:
    path.write_text("\n\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")
    return str(path)


@pytest.fixture
def task_rows() -> list[dict]:
    first = {
        "idx": 0, "task_id": "test-handover", "category": "business_comm", "category_ja": "業務文書",
        "subgenre": "引継ぎ", "audience": "担当者", "register": "丁寧", "must_include": ["連絡先"],
        "prompt": "引継ぎ手順を書いてください。",
    }
    return [
        first,
        {**first, "idx": 1, "task_id": "test-notice", "prompt": "臨時休業のお知らせを書いてください。"},
        {**first, "idx": 2, "task_id": "test-request", "prompt": "日程変更の依頼を書いてください。"},
    ]


@pytest.fixture
def data_path(tmp_path: Path, task_rows: list[dict]) -> str:
    first, second, third = task_rows
    return write_rows(tmp_path / "tasks.jsonl", third, first, second)


def ok_result(model: str, overall: int, scores: tuple[int, ...], *, with_issue: bool = False) -> JudgeResult:
    return {
        "model": model, "status": "OK", "error": None, "usage": [{"prompt_tokens": 10, "completion_tokens": 5}],
        "judgment": {
            "missing_points": ["連絡先"] if with_issue else [],
            "issues": [{"quote": "手順", "axis": "正しさ", "severity": "major"}] if with_issue else [],
            "scores": dict(zip(AXES, scores, strict=True)), "overall": overall, "reason": "依頼に沿った本文です。",
        },
    }


def error_result(model: str) -> JudgeResult:
    return {"model": model, "status": "ERROR", "judgment": None, "error": "判定 JSON が不正です", "usage": []}


def test_bundled_tasks() -> None:
    tasks = load_tasks()
    assert len(tasks) == 100
    assert [task.data.idx for task in tasks] == list(range(100))
    assert len({task.data.name for task in tasks}) == 100
    assert {task.data.record["category"] for task in tasks} == {
        "business_comm", "article_opinion", "manual_guide", "summary_synthesis", "edit_translate", "creative_speech",
    }
    columns = (
        "idx", "task_id", "category", "category_ja", "subgenre", "audience", "register", "length_min", "length_max",
        "length_band", "allow_bullets", "source_type", "target_pitfalls", "instruction", "source_label",
        "source_material", "must_include", "prompt", "license", "origin",
    )
    assert all(tuple(task.data.record) == columns for task in tasks)


def test_task_selectors(data_path: str, task_rows: list[dict]) -> None:
    first, second, third = task_rows
    tasks = load_tasks(data_path=data_path)
    assert [task.data.record for task in tasks] == task_rows
    assert [task.data.idx for task in tasks] == [0, 1, 2]
    assert [task.data.name for task in tasks] == [first["task_id"], second["task_id"], third["task_id"]]
    assert [t.data.idx for t in load_tasks(data_path=data_path, max_tasks=1)] == [0]
    ids = [third["task_id"], second["task_id"]]
    assert [t.data.idx for t in load_tasks(data_path=data_path, task_ids=ids)] == [1, 2]
    assert [t.data.idx for t in load_tasks(data_path=data_path, task_ids=ids, max_tasks=1)] == [1]
    assert load_tasks(data_path=data_path, max_tasks=0) == []


@pytest.mark.parametrize("field", ["idx", "task_id"])
def test_duplicate_tasks_raise_at_load(tmp_path: Path, task_rows: list[dict], field: str) -> None:
    first, second, _ = task_rows
    path = write_rows(tmp_path / "duplicates.jsonl", first, {**second, field: first[field]})
    with pytest.raises(ValueError, match=f"{field} が重複"):
        load_tasks(data_path=path)


@pytest.mark.parametrize(("field", "value"), [
    ("idx", True), ("task_id", ""), ("category", "unknown"), ("category", []), ("prompt", ""), ("prompt", " "),
    ("must_include", "連絡先"), ("must_include", [1]), ("category_ja", None), ("subgenre", 1),
    ("audience", []), ("register", None),
])
def test_invalid_task_raises_at_load(tmp_path: Path, task_rows: list[dict], field: str, value: Any) -> None:
    path = write_rows(tmp_path / "invalid.jsonl", {**task_rows[0], field: value})
    with pytest.raises(ValueError, match=field):
        load_tasks(data_path=path)


def test_resolve_prompt(data_path: str, task_rows: list[dict]) -> None:
    assert GEN_SYSTEM == (
        "あなたは日本語の文章作成を行うアシスタントです。"
        "与えられた依頼と制約に従って、指示された形式の本文のみを作成してください。"
    )
    harness = vf.load_harness(vf.HarnessConfig(id="null"))
    prompt = task_rows[0]["prompt"]
    assert harness.resolve_prompt(load_tasks(data_path=data_path)[0].data) == (GEN_SYSTEM, prompt)
    assert harness.resolve_prompt(load_tasks(data_path=data_path, system_prompt="")[0].data) == (None, prompt)
    replacement = "依頼された文章だけを書いてください。"
    custom_task = load_tasks(data_path=data_path, system_prompt=replacement)[0]
    assert harness.resolve_prompt(custom_task.data) == (replacement, prompt)


def test_default_task_config() -> None:
    config = WritingTaskConfig()
    assert config.judge_specs == [JudgeSpec(model="gpt-6.2-sol")]
    assert config.judges == []
    assert config.judge_base_url == "https://api.openai.com/v1"
    assert config.judge_api_key_var == "OPENAI_API_KEY"
    assert config.judge_reasoning_effort == "medium"
    assert config.judge_concurrency == 8
    assert config.judge_retries == 4
    assert config.judge_max_tokens == 12000
    assert config.judge_timeout == 300.0
    assert config.judge_enabled is True


def test_default_judge_label_and_metric(monkeypatch: pytest.MonkeyPatch, data_path: str) -> None:
    result = ok_result("gpt-6.2-sol", 8, (5, 3, 4, 4, 2))
    judge = AsyncMock(return_value=result)
    monkeypatch.setattr(taskset, "call_judge", judge)
    task = load_tasks(data_path=data_path)[0]
    trace = make_trace(task, "解答")

    asyncio.run(task.score(trace))

    judge.assert_awaited_once()
    assert judge.await_args.kwargs["model"] == "gpt-6.2-sol"
    assert trace.info["grading"]["judges"] == {"gpt_6_2_sol": result}
    assert trace.metrics["overall_gpt_6_2_sol"] == result["judgment"]["overall"]


def test_task_config_works_for_flat_args_and_replay(data_path: str) -> None:
    config = vf.EnvConfig(taskset={
        "id": "holyfox-natural-japanese-bench", "data_path": data_path,
        "judge_specs": [{"model": "test/override", "reasoning_effort": ""}], "judge_concurrency": 3,
        "task": {"judge_enabled": False, "judge_concurrency": 5},
    }).taskset
    assert isinstance(config, WritingConfig)
    task = vf.load_taskset(config).load()[0]
    assert WritingTask(task.data).config == WritingTaskConfig()
    assert "judge_specs" not in config.model_dump()
    assert "judge_concurrency" not in config.model_dump()
    restored = vf.EnvConfig.model_validate({"taskset": config.model_dump()}).taskset
    assert isinstance(restored, WritingConfig)
    replay = WritingTask(task.data, config=restored.task)
    assert replay.config == task.config == config.task
    assert replay.config.judge_specs == [JudgeSpec(model="test/override", reasoning_effort="")]
    assert replay.config.judge_concurrency == 3
    assert replay.config.judge_enabled is False


def test_task_config_accepts_dict_specs() -> None:
    config = WritingTaskConfig(judge_specs=[{"model": "test/judge"}])
    assert config.judge_specs == [JudgeSpec(model="test/judge")]


@pytest.mark.parametrize("specs", [[], [{"model": "test/judge", "unknown": 1}], [{"model": ""}]])
def test_invalid_judge_specs_raise(specs: list[dict]) -> None:
    with pytest.raises(ValidationError, match="judge_specs"):
        WritingTaskConfig(judge_specs=specs)


def test_judges_run_once_per_trace_with_concurrent_hooks(monkeypatch: pytest.MonkeyPatch, data_path: str) -> None:
    first_model, second_model = JUDGE_MODELS
    results = {
        first_model: ok_result(first_model, 8, (5, 3, 4, 4, 2)),
        second_model: ok_result(second_model, 6, (3, 5, 2, 4, 4), with_issue=True),
    }
    started: list[str] = []

    async def judge_reply(*args: str, model: str, **kwargs: Any) -> JudgeResult:
        started.append(model)
        await asyncio.sleep(0)
        assert started[-2:] == list(results)
        return results[model]

    judge = AsyncMock(side_effect=judge_reply)
    monkeypatch.setattr(taskset, "call_judge", judge)
    task = load_tasks(data_path=data_path, task={
        "judge_specs": [
            {"model": first_model},
            {"model": second_model, "base_url": "https://other.example.invalid/v1",
             "api_key_var": "OTHER_API_KEY", "reasoning_effort": ""},
        ],
        "judge_base_url": "https://default.example.invalid/v1", "judge_api_key_var": "DEFAULT_API_KEY",
        "judge_reasoning_effort": "medium", "judge_max_tokens": 8000, "judge_timeout": 120,
        "judge_retries": 2, "judge_concurrency": 4,
    })[0]
    text = "手順を記載"
    trace = make_trace(task, "以前の応答", f"<think>思考</think>\n```text\n{text}\n```\n")

    async def score() -> None:
        await asyncio.gather(task.grading(trace), task.writing_score(trace))
        await task.score(trace)
        assert judge.await_count == 2
        await task.score(make_trace(task, "別の応答"))

    asyncio.run(score())

    assert judge.await_count == 4
    system, user = build_abs_messages(task.data.record, text)
    limits = {"max_tokens": 8000, "timeout": 120.0, "retries": 2, "concurrency": 4}
    assert judge.await_args_list[:2] == [
        call(system, user, model=first_model, base_url="https://default.example.invalid/v1",
             api_key_var="DEFAULT_API_KEY", reasoning_effort="medium", **limits),
        call(system, user, model=second_model, base_url="https://other.example.invalid/v1",
             api_key_var="OTHER_API_KEY", reasoning_effort="", **limits),
    ]
    assert trace.rewards == {"score": 0.7}
    assert trace.metrics == {
        "chars": 5.0, "judge_error": 0.0, "overall": 7.0, "overall_gpt_6_2_sol": 8.0,
        "overall_gpt_6_luna": 6.0, "correctness": 4.0, "readability": 4.0, "naturalness": 3.0,
        "fit": 4.0, "expression": 3.0, "issue_penalty": 1.5, "has_missing": 0.5,
    }
    grading = trace.to_record()["info"]["grading"]
    assert grading == trace.state.grading_result
    assert list(grading["judges"]) == list(JUDGE_LABELS)
    assert grading["judges"] == dict(zip(JUDGE_LABELS, results.values(), strict=True))
    assert json.loads(json.dumps(grading)) == grading


def test_one_judge_error_keeps_valid_judgment(monkeypatch: pytest.MonkeyPatch, data_path: str) -> None:
    first_model, second_model = JUDGE_MODELS
    error = error_result(first_model)
    valid = ok_result(second_model, 8, (5, 3, 4, 4, 2))
    monkeypatch.setattr(taskset, "call_judge", AsyncMock(side_effect=[error, valid]))
    task = load_tasks(data_path=data_path, judge_specs=[JudgeSpec(model=model) for model in JUDGE_MODELS])[0]
    trace = make_trace(task, "解答")
    asyncio.run(task.score(trace))

    assert trace.rewards == {"score": 0.8}
    assert trace.metrics == {
        "chars": 2.0, "judge_error": 1.0, "overall": 8.0, "overall_gpt_6_luna": 8.0,
        "correctness": 5.0, "readability": 3.0, "naturalness": 4.0, "fit": 4.0, "expression": 2.0,
        "issue_penalty": 0.0, "has_missing": 0.0,
    }
    assert trace.info["grading"]["judges"] == dict(zip(JUDGE_LABELS, [error, valid], strict=True))


@pytest.mark.parametrize("judge_enabled", [True, False])
def test_no_valid_judgments_keeps_grading(
    monkeypatch: pytest.MonkeyPatch, data_path: str, judge_enabled: bool,
) -> None:
    errors = [error_result(model) for model in JUDGE_MODELS]
    judge = AsyncMock(side_effect=errors)
    monkeypatch.setattr(taskset, "call_judge", judge)
    task = load_tasks(
        data_path=data_path, judge_enabled=judge_enabled,
        judge_specs=[JudgeSpec(model=model) for model in JUDGE_MODELS],
    )[0]
    trace = make_trace(task, "解答")
    with pytest.raises(vf.TaskError, match="有効な判定が無い"):
        asyncio.run(task.score(trace))

    assert trace.rewards == {}
    assert trace.metrics == {"chars": 2.0, "judge_error": 2.0 if judge_enabled else 0.0}
    expected = errors if judge_enabled else [
        {"model": model, "status": "SKIPPED", "judgment": None, "error": None, "usage": []}
        for model in JUDGE_MODELS
    ]
    assert trace.info["grading"]["score"] is None
    assert trace.info["grading"]["judges"] == dict(zip(JUDGE_LABELS, expected, strict=True))
    if judge_enabled:
        assert judge.await_count == 2
    else:
        judge.assert_not_called()


@pytest.mark.parametrize("replies", [(), (None,), ("以前の応答", None)])
def test_missing_response_raises_task_error(
    monkeypatch: pytest.MonkeyPatch, data_path: str, replies: tuple[str | None, ...],
) -> None:
    judge = AsyncMock()
    monkeypatch.setattr(taskset, "call_judge", judge)
    task = load_tasks(data_path=data_path)[0]
    trace = make_trace(task, *replies)
    with pytest.raises(vf.TaskError, match="応答本文を取得できなかった"):
        asyncio.run(task.score(trace))
    assert trace.rewards == trace.metrics == trace.info == {}
    judge.assert_not_called()


def test_axis_metrics_match_judge_axes() -> None:
    assert tuple(AXIS_METRICS) == AXES
