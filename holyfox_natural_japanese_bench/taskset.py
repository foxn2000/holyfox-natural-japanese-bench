"""HolyFox Natural Japanese Benchmark の verifiers v1 タスクセット。"""

from __future__ import annotations

import asyncio
import json
from importlib import resources
from pathlib import Path
from typing import Any

import verifiers.v1 as vf
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator

from holyfox_natural_japanese_bench.grading import GradingResult, answer_text, clean_text, judge_labels, summarize
from holyfox_natural_japanese_bench.judging import JudgeResult, call_judge
from holyfox_natural_japanese_bench.prompts import CATEGORY_FIT, build_abs_messages

GEN_SYSTEM = "あなたは日本語の文章作成を行うアシスタントです。与えられた依頼と制約に従って、指示された形式の本文のみを作成してください。"


class JudgeSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str = Field(min_length=1)
    base_url: str | None = None
    api_key_var: str | None = None
    reasoning_effort: str | None = None


class WritingData(vf.TaskData):
    prompt: str
    record: dict


class WritingState(vf.State):
    grading_result: GradingResult | None = None
    _grading_lock: asyncio.Lock = PrivateAttr(default_factory=asyncio.Lock)


# GradingResult 内の JudgeResult を、両方の型がそろうこのモジュールで解決する。
WritingState.model_rebuild()


class WritingTaskConfig(vf.TaskConfig):
    judge_specs: list[JudgeSpec] = Field(
        default_factory=lambda: [JudgeSpec(model="gpt-6.2-sol")],
        min_length=1,
    )
    judge_base_url: str = "https://api.openai.com/v1"
    judge_api_key_var: str = "OPENAI_API_KEY"
    judge_reasoning_effort: str = "medium"
    judge_concurrency: int = Field(default=8, gt=0)
    judge_retries: int = Field(default=4, ge=0)
    judge_max_tokens: int = Field(default=12000, gt=0)
    judge_timeout: float = Field(default=300.0, gt=0, allow_inf_nan=False)
    judge_enabled: bool = True


class WritingConfig(vf.TasksetConfig):
    data_path: str = ""
    max_tasks: int | None = Field(default=None, ge=0)
    task_ids: list[str] | None = None
    system_prompt: str = GEN_SYSTEM
    task: WritingTaskConfig = Field(default_factory=WritingTaskConfig)

    @model_validator(mode="before")
    @classmethod
    def _move_flat_judge_args(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        flat = {
            key: data[key] for key in WritingTaskConfig.model_fields
            if key.startswith("judge_") and key in data
        }
        if not flat:
            return data
        data = {key: value for key, value in data.items() if key not in flat}
        task = data.get("task", {})
        if isinstance(task, vf.TaskConfig):
            task = task.model_dump()
        if isinstance(task, dict):
            # 再採点でも使えるように、直下の設定を task に移す。
            data["task"] = {**task, **flat}
        return data


class WritingTask(vf.Task[WritingData, WritingState, WritingTaskConfig]):
    async def _grade(self, trace: vf.Trace[WritingData, WritingState]) -> GradingResult | None:
        state = trace.state
        async with state._grading_lock:
            if state.grading_result is not None:
                return state.grading_result
            messages = trace.assistant_messages
            reply = messages[-1].content if messages else None
            if reply is None:
                return None

            text = clean_text(answer_text(reply))
            cfg = self.config
            labels = judge_labels([spec.model for spec in cfg.judge_specs])
            results: list[JudgeResult]
            if cfg.judge_enabled:
                system, user = build_abs_messages(self.data.record, text)
                results = await asyncio.gather(*(
                    call_judge(
                        system, user,
                        model=spec.model,
                        base_url=spec.base_url if spec.base_url is not None else cfg.judge_base_url,
                        api_key_var=spec.api_key_var if spec.api_key_var is not None else cfg.judge_api_key_var,
                        reasoning_effort=(
                            spec.reasoning_effort if spec.reasoning_effort is not None else cfg.judge_reasoning_effort
                        ),
                        max_tokens=cfg.judge_max_tokens,
                        timeout=cfg.judge_timeout,
                        retries=cfg.judge_retries,
                        concurrency=cfg.judge_concurrency,
                    )
                    for spec in cfg.judge_specs
                ))
            else:
                results = [
                    {"model": spec.model, "status": "SKIPPED", "judgment": None, "error": None, "usage": []}
                    for spec in cfg.judge_specs
                ]

            result = summarize(dict(zip(labels, results, strict=True)), len(text))
            state.grading_result = result
            trace.info["grading"] = result
            return result

    @vf.metric
    async def grading(self, trace: vf.Trace[WritingData, WritingState]) -> dict[str, float]:
        result = await self._grade(trace)
        return result["metrics"] if result is not None else {}

    @vf.reward(weight=1.0)
    async def writing_score(self, trace: vf.Trace[WritingData, WritingState]) -> dict[str, float]:
        result = await self._grade(trace)
        if result is None:
            raise vf.TaskError("モデルの応答本文を取得できなかったため採点できません")
        if result["score"] is None:
            raise vf.TaskError("有効な判定が無いため採点できません")
        return {"score": result["score"]}


class WritingTaskset(vf.Taskset[WritingTask, WritingConfig]):
    def load(self) -> list[WritingTask]:
        cfg = self.config
        path = (
            Path(cfg.data_path) if cfg.data_path
            else resources.files("holyfox_natural_japanese_bench").joinpath("data", "tasks.jsonl")
        )
        records: list[dict] = []
        seen_ids: set[str] = set()
        seen_indices: set[int] = set()
        with path.open(encoding="utf-8") as lines:
            for number, line in enumerate(lines, 1):
                if not line.strip():
                    continue
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError(f"{path}:{number}: タスクは JSON オブジェクトが必要です")
                task_id, idx = record.get("task_id"), record.get("idx")
                if not isinstance(task_id, str) or not task_id.strip():
                    raise ValueError(f"{path}:{number}: task_id は空でない文字列が必要です")
                if type(idx) is not int:
                    raise ValueError(f"{task_id}: idx は整数が必要です")
                if task_id in seen_ids:
                    raise ValueError(f"task_id が重複しています: {task_id}")
                if idx in seen_indices:
                    raise ValueError(f"{task_id}: idx が重複しています: {idx}")
                seen_ids.add(task_id)
                seen_indices.add(idx)

                prompt = record.get("prompt")
                if not isinstance(prompt, str) or not prompt.strip():
                    raise ValueError(f"{task_id}: prompt は空でない文字列が必要です")
                category = record.get("category")
                if not isinstance(category, str) or category not in CATEGORY_FIT:
                    raise ValueError(f"{task_id}: 未知の category です ({category!r})")
                for key in ("category_ja", "subgenre", "audience", "register"):
                    if not isinstance(record.get(key), str):
                        raise ValueError(f"{task_id}: {key} は文字列が必要です")
                required = record.get("must_include")
                if not isinstance(required, list) or not all(isinstance(item, str) for item in required):
                    raise ValueError(f"{task_id}: must_include は文字列のリストが必要です")
                if cfg.task_ids is None or task_id in cfg.task_ids:
                    records.append(record)

        records.sort(key=lambda record: record["idx"])
        return [
            WritingTask(
                WritingData(
                    idx=row["idx"], name=row["task_id"], prompt=row["prompt"],
                    system_prompt=cfg.system_prompt or None, record=row,
                ),
                config=cfg.task,
            )
            for row in records[:cfg.max_tasks]
        ]
