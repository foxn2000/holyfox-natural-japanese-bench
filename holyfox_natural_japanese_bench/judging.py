"""OpenAI の Chat Completions API でジャッジを呼び出し、判定 JSON を検証する。"""

from __future__ import annotations

import asyncio
import json
import os
import random
import re
from threading import Lock
from typing_extensions import Any, Literal, TypedDict

from openai import AsyncOpenAI
from openai.types import CompletionUsage
from openai.types.chat import ChatCompletionMessageParam

AXES: tuple[str, ...] = ("正しさ", "読みやすさ", "自然さ", "適合", "表現の質")

_SEMAPHORES: dict[tuple[asyncio.AbstractEventLoop, str, str, int], asyncio.Semaphore] = {}
_SEMAPHORES_LOCK = Lock()


class JudgeResult(TypedDict):
    model: str
    status: Literal["OK", "ERROR", "SKIPPED"]
    judgment: dict | None
    error: str | None
    usage: list[dict]


def parse_json(text: str) -> dict | None:
    t = text.strip()
    t = re.sub(r"^```(?:json)?", "", t).strip()
    t = re.sub(r"```$", "", t).strip()
    i, j = t.find("{"), t.rfind("}")
    if i < 0 or j < 0:
        return None
    s = t[i : j + 1]
    for cand in (s, re.sub(r",\s*([}\]])", r"\1", s)):
        try:
            return json.loads(cand)
        except json.JSONDecodeError:
            continue
    return None


def valid_abs(p: object) -> bool:
    if not isinstance(p, dict):
        return False
    sc = p.get("scores")
    if not isinstance(sc, dict):
        return False
    try:
        ov = float(p.get("overall"))
        if not (1 <= ov <= 10):
            return False
        for a in AXES:
            v = float(sc[a])
            if not (1 <= v <= 5):
                return False
        if not isinstance(p.get("issues", []), list):
            return False
        if not isinstance(p.get("missing_points", []), list):
            return False
        return True
    except (TypeError, ValueError, KeyError):
        return False


def _semaphore(base_url: str, model: str, concurrency: int) -> asyncio.Semaphore:
    key = (asyncio.get_running_loop(), base_url, model, concurrency)
    with _SEMAPHORES_LOCK:
        if key not in _SEMAPHORES:
            for previous in list(_SEMAPHORES):
                if previous[0].is_closed():
                    del _SEMAPHORES[previous]
            _SEMAPHORES[key] = asyncio.Semaphore(concurrency)
        return _SEMAPHORES[key]


async def call_judge(
    system: str, user: str, *,
    model: str, base_url: str, api_key_var: str,
    reasoning_effort: str | None,
    max_tokens: int, timeout: float, retries: int, concurrency: int,
) -> JudgeResult:
    api_key = os.environ.get(api_key_var)
    if not api_key:
        return {
            "model": model, "status": "ERROR", "judgment": None,
            "error": f"{api_key_var} が未設定です", "usage": [],
        }

    try:
        client = AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=timeout, max_retries=0)
    except Exception as exc:
        return {
            "model": model, "status": "ERROR", "judgment": None,
            "error": f"judge クライアントの設定に失敗しました ({type(exc).__name__})", "usage": [],
        }

    messages: list[ChatCompletionMessageParam] = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    options: dict[str, Any] = {}
    if isinstance(reasoning_effort, str) and reasoning_effort:
        options["reasoning_effort"] = reasoning_effort

    usage: list[dict] = []
    error = "judge の試行回数がありません"
    try:
        async with client:
            semaphore = _semaphore(base_url, model, concurrency)
            for attempt in range(retries + 1):
                status = None
                try:
                    async with semaphore:
                        completion = await client.chat.completions.create(
                            model=model, messages=messages, max_completion_tokens=max_tokens, **options
                        )
                except Exception as exc:
                    status_code = getattr(exc, "status_code", None)
                    status = status_code if isinstance(status_code, int) else None
                    detail = f"{type(exc).__name__}, HTTP {status}" if status else type(exc).__name__
                    error = f"judge API の呼び出しに失敗しました ({detail})"
                    if status in (400, 401, 403, 404):
                        break
                else:
                    reported = getattr(completion, "usage", None)
                    if isinstance(reported, CompletionUsage):
                        usage.append(reported.model_dump(mode="json", exclude_none=True))
                    choices = getattr(completion, "choices", None)
                    message = getattr(choices[0], "message", None) if isinstance(choices, list) and choices else None
                    content = getattr(message, "content", None)
                    if isinstance(content, str) and content.strip():
                        try:
                            parsed = parse_json(content)
                            if parsed is not None and valid_abs(parsed):
                                return {
                                    "model": model, "status": "OK", "judgment": parsed,
                                    "error": None, "usage": usage,
                                }
                        except (ValueError, RecursionError, OverflowError):
                            pass
                        error = "judge の JSON または判定値が不正です"
                    else:
                        error = "judge の応答が空です"
                if attempt < retries:
                    delay = 2**attempt * (2 if status == 429 else 1)
                    await asyncio.sleep(delay + random.uniform(0, delay / 4))
    except Exception as exc:
        error = f"judge の処理に失敗しました ({type(exc).__name__})"

    return {"model": model, "status": "ERROR", "judgment": None, "error": error, "usage": usage}
