import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import pytest
from httpx import Request, Response
from openai import APIConnectionError, APIStatusError
from openai.types import CompletionUsage

from holyfox_natural_japanese_bench import judging


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"overall": 8}', {"overall": 8}),
        ('```json\n{"overall": 8}\n```', {"overall": 8}),
        ('判定はこちらです。\n{"overall": 8}\n以上です。', {"overall": 8}),
        ('{"issues": ["指摘",], "overall": 8,}', {"issues": ["指摘"], "overall": 8}),
        ('["判定"]', None),
        ('{"overall": }', None),
    ],
)
def test_parse_json(text: str, expected: dict | None) -> None:
    assert judging.parse_json(text) == expected


@pytest.fixture
def judgment() -> dict:
    return {
        "missing_points": ["要点"],
        "issues": [{"quote": "表現", "axis": "自然さ", "severity": "minor"}],
        "scores": {"正しさ": 1, "読みやすさ": 2, "自然さ": 3, "適合": 4, "表現の質": 5},
        "overall": 8,
        "reason": "判定理由",
    }


def test_valid_abs(judgment: dict) -> None:
    assert judging.valid_abs(judgment)


def test_valid_abs_rejects_missing_axis(judgment: dict) -> None:
    del judgment["scores"]["自然さ"]
    assert not judging.valid_abs(judgment)


@pytest.mark.parametrize("overall", [0, 11])
def test_valid_abs_rejects_out_of_range_overall(judgment: dict, overall: int) -> None:
    judgment["overall"] = overall
    assert not judging.valid_abs(judgment)


@pytest.mark.parametrize("score", [0, 6])
def test_valid_abs_rejects_out_of_range_axis(judgment: dict, score: int) -> None:
    judgment["scores"]["自然さ"] = score
    assert not judging.valid_abs(judgment)


def test_valid_abs_accepts_numeric_strings(judgment: dict) -> None:
    judgment["overall"] = "8"
    judgment["scores"]["自然さ"] = "3"
    assert judging.valid_abs(judgment)


@pytest.mark.parametrize("field", ["issues", "missing_points"])
def test_valid_abs_rejects_non_list(judgment: dict, field: str) -> None:
    judgment[field] = {}
    assert not judging.valid_abs(judgment)


def test_valid_abs_accepts_missing_lists(judgment: dict) -> None:
    del judgment["issues"], judgment["missing_points"]
    assert judging.valid_abs(judgment)


@pytest.mark.parametrize("value", [None, [], "判定"])
def test_valid_abs_rejects_non_dict(value: object) -> None:
    assert not judging.valid_abs(value)


_USAGE = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}


def completion(content: str | None) -> SimpleNamespace:
    message = SimpleNamespace(content=content)
    usage = CompletionUsage(**_USAGE)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


@pytest.fixture
def mock_judge(monkeypatch: pytest.MonkeyPatch) -> tuple[Mock, AsyncMock, AsyncMock]:
    client = AsyncMock()
    create = client.chat.completions.create
    client.__aenter__.return_value = client
    factory = Mock(return_value=client)
    sleep = AsyncMock()
    monkeypatch.setenv("TEST_JUDGE_KEY", "fake-key")
    monkeypatch.setattr(judging, "AsyncOpenAI", factory)
    monkeypatch.setattr(judging.asyncio, "sleep", sleep)
    monkeypatch.setattr(judging.random, "uniform", Mock(return_value=0.25))
    return factory, create, sleep


async def judge(
    *, reasoning_effort: str | None = None, retries: int = 2, concurrency: int = 2,
    base_url: str = "https://example.invalid/v1", model: str = "mock/model",
) -> judging.JudgeResult:
    return await judging.call_judge(
        "採点基準", "解答", model=model, base_url=base_url,
        api_key_var="TEST_JUDGE_KEY", reasoning_effort=reasoning_effort,
        max_tokens=200, timeout=32, retries=retries, concurrency=concurrency,
    )


@pytest.mark.parametrize("effort", [None, "", "medium"])
def test_call_judge_success(
    mock_judge: tuple[Mock, AsyncMock, AsyncMock], judgment: dict, effort: str | None,
) -> None:
    factory, create, sleep = mock_judge
    create.return_value = completion(json.dumps(judgment))

    result = asyncio.run(judge(reasoning_effort=effort))

    assert result == {
        "model": "mock/model", "status": "OK", "judgment": judgment, "error": None, "usage": [_USAGE],
    }
    factory.assert_called_once_with(
        api_key="fake-key", base_url="https://example.invalid/v1", timeout=32, max_retries=0,
    )
    expected = {
        "model": "mock/model", "max_completion_tokens": 200,
        "messages": [
            {"role": "system", "content": "採点基準"},
            {"role": "user", "content": "解答"},
        ],
    }
    if effort == "medium":
        expected["reasoning_effort"] = "medium"
    create.assert_awaited_once_with(**expected)
    sent = create.await_args.kwargs
    assert "extra_body" not in sent
    assert "max_tokens" not in sent
    assert ("reasoning_effort" in sent) == (effort == "medium")
    sleep.assert_not_awaited()


@pytest.mark.parametrize(
    "invalid",
    [
        pytest.param('{"overall":', id="broken-json"),
        pytest.param("{}", id="invalid-judgment"),
        pytest.param(None, id="missing-content"),
        pytest.param("  ", id="blank-content"),
        pytest.param('{"overall":' + "[" * 2000 + "0" + "]" * 2000 + "}", id="deep-nesting"),
    ],
)
def test_call_judge_retries_invalid_or_empty_content(
    mock_judge: tuple[Mock, AsyncMock, AsyncMock], judgment: dict, invalid: str | None,
) -> None:
    _, create, sleep = mock_judge
    create.side_effect = [completion(invalid), completion(json.dumps(judgment))]

    result = asyncio.run(judge())

    assert result["status"] == "OK"
    assert result["judgment"] == judgment
    assert result["usage"] == [_USAGE, _USAGE]
    assert create.await_count == 2
    sleep.assert_awaited_once_with(1.25)


@pytest.mark.parametrize("connection_failure", [False, True])
def test_call_judge_exhausts_retry_budget(
    mock_judge: tuple[Mock, AsyncMock, AsyncMock], connection_failure: bool,
) -> None:
    _, create, sleep = mock_judge
    if connection_failure:
        create.side_effect = APIConnectionError(request=Request("POST", "https://example.invalid"))
    else:
        create.return_value = completion('{"overall":')

    result = asyncio.run(judge(retries=2))

    assert create.await_count == 3
    assert result["status"] == "ERROR"
    assert result["judgment"] is None
    assert result["error"]
    assert result["usage"] == ([] if connection_failure else [_USAGE] * 3)
    assert sleep.await_args_list == [call(1.25), call(2.25)]


@pytest.mark.parametrize(
    ("status", "delay"), [(400, None), (401, None), (403, None), (404, None), (429, 2.25), (500, 1.25)]
)
def test_call_judge_http_errors(
    mock_judge: tuple[Mock, AsyncMock, AsyncMock], judgment: dict, status: int, delay: float | None,
) -> None:
    _, create, sleep = mock_judge
    response = Response(status, request=Request("POST", "https://example.invalid", content="request-secret"))
    create.side_effect = [
        APIStatusError("fake-key request-secret response-secret", response=response, body="response-secret"),
        completion(json.dumps(judgment)),
    ]

    result = asyncio.run(judge())

    if delay is None:
        assert result["status"] == "ERROR"
        assert result["error"] == f"judge API の呼び出しに失敗しました (APIStatusError, HTTP {status})"
        assert result["judgment"] is None
        assert result["usage"] == []
        assert create.await_count == 1
        sleep.assert_not_awaited()
    else:
        assert result["status"] == "OK"
        assert result["usage"] == [_USAGE]
        assert create.await_count == 2
        sleep.assert_awaited_once_with(delay)


def test_call_judge_missing_key(
    monkeypatch: pytest.MonkeyPatch, mock_judge: tuple[Mock, AsyncMock, AsyncMock],
) -> None:
    factory, create, sleep = mock_judge
    monkeypatch.delenv("TEST_JUDGE_KEY")

    result = asyncio.run(judge())

    assert result == {
        "model": "mock/model", "status": "ERROR", "judgment": None,
        "error": "TEST_JUDGE_KEY が未設定です", "usage": [],
    }
    factory.assert_not_called()
    create.assert_not_awaited()
    sleep.assert_not_awaited()


def test_call_judge_client_configuration_error(
    mock_judge: tuple[Mock, AsyncMock, AsyncMock],
) -> None:
    factory, create, sleep = mock_judge
    factory.side_effect = ValueError("fake-key")

    result = asyncio.run(judge())

    assert result["status"] == "ERROR"
    assert result["error"] == "judge クライアントの設定に失敗しました (ValueError)"
    create.assert_not_awaited()
    sleep.assert_not_awaited()


@pytest.mark.parametrize(
    ("other_options", "expected_peak"),
    [
        ({}, 2),
        ({"base_url": "https://another.invalid/v1"}, 4),
        ({"model": "mock/another"}, 4),
        ({"concurrency": 1}, 3),
    ],
)
def test_call_judge_concurrency(
    mock_judge: tuple[Mock, AsyncMock, AsyncMock], judgment: dict,
    other_options: dict, expected_peak: int,
) -> None:
    _, create, _ = mock_judge
    active = 0
    peak = 0

    async def run_concurrently() -> list[judging.JudgeResult]:
        started = asyncio.Event()
        release = asyncio.Event()

        async def respond(**kwargs: object) -> SimpleNamespace:
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            started.set()
            try:
                await release.wait()
                return completion(json.dumps(judgment))
            finally:
                active -= 1

        create.side_effect = respond
        tasks = [asyncio.create_task(judge()) for _ in range(3)]
        tasks += [asyncio.create_task(judge(**other_options)) for _ in range(3)]
        await started.wait()
        release.set()
        return await asyncio.gather(*tasks)

    results = asyncio.run(run_concurrently())

    assert peak == expected_peak
    assert create.await_count == 6
    assert all(result["status"] == "OK" for result in results)
