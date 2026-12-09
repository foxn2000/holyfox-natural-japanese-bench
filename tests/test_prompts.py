import json
from hashlib import sha256
from importlib import resources

import pytest

from holyfox_natural_japanese_bench.prompts import (
    ABS_SYSTEM,
    ABS_USER,
    CATEGORY_FIT,
    CONSTRUCT_TEMPLATE,
    build_abs_messages,
)

# 測定時の4定数を UTF-8 で連結して計算した値。辞書はキー順の JSON にする。
PROMPTS_SHA256 = "acf62274553a694d0bf58c6621e27f1567be440fab58ebad5141db681aa807d2"


@pytest.mark.parametrize(
    ("must_include", "expected_block"),
    [
        (["集合時刻", "持ち物"], "  - 集合時刻\n  - 持ち物"),
        ([], "  (なし)"),
    ],
)
def test_build_abs_messages(must_include: list[str], expected_block: str) -> None:
    task = {
        "category": "business_comm",
        "category_ja": "ビジネス・対人連絡",
        "subgenre": "社内連絡",
        "audience": "参加者",
        "register": "丁寧",
        "must_include": must_include,
        "prompt": "参加者に集合時刻を知らせてください。",
    }
    text = "集合は {時刻} です。\n```\n{}\n```"
    system, user = build_abs_messages(task, text)

    assert system == ABS_SYSTEM
    assert f"<request>\n{task['prompt']}\n</request>" in user
    assert f"<text>\n{text}\n</text>" in user
    assert f"- 必須要点・条件:\n{expected_block}\n\n" in user
    assert CATEGORY_FIT[task["category"]] in user


def test_bundled_tasks() -> None:
    path = resources.files("holyfox_natural_japanese_bench").joinpath("data", "tasks.jsonl")
    with path.open(encoding="utf-8") as source:
        tasks = [json.loads(line) for line in source if line.strip()]

    categories = {
        "business_comm",
        "article_opinion",
        "manual_guide",
        "summary_synthesis",
        "edit_translate",
        "creative_speech",
    }
    assert len(tasks) == 100
    assert len({task["task_id"] for task in tasks}) == 100
    assert {task["category"] for task in tasks} == categories
    assert categories <= CATEGORY_FIT.keys()
    for task in tasks:
        system, user = build_abs_messages(task, "確認用の文章です。")
        assert system == ABS_SYSTEM, task["task_id"]
        assert CATEGORY_FIT[task["category"]] in user, task["task_id"]


def test_prompt_constants_hash() -> None:
    category_fit = json.dumps(CATEGORY_FIT, ensure_ascii=False, sort_keys=True)
    combined = category_fit + CONSTRUCT_TEMPLATE + ABS_SYSTEM + ABS_USER
    assert sha256(combined.encode("utf-8")).hexdigest() == PROMPTS_SHA256
