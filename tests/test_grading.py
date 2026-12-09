from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import pytest

from holyfox_natural_japanese_bench.grading import answer_text, clean_text, judge_labels, penalty_of, summarize

if TYPE_CHECKING:
    from holyfox_natural_japanese_bench.judging import JudgeResult


@pytest.mark.parametrize(
    ("reply", "answer"),
    [
        ("　回答 \n", "　回答 \n"),
        ("前置き<think>思考1</think><think>思考2</think>\n本文", "\n本文"),
        ("思考だけが先に出た </think>本文", "本文"),
        ("<think>思考</think>", ""),
        ("<think>思考途中", ""),
        ("<think>思考1</think>本文<think>思考2", "本文"),
    ],
)
def test_answer_text(reply: str, answer: str) -> None:
    assert answer_text(reply) == answer


@pytest.mark.parametrize(
    ("text", "cleaned"),
    [
        ("　 本文 \t\n", "本文"),
        (" \n```text\r\n　本文\r\n次の行  \r\n  ``` \n", "本文\n次の行"),
        (" \n```text\n本文 \n", "```text\n本文"),
        ("冒頭\n```\n本文\n```", "冒頭\n```\n本文\n```"),
        ("```text\n本文\n```\n末尾", "```text\n本文\n```\n末尾"),
        ("```", "```"),
        ("```\n```", ""),
    ],
)
def test_clean_text(text: str, cleaned: str) -> None:
    assert clean_text(text) == cleaned


def test_chars_include_internal_whitespace_after_cleaning() -> None:
    reply = "<think>思考</think>\n```text\n　Ａ　文\n字 🙂　\n```"
    text = clean_text(answer_text(reply))
    assert text == "Ａ　文\n字 🙂"
    chars = len(text)
    assert chars == 7
    assert summarize({}, chars)["metrics"]["chars"] == float(chars)


@pytest.mark.parametrize(
    ("models", "labels"),
    [
        (["openai/gpt-6.2-sol", "openai/gpt-6-luna"],
         ["gpt_6_2_sol", "gpt_6_luna"]),
        (["a/x-1", "b/x.1"], ["x_1", "x_1_2"]),
        (["a/x", "b/x-2", "c/x", "d/x"], ["x", "x_2", "x_3", "x_4"]),
        (["a/!!!", "???", "b/日本語"], ["judge", "judge_2", "judge_3"]),
        (["--Solo...MODEL-1_", "a/b/Nested"], ["solo_model_1", "nested"]),
    ],
)
def test_judge_labels(models: list[str], labels: list[str]) -> None:
    assert judge_labels(models) == labels


@pytest.mark.parametrize(
    ("issues", "penalty"),
    [
        ([{"severity": "minor"}, {"severity": "major"}], 4),
        ([{"severity": "MAJOR"}], 3),
        ([{}, {"severity": None}, {"severity": 123}], 3),
        (["major", None], 2),
        ([], 0),
        (None, 0),
        ({"severity": "major"}, 0),
    ],
)
def test_penalty_of(issues: object, penalty: int) -> None:
    assert penalty_of(issues) == penalty


def _judge_result(
    status: Literal["OK", "ERROR", "SKIPPED"], judgment: dict | None = None,
) -> JudgeResult:
    return {
        "model": "example/model",
        "status": status,
        "judgment": judgment,
        "error": "取得失敗" if status == "ERROR" else None,
        "usage": [],
    }


@pytest.mark.parametrize(("overall", "numeric"), [("8", 8.0), (7.5, 7.5)])
def test_summarize_uses_only_successful_judgment(overall: str | float, numeric: float) -> None:
    judgment = {
        "overall": overall,
        "scores": {"正しさ": 4, "読みやすさ": "3", "自然さ": 4.5, "適合": 2, "表現の質": 5},
    }
    judges = {"judge_b": _judge_result("ERROR"), "judge_a": _judge_result("OK", judgment)}

    result = summarize(judges, 17)

    assert list(result["judges"]) == ["judge_b", "judge_a"]
    assert result["judges"] == judges
    assert result["score"] == numeric / 10
    assert result["metrics"] == {
        "chars": 17.0,
        "judge_error": 1.0,
        "overall": numeric,
        "overall_judge_a": numeric,
        "correctness": 4.0,
        "readability": 3.0,
        "naturalness": 4.5,
        "fit": 2.0,
        "expression": 5.0,
        "issue_penalty": 0.0,
        "has_missing": 0.0,
    }
    assert all(isinstance(value, float) for value in result["metrics"].values())


@pytest.mark.parametrize(("status", "errors"), [("ERROR", 2.0), ("SKIPPED", 0.0)])
def test_summarize_without_valid_judgments(status: Literal["ERROR", "SKIPPED"], errors: float) -> None:
    judges = {"judge_a": _judge_result(status), "judge_b": _judge_result(status)}
    assert summarize(judges, 5) == {
        "judges": judges,
        "score": None,
        "metrics": {"chars": 5.0, "judge_error": errors},
    }


def test_summarize_zero_penalty_for_two_clean_judgments() -> None:
    judgment = {
        "overall": 8,
        "scores": {"正しさ": 4, "読みやすさ": 4, "自然さ": 4, "適合": 4, "表現の質": 4},
        "issues": [],
        "missing_points": [],
    }
    judges = {"judge_a": _judge_result("OK", judgment), "judge_b": _judge_result("OK", judgment)}
    metrics = summarize(judges, 5)["metrics"]
    assert metrics["issue_penalty"] == 0.0
    assert metrics["has_missing"] == 0.0


MEASURED_CASES = [
    pytest.param(
        {'missing_points': [],
         'issues': [{'quote': '(請求書番号W-417)', 'axis': '正しさ', 'severity': 'minor'},
                    {'quote': 'ご確認いただけますでしょうか', 'axis': '自然さ', 'severity': 'minor'},
                    {'quote': 'お知らせいただければ十分です', 'axis': '自然さ', 'severity': 'minor'},
                    {'quote': '確認', 'axis': '表現の質', 'severity': 'minor'}],
         'scores': {'正しさ': 4, '読みやすさ': 5, '自然さ': 4, '適合': 5, '表現の質': 4},
         'overall': 8,
         'reason': '必須要点をすべて自然な敬語で織り込み、決めつけない配慮や選択肢の示し方も的確。半角括弧の表記揺れ、「確認」の反復、やや冗長な敬語表現が小さな難点だが、ほぼ完成形のビジネスメールとして出せる品質。'},
        {'missing_points': [],
         'issues': [{'quote': 'お支払期限としておりましたが', 'axis': '正しさ', 'severity': 'minor'},
                    {'quote': '5月末日をお支払期限としておりましたが、期限から', 'axis': '読みやすさ', 'severity': 'minor'},
                    {'quote': 'ご確認いただけますでしょうか', 'axis': '自然さ', 'severity': 'minor'},
                    {'quote': 'お振込日だけお知らせいただければ十分です', 'axis': '自然さ', 'severity': 'minor'}],
         'scores': {'正しさ': 4, '読みやすさ': 4, '自然さ': 4, '適合': 5, '表現の質': 4},
         'overall': 8,
         'reason': '必須要点はすべて押さえ、字数と形式も指定どおりです。「行き違いの可能性」で角を立てない配慮も自然に入っています。一方で、「お支払い」と「お支払期限」の送り仮名が揃っていません。第2段落の一文が長く、「十分です」はやや素っ気なく響きます。'},
        {'overall': 8.0,
         'overall_judge_a': 8.0,
         'overall_judge_b': 8.0,
         'correctness': 4.0,
         'readability': 4.5,
         'naturalness': 4.0,
         'fit': 5.0,
         'expression': 4.0,
         'issue_penalty': 4.0,
         'has_missing': 0.0},
        4,
        0.8,
        id="case_1",
    ),
    pytest.param(
        {'missing_points': [],
         'issues': [{'quote': '机を運んでくださった方', 'axis': '適合', 'severity': 'major'},
                    {'quote': '今日という日を迎えることができました', 'axis': '自然さ', 'severity': 'minor'},
                    {'quote': '皆さんが歩く道とが重ならないように', 'axis': '読みやすさ', 'severity': 'minor'}],
         'scores': {'正しさ': 4, '読みやすさ': 5, '自然さ': 4, '適合': 4, '表現の質': 4},
         'overall': 8,
         'reason': '必須要点はおおむね網羅され、話し言葉の敬体、間を取る記号、案内の順序も読み手に届く形です。ただし資料の「机を並べ直した」が感謝箇所で「机を運んだ」とずれ、定型的ですこし硬い言い回しが残るため、細部に調整余地があります。'},
        {'missing_points': [],
         'issues': [{'quote': '今日という日を迎えることができました', 'axis': '自然さ', 'severity': 'minor'},
                    {'quote': '机を運んでくださった方', 'axis': '適合', 'severity': 'minor'},
                    {'quote': '今年も、この集会所と中庭を会場に', 'axis': '表現の質', 'severity': 'minor'},
                    {'quote': 'そのれんをくぐったら……右手のお部屋へどうぞ', 'axis': '表現の質', 'severity': 'minor'},
                    {'quote': '準備に手を貸してくださったすべての皆さん', 'axis': '表現の質', 'severity': 'minor'}],
         'scores': {'正しさ': 5, '読みやすさ': 5, '自然さ': 4, '適合': 4, '表現の質': 4},
         'overall': 8,
         'reason': '必須要点はすべて入っており、会場の順路を耳で追える構成になっています。「……」で間を示す工夫も依頼に合っています。一方で、「今日という日を迎えることができました」は定型的な言い回しです。また、資料では「並べ直した」とある作業を「机を運んで」と言い換えていてずれがあります。「皆さん」と「……」の繰り返しも単調です。'},
        {'overall': 8.0,
         'overall_judge_a': 8.0,
         'overall_judge_b': 8.0,
         'correctness': 4.5,
         'readability': 5.0,
         'naturalness': 4.0,
         'fit': 4.0,
         'expression': 4.0,
         'issue_penalty': 5.0,
         'has_missing': 0.0},
        4,
        0.8,
        id="case_2",
    ),
    pytest.param(
        {'missing_points': [],
         'issues': [{'quote': '誰かがそれを止めに立つ足音は、いつまでも聞こえない', 'axis': '自然さ', 'severity': 'minor'},
                    {'quote': '風が吹くわけでもないのに、離す気になれなかった', 'axis': '読みやすさ', 'severity': 'minor'},
                    {'quote': 'その中でまだ何かが鳴っている気がした', 'axis': '読みやすさ', 'severity': 'minor'}],
         'scores': {'正しさ': 5, '読みやすさ': 4, '自然さ': 4, '適合': 5, '表現の質': 5},
         'overall': 9,
         'reason': '窓口の台に札を置く書き出し、係の問いをきっかけにポットの笛の音が蘇る構成、音の前後で札に触れる手が押さえつけから指先・指の腹へと変わる描写が緊密に連動し、依頼の要点をすべて満たす。最後の動作の意味は委ねられており、常体も一貫。慣用語のずれ(「止めに立つ」)や論理の飛び(「風が吹くわけでもないのに」)など細部の曖昧さがわずかに残るが、全体としては熟練した掌編。'},
        {'missing_points': ['「一人につき一つだけ預かる」という窓口の制約が本文から読み取れない(記憶を預かる窓口であることも台詞から間接的に分かる程度)'],
         'issues': [{'quote': 'その中でまだ何かが鳴っている気がした', 'axis': '読みやすさ', 'severity': 'minor'},
                    {'quote': 'さっきまで押さえつけていたものに', 'axis': '表現の質', 'severity': 'minor'},
                    {'quote': '金属の蓋が擦れる短い音', 'axis': '表現の質', 'severity': 'minor'},
                    {'quote': '自分の体温が残っているだけだと分かっていても', 'axis': '自然さ', 'severity': 'minor'},
                    {'quote': '私はいつのまにか札から指を離していた', 'axis': '表現の質', 'severity': 'minor'}],
         'scores': {'正しさ': 5, '読みやすさ': 4, '自然さ': 5, '適合': 4, '表現の質': 4},
         'overall': 8,
         'reason': '常体の文が引き締まっており、音の描写と、押さえる手から撫でて裏返す手への変化が具体的に描けている。結末も読者に委ねられている。一方で「一人一つ」の設定が読み取れない。ほかに「その中」の指す先がやや曖昧な点、「擦れ」の重複、「押さえつけていたもの」の回りくどさなど、細部に小さな難がある。'},
        {'overall': 8.5,
         'overall_judge_a': 9.0,
         'overall_judge_b': 8.0,
         'correctness': 5.0,
         'readability': 4.0,
         'naturalness': 4.5,
         'fit': 4.5,
         'expression': 4.5,
         'issue_penalty': 4.0,
         'has_missing': 0.5},
        4,
        0.85,
        id="case_3",
    ),
    pytest.param(
        {'missing_points': [],
         'issues': [{'quote': '置く場所の高さに合わせて選んでください', 'axis': '読みやすさ', 'severity': 'minor'},
                    {'quote': '鉛筆を一時的に置いておく場所として使えます', 'axis': '表現の質', 'severity': 'minor'},
                    {'quote': 'なお、木製の背板は取り外せない構造です', 'axis': '自然さ', 'severity': 'minor'}],
         'scores': {'正しさ': 5, '読みやすさ': 4, '自然さ': 5, '適合': 5, '表現の質': 4},
         'overall': 9,
         'reason': '原文の翻訳調をほぼ完全に消し、必須要点六つをすべて自然な敬体で盛り込み、320〜480字・段落分け・箇条書きなしの指定も満たしている。細部には「選んで」の目的語の省略、「置いておく」の重複、「なお」のやや定型的な接続が残るが、いずれも小さな調整で済む。'},
        {'missing_points': [],
         'issues': [{'quote': '水平な浅いくぼみがあり', 'axis': '自然さ', 'severity': 'minor'},
                    {'quote': '鉛筆を一時的に置いておく場所として使えます', 'axis': '表現の質', 'severity': 'minor'},
                    {'quote': '木製の背板は取り外せない構造です', 'axis': '自然さ', 'severity': 'minor'},
                    {'quote': '開いた本を確かめたくなることがあります', 'axis': '表現の質', 'severity': 'minor'}],
         'scores': {'正しさ': 5, '読みやすさ': 5, '自然さ': 4, '適合': 4, '表現の質': 4},
         'overall': 8,
         'reason': '必須要点はすべて押さえ、字数も範囲内です。翻訳調はほぼ解消され、敬体も自然です。ただ「水平な」「一時的に置いておく場所」「構造です」に原文の硬さが残っています。手元での使い方が浮かぶような描写もやや控えめです。'},
        {'overall': 8.5,
         'overall_judge_a': 9.0,
         'overall_judge_b': 8.0,
         'correctness': 5.0,
         'readability': 4.5,
         'naturalness': 4.5,
         'fit': 4.5,
         'expression': 4.0,
         'issue_penalty': 3.5,
         'has_missing': 0.0},
        3.5,
        0.85,
        id="case_4",
    ),
]


@pytest.mark.parametrize(("a", "b", "metrics", "issue_count", "score"), MEASURED_CASES)
def test_summarize_matches_measured_aggregation(
    a: dict, b: dict, metrics: dict[str, float], issue_count: float, score: float,
) -> None:
    judges = {"judge_a": _judge_result("OK", a), "judge_b": _judge_result("OK", b)}

    result = summarize(judges, 42)

    assert result["judges"] == judges
    assert result["score"] == score
    assert result["metrics"] == {"chars": 42.0, "judge_error": 0.0, **metrics}
    assert (len(a.get("issues") or []) + len(b.get("issues") or [])) / 2 == issue_count
