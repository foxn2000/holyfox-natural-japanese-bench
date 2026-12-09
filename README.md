# HolyFox Natural Japanese Benchmark

## 概要

本リポジトリ（`foxn2000/holyfox-natural-japanese-bench`）は、LLM が書く日本語の文章の自然さ、読みやすさ、場面への適合を測る記述式ベンチマーク「HolyFox Natural Japanese Benchmark」（パッケージ名 `holyfox-natural-japanese-bench`）の評価環境である。評価環境は `verifiers` 0.2.0 の v1 API で実装している。各問は 1 件の文章作成の依頼で構成し、被験モデルは依頼、長さや形式の制約、資料を読み、本文だけを書く。

収録する問題は 100 問である。100 問はすべてこのベンチマークのために作成した問題であり、既存の記事、書籍、Web ページ、実在の説明書の引用や翻案を含まない。問題に現れる企業名、製品名、団体名、人名、連絡先はすべて架空のものである。

収録した 100 問は 6 つのカテゴリに分かれる。各カテゴリの構成を次の表に示す。

| `category` | `category_ja` | 問数 | `task_id` 接頭辞 | 主な内容 |
| --- | --- | ---: | --- | --- |
| `business_comm` | ビジネス・対人連絡 | 20 | `BIZ` | 断りのメール、納期遅延のお詫び、苦情への一次返信、登壇依頼、社内の相談、保護者への連絡など |
| `article_opinion` | 発信・解説・意見文 | 20 | `ART` | 専門外の読者に向けた技術解説、子ども向けの科学読み物、導入事例、プレスリリース、随筆、レビュー、企画書など |
| `manual_guide` | 実用説明・案内文 | 15 | `MAN` | 家電の取扱説明、防災の手引き、自治体の手続き案内、高齢者向けの案内、社内マニュアル、FAQ など |
| `summary_synthesis` | 情報整理・要約 | 15 | `SUM` | 障害対応のチャット、会議の発言録、メールの往復、複数のヒアリングメモ、自由記述アンケートなどの要約 |
| `edit_translate` | 編集・リライト・英日翻訳 | 15 | `EDT` | 翻訳調の文章の修正、公用文の平易化、下書きの推敲、音声の文字起こしの整文、英文の和訳 |
| `creative_speech` | 創作・スピーチ・語り | 15 | `CRT` | 結婚式や送別会のスピーチ、開会の挨拶、動画のナレーション、短編小説、童話など |

パッケージ名は `holyfox-natural-japanese-bench`、Python のモジュール名は `holyfox_natural_japanese_bench`、バージョンは `0.1.0` である。同じ内容のデータセットを Hugging Face の `DataPilot/holyfox-natural-japanese-bench`（https://huggingface.co/datasets/DataPilot/holyfox-natural-japanese-bench）にも収録している。本リポジトリの主なファイル構成を以下に示す。

```text
LICENSE                              CC BY 4.0 の全文
pyproject.toml
holyfox_natural_japanese_bench/__init__.py
holyfox_natural_japanese_bench/taskset.py            設定、タスクの読み込み、採点の登録（verifiers v1）
holyfox_natural_japanese_bench/prompts.py            採点プロンプト
holyfox_natural_japanese_bench/judging.py            ジャッジの呼び出し、判定 JSON の取り出しと検証
holyfox_natural_japanese_bench/grading.py            回答本文の整形、ジャッジ別の判定の集計
holyfox_natural_japanese_bench/data/tasks.jsonl      100 問
tests/                               pytest のテスト（112 件）
```

同梱の `holyfox_natural_japanese_bench/data/tasks.jsonl` は 1 行 1 問で構成する。各行は次の順に 20 列を持つ。

- `idx`：0〜99 の通し番号。
- `task_id`：問題 ID（例 `BIZ-01`）。
- `category`、`category_ja`：カテゴリの ID と日本語名。
- `subgenre`：問題の種類（例「取引先への見積・提案の辞退メール」）。
- `audience`：想定する読み手。
- `register`：求める文体。
- `length_min`、`length_max`、`length_band`：指定する字数の下限と上限、長さの帯（`short`、`medium`、`long`）。
- `allow_bullets`：箇条書きや番号つきの手順を使ってよいかどうかを示す真偽値。
- `source_type`：資料の種類。
- `target_pitfalls`：その問で出やすい不自然さ（各問 3 項目。例「二重敬語」）。
- `instruction`：依頼文。
- `source_label`、`source_material`：資料の見出しと本文（資料の無い 10 問は空文字）。
- `must_include`：採点で確かめる必須の要点や条件（各問 4〜6 項目）。
- `prompt`：被験モデルにそのまま渡す問題文。
- `license`、`origin`：全問共通でそれぞれ `CC-BY-4.0`、`original_synthetic`。

## 問の形

評価時には、被験モデルへ `system` メッセージ 1 件と `user` メッセージ 1 件を渡し、ツールを使わない 1 回の応答で本文を得る。`system` メッセージの既定の文面（`holyfox_natural_japanese_bench/taskset.py` の `GEN_SYSTEM`）は「あなたは日本語の文章作成を行うアシスタントです。与えられた依頼と制約に従って、指示された形式の本文のみを作成してください。」である。

`user` メッセージには `prompt` 列をそのまま渡す。`prompt` は、（1）依頼文（`instruction`）、（2）長さと形式の指定、（3）資料（見出しは `【資料】`、`【原文】`、`【これまでのやりとり】` など。資料のある 90 問のみ）の順に並ぶ。全 100 問の `prompt` に「出力は本文だけにしてください。前置き、後書き、見出しの記号(#)、太字(**)、絵文字は使わないでください。文字数は全角で数えます。」という指定が入る。箇条書きの事実を資料とする 60 問には、「資料にない数値・条件・固有名詞を勝手に書き足さないでください」という指定も加わる。

`must_include` と `target_pitfalls` は `prompt` に含めない。`must_include` は採点時に採点用モデル（以下、ジャッジ）へ渡し、`target_pitfalls` は被験モデルにもジャッジにも渡さない。

収録した 100 問の長さ、形式、資料の種類、字数の内訳は次のとおりである。

- **長さの帯（`length_band`）**：`short` が 29 問（指定範囲 240〜600 字）、`medium` が 50 問（350〜950 字）、`long` が 21 問（700〜1,350 字）。
- **箇条書きの可否（`allow_bullets`）**：箇条書きや番号つきの手順を使ってよい問（`true`）が 23 問、使わない問（`false`）が 77 問。
- **資料の種類（`source_type`）**：`original_facts`（箇条書きの事実）が 60 問、`original_synthetic_log`（チャットや発言録などの記録）が 15 問、`original_source_text`（直す対象の日本語の文章）が 8 問、`original_english_text`（訳す対象の英文）が 7 問、`original_prompt`（資料なし。依頼文のみ）が 10 問。
- **字数の統計**：`prompt` の長さは 279〜1,672 字（中央値 672.5 字）である。指定する本文の長さは、下限が 240〜1,000 字、上限が 360〜1,350 字である。

問の例として、`BIZ-01` の `prompt` 全文を示す。

```text
製造会社の購買担当として、新しい搬送ラインの提案を見送る旨を取引先の営業担当者にメールで伝えてください。現場に合わせて検討してくれた相手の手間に感謝し、今回の判断と従来の部品取引を区別して説明してください。

長さは 280〜420 字。箇条書きは使わず、段落に分けた文章で書いてください。下の資料にある内容をもとに書き、資料にない数値・条件・固有名詞を勝手に書き足さないでください。出力は本文だけにしてください。前置き、後書き、見出しの記号(#)、太字(**)、絵文字は使わないでください。文字数は全角で数えます。

【資料】
・差出人は折羽装具製作所の購買担当・岸野。宛先は帆目搬送部品の営業担当・篠井。
・両社の取引は8年目。現在は組立工程で使うローラーを毎月発注。
・6月3日に篠井が作業場を実測し、通路をふさがない配置図と見積書を届けてくれた。
・生産部門と検討した結果、今回の新ライン導入は見送ると決定。
・据え付け工事を含む総額が、今期の設備予算の上限を超える。
・現場では高さの異なる二つの作業台への接続が必要だが、提案機の排出口は高さ固定。
・ローラーの定期発注は従来どおり継続。新ラインの再見積もりは求めない。
```

`BIZ-01` の `must_include` は次の 5 項目である。

- 現場の実測と配置図作成への感謝
- 今回の新ライン導入の見送り
- 工事込みの総額が今期予算を超えること
- 排出口が固定で高さの異なる作業台に対応できないこと
- ローラーの定期発注は継続

## インストールと実行

上記の 100 問を手元で実行するには、Python 3.11〜3.13 と `uv` が必要である。本パッケージをインストールすると、`verifiers` 0.2.0 の評価コマンド `eval` も入る。

```bash
git clone https://github.com/foxn2000/holyfox-natural-japanese-bench.git
cd holyfox-natural-japanese-bench
uv venv
uv pip install .
```

OpenAI の API で先頭の 2 問を実行する例を以下に示す。被験モデルとジャッジの両方が環境変数 `OPENAI_API_KEY` を使う。

```bash
.venv/bin/eval holyfox-natural-japanese-bench --harness.id null \
  -m gpt-6-luna \
  --client.base-url https://api.openai.com/v1 --client.api-key-var OPENAI_API_KEY \
  --no-push -n 2 -o outputs/gpt-6-luna
```

各オプションの意味は次のとおりである。

- `--harness.id null`：`system` メッセージと問題文だけを渡し、ツールを使わない 1 回の応答を得る指定。これを付けないと、`eval` は `verifiers` の既定のハーネス（bash などのツールを持つエージェント）で実行する。
- `--no-push`：結果を Prime Intellect のプラットフォームへ送らず手元だけに残す指定（`eval` は既定で結果をプラットフォームへ送る）。
- `-n 2`：実行する問の数。省くと 100 問すべてを実行する。
- `-m`、`--client.base-url`、`--client.api-key-var`：被験モデルの名前、接続先 URL、API キーを読む環境変数名。
- `-o`：出力先のディレクトリ。実行すると `config.toml`（解決後の設定）、`traces.jsonl`（1 行が 1 回の実行記録）、`eval.log` が生成される。

実行が終わると、報酬 `score` と各指標の平均が端末に表示される。

Python から問題を読み込む例を以下に示す。

```python
from holyfox_natural_japanese_bench import WritingTaskset
from holyfox_natural_japanese_bench.taskset import WritingConfig

tasks = WritingTaskset(WritingConfig(id="holyfox-natural-japanese-bench")).load()
record = tasks[0].data.record  # data/tasks.jsonl の 1 行(dict)
```

同梱の `pytest` テスト（112 件）の実行とパッケージのビルドには、以下のコマンドを使う。

```bash
uv run --with pytest pytest -q
uv build
```

## タスクセットの引数

評価の実行時に対象の問題やジャッジの設定を変更するため、タスクセットは以下の引数を受け付ける。`eval` ではタスクセットの引数を `--taskset.<名前>` の形で渡し、名前の下線はハイフンで書く（`task_ids` は `--taskset.task-ids`）。

- `data_path`（`--taskset.data-path`）：同梱の `holyfox_natural_japanese_bench/data/tasks.jsonl` の代わりに読む JSONL ファイルのパス。既定は空文字であり、同梱データを読む。
- `task_ids`（`--taskset.task-ids`）：`task_id` で対象を絞る指定。複数のときは空白で区切って並べる（例 `--taskset.task-ids BIZ-01 ART-01`）。
- `max_tasks`（`--taskset.max-tasks`）：`task_ids` での絞り込みと `idx` 順の整列の後、先頭から件数を制限する指定。
- `system_prompt`（`--taskset.system-prompt`）：被験モデルに渡す `system` メッセージ。既定は `GEN_SYSTEM` の文面である。空文字（`--taskset.system-prompt ''`）にすると `system` メッセージを付けず、問題文だけを渡す。

ジャッジの引数は `--taskset.task.<名前>` の形で渡す。

- `judge_specs`：ジャッジのリスト。JSON の配列で渡す。各要素は `model`（必須）と、任意の `base_url`、`api_key_var`、`reasoning_effort` を持つオブジェクトである。任意の 3 つを省いたジャッジは、`judge_base_url`、`judge_api_key_var`、`judge_reasoning_effort` の値を使う。ジャッジは 1 つ以上必要であり、既定は `gpt-6.2-sol` の 1 つである。
- `judge_base_url`：ジャッジの接続先 URL（OpenAI の Chat Completions API）。既定は `https://api.openai.com/v1` である。
- `judge_api_key_var`：ジャッジの API キーを読む環境変数名。既定は `OPENAI_API_KEY` である。
- `judge_reasoning_effort`：ジャッジの推論強度。既定は `medium` である。Chat Completions のリクエストに `reasoning_effort` として付ける。空文字にすると付けない。
- `judge_concurrency`：ジャッジ 1 つあたりの同時呼び出し数。既定は `8` である。
- `judge_retries`：ジャッジの再試行回数。既定は `4` である。
- `judge_max_tokens`：ジャッジの最大出力トークン数。リクエストに `max_completion_tokens` として付ける。既定は `12000` である。
- `judge_timeout`：ジャッジ呼び出しの応答待ちの制限時間。既定は `300` 秒である。
- `judge_enabled`：ジャッジを呼ぶかどうかの指定。既定は `true` である。`--taskset.task.judge-enabled false` にするとジャッジを呼ばず、回答の生成だけを行う。このときどの回答にも報酬は付かず、採点できない回答として記録される。

以下の指定例は、前の節の `eval` コマンドの末尾に追加して使う。

ジャッジを 2 つにする例を以下に示す。この例では指標に `overall_gpt_6_2_sol` と `overall_gpt_6_1_terra` が記録され、`overall` は 2 つの平均になる。

```bash
  --taskset.task.judge-specs '[{"model": "gpt-6.2-sol"}, {"model": "gpt-6.1-terra"}]'
```

2 つ目のジャッジだけ、接続先 URL、API キーの環境変数名、推論強度を個別に指定する例を以下に示す。この例では、2 つ目のジャッジは環境変数 `JUDGE_B_API_KEY` のキーを使い、推論強度の指定を付けない。環境変数名とモデル名は使う構成に合わせて書き換える。

```bash
  --taskset.task.judge-specs '[{"model": "gpt-6.2-sol"}, {"model": "gpt-6.1-terra", "base_url": "https://api.openai.com/v1", "api_key_var": "JUDGE_B_API_KEY", "reasoning_effort": ""}]'
```

対象の問を絞り、`system` メッセージを付けず、ジャッジを呼ばない例を以下に示す。

```bash
  --taskset.task-ids BIZ-01 ART-01 --taskset.system-prompt '' --taskset.task.judge-enabled false
```

## 採点

被験モデルの応答は、`holyfox_natural_japanese_bench/taskset.py`、`holyfox_natural_japanese_bench/prompts.py`、`holyfox_natural_japanese_bench/judging.py`、`holyfox_natural_japanese_bench/grading.py` を用いて次の手順で採点する。

1. 被験モデルの最後の応答から本文を取り出す。`</think>` 以前の思考部分（および閉じられていない `<think>` 以降）があれば落とし、前後の空白を除く。全体が ```` ``` ```` で囲まれていれば中身だけを取り出す。この文章を評価対象とし、Python の `len` で数えた文字数を `chars` とする。
2. ジャッジごとに 1 回ずつ、採点プロンプトを付けて LLM を呼び出す。ジャッジには、評価の 5 観点の定義、カテゴリ別の「適合」の基準、採点のしかた、課題の情報（カテゴリ、`subgenre`、`audience`、`register`、`must_include`）、問題文（`prompt`）、評価対象の文章を渡す。
3. ジャッジは 5 項目を持つ JSON を返す。項目は、`missing_points`（抜け落ちた、または誤って書かれた必須要点）、`issues`（問題のある箇所。最大 12 か所。各要素は 30 字以内の引用 `quote`、観点 `axis`、重さ `severity` を持つ）、`scores`（5 観点それぞれ 1〜5 の整数）、`overall`（全体の 1〜10 の整数）、`reason`（理由。150 字以内）である。
4. 応答から JSON を取り出して検証する。検証では、`overall` が 1〜10、5 観点が 1〜5、`issues` と `missing_points` が配列であることを確かめる。JSON が壊れている場合、検証を通らない場合、応答が空の場合、API がエラーを返した場合は `judge_retries` 回まで再試行する。HTTP 400、401、403、404 は再試行しない。
5. 有効な判定（検証を通った判定）を返したジャッジの結果を等しい重みで平均し、報酬と指標を算出する。

採点プロンプトで定める 5 観点と指標名の対応は次のとおりである。

- **正しさ（`correctness`）**：誤字脱字、助詞や係り受けの誤り、文法の破綻、表記の不統一が無い。
- **読みやすさ（`readability`）**：一文の長さと構造に無理が無く、主語と述語の対応、修飾の掛かり先、指示語の指す先が一読で分かる。
- **自然さ（`naturalness`）**：日本語を母語とする書き手が書いたように自然である。翻訳調、機械的な定型、語の組み合わせや敬語の不自然さが無い。
- **適合（`fit`）**：依頼のジャンル、読み手、目的に合った文体と語彙で、指定（長さ、形式、必須要点）を守っている。カテゴリごとの基準を加える。
- **表現の質（`expression`）**：語の選び方が的確で具体的であり、同じ語や同じ文末の単調な繰り返しが無く、文の長さとリズムに変化がある。

採点プロンプトに示す点の目安と問題箇所の重さは次のとおりである。文章の長さそのものでは加点も減点もせず、指定の長さや形式から外れた場合だけ「適合」で減点するようジャッジに指示している。

- **観点別（1〜5）**：5 は熟練した書き手の文章として直すところが無い、4 は小さな難が 1〜2 か所あるが概ね自然、3 は読めるが直したい箇所や AI らしさが目立つ、2 は不自然さや誤りが読みを妨げる、1 は文章として成り立っていない。
- **全体（1〜10）**：10 は出版物や公式文書としてそのまま出せる、8〜9 はほぼ完成だが細部にごくわずかな調整余地、7 は少し手を入れれば出せる、5〜6 はかなり手を入れる必要がある、3 以下は書き直しが要る。
- **問題箇所の重さ**：`minor` は読みが一瞬止まる程度を指し、`major` は意味が取りにくい、明らかに不自然、敬語破綻、資料との矛盾、他言語混入を指す。

有効な判定を返したジャッジの結果から、評価環境は 1 つの回答ごとに以下の報酬と指標を記録する。

- `score`（報酬）：有効なジャッジの `overall` の平均を 10 で割った値（0.1〜1.0）。
- `overall`：有効なジャッジの `overall` の平均（1〜10）。
- `overall_<ラベル>`：ジャッジ別の `overall`。ラベルはモデル名の最後の `/` より後ろを小文字にし、英数字以外の文字の連なりを `_` 1 つに置き換え、両端の `_` を除いた文字列である（空になる場合は `judge`）。既定のジャッジでは `overall_gpt_6_2_sol` になる。同じラベルが重なると、2 つ目以降に `_2`、`_3` が付く。
- `correctness`、`readability`、`naturalness`、`fit`、`expression`：観点別の点の平均（1〜5）。
- `issue_penalty`：問題箇所の重み付き合計（`minor` を 1、`major` を 3 と数える）の、ジャッジ間の平均。
- `has_missing`：`missing_points` を 1 件以上挙げたジャッジの割合（0〜1）。
- `chars`：評価対象の文章の文字数。
- `judge_error`：呼び出したが、再試行しても有効な判定を得られなかったジャッジの数。

一部のジャッジだけが失敗した回答は、残りのジャッジの判定で採点する。このとき、`judge_error` に失敗した数が入り、失敗したジャッジの `overall_<ラベル>` は記録されない。有効な判定が 1 つも無い回答は 0 点にせず、採点できない回答として記録する。このとき報酬は付かず、実行記録の `errors` に `TaskError` が入るが、`chars` と `judge_error` は記録される。被験モデルの応答本文を取得できなかった場合も `TaskError` が入り、この場合は報酬も指標も記録されない。

ジャッジごとの生の判定は、実行記録（`traces.jsonl` の各行）の `info["grading"]["judges"]` にラベルごとに入る。各要素は `model`（モデル名）、`status`（`OK`、`ERROR`、`SKIPPED` のいずれか）、`judgment`（ジャッジが返した JSON そのまま）、`error`（失敗の理由）、`usage`（試行ごとの使用量）を持つ。`info["grading"]` にはこれらに加えて `score` と `metrics` が入る。

## ライセンス

このベンチマーク（問題、データ、評価環境のコード）は CC BY 4.0 で公開する。全文は `LICENSE` にある。利用、再配布、改変のときは出典としてこのリポジトリを表示する。各問の `license` 列は `CC-BY-4.0`、`origin` 列は `original_synthetic` である。
