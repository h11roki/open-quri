# Quri Demo API

learning-app の動作確認用の簡易 API サーバ（受講者向け契約サブセット準拠・FastAPI）です。
教材の事前索引（`index.sqlite`）に対するローカル検索（キーワード + ベクトル）つきの
RAG チャットを、単体で動く形で提供します。

- 検索エンジン本体: [`packages/chat-core`](../../packages/chat-core)（`quri-chat-core`）
- 検索の実装: sqlite による `Retriever` 実装（このアプリの `src/infrastructure/retrieval/`）
- 会話の最初の質問は、回答のモデルに送る前に、アプリが質問文のままベクトル検索します。2 問目からは、
  検索するかどうかと検索語をモデルが決めます（[ADR 0005](../../docs/adr/0005-search-question-first.md)）

## 必要なもの

- [uv](https://docs.astral.sh/uv/) 0.12.10 以降（`pnpm dev` の事前チェックは `uv run --no-build` で動かす。古い uv では
  チェックが失敗して MSW モックモードで起動するので、`uv self update` で更新する）
- 次のどれか（チャット応答とクエリ埋め込みに使用。各自で用意。2 つを[組み合わせる](#配布された索引を使い回答だけ-nova-にする)こともできる）
  - OpenAI API キー（`LLM_PROVIDER=openai`。既定）
  - Gemini API キー（`LLM_PROVIDER=gemini`。[Google AI Studio](https://aistudio.google.com/apikey) の無料枠でよい。
    [Gemini（無料枠）で動かす](#gemini無料枠で動かす)を参照）
  - Amazon Bedrock を使える AWS のプロファイル（`LLM_PROVIDER=bedrock`。
    [Amazon Bedrock で動かす](#amazon-bedrock-で動かす)を参照）

## セットアップ

```bash
cd apps/demo-api
uv sync --all-extras
```

## サーバの起動

教材索引（後述）を用意したうえで、環境変数を設定して起動します。

```bash
# .env または環境変数で設定
LLM_PROVIDER=openai                    # 既定値（openai、gemini、bedrock。チャット応答の提供元）
# EMBEDDING_PROVIDER=gemini            # 任意（質問と索引の埋め込みの提供元。書かなければ LLM_PROVIDER と同じ）
OPENAI_API_KEY=sk-...                  # どちらかの提供元が openai のとき必須
GEMINI_API_KEY=...                     # どちらかの提供元が gemini のとき必須
AWS_PROFILE=...                        # どちらかの提供元が bedrock のとき使う（未設定なら boto3 の既定の認証情報）
AWS_REGION=us-east-1                   # 既定値（bedrock のリージョン）
ANSWER_AGENT_MODEL_NAME=gpt-5.6-luna   # 必須（LLM_PROVIDER のモデル名。Gemini なら例: gemini-3.5-flash-lite）
INDEX_DB_PATH=data/index.sqlite        # 既定値
CHAT_DB_PATH=data/chat.sqlite          # 既定値（gitignore 済み・使い捨て）
MATERIALS_DIR=data/materials           # 既定値（教材ファイルの静的配信元）
PUBLIC_BASE_URL=http://localhost:8001  # 既定値（教材ファイルの配信 URL に使う）
CORS_ORIGINS=http://localhost:5173     # 既定値（learning-app の dev サーバ origin。複数はカンマ区切り）
QURI_TRACE=1                           # 任意（回答までの流れを書き出す。後述「トレースを読む」）
QURI_TRACE_FILE=data/traces.jsonl      # 既定値（トレースの書き出し先）

uv run uvicorn "src.main:create_app" --factory --reload --host 127.0.0.1 --port 8001
```

- `.env.example` を `.env` に写して値を入れると、上の設定をまとめて用意できます
  （`.env.example` では `QURI_TRACE=1` にしてあります）
- 必須設定や索引が欠けている場合は、設定方法を案内するエラーで起動に失敗します
- 索引を作った埋め込みモデルが、検索に使う埋め込みモデルと違う場合も、両方のモデル名を示す
  エラーで起動に失敗します（[埋め込みモデルの照合](#埋め込みモデルの照合)）
- 会話履歴は `chat.sqlite` に保存されます。壊れた場合は削除すれば空の状態で再生成されます
- バージョン分岐導入前など、現行スキーマと互換性のない `chat.sqlite` は自動移行されません。
  エラーの案内に従って旧DBを削除し、demo-apiを再起動して空のDBを再生成してください

## トレースを読む

`QURI_TRACE=1` で起動すると、質問ごとに回答までの流れ（トレース）を、demo-api のターミナルと
`QURI_TRACE_FILE`（既定 `data/traces.jsonl`）に書き出します。未設定なら何も書き出しません。

ターミナルには、1 回の質問ぶんを区切りの中にまとめて出します。

```
--- trace ---
[question]    演習用のブランチを作り直したいときのコマンドを教えてください。
[tool call]   keyword_search(query="ブランチ 作り直す lec08")
[tool return] 5件
              c51d5265 第8回_演習資料       keyword 1.00  準備：lec08 ブランチを作る …
              …
[answer basis] grounded  申告 2 / 採用 1 / 外した 1
              97d4b158-a46b-4f8e-…  検索で返っていない ID
[citations]   第8回_演習資料
[answer]      1,234字  12.3秒  入力 8,123 / 出力 912 トークン
[versions]    model=gpt-5.6-luna  prompt=3f2a9c01d4e7
--- end trace ---
```

- `[tool call]` / `[tool return]`: 検索のツールと検索語、返ったチャンク（ID の先頭 8 文字・
  教材名・検索の種類・スコア・本文の先頭）。会話の最初の質問では、1 件目はアプリが質問文のまま呼んだものです
- `[answer basis]`: AI が `record_answer_basis` で申告した回答の種類（answer_type）と、根拠に申告した
  チャンクの数・引用に採った数・外した数。外した ID は全桁と理由を出します
  - `UUID として読めない ID`（`invalid_uuid`）
  - `検索で返っていない ID`（`not_returned`）: 申告の時点までに、その会話の検索で返っていない
  - `表示可（visible）でない ID`（`not_visible`）: 返ってはいるが、受講者に出さない教材
  - AI が申告せずに答えたときは `申告なし` と出し、引用も出しません
- `[versions]`: 回答に使ったモデルと、システムプロンプトの版（全文の SHA-256 の先頭 12 文字）

JSONL には同じ中身を 1 回の質問につき 1 行で書きます。ターミナルに出ない回答の本文、
チャンク本文の先頭 120 文字、スレッドとシーケンスの ID、教材索引のパスと更新日時も入ります。
`answer_basis.declared` が `false` なら、AI は申告せずに答えています。システムプロンプトの全文は、
同じハッシュで初めて出たときだけ `data/prompts/<hash>.txt` に書きます。

`traces.jsonl` には質問の文面が入るため、コミットしないでください（`.gitignore` 済み）。

`jq` で分類したり数えたりできます。

```bash
# answer_type ごとの件数（申告しなかった回答は undeclared）
jq -s 'group_by(.answer_basis.answer_type // "undeclared")
  | map({answer_type: (.[0].answer_basis.answer_type // "undeclared"), count: length})' data/traces.jsonl

# 引用から外した ID がある質問の一覧
jq -c 'select((.answer_basis.rejected // []) | length > 0)
  | {ts, question, rejected: .answer_basis.rejected}' data/traces.jsonl

# システムプロンプトの版ごとの件数（変更の前後を比べる）
jq -s 'group_by(.versions.system_prompt_sha256)
  | map({prompt: .[0].versions.system_prompt_sha256, count: length})' data/traces.jsonl
```

## learning-app との接続

learning-app を**ローカル demo-api モード**（Auth0 なし・このサーバへ直接接続）で起動すると、
ブラウザから教材検索つきチャットを通しで試せます。

いちばん簡単なのはリポジトリルートの `pnpm dev` です。demo-api の前提
（`uv` / `LLM_PROVIDER` と、書いていれば `EMBEDDING_PROVIDER` に対応する API キー（`bedrock` なら不要） / `ANSWER_AGENT_MODEL_NAME` / `data/index.sqlite`）が揃っていれば、
demo-api（`http://localhost:8001`）と learning-app（`http://localhost:5173`）を同時に起動し、
`VITE_API_BASE_URL=http://localhost:8001` を渡してローカル demo-api モードで繋ぎます
（揃っていなければ MSW モックモードにフォールバック）。手順の全体像はルートの
[`README.md`](../../README.md) を参照してください。

demo-api と learning-app を別々に起動したい場合:

```bash
# 1) このディレクトリで demo-api を起動（上記「サーバの起動」参照）
uv run uvicorn "src.main:create_app" --factory --reload --host 127.0.0.1 --port 8001

# 2) 別ターミナルで learning-app をローカル demo-api モードで起動
#    apps/learning-app/.env.local に VITE_AUTH0_* が残っていると Auth0 モードに
#    なるため、ローカル demo-api モードでは空にしておくこと。
cd ../learning-app
VITE_API_BASE_URL=http://localhost:8001 pnpm dev   # http://localhost:5173
```

接続まわりの要点:

- **CORS**: ブラウザは `http://localhost:5173` から `http://localhost:8001` へ直接アクセスします。
  demo-api は `CORS_ORIGINS`（既定 `http://localhost:5173`）の origin を許可します。learning-app を
  別ポートで動かす場合はその origin を `CORS_ORIGINS` に追加してください。
- **認証なしの単一ユーザー**: ローカル demo-api モードは Auth0 を使いません。`PUT /v1/users/me` は
  冪等な no-op で、固定の `external_id`（`00000000-0000-0000-0000-000000000001`）を含む 200 を返します。
  ユーザー設定（表示言語など）は `chat.sqlite` に単一ユーザー分だけ保存されます。
- **教材ファイルの配信**: 教材本文は `MATERIALS_DIR` から `GET /static/materials/<file>` で配信されます。
  検索対象に索引化できるのは `.txt` / `.md` のみですが、ビューア表示用のファイルとしては
  `manifest.json` の `file` に置いた任意形式が静的配信されます。
- **未提供の機能**: 以下は open-quri では提供しておらず、該当 API はスタブ応答または未実装になります。
  いずれも画面は壊れず（サイレント劣化）、それ以外の受講者向け機能は通しで動作します。
  - 理解度チェック（クイズ）… スタブ応答（`422` / 空）
  - 講師質問インボックス（`/v1/users/me/instructor-questions`）… 未実装（`404` → インボックス空表示）
  - 推薦トピック（`/v1/users/me/recommended-topics`）… 未実装（`404` → 推薦 pill / サジェスト非表示）

## 1 回答の上限

止まった回答や、増え続ける費用を止めるために、上限を超えた回答は打ち切ります。打ち切った回答は保存されません。

| 上限 | 値 | 画面の表示 |
|---|---|---|
| 時間 | 60 秒 | 「AIの応答を生成できませんでした。しばらくしてからもう一度お試しください。」 |
| モデルへの要求、ツールの呼び出し | 10 回、5 回 | 同上 |
| 合計トークン | 250,000 | 同上 |
| 1 回の要求の入力トークン | 50,000 | 「この会話は長くなりすぎたため、続けることができません。新しいチャットを開始してください。」 |

合計トークンの上限に当たったときは、送り直しても同じところで止まります。新しいチャットにしてください。

どの上限に当たったかは、サーバのログの `limit exceeded` の行に出ます。値の根拠は
[ADR 0010](../../docs/adr/0010-answer-limits.md)、守れる範囲は[安全設計](../../docs/safety-design.md)にあります。

## 配布された教材索引（index.sqlite）を使う

教材索引（`index.sqlite`）と教材ファイルを**配布された場合**は、自分で索引を作る必要は
ありません。配布物は `apps/demo-api/data/` にそのまま展開できる構成で配られます。索引には
チャンクの埋め込みが含まれており、**検索はこの SQLite だけで完結します**（別途ベクトル
データベースは不要です）。

1. 配布された `data/` ディレクトリを `apps/demo-api/` に展開する。既定パス
   （`INDEX_DB_PATH=data/index.sqlite` / `MATERIALS_DIR=data/materials`）に一致するため、
   パス系の環境変数を設定する必要はありません。

   ```
   apps/demo-api/data/
   ├── index.sqlite          # 教材索引（メタデータ + 本文ブロック + 埋め込み）
   └── materials/            # 教材ファイル（PDF 等。索引の materials.file_name と同名）
       └── ...
   ```

2. `LLM_PROVIDER` と、それに対応する API キー、`ANSWER_AGENT_MODEL_NAME` を設定する
   （[サーバの起動](#サーバの起動)と同じ。API キーはクエリ埋め込みとチャット応答に使われます）。
   埋め込みの提供元は、**配布された索引を作ったときと同じもの**にしてください。Gemini の埋め込みで
   作られた索引なら `LLM_PROVIDER=gemini`、OpenAI の埋め込みなら `LLM_PROVIDER=openai`（既定）です。
   回答を別の提供元にするときは、索引に合わせた提供元を `EMBEDDING_PROVIDER` に書きます
   （例: [回答だけ Nova にする](#配布された索引を使い回答だけ-nova-にする)）。
   違うと起動時にエラーになります（[埋め込みモデルの照合](#埋め込みモデルの照合)）。
3. [サーバの起動](#サーバの起動)の手順でサーバを起動し、learning-app から接続する。

```bash
# data/ を apps/demo-api/ に展開した状態で
uv run uvicorn "src.main:create_app" --factory --reload --host 127.0.0.1 --port 8001
```

- 配布された索引は**そのまま使えます**。`build_index.py` を実行する必要はありません
  （実行すると索引が作り直されます）。
- 索引は読み取り専用です。起動時に「教材索引のスキーマバージョンが一致しません」と出た
  場合は、この demo-api のバージョンに合う `index.sqlite` を配布元から取得し直してください。
- 教材ビューアでファイルが 404 になる場合は、`MATERIALS_DIR` 内のファイル名が索引の
  `materials.file_name` と一致しているか確認してください。
- `apps/demo-api/data/` は `.gitignore` 済みです。配布された `index.sqlite` や教材ファイルを置いても
  コミットされません。

## 教材索引（index.sqlite）の作り方

教材ディレクトリを用意し、`manifest.json` で構成を記述します。
対応形式はテキスト教材（`.txt` / `.md`）のみです
（PDF / ipynb の索引化は VLM OCR に依存するため未対応）。

```
data/materials/
├── manifest.json
├── nn.txt
└── prob.txt
```

`manifest.json` の例:

```json
{
  "courses": [
    {
      "slug": "ml-basics",
      "title": "機械学習入門",
      "lectures": [
        {
          "slug": "nn",
          "title": "ニューラルネットワーク",
          "materials": [
            { "title": "NN 講義ノート", "file": "nn.txt" },
            { "title": "非公開ドラフト", "file": "draft.txt", "visible": false }
          ]
        }
      ]
    }
  ]
}
```

- `file` は教材ディレクトリからの相対パス
- `visible: false` の教材は検索（LLM への文脈提供）には使われますが、
  受講者への出典表示には出ません（matsuolab/quri と同じ可視性セマンティクス）
- `google_drive_file_id`（任意）を付けると、その教材の閲覧画面に「Colab で開く」導線が出ます
  （`https://colab.research.google.com/drive/{id}` を新規タブで開く）

索引の生成（チャンクの埋め込みの生成に、埋め込みの提供元の API キーか AWS の認証情報が必要です）:

```bash
# OpenAI の埋め込み（text-embedding-3-large・3072 次元）で作る
EMBEDDING_PROVIDER=openai OPENAI_API_KEY=sk-... uv run python scripts/build_index.py \
  --materials-dir data/materials --output data/index.sqlite

# Gemini の埋め込み（gemini-embedding-001・768 次元）で作る
EMBEDDING_PROVIDER=gemini GEMINI_API_KEY=... uv run python scripts/build_index.py \
  --materials-dir data/materials --output data/index.sqlite

# Bedrock の埋め込み（Titan Text Embeddings V2・1024 次元）で作る
EMBEDDING_PROVIDER=bedrock AWS_PROFILE=... uv run python scripts/build_index.py \
  --materials-dir data/materials --output data/index.sqlite
```

埋め込みの提供元は、サーバと同じく `EMBEDDING_PROVIDER`（無ければ `LLM_PROVIDER`）で決まります。設定は環境変数か
`.env` から読みます。索引には使った埋め込みモデルが記録されるので、サーバは**索引を作ったときと同じ埋め込みの提供元**で
起動してください。索引を作るときもサーバも `.env` の設定だけを使えば、必ずそろいます。上の例のように環境変数で渡した値は、
`.env` より優先されます。

### 埋め込みモデルの照合

ベクトル検索は、質問の埋め込みと索引のチャンクの埋め込みを比べます。違うモデルの埋め込み同士は
比べても意味がないため、サーバは起動時に、索引に記録された埋め込みモデル（名前と次元数）が
検索に使う埋め込みモデルと同じかを確かめます。

| 提供元 | `LLM_PROVIDER` に書いたときのチャット応答 | `EMBEDDING_PROVIDER`（無ければ `LLM_PROVIDER`）に書いたときの、質問と索引の埋め込み |
|---|---|---|
| `openai`（既定） | `ANSWER_AGENT_MODEL_NAME` の OpenAI モデル | `text-embedding-3-large`（3072 次元） |
| `gemini` | `ANSWER_AGENT_MODEL_NAME` の Gemini モデル | `gemini-embedding-001`（768 次元） |
| `bedrock` | `ANSWER_AGENT_MODEL_NAME` の Bedrock モデル | `amazon.titan-embed-text-v2:0`（1024 次元） |

違う場合は、次のようなエラーで起動に失敗します。索引を作った埋め込みの提供元を `EMBEDDING_PROVIDER` に書いて起動するか、
いまの設定で `build_index.py` を実行して索引を作り直してください。教材ファイルがなければ、
[既存の索引から埋め込みだけを作り直せます](#既存の索引から埋め込みだけを作り直す)。

```
教材索引の埋め込みモデルが、検索に使う埋め込みモデルと一致しません。
  索引を作ったモデル: text-embedding-3-large（3072 次元）
  検索に使うモデル:   gemini-embedding-001（768 次元）
```

### 類似度の下限

ベクトル検索は、質問との類似度が高い順に最大 5 件を渡します。Gemini の埋め込みを使うときだけ、類似度が
0.68 より低いブロックを渡しません。関係の薄い教材が出典に付くのを減らすためです。全部外れると、
教材が見つからなかったとモデルに伝えます。

- OpenAI と Bedrock の埋め込みには、下限がありません。値はモデルごとに測って決める必要があり、まだ測っていません
- 教材に答えがあっても、言葉づかいが大きく違うと見つからないことがあります。`QURI_TRACE=1` のトレースで
  `vector_search` が 0 件の質問を探し、下限なしで検索し直して最も高い類似度を見ると、下限が原因か分かります
- `keyword_search` には効きません。2 問目以降の検索にも掛かりますが、測ったのは会話の最初の質問だけです
- 評価の「検索だけ」の指標は、下限なし 5 件の検索です。アプリの検索は「根拠の再現率」で見てください
- 値の決め方と測った結果は [ADR 0011](../../docs/adr/0011-choose-search-settings-and-model.md) にあります

### 既存の索引から埋め込みだけを作り直す

教材ファイルがなくても、手元の索引を別の提供元の埋め込みで作り直せます。PDF から作られた索引にも使えます。

```bash
# 提供元（EMBEDDING_PROVIDER、無ければ LLM_PROVIDER）と認証の設定は、サーバと同じく環境変数か .env から読む
uv run python scripts/reembed_index.py --source data/index.sqlite --output data/index-new.sqlite
```

- 索引にあるチャンクの文をそのまま埋め直します。教材、ブロック、チャンクの ID と文は変わりません
- 元の索引は読むだけです。`--output` のファイルが既にあれば、上書きせずに止まります
- 途中の結果は `<出力>.partial` に 100 件ずつ保存します。止まったら、同じコマンドで続きから始まります。
  最初から作り直すときは、このファイルを削除してください
- チャンクの数だけ文を埋め込むので、提供元の料金と回数の上限を先に確かめてください

新しい索引は `INDEX_DB_PATH` で指定します。`pnpm dev` は `.env` の `INDEX_DB_PATH` を読まないため、絶対パスを環境変数で渡します。

```bash
INDEX_DB_PATH=/absolute/path/to/index-new.sqlite pnpm dev
```

## Gemini（無料枠）で動かす

OpenAI のキーがなくても、Google AI Studio の無料枠の Gemini API キーだけで動かせます。

1. [Google AI Studio](https://aistudio.google.com/apikey) で API キーを作る
2. `apps/demo-api/.env` に次を書く（`GEMINI_API_KEY` を環境変数で渡しているなら、その行は不要）

   ```bash
   LLM_PROVIDER=gemini
   GEMINI_API_KEY=...
   ANSWER_AGENT_MODEL_NAME=gemini-3.5-flash-lite
   ```

3. Gemini の埋め込みで作った索引を用意する。配布された索引を使うか、
   [教材索引の作り方](#教材索引indexsqliteの作り方)に従って `.env` を書いたこのディレクトリで作る

   ```bash
   uv run python scripts/build_index.py --materials-dir data/materials --output data/index.sqlite
   ```

4. リポジトリルートで `pnpm dev` を実行する（または[サーバの起動](#サーバの起動)の手順で起動する）

### 無料枠の上限に達したとき

無料枠には 1 分あたり・1 日あたりの上限があります。上限の値は
[Gemini API のレート制限のページ](https://ai.google.dev/gemini-api/docs/rate-limits)で確認してください。
1 つの質問で、回答のモデルを検索ツールの呼び出しと回答の生成のために複数回（最大 10 回）、
埋め込みモデルを `vector_search` の呼び出しごとに 1 回呼ぶため、続けて質問すると早く上限に達します。
会話の最初の質問では、必ず 1 回は埋め込みモデルを呼びます。

上限に達したときの表示と対処:

| どこで上限に達したか | 画面の表示 | サーバのログ |
|---|---|---|
| 回答のモデル | チャットに「AIの応答を生成できませんでした。しばらくしてからもう一度お試しください。」 | `LLM API エラー: status_code=429`（ログが `limit exceeded` なら、[1 回答の上限](#1-回答の上限)を見る） |
| 質問の埋め込み | エラーは出ず、教材を検索できないまま回答が返る（キーワード検索の結果だけで答えることがある） | `vector_search 例外` と `429 RESOURCE_EXHAUSTED` |

- 1 分あたりの上限なら、1 分ほど待ってから送り直してください
- 1 日あたりの上限なら、上限が戻るまで待つか、別のモデル（`ANSWER_AGENT_MODEL_NAME`）を試してください。
  上限はモデルごとに決まっています
- 大きな教材の索引を作ると、埋め込みの上限に達して `build_index.py` が途中で止まることがあります。
  時間をおいて実行し直してください（索引は毎回作り直されます）

## Amazon Bedrock で動かす

AWS のアカウントだけで動かせます。チャットは Amazon Nova、埋め込みは Amazon Titan Text Embeddings V2 を使います。
Gemini の埋め込みで作った索引があるなら、[回答だけを Nova にする](#配布された索引を使い回答だけ-nova-にする)こともできます。
Bedrock の呼び出しには料金がかかります（[料金](https://aws.amazon.com/bedrock/pricing/)）。

1. `bedrock:InvokeModel` と `bedrock:InvokeModelWithResponseStream` を使えるプロファイルを用意し、ログインする

   ```bash
   aws sso login --profile <your-profile>
   ```

2. `apps/demo-api/.env` に次を書く

   ```bash
   LLM_PROVIDER=bedrock
   AWS_PROFILE=<your-profile>
   AWS_REGION=us-east-1
   ANSWER_AGENT_MODEL_NAME=us.amazon.nova-lite-v1:0
   ```

3. Bedrock の埋め込みで作った索引を、[教材索引の作り方](#教材索引indexsqliteの作り方)に従って作る
4. リポジトリルートで起動する。既定と違うパスの索引を使うときは、`INDEX_DB_PATH` を絶対パスの環境変数で渡す
   （`pnpm dev` は `.env` の `INDEX_DB_PATH` を読まない）

   ```bash
   INDEX_DB_PATH=/absolute/path/to/index-bedrock.sqlite pnpm dev
   ```

### 配布された索引を使い、回答だけ Nova にする

Gemini の埋め込みで作られた索引を、作り直さずに使えます。上の手順 1 のあと、`.env` に次を書いて `pnpm dev` を実行します。

```bash
LLM_PROVIDER=bedrock
EMBEDDING_PROVIDER=gemini
GEMINI_API_KEY=...
AWS_PROFILE=<your-profile>
AWS_REGION=us-east-1
ANSWER_AGENT_MODEL_NAME=us.amazon.nova-lite-v1:0
```

- **質問の文は 2 つの提供元に渡ります。** 回答の提供元（Bedrock）には質問、履歴、検索で返った教材が、埋め込みの提供元
  （Gemini）には検索語（最初の質問では質問文そのもの）が送られます。詳しくは[安全設計](../../docs/safety-design.md#守れないこと)を見てください
- 改善の前後の品質を測ったのは、この組だけです。ほかの組み合わせも起動できますが、Titan の埋め込みを含めて品質は測っていません
  （[ADR 0013](../../docs/adr/0013-choose-embedding-provider-separately.md)）
- `EMBEDDING_PROVIDER` が無い古い版に戻すときは、`.env` からこの行を消してください。残っていると起動しません

### Bedrock のエラーと対処

| 状況 | 画面の表示 | サーバのログと対処 |
|---|---|---|
| 起動時に認証情報を取得できない | demo-api が起動しない（`pnpm dev` では画面だけが開き、質問できない） | 表示されたコマンドでログインし、起動し直す |
| 使用中にログインの期限が切れた | 「予期しないエラーが発生しました」で始まる文 | botocore の例外。ログインし直して送り直す |
| 権限がない、モデルが使えない、混雑している | 「AIの応答を生成できませんでした。しばらくしてからもう一度お試しください。」 | `LLM API エラー` のステータスと理由を見る（ログが `limit exceeded` なら、[1 回答の上限](#1-回答の上限)を見る） |
| 質問の埋め込みだけ失敗した | エラーは出ず、教材を検索できないまま回答が返る | `vector_search 例外` |

### Nova の既知の制限

demo-api は、Nova が本文に書く `<thinking>` を除いて表示します。次の動きは残ります。

| 動き | Nova Lite、1 往復目 |
|---|---|
| 回答に出典が付かない | 120 回中 21 回 |
| `record_answer_basis`、`block_id`、`answer_type` という内部の文字が回答に出る | 120 回中 18 回 |

- 2026-12-24 に、自作の短い教材 4 件とテスト用の埋め込みで測りました。10 種類の質問を 12 回ずつ繰り返しています。
  実際の教材での頻度は違うことがあります
- 最初の質問をアプリが先に検索する（ADR 0005）前の値です
- 2 往復目と Nova Micro は、今の終え方（ADR 0003）にしてからは測っていません
- 教材に答えが無い質問でも、近い話題の教材が出典に付くことがあります。調整用の評価セットでは、答えが無い 8 問のうち 4 問で起きました。
  出典が付いていても、答えが載っているとは限らないので、出典の本文を確かめてください。
  2 つの直し方を試しましたが、効きませんでした（[ADR 0006](../../docs/adr/0006-false-citations-without-an-answer.md)）
- `<thinking>` というタグそのものを質問すると、説明の一部が消えることがあります

### boto3 を使う理由

pydantic-ai の Bedrock 実装が boto3 を必要とします。SSO を含む AWS の認証も boto3 に任せます。
一緒に入るパッケージのライセンスは、boto3、botocore、s3transfer が Apache-2.0、jmespath と six が MIT、
python-dateutil が Apache-2.0 と BSD-3-Clause です。

## 教材の差し替え

1. 教材ディレクトリの `.txt` / `.md` と `manifest.json` を編集する
2. `build_index.py` を再実行する（`index.sqlite` は毎回作り直されます）

索引のスキーマは migration を持ちません。スキーマバージョンが合わない・壊れた場合は
`index.sqlite` を削除して再生成してください。

## テスト・lint

```bash
uv run pytest
uv run ruff check --fix . && uv run ruff format .
```

テストはフェイク埋め込みとフェイクの Gemini API・Bedrock API を使うため、API キーも AWS の認証情報もなしで実行できます。

## 構成

```
src/infrastructure/
  index_db.py                  # index.sqlite のスキーマ・接続
  trace_log.py                 # トレースのターミナル・JSONL への書き出し（QURI_TRACE=1）
  index_builder.py             # manifest + テキスト教材 → 索引生成
  index_reembedder.py          # 既存の索引 → 埋め込みだけを作り直した索引
  chunking.py                  # チャンク分割（matsuolab/quri の pipeline のコピー、150/20 トークン）
  embeddings.py                # Embedder Protocol と OpenAI / Gemini / Bedrock 実装
  bedrock_client.py            # Bedrock のクライアントの作成と、起動時の認証情報の確認
  nova_answer_filter.py        # Nova の回答から考え中の文を除く
  llm_provider.py              # LLM_PROVIDER と EMBEDDING_PROVIDER に応じたチャットモデルと Embedder の組み立て
  retrieval/sqlite_retriever.py  # keyword / vector の Retriever 実装
scripts/build_index.py         # 索引ビルド CLI
scripts/reembed_index.py       # 埋め込みの作り直し CLI
scripts/check_settings.py      # pnpm dev の事前チェック（サーバと同じ設定の読み込みで確かめる）
```

検索の挙動は matsuolab/quri の検索ツールに合わせています:

- keyword: トークン OR マッチ + ヒット数降順（ILIKE 互換の LIKE 検索）
- vector: コサイン類似度の総当たり、チャンク一致をブロック全文に展開（Small-to-Big）
- visible は検索層でフィルタしない（出典表示の境界はエンジン側）
- scope ヒット 0 件でも scope なしへのフォールバック検索はしない
