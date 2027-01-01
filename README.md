# open-quri

学習支援サービス Quri の一部を、オープンソースとして公開するリポジトリです。AI × 教育の実験的なアイディアを、誰でも手元で試せる状態にすることを目指します。

ライセンスは [Apache License 2.0](LICENSE) です。

## 最終課題での取り組み

AI エンジニアリング実践講座 2026 の最終課題として、[matsuolab/open-quri](https://github.com/matsuolab/open-quri) をフォークして改善しました。言葉は講座に合わせています。ほかの文書での言い方は[対応表](docs/evaluation-terms.md)にあります。

> [!IMPORTANT]
> **回答のモデルを安い Amazon Nova Lite に固定したまま、必要な教材が検索に出る割合が 46.4% から 89.1% に上がりました**（改善 2 の前後を同じ日に交互に測定。差の 95% 区間 +27.6 〜 +58.3 ポイント。[ADR 0005](docs/adr/0005-search-question-first.md)）。1 問の費用は、改善 1 で $0.000554 から $0.000378 に下がりました。今の値は $0.000329 ですが、そこから先は揺れと区別できません（[費用試算](docs/rag-cost-model.md#改善の前後)）。
>
> **悪くなったこと**: 答えが無い 8 問のうち、出典を付けて答えた質問が、改善 2 の前後で 2 問から 4 問に増え、直せていません。
>
> **参考（合格率）**: 改善 2 の前後で 47.9% から 64.1%（39 問。差の 95% 区間 +0.9 〜 +32.5 ポイント）、今の版の答えが無い質問だけでは 25.0% です。採点したのは LLM の採点役で、その確かめも AI（Claude Opus 5.6）が行い、人は確かめていません。そのため、改善の根拠にも合格ラインの判定にも使いません。
>
> どれも自作の調整用 40 問での**暫定の値**です。成果の数字は、報告用の質問で最後に測ってから入れます。そこで「改善した」と言えるのは、時間（回答の最初の文字まで）と費用の 2 つだけです。

### ① 取り組んだテーマと内容

**テーマ 2「RAG の応答品質・速度・コストの最適化」** です。

| 問題設定 | 内容 |
|---|---|
| アプリの目的 | 受講生の質問に、講義の教材をもとに出典を付けて答える |
| 入力 | 質問。講義を絞ることもできる |
| 出力 | 回答と、その根拠にした教材（出典） |
| 正解として書くもの | 回答に必ず入る要点と、根拠になる教材の場所。答えが無い質問には「無い」と書く |

この課題を選んだのは、元の作りに次の弱点があったからです（[弱点の調査](docs/rag-bottlenecks.md)。数字は Nova Lite で測った改善前の値）。

- **検索が教材に届かない。** 必要な教材が検索に出た割合は約 35% で、回答 117 件中 37 件は検索もしていませんでした。これでは、出典から教材に戻って学び直せるという Quri の良さが出ません（[ADR 0005](docs/adr/0005-search-question-first.md)）
- **同じ内容を何度も送る。** 120 回答で、根拠を申告したあとの要求が 100 回あり、多くは同じ回答の繰り返しか短い書き足しでした。20 万人規模では、そのまま費用になります（[ADR 0003](docs/adr/0003-end-run-with-answer-basis.md)）

### ② 追加・改善した機能

```mermaid
flowchart TB
  subgraph before["改善前: 要求は平均 2.57 回"]
    direction LR
    Q1[質問] --> M1["要求: 検索語を決める<br>（検索しないこともある）"] --> S1[検索] --> M2["要求: 回答と根拠の申告"] --> M3["要求: もう一度書く"]
  end
  subgraph after["今: 要求は平均 1.05 回"]
    direction LR
    Q2[最初の質問] --> S2["アプリが必ず検索<br>（改善 2）"] --> M4["要求: 回答と根拠の申告で終える<br>（改善 1）"]
    M4 -.->|まれに検索し直す| S2
  end
  before ~~~ after
```

どちらの改善も、回答が Amazon Nova Lite、質問の埋め込みが Gemini の組で、自作の調整用 40 問（教材に答えがある 32 問、無い 8 問）を前後 3 回ずつ測りました。`LLM_PROVIDER=bedrock` に `EMBEDDING_PROVIDER=gemini` を足すと、配布された索引を作り直さずに[同じ組で動きます](apps/demo-api/README.md#配布された索引を使い回答だけ-nova-にする)。`LLM_PROVIDER=bedrock` だけ（埋め込みは Titan）の品質は、まだ測っていません。改善 2 の「前」は、検索の不具合の直しも入れて測り直したので、改善 1 の「後」と少し違います。

#### 改善 1: 根拠を申告するだけの往復をなくす

- **変えたもの**: 根拠の申告を、回答を終える合図にした。合わせて、指示文とやり直しの回数も変えたので、どれが効いたかは分けられない
- **固定したもの**: モデル、質問、質問の埋め込み、検索の仕組み
- **次に試すこと**: 報告用の質問で、費用、時間、出典を付けて答えた質問の数を測り直す

| 指標 | 前 | 後 |
|---|---|---|
| 1 問あたりのモデルへの要求 | 2.57 回 | 1.84 回 |
| 1 問あたりの費用 | $0.000554 | $0.000378（下がったと言える） |
| 合格率（参考。答えが無い質問も含む 39 問） | 41.0% | 45.3%（差の 95% 区間 −7.7 〜 +16.2 ポイント。上がったとは言えない） |
| 答えが無い質問で、出典が付いた回答 | 24 件中 2 件 | 23 件中 6 件（増えた。原因は分かっていない。1 件は回答の失敗で除く） |

要求の回数と費用の出どころは[費用試算](docs/rag-cost-model.md#改善の前後)、ほかは [ADR 0003](docs/adr/0003-end-run-with-answer-basis.md) です。前（フォーク元に Bedrock への対応などを足した版）は 12/23、後は 12/24 に測ったので、時間は効果として比べていません（[時間帯による違い](docs/adr/0010-answer-limits.md)）。必要な教材が検索に出た割合は、改善 1 の後で、もう 46.6% になっていました（別の日の測定で、原因は確かめていません）。

効くと確かめたのは、回答と申告を同じ応答で書く Nova Lite だけです。申告だけを先に返す Gemini では、5 問で試して、要求は 3 回のままでした（[ADR 0003](docs/adr/0003-end-run-with-answer-basis.md)）。OpenAI のモデルでは測っていません。

#### 改善 2: 最初の質問は、質問文のまま先に検索する

- **変えたもの**: 検索するかどうかをモデルに任せず、会話の最初の質問はアプリが必ずベクトル検索する
- **固定したもの**: モデル、質問、質問の埋め込み（Gemini）、索引、検索の道具とその説明
- **次に試すこと**: 教材が届いても誤る質問に、正解の教材だけを渡し、読み取りの問題かを確かめる

| 指標 | 前 | 後 | 差の 95% 区間 |
|---|---|---|---|
| 必要な教材が検索に出た割合（根拠の網羅） | 46.4% | 89.1% | +27.6 〜 +58.3 ポイント |
| 合格率（参考。答えが無い質問も含む 39 問） | 47.9% | 64.1% | +0.9 〜 +32.5 ポイント |
| 1 問あたりの費用 | $0.000404 | $0.000329 | 0 をまたぐ（減ったとは言えない） |
| 回答の最初の文字まで（平均） | 2.23 秒 | 2.03 秒 | 0 をまたぐ（減ったとは言えない） |
| 完了まで（平均） | 3.63 秒 | 3.58 秒 | 0 をまたぐ（減ったとは言えない） |
| 答えが無い質問で、出典が付いた回答 | 24 件中 6 件 | 24 件中 12 件（悪化） | − |

出どころは [ADR 0005](docs/adr/0005-search-question-first.md) です。質問ごとに見ると、合格に変わった質問が 8、合格でなくなった質問が 3 です（39 問。3 回中 2 回以上の合格を合格と数えた。人の採点とは照合していない参考の値）。

誤った出典が増えたのに入れたのは、測る前に決めた完了の線（検索、合格率、費用、時間）を調整用の質問で満たし、誤った出典には止める線を置かず、「増えたら理由と一緒に書く」と決めていたためです。ただし、合格率は今は参考の扱いなので、回答の質を保てたかは確かめられていません。0 問という合格ライン（[ADR 0008](docs/adr/0008-acceptance-lines.md)）は改善 2 を測ったあとに決めたもので、そのあと 4 つの直しを試しましたが、条件に届かず、入れていません。

#### 合格ラインに対する今の位置

合格ラインは、報告用の質問を測る前に、根拠と一緒に決めました（[ADR 0008](docs/adr/0008-acceptance-lines.md)）。正しさの 70% は、人の採点が届いたら計算し直す予定でしたが、人の採点を行わないと決めたので、70% のままにします。正しさと資料にない時の対応は、報告用の質問でも「判定できない」とし、合格率は参考として並べます。時間の 10 秒は仮の値です。今の値は、改善 2 の後を調整用の質問で測ったものです。

| 観点 | 合格ライン | 今の値 | 判定 |
|---|---|---|---|
| 正しさ（答えがある質問の合格率） | 70% 以上 | 71.9% | 判定できない（人の採点を行っていない。値は参考） |
| 資料にない時の対応（答えが無い質問の合格率） | 80% 以上 | 25.0% | 判定できない（人の採点を行っていない。参考の値は、線より大きく低い） |
| 答えが無い質問に、出典を付けて答えた質問 | 0 問 | 8 問中 4 問 | **満たさない** |
| 完了まで（95 パーセンタイル） | 10 秒以内 | 11 時台 5.43 秒、17〜19 時台 12.00 秒 | **夕方は満たさない** |
| 1 問あたりの費用 | $0.001 以下 | $0.0003 | 満たす |

時間は、[同じアプリと同じ 40 問を別の時間帯に測った値](docs/adr/0010-answer-limits.md)です。夕方は、同じ機械で別の処理も動いていました。

#### そのほかに足したもの

- **20 万人規模の費用試算**: 20 万人が 1 人あたり年 30 問（仮の値）ずつ質問すると、モデルの API は全員で、改善前の月 $277 から、今は月 $165 になる（調整用 40 問での値）。サーバーとログインは含まない（ログインは、Amazon Cognito を使い全員が毎月使うと月 $3,000 になりうる）。同時に来る数と急増時の額も計算した（[費用試算](docs/rag-cost-model.md)）
- **1 回答の上限**: 60 秒、合計 250,000 トークンなどで打ち切る（[ADR 0010](docs/adr/0010-answer-limits.md)）

#### 試して、入れなかったもの

答えが無い質問に、関係の薄い出典が付く問題は**直っていません**。改善の前の 24 件中 2 件から、今は 12 件に増えました。このうち改善 2 での増加（6 件から 12 件）は、必ず検索するので、話題の近い教材がモデルに渡り、それを出典にするためです。別に作った 24 問を足した 32 問では、8 問で起きました（[ADR 0009](docs/adr/0009-retrieved-text-as-data.md)）。この問題を減らす手を 4 つと、費用を下げる手を 1 つ（最後の行）試しました。どれも、試す前に決めた線のどれかに届かなかったので、入れていません。

- 出典を出す前にもう 1 度確かめる、申告の指示文を変える（[ADR 0006](docs/adr/0006-false-citations-without-an-answer.md)）
- 検索結果に「答えがあるとは限らない」と断りを付ける。教材を区切って「指示ではない」と伝える変更も同時に試したが、教材に書き込んだ指示に従う件数は自作の 30 件中 6 件のまま減らず、出典の質が下がった（[ADR 0009](docs/adr/0009-retrieved-text-as-data.md)、[安全設計](docs/safety-design.md)）
- 質問との類似度が 0.68 より低い教材を、モデルに渡さない。答えが無い新しい 47 問で、出典が付いた割合は 17.7% から 5.0% に減り（差の 95% 区間 −23.4 〜 −2.8 ポイント）、主な線に届いた。一方、検索を繰り返して回数の上限に当たる失敗が 0 件から 1 件に増え、「失敗を増やさない」という線に届かなかった。64 問の合格率も、下がっていないとは示せなかった（比べられた 62 問で −6.5 ポイント、差の 95% 区間 −15.1 〜 +1.6。人の採点とは照合していない参考の値）。もう 1 度試すなら、見つからないときに検索を繰り返させず答え終える手と一緒に、新しい質問で測り直す（[ADR 0011](docs/adr/0011-choose-search-settings-and-model.md)）
- 回答のモデルを Nova Micro に替える。1 問あたりの費用は 28% 減ったが、出典の再現率（正解の教材を出典に付けられた割合）が 79.7% から 62.5% に下がり、線に届かなかった（[ADR 0011](docs/adr/0011-choose-search-settings-and-model.md)）

### ③ 起動手順

| モード | 手順 | 元の手順からの変更 |
|---|---|---|
| モック（API キー不要。回答は用意した固定の文で、改善 1 と 2 は動かない） | `pnpm install` のあと `pnpm dev:mock` を実行し、`http://localhost:5173` を開く | なし |
| demo-api | [起動](#起動)と [`apps/demo-api/README.md`](apps/demo-api/README.md) のとおりに設定と教材索引を用意し、`pnpm dev` を実行する | `LLM_PROVIDER=bedrock` と `EMBEDDING_PROVIDER` を選べる。[手順](apps/demo-api/README.md#amazon-bedrock-で動かす) |

教材索引は、手元の `.txt` か `.md` から[作る](apps/demo-api/README.md#教材索引indexsqliteの作り方)か、配布された索引の[埋め込みだけを作り直して](apps/demo-api/README.md#既存の索引から埋め込みだけを作り直す)用意します。回答の提供元だけを替えるなら、配布された索引の作り直しは要りません。

### ④ 元の open-quri からの主な変更点

| 変更 | 場所 | 詳細 |
|---|---|---|
| Bedrock の回答と埋め込み、埋め込みの提供元の選択 | `apps/demo-api/src/infrastructure/` | [ADR 0001](docs/adr/0001-add-bedrock-provider.md)、[ADR 0013](docs/adr/0013-choose-embedding-provider-separately.md) |
| 索引の埋め込みの作り直し | `apps/demo-api/scripts/reembed_index.py` | [ADR 0004](docs/adr/0004-reembed-index-without-rechunking.md) |
| 改善 1（デスクトップ版の回答の終わり方も変わる）、1 回答の上限（時間は demo-api だけ、トークンは `chat-core` の既定値） | `packages/chat-core/`、`packages/chat-presentation-adapters/`、`apps/demo-api/src/main.py` | [ADR 0003](docs/adr/0003-end-run-with-answer-basis.md)、[ADR 0010](docs/adr/0010-answer-limits.md) |
| 改善 2 | `apps/demo-api/src/infrastructure/retrieval/question_search.py` | [ADR 0005](docs/adr/0005-search-question-first.md) |
| 同時に検索すると、結果が混ざるか失敗する不具合の直し | `apps/demo-api/src/infrastructure/index_db.py` | [PR #7](https://github.com/h11roki/open-quri/pull/7) |
| 会話を開き直すと、出典から教材を開けなかった不具合の直し（改善の前からあったもの） | `apps/demo-api/src/presentation/rest/threads.py` | [PR #24](https://github.com/h11roki/open-quri/pull/24) |
| ときどき落ちるテストと、`ruff` の指摘の直し | `packages/auth-react/`、`packages/contracts/` | [PR #18](https://github.com/h11roki/open-quri/pull/18) |
| 評価の道具（合格率の内訳と悪化した質問の報告、合格ラインでの判定を含む） | `apps/demo-api/evaluation/` | [ADR 0002](docs/adr/0002-rag-evaluation.md)、[ADR 0008](docs/adr/0008-acceptance-lines.md)、[PR #13](https://github.com/h11roki/open-quri/pull/13)、[PR #14](https://github.com/h11roki/open-quri/pull/14) |
| 品質ゲートの道具（CI にはまだつないでいない） | `apps/demo-api/evaluation/` | [ADR 0007](docs/adr/0007-quality-gate.md) |
| 安全設計と費用試算の文書 | `docs/` | [安全設計](docs/safety-design.md)、[費用試算](docs/rag-cost-model.md) |

直接の依存に足したライブラリは、Bedrock を呼ぶための **boto3**（Apache-2.0。[一緒に入るもの](apps/demo-api/README.md#boto3-を使う理由)）だけです。測定には、講座が受講生に配布した教材索引（最終課題だけに使え、再配布はできない。このリポジトリには入れていない）、自作の質問、Amazon Bedrock（[AWS サービス条件](https://aws.amazon.com/service-terms/)）、Gemini API（[追加利用規約](https://ai.google.dev/gemini-api/terms)）を使いました。

### ⑤ 特に評価してほしいポイント

1. **モデルを替えずに、回答が教材に届くようにしたこと。** 検索するかをモデルに任せず、アプリが必ず行います
2. **物差しを先に作り、入れなかった変更と悪くなったことも残したこと。** 同じ質問で前後を測り、差の区間と悪くなった質問も出します（[使い方](apps/demo-api/evaluation/README.md)）。先に決めた線のどれかに届かなかった 5 案は入れていません。2 つの改善を作ったあとに、480 件の回答の失敗を分類しました（読んで判定したのは Claude。[失敗の分類](docs/rag-failure-analysis.md)）。採点役（LLM）も調べて直し、不合格を見つけた数は 44 件中 22 件から 41 件に増えました。正しい回答を落とす誤りも、35 件中 0 件から 6 件に増えています。この基準は別の LLM の合否です。人の採点は行わず、代わりに AI（Claude Opus 5.6）が 40 件に合否を付け、採点役と照合しました（不合格を見つけた割合 22/24、κ 0.74）。人は確かめていないので、合格率は参考にとどめています（[ADR 0002](docs/adr/0002-rag-evaluation.md)）
3. **本体に取り込みやすくしたこと。** 構成と技術は元のままで、直接の依存に足したのは boto3 だけです。主な判断は [ADR](docs/adr/) に残しました

## いま動かせるもの

1. **モックモード**: 受講者向け SPA **learning-app** を MSW のモックだけで単体起動。バックエンド・LLM の API キー・認証（Auth0）はいずれも不要
2. **RAG agent モード**: 単体で動く RAG agent（`apps/demo-api`）に learning-app を接続し、教材のローカル検索つきチャットを体験。必要なのは各自の OpenAI API キー、Gemini API キー（Google AI Studio の無料枠でよい）、Amazon Bedrock を使える AWS のプロファイルのどれか 1 つのみ

```
apps/
  learning-app/     # 受講者向け React SPA
  demo-api/         # 単体で動く RAG agent（FastAPI + sqlite ローカル検索）
  desktop/          # デスクトップアプリの試作（検証用。製品のコードではない）
packages/
  ui/                          # @quri/ui            共有 UI コンポーネント
  material-viewer/             # @quri/material-viewer 教材ビューア（PDF / ipynb）
  auth-react/                  # @quri/auth-react    ログイン（useAuth()。Auth0 / 汎用 OIDC）
  contracts/                   # @quri/contracts     受講者向け API 契約
  eslint-config/               # @quri/eslint-config ESLint の共通設定
  chat-core/                   # quri-chat-core      chat ドメイン + RAG チャットエンジン（Python）
  chat-presentation-adapters/  # quri-chat-presentation-adapters chat のイベントを SSE の形式に変換する（Python）
  primitives/                  # quri-primitives     ドメインの基本型（Python）
  ruff-config/                 # quri-ruff-config    ruff の共通設定（Python）
  ast-grep-rules/              # quri-ast-grep-rules ESLint と ruff にない自作の lint ルール（ast-grep・Python）
```

## 必要なもの

- Node.js 24（`.nvmrc` 参照）
- pnpm 10（`packageManager` でピン留め済み）
- （demo-api モードのみ）[uv](https://docs.astral.sh/uv/) 0.12.10 以降と、OpenAI API キー、Gemini API キー、Amazon Bedrock を使える AWS のプロファイルのどれか

## 起動

```bash
pnpm install
pnpm dev            # http://localhost:5173
```

`pnpm dev` は demo-api の前提（uv / `LLM_PROVIDER` と、書いていれば `EMBEDDING_PROVIDER` に対応する API キー（`bedrock` なら不要） / ANSWER_AGENT_MODEL_NAME / 教材索引）が揃っていれば **demo-api + learning-app を同時起動**し、揃っていなければ案内を表示して **MSW モックモード**で起動します。設定は demo-api 自身の設定の読み込みで確かめるので、`apps/demo-api/.env` はサーバと同じ書き方（行末コメントなど）で読まれます。モックモードを明示するには `pnpm dev:mock` を使います。

demo-api モードのセットアップ（環境変数・教材索引の作り方・教材の差し替え）は [`apps/demo-api/README.md`](apps/demo-api/README.md) を参照してください。

### Gemini（無料枠）で動かす

OpenAI のキーがなくても、Google AI Studio の無料枠の Gemini API キーだけで demo-api モードを動かせます。
`apps/demo-api/.env` に次を書き、Gemini の埋め込みで作った教材索引を `apps/demo-api/data/index.sqlite` に置いてから
`pnpm dev` を実行します。

```bash
# apps/demo-api/.env
LLM_PROVIDER=gemini
GEMINI_API_KEY=...                            # 環境変数で渡しているなら書かなくてよい
ANSWER_AGENT_MODEL_NAME=gemini-3.5-flash-lite
```

1 つの質問で Gemini を複数回呼ぶため、無料枠の 1 分あたりの上限にすぐ達します。チャットに
「AIの応答を生成できませんでした。しばらくしてからもう一度お試しください。」と出たら、1 分ほど待ってから送り直してください。
索引の作り方と、上限に達したときの詳しい対処は [`apps/demo-api/README.md` の「Gemini（無料枠）で動かす」](apps/demo-api/README.md#gemini無料枠で動かす)を参照してください。

### Amazon Bedrock で動かす

AWS のアカウントだけでも demo-api モードを動かせます。手順、料金、Nova の既知の制限は
[`apps/demo-api/README.md` の「Amazon Bedrock で動かす」](apps/demo-api/README.md#amazon-bedrock-で動かす)を参照してください。

配布された教材索引（Gemini の埋め込み）は、作り直さずに使えます。`LLM_PROVIDER=bedrock` に `EMBEDDING_PROVIDER=gemini` と
`GEMINI_API_KEY` を足すと、回答は Amazon Nova、質問の埋め込みは Gemini になります。改善の前後を測ったのも、この組です
（[手順](apps/demo-api/README.md#配布された索引を使い回答だけ-nova-にする)）。

> [!NOTE]
> 教材は同梱していません。`apps/demo-api/README.md` の手順で索引（`index.sqlite`）を生成するか、
> 配布された `index.sqlite` と教材ファイルを受け取った場合は `apps/demo-api/README.md` の
> 「配布された教材索引（index.sqlite）を使う」に従って配置してください。

`pnpm dev` で起動した demo-api は、`apps/demo-api/src` と `packages/chat-core/src` のファイルを保存すると自動で再起動します（数秒）。

## GitHub Codespaces で動かす

手元に Node.js・pnpm・uv を入れずに、ブラウザだけで demo-api と learning-app を動かせます。Codespace を作ると、`.devcontainer/` の設定で Node.js 24・pnpm 10・uv と依存が入ります。

Codespace を作ってから最初の質問を送るまで、**約 5 分** かかります（2-core のマシン、プリビルドなしで実測）。

| 区間 | 時間 |
|------|------|
| 作成から、ブラウザで VS Code が開くまで | 約 2 分 |
| 教材索引を置いて展開するまで | 約 1 分 |
| `pnpm dev` を実行してから、ブラウザで learning-app が開けるまで | 約 2 分 |

実測には `.md` 1 件の小さな教材索引を使いました。配布される索引や教材ファイルが大きいときは、アップロードの分だけ長くなります。

### 1. API キーを Codespaces のシークレットに登録する

API キーはコードやファイルに書かず、Codespaces のシークレットとして渡します。Codespace を作る **前に** 登録してください（作った後に登録したときは、Codespace の停止と再開が要ります）。

1. GitHub の [Settings → Codespaces](https://github.com/settings/codespaces) の「Secrets」で「New secret」を押す
2. 次の 2 つを登録し、それぞれ「Repository access」でこのリポジトリを選ぶ

| 名前 | 値 |
|------|-----|
| `OPENAI_API_KEY` | OpenAI API キー |
| `ANSWER_AGENT_MODEL_NAME` | 応答に使うモデル名（例: `gpt-5.6-luna`） |

リポジトリの「Code → Codespaces → … → New with options」から作る場合は、作成画面の「Recommended secrets」でも入力できます。

### 2. Codespace を作る

リポジトリの「Code → Codespaces → Create codespace on main」を押します。ブラウザに VS Code が開き、続けて依存のインストールが走ります。ターミナルにプロンプトが戻るまで待ってください。

### 3. 教材索引と教材ファイルを置く

配布された `data/` ディレクトリを、左のエクスプローラーの `apps/demo-api/` にドラッグ＆ドロップします。置き終えると次の形になります（`apps/demo-api/data/` は `.gitignore` 済みで、コミットされません）。

```
apps/demo-api/data/
├── index.sqlite
└── materials/
```

zip で配られた場合は、zip を `apps/demo-api/` にドロップしてから、ターミナルで展開します。

```bash
cd apps/demo-api && python -m zipfile -e data.zip . && cd -
```

### 4. 起動する

```bash
pnpm dev
```

`learning-app は https://<codespace 名>-5173.app.github.dev で開きます` と表示され、ブラウザの新しいタブで learning-app が開きます。開かないときは、下のパネルの「ポート」タブで 5173 の地球儀のアイコンを押します。

- ブラウザが開くのは learning-app（5173）だけです。API と教材ファイルは learning-app の dev サーバーが demo-api（8001）へ中継するので、どちらのポートも「プライベート」のままで動きます。公開に変える必要はありません
- この中継は、ブラウザで開いた Codespace で使う前提です。VS Code のデスクトップ版から Codespace につないだ場合は動きません

### 5. システムプロンプトを書き換える

システムプロンプトは `pydantic_ai_engine.py` の `_ANSWER_RULES` です。`pnpm dev` を動かしているのとは別のターミナルで、次のコマンドを実行するとエディターで開きます（ターミナルは、パネルの「＋」で増やせます）。

```bash
code packages/chat-core/src/quri_chat_core/infrastructure/pydantic_ai_engine.py
```

`_ANSWER_RULES = (` の下に、1 行ずつ `"...\n"` の形で指示が並んでいます。たとえば 1 行目の下に次の 1 行を足すと、回答の最後に確認の問題がつくようになります。

```python
_ANSWER_RULES = (
    "You are an educational assistant. Answer students' questions carefully.\n"
    "Always end your answer with one short quiz question to check the student's understanding.\n"
    ...
```

保存すると demo-api が自動で再起動し（ターミナルに `Reloading...` と出ます）、次の質問から新しいプロンプトで答えます。learning-app の再読み込みや `pnpm dev` のやり直しは要りません。

### 6. 回答までの流れ（トレース）を読む

Codespaces では `QURI_TRACE=1` にしてあり、質問を送るたびに、`pnpm dev` のターミナルに `--- trace ---` から `--- end trace ---` までのまとまりが出ます。AI が呼んだ検索のツールと返ったチャンク、AI が根拠として申告したチャンクと、アプリが引用から外したチャンクとその理由が読めます。

同じ中身は `apps/demo-api/data/traces.jsonl` に 1 回の質問につき 1 行で残ります。システムプロンプトを書き換えると `[versions]` の `prompt=` の値が変わるので、書き換えの前後の回答を見比べられます。読み方と `jq` での集計の例は [`apps/demo-api/README.md`](apps/demo-api/README.md) の「トレースを読む」を参照してください。

### うまくいかないとき

| 症状 | 対処 |
|------|------|
| `pnpm dev` が「MSW モックモードで起動します」と表示する | 表示された不足を解消して `pnpm dev` をやり直す。シークレットを Codespace を作った後に登録したときは、Codespace を停止して再開する。急ぐときは `apps/demo-api/.env` に `OPENAI_API_KEY=...` と `ANSWER_AGENT_MODEL_NAME=...` を書いてもよい（`.gitignore` 済み） |
| `Port 5173 is already in use` で止まる | 前の `pnpm dev` が残っている。そのターミナルが残っていれば Ctrl+C で止める。見つからなければ、下の「残った `pnpm dev` を止める」の手順で止めてからやり直す |
| 質問を送るとエラーになる | ターミナルの demo-api のログを見る。API キーの誤りやモデル名の誤りが多い。モデルによっては動かないことがあるので、まず `ANSWER_AGENT_MODEL_NAME` を既定の `gpt-5.6-luna` にして試す |
| 教材を開くと 404 になる | `apps/demo-api/data/materials/` のファイル名が索引と一致しているか確かめる（[`apps/demo-api/README.md`](apps/demo-api/README.md) を参照） |
| 「教材索引のスキーマバージョンが一致しません」で起動しない | このリポジトリの版に合う `index.sqlite` を配布元から取り直す |

#### 残った `pnpm dev` を止める

learning-app（5173）と demo-api（8001）で待っているプロセスを探し、その pid を止めます（`pkill -f "vite --port 5173"` では、プロセスのコマンド名が一致せず止まりません）。

```bash
ss -ltnp | grep -E ':(5173|8001) '
# LISTEN ... 127.0.0.1:5173 ... users:(("node",pid=1234,fd=23))
kill 1234   # 表示された pid に置き換える
```

## 動作確認用のサンプル教材（モックモード）

MSW モックモードで教材ビューア（PDF / Jupyter Notebook）を手元で確認するには、**任意の** PDF / ipynb を以下の名前で配置してください。モックハンドラがこれらを教材の中身として参照します。

| 配置先 | 用途 |
|--------|------|
| `apps/learning-app/public/sample_portrait.pdf` | 縦向きの PDF 教材 |
| `apps/learning-app/public/sample_landscape.pdf` | 横向きの PDF 教材（講義スライド等） |
| `apps/learning-app/public/sample_notebook.ipynb` | 演習ノートブック |

権利保護のためサンプル教材はリポジトリに同梱していません。これらのパスは `.gitignore` で除外済みなので、配置したファイルがコミットされることはありません。未配置の場合は教材ビューアがファイルを読み込めず 404 になりますが、それ以外の機能は問題なく動作します。

## テスト / Lint

```bash
pnpm test           # 各ワークスペースの単体テスト
pnpm lint           # TypeScript の各パッケージの ESLint
pnpm format         # Prettier
```

Python のパッケージ（`packages/` と `apps/` の下で `pyproject.toml` を持つもの）は、ルートの `pyproject.toml` で 1 つの [uv workspace](https://docs.astral.sh/uv/concepts/projects/workspaces/) にまとめ、外部の依存の版を ルートの `uv.lock` 1 つで固定しています。テストと lint は、パッケージのディレクトリで流します。

```bash
cd packages/chat-core
uv sync --all-extras   # このパッケージとそれが使う依存だけを、ルートの .venv に入れる
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

- `.venv` はルートの 1 つを共有します。別のパッケージのディレクトリで `uv sync` すると、そのパッケージの依存に入れ替わります。すべてのパッケージの依存を入れるには、ルートで `uv sync --all-packages --all-extras` を流します
- 依存を足したり上げたりしたら、`uv lock` でルートの `uv.lock` を更新します。パッケージ間の依存は `tool.uv.sources` の `workspace = true` で指します

ESLint と ruff にない自作のルール（Python の複数行コメントの禁止など）は、PR で追加した行だけを検査します。使い方は [`packages/ast-grep-rules/README.md`](packages/ast-grep-rules/README.md) を参照してください。

## 貢献・脆弱性の報告

- 現在、メンテナー以外からの Pull Request は受け付けていません。提案やバグ報告は Issue で受け付けています。詳しくは [CONTRIBUTING.md](CONTRIBUTING.md) を参照してください。
- 脆弱性は公開の Issue には書かず、[SECURITY.md](SECURITY.md) の手順で非公開で報告してください。

## 開発上の注意

- このリポジトリは一般公開されています。**秘密情報（API キー・トークン・本番のホスト名やバケット名など）は一切コミットしないでください。**
- API 契約は受講者向けの必要最小限のみを公開します。非公開エンドポイントの形状を持ち込まないでください。
- 教材のドキュメント（多言語教材）の契約の意味は [多言語教材の公開契約](docs/multilingual-materials-contract.md) を参照してください。
- Claude Code / Codex の共通設定を変更する場合は、[AI agent 設定の SSOT](docs/agent-configuration.md)を参照してください。

## ライセンス

[Apache License 2.0](LICENSE) で公開しています。著作権表示は [NOTICE](NOTICE) を参照してください。
