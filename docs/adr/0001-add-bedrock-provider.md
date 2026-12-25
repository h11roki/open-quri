# 0001. チャットと埋め込みの提供元に Amazon Bedrock を加える

- 日付: 2026-12-22
- 状態: 承認(回答の繰り返しを除く決定は [0003](0003-end-run-with-answer-basis.md) が置き換えた。チャットと埋め込みで別の提供元を選ぶ設定は [0013](0013-choose-embedding-provider-separately.md) が足した)

## 背景

demo-api のチャットと埋め込みは、OpenAI か Gemini の API キーで動く。AWS のアカウントだけを持つ人は動かせない。
Amazon Nova(チャット)と Amazon Titan Text Embeddings V2(埋め込み)でも動くようにしたい。

## 決定

- `LLM_PROVIDER=bedrock` を加える。既定は `openai` のままにする
- チャットは pydantic-ai の `BedrockConverseModel`、埋め込みは `BedrockEmbeddingModel` を使う
- 認証は boto3 の標準の仕組みに任せ、設定は `AWS_PROFILE` と `AWS_REGION` だけにする。起動時に認証情報を取り出し、取れなければログインの方法を案内して止める
- 埋め込みは Titan Text Embeddings V2 の 1024 次元にする
- demo-api が pydantic-ai の capability(`NovaAnswerFilter`)を渡し、Nova の回答から次の 2 つを除く
  - `<thinking>…</thinking>`。本文のどこにあっても除く。閉じられていなければ、回答かもしれないので消さない
  - 前の応答の文の繰り返し。空白の違いは無視し、先頭から一致する間だけ止める。最後まで一致したら捨て、続きが足されていれば足された分だけを出し、途中で違えば全部を出す
- `<thinking>` を除くと文が残らない応答は、空のまま返して pydantic-ai にもう一度生成させる。前置きだけで回答が終わるのを防ぐ
- Nova の温度は 0 にする

## 理由

- ストリーミング、ツール呼び出し、API エラーの変換、埋め込みの並列実行が pydantic-ai にあり、`LlmProvider` の形に収まる
- Titan Text Embeddings V2 は候補の中で最も安く(100 万トークンあたり $0.02、2026-12-22 確認)、日本語が対応言語に載っている
- `<thinking>` は抑えようとせず出力から捨てるよう、AWS の文書が勧めている。capability なら、画面、履歴、トレースのすべてから消え、共有の chat-core を変えずに済む
- 実機で確かめると、`<thinking>` は本文の先頭だけでなく途中と末尾にも出た
- Nova は、`record_answer_basis` を呼ぶ前に書いた回答を、ツールの結果を受け取ったあとにもう一度書くことが多い(Nova Lite で 10 回中 10 回)
- 繰り返しの判定は、二重に出ることより本物の回答が消えることを重く見て、出す側に倒す。前置きだけを書いてから回答するときや、2 回目に新しい内容があるときも、回答は残る
- `<thinking>` をモデルに渡す履歴からも除くか残すかで、出典が付く回数に差はなかった(Nova Lite、20 回ずつで 12 回と 11 回)。単純な、除く形にする
- 温度 0 は、Nova のツール呼び出しで AWS が勧める値である

## 却下した案

| 案 | 理由 |
|---|---|
| boto3 を直接呼ぶ | ストリームとツールの変換を自前で持つことになる |
| Bedrock の OpenAI 互換の入口 | Nova と埋め込みの両方が動くか確かめていない |
| Bedrock の API キー | 保管する鍵が増える |
| Nova Multimodal Embeddings、Cohere Embed v4 | 価格が 6 倍以上。日本語で弱いと分かったら比べ直す |
| `<thinking>` を本文の先頭でだけ除く | 途中と末尾の `<thinking>` が画面に残る |
| `record_answer_basis` と同じ応答に文があれば、次の応答を捨てる | 前置きだけを書いたときに、本物の回答が消える |
| 回答を 1 回だけ書くよう指示文を足す | Nova Lite で 10 回中 7 回、二重の回答が残った |
| `<thinking>` を chat-core のエンジンで除く | ほかの提供元とデスクトップ版にも影響する |

## 影響

- boto3 と、付いてくる 5 つのパッケージ(botocore、s3transfer、jmespath、python-dateutil、six)が依存に加わる
- SSO の期限が切れるたびにログインし直す必要がある。使用中に切れると、画面には一般的なエラーだけが出て、原因はサーバーのログに残る
- エンジンを `create_app` を通さずに組み立てるときは、`LlmProvider.create_chat_capabilities()` の戻り値も渡さないと `<thinking>` が回答に混ざる
- 利用者が `<thinking>` というタグそのものを質問すると、説明のうちタグに挟まれた部分が消えることがある
- 言い換えた 2 回目の回答は残る
- 捨てる 2 回目の回答も、生成の時間と費用はかかる。申告のあとの要求を省くのは、次の改善の候補にする
- Nova は `record_answer_basis` を呼ばずに、申告の内容を本文に書くことがある。このとき出典は付かない。今回は直さず、`apps/demo-api/README.md` に制限として書く
