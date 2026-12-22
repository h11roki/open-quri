# 0001. チャットと埋め込みの提供元に Amazon Bedrock を加える

- 日付: 2026-12-22
- 状態: 承認

## 背景

demo-api のチャットと埋め込みは、OpenAI か Gemini の API キーで動く。AWS のアカウントだけを持つ人は動かせない。
Amazon Nova(チャット)と Amazon Titan Text Embeddings V2(埋め込み)でも動くようにしたい。

## 決定

- `LLM_PROVIDER=bedrock` を加える。既定は `openai` のままにする
- チャットは pydantic-ai の `BedrockConverseModel`、埋め込みは `BedrockEmbeddingModel` を使う
- 認証は boto3 の標準の仕組みに任せ、設定は `AWS_PROFILE` と `AWS_REGION` だけにする。起動時に認証情報を取り出し、取れなければログインの方法を案内して止める
- 埋め込みは Titan Text Embeddings V2 の 1024 次元にする
- Nova が回答の本文に書く `<thinking>…</thinking>` は、demo-api が渡す pydantic-ai の capability で除く。本文の先頭にあるときだけ除く
- Nova の温度は 0 にする

## 理由

- ストリーミング、ツール呼び出し、API エラーの変換、埋め込みの並列実行が pydantic-ai にあり、`LlmProvider` の形に収まる
- Titan Text Embeddings V2 は候補の中で最も安く(100 万トークンあたり $0.02、2026-12-22 確認)、日本語が対応言語に載っている
- `<thinking>` は抑えようとせず出力から捨てるよう、AWS の文書が勧めている。capability なら、画面、履歴、トレースのすべてから消え、共有の chat-core を変えずに済む
- 先頭だけに絞れば、利用者が `<thinking>` というタグそのものを質問したときに、回答の説明を消さない
- 温度 0 は、Nova のツール呼び出しで AWS が勧める値である

## 却下した案

| 案 | 理由 |
|---|---|
| boto3 を直接呼ぶ | ストリームとツールの変換を自前で持つことになる |
| Bedrock の OpenAI 互換の入口 | Nova と埋め込みの両方が動くか確かめていない |
| Bedrock の API キー | 保管する鍵が増える |
| Nova Multimodal Embeddings、Cohere Embed v4 | 価格が 6 倍以上。日本語で弱いと分かったら比べ直す |
| `<thinking>` を chat-core のエンジンで除く | ほかの提供元とデスクトップ版にも影響する |

## 影響

- boto3 と、付いてくる 5 つのパッケージ(botocore、s3transfer、jmespath、python-dateutil、tzdata)が依存に加わる
- SSO の期限が切れるたびにログインし直す必要がある。使用中に切れると、画面には一般的なエラーだけが出て、原因はサーバーのログに残る
- エンジンを `create_app` を通さずに組み立てるときは、`LlmProvider.create_chat_capabilities()` の戻り値も渡さないと `<thinking>` が回答に混ざる
