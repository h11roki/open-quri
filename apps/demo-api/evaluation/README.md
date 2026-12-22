# RAG の評価

同じ評価セットで、検索、出典、時間、トークンと費用を測る道具です。指標の定義と合格の基準は
[ADR 0002](../../../docs/adr/0002-rag-evaluation.md) にあります。

## 測る

demo-api と同じ設定（`.env` か環境変数）と教材索引を使います。`apps/demo-api` で実行します。

```bash
uv run python -m evaluation run --cases data/eval/cases.jsonl
```

評価セットを 1 周測り、結果を `data/eval/runs/<日時>/` に保存して、指標の表を出します。`--output-dir` で
保存先を変えられます。失敗した質問か検索が 1 件でもあれば、終了コードは 1 です。

1 質問につき、回答のモデルを数回と、埋め込みを「ベクトル検索の回数 + 1」回呼びます。

評価セットと結果には教材の内容が入ります。コミットしないでください。既定の保存先の
`apps/demo-api/data/` は `.gitignore` に入っています。

## 評価セットの形

1 行に 1 質問の JSONL です。次は自作の教材に対する例です（読みやすいように改行しています）。

```json
{
  "id": "perceptron",
  "question": "パーセプトロンとは何ですか",
  "lecture": null,
  "expectation": {
    "type": "answerable",
    "evidence": [["9f875ab5-7276-56cb-8954-90626fc51fc4"]],
    "key_points": ["最も単純なニューラルネットワークである"],
    "rephrased": false
  }
}
```

- `lecture`: 講義を絞る質問では `{"course_slug": "...", "lecture_slug": "..."}`
- `evidence`: 根拠のブロック ID（`index.sqlite` の `blocks.id`）。内側の組は「どれか 1 つが出ればよい」、
  外側は「全部の組が要る」
- `key_points`: 正しい回答に必ず入る要点
- `rephrased`: 教材と違う言葉で尋ねる質問なら `true`
- 答えが無い質問の `expectation` は `{"type": "unanswerable"}` だけを書く

索引に無いブロック ID や講義、絞った講義の外にある正解があると、測る前に止まります。

## 単価

費用は [`prices.py`](prices.py) の単価で計算します。表に無いモデルでは費用が `-` になります。足すときは、
公式の価格表の値と、URL と、確かめた日を書いてください。
