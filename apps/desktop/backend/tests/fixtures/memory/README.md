# 学習メモリ生成の合成会話

`synthetic-conversations.json`は再検証用に新規作成した、完全に架空の4スレッド・8発話です。実在の受講生の履歴の匿名化・抜粋・言い換えから作ったデータではありません。UUID、日時、発言、ユーザー識別子も架空です。

- 分数・割合の質問を同じタスクグループへまとめる例を含みます。
- 「今回は式を先に」という指定を恒常的な好みにしないことを確認できます。
- Gitブランチが未共有から共有済みに変わる、条件の更新を含みます。
- 質問したことや説明を受けたことだけでは、理解済みと扱いません。

## 再検証

ChatGPTへのサインイン後、open-quriのルートから実行します。生成先はホーム配下の、存在しないディレクトリを指定してください。

```bash
uv run --package quri-desktop-backend quri-desktop-backend generate-memory --from-export apps/desktop/backend/tests/fixtures/memory/synthetic-conversations.json --output "$HOME/.quri-synthetic-check"
```

実在の受講生の会話・識別情報・それらに由来するメモリやprovenanceはGitに追加しません。実データでの確認が必要な場合はリポジトリ外のprivateな環境で行います。
