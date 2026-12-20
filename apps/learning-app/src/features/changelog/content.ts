import type { ChangelogEntry, RoadmapItem } from './types'

// SonarCloud の重複判定から外している (.sonarcloud.properties) ので、ロジックは書かずデータだけを置く
export const roadmapItems: RoadmapItem[] = [
  {
    label: { ja: '英語対応', en: 'English support' },
    status: 'inProgress',
  },
  {
    label: { ja: '質問レコメンド', en: 'Question recommendations' },
    status: 'inProgress',
  },
  {
    label: { ja: '学習メモ', en: 'Learning notes' },
    status: 'inProgress',
  },
  {
    label: { ja: '理解度測定', en: 'Understanding measurement' },
  },
]

export const changelogEntries: ChangelogEntry[] = [
  {
    date: '2026-12-21',
    type: 'improvement',
    title: {
      ja: '教材の一覧に最終更新日時が表示されるようになりました',
      en: 'Material lists now show when each material was last updated',
    },
    description: {
      ja: 'コースページと講義ページの教材の一覧に、教材の最終更新日時が表示されるようになりました。教材が差し替えられると日時が変わるので、前に読んだあとで内容が新しくなったかを確かめられます。日時は、表示するように設定された教材にだけ表示されます。',
      en: 'The material lists on course and lecture pages now show the date and time each material was last updated. The date changes when a material is replaced, so you can check whether its content is newer than when you last read it. It appears only on materials that have been set to show it.',
    },
    categories: [{ ja: '教材', en: 'Materials' }],
  },
  {
    date: '2026-12-02',
    type: 'feature',
    title: {
      ja: 'AIチャットが回答の中に図を描くようになりました',
      en: 'AI chat now draws figures in its answers',
    },
    description: {
      ja: '文章だけでは伝わりにくい説明では、AIチャットが回答の中に図を描くようになりました。手順の流れ、関数のグラフ、概念の分類、ニューラルネットワークのつながりなどを図で示します。図は出す前に内容を確かめるため、図のある回答は表示に少し時間がかかることがあります。図の右上のボタンから、図を画像で保存できます。',
      en: 'When something is hard to explain in words alone, AI chat now draws a figure in its answer, such as the steps of a process, a function graph, a classification of concepts, or the connections in a neural network. Figures are checked before they are shown, so answers with a figure may take a little longer to appear. You can save a figure as an image with the button at its top right.',
    },
    categories: [{ ja: 'AIチャット', en: 'AI chat' }],
  },
  {
    date: '2026-11-11',
    type: 'improvement',
    title: {
      ja: '講義の教材を1つのZIPファイルにまとめてダウンロードできるようになりました',
      en: 'Lecture materials now download together as a single ZIP file',
    },
    description: {
      ja: '講義ページの「一括ダウンロード」で、教材を1つのZIPファイルにまとめて保存するようになりました。これまでは教材を1つずつ保存していたため、ブラウザに保存を止められることがありました。スマートフォンやタブレットでも、まとめてダウンロードできます。まとめられるのは合計100MBまでです。',
      en: '"Download all" on a lecture page now saves the materials together as a single ZIP file. Previously each material was saved separately, which browsers sometimes blocked. You can now download them all at once on smartphones and tablets too. Up to 100 MB in total can be bundled.',
    },
    categories: [{ ja: '教材', en: 'Materials' }],
  },
  {
    date: '2026-11-02',
    type: 'improvement',
    title: {
      ja: '提供が終わったコースを分けて表示するようにしました',
      en: 'Courses that have ended are now listed separately',
    },
    description: {
      ja: '提供期間が終わったコースは、ホームとサイドバーの「提供終了したコース」にまとめ、受講中のコースと見分けやすくしました。提供が終わったコースの教材は表示されなくなりますが、過去のチャットや理解度チェックの履歴は引き続き確認できます。',
      en: 'Courses whose offering period has ended are now grouped under "Closed courses" on the home page and in the sidebar, so they are easy to tell apart from your current courses. Materials of an ended course are no longer shown, but you can still look back at your past chats and quiz history.',
    },
    categories: [{ ja: 'コース', en: 'Courses' }],
  },
  {
    date: '2026-10-27',
    type: 'feature',
    title: {
      ja: '画面の表示言語にスペイン語・フランス語・ヒンディー語を追加しました',
      en: 'Spanish, French, and Hindi are now available as display languages',
    },
    description: {
      ja: '設定の「言語」で、日本語と英語に加えて、スペイン語・フランス語・ヒンディー語を選べるようになりました。選んだ言語で、ボタンやメニューなどの画面の文言が表示されます。なお、このアップデート情報は日本語以外の言語では英語で表示されます。',
      en: 'In addition to Japanese and English, you can now choose Spanish, French, or Hindi under "Language" in Settings. Buttons, menus, and other on-screen text are shown in the language you choose. These update notes are shown in English for languages other than Japanese.',
    },
    categories: [{ ja: '設定', en: 'Settings' }],
  },
  {
    date: '2026-10-26',
    type: 'feature',
    title: {
      ja: 'チャットの名前を変えられるようになりました',
      en: 'You can now rename your chats',
    },
    description: {
      ja: 'チャット履歴の「⋯」から「名前を変更」を選ぶと、その場でチャットの名前を書き換えられます。チャットが増えても、目的のチャットを見つけやすくなります。サイドバーのほか、コース・講義・教材のページのチャット履歴からも変更できます。',
      en: 'Choose "Rename" from the "⋯" menu in your chat history to change a chat\'s name in place, so you can find the chat you want even as your history grows. You can rename chats from the sidebar as well as from the chat history on course, lecture, and material pages.',
    },
    categories: [{ ja: 'AIチャット', en: 'AI chat' }],
  },
  {
    date: '2026-10-19',
    type: 'improvement',
    title: {
      ja: '教材一覧でPDFの表紙を確認できるようになりました',
      en: 'Material lists now show PDF covers',
    },
    description: {
      ja: 'コースと講義のページの教材一覧で、PDF教材の表紙を画像で表示するようにしました。表紙の画像がない教材は、PDF・ノートブック・テキスト・リンクなどの種類を表すアイコンで表示します。教材を開く前に、どの教材か見分けやすくなります。画面の広い端末では3列に並べ、一度に多くの教材を見渡せます。',
      en: 'The material lists on course and lecture pages now show the cover of each PDF material. Materials without a cover image show an icon for their type, such as PDF, notebook, text, or link, so you can tell materials apart before opening them. On wider screens, materials are arranged in three columns so you can see more at once.',
    },
    categories: [{ ja: '教材', en: 'Materials' }],
  },
  {
    date: '2026-10-16',
    type: 'feature',
    title: {
      ja: '表示言語に合った言語版の教材を表示するようになりました',
      en: 'Materials now open in the version for your display language',
    },
    description: {
      ja: '同じ教材に複数の言語版が用意されている場合、設定した表示言語の版を表示するようになりました。その言語の版がないときは、英語版などほかの版を表示します。AIチャットの回答に付く引用元は、言語設定を変えても回答に使った版のまま開けます。',
      en: 'When a material is available in several languages, the version in your display language is now shown. If there is no version in that language, another version such as English is shown. Sources cited in AI chat answers still open the version used for the answer, even after you change your language setting.',
    },
    categories: [{ ja: '教材', en: 'Materials' }],
  },
  {
    date: '2026-09-13',
    type: 'feature',
    title: {
      ja: 'チャットで送った質問をあとから書き直せるようになりました',
      en: 'You can now rewrite a question you already sent in chat',
    },
    description: {
      ja: '一度送った質問を、同じチャットの中でそのまま書き直して聞き直せるようになりました。聞き方を変えれば、答えもその場で出し直されます。書き直す前の質問と答えも残るので、矢印で行き来して見比べられます。',
      en: 'A question you already sent can now be rewritten in place, without starting the chat over. Change how you asked and the answer is produced again. The earlier question and its answer are kept, so you can move between them with the arrows and compare.',
    },
    categories: [{ ja: 'AIチャット', en: 'AI chat' }],
    showcase: {
      id: 'chat-message-edit-2026-09-13',
      steps: [
        {
          image: '/showcase/chat-edit-01.webp',
          title: {
            ja: '質問を編集できるようになりました',
            en: 'You can now edit a question',
          },
          description: {
            ja: '送った質問をあとから編集できます。聞き方を変えれば答えも出し直されます。',
            en: 'You can now edit a question after sending it and get a new answer.',
          },
        },
        {
          image: '/showcase/chat-edit-02.webp',
          title: { ja: 'その場で書き直す', en: 'Rewrite it in place' },
          description: {
            ja: '質問の下にある鉛筆マークを押すと、その場で書き直して送り直せます。',
            en: 'Press the pencil under your question to rewrite it and send it again.',
          },
        },
        {
          image: '/showcase/chat-edit-03.webp',
          title: { ja: '前の質問にも戻れる', en: 'Go back to earlier ones' },
          description: {
            ja: '書き直す前の質問と答えも残ります。矢印で行き来して見比べられます。',
            en: 'The earlier question and its answer stay — move between them with the arrows.',
          },
        },
      ],
    },
  },
  {
    date: '2026-09-10',
    type: 'improvement',
    title: {
      ja: 'AIチャットの入力欄を1行でコンパクトに表示するようにしました',
      en: 'The AI chat input now stays compact on one line',
    },
    description: {
      ja: 'これまでは短いメッセージでも入力欄が大きく表示されていました。短いメッセージでは1行でコンパクトに表示し、チャットのやりとりをより広く見られるようにしました。特に、教材閲覧ページのチャットが見やすくなりました。長い文章や改行では、これまでどおり入力欄が上方向へ広がります。送信ボタンは上向き矢印に統一しました。',
      en: 'The input used to take up extra space even for short messages. It now stays compact on one line, leaving more room to view the conversation and making chat easier to read, especially on the material viewing page. For longer text and line breaks, the input continues to expand upward as before. The send button now uses a consistent upward arrow.',
    },
    categories: [{ ja: 'AIチャット', en: 'AI chat' }],
  },
  {
    date: '2026-09-10',
    type: 'improvement',
    title: {
      ja: '教材を見ながらのAIチャットでも、回答への操作を使えるようになりました',
      en: 'AI chat actions are now available while viewing materials',
    },
    description: {
      ja: '教材を読みながら使うチャットにも、回答のコピー、Good・Bad、引用元の確認を追加しました。対応しているコースでは、AIだけで解決しない内容をそのまま講師へ送り、届いた回答も同じ画面で確認できます。',
      en: 'While reading materials, you can now copy AI responses, rate them with Good or Bad, and check their sources. In supported courses, you can also send unresolved questions to your instructor and read the reply on the same screen.',
    },
    categories: [
      { ja: 'AIチャット', en: 'AI chat' },
      { ja: '教材', en: 'Materials' },
      { ja: '講師への質問', en: 'Instructor questions' },
    ],
  },
  {
    date: '2026-09-07',
    type: 'improvement',
    title: {
      ja: '演習ノートブックを最後に見ていた位置から読み返せるようになりました',
      en: 'Exercise notebooks now reopen where you left off',
    },
    description: {
      ja: '演習ノートブック教材を閉じたり、別のタブに移動して戻ってきたりしても、最後に見ていた位置から続けて読めるようになりました。教材ごとに位置を覚えているので、長いノートブックでも毎回読んでいた場所を探し直す必要がありません。',
      en: 'When you reopen an exercise notebook after closing it or switching to another tab and coming back, it now continues from where you were reading. Each material remembers your position, so you no longer have to search through long notebooks to find where you left off.',
    },
    categories: [{ ja: '教材', en: 'Materials' }],
  },
  {
    date: '2026-08-17',
    type: 'feature',
    title: {
      ja: '教材を開かなくても講義ページから直接ダウンロードできるようになりました',
      en: 'You can now download materials directly from the lecture page',
    },
    description: {
      ja: 'これまでは教材を1つずつ開かないとファイルをダウンロードできませんでした。講義ページの教材一覧からそのままダウンロードできるようになりました。パソコンからは、その講義の教材をまとめてダウンロードすることもできます。スマートフォンやタブレットでは、1件ずつのダウンロードになります。',
      en: 'You used to have to open each material one by one to download its file. You can now download straight from the material list on a lecture page. On a computer you can also download all materials in that lecture at once; on phones and tablets, materials download one at a time.',
    },
    categories: [{ ja: '教材', en: 'Materials' }],
  },
  {
    date: '2026-08-15',
    type: 'improvement',
    title: {
      ja: '教材を選ぶとすぐに閲覧画面が開くようになりました',
      en: 'Selecting a material now opens the viewer right away',
    },
    description: {
      ja: 'これまでは教材を選ぶと小さなプレビューがいったん開き、「全画面で見る」を押してから閲覧画面に移る必要がありました。教材を選んだ時点で閲覧画面が開くようにして、チャットと並べて読み始めるまでの一手間をなくしました。',
      en: 'Selecting a material used to open a small preview first, and you had to choose "View full screen" to reach the viewer. The viewer now opens as soon as you select a material, so you can start reading alongside chat in a single step.',
    },
    categories: [{ ja: '教材', en: 'Materials' }],
  },
  {
    date: '2026-08-15',
    type: 'fix',
    title: {
      ja: '画像の多いPDF教材をスマートフォンで開いても落ちにくくなりました',
      en: 'PDF materials with many images no longer crash as easily on smartphones',
    },
    description: {
      ja: 'これまではPDF教材を開くと全ページを一度に表示する準備をしていたため、画像を多く含む教材ではスマートフォンで動作が重くなり、画面が読み込み直されてログイン画面に戻ってしまうことがありました。画面に映っているページだけを表示するようにして、端末にかかる負担を減らしました。',
      en: 'Opening a PDF material used to prepare every page for display at once, so materials with many images could slow your phone down and even reload the app, sending you back to the sign-in screen. Only the pages on your screen are prepared now, which reduces the load on your device.',
    },
    categories: [{ ja: '教材', en: 'Materials' }],
  },
  {
    date: '2026-07-28',
    type: 'improvement',
    title: {
      ja: 'PDF教材を最後に見ていたページから読み返せるようになりました',
      en: 'PDF materials now reopen at the last page you were reading',
    },
    description: {
      ja: 'PDF教材を閉じたり、別のタブに移動して戻ってきたりしても、最後に見ていたページから続けて読めるようになりました。教材ごとに最後のページを覚えているので、長い教材でも毎回読んでいた場所を探し直す必要がありません。',
      en: 'When you reopen a PDF material — after closing it or switching to another tab and coming back — it now continues from the last page you were reading. Each material remembers your last page, so you no longer have to scroll through long materials to find where you left off.',
    },
    categories: [{ ja: '教材', en: 'Materials' }],
  },
  {
    date: '2026-07-14',
    type: 'improvement',
    title: {
      ja: 'AIチャットが教材にない内容も補足できるようになりました',
      en: 'AI chat can now add context for questions beyond course materials',
    },
    description: {
      ja: '教材に十分な根拠がない質問でも、その旨を示したうえで一般的な知識による補足を返せるようになりました。教材を根拠にした部分と補足を区別し、回答に使った教材だけを引用元として表示します。',
      en: 'When course materials do not contain enough information, AI chat can now say so and add context based on general knowledge. It separates material-based answers from supplemental context and shows only the materials actually used as sources.',
    },
    categories: [{ ja: 'AIチャット', en: 'AI chat' }],
  },
  {
    date: '2026-07-08',
    type: 'fix',
    title: {
      ja: 'PDF教材内のリンクをクリックして開けるようになりました',
      en: 'Links inside PDF materials are now clickable',
    },
    description: {
      ja: 'PDF教材の本文中に書かれたリンクを、教材を開いて読んでいるときにそのままクリックして開けるようになりました。',
      en: 'Links written inside PDF materials can now be clicked and opened directly while you are reading. Previously they could not be clicked.',
    },
    categories: [{ ja: '教材', en: 'Materials' }],
  },
  {
    date: '2026-06-19',
    type: 'feature',
    title: {
      ja: 'AIチャットから講師にも質問できるようになりました',
      en: 'You can now ask your instructor from AI chat',
    },
    description: {
      ja: 'AIの回答で解決しないときは、チャットの「講師にも質問する」から同じ内容を講師にも送れるようになりました。講師からの回答は未読の印をつけて届き、質問と回答をまとめて見返せます。質問はコースや講義を選んで送るしくみで、講師が受け付けている回にだけ送れます。ただし、コースによっては対応していない場合がありますのでご了承ください。',
      en: 'When an AI answer does not resolve your question, you can now send the same question to your instructor from "Ask your instructor too" in chat. Replies arrive with an unread marker, and you can look back at your question and the reply together. Questions are sent for a specific course or lecture, and only where the instructor is accepting them.',
    },
    categories: [{ ja: '講師への質問', en: 'Instructor questions' }],
  },
  {
    date: '2026-06-18',
    type: 'feature',
    title: {
      ja: '演習ノートブックをGoogle Colabで開いて実行できるようになりました',
      en: 'You can now open and run exercise notebooks in Google Colab',
    },
    description: {
      ja: 'これまで閲覧のみだった演習用ノートブック（.ipynb）の教材を、Google Colab で開いてコードを実行できるようになりました。教材の表示画面から Colab に移動できます。一度 Colab で開いた教材には、コピーしたファイルを見つけやすいよう、マイドライブへのリンクもあわせて表示されます。',
      en: 'Exercise notebook (.ipynb) materials, which used to be view-only, can now be opened in Google Colab so you can run the code. You can jump to Colab right from the material view. Once you have opened a material in Colab, a link to your Google Drive is also shown so you can easily find your copied file.',
    },
    categories: [{ ja: '教材', en: 'Materials' }],
  },
  {
    date: '2026-06-11',
    type: 'feature',
    title: {
      ja: 'チャットのプログラムコードが見やすくなり、コピーもしやすくなりました',
      en: 'Code blocks in chat are now easier to read and copy',
    },
    description: {
      ja: 'AIチャットの回答に含まれるプログラムコードが、言語ごとに色付けされて見やすくなりました。各コードブロックには言語名のラベルとコピーボタンが付き、ワンクリックでコード全体をコピーできます。ライトモード・ダークモードの両方で読みやすい表示になります。',
      en: 'Program code in AI chat answers is now color-highlighted by language, making it easier to read. Each code block shows a language label and a copy button — one click copies the entire block. Both light and dark modes provide a comfortable reading experience.',
    },
    categories: [{ ja: 'AIチャット', en: 'AI chat' }],
  },
  {
    date: '2026-06-11',
    type: 'improvement',
    title: {
      ja: '教材閲覧ページを改善しました',
      en: 'The material viewing page has been improved',
    },
    description: {
      ja: 'PDF教材をページ送りではなく、上下スクロールで続けて読めるようにしました。表示の拡大・縮小もできます。また、チャットパネルの境界をドラッグして幅を調整できるようになりました。',
      en: 'You can now read PDF materials continuously by scrolling up and down instead of turning pages, and zoom in or out as needed. When materials and chat are shown side by side, you can also drag the divider to adjust their widths.',
    },
    categories: [
      { ja: '教材', en: 'Materials' },
      { ja: 'AIチャット', en: 'AI chat' },
    ],
  },
  {
    date: '2026-06-01',
    type: 'improvement',
    title: {
      ja: 'スマートフォンのブラウザでも教材とチャットを使いやすくしました',
      en: 'Materials and chat are now easier to use in mobile browsers',
    },
    description: {
      ja: 'スマートフォンで教材の表示が崩れたり操作しにくかった点を改善しました。PDF教材の閲覧時、画面の左半分・右半分をタップしてページを切り替えることができます。',
      en: 'We improved display and usability problems that made materials hard to read and operate on smartphones. In PDF materials, you can now turn pages by tapping the left or right half of the screen.',
    },
    categories: [
      { ja: '教材', en: 'Materials' },
      { ja: 'AIチャット', en: 'AI chat' },
    ],
  },
  {
    date: '2026-05-26',
    type: 'improvement',
    title: {
      ja: '回答を読んでいる途中で画面が勝手に動かないようにしました',
      en: 'The screen no longer jumps while you are reading an answer',
    },
    description: {
      ja: 'AIチャットの回答が続いている間に画面が勝手に下へ動き、読んでいた場所を見失うことがありました。途中を読んでいるときは位置を保ち、必要なときだけ最新の回答へ戻れるようにしました。',
      en: 'While AI chat was still responding, the screen could jump downward and make you lose your place. Now your position is kept while you read, and you can return to the latest answer only when you choose to.',
    },
    categories: [{ ja: 'AIチャット', en: 'AI chat' }],
  },
  {
    date: '2026-05-26',
    type: 'feature',
    title: {
      ja: '回答したあとに解説を読めるようにしました',
      en: 'You can now read explanations after answering questions',
    },
    description: {
      ja: '理解度チェックで答えたあと、正解・不正解だけでなく、なぜそうなるのかも確認できるようになります。解説文が用意されている問題でのみ表示されます。',
      en: 'After an understanding check, you can now see not only whether your answer was correct, but also why. Explanations appear only for questions where explanation text is available.',
    },
    categories: [{ ja: '理解度チェック', en: 'Understanding check' }],
  },
  {
    date: '2026-05-22',
    type: 'fix',
    title: {
      ja: 'チャット回答の数式を読みやすく表示するようにしました',
      en: 'Math in chat answers is now easier to read',
    },
    description: {
      ja: 'AIチャットの回答に含まれる数式が文字列のまま見えたり、形が崩れたりすることを減らし、読みやすくしました。',
      en: 'Formulas in AI chat answers are less likely to appear as raw text or broken notation, making them easier to read.',
    },
    categories: [{ ja: 'AIチャット', en: 'AI chat' }],
  },
  {
    date: '2026-05-21',
    type: 'fix',
    title: {
      ja: 'ログイン直後のユーザー情報の準備に失敗したとき、再試行できるようにしました',
      en: 'You can now retry when user setup fails just after signing in',
    },
    description: {
      ja: 'ログイン直後にQuriを使うためのユーザー情報の準備に失敗しても、通常の画面が表示されてしまうことがありました。設定やチャットで続けて問題が起きないよう、再試行できる画面を表示します。',
      en: 'When the user setup needed to use Quri failed just after signing in, the normal screen could still appear. The app now shows a retry screen so settings and chat do not run into follow-up problems.',
    },
    categories: [{ ja: 'ログイン', en: 'Sign-in' }],
  },
  {
    date: '2026-05-16',
    type: 'feature',
    title: {
      ja: '画面の表示言語を日本語と英語から選べるようにしました',
      en: 'You can now choose Japanese or English for the app interface',
    },
    description: {
      ja: '設定画面で選んだ表示言語が保存され、次に開いたときも同じ言語で使えます。コース名・講義名や理解度チェック問題の英語表示は近日対応予定です。',
      en: 'Your language choice is saved in settings, so the app opens in the same language next time. English display for course names, lecture names, and knowledge-check questions is coming soon.',
    },
    categories: [{ ja: '英語対応', en: 'English support' }],
  },
  {
    date: '2026-05-12',
    type: 'fix',
    title: {
      ja: 'Notionのカラムレイアウト教材をAIチャットが正しく参照できるようにしました',
      en: 'AI chat can now read Notion column-layout course materials correctly',
    },
    description: {
      ja: 'Notionで左右に分かれて書かれた教材の一部を読み取れない不具合を修正し、修了要件や宿題などの説明が回答に活かされやすいようにしました。',
      en: 'We fixed an issue where some Notion material sections arranged side by side were not read correctly, so explanations such as completion requirements and homework can be used in answers more easily.',
    },
    categories: [
      { ja: 'AIチャット', en: 'AI chat' },
      { ja: '教材', en: 'Materials' },
    ],
  },
  {
    date: '2026-05-11',
    type: 'feature',
    title: {
      ja: 'Quri ベータ版をリリースしました',
      en: 'Released the Quri beta',
    },
    description: {
      ja: '授業の教材を確認し、理解度チェックに取り組み、わからないところをチャットで質問できる学習体験を公開しました。',
      en: 'We opened the beta learning experience where learners can review materials, answer understanding checks, and ask questions in chat.',
    },
    categories: [
      { ja: '教材', en: 'Materials' },
      { ja: '理解度チェック', en: 'Understanding check' },
      { ja: 'AIチャット', en: 'AI chat' },
    ],
  },
]
