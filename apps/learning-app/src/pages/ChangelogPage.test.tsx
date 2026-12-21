import { describe, it, expect, beforeEach, vi } from 'vitest'
import { render, screen } from '@testing-library/react'
import ChangelogPage from './ChangelogPage'
import { CHANGELOG_VERSION, changelogEntries, useChangelogSeenStore } from '@/features/changelog'
import { useLocaleStore } from '@/stores/localeStore'

// 実辞書は ja / en のみのため、辞書のある第三の UI 言語として部分的な fr 辞書を足す
vi.mock('@/i18n/dictionaries', async (importOriginal) => {
  const actual = await importOriginal<typeof import('@/i18n/dictionaries')>()
  const { dictionaries, UI_LOCALES, hasUiDictionary, toUiLocale, resolveMessage } =
    actual.buildDictionaries({
      './locales/ja.json': actual.dictionaries.get('ja'),
      './locales/en.json': actual.dictionaries.get('en'),
      './locales/fr.json': { changelog_title: 'Quri maintenant' },
    })
  return { ...actual, dictionaries, UI_LOCALES, hasUiDictionary, toUiLocale, resolveMessage }
})

describe('ChangelogPage', () => {
  beforeEach(() => {
    useLocaleStore.getState().setLocale('ja')
  })

  it('日本語でロードマップと更新履歴を表示する', () => {
    render(<ChangelogPage />)

    expect(screen.getByRole('heading', { name: 'Quriのいま' })).toBeInTheDocument()
    expect(screen.queryByText('Quri のいま')).not.toBeInTheDocument()
    expect(screen.getAllByText('英語対応').length).toBeGreaterThanOrEqual(1)
    expect(screen.getByText('質問レコメンド')).toBeInTheDocument()
    expect(screen.getByText('学習メモ')).toBeInTheDocument()
    expect(screen.queryByText('講師にも質問')).not.toBeInTheDocument()
    expect(screen.getByText('理解度測定')).toBeInTheDocument()
    expect(screen.getAllByText('進行中')).toHaveLength(3)
    expect(screen.queryByText('教材や問題を選んだ言語で読めるようにする')).not.toBeInTheDocument()
    expect(screen.queryByRole('heading', { name: 'リリース済み' })).not.toBeInTheDocument()
    expect(
      screen.getByText('教材の一覧に最終更新日時が表示されるようになりました')
    ).toBeInTheDocument()
    expect(screen.getByText('AIチャットが回答の中に図を描くようになりました')).toBeInTheDocument()
    expect(
      screen.getByText('AIチャットの入力欄を1行でコンパクトに表示するようにしました')
    ).toBeInTheDocument()
    expect(
      screen.getByText('教材を見ながらのAIチャットでも、回答への操作を使えるようになりました')
    ).toBeInTheDocument()
    expect(
      screen.getByText('演習ノートブックを最後に見ていた位置から読み返せるようになりました')
    ).toBeInTheDocument()
    expect(
      screen.getByText('教材を開かなくても講義ページから直接ダウンロードできるようになりました')
    ).toBeInTheDocument()
    expect(screen.getByText('教材を選ぶとすぐに閲覧画面が開くようになりました')).toBeInTheDocument()
    expect(
      screen.getByText('画像の多いPDF教材をスマートフォンで開いても落ちにくくなりました')
    ).toBeInTheDocument()
    expect(
      screen.getByText('PDF教材を最後に見ていたページから読み返せるようになりました')
    ).toBeInTheDocument()
    expect(
      screen.getByText('AIチャットが教材にない内容も補足できるようになりました')
    ).toBeInTheDocument()
    expect(
      screen.getByText('PDF教材内のリンクをクリックして開けるようになりました')
    ).toBeInTheDocument()
    expect(
      screen.getByText('演習ノートブックをGoogle Colabで開いて実行できるようになりました')
    ).toBeInTheDocument()
    expect(screen.getByText('教材閲覧ページを改善しました')).toBeInTheDocument()
    expect(
      screen.getByText('スマートフォンのブラウザでも教材とチャットを使いやすくしました')
    ).toBeInTheDocument()
    expect(
      screen.getByText('回答を読んでいる途中で画面が勝手に動かないようにしました')
    ).toBeInTheDocument()
    expect(
      screen.getByText('Notionのカラムレイアウト教材をAIチャットが正しく参照できるようにしました')
    ).toBeInTheDocument()
    expect(
      screen.queryByText('チャットが参照できる教材の範囲をより正確にしました')
    ).not.toBeInTheDocument()
    expect(screen.getByText('AIチャットから講師にも質問できるようになりました')).toBeInTheDocument()
    expect(screen.getByText('Quri ベータ版をリリースしました')).toBeInTheDocument()
    expect(screen.queryByText('教材の一部が欠けにくくなりました')).not.toBeInTheDocument()
    expect(screen.queryByText(/PR #/)).not.toBeInTheDocument()
    expect(
      screen.queryByText(/keyword_search|RAG|API|learning-app|i18n|GA4|Vite|favicon/)
    ).not.toBeInTheDocument()
  })

  it('英語でロードマップと更新履歴を表示する', () => {
    useLocaleStore.getState().setLocale('en')

    render(<ChangelogPage />)

    expect(screen.getByRole('heading', { name: 'Quri Now' })).toBeInTheDocument()
    expect(screen.queryByText('Quri now')).not.toBeInTheDocument()
    expect(screen.getAllByText('English support').length).toBeGreaterThanOrEqual(1)
    expect(screen.getByText('Question recommendations')).toBeInTheDocument()
    expect(screen.getByText('Learning notes')).toBeInTheDocument()
    expect(screen.queryByText('Ask instructors')).not.toBeInTheDocument()
    expect(screen.getByText('Understanding measurement')).toBeInTheDocument()
    expect(screen.getAllByText('In progress')).toHaveLength(3)
    expect(screen.queryByRole('heading', { name: 'Released' })).not.toBeInTheDocument()
    expect(
      screen.getByText('Material lists now show when each material was last updated')
    ).toBeInTheDocument()
    expect(screen.getByText('AI chat now draws figures in its answers')).toBeInTheDocument()
    expect(screen.getByText('The AI chat input now stays compact on one line')).toBeInTheDocument()
    expect(
      screen.getByText('AI chat actions are now available while viewing materials')
    ).toBeInTheDocument()
    expect(screen.getByText('Exercise notebooks now reopen where you left off')).toBeInTheDocument()
    expect(
      screen.getByText('You can now download materials directly from the lecture page')
    ).toBeInTheDocument()
    expect(
      screen.getByText('Selecting a material now opens the viewer right away')
    ).toBeInTheDocument()
    expect(
      screen.getByText('PDF materials with many images no longer crash as easily on smartphones')
    ).toBeInTheDocument()
    expect(
      screen.getByText('PDF materials now reopen at the last page you were reading')
    ).toBeInTheDocument()
    expect(
      screen.getByText('AI chat can now add context for questions beyond course materials')
    ).toBeInTheDocument()
    expect(screen.getByText('Links inside PDF materials are now clickable')).toBeInTheDocument()
    expect(
      screen.getByText('You can now open and run exercise notebooks in Google Colab')
    ).toBeInTheDocument()
    expect(screen.getByText('The material viewing page has been improved')).toBeInTheDocument()
    expect(
      screen.getByText('Materials and chat are now easier to use in mobile browsers')
    ).toBeInTheDocument()
    expect(
      screen.getByText('The screen no longer jumps while you are reading an answer')
    ).toBeInTheDocument()
    expect(
      screen.getByText('AI chat can now read Notion column-layout course materials correctly')
    ).toBeInTheDocument()
    expect(
      screen.queryByText(
        'Chat now uses course materials more accurately within the right access range'
      )
    ).not.toBeInTheDocument()
    expect(screen.getByText('You can now ask your instructor from AI chat')).toBeInTheDocument()
    expect(screen.getByText('Released the Quri beta')).toBeInTheDocument()
    expect(screen.queryByText('Materials are less likely to miss content')).not.toBeInTheDocument()
    expect(screen.queryByText(/Issue #/)).not.toBeInTheDocument()
    expect(
      screen.queryByText(/keyword_search|RAG|API|learning-app|i18n|GA4|Vite|favicon/)
    ).not.toBeInTheDocument()
  })

  it('辞書のある ja / en 以外の言語 (fr) では、見出しは fr の辞書、更新履歴の本文は英語で表示する', () => {
    useLocaleStore.getState().setLocale('fr')

    render(<ChangelogPage />)

    expect(screen.getByRole('heading', { name: 'Quri maintenant' })).toBeInTheDocument()
    expect(screen.getByText('Question recommendations')).toBeInTheDocument()
    expect(screen.getByText('The AI chat input now stays compact on one line')).toBeInTheDocument()
    expect(screen.getByText('Released the Quri beta')).toBeInTheDocument()
    expect(screen.queryByText('Quri ベータ版をリリースしました')).not.toBeInTheDocument()
  })

  it('更新履歴を日付の新しい順に並べる', () => {
    const dates = changelogEntries.map((entry) => entry.date)

    expect(dates).toEqual([...dates].sort().reverse())
  })

  it('開くと現在の版を既読として保存する', () => {
    useChangelogSeenStore.setState({ seenVersion: null })

    render(<ChangelogPage />)

    expect(useChangelogSeenStore.getState().seenVersion).toBe(CHANGELOG_VERSION)
  })
})
