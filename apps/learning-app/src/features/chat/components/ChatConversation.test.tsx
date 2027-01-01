import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { act, fireEvent, render, screen } from '@testing-library/react'

import { ChatConversation } from './ChatConversation'
import type { ChatMessageItem } from '../types'

const messages: ChatMessageItem[] = [
  { id: 'user-1', role: 'user', content: '質問' },
  { id: 'assistant-1', role: 'assistant', content: '回答' },
]

function renderConversation(shownMessages: ChatMessageItem[] = messages) {
  return render(
    <ChatConversation
      messages={shownMessages}
      inputValue=""
      onInputChange={() => {}}
      onSubmit={() => {}}
    />
  )
}

describe('ChatConversation の回答コピーボタン', () => {
  beforeEach(() => {
    Object.defineProperty(navigator, 'clipboard', {
      value: { writeText: vi.fn().mockResolvedValue(undefined) },
      configurable: true,
    })
  })

  afterEach(() => {
    vi.useRealTimers()
  })

  it('押すと回答をコピーしてコピー済みの表示にし、2秒後に戻す', async () => {
    const { container } = renderConversation()
    vi.useFakeTimers()

    await act(async () => fireEvent.click(screen.getByRole('button', { name: 'コピー' })))
    expect(navigator.clipboard.writeText).toHaveBeenCalledWith('回答')
    expect(container.querySelector('.lucide-check')).not.toBeNull()

    act(() => vi.advanceTimersByTime(2000))
    expect(container.querySelector('.lucide-check')).toBeNull()
  })

  it('コピー済みの表示中に画面から消えたら、表示を戻すためのタイマーを残さない', async () => {
    const { unmount } = renderConversation()
    vi.useFakeTimers()

    await act(async () => fireEvent.click(screen.getByRole('button', { name: 'コピー' })))
    unmount()

    expect(vi.getTimerCount()).toBe(0)
  })
})

describe('ChatConversation の回答の画像', () => {
  it('外の画像は読み込まず代わりの文字を出し、埋め込みの画像だけを出す', () => {
    const embedded = 'data:image/png;base64,iVBORw0KGgo='
    const { container } = renderConversation([
      {
        id: 'assistant-1',
        role: 'assistant',
        content: `![外の図](https://example.com/collect?q=secret)\n\n![中の図](${embedded})`,
      },
    ])

    const sources = [...container.querySelectorAll('img')].map((img) => img.getAttribute('src'))
    expect(sources).toEqual([embedded])
    expect(screen.getByText('外の図')).toBeTruthy()
  })
})
