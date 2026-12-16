import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { renderHook, act, waitFor } from '@testing-library/react'
import { type ReactNode } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { TestApiProvider } from '@/test/api-test-utils'
import type { ChatStreamEvent } from '@quri/contracts/sse'
import { useChatStream } from './useChatStream'
import { useChatStore } from '../stores/chatStore'
import { PlatformProvider } from '@/lib/platform'

function TestWrapper({ children }: { children: ReactNode }) {
  const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return (
    <QueryClientProvider client={queryClient}>
      <TestApiProvider>{children}</TestApiProvider>
    </QueryClientProvider>
  )
}

/** SSEイベントをフォーマットする */
function sseEvent(event: ChatStreamEvent): string {
  return `data: ${JSON.stringify(event)}\n\n`
}

function dataSequenceEvent(
  sequenceId = 'seq-new',
  parentSequenceId: string | null = null
): ChatStreamEvent {
  return {
    type: 'data-sequence',
    data: {
      sequenceId,
      parentSequenceId,
      siblingIndex: 0,
      siblingCount: 1,
      siblingIds: [sequenceId],
    },
  }
}

function createOpenSSEResponse(events: string[], status = 200) {
  const encoder = new TextEncoder()
  let controller: ReadableStreamDefaultController<Uint8Array> | undefined
  const stream = new ReadableStream<Uint8Array>({
    start(c) {
      controller = c
      for (const event of events) {
        c.enqueue(encoder.encode(event))
      }
    },
  })
  return {
    response: new Response(stream, {
      status,
      headers: { 'Content-Type': 'text/event-stream' },
    }),
    close: () => controller?.close(),
  }
}

/** ReadableStreamでSSEレスポンスを生成する */
function createSSEResponse(events: string[], status = 200): Response {
  const { response, close } = createOpenSSEResponse(events, status)
  close()
  return response
}

/** fetchモックからリクエストボディを取得する */
async function getRequestBody(fetchSpy: ReturnType<typeof vi.spyOn>, callIndex = 0) {
  const call = fetchSpy.mock.calls[callIndex]
  const request = call[0] as Request
  return JSON.parse(await request.text()) as Record<string, unknown>
}

/** ストリーミング完了までストアの status を polling する */
async function waitForStreamComplete(threadKey: string) {
  await waitFor(() => {
    const entry = useChatStore.getState().threads.get(threadKey)
    expect(entry?.status).toBe('idle')
  })
}

/** happy path 用。`start` が無いと契約違反として扱われるため、成功系では必ず配信する。 */
function mockSSEFetch(
  requestToken: string,
  threadId: string,
  delta = 'Hello',
  assistantMessageId = 'assistant-msg'
) {
  return vi.spyOn(globalThis, 'fetch').mockImplementation(async () =>
    createSSEResponse([
      sseEvent({ type: 'start', messageId: assistantMessageId }),
      sseEvent({
        type: 'data-thread',
        data: { threadId: threadId, requestToken: requestToken },
      }),
      sseEvent({ type: 'text-start', id: 'tp-1' }),
      sseEvent({ type: 'text-delta', id: 'tp-1', delta }),
      sseEvent({ type: 'text-end', id: 'tp-1' }),
      sseEvent(dataSequenceEvent()),
      sseEvent({ type: 'finish', reason: 'stop' }),
      'data: [DONE]\n\n',
    ])
  )
}

describe('useChatStream', () => {
  beforeEach(() => {
    useChatStore.setState({
      threads: new Map(),
    })
    vi.clearAllMocks()
  })

  afterEach(() => {
    vi.restoreAllMocks()
  })

  it('初期状態ではidle', () => {
    const { result } = renderHook(() => useChatStream(), { wrapper: TestWrapper })

    expect(result.current.isLoading).toBe(false)
    expect(result.current.error).toBeNull()
  })

  it('sendMessageはrequestTokenを同期的に返す', async () => {
    const requestId = 'req-sync'
    vi.spyOn(await import('../stores/chatStore'), 'generateId').mockReturnValue(requestId)
    mockSSEFetch(requestId, 'srv-1')

    const { result } = renderHook(() => useChatStream(), { wrapper: TestWrapper })

    let token: string | undefined
    act(() => {
      token = result.current.sendMessage('テスト')
    })

    // 同期的にrequestTokenが返る
    expect(token).toBe(requestId)

    // ストリーミングはバックグラウンドで完了
    await waitForStreamComplete('srv-1')
  })

  it('新規スレッドでメッセージ送信するとthreads Mapにユーザーメッセージが追加される', async () => {
    const requestId = 'req-123'
    vi.spyOn(await import('../stores/chatStore'), 'generateId').mockReturnValue(requestId)
    mockSSEFetch(requestId, 'server-thread-1')

    const { result } = renderHook(() => useChatStream(), { wrapper: TestWrapper })

    act(() => {
      result.current.sendMessage('テスト質問')
    })

    // 送信直後にユーザーメッセージがstoreに存在
    const entry = useChatStore.getState().threads.get(requestId)!
    expect(entry.messages[0].role).toBe('user')
    expect(entry.messages[0].content).toBe('テスト質問')

    await waitForStreamComplete('server-thread-1')
    // confirmThread でスレッドがリネームされていること
    expect(useChatStore.getState().threads.has('server-thread-1')).toBe(true)
    // 成功系 helper は start を配信するため、assistant message が追加され error は残らない
    const completed = useChatStore.getState().threads.get('server-thread-1')!
    expect(completed.error).toBeNull()
    expect(completed.messages.some((m) => m.role === 'assistant')).toBe(true)
  })

  it('SSEストリームでassistantメッセージがthreads Mapに蓄積される', async () => {
    let callCount = 0
    vi.spyOn(await import('../stores/chatStore'), 'generateId').mockImplementation(() => {
      callCount++
      return `id-${callCount}`
    })

    vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      createSSEResponse([
        sseEvent({ type: 'start', messageId: 'm-1' }),
        sseEvent({
          type: 'data-thread',
          data: { threadId: 'server-thread-1', requestToken: 'id-1' },
        }),
        sseEvent({ type: 'text-start', id: 'tp-1' }),
        sseEvent({ type: 'text-delta', id: 'tp-1', delta: 'こんにちは' }),
        sseEvent({ type: 'text-delta', id: 'tp-1', delta: '、質問です' }),
        sseEvent({ type: 'text-end', id: 'tp-1' }),
        sseEvent(dataSequenceEvent()),
        sseEvent({ type: 'finish', reason: 'stop' }),
        'data: [DONE]\n\n',
      ])
    )

    const { result } = renderHook(() => useChatStream(), { wrapper: TestWrapper })

    act(() => {
      result.current.sendMessage('テスト')
    })

    await waitForStreamComplete('server-thread-1')

    const entry = useChatStore.getState().threads.get('server-thread-1')!
    expect(entry.messages.length).toBe(2)
    expect(entry.messages[1].role).toBe('assistant')
    expect(entry.messages[1].content).toBe('こんにちは、質問です')
    // SSE 発行 ID と一致しないと feedback API が 404 になる
    expect(entry.messages[1].id).toBe('m-1')
  })

  it('data-threadイベントでスレッドがサーバーIDにリネームされる', async () => {
    const requestId = 'local-token-789'
    vi.spyOn(await import('../stores/chatStore'), 'generateId').mockReturnValue(requestId)
    mockSSEFetch(requestId, 'server-abc', '')

    const { result } = renderHook(() => useChatStream(), { wrapper: TestWrapper })

    act(() => {
      result.current.sendMessage('hello')
    })

    await waitForStreamComplete('server-abc')
    expect(useChatStore.getState().threads.has('server-abc')).toBe(true)
    expect(useChatStore.getState().threads.has(requestId)).toBe(false)
  })

  it('request_tokenがAPIリクエストに含まれる', async () => {
    const requestId = 'req-correlation'
    vi.spyOn(await import('../stores/chatStore'), 'generateId').mockReturnValue(requestId)
    const fetchSpy = mockSSEFetch(requestId, 'srv-1', '')

    const { result } = renderHook(() => useChatStream(), { wrapper: TestWrapper })

    act(() => {
      result.current.sendMessage('test')
    })

    const body = await getRequestBody(fetchSpy)
    expect(body.message).toBe('test')
    expect(body.request_token).toBe(requestId)
    // 通常送信で parent に {type: root} を送ると、末端への追記ではなく分岐になってしまう。
    expect(body).not.toHaveProperty('parent')

    await waitForStreamComplete('srv-1')
  })

  it('scope付きsendMessageでThreadEntryにscopeがセットされる', async () => {
    const requestId = 'req-scope'
    vi.spyOn(await import('../stores/chatStore'), 'generateId').mockReturnValue(requestId)
    mockSSEFetch(requestId, 'srv-scope', '')

    const { result } = renderHook(() => useChatStream(), { wrapper: TestWrapper })

    act(() => {
      result.current.sendMessage('質問', {
        scope: { type: 'course', courseSlug: 'llm-2026s', label: 'LLM講座' },
      })
    })

    // 送信直後にscopeがstoreにセットされている
    const entry = useChatStore.getState().threads.get(requestId)!
    expect(entry.scope).toEqual({
      type: 'course',
      courseSlug: 'llm-2026s',
      label: 'LLM講座',
    })

    await waitForStreamComplete('srv-scope')
  })

  it('scope付きsendMessageでPOSTボディにsnake_case変換されたscopeが含まれる', async () => {
    const requestId = 'req-scope-body'
    vi.spyOn(await import('../stores/chatStore'), 'generateId').mockReturnValue(requestId)
    const fetchSpy = mockSSEFetch(requestId, 'srv-1', '')

    const { result } = renderHook(() => useChatStream(), { wrapper: TestWrapper })

    act(() => {
      result.current.sendMessage('質問', {
        scope: { type: 'lecture', courseSlug: 'llm', lectureSlug: 'lec-01', label: '第1回' },
      })
    })

    const body = await getRequestBody(fetchSpy)
    expect(body.scope).toEqual({
      type: 'lecture',
      course_slug: 'llm',
      lecture_slug: 'lec-01',
      label: '第1回',
    })

    await waitForStreamComplete('srv-1')
  })

  it('references付きsendMessageでThreadEntryにreferencesがセットされる', async () => {
    const requestId = 'req-refs'
    vi.spyOn(await import('../stores/chatStore'), 'generateId').mockReturnValue(requestId)
    mockSSEFetch(requestId, 'srv-refs', '')

    const { result } = renderHook(() => useChatStream(), { wrapper: TestWrapper })

    act(() => {
      result.current.sendMessage('質問', {
        references: [{ type: 'material', materialId: 'mat-1', label: 'スライド' }],
      })
    })

    const entry = useChatStore.getState().threads.get(requestId)!
    expect(entry.references).toHaveLength(1)
    expect(entry.references[0]).toEqual({
      type: 'material',
      materialId: 'mat-1',
      label: 'スライド',
    })

    await waitForStreamComplete('srv-refs')
  })

  it('references付きsendMessageでPOSTボディにsnake_case変換されたreferencesが含まれる', async () => {
    const requestId = 'req-refs-body'
    vi.spyOn(await import('../stores/chatStore'), 'generateId').mockReturnValue(requestId)
    const fetchSpy = mockSSEFetch(requestId, 'srv-1', '')

    const { result } = renderHook(() => useChatStream(), { wrapper: TestWrapper })

    act(() => {
      result.current.sendMessage('質問', {
        references: [
          { type: 'material', materialId: 'mat-1', label: 'スライド' },
          { type: 'probing_result', probingResultId: 'probing-1', label: '理解度チェック' },
          { type: 'paper', paperId: '550e8400-e29b-41d4-a716-446655440021', label: '論文' },
        ],
      })
    })

    const body = await getRequestBody(fetchSpy)
    // label は表示用のクライアント状態で、契約（ContextReference）に無いため送らない
    expect(body.references).toEqual([
      { type: 'material', material_id: 'mat-1' },
      { type: 'probing_result', probing_result_id: 'probing-1' },
      { type: 'paper', paper_id: '550e8400-e29b-41d4-a716-446655440021' },
    ])

    await waitForStreamComplete('srv-1')
  })

  it('教材添付参照のドキュメントIDをPOSTボディへ送り、旧サーバーの参照(未指定)は document_id を省く', async () => {
    const requestId = 'req-refs-document'
    vi.spyOn(await import('../stores/chatStore'), 'generateId').mockReturnValue(requestId)
    const fetchSpy = mockSSEFetch(requestId, 'srv-1', '')

    const { result } = renderHook(() => useChatStream(), { wrapper: TestWrapper })

    act(() => {
      result.current.sendMessage('質問', {
        references: [
          { type: 'material', materialId: 'mat-1', documentId: 'doc-en', label: 'Slides' },
          { type: 'material', materialId: 'mat-3', label: 'ノート' },
        ],
      })
    })

    const body = await getRequestBody(fetchSpy)
    expect(body.references).toEqual([
      { type: 'material', material_id: 'mat-1', document_id: 'doc-en' },
      { type: 'material', material_id: 'mat-3' },
    ])

    await waitForStreamComplete('srv-1')
  })

  it('固定先を特定できない参照(null)は、添付状態にも送信ボディにも含めない（言語設定で別の版へ選び直されないため）', async () => {
    const requestId = 'req-refs-unavailable'
    vi.spyOn(await import('../stores/chatStore'), 'generateId').mockReturnValue(requestId)
    const fetchSpy = mockSSEFetch(requestId, 'srv-1', '')

    const { result } = renderHook(() => useChatStream(), { wrapper: TestWrapper })

    act(() => {
      result.current.sendMessage('質問', {
        references: [
          { type: 'material', materialId: 'mat-1', documentId: 'doc-en', label: 'Slides' },
          { type: 'material', materialId: 'mat-2', documentId: null, label: '旧ノート' },
        ],
      })
    })

    const entry = useChatStore.getState().threads.get(requestId)!
    expect(entry.references.map((r) => r.type === 'material' && r.materialId)).toEqual(['mat-1'])
    const body = await getRequestBody(fetchSpy)
    expect(body.references).toEqual([
      { type: 'material', material_id: 'mat-1', document_id: 'doc-en' },
    ])

    await waitForStreamComplete('srv-1')
  })

  it('source-document のドキュメントを引用としてストアへ記録する', async () => {
    const requestId = 'req-source-document'
    vi.spyOn(await import('../stores/chatStore'), 'generateId').mockReturnValue(requestId)
    vi.spyOn(globalThis, 'fetch').mockImplementation(async () =>
      createSSEResponse([
        sseEvent({ type: 'start', messageId: 'assistant-msg' }),
        sseEvent({ type: 'data-thread', data: { threadId: 'srv-1', requestToken: requestId } }),
        sseEvent({ type: 'text-start', id: 'tp-1' }),
        sseEvent({ type: 'text-delta', id: 'tp-1', delta: '回答' }),
        sseEvent({ type: 'text-end', id: 'tp-1' }),
        sseEvent({
          type: 'source-document',
          sourceType: 'material',
          mediaType: 'application/pdf',
          title: 'Slides',
          excerpt: '抜粋',
          materialId: 'mat-1',
          documentType: 'file',
          documentId: 'doc-en',
          documentLocale: 'en',
          pageNumber: 3,
        }),
        sseEvent(dataSequenceEvent()),
        sseEvent({ type: 'finish', reason: 'stop' }),
        'data: [DONE]\n\n',
      ])
    )

    const { result } = renderHook(() => useChatStream(), { wrapper: TestWrapper })
    act(() => {
      result.current.sendMessage('質問')
    })
    await waitForStreamComplete('srv-1')

    const assistant = useChatStore
      .getState()
      .threads.get('srv-1')!
      .messages.find((m) => m.role === 'assistant')!
    expect(assistant.citations).toEqual([
      expect.objectContaining({
        materialId: 'mat-1',
        documentId: 'doc-en',
        documentLocale: 'en',
        pageNumber: 3,
      }),
    ])
  })

  it('明示的threadId指定で既存スレッドにthread_idが送信される', async () => {
    let callCount = 0
    vi.spyOn(await import('../stores/chatStore'), 'generateId').mockImplementation(() => {
      callCount++
      return `id-${callCount}`
    })

    const chatBodies: Array<Promise<Record<string, unknown>>> = []
    let chatPostCount = 0
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const request = input as Request
      if (request.url.includes('/v1/chat')) {
        chatPostCount += 1
        chatBodies.push(request.clone().json() as Promise<Record<string, unknown>>)
        return createSSEResponse([
          sseEvent({ type: 'start', messageId: `assistant-${chatPostCount}` }),
          sseEvent({
            type: 'data-thread',
            data: { threadId: 'server-thread-1', requestToken: `id-${chatPostCount}` },
          }),
          sseEvent({ type: 'text-start', id: `tp-${chatPostCount}` }),
          sseEvent({ type: 'text-end', id: `tp-${chatPostCount}` }),
          sseEvent(dataSequenceEvent(`seq-${chatPostCount}`)),
          sseEvent({ type: 'finish', reason: 'stop' }),
          'data: [DONE]\n\n',
        ])
      }

      return new Response(
        JSON.stringify({
          id: 'server-thread-1',
          title: 'server-thread-1',
          current_leaf_sequence_id: null,
          messages: [],
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      )
    })

    const { result } = renderHook(() => useChatStream(), { wrapper: TestWrapper })

    // 1回目: 新規スレッド
    act(() => {
      result.current.sendMessage('first')
    })
    await waitForStreamComplete('server-thread-1')

    // 2回目: 既存スレッドに明示的threadIdで送信
    act(() => {
      result.current.sendMessage('second', { threadId: 'server-thread-1' })
    })

    await waitFor(() => {
      expect(chatBodies).toHaveLength(2)
    })
    const secondBody = await chatBodies[1]
    expect(secondBody.thread_id).toBe('server-thread-1')
  })

  it('ストリーミング完了後にスレッドのstatusがidleに戻る', async () => {
    const requestId = 'req-status'
    vi.spyOn(await import('../stores/chatStore'), 'generateId').mockReturnValue(requestId)
    mockSSEFetch(requestId, 'srv-1', 'hi')

    const { result } = renderHook(() => useChatStream(), { wrapper: TestWrapper })

    act(() => {
      result.current.sendMessage('test')
    })

    // 送信直後はstreaming
    expect(useChatStore.getState().threads.get(requestId)!.status).toBe('streaming')

    await waitForStreamComplete('srv-1')
    expect(result.current.isLoading).toBe(false)
    // 成功系では error が残らない
    expect(useChatStore.getState().threads.get('srv-1')!.error).toBeNull()
  })

  it('isLoadingはtrackingThreadIdのstatusに基づく', () => {
    const threads = new Map()
    threads.set('thread-a', {
      status: 'streaming' as const,
      messages: [{ id: 'msg-1', role: 'user' as const, content: 'hello', timestamp: 1000 }],
      scope: null,
      references: [],
      error: null,
    })
    threads.set('thread-b', {
      status: 'idle' as const,
      messages: [{ id: 'msg-2', role: 'user' as const, content: 'world', timestamp: 2000 }],
      scope: null,
      references: [],
      error: null,
    })
    useChatStore.setState({ threads })

    const { result: resultA } = renderHook(() => useChatStream('thread-a'), {
      wrapper: TestWrapper,
    })
    expect(resultA.current.isLoading).toBe(true)

    const { result: resultB } = renderHook(() => useChatStream('thread-b'), {
      wrapper: TestWrapper,
    })
    expect(resultB.current.isLoading).toBe(false)
  })

  it('SSE error イベント(generation_failed)でエラーが設定され空メッセージが除去される', async () => {
    const requestId = 'req-err'
    vi.spyOn(await import('../stores/chatStore'), 'generateId').mockReturnValue(requestId)

    vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      createSSEResponse([
        sseEvent({ type: 'start', messageId: 'm-1' }),
        sseEvent({
          type: 'data-thread',
          data: { threadId: 'srv-err', requestToken: requestId },
        }),
        sseEvent({ type: 'start-step' }),
        sseEvent({ type: 'text-start', id: 'tp-1' }),
        sseEvent({ type: 'text-end', id: 'tp-1' }),
        sseEvent({ type: 'finish-step' }),
        sseEvent({
          type: 'error',
          errorCode: 'generation_failed',
          errorText: 'Failed to generate response from the language model.',
        }),
        sseEvent({ type: 'finish', reason: 'error' }),
        'data: [DONE]\n\n',
      ])
    )

    const { result } = renderHook(() => useChatStream(), { wrapper: TestWrapper })

    act(() => {
      result.current.sendMessage('テスト')
    })

    await waitForStreamComplete('srv-err')

    // エラーがストアに設定される
    const entry = useChatStore.getState().threads.get('srv-err')!
    expect(entry.error).toContain('AIの応答を生成できませんでした')

    // 空の assistant メッセージは除去され、user メッセージだけ残る
    expect(entry.messages).toHaveLength(1)
    expect(entry.messages[0].role).toBe('user')
  })

  it('start イベント無しで text-start が来た場合は assistant メッセージを追加せずエラーを表示する', async () => {
    const requestId = 'req-no-start'
    vi.spyOn(await import('../stores/chatStore'), 'generateId').mockReturnValue(requestId)
    const consoleErrorSpy = vi.spyOn(console, 'error').mockImplementation(() => {})

    vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      createSSEResponse([
        // start イベントを欠落させる（BE 契約違反シナリオ）
        sseEvent({
          type: 'data-thread',
          data: { threadId: 'srv-nostart', requestToken: requestId },
        }),
        sseEvent({ type: 'start-step' }),
        sseEvent({ type: 'text-start', id: 'tp-1' }),
        sseEvent({ type: 'text-delta', id: 'tp-1', delta: '捨てられる本文' }),
        sseEvent({ type: 'text-end', id: 'tp-1' }),
        sseEvent({ type: 'finish-step' }),
        sseEvent({ type: 'finish', reason: 'stop' }),
        'data: [DONE]\n\n',
      ])
    )

    const { result } = renderHook(() => useChatStream(), { wrapper: TestWrapper })

    act(() => {
      result.current.sendMessage('テスト')
    })

    await waitForStreamComplete('srv-nostart')

    const entry = useChatStore.getState().threads.get('srv-nostart')!
    // assistant message は追加されず、user メッセージだけ残る
    expect(entry.messages).toHaveLength(1)
    expect(entry.messages[0].role).toBe('user')
    // ユーザーが気づけるよう error がストアに設定される
    expect(entry.error).toContain('予期しないエラーが発生しました')
    // 契約違反は console.error でも観測可能
    expect(consoleErrorSpy).toHaveBeenCalledWith(
      expect.stringContaining('text-start received without preceding start event')
    )

    consoleErrorSpy.mockRestore()
  })

  it('SSE error イベント(internal_error)で汎用エラーメッセージが設定される', async () => {
    const requestId = 'req-internal'
    vi.spyOn(await import('../stores/chatStore'), 'generateId').mockReturnValue(requestId)

    vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      createSSEResponse([
        sseEvent({ type: 'start', messageId: 'm-1' }),
        sseEvent({
          type: 'data-thread',
          data: { threadId: 'srv-internal', requestToken: requestId },
        }),
        sseEvent({ type: 'start-step' }),
        sseEvent({ type: 'text-start', id: 'tp-1' }),
        sseEvent({ type: 'text-end', id: 'tp-1' }),
        sseEvent({ type: 'finish-step' }),
        sseEvent({
          type: 'error',
          errorCode: 'internal_error',
          errorText: 'An unexpected error occurred.',
        }),
        sseEvent({ type: 'finish', reason: 'error' }),
        'data: [DONE]\n\n',
      ])
    )

    const { result } = renderHook(() => useChatStream(), { wrapper: TestWrapper })

    act(() => {
      result.current.sendMessage('テスト')
    })

    await waitForStreamComplete('srv-internal')

    const entry = useChatStore.getState().threads.get('srv-internal')!
    expect(entry.error).toContain('予期しないエラーが発生しました')
  })

  it('保存後のserializer失敗では再読み込みまで操作を禁止する', async () => {
    const requestId = 'req-save-unconfirmed'
    vi.spyOn(await import('../stores/chatStore'), 'generateId').mockReturnValue(requestId)
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      createSSEResponse([
        sseEvent({ type: 'start', messageId: 'm-1' }),
        sseEvent({
          type: 'data-thread',
          data: { threadId: 'srv-save-unconfirmed', requestToken: requestId },
        }),
        sseEvent({
          type: 'error',
          errorCode: 'save_result_unconfirmed',
          errorText: 'Persistence completed but serialization failed.',
        }),
        sseEvent({ type: 'finish', reason: 'error' }),
        'data: [DONE]\n\n',
      ])
    )

    const { result } = renderHook(() => useChatStream(), { wrapper: TestWrapper })
    act(() => {
      result.current.sendMessage('テスト')
    })
    await waitForStreamComplete('srv-save-unconfirmed')

    const entry = useChatStore.getState().threads.get('srv-save-unconfirmed')!
    expect(entry.error).toContain('保存結果を確認できませんでした')
    expect(entry.versionStateIsStale).toBe(true)
  })

  it('SSE error イベント(usage_limit_exceeded)で新しいチャットの開始を促すメッセージが設定される', async () => {
    const requestId = 'req-usage-limit'
    vi.spyOn(await import('../stores/chatStore'), 'generateId').mockReturnValue(requestId)

    vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      createSSEResponse([
        sseEvent({ type: 'start', messageId: 'm-1' }),
        sseEvent({
          type: 'data-thread',
          data: { threadId: 'srv-usage-limit', requestToken: requestId },
        }),
        sseEvent({ type: 'start-step' }),
        sseEvent({ type: 'text-start', id: 'tp-1' }),
        sseEvent({ type: 'text-end', id: 'tp-1' }),
        sseEvent({ type: 'finish-step' }),
        sseEvent({
          type: 'error',
          errorCode: 'usage_limit_exceeded',
          errorText: 'This conversation has grown too long to continue in a single request.',
        }),
        sseEvent({ type: 'finish', reason: 'error' }),
        'data: [DONE]\n\n',
      ])
    )

    const { result } = renderHook(() => useChatStream(), { wrapper: TestWrapper })

    act(() => {
      result.current.sendMessage('テスト')
    })

    await waitForStreamComplete('srv-usage-limit')

    const entry = useChatStore.getState().threads.get('srv-usage-limit')!
    expect(entry.error).toContain('新しいチャットを開始してください')
  })

  it('途中まで生成されたテキストはエラー時も保持される', async () => {
    const requestId = 'req-partial'
    vi.spyOn(await import('../stores/chatStore'), 'generateId').mockReturnValue(requestId)

    vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      createSSEResponse([
        sseEvent({ type: 'start', messageId: 'm-1' }),
        sseEvent({
          type: 'data-thread',
          data: { threadId: 'srv-partial', requestToken: requestId },
        }),
        sseEvent({ type: 'start-step' }),
        sseEvent({ type: 'text-start', id: 'tp-1' }),
        sseEvent({ type: 'text-delta', id: 'tp-1', delta: '途中まで生成された' }),
        sseEvent({ type: 'text-end', id: 'tp-1' }),
        sseEvent({ type: 'finish-step' }),
        sseEvent({
          type: 'error',
          errorCode: 'generation_failed',
          errorText: 'test',
        }),
        sseEvent({ type: 'finish', reason: 'error' }),
        'data: [DONE]\n\n',
      ])
    )

    const { result } = renderHook(() => useChatStream(), { wrapper: TestWrapper })

    act(() => {
      result.current.sendMessage('テスト')
    })

    await waitForStreamComplete('srv-partial')

    // エラーはストアに設定される
    const entry = useChatStore.getState().threads.get('srv-partial')!
    expect(entry.error).toContain('AIの応答を生成できませんでした')

    // 途中テキストのある assistant メッセージは残る
    expect(entry.messages).toHaveLength(2)
    expect(entry.messages[1].role).toBe('assistant')
    expect(entry.messages[1].content).toBe('途中まで生成された')
  })

  it('SSE error イベント(weekly_usage_limit_exceeded)で理由とリセット時刻を表示し生成済みテキストを保持する(quri#1639)', async () => {
    const requestId = 'req-weekly-limit'
    vi.spyOn(await import('../stores/chatStore'), 'generateId').mockReturnValue(requestId)

    vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      createSSEResponse([
        sseEvent({ type: 'start', messageId: 'm-1' }),
        sseEvent({
          type: 'data-thread',
          data: { threadId: 'srv-weekly-limit', requestToken: requestId },
        }),
        sseEvent({ type: 'start-step' }),
        sseEvent({ type: 'text-start', id: 'tp-1' }),
        sseEvent({ type: 'text-delta', id: 'tp-1', delta: '途中まで生成した回答' }),
        sseEvent({ type: 'text-end', id: 'tp-1' }),
        sseEvent(dataSequenceEvent('seq-weekly')),
        sseEvent({ type: 'finish-step' }),
        sseEvent({
          type: 'error',
          errorCode: 'weekly_usage_limit_exceeded',
          errorText: 'Weekly usage limit reached before the next model call.',
        }),
        sseEvent({ type: 'finish', reason: 'error' }),
        'data: [DONE]\n\n',
      ])
    )

    const { result } = renderHook(() => useChatStream(), { wrapper: TestWrapper })

    act(() => {
      result.current.sendMessage('テスト')
    })

    await waitForStreamComplete('srv-weekly-limit')

    const entry = useChatStore.getState().threads.get('srv-weekly-limit')!
    expect(entry.error).toContain('今週の利用上限に達したため、回答の続きを生成できませんでした')
    // 金額・残り通数は含めない
    expect(entry.error).not.toMatch(/[$¥]|USD|円/)

    // 途中まで生成された内容は保持される（打ち切りではなく次の呼び出しを開始しなかった結果）
    expect(entry.messages).toHaveLength(2)
    expect(entry.messages[1].role).toBe('assistant')
    expect(entry.messages[1].content).toBe('途中まで生成した回答')
  })

  it('送信前の429(weekly_usage_limit_exceeded)で理由とリセット時刻を表示し入力文を失わない(quri#1639)', async () => {
    const requestId = 'req-weekly-limit-presend'
    vi.spyOn(await import('../stores/chatStore'), 'generateId').mockReturnValue(requestId)

    vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      new Response(
        JSON.stringify({
          detail: 'Weekly usage limit reached. Please wait until the weekly reset.',
          error_code: 'weekly_usage_limit_exceeded',
        }),
        { status: 429, headers: { 'Content-Type': 'application/json' } }
      )
    )

    const { result } = renderHook(() => useChatStream(requestId), { wrapper: TestWrapper })

    act(() => {
      result.current.sendMessage('テスト送信文')
    })

    await waitFor(() => {
      const entry = useChatStore.getState().threads.get(requestId)
      expect(entry?.error).toContain('今週の利用上限に達したため、このメッセージを送信できません')
    })
    const entry = useChatStore.getState().threads.get(requestId)!
    expect(entry.error).not.toMatch(/[$¥]|USD|円/)
    // 楽観的に追加した user message は、どの送信エラーでもロールバックしない
    expect(entry.messages).toHaveLength(1)
    expect(entry.messages[0].content).toBe('テスト送信文')
  })

  it('API 4xxエラー時にerrorがストアに設定される', async () => {
    const requestId = 'req-400'
    vi.spyOn(await import('../stores/chatStore'), 'generateId').mockReturnValue(requestId)

    vi.spyOn(globalThis, 'fetch').mockResolvedValue(new Response('Bad Request', { status: 400 }))

    const { result } = renderHook(() => useChatStream(requestId), { wrapper: TestWrapper })

    act(() => {
      result.current.sendMessage('test')
    })

    await waitFor(() => {
      const entry = useChatStore.getState().threads.get(requestId)
      expect(entry?.error).toBe('Chat API error: 400')
    })
  })

  it('stopでAbortControllerのabortが呼ばれる', () => {
    const { result } = renderHook(() => useChatStream(), { wrapper: TestWrapper })

    expect(() => result.current.stop()).not.toThrow()
  })

  it('selectThreadで feedback フィールドが取り込まれる', async () => {
    const threadDetail = {
      id: 'thread-fb',
      title: 'feedback test',
      messages: [
        {
          id: 'msg-1',
          role: 'user',
          content: 'hello',
          sent_at: '2025-01-01T00:00:00Z',
          feedback: null,
        },
        {
          id: 'msg-2',
          role: 'assistant',
          content: 'hi',
          sent_at: '2025-01-01T00:00:01Z',
          feedback: 'good',
        },
      ],
    }

    vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      new Response(JSON.stringify(threadDetail), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      })
    )

    const { result } = renderHook(() => useChatStream(), { wrapper: TestWrapper })

    await act(async () => {
      await result.current.selectThread('thread-fb')
    })

    const entry = useChatStore.getState().threads.get('thread-fb')!
    expect(entry.messages[1].feedback).toBe('good')
    expect(entry.messages[0].feedback).toBeNull()
  })

  it('selectThreadで未ロードのスレッドをサーバーから取得してhydrateする', async () => {
    const threadDetail = {
      id: 'thread-abc',
      title: 'テスト',
      messages: [
        { id: 'msg-1', role: 'user', content: 'hello', sent_at: '2025-01-01T00:00:00Z' },
        { id: 'msg-2', role: 'assistant', content: 'hi', sent_at: '2025-01-01T00:00:01Z' },
      ],
    }

    vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      new Response(JSON.stringify(threadDetail), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      })
    )

    const { result } = renderHook(() => useChatStream(), { wrapper: TestWrapper })

    await act(async () => {
      await result.current.selectThread('thread-abc')
    })

    const entry = useChatStore.getState().threads.get('thread-abc')!
    expect(entry.messages).toHaveLength(2)
    expect(entry.messages[0].content).toBe('hello')
    expect(entry.messages[1].content).toBe('hi')
  })

  it('selectThreadで既にhydrate済みのスレッドはfetchしない', async () => {
    useChatStore
      .getState()
      .setMessages('thread-abc', [
        { id: 'msg-1', role: 'user', content: 'cached', timestamp: 1000 },
      ])

    const fetchSpy = vi.spyOn(globalThis, 'fetch')

    const { result } = renderHook(() => useChatStream(), { wrapper: TestWrapper })

    await act(async () => {
      await result.current.selectThread('thread-abc')
    })

    expect(fetchSpy).not.toHaveBeenCalled()
  })

  it('sendMessage sends parent {type: sequence} and optimistically replaces the edited branch', async () => {
    let callCount = 0
    vi.spyOn(await import('../stores/chatStore'), 'generateId').mockImplementation(() => {
      callCount += 1
      return callCount === 1 ? 'req-edit' : `local-${callCount}`
    })

    useChatStore.getState().setMessages('thread-edit', [
      {
        id: 'u-old',
        role: 'user',
        content: 'old question',
        timestamp: 1000,
        sequenceId: 'seq-old',
        parentSequenceId: null,
      },
      {
        id: 'a-old',
        role: 'assistant',
        content: 'old answer',
        timestamp: 2000,
        sequenceId: 'seq-old',
        parentSequenceId: null,
      },
      {
        id: 'u-follow',
        role: 'user',
        content: 'follow up',
        timestamp: 3000,
        sequenceId: 'seq-follow',
        parentSequenceId: 'seq-old',
        references: [{ type: 'material', materialId: 'mat-1', label: 'Material 1' }],
      },
    ])

    let resolveFetch!: (response: Response) => void
    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockImplementation(() => {
      return new Promise<Response>((resolve) => {
        resolveFetch = resolve
      })
    })

    const { result } = renderHook(() => useChatStream('thread-edit'), { wrapper: TestWrapper })

    act(() => {
      result.current.sendMessage('edited question', {
        threadId: 'thread-edit',
        parent: { type: 'sequence', sequence_id: 'seq-old' },
        editMessageId: 'u-follow',
        references: [{ type: 'material', materialId: 'mat-1', label: 'Material 1' }],
      })
    })

    const optimistic = useChatStore.getState().threads.get('thread-edit')!
    expect(optimistic.messages.map((m) => m.content)).toEqual([
      'old question',
      'old answer',
      'edited question',
    ])

    const body = await getRequestBody(fetchSpy)
    expect(body.thread_id).toBe('thread-edit')
    expect(body.parent).toEqual({ type: 'sequence', sequence_id: 'seq-old' })
    // label は表示用のクライアント状態で、契約（ContextReference）に無いため送らない
    expect(body.references).toEqual([{ type: 'material', material_id: 'mat-1' }])

    resolveFetch(
      createSSEResponse([
        sseEvent({ type: 'start', messageId: 'assistant-new' }),
        sseEvent({
          type: 'data-thread',
          data: { threadId: 'thread-edit', requestToken: 'req-edit' },
        }),
        sseEvent({ type: 'text-start', id: 'tp-1' }),
        sseEvent({ type: 'text-delta', id: 'tp-1', delta: 'new answer' }),
        sseEvent({ type: 'text-end', id: 'tp-1' }),
        sseEvent(dataSequenceEvent('seq-edited', 'seq-old')),
        sseEvent({ type: 'finish', reason: 'stop' }),
        'data: [DONE]\n\n',
      ])
    )

    await waitForStreamComplete('thread-edit')
    const entry = useChatStore.getState().threads.get('thread-edit')!
    expect(entry.messages.map((m) => m.content)).toEqual([
      'old question',
      'old answer',
      'edited question',
      'new answer',
    ])
  })

  it('編集送信が SSE error で失敗したら置換前の枝へロールバックする', async () => {
    // サーバーに新 sequence が無いのにクライアントだけ編集後のまま残る不整合を防ぐ
    vi.spyOn(await import('../stores/chatStore'), 'generateId').mockReturnValue('req-edit-err')

    useChatStore.getState().setMessages('thread-edit-err', [
      {
        id: 'u-old',
        role: 'user',
        content: 'old question',
        timestamp: 1000,
        sequenceId: 'seq-old',
        parentSequenceId: null,
      },
      {
        id: 'a-old',
        role: 'assistant',
        content: 'old answer',
        timestamp: 2000,
        sequenceId: 'seq-old',
        parentSequenceId: null,
      },
      {
        id: 'u-follow',
        role: 'user',
        content: 'follow up',
        timestamp: 3000,
        sequenceId: 'seq-follow',
        parentSequenceId: 'seq-old',
      },
    ])

    vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      createSSEResponse([
        sseEvent({ type: 'start', messageId: 'a-new' }),
        sseEvent({
          type: 'data-thread',
          data: { threadId: 'thread-edit-err', requestToken: 'req-edit-err' },
        }),
        sseEvent({ type: 'text-start', id: 'tp-1' }),
        sseEvent({ type: 'error', errorCode: 'generation_failed', errorText: 'failed' }),
        sseEvent({ type: 'finish', reason: 'error' }),
        'data: [DONE]\n\n',
      ])
    )

    const { result } = renderHook(() => useChatStream('thread-edit-err'), { wrapper: TestWrapper })

    act(() => {
      result.current.sendMessage('edited question', {
        threadId: 'thread-edit-err',
        parent: { type: 'sequence', sequence_id: 'seq-old' },
        editMessageId: 'u-follow',
      })
    })

    // 送信直後は楽観置換されている
    expect(
      useChatStore
        .getState()
        .threads.get('thread-edit-err')!
        .messages.map((m) => m.content)
    ).toEqual(['old question', 'old answer', 'edited question'])

    await waitForStreamComplete('thread-edit-err')

    const entry = useChatStore.getState().threads.get('thread-edit-err')!
    // 置換前の枝へ戻る（編集後 message は消え、元の follow up が復活する）
    expect(entry.messages.map((m) => m.content)).toEqual([
      'old question',
      'old answer',
      'follow up',
    ])
    // 無音で戻さず、失敗をエラー表示で知らせる
    expect(entry.error).toContain('AIの応答を生成できませんでした')
    // 編集モードを復帰させないと、入力中の編集文が消えて書き直しを強いられる
    expect(entry.editingMessageId).toBe('u-follow')
  })

  it('編集送信を保存前に中断したら置換前の枝へロールバックする', async () => {
    vi.spyOn(await import('../stores/chatStore'), 'generateId').mockReturnValue('req-edit-abort')
    useChatStore.getState().setMessages('thread-edit-abort', [
      {
        id: 'u-old',
        role: 'user',
        content: 'old question',
        timestamp: 1000,
        sequenceId: 'seq-old',
        parentSequenceId: null,
      },
      {
        id: 'a-old',
        role: 'assistant',
        content: 'old answer',
        timestamp: 2000,
        sequenceId: 'seq-old',
        parentSequenceId: null,
      },
      {
        id: 'u-follow',
        role: 'user',
        content: 'follow up',
        timestamp: 3000,
        sequenceId: 'seq-follow',
        parentSequenceId: 'seq-old',
      },
    ])

    const encoder = new TextEncoder()
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const signal = (input as Request).signal
      const stream = new ReadableStream<Uint8Array>({
        start(controller) {
          controller.enqueue(encoder.encode(sseEvent({ type: 'start', messageId: 'a-new' })))
          signal.addEventListener('abort', () =>
            controller.error(new DOMException('aborted', 'AbortError'))
          )
        },
      })
      return new Response(stream, {
        status: 200,
        headers: { 'Content-Type': 'text/event-stream' },
      })
    })

    const { result } = renderHook(() => useChatStream('thread-edit-abort'), {
      wrapper: TestWrapper,
    })
    act(() => {
      result.current.sendMessage('edited question', {
        threadId: 'thread-edit-abort',
        parent: { type: 'sequence', sequence_id: 'seq-old' },
        editMessageId: 'u-follow',
      })
    })
    await waitFor(() => {
      expect(useChatStore.getState().threads.get('thread-edit-abort')?.status).toBe('streaming')
    })

    act(() => {
      result.current.stop()
    })
    await waitForStreamComplete('thread-edit-abort')

    const entry = useChatStore.getState().threads.get('thread-edit-abort')!
    expect(entry.messages.map((message) => message.content)).toEqual([
      'old question',
      'old answer',
      'follow up',
    ])
    expect(entry.editingMessageId).toBe('u-follow')
    expect(entry.versionStateIsStale).toBe(true)
    expect(entry.error).toContain('保存結果を確認できませんでした')
  })

  it('保存完了後に回線断した編集は置換前の枝へロールバックしない', async () => {
    vi.spyOn(await import('../stores/chatStore'), 'generateId').mockReturnValue('req-edit-saved')
    useChatStore.getState().setMessages('thread-edit-saved', [
      {
        id: 'u-old',
        role: 'user',
        content: 'old question',
        timestamp: 1000,
        sequenceId: 'seq-old',
        parentSequenceId: null,
      },
      {
        id: 'a-old',
        role: 'assistant',
        content: 'old answer',
        timestamp: 2000,
        sequenceId: 'seq-old',
        parentSequenceId: null,
      },
      {
        id: 'u-follow',
        role: 'user',
        content: 'follow up',
        timestamp: 3000,
        sequenceId: 'seq-follow',
        parentSequenceId: 'seq-old',
      },
    ])

    const encoder = new TextEncoder()
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        for (const event of [
          sseEvent({ type: 'start', messageId: 'a-new' }),
          sseEvent({ type: 'text-start', id: 'tp-1' }),
          sseEvent({ type: 'text-delta', id: 'tp-1', delta: 'new answer' }),
          sseEvent(dataSequenceEvent('seq-edited', 'seq-old')),
        ]) {
          controller.enqueue(encoder.encode(event))
        }
      },
      pull(controller) {
        controller.error(new TypeError('network error after save'))
      },
    })
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      new Response(stream, { status: 200, headers: { 'Content-Type': 'text/event-stream' } })
    )

    const { result } = renderHook(() => useChatStream('thread-edit-saved'), {
      wrapper: TestWrapper,
    })
    act(() => {
      result.current.sendMessage('edited question', {
        threadId: 'thread-edit-saved',
        parent: { type: 'sequence', sequence_id: 'seq-old' },
        editMessageId: 'u-follow',
      })
    })
    await waitForStreamComplete('thread-edit-saved')

    const entry = useChatStore.getState().threads.get('thread-edit-saved')!
    expect(entry.messages.map((message) => message.content)).toEqual([
      'old question',
      'old answer',
      'edited question',
      'new answer',
    ])
    expect(entry.messages.at(-1)?.sequenceId).toBe('seq-edited')
    expect(entry.versionStateIsStale).toBe(false)
  })

  it('保存済みの週次上限終了では編集後の枝をロールバックしない', async () => {
    vi.spyOn(await import('../stores/chatStore'), 'generateId').mockReturnValue('req-edit-weekly')
    useChatStore.getState().setMessages('thread-edit-weekly', [
      {
        id: 'u-old',
        role: 'user',
        content: 'old question',
        timestamp: 1000,
        sequenceId: 'seq-old',
        parentSequenceId: null,
      },
      {
        id: 'a-old',
        role: 'assistant',
        content: 'old answer',
        timestamp: 2000,
        sequenceId: 'seq-old',
        parentSequenceId: null,
      },
    ])

    vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      createSSEResponse([
        sseEvent({ type: 'start', messageId: 'a-new' }),
        sseEvent({
          type: 'data-thread',
          data: { threadId: 'thread-edit-weekly', requestToken: 'req-edit-weekly' },
        }),
        sseEvent({ type: 'text-start', id: 'tp-1' }),
        sseEvent({ type: 'text-delta', id: 'tp-1', delta: 'saved partial answer' }),
        sseEvent({ type: 'text-end', id: 'tp-1' }),
        sseEvent(dataSequenceEvent('seq-new')),
        sseEvent({
          type: 'error',
          errorCode: 'weekly_usage_limit_exceeded',
          errorText: 'Weekly usage limit reached before the next model call.',
        }),
        sseEvent({ type: 'finish', reason: 'error' }),
        'data: [DONE]\n\n',
      ])
    )

    const { result } = renderHook(() => useChatStream('thread-edit-weekly'), {
      wrapper: TestWrapper,
    })
    act(() => {
      result.current.sendMessage('edited question', {
        threadId: 'thread-edit-weekly',
        parent: { type: 'root' },
        editMessageId: 'u-old',
      })
    })
    await waitForStreamComplete('thread-edit-weekly')

    const entry = useChatStore.getState().threads.get('thread-edit-weekly')!
    expect(entry.messages.map((message) => message.content)).toEqual([
      'edited question',
      'saved partial answer',
    ])
    expect(entry.messages.map((message) => message.sequenceId)).toEqual(['seq-new', 'seq-new'])
    expect(entry.editingMessageId).toBeNull()
  })

  it('編集送信が HTTP 4xx で失敗したら置換前の枝へロールバックする', async () => {
    vi.spyOn(await import('../stores/chatStore'), 'generateId').mockReturnValue('req-edit-400')

    useChatStore.getState().setMessages('thread-edit-400', [
      {
        id: 'u-old',
        role: 'user',
        content: 'old question',
        timestamp: 1000,
        sequenceId: 'seq-old',
        parentSequenceId: null,
      },
      {
        id: 'a-old',
        role: 'assistant',
        content: 'old answer',
        timestamp: 2000,
        sequenceId: 'seq-old',
        parentSequenceId: null,
      },
      {
        id: 'u-follow',
        role: 'user',
        content: 'follow up',
        timestamp: 3000,
        sequenceId: 'seq-follow',
        parentSequenceId: 'seq-old',
      },
    ])

    vi.spyOn(globalThis, 'fetch').mockResolvedValue(new Response('Bad Request', { status: 400 }))

    const { result } = renderHook(() => useChatStream('thread-edit-400'), { wrapper: TestWrapper })

    act(() => {
      result.current.sendMessage('edited question', {
        threadId: 'thread-edit-400',
        parent: { type: 'sequence', sequence_id: 'seq-old' },
        editMessageId: 'u-follow',
      })
    })

    await waitForStreamComplete('thread-edit-400')

    const entry = useChatStore.getState().threads.get('thread-edit-400')!
    // HTTP エラーでも置換前の枝へ戻る
    expect(entry.messages.map((m) => m.content)).toEqual([
      'old question',
      'old answer',
      'follow up',
    ])
    expect(entry.error).toBe('Chat API error: 400')
    // HTTP エラーでも編集モードを復帰させる（SSE error と同じ扱い）
    expect(entry.editingMessageId).toBe('u-follow')
  })

  it('編集送信の HTTP 5xx は保存結果不明として操作を禁止する', async () => {
    vi.spyOn(await import('../stores/chatStore'), 'generateId').mockReturnValue('req-edit-504')
    useChatStore.getState().setMessages('thread-edit-504', [
      {
        id: 'u-old',
        role: 'user',
        content: 'old question',
        timestamp: 1000,
        sequenceId: 'seq-old',
        parentSequenceId: null,
      },
    ])
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      new Response('Gateway Timeout', { status: 504 })
    )

    const { result } = renderHook(() => useChatStream('thread-edit-504'), {
      wrapper: TestWrapper,
    })
    act(() => {
      result.current.sendMessage('edited question', {
        threadId: 'thread-edit-504',
        parent: { type: 'root' },
        editMessageId: 'u-old',
      })
    })
    await waitForStreamComplete('thread-edit-504')

    const entry = useChatStore.getState().threads.get('thread-edit-504')!
    expect(entry.messages.map((message) => message.content)).toEqual(['old question'])
    expect(entry.editingMessageId).toBe('u-old')
    expect(entry.error).toContain('保存結果を確認できませんでした')
    expect(entry.versionStateIsStale).toBe(true)
  })

  it('sendMessage sends parent {type: root} and replaces the branch when editing a first-tier message', async () => {
    const requestId = 'req-editmessage-only'
    vi.spyOn(await import('../stores/chatStore'), 'generateId').mockReturnValue(requestId)

    useChatStore
      .getState()
      .setMessages('thread-editmessage-only', [
        { id: 'u-root', role: 'user', content: 'root question', timestamp: 1000 },
      ])

    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockImplementation(() => {
      return new Promise<Response>(() => {
        // ストリームは解決しない（楽観状態だけ検証）
      })
    })

    const { result } = renderHook(() => useChatStream('thread-editmessage-only'), {
      wrapper: TestWrapper,
    })

    act(() => {
      result.current.sendMessage('edited', {
        threadId: 'thread-editmessage-only',
        parent: { type: 'root' },
        editMessageId: 'u-root',
      })
    })

    expect((await getRequestBody(fetchSpy)).parent).toEqual({ type: 'root' })

    const optimistic = useChatStore.getState().threads.get('thread-editmessage-only')!
    // 置換なら 'root question' は消え 'edited' だけ残る。追記なら両方残る。
    expect(optimistic.messages.map((m) => m.content)).toEqual(['edited'])
  })

  it('sendMessage is a no-op while the thread is streaming', async () => {
    // 再送信を許すと appendDelta が直前の楽観メッセージを壊し、先行ストリームも中断できなくなる
    useChatStore
      .getState()
      .setMessages('thread-streaming-guard', [
        { id: 'u-1', role: 'user', content: 'first', timestamp: 1000 },
      ])
    useChatStore.getState().setThreadStatus('thread-streaming-guard', 'streaming')

    const fetchSpy = vi.spyOn(globalThis, 'fetch')

    const { result } = renderHook(() => useChatStream('thread-streaming-guard'), {
      wrapper: TestWrapper,
    })

    act(() => {
      result.current.sendMessage('second', { threadId: 'thread-streaming-guard' })
    })

    // 送信は発生せず、楽観追加・置換もされない
    expect(fetchSpy).not.toHaveBeenCalled()
    const entry = useChatStore.getState().threads.get('thread-streaming-guard')!
    expect(entry.messages.map((m) => m.content)).toEqual(['first'])

    // 編集送信（editMessageId 付き）も同様に拒否される
    act(() => {
      result.current.sendMessage('edited', {
        threadId: 'thread-streaming-guard',
        editMessageId: 'u-1',
      })
    })
    expect(fetchSpy).not.toHaveBeenCalled()
    expect(useChatStore.getState().threads.get('thread-streaming-guard')!.messages).toHaveLength(1)
  })

  it('selectThread maps version metadata and references into the chat store', async () => {
    const threadDetail = {
      id: 'thread-versioned',
      title: 'versioned thread',
      current_leaf_sequence_id: 'seq-2',
      messages: [
        {
          id: 'u-2',
          role: 'user',
          content: 'edited question',
          sent_at: '2025-01-01T00:00:00Z',
          feedback: null,
          citations: [],
          references: [
            { type: 'material', material_id: 'mat-1' },
            { type: 'paper', paper_id: '550e8400-e29b-41d4-a716-446655440021' },
          ],
          trace_steps: [],
          sequence_id: 'seq-2',
          parent_sequence_id: null,
          sibling_index: 1,
          sibling_count: 2,
          sibling_ids: ['seq-1', 'seq-2'],
        },
        {
          id: 'a-2',
          role: 'assistant',
          content: 'new answer',
          sent_at: '2025-01-01T00:00:01Z',
          feedback: null,
          citations: [],
          references: [],
          trace_steps: [],
          sequence_id: 'seq-2',
          parent_sequence_id: null,
          sibling_index: 1,
          sibling_count: 2,
          sibling_ids: ['seq-1', 'seq-2'],
        },
      ],
    }

    vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      new Response(JSON.stringify(threadDetail), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      })
    )

    const { result } = renderHook(() => useChatStream(), { wrapper: TestWrapper })

    await act(async () => {
      await result.current.selectThread('thread-versioned')
    })

    const entry = useChatStore.getState().threads.get('thread-versioned')!
    expect(entry.currentLeafSequenceId).toBe('seq-2')
    expect(entry.messages[0]).toMatchObject({
      sequenceId: 'seq-2',
      parentSequenceId: null,
      siblingIndex: 1,
      siblingCount: 2,
      siblingSequenceIds: ['seq-1', 'seq-2'],
      references: [
        { type: 'material', materialId: 'mat-1' },
        { type: 'paper', paperId: '550e8400-e29b-41d4-a716-446655440021' },
      ],
    })
  })

  describe('reasoning によるトレース確定', () => {
    it('ストリームで受けた思考本文を、再取得なしで assistant メッセージへ確定する', async () => {
      const requestId = 'req-reasoning'
      vi.spyOn(await import('../stores/chatStore'), 'generateId').mockReturnValue(requestId)

      const fetchSpy = vi.spyOn(globalThis, 'fetch').mockResolvedValue(
        createSSEResponse([
          sseEvent({ type: 'start', messageId: 'a-1' }),
          sseEvent({
            type: 'data-thread',
            data: { threadId: 'thread-r', requestToken: requestId },
          }),
          sseEvent({ type: 'start-step' }),
          sseEvent({ type: 'reasoning-start', id: 'r1' }),
          sseEvent({ type: 'reasoning-delta', id: 'r1', delta: '教材を確認しよう' }),
          sseEvent({ type: 'reasoning-end', id: 'r1' }),
          sseEvent({ type: 'text-start', id: 'tp-1' }),
          sseEvent({ type: 'text-delta', id: 'tp-1', delta: '回答' }),
          sseEvent({ type: 'text-end', id: 'tp-1' }),
          sseEvent(dataSequenceEvent('seq-reasoning')),
          sseEvent({ type: 'finish', reason: 'stop' }),
          'data: [DONE]\n\n',
        ])
      )

      const { result } = renderHook(() => useChatStream(), { wrapper: TestWrapper })
      act(() => {
        result.current.sendMessage('質問')
      })

      await waitForStreamComplete('thread-r')

      const entry = useChatStore.getState().threads.get('thread-r')!
      const last = entry.messages[entry.messages.length - 1]
      // 完了後のスレッド詳細再取得をやめたので、思考本文はストリームから確定する
      expect(last.traceSteps).toEqual([{ type: 'thought', content: '教材を確認しよう' }])
      expect(fetchSpy).toHaveBeenCalledTimes(1)
    })

    it('finish が来ずに終わったストリームは下書きを破棄して操作を禁止する', async () => {
      const requestId = 'req-interrupted'
      vi.spyOn(await import('../stores/chatStore'), 'generateId').mockReturnValue(requestId)
      useChatStore.getState().setMessages('thread-int', [
        { id: 'u-1', role: 'user', content: 'q1', timestamp: 1 },
        { id: 'a-1', role: 'assistant', content: 'a1', timestamp: 2 },
      ])

      const fetchSpy = vi.spyOn(globalThis, 'fetch').mockResolvedValue(
        createSSEResponse([
          sseEvent({ type: 'start', messageId: 'a-2' }),
          sseEvent({
            type: 'data-thread',
            data: { threadId: 'thread-int', requestToken: requestId },
          }),
          sseEvent({ type: 'reasoning-start', id: 'r1' }),
          sseEvent({ type: 'reasoning-delta', id: 'r1', delta: '中断された思考' }),
        ])
      )

      const { result } = renderHook(() => useChatStream('thread-int'), { wrapper: TestWrapper })
      act(() => {
        result.current.sendMessage('q2', { threadId: 'thread-int' })
      })
      await waitForStreamComplete('thread-int')

      const interrupted = useChatStore.getState().threads.get('thread-int')!
      expect(interrupted.traceDraft).toEqual([])
      expect(interrupted.toolSteps).toEqual([])
      expect(interrupted.streamingPhase).toBeNull()
      expect(interrupted.versionStateIsStale).toBe(true)
      expect(interrupted.error).toContain('保存結果を確認できませんでした')

      act(() => {
        result.current.sendMessage('q3', { threadId: 'thread-int' })
      })
      expect(fetchSpy).toHaveBeenCalledTimes(1)
    })

    it('受信中に stop() で中断したストリームの下書きも破棄される', async () => {
      const requestId = 'req-stop'
      vi.spyOn(await import('../stores/chatStore'), 'generateId').mockReturnValue(requestId)
      useChatStore
        .getState()
        .setMessages('thread-stop', [{ id: 'u-1', role: 'user', content: 'q1', timestamp: 1 }])

      const encoder = new TextEncoder()
      vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
        const signal = (input as Request).signal
        const stream = new ReadableStream<Uint8Array>({
          start(controller) {
            for (const event of [
              sseEvent({ type: 'start', messageId: 'a-2' }),
              sseEvent({
                type: 'data-thread',
                data: { threadId: 'thread-stop', requestToken: requestId },
              }),
              sseEvent({ type: 'reasoning-start', id: 'r1' }),
              sseEvent({ type: 'reasoning-delta', id: 'r1', delta: '中断された思考' }),
            ]) {
              controller.enqueue(encoder.encode(event))
            }
            signal.addEventListener('abort', () =>
              controller.error(new DOMException('aborted', 'AbortError'))
            )
          },
        })
        return new Response(stream, {
          status: 200,
          headers: { 'Content-Type': 'text/event-stream' },
        })
      })

      const { result } = renderHook(() => useChatStream('thread-stop'), { wrapper: TestWrapper })
      act(() => {
        result.current.sendMessage('q2', { threadId: 'thread-stop' })
      })
      await waitFor(() => {
        expect(useChatStore.getState().threads.get('thread-stop')?.traceDraft).toHaveLength(1)
      })

      act(() => {
        result.current.stop()
      })
      await waitForStreamComplete('thread-stop')

      const entry = useChatStore.getState().threads.get('thread-stop')!
      expect(entry.traceDraft).toEqual([])
      expect(entry.streamingPhase).toBeNull()
      expect(entry.versionStateIsStale).toBe(true)
      expect(entry.error).toContain('保存結果を確認できませんでした')
    })

    it('受信中にネットワークエラーで落ちたストリームの下書きも破棄される', async () => {
      const requestId = 'req-neterr'
      vi.spyOn(await import('../stores/chatStore'), 'generateId').mockReturnValue(requestId)
      useChatStore
        .getState()
        .setMessages('thread-neterr', [{ id: 'u-1', role: 'user', content: 'q1', timestamp: 1 }])

      const encoder = new TextEncoder()
      const stream = new ReadableStream<Uint8Array>({
        start(controller) {
          for (const event of [
            sseEvent({ type: 'start', messageId: 'a-2' }),
            sseEvent({
              type: 'data-thread',
              data: { threadId: 'thread-neterr', requestToken: requestId },
            }),
            sseEvent({ type: 'reasoning-start', id: 'r1' }),
            sseEvent({ type: 'reasoning-delta', id: 'r1', delta: '中断された思考' }),
          ]) {
            controller.enqueue(encoder.encode(event))
          }
        },
        // 積んだイベントを読み切った直後に回線断させる（start 内で error すると queue ごと消える）
        pull(controller) {
          controller.error(new TypeError('network error'))
        },
      })
      vi.spyOn(globalThis, 'fetch').mockResolvedValue(
        new Response(stream, { status: 200, headers: { 'Content-Type': 'text/event-stream' } })
      )

      const { result } = renderHook(() => useChatStream('thread-neterr'), { wrapper: TestWrapper })
      act(() => {
        result.current.sendMessage('q2', { threadId: 'thread-neterr' })
      })
      await waitForStreamComplete('thread-neterr')

      const entry = useChatStore.getState().threads.get('thread-neterr')!
      expect(entry.error).toContain('保存結果を確認できませんでした')
      expect(entry.versionStateIsStale).toBe(true)
      expect(entry.traceDraft).toEqual([])
      expect(entry.streamingPhase).toBeNull()
    })
  })

  describe('data-figure による図を書いている間の表示', () => {
    // 図を見直し終えるまでサーバーは本文を止めるので、その間を phase で示す
    it.each([
      ['書き始めの合図だけが届いた間は figure', [true], 'figure'],
      ['終わりの合図が届いたら generating に戻る', [true, false], 'generating'],
    ] as const)('%s', async (_, drawings, expected) => {
      const requestId = 'req-figure'
      vi.spyOn(await import('../stores/chatStore'), 'generateId').mockReturnValue(requestId)
      const { response } = createOpenSSEResponse([
        sseEvent({ type: 'start', messageId: 'a-new' }),
        sseEvent({
          type: 'data-thread',
          data: { threadId: 'thread-figure', requestToken: requestId },
        }),
        sseEvent({ type: 'text-start', id: 'tp-1' }),
        sseEvent({ type: 'text-delta', id: 'tp-1', delta: '説明です。\n' }),
        ...drawings.map((drawing) => sseEvent({ type: 'data-figure', data: { drawing } })),
      ])
      vi.spyOn(globalThis, 'fetch').mockResolvedValue(response)

      const { result } = renderHook(() => useChatStream('thread-figure'), { wrapper: TestWrapper })
      act(() => {
        result.current.sendMessage('図で教えて', { threadId: 'thread-figure' })
      })

      await waitFor(() => {
        const entry = useChatStore.getState().threads.get('thread-figure')
        expect(entry?.streamingPhase).toBe(expected)
        expect(entry?.messages.at(-1)?.content).toBe('説明です。\n')
      })
    })

    // サーバーは図を見直す途中で失敗すると、終わりの合図を送らずに error を送るか、接続を切る
    it.each([
      [
        'error で終わる',
        [sseEvent({ type: 'error', errorCode: 'generation_failed', errorText: 'failed' })],
      ],
      ['合図なしで接続が切れる', []],
    ] as const)('図を見直す途中で%s場合も、待ちの表示を残さない', async (_, tail) => {
      const requestId = 'req-figure-failed'
      vi.spyOn(await import('../stores/chatStore'), 'generateId').mockReturnValue(requestId)
      const response = createSSEResponse([
        sseEvent({ type: 'start', messageId: 'a-new' }),
        sseEvent({
          type: 'data-thread',
          data: { threadId: 'thread-figure-failed', requestToken: requestId },
        }),
        sseEvent({ type: 'text-start', id: 'tp-1' }),
        sseEvent({ type: 'text-delta', id: 'tp-1', delta: '説明です。\n' }),
        sseEvent({ type: 'data-figure', data: { drawing: true } }),
        ...tail,
      ])
      vi.spyOn(globalThis, 'fetch').mockResolvedValue(response)

      const { result } = renderHook(() => useChatStream('thread-figure-failed'), {
        wrapper: TestWrapper,
      })
      act(() => {
        result.current.sendMessage('図で教えて', { threadId: 'thread-figure-failed' })
      })

      await waitFor(() => {
        const entry = useChatStore.getState().threads.get('thread-figure-failed')
        expect(entry?.status).toBe('idle')
        expect(entry?.streamingPhase).toBeNull()
        expect(entry?.error).not.toBeNull()
      })
    })
  })

  describe('data-sequence による sequence メタデータ付与', () => {
    const priorTurn = [
      {
        id: 'u-1',
        role: 'user' as const,
        content: 'question',
        timestamp: 1000,
        sequenceId: 'seq-1',
        parentSequenceId: null,
        siblingIndex: 0,
        siblingCount: 1,
        siblingSequenceIds: ['seq-1'],
      },
      {
        id: 'a-1',
        role: 'assistant' as const,
        content: 'answer',
        timestamp: 1001,
        sequenceId: 'seq-1',
        parentSequenceId: null,
        siblingIndex: 0,
        siblingCount: 1,
        siblingSequenceIds: ['seq-1'],
      },
    ]

    /** data-sequence 以外は同じ正常系ストリームにして、差分だけをテストごとに変える */
    const streamWith = (threadId: string, requestToken: string, tail: Record<string, unknown>[]) =>
      createSSEResponse([
        sseEvent({ type: 'start', messageId: 'a-new' }),
        sseEvent({ type: 'data-thread', data: { threadId, requestToken } }),
        sseEvent({ type: 'text-start', id: 'tp-1' }),
        sseEvent({ type: 'text-delta', id: 'tp-1', delta: 'answer 2' }),
        sseEvent({ type: 'text-end', id: 'tp-1' }),
        ...tail.map(sseEvent),
        sseEvent({ type: 'finish', reason: 'stop' }),
        'data: [DONE]\n\n',
      ])

    it('送信したターンだけに sequence メタデータが付き、末端が更新される', async () => {
      const requestId = 'req-seq'
      vi.spyOn(await import('../stores/chatStore'), 'generateId').mockReturnValue(requestId)
      useChatStore.getState().setMessages('thread-seq', priorTurn, 'seq-1')

      vi.spyOn(globalThis, 'fetch').mockResolvedValue(
        streamWith('thread-seq', requestId, [
          {
            type: 'data-sequence',
            data: {
              sequenceId: 'seq-2',
              parentSequenceId: 'seq-1',
              siblingIndex: 0,
              siblingCount: 1,
              siblingIds: ['seq-2'],
            },
          },
        ])
      )

      const { result } = renderHook(() => useChatStream('thread-seq'), { wrapper: TestWrapper })
      act(() => {
        result.current.sendMessage('question 2', { threadId: 'thread-seq' })
      })

      await waitFor(() => {
        const entry = useChatStore.getState().threads.get('thread-seq')!
        expect(entry.status).toBe('idle')
        // 送信した user + assistant にだけ新しい sequence が付く
        expect(entry.messages.map((m) => m.sequenceId)).toEqual([
          'seq-1',
          'seq-1',
          'seq-2',
          'seq-2',
        ])
        expect(entry.messages[2].parentSequenceId).toBe('seq-1')
        expect(entry.currentLeafSequenceId).toBe('seq-2')
      })
    })

    it('編集で作られた兄弟バージョンの位置と総数が反映される', async () => {
      const requestId = 'req-seq-sibling'
      vi.spyOn(await import('../stores/chatStore'), 'generateId').mockReturnValue(requestId)
      useChatStore.getState().setMessages('thread-sibling', priorTurn, 'seq-1')

      vi.spyOn(globalThis, 'fetch').mockResolvedValue(
        streamWith('thread-sibling', requestId, [
          {
            type: 'data-sequence',
            data: {
              sequenceId: 'seq-1b',
              parentSequenceId: null,
              siblingIndex: 1,
              siblingCount: 2,
              siblingIds: ['seq-1', 'seq-1b'],
            },
          },
        ])
      )

      const { result } = renderHook(() => useChatStream('thread-sibling'), {
        wrapper: TestWrapper,
      })
      act(() => {
        result.current.sendMessage('edited', {
          threadId: 'thread-sibling',
          parent: { type: 'root' },
          editMessageId: 'u-1',
        })
      })

      await waitFor(() => {
        const entry = useChatStore.getState().threads.get('thread-sibling')!
        expect(entry.status).toBe('idle')
        // 楽観置換で残るのは編集後の1往復だけ。バージョン切替 UI の n / m をそのまま出せる
        const edited = entry.messages[entry.messages.length - 1]
        expect(edited.siblingIndex).toBe(1)
        expect(edited.siblingCount).toBe(2)
        expect(edited.siblingSequenceIds).toEqual(['seq-1', 'seq-1b'])
      })
    })

    it('ストリーム完了後にスレッド詳細を取得しない', async () => {
      const requestId = 'req-no-get'
      vi.spyOn(await import('../stores/chatStore'), 'generateId').mockReturnValue(requestId)
      useChatStore.getState().setMessages('thread-no-get', priorTurn, 'seq-1')

      const fetchSpy = vi.spyOn(globalThis, 'fetch').mockResolvedValue(
        streamWith('thread-no-get', requestId, [
          {
            type: 'data-sequence',
            data: {
              sequenceId: 'seq-2',
              parentSequenceId: 'seq-1',
              siblingIndex: 0,
              siblingCount: 1,
              siblingIds: ['seq-2'],
            },
          },
        ])
      )

      const { result } = renderHook(() => useChatStream('thread-no-get'), { wrapper: TestWrapper })
      act(() => {
        result.current.sendMessage('question 2', { threadId: 'thread-no-get' })
      })

      await waitFor(() => {
        expect(useChatStore.getState().threads.get('thread-no-get')!.status).toBe('idle')
      })

      // 1 通送るたびに会話全体を取り直さない（issue #113 の目的）
      const threadDetailGet = fetchSpy.mock.calls.find((call) =>
        (call[0] as Request).url.includes('/v1/threads/')
      )
      expect(threadDetailGet).toBeUndefined()
    })

    it('正常 finish に data-sequence が欠落していたらプロトコル異常として表示する', async () => {
      const requestId = 'req-without-sequence'
      vi.spyOn(await import('../stores/chatStore'), 'generateId').mockReturnValue(requestId)
      useChatStore
        .getState()
        .setMessages('thread-without-sequence', [
          { id: 'u-1', role: 'user', content: 'question', timestamp: 1000 },
        ])

      vi.spyOn(globalThis, 'fetch').mockResolvedValue(
        streamWith('thread-without-sequence', requestId, [])
      )

      const { result } = renderHook(() => useChatStream('thread-without-sequence'), {
        wrapper: TestWrapper,
      })
      act(() => {
        result.current.sendMessage('question 2', { threadId: 'thread-without-sequence' })
      })

      await waitFor(() => {
        const entry = useChatStore.getState().threads.get('thread-without-sequence')!
        expect(entry.status).toBe('idle')
        expect(entry.error).toBe(
          'メッセージの保存結果を確認できませんでした。正しい状態を表示するため、ページを再読み込みしてください。'
        )
        expect(entry.messages.map((m) => m.content)).toEqual(['question', 'question 2', 'answer 2'])
        expect(entry.messages.every((m) => m.sequenceId == null)).toBe(true)
        expect(entry.versionStateIsStale).toBe(true)
      })
    })
  })

  describe('start-step による考え中フォールバック', () => {
    it('start-step 受信時に streamingPhase が reasoning にセットされる（reasoning event 不発のモデル向けフォールバック）', async () => {
      const requestId = 'req-startstep'
      vi.spyOn(await import('../stores/chatStore'), 'generateId').mockReturnValue(requestId)

      const { response, close } = createOpenSSEResponse([
        sseEvent({ type: 'start', messageId: 'm-1' }),
        sseEvent({
          type: 'data-thread',
          data: { threadId: 'srv-1', requestToken: requestId },
        }),
        sseEvent({ type: 'start-step' }),
      ])
      vi.spyOn(globalThis, 'fetch').mockResolvedValue(response)

      const { result } = renderHook(() => useChatStream(), { wrapper: TestWrapper })

      act(() => {
        result.current.sendMessage('test')
      })

      await waitFor(() => {
        expect(useChatStore.getState().threads.get('srv-1')?.streamingPhase).toBe('reasoning')
      })

      close()
      await waitForStreamComplete('srv-1')

      expect(useChatStore.getState().threads.get('srv-1')!.streamingPhase).toBeNull()
    })

    it('text-start 受信で streamingPhase が generating に上書きされる', async () => {
      const requestId = 'req-textstart'
      vi.spyOn(await import('../stores/chatStore'), 'generateId').mockReturnValue(requestId)

      const { response, close } = createOpenSSEResponse([
        sseEvent({ type: 'start', messageId: 'm-1' }),
        sseEvent({
          type: 'data-thread',
          data: { threadId: 'srv-1', requestToken: requestId },
        }),
        sseEvent({ type: 'start-step' }),
        sseEvent({ type: 'text-start', id: 'tp-1' }),
        sseEvent({ type: 'text-delta', id: 'tp-1', delta: 'a' }),
        sseEvent({ type: 'text-end', id: 'tp-1' }),
      ])
      vi.spyOn(globalThis, 'fetch').mockResolvedValue(response)

      const { result } = renderHook(() => useChatStream(), { wrapper: TestWrapper })

      act(() => {
        result.current.sendMessage('test')
      })

      await waitFor(() => {
        expect(useChatStore.getState().threads.get('srv-1')?.streamingPhase).toBe('generating')
      })

      close()
      await waitForStreamComplete('srv-1')
    })
  })
})

describe('useChatStream が教材の変更を知らせる', () => {
  const SLIDE_ID = '11111111-1111-1111-1111-111111111111'
  const ARTIFACT_ID = '22222222-2222-2222-2222-222222222222'

  function toolEvents(toolName: string, result: string): string[] {
    return [
      sseEvent({ type: 'start', messageId: 'm-1' }),
      sseEvent({ type: 'data-thread', data: { threadId: 'server-thread-1', requestToken: 'x' } }),
      sseEvent({ type: 'tool-input-start', toolCallId: 'call-1', toolName }),
      sseEvent({ type: 'tool-input-available', toolCallId: 'call-1', toolName, input: {} }),
      sseEvent({ type: 'tool-output-available', toolCallId: 'call-1', output: { result } }),
      sseEvent({ type: 'text-start', id: 'tp-1' }),
      sseEvent({ type: 'text-delta', id: 'tp-1', delta: '直しました' }),
      sseEvent({ type: 'text-end', id: 'tp-1' }),
      sseEvent(dataSequenceEvent()),
      sseEvent({ type: 'finish', reason: 'stop' }),
      'data: [DONE]\n\n',
    ]
  }

  async function sendAndWatch(events: string[]) {
    const slideArtifactChanged = vi.fn()
    const htmlArtifactChanged = vi.fn()
    const markdownArtifactChanged = vi.fn()
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(createSSEResponse(events))
    const { result } = renderHook(() => useChatStream(), {
      wrapper: ({ children }) => (
        <TestWrapper>
          <PlatformProvider
            value={{ slideArtifactChanged, htmlArtifactChanged, markdownArtifactChanged }}
          >
            {children}
          </PlatformProvider>
        </TestWrapper>
      ),
    })
    act(() => {
      result.current.sendMessage('直して')
    })
    await waitForStreamComplete('server-thread-1')
    return { slideArtifactChanged, htmlArtifactChanged, markdownArtifactChanged }
  }

  async function send(events: string[]) {
    return (await sendAndWatch(events)).slideArtifactChanged
  }

  /** 書くツールが保存したときの結果 */
  function savedResult(artifactId: string, fields: Record<string, unknown>): string {
    return JSON.stringify({ status: 'saved', artifact_id: artifactId, checkpoint: 2, ...fields })
  }

  beforeEach(() => {
    useChatStore.setState({ threads: new Map() })
  })

  afterEach(() => {
    vi.restoreAllMocks()
  })

  it('スライドのツールの結果を受け取ったときに、書き換えたスライドを知らせる', async () => {
    const slideArtifactChanged = await send(
      toolEvents('edit_slide_artifact', savedResult(SLIDE_ID, { title: '第1週' }))
    )

    expect(slideArtifactChanged).toHaveBeenCalledExactlyOnceWith(SLIDE_ID)
  })

  it('スライドのツールでなかったり、変更しなかったりしたときは知らせない', async () => {
    const notSlides = await send(
      toolEvents('search_materials', JSON.stringify({ artifact_id: SLIDE_ID }))
    )
    useChatStore.setState({ threads: new Map() })
    const refused = await send(
      toolEvents(
        'edit_slide_artifact',
        JSON.stringify({
          status: 'refused',
          reason: 'stale',
          message: '変更していません: 読んだ後に原稿が変わっています。',
        })
      )
    )

    expect(notSlides).not.toHaveBeenCalled()
    expect(refused).not.toHaveBeenCalled()
  })

  it.each([
    [
      'HTML の教材のツールの結果を受け取ったときは、書き換えた HTML の教材を知らせる',
      'html',
      'htmlArtifactChanged',
      'slideArtifactChanged',
    ],
    [
      'テキスト教材のツールの結果を受け取ったときは、書き換えたテキスト教材を知らせる',
      'markdown',
      'markdownArtifactChanged',
      'htmlArtifactChanged',
    ],
  ] as const)('%s', async (_, kind, changed, other) => {
    const watched = await sendAndWatch(
      toolEvents(`edit_${kind}_artifact`, savedResult(ARTIFACT_ID, { kind }))
    )

    expect(watched[changed]).toHaveBeenCalledExactlyOnceWith(ARTIFACT_ID)
    expect(watched[other]).not.toHaveBeenCalled()
  })
})
