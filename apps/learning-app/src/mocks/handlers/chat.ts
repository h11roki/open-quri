import { http, HttpResponse, delay as mswDelay } from 'msw'
import type { ChatStreamEvent } from '@quri/contracts/sse'
import type { components } from '@quri/contracts/types'
import { getMockResponse } from '../data/sample-responses'

type UpdateThreadRequest = components['schemas']['UpdateThreadRequest']

interface ChatRequestBody {
  message: string
  thread_id: string | null
  parent?: { type: 'root' } | { type: 'sequence'; sequence_id: string }
  request_token: string
  scope?: { type: string; course_slug?: string; lecture_slug?: string; label?: string } | null
  // 契約（context.yaml の ContextReference）に合わせ label は受け取らない
  references?: Array<{
    type: string
    material_id?: string
    document_id?: string | null
    probing_result_id?: string
    paper_id?: string
  }>
}

// --- インメモリ state ---

interface StoredMessage {
  id: string
  role: 'user' | 'assistant'
  content: string
  sequence_id: string
  parent_sequence_id: string | null
  sibling_index?: number | null
  sibling_count?: number | null
  sibling_ids?: string[]
  // 契約（context.yaml の ContextReference）に合わせ label は保存しない
  references: Array<{
    type: string
    material_id?: string
    document_id?: string | null
    probing_result_id?: string
    paper_id?: string
  }>
  trace_steps: []
  citations: Array<{
    source_type: string
    media_type: string
    title: string
    excerpt: string
    material_id: string
    document_type: 'file' | 'link'
    external_url?: string | null
    page_number?: number
    document_id?: string
    document_locale?: string
  }>
  sent_at: string
  feedback: 'good' | 'bad' | null
}

interface StoredSequence {
  id: string
  parent_sequence_id: string | null
  active_child_sequence_id: string | null
  created_at: string
  user_message: StoredMessage
  assistant_message: StoredMessage
}

interface StoredInstructorQuestion {
  id: string
  status: 'open' | 'closed'
  scope: { type: string; course_slug?: string; lecture_slug?: string }
  question_text: string
  answer_text: string | null
  asked_at: string
  answered_at: string | null
  answer_read_at: string | null
}

interface StoredThread {
  id: string
  title: string
  sequences: StoredSequence[]
  created_at: string
  last_message_at: string
  current_leaf_sequence_id: string | null
  scope: { type: string; course_slug?: string; lecture_slug?: string; label?: string } | null
  instructor_questions: StoredInstructorQuestion[]
}

const threads: Map<string, StoredThread> = new Map()

/** 回答の中の図のブロック。split で残すため、全体を 1 つのグループにする。 */
const FIGURE_BLOCK = /(```quri-figure\n[\s\S]*?\n```)/

type PacedEvent = { event: ChatStreamEvent; waitAfter: number }

/** 回答の本文を、送る順のイベントにする。図は本物のサーバーと同じく、見直す間を data-figure で知らせてブロックごと送る。 */
function answerTextEvents(text: string, id: string): PacedEvent[] {
  const chunkSize = 15
  return text.split(FIGURE_BLOCK).flatMap((part): PacedEvent[] =>
    FIGURE_BLOCK.test(part)
      ? [
          { event: { type: 'data-figure', data: { drawing: true } }, waitAfter: 1500 },
          { event: { type: 'data-figure', data: { drawing: false } }, waitAfter: 0 },
          { event: { type: 'text-delta', id, delta: part }, waitAfter: 0 },
        ]
      : Array.from({ length: Math.ceil(part.length / chunkSize) }, (_, i) => ({
          event: { type: 'text-delta', id, delta: part.slice(i * chunkSize, (i + 1) * chunkSize) },
          waitAfter: 50,
        }))
  )
}

/** イベントを 1 つずつ、前のイベントの待ちが終わってから送る。 */
function sendPaced(
  events: PacedEvent[],
  send: (event: ChatStreamEvent) => void,
  wait: (ms: number) => Promise<unknown>
): Promise<void> {
  return events.reduce(async (previous, { event, waitAfter }) => {
    await previous
    send(event)
    if (waitAfter > 0) await wait(waitAfter)
  }, Promise.resolve())
}

function createStreamDelay(): typeof mswDelay {
  if (import.meta.env.MODE !== 'test') return mswDelay
  let yielded = false
  return async () => {
    if (yielded) return
    yielded = true
    // MSWがResponseを呼び出し側へ渡し、完了前のcancelを観測できる機会を1回だけ作る。
    await new Promise((resolve) => setTimeout(resolve, 100))
  }
}

function isScope(value: unknown): value is NonNullable<UpdateThreadRequest['scope']> {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return false
  const scope = value as Record<string, unknown>
  if (scope.type === 'course') return typeof scope.course_slug === 'string'
  return (
    scope.type === 'lecture' &&
    typeof scope.course_slug === 'string' &&
    typeof scope.lecture_slug === 'string'
  )
}

function isUuid(value: string): boolean {
  return /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i.test(value)
}

/** テスト用: インメモリ state をリセット */
export function resetChatState() {
  threads.clear()
}

function generateThreadTitle(content: string): string {
  const maxLen = 30
  if (content.length <= maxLen) return content
  return content.slice(0, maxLen) + '...'
}

function findSequence(thread: StoredThread, sequenceId: string): StoredSequence | undefined {
  return thread.sequences.find((sequence) => sequence.id === sequenceId)
}

function sequenceSiblings(thread: StoredThread, sequence: StoredSequence): StoredSequence[] {
  return thread.sequences
    .filter((candidate) => candidate.parent_sequence_id === sequence.parent_sequence_id)
    .sort((a, b) => {
      const diff = new Date(a.created_at).getTime() - new Date(b.created_at).getTime()
      return diff !== 0 ? diff : a.id.localeCompare(b.id)
    })
}

function withSiblingMetadata(thread: StoredThread, message: StoredMessage): StoredMessage {
  const sequence = findSequence(thread, message.sequence_id)
  if (!sequence) return message
  const siblings = sequenceSiblings(thread, sequence)
  const siblingSequenceIds = siblings.map((sibling) => sibling.id)
  return {
    ...message,
    sibling_index: siblingSequenceIds.indexOf(sequence.id),
    sibling_count: siblingSequenceIds.length,
    sibling_ids: siblingSequenceIds,
  }
}

function resolveActiveLeaf(thread: StoredThread, selectedSequenceId: string): string {
  let current = findSequence(thread, selectedSequenceId)
  if (!current) return selectedSequenceId
  while (current.active_child_sequence_id) {
    const next = findSequence(thread, current.active_child_sequence_id)
    if (!next) break
    current = next
  }
  return current.id
}

function updateActivePathToSequence(thread: StoredThread, selectedSequenceId: string): void {
  let child = findSequence(thread, selectedSequenceId)
  while (child?.parent_sequence_id) {
    const parent = findSequence(thread, child.parent_sequence_id)
    if (!parent) break
    parent.active_child_sequence_id = child.id
    child = parent
  }
}

function activePathMessages(thread: StoredThread): StoredMessage[] {
  if (!thread.current_leaf_sequence_id) return []
  const path: StoredSequence[] = []
  let current = findSequence(thread, thread.current_leaf_sequence_id)
  while (current) {
    path.unshift(current)
    current = current.parent_sequence_id
      ? findSequence(thread, current.parent_sequence_id)
      : undefined
  }
  return path.flatMap((sequence) => [
    withSiblingMetadata(thread, sequence.user_message),
    withSiblingMetadata(thread, sequence.assistant_message),
  ])
}

/** SSE は Vercel AI SDK Data Stream Protocol 準拠で、SSOT は packages/contracts/sse/ */
export const chatHandlers = [
  // スレッド一覧取得
  http.get('/v1/threads', () => {
    const threadList = Array.from(threads.values())
      .sort((a, b) => new Date(b.last_message_at).getTime() - new Date(a.last_message_at).getTime())
      .map((t) => ({
        id: t.id,
        title: t.title,
        message_count: activePathMessages(t).length,
        last_message_at: t.last_message_at,
        created_at: t.created_at,
        scope: t.scope,
      }))

    return HttpResponse.json({ threads: threadList })
  }),

  // スレッド詳細取得
  http.get('/v1/threads/:thread_id', ({ params }) => {
    const thread = threads.get(params.thread_id as string)
    if (!thread) {
      return HttpResponse.json({ detail: 'Thread not found' }, { status: 404 })
    }
    return HttpResponse.json({
      id: thread.id,
      title: thread.title,
      messages: activePathMessages(thread),
      current_leaf_sequence_id: thread.current_leaf_sequence_id,
      scope: thread.scope,
      instructor_questions: thread.instructor_questions,
    })
  }),

  http.patch('/v1/threads/:thread_id', async ({ params, request }) => {
    const threadId = params.thread_id as string
    if (!isUuid(threadId)) {
      return HttpResponse.json({ detail: 'invalid request', error_code: null }, { status: 422 })
    }
    let rawBody: unknown
    try {
      rawBody = await request.json()
    } catch {
      return HttpResponse.json({ detail: 'invalid request', error_code: null }, { status: 422 })
    }
    if (!rawBody || typeof rawBody !== 'object' || Array.isArray(rawBody)) {
      return HttpResponse.json({ detail: 'invalid request', error_code: null }, { status: 422 })
    }
    const keys = Object.keys(rawBody)
    if (keys.length === 0 || keys.some((key) => key !== 'scope' && key !== 'title')) {
      return HttpResponse.json({ detail: 'invalid request', error_code: null }, { status: 422 })
    }
    const body = rawBody as Record<string, unknown>
    let scope: UpdateThreadRequest['scope']
    if ('scope' in body) {
      if (body.scope !== null && !isScope(body.scope)) {
        return HttpResponse.json(
          { detail: 'scope: invalid value', error_code: null },
          { status: 422 }
        )
      }
      scope = body.scope
    }
    let title: string | undefined
    if ('title' in body) {
      if (typeof body.title !== 'string') {
        return HttpResponse.json(
          { detail: 'title: invalid type', error_code: null },
          { status: 422 }
        )
      }
      if (Array.from(body.title).length > 100) {
        return HttpResponse.json(
          { detail: 'title: invalid length', error_code: null },
          { status: 422 }
        )
      }
      title = body.title.trim()
      if (title === '') {
        return HttpResponse.json(
          { detail: 'title: invalid length', error_code: null },
          { status: 422 }
        )
      }
    }
    const thread = threads.get(threadId)
    if (!thread) {
      return HttpResponse.json({ detail: 'Thread not found' }, { status: 404 })
    }
    if ('scope' in body) thread.scope = scope ?? null
    if (title !== undefined) thread.title = title
    return new HttpResponse(null, { status: 204 })
  }),

  // 表示中のバージョン（アクティブパスの末端）を切り替える
  http.put('/v1/threads/:thread_id/sequences/:sequence_id/active', ({ params }) => {
    const thread = threads.get(params.thread_id as string)
    if (!thread) {
      return HttpResponse.json({ detail: 'Thread not found' }, { status: 404 })
    }
    const sequenceId = params.sequence_id as string
    if (!findSequence(thread, sequenceId)) {
      return HttpResponse.json({ detail: 'Sequence not found' }, { status: 404 })
    }
    updateActivePathToSequence(thread, sequenceId)
    thread.current_leaf_sequence_id = resolveActiveLeaf(thread, sequenceId)
    return new HttpResponse(null, { status: 204 })
  }),

  http.post('/v1/threads/:thread_id/instructor-questions', async ({ params, request }) => {
    const thread = threads.get(params.thread_id as string)
    if (!thread) {
      return HttpResponse.json({ detail: 'Thread not found' }, { status: 404 })
    }
    const body = (await request.json()) as { question_text: string }
    if (!body.question_text || body.question_text.trim() === '') {
      return HttpResponse.json({ detail: 'question_text must not be empty' }, { status: 422 })
    }
    if (!thread.scope) {
      return HttpResponse.json({ detail: 'Thread scope is required' }, { status: 409 })
    }
    if (thread.instructor_questions.some((q) => q.status === 'open')) {
      return HttpResponse.json(
        { detail: 'An instructor question is already open' },
        { status: 409 }
      )
    }
    const scope =
      thread.scope.type === 'lecture'
        ? {
            type: 'lecture' as const,
            course_slug: thread.scope.course_slug!,
            lecture_slug: thread.scope.lecture_slug!,
          }
        : { type: 'course' as const, course_slug: thread.scope.course_slug! }
    const question: StoredInstructorQuestion = {
      id: crypto.randomUUID(),
      status: 'open',
      scope,
      question_text: body.question_text,
      answer_text: null,
      asked_at: new Date().toISOString(),
      answered_at: null,
      answer_read_at: null,
    }
    thread.instructor_questions.push(question)
    return HttpResponse.json({ instructor_question: question }, { status: 201 })
  }),

  // 受講生のインボックス: 回答が届いた（closed）自分の質問を横断一覧（新しい順）
  http.get('/v1/users/me/instructor-questions', () => {
    const items = Array.from(threads.values())
      .flatMap((thread) =>
        thread.instructor_questions
          .filter((q) => q.status === 'closed')
          .map((q) => ({
            id: q.id,
            thread_id: thread.id,
            course_slug: q.scope.course_slug ?? '',
            course_title: q.scope.course_slug ?? '',
            lecture_slug: q.scope.lecture_slug ?? null,
            lecture_title: q.scope.lecture_slug ?? null,
            status: q.status,
            question_text: q.question_text,
            answer_text: q.answer_text ?? '',
            asked_at: q.asked_at,
            answered_at: q.answered_at ?? q.asked_at,
            answer_read_at: q.answer_read_at,
          }))
      )
      .sort((a, b) => new Date(b.answered_at).getTime() - new Date(a.answered_at).getTime())
    return HttpResponse.json({ items, next_cursor: null })
  }),

  // 回答の既読化（詳細パネルを開いた時）。回答済みのみ既読化でき、冪等。
  http.post('/v1/users/me/instructor-questions/:instructor_question_id/read', ({ params }) => {
    const located = findInstructorQuestion(params.instructor_question_id as string)
    if (!located) {
      return HttpResponse.json({ detail: 'Instructor question not found' }, { status: 404 })
    }
    if (located.question.status !== 'closed') {
      return HttpResponse.json(
        { detail: 'This instructor question has not been answered yet' },
        { status: 409 }
      )
    }
    if (located.question.answer_read_at === null) {
      located.question.answer_read_at = new Date().toISOString()
    }
    return new HttpResponse(null, { status: 204 })
  }),

  // チャットストリーミング
  http.post('/v1/chat', async ({ request }) => {
    const body = (await request.json()) as ChatRequestBody
    // スレッド生成より前に弾く。生成してから親を探すと 404 になり契約の 400 とずれる
    if (body.thread_id == null && body.parent?.type === 'sequence') {
      return HttpResponse.json(
        { detail: 'parent {type: sequence} requires an existing thread_id' },
        { status: 400 }
      )
    }
    const threadId = body.thread_id ?? crypto.randomUUID()
    const messageId = crypto.randomUUID()
    const textPartId = crypto.randomUUID()
    const now = new Date().toISOString()

    // インメモリ state にスレッド・メッセージを保存
    let thread = threads.get(threadId)
    if (!thread) {
      thread = {
        id: threadId,
        title: generateThreadTitle(body.message),
        sequences: [],
        created_at: now,
        last_message_at: now,
        current_leaf_sequence_id: null,
        scope: body.scope ?? null,
        instructor_questions: [],
      }
      threads.set(threadId, thread)
    }

    // メッセージ内容に基づいてモック回答を取得
    const mockResponse = getMockResponse(body.message)
    const sequenceId = crypto.randomUUID()
    if (body.parent?.type === 'sequence' && !findSequence(thread, body.parent.sequence_id)) {
      return HttpResponse.json({ detail: 'Sequence not found' }, { status: 404 })
    }
    const parentSequenceId =
      body.parent == null
        ? thread.current_leaf_sequence_id
        : body.parent.type === 'sequence'
          ? body.parent.sequence_id
          : null
    const references = body.references ?? []

    // アシスタントメッセージ保存（SSE の messageId と同じ ID を使うことで feedback API と整合）
    const userMessage: StoredMessage = {
      id: crypto.randomUUID(),
      role: 'user',
      content: body.message,
      sequence_id: sequenceId,
      parent_sequence_id: parentSequenceId,
      references,
      trace_steps: [],
      citations: [],
      sent_at: now,
      feedback: null,
    }

    const assistantMessage: StoredMessage = {
      id: messageId,
      role: 'assistant',
      content: mockResponse.response,
      sequence_id: sequenceId,
      parent_sequence_id: parentSequenceId,
      references: [],
      trace_steps: [],
      citations: (mockResponse.citations ?? []).map((c) => ({
        source_type: c.sourceType,
        media_type: c.mediaType,
        title: c.title,
        excerpt: c.excerpt,
        material_id: c.materialId,
        document_type: c.documentType,
        ...(c.externalUrl !== undefined && { external_url: c.externalUrl }),
        ...(c.pageNumber != null && { page_number: c.pageNumber }),
        ...(c.documentId != null && {
          document_id: c.documentId,
          ...(c.documentLocale != null && { document_locale: c.documentLocale }),
        }),
      })),
      sent_at: new Date().toISOString(),
      feedback: null,
    }

    const sequence: StoredSequence = {
      id: sequenceId,
      parent_sequence_id: parentSequenceId,
      active_child_sequence_id: null,
      created_at: now,
      user_message: userMessage,
      assistant_message: assistantMessage,
    }

    // SSEストリーミングレスポンスを構築
    const encoder = new TextEncoder()
    const streamDelay = createStreamDelay()
    let cancelled = false
    const stream = new ReadableStream({
      start(controller) {
        void (async () => {
          const send = (event: ChatStreamEvent) => {
            controller.enqueue(encoder.encode(`data: ${JSON.stringify(event)}\n\n`))
          }

          // メッセージ開始
          send({ type: 'start', messageId })

          // カスタムデータ: threadId + requestToken通知
          send({
            type: 'data-thread',
            data: { threadId: threadId, requestToken: body.request_token },
          })

          // ステップ開始
          send({ type: 'start-step' })

          // テキスト部品開始
          send({ type: 'text-start', id: textPartId })

          // ストリーミングレイテンシをシミュレーション
          await streamDelay(100)

          // テキスト差分（適度なチャンクサイズで）
          await sendPaced(answerTextEvents(mockResponse.response, textPartId), send, streamDelay)

          // テキスト部品終了
          send({ type: 'text-end', id: textPartId })

          // 引用元ドキュメント
          if (mockResponse.citations) {
            for (const c of mockResponse.citations) {
              send({
                type: 'source-document',
                sourceType: c.sourceType,
                mediaType: c.mediaType,
                title: c.title,
                excerpt: c.excerpt,
                materialId: c.materialId,
                documentType: c.documentType,
                ...(c.pageNumber != null && { pageNumber: c.pageNumber }),
                ...(c.externalUrl != null && { externalUrl: c.externalUrl }),
                ...(c.documentId != null && {
                  documentId: c.documentId,
                  ...(c.documentLocale != null && { documentLocale: c.documentLocale }),
                }),
              })
            }
          }

          if (cancelled) return

          // 実APIと同じく、生成完了後にだけ今回の往復とactive leafを保存する。
          thread.sequences.push(sequence)
          if (parentSequenceId) {
            const parent = findSequence(thread, parentSequenceId)
            if (parent) parent.active_child_sequence_id = sequenceId
          }
          thread.current_leaf_sequence_id = sequenceId
          thread.last_message_at = new Date().toISOString()

          // クライアントはこれでスレッド詳細を取り直さずに編集・バージョン切替ができる
          const siblingSequenceIds = sequenceSiblings(thread, sequence).map((s) => s.id)
          send({
            type: 'data-sequence',
            data: {
              sequenceId,
              parentSequenceId,
              siblingIndex: siblingSequenceIds.indexOf(sequenceId),
              siblingCount: siblingSequenceIds.length,
              siblingIds: siblingSequenceIds,
            },
          })

          // ステップ完了
          send({ type: 'finish-step' })

          // メッセージ完了
          send({ type: 'finish', reason: 'stop' })

          // SSE終了シグナル
          controller.enqueue(encoder.encode('data: [DONE]\n\n'))

          controller.close()
        })().catch((error: unknown) => {
          if (!cancelled) controller.error(error)
        })
      },
      cancel() {
        cancelled = true
      },
    })

    return new Response(stream, {
      headers: {
        'Content-Type': 'text/event-stream',
        'Cache-Control': 'no-cache',
        Connection: 'keep-alive',
      },
    })
  }),

  // メッセージフィードバック設定
  http.put('/v1/messages/:message_id/feedback', async ({ params, request }) => {
    const messageId = params.message_id as string
    const located = findMessage(messageId)
    if (!located) {
      return HttpResponse.json({ detail: 'Message not found' }, { status: 404 })
    }
    if (located.message.role !== 'assistant') {
      return HttpResponse.json(
        { detail: 'Feedback can only be set on assistant messages' },
        { status: 400 }
      )
    }
    const body = (await request.json()) as { type?: 'good' | 'bad' }
    if (body.type !== 'good' && body.type !== 'bad') {
      return HttpResponse.json({ detail: 'Invalid feedback type' }, { status: 400 })
    }
    located.message.feedback = body.type
    return new HttpResponse(null, { status: 204 })
  }),

  // メッセージフィードバック解除
  http.delete('/v1/messages/:message_id/feedback', ({ params }) => {
    const messageId = params.message_id as string
    const located = findMessage(messageId)
    if (!located) {
      return HttpResponse.json({ detail: 'Message not found' }, { status: 404 })
    }
    if (located.message.role !== 'assistant') {
      return HttpResponse.json(
        { detail: 'Feedback can only be cleared on assistant messages' },
        { status: 400 }
      )
    }
    located.message.feedback = null
    return new HttpResponse(null, { status: 204 })
  }),
]

function findMessage(messageId: string): { message: StoredMessage } | null {
  for (const thread of threads.values()) {
    for (const sequence of thread.sequences) {
      if (sequence.user_message.id === messageId) return { message: sequence.user_message }
      if (sequence.assistant_message.id === messageId)
        return { message: sequence.assistant_message }
    }
  }
  return null
}

function findInstructorQuestion(questionId: string): { question: StoredInstructorQuestion } | null {
  for (const thread of threads.values()) {
    const question = thread.instructor_questions.find((q) => q.id === questionId)
    if (question) return { question }
  }
  return null
}
