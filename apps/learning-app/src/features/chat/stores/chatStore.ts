import { create } from 'zustand'
import {
  isAttachableReference,
  referenceId,
  type ScopeRef,
  type ContextReference,
} from '../threadContext'

/** SSE source-document イベントから構築される引用元 */
export interface Citation {
  sourceType: 'material'
  mediaType: string
  title: string
  excerpt: string
  materialId: string
  /** 旧データ復元時の互換のため optional に残している。 */
  documentType?: 'file' | 'link'
  /** LinkDocument の外部 URL。`documentType === 'link'` かつ HTTP(S) URL のときのみ非 null。 */
  externalUrl?: string | null
  pageNumber?: number
  /** 回答が参照した版を指し、表示言語では選び直さない。特定できない旧引用は null、旧サーバーでは undefined。 */
  documentId?: string | null
  /** 引用元のドキュメントの言語コード。documentId が null / 未指定のときは null / 未指定。 */
  documentLocale?: string | null
}

/** search_materials は全例外を捕捉して `'completed'` になるため、`'error'` は持たない。 */
export type ToolStepStatus = 'running' | 'completed'

/** ストリーミング中のツール呼び出しステップ */
export interface ToolStep {
  toolCallId: string
  toolName: string
  status: ToolStepStatus
  input?: Record<string, unknown>
  output?: Record<string, unknown>
}

/** 推論ステップ（DB 復元用） */
export interface ThoughtStep {
  type: 'thought'
  content: string
}

/** ツール呼び出しステップ（DB 復元用） */
export interface ToolCallStep {
  type: 'tool_call'
  toolCallId: string
  toolName: string
  status: ToolStepStatus
  input?: Record<string, unknown>
  output?: Record<string, unknown>
}

/** DB から復元されたトレースステップ（discriminated union） */
export type TraceStepItem = ThoughtStep | ToolCallStep

/** ストリーミング中のトレースの到着順。tool の中身は toolSteps 側が持つ。 */
export type TraceDraftStep =
  | { kind: 'thought'; reasoningId: string; content: string }
  | { kind: 'tool'; toolCallId: string }

/** ストリーミング中の処理ステータス */
export type StreamingPhase = 'reasoning' | 'tool' | 'generating' | 'figure' | null

/** チャット画面に渡すストリーミング状態（phase + 進行中ツールステップ） */
export type StreamingState = {
  phase: StreamingPhase
  toolSteps: ToolStep[]
}

/** サーバーの trace_steps をクライアント型にマッピング */
export function mapServerTraceSteps(
  steps: {
    type?: string
    content?: string
    tool_call_id?: string
    tool_name?: string
    input?: Record<string, unknown>
    output?: Record<string, unknown>
  }[]
): TraceStepItem[] {
  return steps.map((s): TraceStepItem => {
    if (s.type === 'thought') {
      return { type: 'thought', content: s.content ?? '' }
    }
    return {
      type: 'tool_call',
      toolCallId: s.tool_call_id ?? '',
      toolName: s.tool_name ?? '',
      status: 'completed',
      input: s.input,
      output: s.output,
    }
  })
}

// crypto.randomUUID() は Secure Context でのみ利用可能なためフォールバック付き
export function generateId(): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID()
  }
  // フォールバック: Math.random ベースの簡易UUID
  return 'xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx'.replace(/[xy]/g, (c) => {
    const r = (Math.random() * 16) | 0
    const v = c === 'x' ? r : (r & 0x3) | 0x8
    return v.toString(16)
  })
}

/** 表示用メッセージ型（サーバーメッセージ + ストリーミング中メッセージ共通） */
export interface ChatMessage {
  id: string
  role: 'user' | 'assistant'
  content: string
  timestamp: number
  sequenceId?: string | null
  parentSequenceId?: string | null
  siblingIndex?: number | null
  siblingCount?: number | null
  siblingSequenceIds?: string[]
  references?: ContextReference[]
  feedback?: 'good' | 'bad' | null
  bookmarked?: boolean
  citations?: Citation[]
  /** DB から復元されたトレースステップ（スレッド再開時の表示用） */
  traceSteps?: TraceStepItem[]
}

/** 講師への質問。AI チャットとは別チャネルで、本体はタイムラインではなく詳細パネルに出す。 */
export interface InstructorQuestionEntry {
  id: string
  status: 'open' | 'closed'
  questionText: string
  answerText: string | null
  askedAt: number
  answeredAt: number | null
  /** 受講生が回答を確認した時刻（ms）。未読は null。サイドバーの未読ドット判定に使う。 */
  answerReadAt: number | null
}

/** SSE の `data-sequence` と GET /v1/threads/{thread_id} の ChatMessage で同じ意味を持つ。 */
export interface SequenceMetadata {
  sequenceId: string
  parentSequenceId: string | null
  siblingIndex: number
  siblingCount: number
  siblingSequenceIds: string[]
}

/** スレッドごとの状態 */
export interface ThreadEntry {
  status: 'idle' | 'streaming'
  messages: ChatMessage[]
  scope: ScopeRef | null
  references: ContextReference[]
  error: string | null
  /** ストリーミング中の処理フェーズ（idle 時は null） */
  streamingPhase: StreamingPhase
  /** ストリーミング中のツール呼び出しステップ（時系列順） */
  toolSteps: ToolStep[]
  /** ストリーミング中に届いたトレースステップの並び（thought 本文 + tool の位置） */
  traceDraft: TraceDraftStep[]
  currentLeafSequenceId?: string | null
  /** active sequence 更新後の再取得失敗により、表示中の枝がサーバー状態と一致しない。 */
  versionStateIsStale?: boolean
  versionSwitchIsPending?: boolean
  editingMessageId: string | null
  /** 講師への質問（時系列のステータス行と送信可否の導出に使う） */
  instructorQuestions: InstructorQuestionEntry[]
}

interface ChatState {
  // スレッドごとの状態（key = threadId | requestToken）
  threads: Map<string, ThreadEntry>
  setMessages: (key: string, messages: ChatMessage[], currentLeafSequenceId?: string | null) => void
  setThreadStatus: (key: string, status: 'idle' | 'streaming') => void
  confirmThread: (requestToken: string, threadId: string) => void
  appendMessage: (key: string, message: ChatMessage) => void
  startEditing: (key: string, messageId: string) => void
  cancelEditing: (key: string) => void
  applyOptimisticEdit: (key: string, messageId: string, message: ChatMessage) => void
  applySequenceMetadata: (key: string, metadata: SequenceMetadata) => void
  /** feedback API の 404 を避けるため、`messageId` には SSE `start` の UUID を渡す。 */
  startAssistantMessage: (key: string, messageId: string) => string
  appendDelta: (key: string, delta: string) => void
  addCitation: (key: string, citation: Citation) => void
  removeLastEmptyAssistantMessage: (key: string) => void
  /** 指定メッセージのフィードバックを更新する。存在しない場合は no-op。 */
  setMessageFeedback: (key: string, messageId: string, feedback: 'good' | 'bad' | null) => void
  setThreadError: (key: string, error: string | null) => void
  setVersionStateIsStale: (key: string, isStale: boolean) => void
  setVersionSwitchIsPending: (key: string, isPending: boolean) => void
  // サーバーデータからストアをhydrate（1回のsetで完結）
  hydrateThread: (
    key: string,
    messages: ChatMessage[],
    scope: ScopeRef | null,
    instructorQuestions?: InstructorQuestionEntry[],
    currentLeafSequenceId?: string | null
  ) => void
  /** 講師への質問を追加する（送信成功時）。スレッド未登録なら no-op。 */
  addInstructorQuestion: (threadId: string, question: InstructorQuestionEntry) => void

  // requestToken → realThreadId のリダイレクトマップ
  pendingRedirects: Map<string, string>

  // スコープ・参照管理
  setScope: (threadId: string, scope: ScopeRef | null) => void
  addReference: (threadId: string, ref: ContextReference) => void
  removeReference: (threadId: string, refId: string) => void

  // ストリーミングフェーズ・ツールステップ管理
  setStreamingPhase: (key: string, phase: StreamingPhase) => void
  addToolStep: (key: string, step: ToolStep) => void
  updateToolStep: (key: string, toolCallId: string, update: Partial<ToolStep>) => void
  /** 同じ reasoning ブロックの delta は連結する。 */
  appendReasoningDelta: (key: string, reasoningId: string, delta: string) => void
  /** 再取得しなくても再読込後と同じ形で残るよう、到着順のまま最後の assistant メッセージに確定する。 */
  finalizeTraceSteps: (key: string) => void
  /** finish を受けずに終わったストリームの下書きを破棄する（残すと次ターンの finalizeTraceSteps が前ターンの思考を別メッセージへ混入させる）。 */
  discardStreamingTrace: (key: string) => void
}

export const useChatStore = create<ChatState>()((set) => ({
  threads: new Map(),
  pendingRedirects: new Map(),
  setMessages: (key: string, messages: ChatMessage[], currentLeafSequenceId?: string | null) => {
    set((state) => {
      const next = new Map(state.threads)
      const existing = state.threads.get(key)
      next.set(key, {
        status: 'idle',
        messages,
        scope: existing?.scope ?? null,
        references: existing?.references ?? [],
        error: null,
        streamingPhase: null,
        toolSteps: [],
        traceDraft: [],
        currentLeafSequenceId: currentLeafSequenceId ?? existing?.currentLeafSequenceId ?? null,
        versionStateIsStale: existing?.versionStateIsStale ?? false,
        versionSwitchIsPending: existing?.versionSwitchIsPending ?? false,
        editingMessageId: existing?.editingMessageId ?? null,
        instructorQuestions: existing?.instructorQuestions ?? [],
      })
      return { threads: next }
    })
  },

  setThreadStatus: (key: string, status: 'idle' | 'streaming') => {
    set((state) => {
      const entry = state.threads.get(key)
      if (!entry) return state
      const next = new Map(state.threads)
      next.set(key, { ...entry, status })
      return { threads: next }
    })
  },

  confirmThread: (requestToken: string, threadId: string) => {
    set((state) => {
      const entry = state.threads.get(requestToken)
      if (!entry) return state
      const next = new Map(state.threads)
      next.delete(requestToken)
      next.set(threadId, entry)
      // リダイレクトは requestToken と threadId が異なる場合のみ（既存スレッドでは同一）
      const nextRedirects =
        requestToken !== threadId
          ? new Map(state.pendingRedirects).set(requestToken, threadId)
          : state.pendingRedirects
      return {
        threads: next,
        pendingRedirects: nextRedirects,
      }
    })
  },

  appendMessage: (key: string, message: ChatMessage) => {
    set((state) => {
      const entry = state.threads.get(key)
      const messages = entry?.messages ?? []
      const next = new Map(state.threads)
      next.set(key, {
        status: entry?.status ?? 'idle',
        messages: [...messages, message],
        scope: entry?.scope ?? null,
        references: entry?.references ?? [],
        error: entry?.error ?? null,
        streamingPhase: entry?.streamingPhase ?? null,
        toolSteps: entry?.toolSteps ?? [],
        traceDraft: entry?.traceDraft ?? [],
        currentLeafSequenceId: entry?.currentLeafSequenceId ?? null,
        versionStateIsStale: entry?.versionStateIsStale ?? false,
        versionSwitchIsPending: entry?.versionSwitchIsPending ?? false,
        editingMessageId: entry?.editingMessageId ?? null,
        instructorQuestions: entry?.instructorQuestions ?? [],
      })
      return { threads: next }
    })
  },

  startEditing: (key: string, messageId: string) => {
    set((state) => {
      const entry = state.threads.get(key)
      if (!entry) return state
      const next = new Map(state.threads)
      next.set(key, { ...entry, editingMessageId: messageId })
      return { threads: next }
    })
  },

  cancelEditing: (key: string) => {
    set((state) => {
      const entry = state.threads.get(key)
      if (!entry) return state
      const next = new Map(state.threads)
      next.set(key, { ...entry, editingMessageId: null })
      return { threads: next }
    })
  },

  applyOptimisticEdit: (key: string, messageId: string, message: ChatMessage) => {
    set((state) => {
      const entry = state.threads.get(key)
      if (!entry) return state
      const targetIndex = entry.messages.findIndex((m) => m.id === messageId)
      if (targetIndex === -1) return state
      const targetSequenceId = entry.messages[targetIndex].sequenceId
      const removeFrom =
        targetSequenceId == null
          ? targetIndex
          : entry.messages.findIndex((m) => m.sequenceId === targetSequenceId)
      const nextMessages = [...entry.messages.slice(0, removeFrom), message]
      const next = new Map(state.threads)
      next.set(key, {
        ...entry,
        messages: nextMessages,
        error: null,
        streamingPhase: null,
        toolSteps: [],
        traceDraft: [],
        editingMessageId: null,
      })
      return { threads: next }
    })
  },

  applySequenceMetadata: (key: string, metadata: SequenceMetadata) => {
    set((state) => {
      const entry = state.threads.get(key)
      if (!entry) return state
      // data-sequence は今回の 1 往復に対応するため、最後の user 以降にだけ反映する
      let lastUserIndex = -1
      for (let i = entry.messages.length - 1; i >= 0; i--) {
        if (entry.messages[i].role === 'user') {
          lastUserIndex = i
          break
        }
      }
      if (lastUserIndex === -1) return state
      const next = new Map(state.threads)
      next.set(key, {
        ...entry,
        messages: entry.messages.map((message, index) =>
          index < lastUserIndex
            ? message
            : {
                ...message,
                sequenceId: metadata.sequenceId,
                parentSequenceId: metadata.parentSequenceId,
                siblingIndex: metadata.siblingIndex,
                siblingCount: metadata.siblingCount,
                siblingSequenceIds: metadata.siblingSequenceIds,
              }
        ),
        currentLeafSequenceId: metadata.sequenceId,
      })
      return { threads: next }
    })
  },

  startAssistantMessage: (key: string, messageId: string) => {
    // BE の SSE `start.messageId` をそのまま採用する。generateId は呼ばない。
    set((state) => {
      const entry = state.threads.get(key)
      if (!entry) return state
      const next = new Map(state.threads)
      next.set(key, {
        ...entry,
        messages: [
          ...entry.messages,
          {
            id: messageId,
            role: 'assistant' as const,
            content: '',
            timestamp: Date.now(),
          },
        ],
      })
      return { threads: next }
    })
    return messageId
  },

  appendDelta: (key: string, delta: string) => {
    set((state) => {
      const entry = state.threads.get(key)
      if (!entry || entry.messages.length === 0) return state
      const last = entry.messages[entry.messages.length - 1]
      if (last.role !== 'assistant') return state
      const next = new Map(state.threads)
      next.set(key, {
        ...entry,
        messages: [...entry.messages.slice(0, -1), { ...last, content: last.content + delta }],
      })
      return { threads: next }
    })
  },

  addCitation: (key: string, citation: Citation) => {
    set((state) => {
      const entry = state.threads.get(key)
      if (!entry || entry.messages.length === 0) return state
      const last = entry.messages[entry.messages.length - 1]
      if (last.role !== 'assistant') return state
      const next = new Map(state.threads)
      next.set(key, {
        ...entry,
        messages: [
          ...entry.messages.slice(0, -1),
          { ...last, citations: [...(last.citations ?? []), citation] },
        ],
      })
      return { threads: next }
    })
  },

  removeLastEmptyAssistantMessage: (key: string) => {
    set((state) => {
      const entry = state.threads.get(key)
      if (!entry || entry.messages.length === 0) return state
      const last = entry.messages[entry.messages.length - 1]
      if (last.role !== 'assistant' || last.content !== '') return state
      const next = new Map(state.threads)
      next.set(key, {
        ...entry,
        messages: entry.messages.slice(0, -1),
      })
      return { threads: next }
    })
  },

  setMessageFeedback: (key: string, messageId: string, feedback: 'good' | 'bad' | null) => {
    set((state) => {
      const entry = state.threads.get(key)
      if (!entry) return state
      const index = entry.messages.findIndex((m) => m.id === messageId)
      if (index === -1) return state
      const nextMessages = entry.messages.slice()
      nextMessages[index] = { ...nextMessages[index], feedback }
      const next = new Map(state.threads)
      next.set(key, { ...entry, messages: nextMessages })
      return { threads: next }
    })
  },

  setThreadError: (key: string, error: string | null) => {
    set((state) => {
      const entry = state.threads.get(key)
      if (!entry) return state
      const next = new Map(state.threads)
      next.set(key, { ...entry, error })
      return { threads: next }
    })
  },

  setVersionStateIsStale: (key: string, isStale: boolean) => {
    set((state) => {
      const entry = state.threads.get(key)
      if (!entry) return state
      const next = new Map(state.threads)
      next.set(key, { ...entry, versionStateIsStale: isStale })
      return { threads: next }
    })
  },

  setVersionSwitchIsPending: (key: string, isPending: boolean) => {
    set((state) => {
      const entry = state.threads.get(key)
      if (!entry) return state
      const next = new Map(state.threads)
      next.set(key, { ...entry, versionSwitchIsPending: isPending })
      return { threads: next }
    })
  },

  hydrateThread: (
    key: string,
    messages: ChatMessage[],
    scope: ScopeRef | null,
    instructorQuestions: InstructorQuestionEntry[] = [],
    currentLeafSequenceId: string | null = null
  ) => {
    set((state) => {
      // 既にストアにあれば何もしない（二重hydrate防止）
      if (state.threads.has(key)) return state
      const next = new Map(state.threads)
      next.set(key, {
        status: 'idle',
        messages,
        scope,
        references: [],
        error: null,
        streamingPhase: null,
        toolSteps: [],
        traceDraft: [],
        currentLeafSequenceId,
        versionStateIsStale: false,
        versionSwitchIsPending: false,
        editingMessageId: null,
        instructorQuestions,
      })
      return { threads: next }
    })
  },

  addInstructorQuestion: (threadId: string, question: InstructorQuestionEntry) => {
    set((state) => {
      const entry = state.threads.get(threadId)
      if (!entry) return state
      const next = new Map(state.threads)
      next.set(threadId, {
        ...entry,
        instructorQuestions: [...entry.instructorQuestions, question],
      })
      return { threads: next }
    })
  },

  setScope: (threadId: string, scope: ScopeRef | null) => {
    set((state) => {
      const entry = state.threads.get(threadId)
      if (!entry) return state
      const next = new Map(state.threads)
      next.set(threadId, { ...entry, scope })
      return { threads: next }
    })
  },

  addReference: (threadId: string, ref: ContextReference) => {
    set((state) => {
      const entry = state.threads.get(threadId)
      if (!entry || !isAttachableReference(ref)) return state
      const next = new Map(state.threads)
      next.set(threadId, { ...entry, references: [...entry.references, ref] })
      return { threads: next }
    })
  },

  removeReference: (threadId: string, refId: string) => {
    set((state) => {
      const entry = state.threads.get(threadId)
      if (!entry) return state
      const next = new Map(state.threads)
      next.set(threadId, {
        ...entry,
        references: entry.references.filter((ref) => referenceId(ref) !== refId),
      })
      return { threads: next }
    })
  },

  setStreamingPhase: (key: string, phase: StreamingPhase) => {
    set((state) => {
      const entry = state.threads.get(key)
      if (!entry) return state
      const next = new Map(state.threads)
      next.set(key, { ...entry, streamingPhase: phase })
      return { threads: next }
    })
  },

  addToolStep: (key: string, step: ToolStep) => {
    set((state) => {
      const entry = state.threads.get(key)
      if (!entry) return state
      const next = new Map(state.threads)
      next.set(key, {
        ...entry,
        toolSteps: [...entry.toolSteps, step],
        traceDraft: [...entry.traceDraft, { kind: 'tool', toolCallId: step.toolCallId }],
      })
      return { threads: next }
    })
  },

  updateToolStep: (key: string, toolCallId: string, update: Partial<ToolStep>) => {
    set((state) => {
      const entry = state.threads.get(key)
      if (!entry) return state
      const next = new Map(state.threads)
      next.set(key, {
        ...entry,
        toolSteps: entry.toolSteps.map((s) =>
          s.toolCallId === toolCallId ? { ...s, ...update } : s
        ),
      })
      return { threads: next }
    })
  },

  appendReasoningDelta: (key: string, reasoningId: string, delta: string) => {
    set((state) => {
      const entry = state.threads.get(key)
      if (!entry) return state
      const lastDraft = entry.traceDraft[entry.traceDraft.length - 1]
      // 同一ブロックの delta は連続して届くため、末尾が同じ reasoningId なら連結する
      const traceDraft =
        lastDraft?.kind === 'thought' && lastDraft.reasoningId === reasoningId
          ? [...entry.traceDraft.slice(0, -1), { ...lastDraft, content: lastDraft.content + delta }]
          : [...entry.traceDraft, { kind: 'thought' as const, reasoningId, content: delta }]
      const next = new Map(state.threads)
      next.set(key, { ...entry, traceDraft })
      return { threads: next }
    })
  },

  finalizeTraceSteps: (key: string) => {
    set((state) => {
      const entry = state.threads.get(key)
      if (!entry) return state
      // 到着順のままなので、GET /v1/threads/{id} が返す trace_steps と一致する
      let messages = entry.messages
      if (entry.traceDraft.length > 0) {
        const lastIdx = entry.messages.length - 1
        const last = lastIdx >= 0 ? entry.messages[lastIdx] : undefined
        if (last && last.role === 'assistant') {
          const newSteps = entry.traceDraft.flatMap((draft): TraceStepItem[] => {
            if (draft.kind === 'thought') {
              return [{ type: 'thought', content: draft.content }]
            }
            const tool = entry.toolSteps.find((s) => s.toolCallId === draft.toolCallId)
            if (!tool) return []
            return [
              {
                type: 'tool_call',
                toolCallId: tool.toolCallId,
                toolName: tool.toolName,
                status: tool.status,
                input: tool.input,
                output: tool.output,
              },
            ]
          })
          messages = [
            ...entry.messages.slice(0, -1),
            { ...last, traceSteps: [...(last.traceSteps ?? []), ...newSteps] },
          ]
        }
      }
      const next = new Map(state.threads)
      next.set(key, { ...entry, messages, toolSteps: [], traceDraft: [], streamingPhase: null })
      return { threads: next }
    })
  },

  discardStreamingTrace: (key: string) => {
    set((state) => {
      const entry = state.threads.get(key)
      if (!entry) return state
      // 正常完了後は finalizeTraceSteps がリセット済み。無駄な再レンダーを避けて no-op にする
      if (
        entry.toolSteps.length === 0 &&
        entry.traceDraft.length === 0 &&
        entry.streamingPhase === null
      ) {
        return state
      }
      const next = new Map(state.threads)
      next.set(key, { ...entry, toolSteps: [], traceDraft: [], streamingPhase: null })
      return { threads: next }
    })
  },
}))
