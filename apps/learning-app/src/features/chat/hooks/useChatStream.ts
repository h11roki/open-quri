// SSE イベントスキーマの SSOT は packages/contracts/sse/
import { useCallback, useRef } from 'react'
import { useQueryClient } from '@tanstack/react-query'
import type { ChatStreamEvent } from '@quri/contracts/sse'
import type { components } from '@quri/contracts/types'
import { useClient } from '@/lib/api-context'
import { usePlatform } from '@/lib/platform'
import { isAttachableReference, type ScopeRef, type ContextReference } from '../threadContext'
import { t } from '@/i18n/messages'
import { useLocaleStore } from '@/stores/localeStore'
import { generateId, useChatStore, type ChatMessage } from '../stores/chatStore'
import { ARTIFACTS, writtenArtifactOf } from '../components/tool-artifact'
import {
  collectKnownReferenceLabels,
  restoreReferenceLabels,
  serverMessageToStore,
} from '../lib/server-mappers'
import {
  formatWeeklyUsageLimitResetTime,
  nextWeeklyUsageLimitResetAt,
} from '../utils/weeklyUsageLimitReset'

export function useChatStream(trackingThreadId?: string) {
  const client = useClient()
  const queryClient = useQueryClient()
  const abortRef = useRef<AbortController | null>(null)
  const platform = usePlatform()

  // スレッドの状態から導出
  const threadEntry = useChatStore((state) =>
    trackingThreadId ? state.threads.get(trackingThreadId) : undefined
  )
  const threadStatus = threadEntry?.status ?? 'idle'
  const error = threadEntry?.error ?? null

  // ScopeRef の camelCase フィールドを snake_case に変換
  const serializeScope = (scope: ScopeRef) => {
    if (scope.type === 'course') {
      return { type: scope.type, course_slug: scope.courseSlug, label: scope.label }
    }
    return {
      type: scope.type,
      course_slug: scope.courseSlug,
      lecture_slug: scope.lectureSlug,
      label: scope.label,
    }
  }

  // label はクライアント表示用で契約に無いため送らない
  const serializeReference = (ref: ContextReference) => {
    if (ref.type === 'material') {
      return {
        type: ref.type,
        material_id: ref.materialId,
        // ドキュメントを指定するか省略する。null は応答でだけ現れる値で、リクエストでは使えない
        ...(ref.documentId != null && { document_id: ref.documentId }),
      }
    }
    if (ref.type === 'paper') {
      return { type: ref.type, paper_id: ref.paperId }
    }
    return { type: ref.type, probing_result_id: ref.probingResultId }
  }

  /** 未ロードのスレッドを開くときの hydrate 用。送信したターンのメタデータは `data-sequence` で付く。 */
  const loadThreadMessages = useCallback(
    async (threadId: string): Promise<void> => {
      const { data, error } = await client.GET('/v1/threads/{thread_id}', {
        params: { path: { thread_id: threadId } },
      })
      // openapi-fetch は 404/500 で throw しない。取得できなければサーバー由来の描画にフォールバックする
      if (error || !data) return
      // 契約に label が無いため、再取得で仮 label（UUID）になった参照へ既知 label を復元する
      const previousMessages = useChatStore.getState().threads.get(threadId)?.messages ?? []
      const messages = restoreReferenceLabels(
        data.messages.map(serverMessageToStore),
        collectKnownReferenceLabels(previousMessages)
      )
      useChatStore.getState().setMessages(threadId, messages, data.current_leaf_sequence_id ?? null)
    },
    [client]
  )

  /** SSEストリーミングをバックグラウンドで実行する内部関数 */
  const streamInBackground = useCallback(
    async (
      currentKey: string,
      body: Record<string, unknown>,
      controller: AbortController,
      onThreadConfirmed?: (realThreadId: string) => void,
      // 編集送信時のみ非 null。保存前に失敗したとき置換前の枝へ戻すために使う
      editRollback?: {
        messages: ChatMessage[]
        currentLeafSequenceId: string | null
        editMessageId: string
      } | null
    ) => {
      // data-sequence 受信後はサーバー保存済みなので、後続のエラーでは編集の楽観置換を戻さない
      let shouldRollbackEdit = false
      let receivedSequenceMetadata = false
      let saveResultIsKnownUnsaved = false
      try {
        const { response, error } = await client.POST('/v1/chat', {
          // eslint-disable-next-line @typescript-eslint/no-explicit-any -- 空の references を省略する body は生成型（references 必須）に合わない
          body: body as any,
          parseAs: 'stream',
          signal: controller.signal,
        })

        if (!response.ok) {
          saveResultIsKnownUnsaved = response.status >= 400 && response.status < 500
          // openapi-fetch は parseAs に関わらず非 ok 応答のボディを読み切って `error` に積む
          const errorBody = error as components['schemas']['ErrorResponse'] | undefined
          if (errorBody?.error_code === 'weekly_usage_limit_exceeded') {
            const resetTime = formatWeeklyUsageLimitResetTime(
              nextWeeklyUsageLimitResetAt(new Date()),
              useLocaleStore.getState().locale
            )
            throw new Error(t('chat_send_weekly_usage_limit_exceeded', { resetTime }))
          }
          throw new Error(`Chat API error: ${response.status}`)
        }

        const reader = response.body?.getReader()
        if (!reader) throw new Error('No response body')

        try {
          const decoder = new TextDecoder()
          let buffer = ''
          let key = currentKey
          // feedback API の 404 を避けるため、`start` の messageId を assistant メッセージの id にする
          let pendingAssistantMessageId: string | null = null
          let receivedError = false
          let receivedFinish = false

          while (true) {
            const { done, value } = await reader.read()
            if (done) break

            buffer += decoder.decode(value, { stream: true })

            // SSE行分割: "data: <json>\n\n"
            const lines = buffer.split('\n\n')
            buffer = lines.pop() ?? ''

            for (const line of lines) {
              if (!line.startsWith('data: ')) continue
              const payload = line.slice(6)
              if (payload === '[DONE]') continue

              try {
                const event = JSON.parse(payload) as ChatStreamEvent
                const store = useChatStore.getState()

                // BE の fallback パスで data-thread が来ないと、key は requestToken のまま残る
                if (event.type === 'start') {
                  pendingAssistantMessageId = event.messageId
                } else if (event.type === 'data-thread') {
                  store.confirmThread(key, event.data.threadId)
                  key = event.data.threadId
                  // catch/finally が実スレッド側を操作できるよう即時同期
                  currentKey = key
                  onThreadConfirmed?.(event.data.threadId)
                } else if (event.type === 'data-sequence') {
                  receivedSequenceMetadata = true
                  // スレッド詳細を再取得せずに送信直後の編集・バージョン切替を可能にする
                  store.applySequenceMetadata(key, {
                    sequenceId: event.data.sequenceId,
                    parentSequenceId: event.data.parentSequenceId,
                    siblingIndex: event.data.siblingIndex,
                    siblingCount: event.data.siblingCount,
                    siblingSequenceIds: event.data.siblingIds,
                  })
                } else if (event.type === 'start-step') {
                  // reasoning を出さないモデルでも、後続イベントまで「考え中...」を出しておく
                  store.setStreamingPhase(key, 'reasoning')
                } else if (event.type === 'reasoning-start') {
                  store.setStreamingPhase(key, 'reasoning')
                } else if (event.type === 'reasoning-delta') {
                  // 完了時に traceSteps へ確定し、送信直後の表示を再取得後の trace_steps とそろえる
                  store.appendReasoningDelta(key, event.id, event.delta)
                } else if (event.type === 'reasoning-end') {
                  store.setStreamingPhase(key, null)
                } else if (event.type === 'tool-input-start') {
                  store.setStreamingPhase(key, 'tool')
                  store.addToolStep(key, {
                    toolCallId: event.toolCallId,
                    toolName: event.toolName,
                    status: 'running',
                  })
                } else if (event.type === 'tool-input-available') {
                  store.updateToolStep(key, event.toolCallId, {
                    input: event.input,
                  })
                } else if (event.type === 'tool-output-available') {
                  store.updateToolStep(key, event.toolCallId, {
                    status: 'completed',
                    output: event.output,
                  })
                  const step = useChatStore
                    .getState()
                    .threads.get(key)
                    ?.toolSteps.find((s) => s.toolCallId === event.toolCallId)
                  const written = step ? writtenArtifactOf(step) : null
                  if (written) platform[ARTIFACTS[written.artifact].changed]?.(written.id)
                  store.setStreamingPhase(key, null)
                } else if (event.type === 'text-start') {
                  if (pendingAssistantMessageId === null) {
                    // messageId 無しではフィードバックが 404 になるため追加せず、無反応にせずエラーを出す
                    console.error(
                      '[SSE protocol] text-start received without preceding start event'
                    )
                    store.setThreadError(key, t('chat_stream_unexpected_error'))
                    shouldRollbackEdit = true
                    continue
                  }
                  store.setStreamingPhase(key, 'generating')
                  store.startAssistantMessage(key, pendingAssistantMessageId)
                } else if (event.type === 'text-delta') {
                  store.appendDelta(key, event.delta)
                } else if (event.type === 'data-figure') {
                  // 図を見直し終えるまでサーバーは本文を止めるので、その間を図の表示にする
                  store.setStreamingPhase(key, event.data.drawing ? 'figure' : 'generating')
                } else if (event.type === 'error') {
                  receivedError = true
                  // エラー時は text-start で追加された空の assistant メッセージを除去
                  store.removeLastEmptyAssistantMessage(key)
                  const message =
                    event.errorCode === 'generation_failed'
                      ? t('chat_stream_generation_error')
                      : event.errorCode === 'usage_limit_exceeded'
                        ? t('chat_stream_usage_limit_exceeded')
                        : event.errorCode === 'weekly_usage_limit_exceeded'
                          ? t('chat_stream_weekly_usage_limit_exceeded', {
                              resetTime: formatWeeklyUsageLimitResetTime(
                                nextWeeklyUsageLimitResetAt(new Date()),
                                useLocaleStore.getState().locale
                              ),
                            })
                          : event.errorCode === 'save_result_unconfirmed'
                            ? t('chat_stream_save_result_unconfirmed')
                            : t('chat_stream_unexpected_error')
                  console.error(`[SSE error] code=${event.errorCode} text=${event.errorText}`)
                  store.setThreadError(key, message)
                  if (event.errorCode === 'save_result_unconfirmed') {
                    store.setVersionStateIsStale(key, true)
                  }
                  shouldRollbackEdit = !receivedSequenceMetadata
                } else if (event.type === 'source-document') {
                  store.addCitation(key, {
                    sourceType: event.sourceType,
                    mediaType: event.mediaType,
                    title: event.title,
                    excerpt: event.excerpt,
                    materialId: event.materialId,
                    documentType: event.documentType,
                    externalUrl: event.externalUrl ?? null,
                    pageNumber: event.pageNumber,
                    documentId: event.documentId,
                    documentLocale: event.documentLocale,
                  })
                } else if (event.type === 'finish') {
                  receivedFinish = true
                  if (event.reason === 'stop' && !receivedSequenceMetadata) {
                    console.error('[SSE protocol] successful finish received without data-sequence')
                    store.setVersionStateIsStale(key, true)
                    if (!store.threads.get(key)?.error) {
                      store.setThreadError(key, t('chat_stream_save_result_unconfirmed'))
                    }
                  }
                  store.finalizeTraceSteps(key)
                }
              } catch (e) {
                console.error('SSE JSON パース失敗:', e)
              }
            }
          }
          if (!receivedFinish && !controller.signal.aborted) {
            console.error('[SSE protocol] stream ended without finish event')
            if (!receivedError) {
              const store = useChatStore.getState()
              if (!receivedSequenceMetadata) {
                store.setVersionStateIsStale(key, true)
                store.setThreadError(key, t('chat_stream_save_result_unconfirmed'))
              } else {
                store.setThreadError(key, t('chat_stream_unexpected_error'))
              }
            }
            shouldRollbackEdit = !receivedSequenceMetadata
          }
        } finally {
          reader.cancel().catch(() => {})
        }
      } catch (err) {
        if (err instanceof DOMException && err.name === 'AbortError') {
          shouldRollbackEdit = !receivedSequenceMetadata
          if (!receivedSequenceMetadata) {
            const store = useChatStore.getState()
            store.setVersionStateIsStale(currentKey, true)
            store.setThreadError(currentKey, t('chat_stream_save_result_unconfirmed'))
          }
        } else {
          const message = err instanceof Error ? err.message : String(err)
          const store = useChatStore.getState()
          if (!receivedSequenceMetadata && !saveResultIsKnownUnsaved) {
            store.setVersionStateIsStale(currentKey, true)
            store.setThreadError(currentKey, t('chat_stream_save_result_unconfirmed'))
          } else {
            store.setThreadError(currentKey, message)
          }
          shouldRollbackEdit = !receivedSequenceMetadata
        }
      } finally {
        useChatStore.getState().discardStreamingTrace(currentKey)
        useChatStore.getState().setThreadStatus(currentKey, 'idle')
        abortRef.current = null

        // スレッド一覧をinvalidate
        await queryClient.invalidateQueries({ queryKey: ['get', '/v1/threads'] })

        // サーバーに新 sequence が無いので枝を戻す。setMessages が error を消すため退避して再設定する
        if (editRollback && shouldRollbackEdit) {
          const rollbackError = useChatStore.getState().threads.get(currentKey)?.error ?? null
          useChatStore
            .getState()
            .setMessages(currentKey, editRollback.messages, editRollback.currentLeafSequenceId)
          if (rollbackError) useChatStore.getState().setThreadError(currentKey, rollbackError)
          // 編集文を失わないよう、復元した枝で編集モードを開き直して下書きを再表示する
          useChatStore.getState().startEditing(currentKey, editRollback.editMessageId)
        }
      }
    },
    [client, queryClient, platform]
  )

  /** requestToken を即座に返し、SSE ストリーミングはバックグラウンドで実行する。 */
  const sendMessage = useCallback(
    (
      text: string,
      options?: {
        threadId?: string
        scope?: ScopeRef | null
        references?: ContextReference[]
        parent?: components['schemas']['Parent']
        editMessageId?: string
        onThreadConfirmed?: (realThreadId: string) => void
      }
    ): string => {
      const requestToken = generateId()
      const store = useChatStore.getState()

      // 再送信を許すと appendDelta が直前の楽観メッセージを壊し、先行ストリームも中断できなくなる
      if (
        options?.threadId != null &&
        (store.threads.get(options.threadId)?.status === 'streaming' ||
          store.threads.get(options.threadId)?.versionStateIsStale === true)
      ) {
        return requestToken
      }

      // 固定先を特定できない参照（利用不可）は、メッセージ・添付状態・送信ボディのどれにも含めない
      const references = options?.references?.filter(isAttachableReference)

      const userMessage = {
        id: generateId(),
        role: 'user' as const,
        content: text,
        timestamp: Date.now(),
        ...(references != null &&
          references.length > 0 && {
            references,
          }),
      }

      // threadId 指定 → 既存スレッドに送信、未指定 → 新規スレッド作成
      const resolvedThreadId = options?.threadId ?? null
      const isExistingThread = resolvedThreadId !== null && store.threads.has(resolvedThreadId)

      let currentKey: string
      // 編集送信時のみ、置換前の枝をスナップショットしてエラー時のロールバックに使う。
      let editRollback: {
        messages: ChatMessage[]
        currentLeafSequenceId: string | null
        editMessageId: string
      } | null = null

      if (isExistingThread) {
        currentKey = resolvedThreadId!
        if (options?.editMessageId) {
          // zustand は不変更新なので、置換前の参照をそのままスナップショットにできる
          const editEntry = store.threads.get(currentKey)
          if (editEntry) {
            editRollback = {
              messages: editEntry.messages,
              currentLeafSequenceId: editEntry.currentLeafSequenceId ?? null,
              editMessageId: options.editMessageId,
            }
          }
          store.applyOptimisticEdit(currentKey, options.editMessageId, userMessage)
        } else {
          store.appendMessage(currentKey, userMessage)
        }
      } else {
        currentKey = requestToken
        store.setMessages(currentKey, [userMessage])
        if (options?.scope != null) {
          store.setScope(currentKey, options.scope)
        }
        if (references != null) {
          for (const ref of references) {
            store.addReference(currentKey, ref)
          }
        }
      }

      const controller = new AbortController()
      abortRef.current = controller
      useChatStore.getState().setThreadError(currentKey, null)
      useChatStore.getState().setThreadStatus(currentKey, 'streaming')

      const body = {
        thread_id: isExistingThread ? resolvedThreadId : undefined,
        ...(options?.parent != null && { parent: options.parent }),
        message: text,
        request_token: requestToken,
        // 既存スレッドにはスコープを送らない（400エラー回避）
        ...(!isExistingThread &&
          options?.scope != null && { scope: serializeScope(options.scope) }),
        ...(references != null &&
          references.length > 0 && {
            references: references.map(serializeReference),
          }),
      }

      // SSE ストリーミングをバックグラウンドで開始（await しない）
      streamInBackground(currentKey, body, controller, options?.onThreadConfirmed, editRollback)

      return requestToken
    },
    [streamInBackground]
  )

  const stop = useCallback(() => {
    abortRef.current?.abort()
  }, [])

  /** 既存スレッドを選択し、未ロードならサーバーから取得してhydrateする */
  const selectThread = useCallback(
    async (threadId: string) => {
      if (!useChatStore.getState().threads.has(threadId)) {
        await loadThreadMessages(threadId)
      }
    },
    [loadThreadMessages]
  )

  return {
    error,
    sendMessage,
    stop,
    selectThread,
    isLoading: threadStatus === 'streaming',
  }
}
