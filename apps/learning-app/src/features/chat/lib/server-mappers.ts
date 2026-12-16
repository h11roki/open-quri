import type { components } from '@quri/contracts/types'
import { referenceId, type ContextReference } from '../threadContext'
import type { ChatMessage, Citation } from '../stores/chatStore'
import { mapServerTraceSteps } from '../stores/chatStore'

type ServerChatMessage = components['schemas']['ChatMessage']
type ServerCitation = components['schemas']['Citation']
type ServerContextReference = components['schemas']['ContextReference']

/** 契約に label が無いため識別子を仮の label に当てる。既知の label は呼び出し側で上書きする。 */
export function serverReferenceToStore(ref: ServerContextReference): ContextReference {
  if (ref.type === 'material') {
    return {
      type: ref.type,
      materialId: ref.material_id,
      // 受信時の言語設定で選び直さず、記録されたドキュメント（特定できなければ null）を保つ
      documentId: ref.document_id,
      label: ref.material_id,
    }
  }
  if (ref.type === 'paper') {
    return { type: ref.type, paperId: ref.paper_id, label: ref.paper_id }
  }
  return { type: ref.type, probingResultId: ref.probing_result_id, label: ref.probing_result_id }
}

/** サーバー Citation → ストア Citation。 */
export function serverCitationToStore(c: ServerCitation): Citation {
  return {
    sourceType: c.source_type,
    mediaType: c.media_type,
    title: c.title,
    excerpt: c.excerpt,
    materialId: c.material_id,
    documentType: c.document_type,
    externalUrl: c.external_url,
    pageNumber: c.page_number,
    documentId: c.document_id,
    documentLocale: c.document_locale,
  }
}

/** 再取得で仮 label（UUID）になった参照へ既知 label を戻す。別セッションの初回ロードでは戻らない。 */
export function restoreReferenceLabels(
  messages: ChatMessage[],
  knownLabels: ReadonlyMap<string, string>
): ChatMessage[] {
  if (knownLabels.size === 0) return messages

  return messages.map((message) => {
    if (!message.references?.length) return message
    return {
      ...message,
      references: message.references.map((ref) => {
        const id = referenceId(ref)
        const label = knownLabels.get(id)
        return label ? { ...ref, label } : ref
      }),
    }
  })
}

export function collectKnownReferenceLabels(
  messages: ChatMessage[],
  knownLabels: ReadonlyMap<string, string> = new Map()
): ReadonlyMap<string, string> {
  const nextLabels = new Map(knownLabels)
  for (const message of messages) {
    for (const ref of message.references ?? []) {
      const id = referenceId(ref)
      if (ref.label !== id) nextLabels.set(id, ref.label)
    }
  }
  return nextLabels
}

export function serverMessageToStore(m: ServerChatMessage): ChatMessage {
  return {
    id: m.id,
    role: m.role,
    content: m.content,
    timestamp: new Date(m.sent_at).getTime(),
    feedback: m.feedback,
    sequenceId: m.sequence_id,
    parentSequenceId: m.parent_sequence_id,
    siblingIndex: m.sibling_index,
    siblingCount: m.sibling_count,
    siblingSequenceIds: m.sibling_ids,
    ...(m.references?.length > 0 && { references: m.references.map(serverReferenceToStore) }),
    ...(m.citations?.length > 0 && { citations: m.citations.map(serverCitationToStore) }),
    ...(m.trace_steps?.length && {
      traceSteps: mapServerTraceSteps(m.trace_steps),
    }),
  }
}
