import type { PromptInputContextItem } from '@/components/ui/prompt-input'

/** スコープ — スレッドの主軸コンテキスト（ScopePopover で選択） */
export type ScopeRef =
  | { type: 'course'; courseSlug: string; label: string }
  | { type: 'lecture'; courseSlug: string; lectureSlug: string; label: string }

/** コンテキスト参照 — メッセージに添付する補助コンテキスト（ContextPicker で選択） */
export type ContextReference =
  | {
      type: 'material'
      materialId: string
      /** 添付時に表示していた版で、言語設定では選び直さない。旧サーバーでは undefined、特定できなかった参照は null */
      documentId?: string | null
      label: string
    }
  | { type: 'probing_result'; probingResultId: string; label: string }
  | { type: 'paper'; paperId: string; label: string }

export function referenceId(ref: ContextReference): string {
  switch (ref.type) {
    case 'material':
      return ref.materialId
    case 'probing_result':
      return ref.probingResultId
    case 'paper':
      return ref.paperId
  }
}

/** 固定先のない教材参照は、送れば別の版に選び直されるか 422 になり、省けば表示と送信が食い違うので添付させない */
export function isAttachableReference(ref: ContextReference): boolean {
  return ref.type !== 'material' || ref.documentId !== null
}

/** 選んだ時点で表示していた版に固定する。送信時に引き直すと、言語設定の変更で別の版に付け替わる */
export function toMaterialReference(item: PromptInputContextItem): ContextReference {
  return {
    type: 'material',
    materialId: item.id,
    ...(item.documentId != null && { documentId: item.documentId }),
    label: item.title,
  }
}

/** ContextReference → PromptInputContextItem */
export function toContextItem(ref: ContextReference): PromptInputContextItem {
  return { id: referenceId(ref), title: ref.label }
}
