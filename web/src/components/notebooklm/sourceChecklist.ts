export const OK_SOURCE_STATUSES: readonly string[] = ['success', 'ready', 'ok']

export interface SourceResultEntry {
  file_name: string
  status: string
}

export interface DocumentFamilyEvaluation {
  matches: SourceResultEntry[]
  isOk: boolean
  partCount: number
  failedStatus?: string
}

export function isSourceResultOk(status: string): boolean {
  return OK_SOURCE_STATUSES.includes(status)
}

/**
 * Evaluate a logical NotebookLM document family across single or `-part-NNN` split files.
 * Marks a family failed if any matching partition failed; falls back to `isCompleted` only
 * when no matching source rows exist in the payload.
 */
export function evaluateDocumentFamily(
  sourceResults: readonly SourceResultEntry[] | undefined,
  prefixes: readonly string[],
  isCompleted: boolean
): DocumentFamilyEvaluation {
  const matches = (sourceResults ?? []).filter((s) =>
    prefixes.some((prefix) => s.file_name.startsWith(prefix))
  )
  const failed = matches.find((s) => !isSourceResultOk(s.status))
  const isOk = matches.length > 0 ? !failed : isCompleted
  return {
    matches,
    isOk,
    partCount: matches.length,
    failedStatus: failed?.status,
  }
}
