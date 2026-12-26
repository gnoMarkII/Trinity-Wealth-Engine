import type { ConfirmedEssenceDTO, SummaryResponseDTO } from '../api/types'

/** Whether the summary on screen is the one confirmed, not a newer interview still under review. */
export function isEssenceConfirmed(confirmed: ConfirmedEssenceDTO | null, summary: SummaryResponseDTO | null): boolean {
  return confirmed !== null && (summary === null || summary.session_id === confirmed.session_id)
}
