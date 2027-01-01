// Investor essence, investment axis and bucket plans.
import { request } from './request'
import type {
  AdvanceQuestionRequestDTO,
  AllocationApplyReceiptDTO,
  AllocationPreviewDTO,
  ApplyBucketPlanRequestDTO,
  AxisDraftDTO,
  BucketPlanDraftDTO,
  ConfirmAxisRequestDTO,
  ConfirmEssenceRequestDTO,
  ConfirmationResponseDTO,
  ConfirmedAxisDTO,
  ConfirmedEssenceDTO,
  FinancialContextDTO,
  InterviewConfigDTO,
  RecordAnswerRequestDTO,
  ReviewClaimRequestDTO,
  SessionResponseDTO,
  StartSessionRequestDTO,
  SummaryResponseDTO,
  UpdateAxisDraftRequestDTO,
  UpdateBucketPlanRequestDTO,
  UpdateFinancialContextRequestDTO,
} from './types'

export const investorApi = {
  getInterviewConfig: () =>
    request<InterviewConfigDTO>('/api/investor/essence/interview-config'),

  startEssenceSession: (payload?: StartSessionRequestDTO) =>
    request<SessionResponseDTO>('/api/investor/essence/sessions', {
      method: 'POST',
      body: JSON.stringify(payload ?? {}),
    }),

  resetPrinciples: (portfolioId?: string) =>
    request<{ ok: boolean; message: string }>(
      portfolioId
        ? `/api/investor/reset-principles?portfolio_id=${encodeURIComponent(portfolioId)}`
        : '/api/investor/reset-principles',
      { method: 'POST' },
    ),

  getCurrentEssenceSession: (scope: string = 'workspace') =>
    request<SessionResponseDTO>(`/api/investor/essence/sessions/current?scope=${encodeURIComponent(scope)}`),

  getEssenceSession: (sessionId: string) =>
    request<SessionResponseDTO>(`/api/investor/essence/sessions/${encodeURIComponent(sessionId)}`),

  recordEssenceAnswer: (sessionId: string, questionId: string, payload: RecordAnswerRequestDTO) =>
    request<SessionResponseDTO>(
      `/api/investor/essence/sessions/${encodeURIComponent(sessionId)}/answers/${encodeURIComponent(questionId)}`,
      {
        method: 'PUT',
        body: JSON.stringify(payload),
      },
    ),

  advanceEssenceQuestion: (sessionId: string, payload?: AdvanceQuestionRequestDTO) =>
    request<SessionResponseDTO>(
      `/api/investor/essence/sessions/${encodeURIComponent(sessionId)}/next-question`,
      {
        method: 'POST',
        body: JSON.stringify(payload ?? {}),
      },
    ),

  summarizeEssence: (sessionId: string, payload?: { expected_revision?: number | null; prompt_version?: string }) =>
    request<SummaryResponseDTO>(
      `/api/investor/essence/sessions/${encodeURIComponent(sessionId)}/summarize`,
      {
        method: 'POST',
        body: JSON.stringify(payload ?? {}),
      },
    ),

  getEssenceSummary: (sessionId: string) =>
    request<SummaryResponseDTO>(`/api/investor/essence/sessions/${encodeURIComponent(sessionId)}/summary`),

  reviewEssenceClaim: (sessionId: string, claimId: string, payload: ReviewClaimRequestDTO) =>
    request<SummaryResponseDTO>(
      `/api/investor/essence/sessions/${encodeURIComponent(sessionId)}/summary/claims/${encodeURIComponent(claimId)}`,
      {
        method: 'PUT',
        body: JSON.stringify(payload),
      },
    ),

  confirmEssence: (sessionId: string, payload: ConfirmEssenceRequestDTO) =>
    request<ConfirmationResponseDTO>(
      `/api/investor/essence/sessions/${encodeURIComponent(sessionId)}/confirm`,
      {
        method: 'POST',
        body: JSON.stringify(payload),
      },
    ),

  getCurrentConfirmedEssence: () =>
    request<ConfirmedEssenceDTO>('/api/investor/essence/current'),

  getFinancialContext: (portfolioId: string) =>
    request<FinancialContextDTO>(`/api/investor/financial-context?portfolio_id=${encodeURIComponent(portfolioId)}`),

  updateFinancialContext: (portfolioId: string, payload: UpdateFinancialContextRequestDTO) =>
    request<FinancialContextDTO>(
      `/api/investor/financial-context?portfolio_id=${encodeURIComponent(portfolioId)}`,
      {
        method: 'PUT',
        body: JSON.stringify(payload),
      },
    ),

  syncFinancialContextFromGoals: (portfolioId: string) =>
    request<FinancialContextDTO>(
      `/api/investor/financial-context/sync-goals?portfolio_id=${encodeURIComponent(portfolioId)}`,
      {
        method: 'POST',
      },
    ),

  createAxisDraft: (portfolioId: string, promptVersion: string = '1.0') =>
    request<AxisDraftDTO>('/api/investor/investment-axis/drafts', {
      method: 'POST',
      body: JSON.stringify({ portfolio_id: portfolioId, prompt_version: promptVersion }),
    }),

  getLatestAxisDraft: (portfolioId: string) =>
    request<AxisDraftDTO | null>(
      `/api/investor/investment-axis/drafts/latest?portfolio_id=${encodeURIComponent(portfolioId)}`,
    ),

  updateAxisDraft: (draftId: string, payload: UpdateAxisDraftRequestDTO) =>
    request<AxisDraftDTO>(
      `/api/investor/investment-axis/drafts/${encodeURIComponent(draftId)}`,
      {
        method: 'PUT',
        body: JSON.stringify(payload),
      },
    ),

  confirmInvestmentAxis: (draftId: string, payload?: ConfirmAxisRequestDTO) =>
    request<ConfirmationResponseDTO>(
      `/api/investor/investment-axis/drafts/${encodeURIComponent(draftId)}/confirm`,
      {
        method: 'POST',
        body: JSON.stringify(payload ?? {}),
      },
    ),

  getCurrentConfirmedAxis: (portfolioId: string) =>
    request<ConfirmedAxisDTO>(`/api/investor/investment-axis/current?portfolio_id=${encodeURIComponent(portfolioId)}`),

  createBucketPlan: (portfolioId: string, promptVersion: string = '1.0') =>
    request<BucketPlanDraftDTO>('/api/investor/bucket-plans', {
      method: 'POST',
      body: JSON.stringify({ portfolio_id: portfolioId, prompt_version: promptVersion }),
    }),

  getLatestBucketPlan: (portfolioId: string) =>
    request<BucketPlanDraftDTO | null>(
      `/api/investor/bucket-plans/latest?portfolio_id=${encodeURIComponent(portfolioId)}`,
    ),

  updateBucketPlan: (draftId: string, payload: UpdateBucketPlanRequestDTO) =>
    request<BucketPlanDraftDTO>(
      `/api/investor/bucket-plans/${encodeURIComponent(draftId)}`,
      {
        method: 'PUT',
        body: JSON.stringify(payload),
      },
    ),

  previewBucketPlan: (draftId: string) =>
    request<AllocationPreviewDTO>(`/api/investor/bucket-plans/${encodeURIComponent(draftId)}/preview`),

  applyBucketPlan: (draftId: string, req?: string | ApplyBucketPlanRequestDTO) => {
    const payload = typeof req === 'string' ? { idempotency_key: req } : req || {}
    return request<AllocationApplyReceiptDTO>(
      `/api/investor/bucket-plans/${encodeURIComponent(draftId)}/apply`,
      {
        method: 'POST',
        body: JSON.stringify(payload),
      },
    )
  },
}
