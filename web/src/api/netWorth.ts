// Net Worth page.
import { request } from './request'
import type { NetWorthDTO } from './types'

export const netWorthApi = {
  getNetWorth: () => request<NetWorthDTO>('/api/net-worth'),

  addNetWorthItem: (payload: { kind: 'asset' | 'debt'; name: string; category: string; amount_thb: number; day: string }) =>
    request<NetWorthDTO>('/api/net-worth/items', { method: 'POST', body: JSON.stringify(payload) }),

  addNetWorthGold: (name: string, goldBaht: number) =>
    request<NetWorthDTO>('/api/net-worth/gold', { method: 'POST', body: JSON.stringify({ name, gold_baht: goldBaht }) }),

  setNetWorthGold: (itemId: string, goldBaht: number) =>
    request<NetWorthDTO>(`/api/net-worth/items/${itemId}/gold`, { method: 'PUT', body: JSON.stringify({ gold_baht: goldBaht }) }),

  describeNetWorthItem: (itemId: string, payload: { name: string; category: string }) =>
    request<NetWorthDTO>(`/api/net-worth/items/${itemId}`, { method: 'PUT', body: JSON.stringify(payload) }),

  /** A null day opens the item again. */
  closeNetWorthItem: (itemId: string, day: string | null) =>
    request<NetWorthDTO>(`/api/net-worth/items/${itemId}/closed`, { method: 'PUT', body: JSON.stringify({ closed_on: day }) }),

  deleteNetWorthItem: (itemId: string) => request<NetWorthDTO>(`/api/net-worth/items/${itemId}`, { method: 'DELETE' }),

  setNetWorthAmount: (itemId: string, day: string, amount: number) =>
    request<NetWorthDTO>(`/api/net-worth/items/${itemId}/amounts/${day}`, { method: 'PUT', body: JSON.stringify({ amount_thb: amount }) }),

  removeNetWorthAmount: (itemId: string, day: string) =>
    request<NetWorthDTO>(`/api/net-worth/items/${itemId}/amounts/${day}`, { method: 'DELETE' }),
}
