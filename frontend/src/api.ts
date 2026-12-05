export type Risk = {
  risk_score: number; risk_band: string; fraud_probability?: number; anomaly_score?: number;
  top_reasons?: string[]; label_note?: string;
};

export type Claim = {
  claim_id: string; claim_number: string; policy_number?: string; claimant_id?: string;
  claim_type?: string; claim_date?: string; amount?: number; paid_amount?: number;
  status?: string; vehicle_id?: string; repair_shop?: string; description?: string;
  risk?: Risk | null;
};

const BASE = import.meta.env.VITE_API_BASE || '';

async function j<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, { headers: { 'Content-Type': 'application/json' }, ...init });
  if (!res.ok) {
    const t = await res.text();
    throw new Error(t || `Request failed: ${res.status}`);
  }
  return res.json();
}

export const api = {
  health: () => j<{status:string}>('/health'),
  runSampleEtl: () => j<any>('/ingestion/run-sample', { method: 'POST' }),
  claims: (limit=200) => j<{count:number; items:Claim[]}>(`/api/claims?limit=${limit}`),
  claim: (id: string) => j<any>(`/api/claims/${encodeURIComponent(id)}`),
  predictRisk: (id: string) => j<any>(`/api/claims/${encodeURIComponent(id)}/predict-risk`, { method: 'POST' }),
  trainModel: () => j<any>('/api/ml/train', { method: 'POST' }),
  mlStatus: () => j<any>('/api/ml/status'),
  overview: () => j<any>('/api/analytics/overview'),
  monthly: () => j<any>('/api/analytics/monthly'),
  status: () => j<any>('/api/analytics/status'),
  amounts: () => j<any>('/api/analytics/amounts'),
  network: () => j<any>('/api/network/summary'),
  related: (id: string) => j<any>(`/api/claims/${encodeURIComponent(id)}/related`),
  investigate: (claim_number: string, question: string) => j<any>('/api/investigation/ask', { method: 'POST', body: JSON.stringify({claim_number, question}) }),
};
