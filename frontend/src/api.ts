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

export type DocumentChunk = {
  id: string; chunk_index: number; page_number: number; char_start: number; char_end: number;
  faiss_row: number; embedding_model: string; text: string;
};

export type IndexedDocument = {
  id: string; file_name: string; status: string; sha256: string; file_size: number;
  num_pages: number; chunk_count: number; embedding_model: string; title?: string;
  author?: string; subject?: string; creator?: string; producer?: string; metadata?: any;
  uploaded_by?: string; error?: string; created_at?: string; updated_at?: string;
};

const BASE = import.meta.env.VITE_API_BASE || '';

async function j<T>(path: string, init?: RequestInit): Promise<T> {
  const isForm = typeof FormData !== 'undefined' && init?.body instanceof FormData;
  const headers = new Headers(init?.headers);
  if (!isForm && !headers.has('Content-Type')) headers.set('Content-Type', 'application/json');
  const res = await fetch(`${BASE}${path}`, { ...init, headers });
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
  documents: () => j<{count:number; items:IndexedDocument[]}>('/documents'),
  documentStatus: () => j<any>('/documents/status'),
  document: (id: string) => j<IndexedDocument>(`/documents/${encodeURIComponent(id)}`),
  documentChunks: (id: string, limit=200) => j<{count:number; items:DocumentChunk[]}>(`/documents/${encodeURIComponent(id)}/chunks?limit=${limit}`),
  uploadDocument: (file: File, uploadedBy='') => {
    const form = new FormData();
    form.append('file', file);
    if (uploadedBy) form.append('uploaded_by', uploadedBy);
    return j<{duplicate:boolean; chunks_created:number; document:IndexedDocument}>('/documents/upload', { method:'POST', body: form });
  },
};
