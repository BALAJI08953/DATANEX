export type User = {
  id: number;
  name: string;
  email: string;
  organization: string;
  industry: string;
  role: string;
  created_at: string;
};

export type Dataset = {
  id: string;
  name: string;
  industry: string;
  created_at: string;
  parent_id: string | null;
  description: string;
  collection_name: string | null;
};

export type Profile = {
  dataset: Dataset;
  summary: {
    rows: number;
    columns: number;
    missing: number;
    duplicate_rows: number;
    memory_mb: number;
    completeness: number;
    uniqueness: number;
  };
  columns: Array<{ name: string; type: string; missing: number; distinct: number }>;
  preview: Array<Record<string, unknown>>;
};

export type DocumentField = {
  key: string;
  value: unknown;
  confidence: number;
  status: string;
  source?: { page?: number; bbox?: number[][]; text?: string } | null;
};

export type DocumentRecord = {
  id: string;
  industry: string;
  document_type: string;
  filename: string;
  status: string;
  created_at: string;
  updated_at: string;
  imported_dataset_id: string | null;
  document_identifier: string;
  issues?: Array<{ severity: string; message: string }>;
  extracted: {
    fields?: DocumentField[];
    raw_text?: string;
    lines?: Array<{ text: string; confidence: number; page: number; bbox: number[][] }>;
    pages?: number;
    elapsed_seconds?: number;
    engine?: string;
    error?: string;
  };
};

export type DocumentSchema = {
  label: string;
  description: string;
  fields: Array<{ key: string; label: string; kind: string; required: boolean }>;
};

export type DataQuality = {
  dataset: Dataset;
  quality: { overall: number; completeness: number; uniqueness: number; validity: number; consistency: number; formula: string };
  findings: Array<{ Issue: string; Column: string; "Affected rows": number; Severity: string; Evidence: string; "Suggested action": string }>;
  features: Array<{ name: string; type: string; unique: number; cardinality_percent: number; signals: string[] }>;
  high_correlation_pairs: Array<{ field_a: string; field_b: string; absolute_correlation: number }>;
  correlation_note: string | null;
};

export type ChatMessage = { id?: number; role: "user" | "assistant"; content: string; intent?: string; source?: string; created_at: string; rating?: string | null };
export type ChatConversation = { id: string; dataset_id: string | null; industry: string; title: string; created_at: string; updated_at: string; dataset_name: string | null };
export type ChatContext = { suitability: string; summary: string; supported: string[]; missing: string[]; suggestions: string[] };

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "/api";

async function request<T>(path: string, options: RequestInit = {}): Promise<T> {
  const headers = new Headers(options.headers);
  if (options.body && !(options.body instanceof Blob)) headers.set("Content-Type", "application/json");
  if (["POST", "PUT", "PATCH", "DELETE"].includes(options.method ?? "GET")) {
    headers.set("X-DataNex-Request", "1");
  }
  const response = await fetch(`${API_BASE}${path}`, {
    ...options,
    headers,
    credentials: "include",
  });
  if (!response.ok) {
    let message = "DataNex could not complete that request. Please try again.";
    try {
      const result = (await response.json()) as { detail?: string };
      if (result.detail) message = result.detail;
    } catch {
      // Use the simple fallback when a response does not contain JSON.
    }
    throw new Error(message);
  }
  return (await response.json()) as T;
}

export const api = {
  register: (name: string, email: string, password: string, organization: string, industry: string) =>
    request<{ user: User }>("/auth/register", {
      method: "POST",
      body: JSON.stringify({ name, email, password, organization, industry, role: "Owner" }),
    }),
  login: (email: string, password: string) =>
    request<{ user: User }>("/auth/login", {
      method: "POST",
      body: JSON.stringify({ email, password }),
    }),
  me: () => request<{ user: User }>("/auth/me"),
  logout: () => request<{ ok: boolean }>("/auth/logout", { method: "POST" }),
  datasets: () => request<{ datasets: Dataset[] }>("/datasets"),
  profile: (id: string) => request<Profile>(`/datasets/${encodeURIComponent(id)}/profile`),
  dataQuality: (id: string) => request<DataQuality>(`/datasets/${encodeURIComponent(id)}/data-quality`),
  chatConversations: () => request<{ conversations: ChatConversation[] }>("/chat/conversations"),
  chatContext: (datasetId: string | null) => request<ChatContext>(`/chat/context${datasetId ? `?dataset_id=${encodeURIComponent(datasetId)}` : ""}`),
  chatConversation: (id: string) => request<{ conversation: ChatConversation; messages: ChatMessage[] }>(`/chat/conversations/${encodeURIComponent(id)}`),
  deleteChatConversation: (id: string) => request<{ ok: boolean }>(`/chat/conversations/${encodeURIComponent(id)}`, { method: "DELETE" }),
  askChat: (question: string, datasetId: string | null, conversationId: string | null) =>
    request<{ conversation_id: string; message_id: number; industry: string; answer: string; intent: string; source: string; provider: string; dataset: Dataset | null; created_at: string }>("/chat/answer", {
      method: "POST", body: JSON.stringify({ question, dataset_id: datasetId, conversation_id: conversationId }),
    }),
  chatFeedback: (id: number, rating: "helpful" | "not helpful") =>
    request<{ ok: boolean }>(`/chat/messages/${id}/feedback`, { method: "POST", body: JSON.stringify({ rating }) }),
  upload: (file: File) =>
    request<Profile>("/datasets/upload", {
      method: "POST",
      headers: { "Content-Type": "application/octet-stream", "X-Filename": encodeURIComponent(file.name) },
      body: file,
    }),
  ocrSchemas: (industry: string) =>
    request<{ industry: string; schemas: Record<string, DocumentSchema> }>(`/ocr/schemas?industry=${encodeURIComponent(industry)}`),
  documents: () => request<{ documents: DocumentRecord[] }>("/documents"),
  document: (id: string) => request<{ document: DocumentRecord }>(`/documents/${encodeURIComponent(id)}`),
  extractDocument: (file: File, industry: string, documentType: string) =>
    request<{ document: DocumentRecord }>(`/documents/extract?industry=${encodeURIComponent(industry)}&document_type=${encodeURIComponent(documentType)}`, {
      method: "POST",
      headers: { "Content-Type": "application/octet-stream", "X-Filename": encodeURIComponent(file.name) },
      body: file,
    }),
  documentSource: async (id: string): Promise<Blob> => {
    const response = await fetch(`${API_BASE}/documents/${encodeURIComponent(id)}/source`, { credentials: "include" });
    if (!response.ok) throw new Error("The saved document preview is unavailable.");
    return response.blob();
  },
  retryDocument: (id: string) => request<{ document: DocumentRecord }>(`/documents/${encodeURIComponent(id)}/retry`, { method: "POST", body: "{}" }),
  reviewDocument: (id: string, fields: Array<{ key: string; value: unknown }>, confirm = false) =>
    request<{ document: DocumentRecord; issues: Array<{ severity: string; message: string }> }>(`/documents/${encodeURIComponent(id)}/review`, {
      method: "POST", body: JSON.stringify({ fields, confirm }),
    }),
  rejectDocument: (id: string, fields: Array<{ key: string; value: unknown }>) =>
    request<{ document: DocumentRecord }>(`/documents/${encodeURIComponent(id)}/reject`, { method: "POST", body: JSON.stringify({ fields }) }),
  importDocument: (id: string, parentDatasetId: string | null) =>
    request<{ dataset: Dataset; rows: number; source_rows: number }>(`/documents/${encodeURIComponent(id)}/import`, {
      method: "POST", body: JSON.stringify({ parent_dataset_id: parentDatasetId }),
    }),
};
