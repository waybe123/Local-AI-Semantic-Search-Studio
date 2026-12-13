export type NavPage =
  | "dashboard"
  | "collections"
  | "models"
  | "image-search"
  | "similar-search"
  | "doc-search"
  | "duplicates"
  | "explorer"
  | "monitor"
  | "evaluation"
  | "reports"
  | "settings";

async function req<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = body.detail || JSON.stringify(body);
    } catch {
      // ignore
    }
    throw new Error(detail || `Request failed (${res.status})`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  getDashboard: () => req<any>("/api/dashboard"),
  getHardware: () => req<any>("/api/hardware"),
  getSettings: () => req<any>("/api/settings"),
  updateSettings: (body: any) =>
    req<any>("/api/settings", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  applyProfile: (profile: string) =>
    req<any>("/api/settings/profile", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ profile }),
    }),

  listModels: () => req<any[]>("/api/models"),
  downloadModel: (id: string) => req<any>(`/api/models/${id}/download`, { method: "POST" }),
  getDownloadStatus: (id: string) => req<any>(`/api/models/${id}/download-status`),
  verifyModel: (id: string) => req<any>(`/api/models/${id}/verify`, { method: "POST" }),
  importModel: (body: any) =>
    req<any>("/api/models/import", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  removeModel: (id: string) => req<any>(`/api/models/${id}`, { method: "DELETE" }),

  listCollections: () => req<any[]>("/api/collections"),
  getCollection: (id: string) => req<any>(`/api/collections/${id}`),
  createCollection: (body: any) =>
    req<any>("/api/collections", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  updateCollectionModels: (id: string, body: any) =>
    req<any>(`/api/collections/${id}/models`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  addSource: (id: string, source_path: string, source_type: "folder" | "file") =>
    req<any>(`/api/collections/${id}/sources`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ source_path, source_type }),
    }),
  removeSource: (id: string, sourceId: string) =>
    req<any>(`/api/collections/${id}/sources/${sourceId}`, { method: "DELETE" }),
  removeIndexedFile: (id: string, fileId: string) =>
    req<any>(`/api/collections/${id}/files/${fileId}`, { method: "DELETE" }),
  deleteCollection: (id: string) => req<any>(`/api/collections/${id}`, { method: "DELETE" }),
  validateCollection: (id: string) =>
    req<any>(`/api/collections/${id}/validate`, { method: "POST" }),

  startIndexing: (id: string, mode: "incremental" | "reindex" | "retry_failed" = "incremental") =>
    req<any>(`/api/collections/${id}/index`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode }),
    }),
  cancelIndexing: (id: string) => req<any>(`/api/collections/${id}/index/cancel`, { method: "POST" }),
  getIndexProgress: (id: string) => req<any>(`/api/collections/${id}/index/progress`),
  listJobs: (collectionId?: string) =>
    req<any[]>(collectionId ? `/api/jobs?collection_id=${collectionId}` : "/api/jobs"),

  setupSampleCollection: () => req<any>("/api/sample-dataset/setup", { method: "POST" }),

  searchTextToImage: (body: any) =>
    req<any>("/api/search/text-to-image", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  cancelSearch: (searchId: string) =>
    req<any>(`/api/search/${searchId}/cancel`, { method: "POST" }),
  searchImageToImage: (formData: FormData) =>
    req<any>("/api/search/image-to-image", {
      method: "POST",
      body: formData,
    }),
  searchDocuments: (body: any) =>
    req<any>("/api/search/documents", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  getSearchHistory: (limit = 25) => req<any[]>(`/api/search/history?limit=${limit}`),

  scanDuplicates: (body: any) =>
    req<any>("/api/duplicates/scan", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),

  exploreCollection: (id: string, params: URLSearchParams) =>
    req<any>(`/api/explorer/${id}?${params.toString()}`),
  getSimilarSuggestions: (id: string, fileId: string) =>
    req<any[]>(`/api/explorer/${id}/similar/${fileId}`),

  listEvaluations: () => req<any[]>("/api/evaluations"),
  runEvaluation: (body: any) =>
    req<any>("/api/evaluations/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),

  exportReport: (body: any) =>
    req<any>("/api/reports/export", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),

  revealFile: (fileId: string) => req<any>(`/api/files/${fileId}/reveal`, { method: "POST" }),
  browseFolder: () => req<{ path: string | null }>("/api/system/browse-folder", { method: "POST" }),
  browseFiles: () => req<{ paths: string[] }>("/api/system/browse-files", { method: "POST" }),
};

export function formatBytes(bytes: number): string {
  if (!bytes || bytes <= 0) return "0 B";
  const units = ["B", "KB", "MB", "GB"];
  let idx = 0;
  let val = bytes;
  while (val >= 1024 && idx < units.length - 1) {
    val /= 1024;
    idx++;
  }
  return `${val.toFixed(idx === 0 ? 0 : 1)} ${units[idx]}`;
}
